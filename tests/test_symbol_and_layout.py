"""The one bridge symbol, the line helpers behind the schematic sheet, track cleaning and the layout retry."""

import numpy as np
import pytest
from factory import Plan, Spec, build, post

from bridge_keyplan import linework as lw
from bridge_keyplan import refplan
from bridge_keyplan.dxfstream import read_drawing
from bridge_keyplan.keyplan import load_template
from bridge_keyplan.kpconfig import set_value
from bridge_keyplan.pipeline import Session
from bridge_keyplan.profile import load_profile
from bridge_keyplan.refplan import Track, clean_tracks, compose_reference
from bridge_keyplan.symbol import Spec as SymbolSpec
from bridge_keyplan.symbol import build as build_symbol

SPEC = SymbolSpec(half_gap=7.0, hook_dx=5.0, hook_dy=4.0, pad_exg=16.0, pad_pro=27.0, pad_alone=15.0)


# ---- the symbol


def test_proposed_above_existing_puts_black_below_and_red_above_the_joint():
    sym = build_symbol([0.0], [20.0], SPEC)
    assert sym.layout == "both" and sym.joint == 20.0
    black_v = [v for line in sym.black for _, v in line]
    red_v = [v for line in sym.red for _, v in line]
    assert max(black_v) <= 20.0 + SPEC.hook_dy + 1e-9  # the black half ends at the joint
    assert min(red_v) >= 20.0 - SPEC.hook_dy - 1e-9  # the red half starts at it
    assert min(black_v) < 0.0 < max(red_v)
    assert max(v for v in red_v) == pytest.approx(20.0 + SPEC.pad_pro + SPEC.hook_dy)


def test_proposed_below_existing_mirrors_the_arrangement_across_the_track():
    sym = build_symbol([20.0], [0.0], SPEC)
    red_v = [v for line in sym.red for _, v in line]
    black_v = [v for line in sym.black for _, v in line]
    assert sym.joint == 0.0
    assert min(red_v) == pytest.approx(0.0 - SPEC.pad_pro - SPEC.hook_dy)
    assert max(black_v) == pytest.approx(20.0 + SPEC.pad_exg + SPEC.hook_dy)


def test_each_half_is_a_pair_of_bracket_lines_with_hooks_flaring_outward():
    sym = build_symbol([0.0], [10.0], SPEC)
    for half in (sym.black, sym.red):
        assert len(half) == 2
        for line in half:
            assert len(line) == 4
            (hu0, _), (u0, v0), (u1, v1), (hu1, _) = line
            assert u0 == u1 and v0 < v1  # the stem is square to the track
            assert abs(hu0) > abs(u0) and abs(hu1) > abs(u1)  # both hooks flare away from the centre


def test_the_symbol_has_the_same_width_whatever_the_bridge_carries():
    """Same glyph for every kind of bridge: only its length across the tracks follows the tracks."""
    widths = set()
    for exg, pro in (([0.0], [5.0]), ([0.0, 4.0], [9.0]), ([3.0], [-8.0, -14.0])):
        sym = build_symbol(exg, pro, SPEC)
        us = [u for half in (sym.black, sym.red) for line in half for u, _ in line]
        widths.add(round(max(us) - min(us), 6))
    assert widths == {2 * (SPEC.half_gap + SPEC.hook_dx)}


def test_a_lone_half_is_centred_on_its_track_and_nothing_without_tracks():
    only_exg = build_symbol([2.0], [], SPEC)
    assert only_exg.layout == "existing_only" and only_exg.black and not only_exg.red and only_exg.joint is None
    assert (only_exg.v_lo + only_exg.v_hi) / 2 == pytest.approx(2.0)
    only_pro = build_symbol([], [2.0], SPEC)
    assert only_pro.layout == "proposed_only" and only_pro.red and only_pro.black == []
    assert build_symbol([], [], SPEC) is None


# ---- line helpers


def test_y_at_interpolates_and_refuses_outside_the_line():
    pts = np.array([[0.0, 0.0], [10.0, 10.0]])
    assert lw.y_at(pts, 5.0) == pytest.approx(5.0)
    assert lw.y_at(pts, 11.0) is None and lw.y_at(pts, -1.0) is None


def test_parallel_runs_to_the_left_of_an_ascending_line_and_right_when_negative():
    pts = np.array([[0.0, 0.0], [100.0, 0.0]])
    up, down = lw.parallel(pts, 4.0), lw.parallel(pts, -4.0)
    assert np.allclose(up[:, 1], 4.0) and np.allclose(down[:, 1], -4.0)
    assert up[0, 0] < up[-1, 0]


def test_dashes_leave_room_for_a_mark_and_report_where_it_goes():
    pts = np.array([[0.0, 0.0], [100.0, 0.0]])
    segs, marks = lw.dashes(pts, 10.0, 2.0, mark_width=6.0)
    assert marks, "every wide gap should carry a mark"
    for (x, y, ang), a, b in zip(marks, segs, segs[1:], strict=False):
        assert a[-1, 0] < x < b[0, 0] and y == pytest.approx(0.0) and ang == pytest.approx(0.0)
        assert b[0, 0] - a[-1, 0] >= 6.0  # the gap is at least as wide as the mark


def test_clip_box_keeps_only_the_part_inside():
    pts = np.array([[-10.0, 0.0], [10.0, 0.0]])
    (part,) = lw.clip_box(pts, -2.0, -1.0, 5.0, 1.0)
    assert part[:, 0].min() == pytest.approx(-2.0) and part[:, 0].max() == pytest.approx(5.0)


# ---- track cleaning


def _track(y: float, proposed: bool, x0=-200.0, x1=200.0) -> Track:
    return Track(np.array([[x0, y], [x1, y]]), proposed, y)


def test_tracks_are_told_apart_by_identity_not_by_their_points():
    """A bridge with two existing tracks of different lengths used to fail with a broadcast error when the sheet looked
    for its own track among them, because comparing tracks compared their point arrays."""
    a, b = Track(np.zeros((10, 2)), False, 0.0), Track(np.zeros((41, 2)), False, 0.0)
    assert a not in [b] and b in [a, b] and a != b


def test_clean_tracks_drops_a_duplicate_a_stub_and_a_far_line():
    kept = clean_tracks(
        [
            _track(0.0, False),
            _track(0.3, False),  # the same line drawn twice
            _track(5.0, True),
            _track(5.0, True, -10.0, 10.0),  # a stub
            _track(80.0, False),  # far beyond what a bridge carries
        ],
        half=200.0,
    )
    assert [(t.proposed, round(t.y0, 1)) for t in kept] == [(False, 0.0), (True, 5.0)]


def test_a_bridge_anchored_off_the_line_still_gets_the_tracks_it_crosses():
    kept = clean_tracks([_track(50.0, False), _track(44.7, True)], half=200.0)
    assert sorted(t.proposed for t in kept) == [False, True]
    assert clean_tracks([_track(150.0, False)], half=200.0) == []  # too far to be carried by this bridge


def test_clean_tracks_keeps_a_proposed_line_next_to_an_existing_one():
    kept = clean_tracks([_track(0.0, False), _track(0.2, True)], half=200.0)
    assert sorted(t.proposed for t in kept) == [False, True]


# ---- the sheet


def _make(tmp_path):
    plan = Plan([Spec("1", 10500.0)])

    def proposed_track(doc, msp, p):
        doc.layers.add("PRO TRACK", color=1)
        ox, oy = p.offset
        msp.add_lwpolyline([(ox, oy - 6.0), (ox + p.length, oy - 6.0)], dxfattribs={"layer": "PRO TRACK"})

    plan.extra = [
        post(plan, 10300.0, 700.000, "R 500", "R 200"),
        post(plan, 10700.0, 702.000, "R 200", "F 400"),
        proposed_track,
    ]
    p = tmp_path / "plan.dxf"
    build(plan, p)
    return Session(read_drawing(p), load_profile())


def test_the_sheet_draws_the_standard_symbol_in_black_and_red(tmp_path):
    s = _make(tmp_path)
    b = s.bridges[0]
    cfg = s.kp_config(b)
    set_value(cfg, "stations.previous.name", "NAGDA STN")
    sheet = compose_reference(s.composer, b, cfg)
    layers = {ln.layer for ln in sheet.lines}
    assert {"KP_BRIDGE", "KP_BRIDGE_PRO", "KP_TRACK_EXG", "KP_TRACK_PRO"} <= layers
    assert sheet.facts["symbol"] == "standard" and sheet.facts["symbol_layout"] == "both"
    assert sheet.facts["tracks"] == {"existing": 1, "proposed": 1}


# ---- the layout retry


class _Fake:
    def __init__(self, lost: list[str]):
        self.facts = {"posts_not_placed": lost} if lost else {}


def test_the_layout_moves_tracks_until_every_post_is_placed(monkeypatch):
    calls = []

    def fake(composer, b, cfg, tpl, tracks_y, lift=0.0):
        calls.append((round(tracks_y, 3), lift))
        return _Fake(["a", "b"] if len(calls) < 3 else [])

    monkeypatch.setattr(refplan, "_compose", fake)
    tpl = load_template("keyplan_reference.json")
    result = compose_reference(None, None, {}, tpl)
    assert not result.facts.get("posts_not_placed")
    assert len(calls) == 3 and calls[0][0] == tpl["layout"]["tracks_y"]  # the reference arrangement is tried first


def test_when_nothing_places_every_post_the_best_attempt_is_kept(monkeypatch):
    losses = iter([["a", "b", "c"], ["a"], ["a", "b"], ["a", "b"], ["a", "b", "c"], ["a", "b"], ["a", "b"]])
    monkeypatch.setattr(refplan, "_compose", lambda *a, **k: _Fake(next(losses)))
    result = compose_reference(None, None, {}, load_template("keyplan_reference.json"))
    assert result.facts["posts_not_placed"] == ["a"]
