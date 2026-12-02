"""A line the plan draws more than once is one line on the key plan: joined once, never sent back over itself."""

import numpy as np
from factory import Plan, Spec, build, centreline

from bridge_keyplan import keyplan
from bridge_keyplan.dxfstream import read_drawing
from bridge_keyplan.keyplan import _drop_covered, _merge
from bridge_keyplan.pipeline import Session
from bridge_keyplan.profile import load_profile
from bridge_keyplan.refplan import compose_reference


def arc_y(x: float) -> float:
    return 0.0004 * (x + 100.0) ** 2


def pieces_of(edges, per_piece: int = 3, flip: bool = False, dy: float = 0.0) -> list[np.ndarray]:
    """One drawn copy of the curve, cut at the given places."""
    out = []
    for a, b in zip(edges[:-1], edges[1:], strict=False):
        xs = np.linspace(a, b, per_piece)
        pts = np.column_stack([xs, [arc_y(x) + dy for x in xs]])
        out.append(pts[::-1] if flip else pts)
    return out


def three_copies_and_a_straight() -> list[np.ndarray]:
    """The left part of a line drawn three times with different cuts and directions, the right part drawn once."""
    a = pieces_of(np.arange(-100.0, -5.0, 6.0).tolist() + [-5.8])
    b = pieces_of(np.arange(-100.0, -5.0, 7.5).tolist() + [-5.8], per_piece=2, flip=True, dy=0.05)
    c = pieces_of(np.arange(-100.0, -5.0, 11.0).tolist() + [-5.8], dy=-0.04)
    straight = np.array([[-5.8, arc_y(-5.8)], [100.5, arc_y(-5.8)]])
    return a + b + c + [straight]


def one_pass(chain) -> bool:
    xs = [p[0] for p in chain]
    return all(b >= a - 1.0 for a, b in zip(xs, xs[1:], strict=False))


def test_a_line_drawn_three_times_is_joined_once():
    chains = _merge(three_copies_and_a_straight(), 0.2, gap=1.5, min_length=20.0)
    assert len(chains) == 1
    (chain,) = chains
    assert one_pass(chain)
    assert chain[0][0] < -99.0 and chain[-1][0] > 100.0
    length = float(np.hypot(*np.diff(np.array(chain), axis=0).T).sum())
    assert length < 215.0  # about 206 m of line, not three times the curved part


def test_without_the_fix_the_same_input_doubles_back(monkeypatch):
    """The control: the check above is sensitive to what the fix changes."""
    monkeypatch.setattr(keyplan, "_drop_covered", lambda pieces, tol, share=0.9: pieces)
    (chain,) = _merge(three_copies_and_a_straight(), 0.2, gap=1.5, min_length=20.0)[:1]
    assert not one_pass(chain)


def test_two_tracks_a_normal_distance_apart_stay_two_lines():
    top = [np.array([[x, 4.5], [x + 10.0, 4.5]]) for x in np.arange(-100.0, 100.0, 10.0)]
    low = [np.array([[x, 0.0], [x + 10.0, 0.0]]) for x in np.arange(-100.0, 100.0, 10.0)]
    chains = _merge(top + low, 0.2, gap=1.5, min_length=20.0)
    assert sorted(round(c[0][1], 1) for c in chains) == [0.0, 4.5]


def test_a_dashed_line_is_still_rejoined_across_its_gaps():
    dashes = [np.array([[x, 0.0], [x + 10.0, 0.0]]) for x in np.arange(-100.0, 100.0, 13.0)]
    chains = _merge(dashes, 0.2, gap=3.5, min_length=20.0)
    assert len(chains) == 1 and chains[0][0][0] < -99.0 and chains[0][-1][0] > 90.0


def test_a_piece_that_only_partly_overlaps_another_is_kept():
    left = np.array([[-100.0, 0.0], [0.0, 0.0]])
    right = np.array([[-50.0, 0.0], [100.0, 0.0]])
    assert len(_drop_covered([left, right], 0.25)) == 2
    inside = np.array([[-30.0, 0.0], [-10.0, 0.0]])
    kept = _drop_covered([left, right, inside], 0.25)
    assert len(kept) == 2 and not any(np.array_equal(k, inside) for k in kept)


def test_a_sheet_from_a_plan_that_draws_its_track_three_times_has_one_clean_track(tmp_path):
    """The existing track exploded into segments, with three more copies of the stretch round the bridge drawn over it.
    Joined naively, the copies sent the chain back over itself and the track was lost altogether."""
    plan = Plan([Spec("1", 10900.0)], length=3000.0, curve=True)

    def copies(doc, msp, p):
        at = centreline(p)
        for step, dy, flip in ((7.0, 0.05, False), (11.0, -0.04, True), (9.0, 0.0, False)):
            first, last = int(600.0 / step), int(1500.0 / step) + 1
            pts = [(x, y + dy) for x, y, _ in (at(i * step) for i in range(first, last + 1))]
            pts = pts[::-1] if flip else pts
            for k in range(0, len(pts) - 1, 2):
                msp.add_lwpolyline(pts[k : k + 3], dxfattribs={"layer": p.track_layer})

    plan.extra = [copies]
    path = tmp_path / "plan.dxf"
    build(plan, path, split_track=True)
    s = Session(read_drawing(path), load_profile())
    b = s.bridges[0]
    sheet = compose_reference(s.composer, b, s.kp_config(b))
    track = [ln for ln in sheet.lines if ln.layer == "KP_TRACK_EXG"]
    assert sheet.facts["tracks"]["existing"] == 1
    assert 1 <= len(track) <= 2 and all(one_pass(ln.pts) for ln in track)


def test_copies_a_few_decimetres_apart_are_still_one_line():
    """Layers that repeat each other can lie several decimetres apart: a line drawn three times, a little out each time."""
    a = pieces_of(np.arange(-100.0, -5.0, 6.0).tolist() + [-5.8])
    b = pieces_of(np.arange(-100.0, -5.0, 7.5).tolist() + [-5.8], per_piece=2, flip=True, dy=0.3)
    c = pieces_of(np.arange(-100.0, -5.0, 11.0).tolist() + [-5.8], dy=-0.3)
    straight = np.array([[-5.8, arc_y(-5.8)], [100.5, arc_y(-5.8)]])
    (chain,) = _merge(a + b + c + [straight], 0.05, gap=1.5, min_length=20.0)
    assert one_pass(chain) and chain[0][0] < -99.0 and chain[-1][0] > 100.0


def test_a_line_drawn_right_to_left_is_not_a_line_that_doubles_back():
    from bridge_keyplan.refplan import _retraces

    assert not _retraces([(10.0, 0.0), (0.0, 0.0), (-10.0, 1.0)])  # drawn the other way round
    assert not _retraces([(0.0, 0.0), (10.0, 0.0), (9.5, 0.1), (20.0, 0.0)])  # a little jitter is not a retrace
    assert _retraces([(0.0, 0.0), (10.0, 0.0), (4.0, 0.0), (12.0, 0.0)])  # forward, then back


def test_a_metre_long_loop_where_lines_meet_is_not_drawn_as_a_track():
    from bridge_keyplan.refplan import drawn_parts

    # a track with a loop of a metre at its middle: cutting it to the sheet splits the loop off as a piece of its own
    pts = np.array([[-50.0, 0.0], [-1.1, 0.1], [0.0, 0.0], [-1.1, 0.1], [-1.1, 0.1], [50.0, 0.2]])
    parts = drawn_parts(pts, (-100.0, -10.0, 100.0, 10.0))
    assert parts and all(float(np.hypot(*np.diff(p, axis=0).T).sum()) >= 2.0 for p in parts)
    assert max(p[:, 0].max() for p in parts) > 49.0 and min(p[:, 0].min() for p in parts) < -49.0
    # only what is under two metres is left out: two metres of track at the sheet's edge is kept
    win = (-100.0, -10.0, 100.0, 10.0)
    assert len(drawn_parts(np.array([[98.0, 0.0], [105.0, 0.0]]), win)) == 1
    assert len(drawn_parts(np.array([[98.2, 0.0], [105.0, 0.0]]), win)) == 0
