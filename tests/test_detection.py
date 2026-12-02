import math

import ezdxf
import pytest
from factory import Plan, Spec, build

from bridge_keyplan.detect import analyze
from bridge_keyplan.dxfstream import read_drawing
from bridge_keyplan.profile import from_dict, load_profile

P = load_profile()


def run(plan, tmp_path, **kw):
    path = tmp_path / "plan.dxf"
    truth = build(plan, path, **kw)
    a = analyze(read_drawing(path), P)
    return a, truth


def spread(n, start=10500.0, gap=450.0, **kw):
    return [Spec(str(i + 1), start + i * gap, **kw) for i in range(n)]


@pytest.mark.parametrize("count", [1, 3, 7])
def test_count_comes_from_the_drawing(tmp_path, count):
    a, _ = run(Plan(spread(count), length=max(3000, 700 * count)), tmp_path)
    assert len([b for b in a.bridges if b.bridge_id]) == count


@pytest.mark.parametrize(("curve", "rotate"), [(False, 0), (False, 37), (True, 0), (True, 115)])
def test_anchor_is_on_the_track_not_at_the_label(tmp_path, curve, rotate):
    a, truth = run(Plan(spread(4), curve=curve, rotate=rotate), tmp_path)
    assert len(a.bridges) == 4
    for b in a.bridges:
        tx, ty = truth[b.bridge_id]
        assert math.hypot(b.anchor[0] - tx, b.anchor[1] - ty) < 0.5
        assert b.anchor_method == "LEADER"
        assert b.review_status == "AUTO_CONFIRMED"


def test_layer_names_do_not_matter(tmp_path):
    a, _ = run(Plan(spread(3), track_layer="X1", label_layer="Y2", leader_layer="Z3"), tmp_path)
    assert len(a.bridges) == 3
    assert a.summary["alignments"][0]["layer"] == "X1"


def test_a_long_line_nothing_points_at_is_not_reported_as_an_alignment(tmp_path):
    def add(doc, msp, plan):
        ox, oy = plan.offset
        doc.layers.add("STRAY")
        msp.add_line((ox, oy - 2000), (ox + 3000, oy - 2500), dxfattribs={"layer": "STRAY"})

    a, _ = run(Plan(spread(3), extra=[add]), tmp_path)
    assert [c["layer"] for c in a.summary["alignments"]] == ["ZZ-RAIL-01"]


def test_track_made_of_loose_lines_is_still_one_alignment(tmp_path):
    a, _ = run(Plan(spread(3)), tmp_path, split_track=True)
    assert len(a.bridges) == 3
    assert a.summary["alignments"][0]["entities"] > 50


def test_wrong_units_header_is_overruled_by_measurement(tmp_path):
    a, _ = run(Plan(spread(9, gap=250.0), insunits=1), tmp_path)
    assert a.scale["units_per_chainage"] == pytest.approx(1.0, abs=1e-3)
    assert a.scale["insunits"] == "1"


def test_close_bridges_are_not_merged(tmp_path):
    specs = [Spec("5", 11000.0), Spec("6", 11030.0)]
    a, truth = run(Plan(specs), tmp_path)
    assert {b.bridge_id for b in a.bridges} == {"5", "6"}
    for b in a.bridges:
        tx, ty = truth[b.bridge_id]
        assert math.hypot(b.anchor[0] - tx, b.anchor[1] - ty) < 0.5


def test_same_number_at_two_places_stays_two_records_and_is_flagged(tmp_path):
    a, _ = run(Plan([Spec("9", 10500.0), Spec("9", 12000.0)]), tmp_path)
    assert len(a.bridges) == 2
    assert all("ID_USED_MORE_THAN_ONCE" in b.warnings for b in a.bridges)
    assert len({b.key for b in a.bridges}) == 2


def test_repeats_of_a_number_with_nothing_conflicting_are_one_bridge(tmp_path):
    def add(doc, msp, plan):
        ox, oy = plan.offset
        for i in range(3):
            msp.add_text("BR.NO.2", dxfattribs={"layer": plan.label_layer, "height": 5, "insert": (ox + i * 900, oy + 3000)})

    a, _ = run(Plan(spread(3), extra=[add]), tmp_path)
    found = [b for b in a.bridges if b.bridge_id == "2"]
    assert len(found) == 1
    assert found[0].chainage == 10950


def second_view(doc, msp, plan):
    """A detail strip elsewhere on the sheet repeating bridge 2 with a rounded chainage."""
    ox, oy = plan.offset[0], plan.offset[1] + 3000
    msp.add_lwpolyline([(ox, oy), (ox + 2000, oy)], dxfattribs={"layer": plan.track_layer})
    msp.add_line((ox + 1000, oy), (ox + 1000, oy + 200), dxfattribs={"layer": plan.leader_layer})
    msp.add_line((ox + 1000, oy + 200), (ox + 1300, oy + 200), dxfattribs={"layer": plan.leader_layer})
    msp.add_text(
        "CL OF BR.NO.2 AT CH: 10954m", dxfattribs={"layer": plan.label_layer, "height": 5, "insert": (ox + 1000, oy + 203)}
    )


def test_detail_view_repeat_is_one_bridge_and_main_view_is_primary(tmp_path):
    a, truth = run(Plan(spread(3), extra=[second_view]), tmp_path)
    assert len(a.bridges) == 3
    b = next(b for b in a.bridges if b.bridge_id == "2")
    assert math.hypot(b.anchor[0] - truth["2"][0], b.anchor[1] - truth["2"][1]) < 0.5
    assert b.other_views


def test_label_without_leader_is_kept_and_sent_to_review(tmp_path):
    specs = spread(3)
    specs[1].leader = False
    a, _ = run(Plan(specs), tmp_path)
    assert len(a.bridges) == 3
    b = next(b for b in a.bridges if b.bridge_id == "2")
    assert b.review_status == "NEEDS_REVIEW"
    assert b.anchor_method != "LEADER"


def test_leader_stopping_short_is_extended_to_the_track_and_flagged(tmp_path):
    specs = spread(2)
    specs[0].stop_short = 45.0
    a, truth = run(Plan(specs), tmp_path)
    b = next(b for b in a.bridges if b.bridge_id == "1")
    assert b.anchor_method == "LEADER_RAY"
    assert "LEADER_EXTENDED_TO_TRACK" in b.warnings
    assert math.hypot(b.anchor[0] - truth["1"][0], b.anchor[1] - truth["1"][1]) < 0.5


def test_missing_chainage_is_not_invented(tmp_path):
    def add(doc, msp, plan):
        ox, oy = plan.offset
        msp.add_line((ox + 1500, oy), (ox + 1500, oy + 100), dxfattribs={"layer": plan.leader_layer})
        msp.add_text(
            "BR.NO.44", dxfattribs={"layer": plan.label_layer, "height": 5, "insert": (ox + 1502, oy + 60), "rotation": 90}
        )

    a, _ = run(Plan(spread(2), extra=[add]), tmp_path)
    b = next(b for b in a.bridges if b.bridge_id == "44")
    assert b.chainage is None
    assert "NO_CHAINAGE" in b.warnings
    assert b.review_status == "NEEDS_REVIEW"


def test_wrong_chainage_is_caught_by_walking_the_track(tmp_path):
    specs = spread(7)
    specs[3].chainage += 300  # written value no longer matches where the leader lands
    plan = Plan(specs)
    path = tmp_path / "plan.dxf"
    build(plan, path)
    # the factory places by chainage, so shift the leader's position back by editing the label only
    doc = ezdxf.readfile(path)
    for t in doc.modelspace().query("TEXT"):
        if "12150" in t.dxf.text:
            t.dxf.text = t.dxf.text.replace("12150", "11850")
    doc.saveas(path)
    a = analyze(read_drawing(path), P)
    assert any(w.startswith("CHAINAGE_POSITION_MISMATCH") for b in a.bridges for w in b.warnings)


def test_leader_walk_stops_at_a_plausible_length(tmp_path):
    def add(doc, msp, plan):
        ox, oy = plan.offset
        # a tiny label sitting on a very long connected run that happens to end at the track
        msp.add_line((ox + 1500, oy), (ox + 1500, oy + 1200), dxfattribs={"layer": plan.leader_layer})
        msp.add_text(
            "BR.NO.44 AT CH: 11500", dxfattribs={"layer": plan.label_layer, "height": 1, "insert": (ox + 1501, oy + 1190)}
        )

    a, _ = run(Plan(spread(2), extra=[add]), tmp_path)
    b = next(b for b in a.bridges if b.bridge_id == "44")
    assert b.anchor_method != "LEADER"
    assert b.review_status == "NEEDS_REVIEW"


def test_far_proposed_chainage_is_flagged_and_kept_as_written(tmp_path):
    def add(doc, msp, plan):
        ox, oy = plan.offset
        msp.add_line((ox + 1500, oy), (ox + 1500, oy + 100), dxfattribs={"layer": plan.leader_layer})
        msp.add_text(
            "BR.NO.44 AT CH: 11500m, PRO CH: 115009m",
            dxfattribs={"layer": plan.label_layer, "height": 5, "insert": (ox + 1502, oy + 60), "rotation": 90},
        )

    a, _ = run(Plan(spread(2), extra=[add]), tmp_path)
    b = next(b for b in a.bridges if b.bridge_id == "44")
    assert b.chainage_proposed == 115009
    assert any(w.startswith("PROPOSED_CHAINAGE_FAR_FROM_EXISTING") for w in b.warnings)
    assert b.review_status == "AUTO_CONFIRMED"


def test_drawing_with_no_bridges(tmp_path):
    a, _ = run(Plan([]), tmp_path)
    assert a.bridges == []
    assert a.summary["unique_structures"] == 0


def test_empty_drawing_does_not_fail(tmp_path):
    doc = ezdxf.new("R2010")
    p = tmp_path / "e.dxf"
    doc.saveas(p)
    a = analyze(read_drawing(p), P)
    assert a.bridges == []


def test_results_repeat_exactly(tmp_path):
    p = tmp_path / "plan.dxf"
    build(Plan(spread(5), curve=True, rotate=20), p)
    first = [b.to_dict() for b in analyze(read_drawing(p), P).bridges]
    second = [b.to_dict() for b in analyze(read_drawing(p), P).bridges]
    assert first == second


def test_new_convention_is_a_profile_not_code(tmp_path):
    def add(doc, msp, plan):
        ox, oy = plan.offset
        msp.add_line((ox + 1500, oy), (ox + 1500, oy + 100), dxfattribs={"layer": plan.leader_layer})
        msp.add_text(
            "STRUKTUR 88 PK 11500",
            dxfattribs={"layer": plan.label_layer, "height": 5, "insert": (ox + 1502, oy + 60), "rotation": 90},
        )

    p = tmp_path / "plan.dxf"
    build(Plan(spread(2), extra=[add]), p)
    m = read_drawing(p)
    assert all(b.bridge_id != "88" for b in analyze(m, P).bridges)
    d = dict(P.source)
    d["identity_patterns"] = [*d["identity_patterns"], r"\bSTRUKTUR\s+(?P<id>\d+)"]
    d["chainage_patterns"] = [*d["chainage_patterns"], {"form": "value", "regex": r"\bPK\s+(?P<value>\d+)"}]
    found = {b.bridge_id: b for b in analyze(m, from_dict(d)).bridges}
    assert found["88"].chainage == 11500


def test_numbering_gaps_are_reported(tmp_path):
    specs = [Spec(str(i), 10300.0 + i * 200) for i in range(1, 13) if i != 6]
    a, _ = run(Plan(specs, length=3200), tmp_path)
    assert a.summary["numbering_gaps"] == [6]


def test_unlabeled_symbol_gets_a_review_record(tmp_path):
    def add(doc, msp, plan):
        doc.layers.add("Bridge symbols")
        ox, oy = plan.offset
        for dx in (0, 3, 6, 9):
            msp.add_line((ox + 1500 + dx, oy - 4), (ox + 1500 + dx, oy + 4), dxfattribs={"layer": "Bridge symbols"})

    a, _ = run(Plan([Spec("1", 10300.0), Spec("2", 12800.0)], extra=[add]), tmp_path)
    found = [b for b in a.bridges if "NO_LABEL_FOUND" in b.warnings]
    assert len(found) == 1
    assert found[0].review_status == "NEEDS_REVIEW"
    assert found[0].bridge_id is None and found[0].chainage is None


def test_engine_holds_no_drawing_specific_vocabulary():
    """Words belong in the profile. This fails if a real drawing's convention slips into the code."""
    import re
    from pathlib import Path

    import bridge_keyplan

    src = Path(bridge_keyplan.__file__).parent
    engine = [f for f in src.glob("*.py") if f.name not in ("server.py", "vlm.py", "cli.py")]
    banned = re.compile(r"JRU|RDG|EXG RHS|EXG LHS|Exg Track|PRO BRIDGE|Final alignment|RCC BOX", re.I)
    for f in engine:
        assert not banned.search(f.read_text("utf-8")), f.name
