"""Composed key plans: one bridge, horizontal, with facts traced to the drawing and checked."""

import json
from pathlib import Path

import ezdxf
import numpy as np
import pytest
from factory import Plan, Spec, build, curve_box, post

from bridge_keyplan.dxfstream import read_drawing
from bridge_keyplan.engdata import GradeValue, _same, read_engineering
from bridge_keyplan.keyplan import text_width
from bridge_keyplan.network import LEADERISH, LineIndex
from bridge_keyplan.pipeline import Session, export_all
from bridge_keyplan.profile import load_profile
from bridge_keyplan.sheetio import overlap_pairs, sheet_to_doc, text_boxes, validate_facts, validate_file

P = load_profile()


def posts(plan):
    return [
        post(plan, 10300.0, 700.000, "R 500", "R 200"),
        post(plan, 10700.0, 702.000, "R 200", "F 400"),
        post(plan, 11300.0, 700.500, "F 400", "LEVEL"),
        post(plan, 11900.0, 700.500, "LEVEL", "R 300"),
    ]


def make(tmp_path, specs, extra=None, **kw):
    plan = Plan(specs, **kw)
    plan.extra = [*posts(plan), *(extra(plan) if extra else [])]
    p = tmp_path / "plan.dxf"
    truth = build(plan, p)
    return Session(read_drawing(p), P), truth


def eng(session):
    m = session.model
    return read_engineering(m, session.analysis.lines, P, LineIndex(m, LEADERISH, max_vertices=6))


def test_post_values_come_from_its_own_arms(tmp_path):
    s, _ = make(tmp_path, [Spec("1", 10500.0)])
    e = eng(s)
    assert e.stats["posts_traced"] == 4
    p = {x.chainage: x for x in e.posts}
    assert p[10700.0].before.text == "R 200" and p[10700.0].after.text == "F 400"


@pytest.mark.parametrize(("curve", "rotate"), [(False, 0), (False, 200), (True, 75)])
def test_segments_chain_and_levels_agree_in_any_orientation(tmp_path, curve, rotate):
    s, _ = make(tmp_path, [Spec("1", 10500.0)], curve=curve, rotate=rotate)
    segs = next(v for k, v in eng(s).segments.items() if k[0] == "EXG")
    assert [(x.start, x.end) for x in segs] == [(10300.0, 10700.0), (10700.0, 11300.0), (11300.0, 11900.0)]
    assert [x.value.text for x in segs] == ["R 200", "F 400", "LEVEL"]
    assert not [c for x in segs for c in x.checks]


def test_a_renamed_line_is_followed_by_its_grades(tmp_path):
    def ex(plan):
        return [post(plan, 12300.0, 701.833, "R 300", "F 100", line="MAIN")]

    s, _ = make(tmp_path, [Spec("1", 10500.0)], extra=ex)
    segs = next(v for k, v in eng(s).segments.items() if k[0] == "EXG")
    assert segs[-1].end == 12300.0


def test_rounded_grade_is_the_same_grade():
    assert _same(GradeValue("FALL", 106.37, "a"), GradeValue("FALL", 106.0, "b"))
    assert not _same(GradeValue("FALL", 106.37, "a"), GradeValue("FALL", 150.0, "b"))
    assert not _same(GradeValue("FALL", 106.0, "a"), GradeValue("RISE", 106.0, "b"))


def test_disagreeing_posts_show_both_and_are_flagged(tmp_path):
    def ex(plan):
        return [post(plan, 12300.0, 702.500, "R 999", "F 100")]  # levels back neither post

    s, _ = make(tmp_path, [Spec("1", 12100.0)], extra=ex, length=3000)
    sheet = s.composer.compose(s.bridges[0])
    assert any("CHECK" in t.text for t in sheet.texts)
    names = [c["check"] for c in validate_facts(sheet, s.bridges[0]) if not c["ok"]]
    assert any(n.startswith("GRADIENT_CONSISTENT") for n in names)


def test_curve_box_is_matched_by_length_to_its_points(tmp_path):
    def ex(plan):
        return [curve_box(plan, "7", 10400.0, 10600.0, 800.0)]

    s, _ = make(tmp_path, [Spec("1", 10500.0)], extra=ex)
    e = eng(s)
    c = next(c for c in e.curves if c.number == "7")
    assert (c.start, c.end) == (10400.0, 10600.0)
    assert c.fields["radius"] == "800.0"
    sheet = s.composer.compose(s.bridges[0])
    assert sheet.facts["on_curve"] is True and sheet.facts["curves"][0]["number"] == "7"


@pytest.mark.parametrize("rotate", [0, 37, 180, 250])
def test_chainage_always_runs_left_to_right(tmp_path, rotate):
    s, truth = make(tmp_path, [Spec(str(i), 10400.0 + i * 500) for i in range(1, 4)], rotate=rotate)
    b = s.bridge("BR_2")
    sheet = s.composer.compose(b)
    assert sheet.facts["chainage_rises_right"] is True
    # bridge 3 has the higher chainage and must lie to the right of bridge 2
    u = (np.array(s.bridge("BR_3").anchor) - np.array(b.anchor)) @ [
        np.cos(np.radians(sheet.angle_deg)),
        np.sin(np.radians(sheet.angle_deg)),
    ]
    assert u > 0
    x0, y0, x1, y1 = sheet.extent
    assert x1 - x0 > y1 - y0


def test_curved_track_keeps_its_shape(tmp_path):
    s, _ = make(tmp_path, [Spec("1", 10900.0)], curve=True, length=2400)
    sheet = s.composer.compose(s.bridges[0])
    ys = [p[1] for ln in sheet.lines if ln.layer.startswith("KP_TRACK") for p in ln.pts]
    assert max(ys) - min(ys) > 5  # a straightened track would be flat


def symbol_at(ch):
    def make_it(plan):
        from factory import centreline

        def add(doc, msp, p):
            if "BR_SYMBOL" not in doc.layers:
                doc.layers.add("BR_SYMBOL")
            x, y, _ = centreline(p)(ch - p.start_chainage)
            for dx in (-3, 3):
                msp.add_line((x + dx, y - 6), (x + dx, y + 6), dxfattribs={"layer": "BR_SYMBOL"})

        return add

    return make_it


def test_only_the_selected_bridge_symbol_is_drawn(tmp_path):
    specs = [Spec(str(i), 10350.0 + i * 120) for i in range(7)]

    def ex(plan):
        return [symbol_at(sp.chainage)(plan) for sp in specs]

    s, _ = make(tmp_path, specs, extra=ex, length=2200)
    sheet = s.composer.compose(s.bridge("BR_3"))
    assert sheet.counts["symbol"] == 2  # its own two strokes, though four neighbours are inside the sheet
    text = " ".join(t.text for t in sheet.texts).upper()
    for other in ("BR.NO.0", "BR.NO.1", "BR.NO.2", "BR.NO.4", "BR.NO.5"):
        assert other not in text


def test_posts_that_disagree_are_settled_by_written_levels_when_they_clearly_can_be(tmp_path):
    def ex(plan):
        return [post(plan, 12300.0, 701.833, "R 999", "F 100")]  # levels give 1 in 300, so R 300 stands

    s, _ = make(tmp_path, [Spec("1", 10500.0)], extra=ex)
    seg = next(v for k, v in eng(s).segments.items() if k[0] == "EXG")[-1]
    assert seg.value.text == "R 300"
    assert any(c.startswith("RESOLVED_BY_LEVELS") for c in seg.checks)


def test_symbol_on_the_default_layer_is_found_as_a_tight_cluster(tmp_path):
    def ex(plan):
        from factory import centreline

        def add(doc, msp, p):
            x, y, _ = centreline(p)(10500.0 - p.start_chainage)
            for dx in (-3, 3):
                msp.add_line((x + dx, y - 6), (x + dx, y + 6))
                msp.add_line((x + dx, y + 6), (x + dx + 2, y + 7))

        return [add]

    s, _ = make(tmp_path, [Spec("1", 10500.0), Spec("2", 11900.0)], extra=ex)
    sheet = s.composer.compose(s.bridge("BR_1"))
    assert sheet.facts["symbol_source"] == "SOURCE_DEFAULT_LAYER_CLUSTER"
    assert s.composer.compose(s.bridge("BR_2")).facts["symbol_source"] == "TEMPLATE_MARKER"


def test_a_stroke_across_the_track_on_a_track_layer_is_not_a_track(tmp_path):
    def ex(plan):
        def add(doc, msp, p):
            ox, oy = p.offset
            doc.layers.add("Spare Track")
            msp.add_line((ox + 650, oy - 30), (ox + 652, oy + 30), dxfattribs={"layer": "Spare Track"})

        return [add]

    s, _ = make(tmp_path, [Spec("1", 10500.0)], extra=ex)
    sheet = s.composer.compose(s.bridges[0])
    assert sheet.counts["cross_lines_dropped"] == 1


def test_missing_gradient_is_flagged_never_invented(tmp_path):
    p = tmp_path / "plan.dxf"
    build(Plan([Spec("1", 10500.0)]), p)
    s = Session(read_drawing(p), P)
    sheet = s.composer.compose(s.bridges[0])
    assert any("NOT AVAILABLE" in t.text for t in sheet.texts)
    assert sheet.facts["gradient"] == []
    assert not [c for c in validate_facts(sheet, s.bridges[0]) if c["check"] == "GRADIENT_SHOWN"][0]["ok"]


def test_derived_level_shows_its_working(tmp_path):
    s, _ = make(tmp_path, [Spec("1", 10500.0)])
    sheet = s.composer.compose(s.bridges[0])
    d = sheet.facts["levels_derived"][0]
    assert d["level"] == pytest.approx(701.0)  # halfway along 700 to 702
    assert "700.0" in d["how"] and "10700" in d["how"]


def test_validator_reads_the_file_and_catches_overlap(tmp_path):
    s, _ = make(tmp_path, [Spec("1", 10500.0)])
    sheet = s.composer.compose(s.bridges[0])
    t = sheet.texts[0]
    sheet.texts.append(type(t)(t.x, t.y, t.h, t.text, t.layer, t.align))
    doc = sheet_to_doc(sheet, s.composer.tpl)
    p = tmp_path / "o.dxf"
    doc.saveas(p)
    res = {c["check"]: c for c in validate_file(p, sheet, [])}
    assert not res["NO_TEXT_OVERLAP"]["ok"]


def test_validator_catches_another_bridge_named_on_the_sheet(tmp_path):
    s, _ = make(tmp_path, [Spec("1", 10500.0)])
    sheet = s.composer.compose(s.bridges[0])
    t = sheet.texts[0]
    sheet.texts.append(type(t)(t.x, t.y + 500, t.h, "BR.NO.99 AT CH 1", t.layer))
    p = tmp_path / "o.dxf"
    sheet_to_doc(sheet, s.composer.tpl).saveas(p)
    res = {c["check"]: c for c in validate_file(p, sheet, ["99"])}
    assert not res["NO_OTHER_BRIDGE_TEXT"]["ok"]


def test_batch_writes_validated_plans(tmp_path):
    specs = [Spec(str(i), 10500.0 + i * 500) for i in range(3)]
    s, _ = make(tmp_path, specs)
    r = export_all(s, tmp_path / "out", workers=1)
    root = Path(r["root"])
    m = json.loads((root / "manifest.json").read_text())
    assert r["summary"]["extracts_failed"] == 0
    for e in m["extracts"]:
        key = e["bridge_key"]
        for f in ("png", "svg", "pdf", "dxf"):
            assert (root / "keyplans" / key / f"{key}.{f}").stat().st_size > 0
        assert e["validation"] in ("PASSED", "NEEDS_REVIEW")
        doc = ezdxf.readfile(root / "keyplans" / key / f"{key}.dxf")
        assert not overlap_pairs(text_boxes(doc), shrink=e["scale"] / 1000.0 * 0.25)


def test_text_width_is_measured_not_guessed():
    assert text_width("WWWW", 2.0) > text_width("iiii", 2.0) * 2


def test_template_is_data():
    from bridge_keyplan.keyplan import load_template

    t = load_template()
    assert t["page"]["width"] > t["page"]["height"]
    assert set(t["regions"]) >= {"top_strip", "bottom_strip", "grade_row"}
