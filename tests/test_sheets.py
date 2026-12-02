"""Sheets of a drawing set, the parts of a sheet, and the DXF files they are cut out as."""

from __future__ import annotations

import json
import math

import ezdxf
import numpy as np
import pytest

from bridge_keyplan.dxfstream import read_drawing
from bridge_keyplan.dxfview import DxfView
from bridge_keyplan.sheets import (
    _hits,
    coverage,
    entities_by_part,
    entities_in,
    find_sheets,
    load_words,
    segment_sheet,
    write_dxf,
)

W, H = 1000.0, 700.0  # a sheet
GAP = 1100.0  # from one sheet to the next
OFFSET = (500000.0, 2000000.0)


def _text(msp, s, x, y, layer, h=2.5):
    msp.add_text(s, height=h, dxfattribs={"layer": layer}).set_placement((x, y))


def _rect(msp, x0, y0, x1, y1, layer, lines=False):
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if lines:  # a frame drawn as four lines, not one outline
        for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
            msp.add_line(a, b, dxfattribs={"layer": layer})
    else:
        msp.add_lwpolyline(corners, close=True, dxfattribs={"layer": layer})


def build_sheet(msp, ox: float, oy: float, number: int, *, lines: bool = False) -> None:
    """One sheet: a plan, a long section, a key plan, a legend and a title block, each standing clear of the others, and a
    long outline that runs beside the key plan and the title block and would join them if it were allowed to."""
    _rect(msp, ox, oy, ox + W, oy + H, "SHEET OUT", lines)
    _rect(msp, ox + 10, oy + 10, ox + W - 10, oy + H - 10, "SHEET IN", lines)
    # the plan: a bundle of curving tracks with short cross lines and labels among them
    for t in range(12):
        msp.add_lwpolyline(
            [(ox + 60 + i * 8, oy + 500 + t * 4 + 40 * math.sin(i / 9)) for i in range(70)], dxfattribs={"layer": "TRACK"}
        )
    for i in range(25):
        msp.add_line((ox + 80 + i * 22, oy + 470), (ox + 80 + i * 22, oy + 560), dxfattribs={"layer": "BLDG"})
    for i in range(14):
        _text(msp, f"BR.NO.{i + 1}", ox + 90 + i * 40, oy + 530, "NOTE")
    # the long section: ruled rows and numbers, on layers named for a profile
    for y in (300, 270, 240, 210):
        msp.add_line((ox + 60, oy + y), (ox + 640, oy + y), dxfattribs={"layer": "SURVEY-Profile-Band"})
    for i in range(30):
        msp.add_line((ox + 60 + i * 20, oy + 210), (ox + 60 + i * 20, oy + 300), dxfattribs={"layer": "SURVEY-Profile-Ordinate"})
        _text(msp, f"{100 + i}.{i % 10}", ox + 62 + i * 20, oy + 220, "SURVEY-Profile-Level")
    # the key plan: a box with a small plan and its name
    _rect(msp, ox + 700, oy + 480, ox + 980, oy + 680, "KP")
    msp.add_lwpolyline([(ox + 720 + i * 12, oy + 560 + 30 * math.sin(i / 4)) for i in range(20)], dxfattribs={"layer": "KP"})
    for i in range(10):
        _text(msp, f"STN {chr(65 + i)}", ox + 720 + i * 24, oy + 600, "KP")
    _text(msp, "KEY PLAN", ox + 800, oy + 490, "KP")
    for i in range(8):
        _text(msp, f"HALT {i}", ox + 720 + i * 30, oy + 640, "KP")
    # the title block: a ruled table of the words a title block holds
    _rect(msp, ox + 700, oy + 20, ox + 980, oy + 220, "TB")
    for k in range(1, 5):
        msp.add_line((ox + 700, oy + 20 + k * 40), (ox + 980, oy + 20 + k * 40), dxfattribs={"layer": "TB"})
        msp.add_line((ox + 700 + k * 56, oy + 20), (ox + 700 + k * 56, oy + 220), dxfattribs={"layer": "TB"})
    for i, word in enumerate(
        ("DRAWN", "CHECKED", "SCALE :-", "DATE :-", "TITLE :-", "DIVISION", f"SHEET NO. {number:02d}", "RAILWAY")
    ):
        _text(msp, word, ox + 706 + (i % 4) * 56, oy + 30 + (i // 4) * 80, "TB")
    for i in range(8):
        _text(msp, f"R{i}", ox + 706 + (i % 4) * 56, oy + 70 + (i // 4) * 80, "TB")
    # the legend: a ruled box whose heading is spread out
    _rect(msp, ox + 60, oy + 20, ox + 400, oy + 110, "LG")
    for k in range(1, 6):
        msp.add_line((ox + 60, oy + 20 + k * 15), (ox + 400, oy + 20 + k * 15), dxfattribs={"layer": "LG"})
    for k in range(1, 3):
        msp.add_line((ox + 60 + k * 100, oy + 20), (ox + 60 + k * 100, oy + 110), dxfattribs={"layer": "LG"})
    _text(msp, "L  E  G  E  N  D  S", ox + 190, oy + 112, "LG", 3.0)
    for i in range(8):
        _text(msp, f"Tube well shown as {i}", ox + 64, oy + 24 + i * 10, "LG")
    # a long outline beside the key plan and the title block, one piece, as drafters draw a container
    msp.add_lwpolyline([(ox + 695, oy + 20), (ox + 695, oy + 680)], dxfattribs={"layer": "SHEET IN"})


@pytest.fixture(scope="module")
def drawing(tmp_path_factory):
    path = tmp_path_factory.mktemp("sheets") / "set.dxf"
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    for n in range(3):
        build_sheet(msp, OFFSET[0] + n * GAP, OFFSET[1], n + 1)
    doc.saveas(path)
    return path, read_drawing(path)


def test_the_sheets_are_found_numbered_and_in_reading_order(drawing):
    _, model = drawing
    sheets = find_sheets(DxfView(model))
    assert [s.number for s in sheets] == ["1", "2", "3"] and [s.index for s in sheets] == [1, 2, 3]
    for n, s in enumerate(sheets):
        assert s.box == pytest.approx((OFFSET[0] + n * GAP, OFFSET[1], OFFSET[0] + n * GAP + W, OFFSET[1] + H))
        assert s.inner == pytest.approx((s.box[0] + 10, s.box[1] + 10, s.box[2] - 10, s.box[3] - 10))  # the drawing area
        assert s.frames == 2 and s.content > 150


def test_frames_drawn_as_four_lines_are_frames_too(tmp_path):
    doc = ezdxf.new("R2010")
    for n in range(2):
        build_sheet(doc.modelspace(), OFFSET[0] + n * GAP, OFFSET[1], n + 1, lines=True)
    doc.saveas(tmp_path / "lines.dxf")
    sheets = find_sheets(DxfView(read_drawing(tmp_path / "lines.dxf")))
    assert [s.number for s in sheets] == ["1", "2"]
    assert sheets[0].box == pytest.approx((OFFSET[0], OFFSET[1], OFFSET[0] + W, OFFSET[1] + H))


def test_an_enclosure_round_all_the_sheets_is_not_the_sheet(tmp_path):
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    for n in range(3):
        build_sheet(msp, OFFSET[0] + n * GAP, OFFSET[1], n + 1)
    _rect(msp, OFFSET[0] - 50, OFFSET[1] - 50, OFFSET[0] + 2 * GAP + W + 50, OFFSET[1] + H + 50, "ALL")
    doc.saveas(tmp_path / "set.dxf")
    assert len(find_sheets(DxfView(read_drawing(tmp_path / "set.dxf")))) == 3


def test_a_drawing_with_no_frame_is_one_sheet(tmp_path):
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    for i in range(80):
        msp.add_line((OFFSET[0] + i, OFFSET[1]), (OFFSET[0] + i + 5, OFFSET[1] + 20), dxfattribs={"layer": "A"})
    doc.saveas(tmp_path / "bare.dxf")
    (sheet,) = find_sheets(DxfView(read_drawing(tmp_path / "bare.dxf")))
    assert sheet.number is None and sheet.index == 1


def test_a_sheet_is_cut_out_whole_and_reads_back_the_same(drawing, tmp_path):
    path, model = drawing
    view = DxfView(model)
    first = find_sheets(view)[0]
    srcs = entities_in(view, first.box, tol=1.0)
    out = tmp_path / "sheet_1.dxf"
    assert write_dxf(model, srcs, out) > 1000
    back = read_drawing(out)
    x0, y0, x1, y1 = first.box
    inside = (view.x0 >= x0 - 1) & (view.x1 <= x1 + 1) & (view.y0 >= y0 - 1) & (view.y1 <= y1 + 1)
    assert back.n_prims == int(inside.sum())  # exactly what the frame holds: nothing lost, nothing from the next sheet
    assert len(back.texts) == int(((view.tx >= x0) & (view.tx <= x1) & (view.ty >= y0) & (view.ty <= y1)).sum())
    assert max(back.xy[:, 0]) <= x1 + 1 and min(back.xy[:, 0]) >= x0 - 1


def test_a_sheet_splits_into_its_parts_and_each_is_named(drawing):
    _, model = drawing
    view = DxfView(model)
    sheet = find_sheets(view)[1]
    parts = segment_sheet(view, sheet)
    assert sorted(p.kind for p in parts) == ["key_plan", "l_section", "legend", "plan", "title_block"]
    by = {p.kind: p for p in parts}
    assert coverage(view, sheet, parts)["share"] == 1.0  # every visible item is in a part
    x0, y0, x1, y1 = sheet.box
    assert by["plan"].box[1] > y0 + 450 and by["plan"].box[2] < x0 + 700  # above the section, left of the key plan
    assert by["l_section"].evidence["profile_layer_share"] >= 0.9  # named from its layers
    assert by["key_plan"].evidence["words"] == ["key plan"] and by["key_plan"].box[0] >= x0 + 700
    assert len(by["title_block"].evidence["words"]) >= 3 and by["title_block"].box[1] < y0 + 100
    assert by["legend"].evidence["words"] == ["legend"]  # "L  E  G  E  N  D  S" is the word, spread out
    assert by["plan"].shape is not None and by["plan"].shape.contains(by["plan"].shape.representative_point())


def test_a_few_labels_beside_a_big_part_are_folded_into_it(tmp_path):
    """Structure labels stand over a long section apart from it; eighteen strokes are not a part of their own."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    build_sheet(msp, OFFSET[0], OFFSET[1], 1)
    for i in range(18):  # unruled strokes a little above the plan's curve, apart from it
        msp.add_line(
            (OFFSET[0] + 300 + i * 2, OFFSET[1] + 580), (OFFSET[0] + 303 + i * 2, OFFSET[1] + 592), dxfattribs={"layer": "NOTE"}
        )
    doc.saveas(tmp_path / "one.dxf")
    view = DxfView(read_drawing(tmp_path / "one.dxf"))
    (sheet,) = find_sheets(view)
    parts = segment_sheet(view, sheet)
    assert sorted(p.kind for p in parts) == ["key_plan", "l_section", "legend", "plan", "title_block"]
    plan = next(p for p in parts if p.kind == "plan")
    assert plan.evidence["folded_in"] == 1 and plan.items >= 51 + 18 and plan.box[3] >= OFFSET[1] + 590
    assert coverage(view, sheet, parts)["share"] == 1.0


def test_a_long_outline_does_not_join_the_boxes_beside_it(drawing):
    """The outline runs along both the key plan and the title block; if it joined them they would be one block."""
    _, model = drawing
    view = DxfView(model)
    sheet = find_sheets(view)[0]
    kinds = [p.kind for p in segment_sheet(view, sheet)]
    assert "key_plan" in kinds and "title_block" in kinds and not any("+" in k for k in kinds)


def test_the_parts_of_a_sheet_share_no_entity(drawing):
    _, model = drawing
    view = DxfView(model)
    sheet = find_sheets(view)[2]
    parts = segment_sheet(view, sheet)
    owned = entities_by_part(view, parts)
    flat = [e for ids in owned for e in ids]
    assert len(flat) == len(set(flat)) and all(ids for ids in owned)
    inside = set(entities_in(view, sheet.box, tol=1.0))
    assert set(flat) <= inside  # nothing from another sheet


def test_words_are_matched_with_their_spacing_ignored():
    assert _hits(["legend"], "l  e  g  e  n  d  s :-", "legends:-") == ["legend"]
    assert _hits(["key plan"], "keyplan", "keyplan") == ["key plan"]
    assert _hits(["notes"], "tube well", "tubewell") == []


def test_the_words_live_in_the_profile_and_the_engine_names_no_drawing():
    words = load_words()
    assert {"key_plan", "l_section", "title_block", "legend", "notes"} <= set(words["parts"])
    assert np.isclose(words["limits"]["gap_text_heights"], 1.4)


def test_the_sheets_command_cuts_a_sheet_and_each_part_out(drawing, tmp_path, monkeypatch, capsys):
    from bridge_keyplan.cli import main

    path, _ = drawing
    monkeypatch.setenv("BRIDGE_KEYPLAN_CACHE", str(tmp_path / "cache"))
    assert main(["sheets", str(path)]) == 0
    assert "3 sheet(s)" in capsys.readouterr().out
    assert main(["sheets", str(path), "--sheet", "2", "--out", str(tmp_path / "out"), "--no-pictures"]) == 0
    (folder,) = (tmp_path / "out").glob("*/sheet_2")
    record = json.loads((folder / "parts.json").read_text("utf-8"))
    assert record["sheet"] == "2" and record["coverage"]["share"] == 1.0
    assert sorted(p["kind"] for p in record["parts"]) == ["key_plan", "l_section", "legend", "plan", "title_block"]
    cut = read_drawing(folder / "sheet_2.dxf")
    assert cut.n_prims > 50 and min(cut.xy[:, 0]) >= OFFSET[0] + GAP - 1  # sheet 2 only
    for part in record["parts"]:
        assert read_drawing(folder / part["file"]).n_prims > 0  # each part is a real DXF of its own
    assert main(["sheets", str(path), "--sheet", "9", "--out", str(tmp_path / "out")]) == 1
