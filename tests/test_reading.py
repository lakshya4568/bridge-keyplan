import ezdxf
import pytest

from bridge_keyplan.dxfstream import read_drawing
from bridge_keyplan.profile import load_profile
from bridge_keyplan.semantics import describe, normalize_id, read_chainages, read_ids, read_row
from bridge_keyplan.textlines import build_text_lines

P = load_profile()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("CL OF BR.NO.75 AT CH: 53460.910m", ["75"]),
        ("CL OF BR. NO. O2 AT CH: 849", ["2"]),
        ("CL OF BR.NO.31AT CH: 26190m", ["31"]),
        ("CL OF BR.NO.117A (RUB) AT", ["117A"]),
        ("Br.No.142  AT KM: 98/679", ["142"]),
        ("Bridge No. 12", ["12"]),
        ("BRIDGE NO:7B", ["7B"]),
        ("RUB-5A", ["5A"]),
        ("Curve No- 39", []),
        ("LC.NO.08", []),
    ],
)
def test_identifiers(text, expected):
    assert read_ids(text, P)[0] == expected


def test_id_normalisation_is_one_identity():
    assert normalize_id("02") == normalize_id("2") == normalize_id("O2")
    assert normalize_id("02A") != normalize_id("2")


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("AT CH: 53460.910m", 53460.91),
        ("AT KM: 98/679", 98679.0),
        ("KM: 116/637.50", 116637.5),
        ("CH: 12+345.60", 12345.6),
        ("CH: 421 99.747m", 42199.747),
    ],
)
def test_chainage_forms(text, value):
    assert read_chainages(text, P)[0].value == pytest.approx(value)


def test_existing_and_proposed_chainage_are_told_apart():
    found = read_chainages("CH: 41216.071 m, PRO CH: 41225.0m", P)
    assert [c.proposed for c in found] == [False, True]


def test_description():
    d = describe(
        ["CL OF BR.NO.9 AT CH: 7964.316m", "SPAN: 1x2.44m STONE ARCH,BL: 718.660,HFL:720.010", "PRO.TO BE EXTENDED AS"], P
    )
    assert d.span == "1X2.44M"
    assert d.construction == "STONE ARCH"
    assert d.levels["HFL"] == 720.01
    assert d.status == "PROPOSED"


def test_keyword_needs_location_to_count():
    assert read_row("ROAD UNDER BRIDGE", P).chainages == []


def test_fragments_on_one_baseline_join_in_reading_order(tmp_path):
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # written out of order on purpose, at an angle
    msp.add_text("CH: 100.5m", dxfattribs={"height": 10, "rotation": 37, "insert": (79.9, 60.2)})
    msp.add_text("CL OF BR.NO.3 AT", dxfattribs={"height": 10, "rotation": 37, "insert": (0, 0)})
    msp.add_text("OTHER ROW", dxfattribs={"height": 10, "rotation": 37, "insert": (-20, 30)})
    doc.saveas(tmp_path / "t.dxf")
    lines = build_text_lines(read_drawing(tmp_path / "t.dxf"))
    texts = {ln.text for ln in lines}
    assert "CL OF BR.NO.3 AT CH: 100.5m" in texts
    assert "OTHER ROW" in texts


def test_labels_at_nearby_angles_do_not_cross_join(tmp_path):
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    for i in range(30):
        msp.add_text(f"A{i}", dxfattribs={"height": 10, "rotation": 100 + i * 0.2, "insert": (i * 500, 0)})
    doc.saveas(tmp_path / "t.dxf")
    lines = build_text_lines(read_drawing(tmp_path / "t.dxf"))
    assert len(lines) == 30
    for ln in lines:
        rec = ln.recs[0]
        assert ln.rotation == pytest.approx(read_drawing(tmp_path / "t.dxf").texts[rec].rotation, abs=0.3)


def test_nested_rotated_block_text_lands_in_world_coordinates(tmp_path):
    doc = ezdxf.new("R2010")
    inner = doc.blocks.new("INNER")
    inner.add_text("BR.NO.5", dxfattribs={"height": 2, "insert": (10, 0)})
    outer = doc.blocks.new("OUTER")
    outer.add_blockref("INNER", (0, 0), dxfattribs={"rotation": 90})
    doc.modelspace().add_blockref("OUTER", (100, 200), dxfattribs={"rotation": 90, "xscale": 2, "yscale": 2})
    doc.saveas(tmp_path / "t.dxf")
    m = read_drawing(tmp_path / "t.dxf")
    t = next(t for t in m.texts if t.text == "BR.NO.5")
    assert (t.x, t.y) == pytest.approx((80, 200))
    assert t.height == pytest.approx(4)


def test_hidden_layers_and_paper_space_are_respected(tmp_path):
    doc = ezdxf.new("R2010")
    doc.layers.add("OFF").off()
    msp = doc.modelspace()
    msp.add_line((0, 0), (1, 1), dxfattribs={"layer": "OFF"})
    doc.paperspace().add_text("BR.NO.1", dxfattribs={"height": 1})
    doc.saveas(tmp_path / "t.dxf")
    m = read_drawing(tmp_path / "t.dxf")
    assert not m.layer_visible()[[ly.name for ly in m.layers].index("OFF")]
    assert not m.texts


def test_source_file_is_not_modified(tmp_path):
    doc = ezdxf.new("R2010")
    doc.modelspace().add_line((0, 0), (1, 1))
    p = tmp_path / "t.dxf"
    doc.saveas(p)
    before = p.read_bytes()
    read_drawing(p)
    assert p.read_bytes() == before
