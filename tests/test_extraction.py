import json
import math
from pathlib import Path

import ezdxf
import numpy as np
import pytest
import shapely
from factory import Plan, Spec, build

from bridge_keyplan.clip import _Box, arc_intervals, clip_document, clip_vertices
from bridge_keyplan.dxfstream import read_drawing
from bridge_keyplan.frame import Frame, compute_frame
from bridge_keyplan.pipeline import Session, _init_worker, _slim, drawing_id, export_all, export_one
from bridge_keyplan.profile import load_profile
from bridge_keyplan.render import add_marks, render_frame
from bridge_keyplan.subdoc import SubdocBuilder

P = load_profile()


def frame(angle=0.0, anchor=(0.0, 0.0), box=(-100, -50, 100, 50)):
    return Frame(list(anchor), angle, *box, "test")


def in_frame(fr, x, y, tol=1e-6):
    u, v = fr.to_local(np.array([[x, y]]))[0]
    return fr.u0 - tol <= u <= fr.u1 + tol and fr.v0 - tol <= v <= fr.v1 + tol


@pytest.mark.parametrize("angle", [0, 17, 90, 133])
def test_frame_transform_round_trip(angle):
    fr = frame(angle, (1234.5, -987.6))
    pts = np.array([[1.0, 2.0], [-50.0, 7.5], [1234.5, -987.6]])
    assert np.allclose(fr.to_wcs(fr.to_local(pts)), pts)


def test_alignment_frame_puts_the_tangent_on_the_x_axis():
    fr = frame(30.0)
    t = np.array([[math.cos(math.radians(30)), math.sin(math.radians(30))]])
    u, v = fr.to_local(t)[0]
    assert v == pytest.approx(0, abs=1e-9) and u == pytest.approx(1)


def test_straight_polyline_crossing_is_cut_at_the_edges():
    fr = frame()
    runs = clip_vertices(_Box(fr), [(-5000, 0, 0), (5000, 0, 0)], False)
    assert len(runs) == 1
    assert runs[0][0][0] == pytest.approx(-100) and runs[0][-1][0] == pytest.approx(100)


def test_polyline_leaving_and_returning_makes_two_pieces():
    fr = frame()
    verts = [(-200, 0, 0), (0, 0, 0), (0, 500, 0), (50, 500, 0), (50, 0, 0), (200, 0, 0)]
    assert len(clip_vertices(_Box(fr), verts, False)) == 2


@pytest.mark.parametrize("bulge", [0.3, -0.3, 0.9, -1.2])
def test_cut_bulge_stays_on_the_original_circle(bulge):
    fr = frame(box=(-40, -300, 40, 300))
    p0, p1 = (-120.0, 0.0), (120.0, 0.0)
    from bridge_keyplan.clip import _bulge_arc

    cx, cy, r, _, _ = _bulge_arc(p0, p1, bulge)
    runs = clip_vertices(_Box(fr), [(*p0, bulge), (*p1, 0.0)], False)
    assert runs
    for run in runs:
        for (x0, y0, b), (x1, y1, _) in zip(run, run[1:], strict=False):
            assert abs(b) > 1e-6
            assert math.hypot(x0 - cx, y0 - cy) == pytest.approx(r)
            assert math.hypot(x1 - cx, y1 - cy) == pytest.approx(r)
            c2, d2, r2, *_ = _bulge_arc((x0, y0), (x1, y1), b)
            assert (c2, d2, r2) == pytest.approx((cx, cy, r), rel=1e-6, abs=1e-5)
            assert abs(x0) <= 40 + 1e-6 and abs(x1) <= 40 + 1e-6


def test_circle_crossing_one_edge_becomes_one_arc():
    fr = frame(box=(-100, -100, 50, 100))
    parts = arc_intervals(_Box(fr), 0.0, 0.0, 80.0, 0.0, 2 * math.pi)
    swept = sum(b - a for a, b in parts)
    expected = 2 * math.pi - 2 * math.acos(50 / 80)
    assert swept == pytest.approx(expected)


def test_rotated_frame_clips_on_true_geometry_not_bounding_box():
    fr = frame(45.0, box=(-10, -10, 10, 10))
    # inside the frame's bounding box, outside the frame itself
    assert not in_frame(fr, 12, 12)
    assert _Box(fr).clip_segment((12, 12), (13, 11)) is None


def doc_with(*adders):
    doc = ezdxf.new("R2010")
    for fn in adders:
        fn(doc.modelspace())
    return doc


def test_long_line_is_trimmed_not_copied():
    doc = doc_with(lambda m: m.add_line((-9000, 0), (9000, 0)))
    r = clip_document(doc, frame())
    e = list(doc.modelspace())[0]
    assert abs(e.dxf.start.x) == pytest.approx(100) and abs(e.dxf.end.x) == pytest.approx(100)
    assert r.trimmed == 1


def test_trimmed_arc_stays_an_arc():
    doc = doc_with(lambda m: m.add_circle((0, 0), 80))
    clip_document(doc, frame(box=(-100, -100, 50, 100)))
    kinds = {e.dxftype() for e in doc.modelspace()}
    assert kinds == {"ARC"}


def test_text_is_never_cut_it_stays_or_goes_whole():
    doc = doc_with(
        lambda m: m.add_text("KEEP ME", dxfattribs={"insert": (90, 0), "height": 30}),
        lambda m: m.add_text("DROP ME", dxfattribs={"insert": (500, 0), "height": 30}),
    )
    clip_document(doc, frame())
    assert [t.dxf.text for t in doc.modelspace().query("TEXT")] == ["KEEP ME"]


def test_block_inside_stays_a_block_and_crossing_block_is_exploded_and_cut():
    doc = ezdxf.new("R2010")
    blk = doc.blocks.new("SYM")
    blk.add_line((-30, 0), (30, 0))
    msp = doc.modelspace()
    msp.add_blockref("SYM", (0, 0))
    msp.add_blockref("SYM", (95, 20))
    r = clip_document(doc, frame())
    assert r.exploded == 1
    assert len(msp.query("INSERT")) == 1
    assert max(e.dxf.end.x for e in msp.query("LINE")) <= 100 + 1e-6


def test_hatch_crossing_the_frame_is_cut_to_it():
    doc = ezdxf.new("R2010")
    h = doc.modelspace().add_hatch()
    h.paths.add_polyline_path([(0, -10), (300, -10), (300, 10), (0, 10)], is_closed=True)
    clip_document(doc, frame())
    pts = [v for p in h.paths for v in p.vertices]
    assert max(v[0] for v in pts) <= 100 + 1e-6


def test_every_kept_entity_traces_to_a_source_handle():
    doc = doc_with(lambda m: m.add_line((-9000, 0), (9000, 0)), lambda m: m.add_circle((0, 0), 20))
    sources = [e.dxf.handle for e in doc.modelspace()]
    r = clip_document(doc, frame())
    assert set(r.trace) == set(sources)
    for e in doc.modelspace():
        assert e.get_xdata("KEYPLAN_TRACE")


@pytest.fixture
def session(tmp_path):
    specs = [Spec(str(i + 1), 10500.0 + i * 500) for i in range(4)]
    path = tmp_path / "plan.dxf"
    build(Plan(specs, curve=True, rotate=33), path)
    return Session(read_drawing(path), P)


def test_subdoc_has_original_handles_and_loads_clean(session):
    b = session.bridges[0]
    fr = session.frame(b)
    srcs = session.entities_in(fr)
    builder = SubdocBuilder(session.model)
    doc, aud = builder.load(srcs)
    builder.close()
    assert not aud.errors
    assert {e.dxf.handle for e in doc.modelspace()} == {session.model.ent_handle[i] for i in srcs}


def test_frame_holds_the_label_and_leader(session):
    from bridge_keyplan.pipeline import check_frame

    for b in session.bridges:
        fr = session.frame(b)
        checks = {c["check"]: c["ok"] for c in check_frame(b, fr, session)}
        assert checks["ANCHOR_IN_FRAME"] and checks["LABEL_IN_FRAME"] and checks["LEADER_IN_FRAME"]


def test_neighbour_context_stops_short_of_the_next_bridge(tmp_path):
    specs = [Spec("1", 11000.0, side=1), Spec("2", 11120.0, side=-1)]
    p = tmp_path / "plan.dxf"
    build(Plan(specs), p)
    s = Session(read_drawing(p), P)
    free = Session(read_drawing(p), P)
    free.bridges = [free.bridges[0]]
    close = compute_frame(s.bridges[0], s.analysis, s.model, P, s.bridges)
    alone = compute_frame(free.bridges[0], free.analysis, free.model, P, free.bridges)
    assert close.u1 < alone.u1  # the page aspect keeps the width; the frame moves away from the neighbour


def test_render_clips_a_sheet_long_track_in_every_format(session, tmp_path):
    b = session.bridges[1]
    fr = session.frame(b, "alignment")
    builder = SubdocBuilder(session.model)
    doc, _ = builder.load(session.entities_in(fr))
    add_marks(doc, b, fr, 5.0)
    out = {f: tmp_path / f"x.{f}" for f in ("png", "svg", "pdf")}
    sizes = render_frame(doc, fr, out)
    builder.close()
    assert all(n > 100 for n in sizes.values())
    assert out["svg"].read_text("utf-8").startswith(("<svg", "<?xml"))
    assert out["pdf"].read_bytes()[:4] == b"%PDF"
    assert out["png"].read_bytes()[:4] == b"\x89PNG"


@pytest.mark.parametrize(("theme", "pixel"), [("light", (255, 255, 255)), ("dark", (0, 0, 0))])
def test_theme_sets_the_page_background(session, tmp_path, theme, pixel):
    from PIL import Image

    b = session.bridges[0]
    fr = session.frame(b)
    builder = SubdocBuilder(session.model)
    doc, _ = builder.load(session.entities_in(fr))
    add_marks(doc, b, fr, 5.0)
    out = tmp_path / "x.png"
    render_frame(doc, fr, {"png": out}, theme=theme, dpi=60)
    builder.close()
    assert Image.open(out).convert("RGB").getpixel((2, 2)) == pixel


def test_small_label_keeps_its_own_text_in_the_frame(tmp_path):
    from bridge_keyplan.pipeline import check_frame

    specs = [Spec("1", 10800.0), Spec("2", 11600.0)]
    p = tmp_path / "plan.dxf"
    build(Plan(specs), p)
    s = Session(read_drawing(p), P)
    b = s.bridges[0]
    s.analysis.summary["text_height_median"] = 5.0
    far = s.analysis.lines[b.label_row_ids[0]]
    far.height = 0.5  # a row far smaller than the drawing's usual text
    fr = s.frame(b)
    assert {c["check"]: c["ok"] for c in check_frame(b, fr, s)}["LABEL_IN_FRAME"]


def test_batch_export_end_to_end(session, tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setenv("BRIDGE_KEYPLAN_CACHE", str(tmp_path / "cache"))
    r = export_all(session, out, workers=1, cache=tmp_path / "cache", mode="crop")
    s = r["summary"]
    assert s["extracts_ok"] == len(session.bridges) and s["extracts_failed"] == 0
    root = Path(r["root"])
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["source"]["sha256"] == session.model.sha256
    for ex in manifest["extracts"]:
        assert ex["dxf_check"]["audit_errors"] == 0
        assert ex["dxf_check"]["vertices_outside_frame"] == 0
        folder = root / "keyplans" / ex["bridge_key"]
        for f in ("png", "svg", "pdf", "dxf"):
            assert (folder / f"{ex['bridge_key']}.{f}").stat().st_size > 0
        doc = ezdxf.readfile(folder / f"{ex['bridge_key']}.dxf")
        poly = shapely.Polygon(ex["frame"]["corners_wcs"])
        track = [e for e in doc.modelspace() if e.dxftype() == "LWPOLYLINE" and e.dxf.layer == "ZZ-RAIL-01"]
        assert track
        for e in track:
            ring = shapely.LineString([(p[0], p[1]) for p in e.get_points("xy")])
            assert poly.buffer(1e-3).contains(ring)
    assert (root / "index" / "bridges.csv").exists() and (root / "review-report.json").exists()
    with pytest.raises(FileExistsError):
        export_all(session, out, workers=1, cache=tmp_path / "cache", mode="crop")


def test_one_bad_extract_does_not_stop_the_batch(session, tmp_path):
    slim = tmp_path / "w.pkl"
    import pickle

    slim.write_bytes(pickle.dumps(_slim(session.model)))
    _init_worker(str(slim))
    b = session.bridges[0]
    job = {
        "bridge": b,
        "frame": session.frame(b),
        "srcs": [10**9],
        "height": 5.0,
        "folder": str(tmp_path / "k"),
        "formats": ("png",),
        "theme": "light",
        "dpi": 60,
    }
    r = export_one(job)
    assert r["ok"] is False and r["errors"]


def test_overrides_survive_a_new_session(session, tmp_path):
    key = session.bridges[0].key
    b = session.set_override(key, {"chainage": 12345.0})
    assert b.review_status == "USER_MODIFIED"
    again = Session(session.model, P, session.overrides)
    assert again.bridge(key).chainage == 12345.0
    assert again.bridge(key).review_status == "USER_MODIFIED"


def test_rejected_bridge_is_not_exported(session, tmp_path):
    key = session.bridges[0].key
    session.set_override(key, {"review_status": "REJECTED"})
    r = export_all(session, tmp_path / "o", formats=("png",), workers=1, cache=tmp_path / "c", mode="crop")
    root = Path(r["root"])
    assert not (root / "keyplans" / key).exists()
    assert drawing_id(session.model) in str(root)
