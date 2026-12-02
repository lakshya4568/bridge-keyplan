"""The DXF view: what a window of the parsed drawing holds at a zoom, and the block it travels in."""

from __future__ import annotations

import math
import time

import ezdxf
import numpy as np
import pytest
from factory import Plan, Spec, build
from fastapi.testclient import TestClient

from bridge_keyplan import dxfview
from bridge_keyplan.dxfstream import ENTITY_KINDS, READ_KINDS, read_drawing
from bridge_keyplan.dxfview import DxfView, decode, encode
from bridge_keyplan.server import create_app

OX, OY = 500000.0, 2000000.0  # far from the origin, as real drawings are


def _doc():
    doc = ezdxf.new("R2010", setup=True)
    doc.header["$INSUNITS"] = 6
    doc.layers.add("RED", color=1)
    doc.layers.add("GREEN", color=3)
    doc.layers.add("HIDDEN", color=5).off()
    return doc


@pytest.fixture(scope="module")
def view(tmp_path_factory) -> DxfView:
    path = tmp_path_factory.mktemp("dxf") / "view.dxf"
    doc = _doc()
    msp = doc.modelspace()
    msp.add_line((OX, OY), (OX + 1000, OY), dxfattribs={"layer": "RED"})  # long, red by layer
    msp.add_line((OX, OY + 10), (OX + 1000, OY + 10), dxfattribs={"layer": "RED", "color": 5})  # blue by itself
    msp.add_line((OX + 500, OY + 20), (OX + 500.2, OY + 20), dxfattribs={"layer": "GREEN"})  # a fifth of a unit
    wave = [(OX + i * 2.5, OY + 50 + math.sin(i / 20)) for i in range(400)]
    msp.add_lwpolyline(wave, dxfattribs={"layer": "GREEN"})  # 400 vertices, wiggling by a unit
    msp.add_circle((OX + 300, OY + 100), 25, dxfattribs={"layer": "GREEN"})
    msp.add_line((OX + 100, OY + 200), (OX + 400, OY + 200), dxfattribs={"layer": "HIDDEN"})
    msp.add_point((OX + 50, OY + 300), dxfattribs={"layer": "RED"})
    msp.add_text("KM 12", height=5, rotation=30, dxfattribs={"layer": "RED"}).set_placement((OX + 100, OY + 400))
    msp.add_text("tiny", height=0.5, dxfattribs={"layer": "RED"}).set_placement((OX + 110, OY + 420))
    msp.add_mtext("Line one\\PLine two", dxfattribs={"layer": "GREEN", "char_height": 3, "insert": (OX + 200, OY + 400)})
    hatch = msp.add_hatch(color=2, dxfattribs={"layer": "GREEN"})
    hatch.paths.add_polyline_path([(OX + 600, OY + 100), (OX + 650, OY + 100), (OX + 650, OY + 150), (OX + 600, OY + 150)])
    msp.add_lwpolyline([(OX + i / 3.0, OY + 330) for i in range(3000)], dxfattribs={"layer": "RED"})  # a long one
    msp.add_line((OX + 400000, OY + 400000), (OX + 400010, OY + 400000), dxfattribs={"layer": "RED"})  # a stray
    doc.saveas(path)
    return DxfView(read_drawing(path))


def ids(view: DxfView) -> dict[str, int]:
    return {r["name"]: r["id"] for r in view.meta()["layers"]}


def ask(view: DxfView, box, z, **kw):
    blob = view.window(*box, z, **kw)
    return decode(blob)


BODY = (OX - 20, OY - 20, OX + 1020, OY + 460)


def paths(d: dict) -> list[np.ndarray]:
    return [d["xy"][a:b] for a, b in zip(d["starts"][:-1], d["starts"][1:], strict=True)]


def test_meta_describes_what_the_parser_read(view):
    m = view.meta()
    by = {r["name"]: r for r in m["layers"]}
    assert {"RED", "GREEN", "HIDDEN"} <= set(by)
    assert [by[n]["aci"] for n in ("RED", "GREEN", "HIDDEN")] == [1, 3, 5]
    assert by["HIDDEN"]["on"] is False and by["RED"]["on"] is True
    assert by["RED"]["texts"] == 2 and by["GREEN"]["texts"] == 1
    assert m["units"] == "m" and m["texts"] == 3 and m["paper_space_skipped"] == 0
    assert m["hatch_prims"] == 1
    assert {"1", "3", "5", "7"} <= set(m["palette"]) and all(c.startswith("#") for c in m["palette"].values())


def test_bounds_have_the_whole_and_the_body(view):
    b = view.meta()["bounds"]
    assert b["all"][2] >= OX + 400010 and b["all"][3] >= OY + 400000
    x0, y0, x1, y1 = b["robust"]
    assert x1 < OX + 100000 and y1 < OY + 100000  # the stray does not set the zoom
    assert x0 <= OX and y0 <= OY + 10 and x1 >= OX + 1000


def test_window_keeps_what_is_inside_and_big_enough(view):
    d = ask(view, BODY, 0.5)  # half a pixel per unit
    assert d["of"] == d["shown"] + 1  # only the fifth-of-a-unit line is below a pixel; the hatch is held back
    assert d["texts_shown"] == 0  # five units at half a pixel cannot be read
    far = ask(view, (OX + 9000, OY + 9000, OX + 9100, OY + 9100), 1.0)
    assert (far["n"], far["v"], far["of"]) == (0, 0, 0) and len(far["starts"]) == 1
    stray = ask(view, (OX + 399990, OY + 399990, OX + 400020, OY + 400010), 5.0)
    assert stray["n"] == 1


def test_zoom_brings_back_small_things(view):
    close = (OX + 495, OY + 15, OX + 505, OY + 25)
    assert ask(view, close, 0.5)["n"] == 0
    assert ask(view, close, 10.0)["n"] == 1  # 0.2 units at 10 pixels a unit is two pixels


def test_long_polylines_are_thinned_to_the_pixel_and_not_before(view):
    wave = (OX - 5, OY + 45, OX + 1005, OY + 55)
    far, near = ask(view, wave, 0.1), ask(view, wave, 20.0)
    assert far["n"] == 1 and near["n"] == 1
    assert far["v"] <= 4 and near["v"] >= 20  # a unit of wiggle is a tenth of a pixel from afar, twenty up close


def test_colour_comes_from_the_entity_or_else_the_layer(view):
    d = ask(view, (OX - 5, OY - 5, OX + 1005, OY + 15), 0.5)
    assert sorted(g[0] for g in d["groups"]) == [1, 5]  # one line red by its layer, one blue of its own
    a, b = d["groups"][0][1:], d["groups"][1][1:]
    assert a[1] == b[0] and a[0] == 0 and b[1] == d["n"]  # runs are contiguous, so the page strokes each once


def test_layers_can_be_left_out(view):
    hidden = ids(view)["HIDDEN"]
    box = (OX + 90, OY + 190, OX + 410, OY + 210)
    assert ask(view, box, 1.0)["n"] == 1
    assert ask(view, box, 1.0, off=[hidden])["n"] == 0
    assert ask(view, (OX + 90, OY + 390, OX + 300, OY + 440), 2.0, off=[ids(view)["RED"]])["texts_shown"] == 1


def test_hatch_outlines_only_on_request(view):
    box = (OX + 590, OY + 90, OX + 660, OY + 160)
    assert ask(view, box, 2.0)["n"] == 0
    assert ask(view, box, 2.0, hatch=True)["n"] == 1


def test_points_show_when_zoomed_in(view):
    box = (OX + 40, OY + 290, OX + 60, OY + 310)
    assert ask(view, box, 0.2)["n"] == 0
    d = ask(view, box, 2.0)
    assert d["n"] == 1 and np.diff(d["starts"]).tolist() == [1]


def test_text_is_sent_when_it_can_be_read(view):
    box = (OX + 90, OY + 390, OX + 300, OY + 440)
    assert ask(view, box, 0.5)["texts_shown"] == 0
    assert [t[4] for t in ask(view, box, 1.0)["texts"]] == ["KM 12"]  # three units at one pixel is still too small
    d = ask(view, box, 2.0)
    assert sorted(t[4] for t in d["texts"]) == ["KM 12", "Line one\nLine two"]
    t = next(t for t in d["texts"] if t[4] == "KM 12")
    assert t[2] == pytest.approx(30.0) and t[3] == 5.0 and t[5] == 1  # rotation, height, layer colour
    assert ask(view, box, 2.0, text=False)["texts"] == []
    assert ask(view, box, 8.0)["texts_shown"] == 3  # now the small one reads too


def test_a_crowded_window_keeps_the_biggest_text(view, monkeypatch):
    monkeypatch.setattr(dxfview, "MAX_TEXTS", 1)
    d = ask(view, (OX + 90, OY + 390, OX + 300, OY + 440), 8.0)
    assert d["texts_of"] == 3 and [t[4] for t in d["texts"]] == ["KM 12"]


def test_coordinates_come_back_exactly_though_the_drawing_sits_far_out(view):
    d = ask(view, BODY, 0.5)
    ox, oy = d["origin"]
    ends = [(p[0] + [ox, oy], p[-1] + [ox, oy]) for p in paths(d) if len(p) == 2]
    assert any(np.allclose(a, [OX, OY], atol=0.01) and np.allclose(b, [OX + 1000, OY], atol=0.01) for a, b in ends)


def test_the_smallest_go_first_when_a_window_is_too_full(tmp_path):
    doc = _doc()
    msp = doc.modelspace()
    for i in range(1, 2001):  # 2000 lines, each longer than the one before
        msp.add_line((OX, OY + i * 2), (OX + i / 10, OY + i * 2), dxfattribs={"layer": "RED"})
    doc.saveas(tmp_path / "many.dxf")
    v = DxfView(read_drawing(tmp_path / "many.dxf"))
    d = ask(v, (OX - 1, OY, OX + 300, OY + 4100), 10.0, budget=1500)
    assert d["truncated"] and d["shown"] == 750 and d["of"] == 2000
    lengths = sorted(float(np.ptp(p[:, 0])) for p in paths(d))
    assert lengths[0] >= 125.0 - 0.01  # the 750 longest of lengths 0.1 to 200
    assert d["min_px"] == pytest.approx(lengths[0] * 10, abs=0.1)


def test_an_empty_drawing_is_a_valid_answer(tmp_path):
    _doc().saveas(tmp_path / "empty.dxf")
    v = DxfView(read_drawing(tmp_path / "empty.dxf"))
    assert v.meta()["bounds"] == {"all": None, "robust": None} and v.meta()["layers"] == []
    d = ask(v, (0, 0, 10, 10), 1.0)
    assert (d["n"], d["v"], d["texts"]) == (0, 0, [])


def test_the_block_round_trips_and_stays_aligned():
    head = {"v": 3, "n": 1, "origin": [1.5, 2.5], "groups": [[7, 0, 1]]}
    xy = np.array([[0.0, 0.0], [1.0, 2.0], [-3.5, 4.25]])
    blob = encode(head, xy, np.array([0, 3]))
    (size,) = np.frombuffer(blob, "<u4", 1)
    assert (4 + int(size)) % 4 == 0  # the typed arrays start on a four-byte boundary
    d = decode(blob)
    assert d["origin"] == [1.5, 2.5] and d["xy"].tolist() == xy.tolist() and d["starts"].tolist() == [0, 3]


def test_every_kind_the_viewer_calls_read_is_a_kind_the_parser_names():
    assert READ_KINDS <= set(ENTITY_KINDS)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("BRIDGE_KEYPLAN_CACHE", str(tmp_path / "cache"))
    p = tmp_path / "plan.dxf"
    build(Plan([Spec("1", 10500.0), Spec("2", 11500.0)]), p)
    c = TestClient(create_app(str(p), None, None, tmp_path / "out"))
    for _ in range(100):
        if c.get("/api/status").json()["loading"]["state"] == "ready":
            break
        time.sleep(0.1)
    return c


def test_api_serves_the_meta_and_a_window(client):
    m = client.get("/api/dxf/meta").json()
    assert "ZZ-RAIL-01" in {r["name"] for r in m["layers"]} and m["bounds"]["robust"]
    x0, y0, x1, y1 = m["bounds"]["robust"]
    r = client.get("/api/dxf/view", params={"x0": x0, "y0": y0, "x1": x1, "y1": y1, "z": 0.2})
    assert r.headers["content-type"] == "application/octet-stream" and r.headers["cache-control"] == "no-store"
    d = decode(r.content)
    assert d["n"] > 0 and d["shown"] == d["n"] and len(d["starts"]) == d["n"] + 1


def test_api_refuses_a_bad_window(client):
    good = {"x0": 0, "y0": 0, "x1": 10, "y1": 10, "z": 1}
    assert client.get("/api/dxf/view", params=good).status_code == 200
    for bad in ({"x1": 0}, {"y1": -1}, {"z": 0}, {"z": -2}, {"x0": "nan"}, {"z": "inf"}, {"off": "1;2"}, {"off": "abc"}):
        assert client.get("/api/dxf/view", params={**good, **bad}).status_code == 422, bad
    assert client.get("/api/dxf/view", params={**good, "off": "0,3,7", "budget": 5000}).status_code == 200


def test_api_says_so_when_no_drawing_is_open(tmp_path):
    c = TestClient(create_app(None, None, None, tmp_path / "out"))
    assert c.get("/api/dxf/meta").status_code == 409
    assert c.get("/api/dxf/view", params={"x0": 0, "y0": 0, "x1": 1, "y1": 1, "z": 1}).status_code == 409
