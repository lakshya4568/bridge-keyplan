"""A hatch is its boundary loops. Its seed point and pattern numbers are coordinates too, and are not outline."""

from __future__ import annotations

import ezdxf
import numpy as np

from bridge_keyplan.dxfstream import KIND_ID, read_drawing


def _hatches(tmp_path, build):
    doc = ezdxf.new("R2010")
    build(doc, doc.modelspace())
    path = tmp_path / "h.dxf"
    doc.saveas(path)
    m = read_drawing(path)
    return [m.points(i) for i in np.flatnonzero(m.kind == KIND_ID["HATCH"])]


def test_a_far_seed_point_does_not_stretch_the_hatch(tmp_path):
    def build(doc, msp):
        h = msp.add_hatch(color=1)
        h.paths.add_polyline_path([(100, 100), (110, 100), (110, 110), (100, 110)], is_closed=True)
        h.set_seed_points([(5e6, 7e6)])

    (loop,) = _hatches(tmp_path, build)
    assert loop.min() >= 100 and loop.max() <= 110
    assert np.allclose(loop[0], loop[-1])  # a closed loop comes back to where it started


def test_edge_boundaries_make_one_loop_each_and_an_island_is_its_own(tmp_path):
    def build(doc, msp):
        h = msp.add_hatch(color=2)
        outer = h.paths.add_edge_path()
        for a, b in [((0, 0), (10, 0)), ((10, 0), (10, 10)), ((10, 10), (0, 10)), ((0, 10), (0, 0))]:
            outer.add_line(a, b)
        h.paths.add_edge_path().add_arc((5, 5), 2, 0, 360)
        h.set_seed_points([(-9e5, 9e5)])

    outer, island = _hatches(tmp_path, build)
    assert outer.tolist() == [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]
    assert np.allclose(np.hypot(island[:, 0] - 5, island[:, 1] - 5), 2.0, atol=1e-3)


def test_an_arc_edge_is_the_same_arc_either_way_and_runs_the_way_its_flag_says(tmp_path):
    """DXF stores a clockwise edge with complementary angles; reading them as plain angles drew the long way round."""

    def build(doc, msp):
        for ccw in (True, False):
            msp.add_hatch(color=3).paths.add_edge_path().add_arc((0, 0), 5, 30, 100, ccw=ccw)

    ccw, cw = _hatches(tmp_path, build)
    for loop in (ccw, cw):
        ang = np.degrees(np.arctan2(loop[:, 1], loop[:, 0]))
        assert ang.min() > 29.9 and ang.max() < 100.1 and np.allclose(np.hypot(loop[:, 0], loop[:, 1]), 5.0)
    assert np.degrees(np.arctan2(ccw[0, 1], ccw[0, 0])) < 31 and np.degrees(np.arctan2(ccw[-1, 1], ccw[-1, 0])) > 99
    assert np.degrees(np.arctan2(cw[0, 1], cw[0, 0])) > 99 and np.degrees(np.arctan2(cw[-1, 1], cw[-1, 0])) < 31


def test_an_elliptic_edge_follows_its_ellipse(tmp_path):
    def build(doc, msp):
        msp.add_hatch(color=5).paths.add_edge_path().add_ellipse(
            (10, 20), major_axis=(4, 0), ratio=0.5, start_angle=0, end_angle=360
        )

    (loop,) = _hatches(tmp_path, build)
    assert np.allclose(((loop[:, 0] - 10) / 4) ** 2 + ((loop[:, 1] - 20) / 2) ** 2, 1.0, atol=1e-6)


def test_a_hatch_in_a_block_goes_where_the_block_goes(tmp_path):
    def build(doc, msp):
        blk = doc.blocks.new("FILL")
        blk.add_hatch(color=1).paths.add_polyline_path([(0, 0), (1, 0), (1, 1), (0, 1)], is_closed=True)
        msp.add_blockref("FILL", (1000, 2000), dxfattribs={"xscale": 2, "yscale": 2})

    (loop,) = _hatches(tmp_path, build)
    assert loop[:, 0].min() == 1000 and loop[:, 0].max() == 1002 and loop[:, 1].min() == 2000 and loop[:, 1].max() == 2002
