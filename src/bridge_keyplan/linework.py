"""Small geometry helpers for the schematic sheet: parallel lines, dashes with a mark in each gap, positions along a line."""

from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.ops import substring


def ascending(pts: np.ndarray) -> np.ndarray:
    """The polyline ordered so that x increases from its first point to its last."""
    return pts if pts[0, 0] <= pts[-1, 0] else pts[::-1]


def y_at(pts: np.ndarray, x: float) -> float | None:
    """Height of an x-ordered polyline at x, or None where it does not reach."""
    if len(pts) < 2 or x < pts[0, 0] - 1e-9 or x > pts[-1, 0] + 1e-9:
        return None
    xs = pts[:, 0]
    order = np.argsort(xs, kind="stable")
    return float(np.interp(x, xs[order], pts[order, 1]))


def slope_deg(pts: np.ndarray, x: float, span: float = 8.0) -> float:
    """Direction of the line at x in degrees, from the two points `span` either side."""
    a, b = y_at(pts, x - span), y_at(pts, x + span)
    if a is None or b is None:
        a, b = pts[0, 1], pts[-1, 1]
        span = max((pts[-1, 0] - pts[0, 0]) / 2, 1e-6)
    return math.degrees(math.atan2(b - a, 2 * span))


def parallel(pts: np.ndarray, distance: float) -> np.ndarray | None:
    """A line `distance` to the left of an x-ascending polyline (negative: to the right)."""
    g = shapely.LineString(pts).offset_curve(distance, join_style="round")
    if g.is_empty:
        return None
    if g.geom_type == "MultiLineString":
        g = max(shapely.get_parts(g), key=lambda p: p.length)
    out = shapely.get_coordinates(g)
    return ascending(out) if len(out) >= 2 else None


def clip_box(pts: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> list[np.ndarray]:
    """The parts of a polyline inside a rectangle."""
    g = shapely.LineString(pts)
    r = shapely.intersection(g, shapely.box(x0, y0, x1, y1))
    if r.is_empty:
        return []
    return [shapely.get_coordinates(p) for p in shapely.get_parts(r) if p.geom_type == "LineString" and p.length > 0]


def dashes(
    pts: np.ndarray, dash: float, gap: float, mark_width: float = 0.0
) -> tuple[list[np.ndarray], list[tuple[float, float, float]]]:
    """Cut a polyline into dashes. With `mark_width`, every gap is widened to hold a mark and its centre is returned
    as (x, y, direction in degrees). All in the polyline's own units."""
    g = shapely.LineString(pts)
    total = g.length
    gap = max(gap, mark_width + 2.0) if mark_width else gap
    segs: list[np.ndarray] = []
    marks: list[tuple[float, float, float]] = []
    s = 0.0
    while s < total:
        e = min(s + dash, total)
        piece = substring(g, s, e)
        if piece.length > 1e-6:
            segs.append(shapely.get_coordinates(piece))
        if mark_width and e + gap <= total + 1e-9:
            c = shapely.line_interpolate_point(g, e + gap / 2)
            a = shapely.line_interpolate_point(g, max(e + gap / 2 - 1.0, 0))
            b = shapely.line_interpolate_point(g, min(e + gap / 2 + 1.0, total))
            marks.append((c.x, c.y, math.degrees(math.atan2(b.y - a.y, b.x - a.x))))
        s = e + gap
    return segs, marks


def rotate_about(pts: list[tuple[float, float]], deg: float, origin: tuple[float, float]) -> list[tuple[float, float]]:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    ox, oy = origin
    return [(ox + c * (x - ox) - s * (y - oy), oy + s * (x - ox) + c * (y - oy)) for x, y in pts]
