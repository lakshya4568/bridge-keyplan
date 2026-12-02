"""Editable DXF extract: geometry is trimmed, not hidden.

A viewport or changed extents would leave a track polyline's full length in every file. Here the frame is
applied to the entities themselves. Lines, polylines, arcs and circles are cut analytically so a curve stays
a curve; anything that cannot be cut safely is kept whole and reported, never dropped silently.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import shapely
from ezdxf import bbox as ezbbox
from ezdxf.entities import DXFGraphic
from ezdxf.lldxf.const import DXFError

from .frame import Frame

TRACE_APP = "KEYPLAN_TRACE"
MARK_PREFIX = "KP_"
TAU = 2 * math.pi


@dataclass
class ClipReport:
    kept: int = 0
    trimmed: int = 0
    removed: int = 0
    exploded: int = 0
    produced: int = 0
    approximated: list[str] = field(default_factory=list)
    unclipped: list[dict] = field(default_factory=list)
    trace: dict[str, list[str]] = field(default_factory=dict)


class _Box:
    """The frame in its own axes, where clipping against it is trivial."""

    def __init__(self, fr: Frame):
        self.fr = fr
        self.a = math.radians(fr.angle_deg)
        self.c, self.s = math.cos(self.a), math.sin(self.a)
        self.ax, self.ay = fr.anchor
        self.eps = max(fr.width, fr.height) * 1e-9

    def local(self, x: float, y: float) -> tuple[float, float]:
        dx, dy = x - self.ax, y - self.ay
        return self.c * dx + self.s * dy, -self.s * dx + self.c * dy

    def world(self, u: float, v: float) -> tuple[float, float]:
        return self.c * u - self.s * v + self.ax, self.s * u + self.c * v + self.ay

    def inside(self, x: float, y: float) -> bool:
        u, v = self.local(x, y)
        fr, e = self.fr, self.eps
        return fr.u0 - e <= u <= fr.u1 + e and fr.v0 - e <= v <= fr.v1 + e

    def clip_segment(self, p0, p1) -> tuple[float, float] | None:
        """Liang-Barsky on the local box: parameter interval of the segment inside."""
        u0, v0 = self.local(*p0)
        u1, v1 = self.local(*p1)
        du, dv = u1 - u0, v1 - v0
        fr = self.fr
        t0, t1 = 0.0, 1.0
        for p, q in ((-du, u0 - fr.u0), (du, fr.u1 - u0), (-dv, v0 - fr.v0), (dv, fr.v1 - v0)):
            if abs(p) < 1e-15:
                if q < 0:
                    return None
                continue
            r = q / p
            if p < 0:
                t0 = max(t0, r)
            else:
                t1 = min(t1, r)
            if t0 > t1:
                return None
        return (t0, t1) if t1 - t0 > 1e-12 else None

    def circle_angles(self, cx: float, cy: float, r: float) -> list[float]:
        """World angles where a circle meets the frame edges."""
        lu, lv = self.local(cx, cy)
        fr = self.fr
        out = []
        for u_edge in (fr.u0, fr.u1):
            d = u_edge - lu
            if abs(d) <= r:
                root = math.sqrt(r * r - d * d)
                for w in (root, -root):
                    if fr.v0 <= lv + w <= fr.v1:
                        out.append(math.atan2(w, d) + self.a)
        for v_edge in (fr.v0, fr.v1):
            d = v_edge - lv
            if abs(d) <= r:
                root = math.sqrt(r * r - d * d)
                for w in (root, -root):
                    if fr.u0 <= lu + w <= fr.u1:
                        out.append(math.atan2(d, w) + self.a)
        return out


def arc_intervals(box: _Box, cx, cy, r, start: float, sweep: float) -> list[tuple[float, float]]:
    """Parts of an arc (start, start + sweep; radians, counter-clockwise) inside the frame."""
    cuts = {0.0, sweep}
    for a in box.circle_angles(cx, cy, r):
        t = (a - start) % TAU
        if 0 < t < sweep:
            cuts.add(t)
    ordered = sorted(cuts)
    out: list[tuple[float, float]] = []
    for t0, t1 in zip(ordered, ordered[1:], strict=False):
        if t1 - t0 < 1e-10:
            continue
        mid = start + (t0 + t1) / 2
        if box.inside(cx + r * math.cos(mid), cy + r * math.sin(mid)):
            if out and abs(out[-1][1] - t0) < 1e-10:
                out[-1] = (out[-1][0], t1)
            else:
                out.append((t0, t1))
    return out


def _bulge_arc(p0, p1, bulge):
    """Centre, radius, start angle and signed sweep of a bulged segment."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    chord = math.hypot(dx, dy)
    sweep = 4 * math.atan(bulge)
    r = chord / (2 * abs(math.sin(sweep / 2)))
    h = r * math.cos(abs(sweep) / 2) * (1 if abs(bulge) <= 1 else -1)
    sign = 1 if bulge > 0 else -1
    cx = (p0[0] + p1[0]) / 2 - sign * h * dy / chord
    cy = (p0[1] + p1[1]) / 2 + sign * h * dx / chord
    return cx, cy, r, math.atan2(p0[1] - cy, p0[0] - cx), sweep


def clip_vertices(box: _Box, verts: list[tuple[float, float, float]], closed: bool) -> list[list[tuple[float, float, float]]]:
    """Cut a bulged polyline. Returns runs of (x, y, bulge) that lie inside."""
    n = len(verts)
    runs: list[list[tuple[float, float, float]]] = []
    current: list[tuple[float, float, float]] = []

    def emit(p0, bulge, p1, joined: bool):
        nonlocal current
        if current and joined and math.hypot(current[-1][0] - p0[0], current[-1][1] - p0[1]) < 1e-7:
            current[-1] = (current[-1][0], current[-1][1], bulge)
        else:
            if len(current) >= 2:
                runs.append(current)
            current = [(p0[0], p0[1], bulge)]
        current.append((p1[0], p1[1], 0.0))

    for i in range(n if closed else n - 1):
        x0, y0, b = verts[i]
        x1, y1, _ = verts[(i + 1) % n]
        p0, p1 = (x0, y0), (x1, y1)
        if math.hypot(x1 - x0, y1 - y0) < 1e-12:
            continue
        if abs(b) < 1e-12:
            t = box.clip_segment(p0, p1)
            if t is None:
                continue
            a = (x0 + (x1 - x0) * t[0], y0 + (y1 - y0) * t[0])
            c = (x0 + (x1 - x0) * t[1], y0 + (y1 - y0) * t[1])
            emit(a, 0.0, c, t[0] <= 1e-12)
        else:
            cx, cy, r, start, sweep = _bulge_arc(p0, p1, b)
            sgn = 1 if sweep > 0 else -1
            # walk it counter-clockwise for the interval search, then map back
            ccw_start = start if sgn > 0 else start + sweep
            for t0, t1 in arc_intervals(box, cx, cy, r, ccw_start, abs(sweep)):
                if sgn > 0:
                    a0, a1 = ccw_start + t0, ccw_start + t1
                else:
                    a0, a1 = ccw_start + t1, ccw_start + t0
                a = (cx + r * math.cos(a0), cy + r * math.sin(a0))
                c = (cx + r * math.cos(a1), cy + r * math.sin(a1))
                emit(a, math.tan((a1 - a0) / 4), c, abs(a0 - start) < 1e-9)
    if len(current) >= 2:
        runs.append(current)
    return runs


def _props(e: DXFGraphic) -> dict:
    return dict(e.graphic_properties())


def _mark(e: DXFGraphic, source: str, report: ClipReport) -> None:
    e.set_xdata(TRACE_APP, [(1000, source)])
    report.trace.setdefault(source, []).append(e.dxf.handle)
    report.produced += 1


def _bbox_state(box: _Box, e: DXFGraphic) -> str:
    try:
        ext = ezbbox.extents([e], fast=True)
    except (ValueError, TypeError, AttributeError, DXFError):
        return "unknown"
    if not ext.has_data:
        return "unknown"
    corners = [
        (ext.extmin.x, ext.extmin.y),
        (ext.extmax.x, ext.extmin.y),
        (ext.extmax.x, ext.extmax.y),
        (ext.extmin.x, ext.extmax.y),
    ]
    inside = [box.inside(*c) for c in corners]
    if all(inside):
        return "inside"
    poly = shapely.Polygon(box.fr.corners_wcs())
    if not poly.intersects(shapely.box(ext.extmin.x, ext.extmin.y, ext.extmax.x, ext.extmax.y)):
        return "outside"
    return "crossing"


def _clip_polyline_like(msp, e, verts, closed, box, report, source) -> None:
    if all(box.inside(v[0], v[1]) for v in verts):
        _mark(e, source, report)
        report.kept += 1
        return
    runs = clip_vertices(box, verts, closed)
    props = _props(e)
    for run in runs:
        new = msp.add_lwpolyline(run, format="xyb", dxfattribs=props)
        _mark(new, source, report)
    if runs:
        report.trimmed += 1
    else:
        report.removed += 1
    msp.delete_entity(e)


def _clip_one(msp, e: DXFGraphic, box: _Box, report: ClipReport, source: str, depth: int) -> None:
    kind = e.dxftype()
    if kind == "LINE":
        p0, p1 = (e.dxf.start.x, e.dxf.start.y), (e.dxf.end.x, e.dxf.end.y)
        t = box.clip_segment(p0, p1)
        if t is None:
            report.removed += 1
            msp.delete_entity(e)
        elif t[0] <= 1e-12 and t[1] >= 1 - 1e-12:
            _mark(e, source, report)
            report.kept += 1
        else:
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            e.dxf.start = (p0[0] + dx * t[0], p0[1] + dy * t[0], e.dxf.start.z)
            e.dxf.end = (p0[0] + dx * t[1], p0[1] + dy * t[1], e.dxf.end.z)
            _mark(e, source, report)
            report.trimmed += 1
    elif kind == "LWPOLYLINE":
        if e.dxf.extrusion.z < 0:
            verts = [(-x, y, -b) for x, y, b in e.get_points("xyb")]
        else:
            verts = list(e.get_points("xyb"))
        _clip_polyline_like(msp, e, verts, e.closed, box, report, source)
    elif kind == "POLYLINE":
        if e.is_poly_face_mesh or e.is_polygon_mesh:
            _keep_or_drop(msp, e, box, report, source)
            return
        verts = [(v.dxf.location.x, v.dxf.location.y, v.dxf.bulge) for v in e.vertices]
        _clip_polyline_like(msp, e, verts, e.is_closed, box, report, source)
    elif kind in ("ARC", "CIRCLE"):
        c = e.dxf.center
        r = e.dxf.radius
        cx, cy = (-c.x, c.y) if e.dxf.extrusion.z < 0 else (c.x, c.y)
        if kind == "CIRCLE":
            start, sweep = 0.0, TAU
        else:
            a0 = math.radians(e.dxf.start_angle)
            a1 = math.radians(e.dxf.end_angle)
            if e.dxf.extrusion.z < 0:
                a0, a1 = math.pi - a1, math.pi - a0
            start, sweep = a0, ((a1 - a0) % TAU) or TAU
        parts = arc_intervals(box, cx, cy, r, start, sweep)
        if not parts:
            report.removed += 1
            msp.delete_entity(e)
        elif len(parts) == 1 and parts[0][0] <= 1e-10 and parts[0][1] >= sweep - 1e-10:
            _mark(e, source, report)
            report.kept += 1
        else:
            props = _props(e)
            for t0, t1 in parts:
                new = msp.add_arc((cx, cy), r, math.degrees(start + t0), math.degrees(start + t1), dxfattribs=props)
                _mark(new, source, report)
            report.trimmed += 1
            msp.delete_entity(e)
    elif kind in ("SPLINE", "ELLIPSE"):
        state = _bbox_state(box, e)
        if state == "inside":
            _mark(e, source, report)
            report.kept += 1
            return
        tol = max(box.fr.width, box.fr.height) * 1e-5
        pts = [(p.x, p.y, 0.0) for p in e.flattening(tol)]
        report.approximated.append(e.dxf.handle)
        _clip_polyline_like(msp, e, pts, False, box, report, source)
    elif kind in ("TEXT", "ATTRIB", "MTEXT"):
        # a word is never cut in half: it stays or goes as one
        ins = e.dxf.insert
        if box.inside(ins.x, ins.y):
            _mark(e, source, report)
            report.kept += 1
        else:
            report.removed += 1
            msp.delete_entity(e)
    elif kind == "POINT":
        if box.inside(e.dxf.location.x, e.dxf.location.y):
            _mark(e, source, report)
            report.kept += 1
        else:
            report.removed += 1
            msp.delete_entity(e)
    elif kind == "INSERT":
        state = _bbox_state(box, e)
        if state in ("inside", "unknown"):
            _mark(e, source, report)
            report.kept += 1
        elif state == "outside":
            report.removed += 1
            msp.delete_entity(e)
        elif depth >= 6:
            report.unclipped.append({"handle": e.dxf.handle, "type": kind, "reason": "block nesting too deep"})
            _mark(e, source, report)
        else:
            parts = list(e.virtual_entities())
            report.exploded += 1
            msp.delete_entity(e)
            for part in parts:
                msp.add_entity(part)
                _clip_one(msp, part, box, report, source, depth + 1)
    elif kind == "HATCH":
        _clip_hatch(msp, e, box, report, source)
    else:
        _keep_or_drop(msp, e, box, report, source)


def _keep_or_drop(msp, e, box: _Box, report: ClipReport, source: str) -> None:
    state = _bbox_state(box, e)
    if state == "outside":
        report.removed += 1
        msp.delete_entity(e)
        return
    if state == "crossing":
        report.unclipped.append({"handle": e.dxf.handle, "type": e.dxftype(), "reason": "no safe trim for this type"})
    _mark(e, source, report)
    report.kept += 1


def _clip_hatch(msp, e, box: _Box, report: ClipReport, source: str) -> None:
    state = _bbox_state(box, e)
    if state in ("inside", "unknown"):
        _mark(e, source, report)
        report.kept += 1
        return
    if state == "outside":
        report.removed += 1
        msp.delete_entity(e)
        return
    try:
        from ezdxf import path as ezpath

        rings = [[(v.x, v.y) for v in p.flattening(max(box.fr.width, box.fr.height) * 1e-4)] for p in ezpath.from_hatch(e)]
        shapes = [shapely.make_valid(shapely.Polygon(r)) for r in rings if len(r) >= 3]
        region = shapely.intersection(shapely.union_all(shapes), shapely.Polygon(box.fr.corners_wcs()))
        polys = [g for g in shapely.get_parts(region) if g.geom_type == "Polygon" and not g.is_empty]
        if not polys:
            report.removed += 1
            msp.delete_entity(e)
            return
        e.paths.clear()
        for poly in polys:
            e.paths.add_polyline_path(list(poly.exterior.coords), is_closed=True)
            for hole in poly.interiors:
                e.paths.add_polyline_path(list(hole.coords), is_closed=True, flags=0)
        e.dxf.associative = 0
        _mark(e, source, report)
        report.trimmed += 1
    except (ValueError, TypeError, AttributeError, DXFError, shapely.errors.GEOSException) as exc:
        report.unclipped.append({"handle": e.dxf.handle, "type": "HATCH", "reason": str(exc)[:80]})
        _mark(e, source, report)
        report.kept += 1


def clip_document(doc, fr: Frame) -> ClipReport:
    """Trim the model space to the frame, in place, on the temporary window document."""
    if TRACE_APP not in doc.appids:
        doc.appids.add(TRACE_APP)
    box = _Box(fr)
    msp = doc.modelspace()
    report = ClipReport()
    for e in list(msp):
        if e.dxf.layer.startswith(MARK_PREFIX):
            continue
        handle = e.dxf.handle
        try:
            _clip_one(msp, e, box, report, handle, 0)
        except (ValueError, TypeError, AttributeError, ZeroDivisionError, IndexError, DXFError) as exc:
            report.unclipped.append({"handle": handle, "type": e.dxftype(), "reason": str(exc)[:80]})
    purge_unused_blocks(doc)
    return report


def _block_ref(e) -> str | None:
    kind = e.dxftype()
    if kind == "INSERT":
        return e.dxf.name
    return e.dxf.get("geometry") if kind == "DIMENSION" else None


def purge_unused_blocks(doc) -> int:
    used = set()
    for layout in (doc.modelspace(), *doc.layouts):
        for e in layout:
            name = _block_ref(e)
            if name:
                used.add(name)
    # a dimension style names its arrow blocks; saving fails if they are gone
    for style in doc.dimstyles:
        for attr in ("dimblk", "dimblk1", "dimblk2", "dimldrblk"):
            name = style.dxf.get(attr)
            if name:
                used.add(name)
    stack = list(used)
    while stack:
        rec = doc.blocks.get(stack.pop())
        if rec is None:
            continue
        for e in rec:
            name = _block_ref(e)
            if name and name not in used:
                used.add(name)
                stack.append(name)
    removed = 0
    for rec in list(doc.blocks):
        name = rec.name
        low = name.lower()
        if name in used or low.startswith(("*model_space", "*paper_space")) or rec.block.is_xref:
            continue
        try:
            doc.blocks.delete_block(name, safe=False)
            removed += 1
        except (ValueError, KeyError, DXFError):
            continue
    return removed
