"""Synthetic railway plans with known answers. Every number is a parameter, so nothing here can leak a
real drawing's bridge count, layer names or coordinates into the expected results."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import ezdxf


@dataclass
class Spec:
    id: str
    chainage: float
    span: str = "1x4.0m RCC BOX"
    side: int = 1
    split: bool = True
    leader: bool = True
    kind_note: str = ""
    stop_short: float = 0.0


@dataclass
class Plan:
    bridges: list[Spec]
    length: float = 3000.0
    track_layer: str = "ZZ-RAIL-01"
    label_layer: str = "ANNO_77"
    leader_layer: str = "ANNO_78"
    text_h: float = 5.0
    start_chainage: float = 10000.0
    curve: bool = False
    rotate: float = 0.0
    insunits: int = 1
    offset: tuple[float, float] = (500000.0, 2000000.0)
    extra: list = field(default_factory=list)


def centreline(plan: Plan):
    """Function of distance along the track, returning point and tangent angle in WCS."""
    rot = math.radians(plan.rotate)
    ox, oy = plan.offset

    def at(s: float):
        if plan.curve:
            # straight, then a constant-radius curve, then straight
            r = plan.length / 3
            a = plan.length / 4
            b = a + r * math.pi / 3
            if s < a:
                x, y, th = s, 0.0, 0.0
            elif s < b:
                t = (s - a) / r
                x, y, th = a + r * math.sin(t), r * (1 - math.cos(t)), t
            else:
                t = math.pi / 3
                ex, ey = a + r * math.sin(t), r * (1 - math.cos(t))
                x, y, th = ex + (s - b) * math.cos(t), ey + (s - b) * math.sin(t), t
        else:
            x, y, th = s, 0.0, 0.0
        return (
            ox + x * math.cos(rot) - y * math.sin(rot),
            oy + x * math.sin(rot) + y * math.cos(rot),
            th + rot,
        )

    return at


def build(plan: Plan, path: Path, split_track: bool = False) -> dict:
    doc = ezdxf.new("R2010", setup=True)
    doc.header["$INSUNITS"] = plan.insunits
    msp = doc.modelspace()
    for name in (plan.track_layer, plan.label_layer, plan.leader_layer):
        doc.layers.add(name)
    at = centreline(plan)
    step = 25.0
    n = int(plan.length / step)
    pts = [at(i * step)[:2] for i in range(n + 1)]
    if split_track:
        for a, b in zip(pts, pts[1:], strict=False):
            msp.add_line(a, b, dxfattribs={"layer": plan.track_layer})
    else:
        msp.add_lwpolyline(pts, dxfattribs={"layer": plan.track_layer})
    h = plan.text_h
    truth = {}
    for b in plan.bridges:
        s = b.chainage - plan.start_chainage
        x, y, th = at(s)
        nx, ny = -math.sin(th) * b.side, math.cos(th) * b.side
        # leader goes square off the track, then the label runs on along it
        reach = 40 * h
        kink = (x + nx * reach, y + ny * reach)
        tip = (x + nx * b.stop_short, y + ny * b.stop_short)
        angle = math.degrees(math.atan2(ny, nx))
        if 90 < angle % 360 < 270:
            angle += 180
        rad = math.radians(angle)
        ux, uy = math.cos(rad), math.sin(rad)
        rx, ry = -uy, ux
        direction = 1 if ux * nx + uy * ny > 0 else -1
        start = (kink[0], kink[1])
        if direction < 0:
            start = (kink[0] - ux * 60 * h, kink[1] - uy * 60 * h)
        if b.leader:
            msp.add_line(tip, kink, dxfattribs={"layer": plan.leader_layer})
            msp.add_line(start, (start[0] + ux * 60 * h, start[1] + uy * 60 * h), dxfattribs={"layer": plan.leader_layer})
        row1 = (start[0] + rx * 0.5 * h, start[1] + ry * 0.5 * h)
        row2 = (start[0] - rx * 1.6 * h, start[1] - ry * 1.6 * h)
        attrs = {"layer": plan.label_layer, "height": h, "rotation": angle}
        if b.split:
            first = f"CL OF BR.NO.{b.id} AT"
            second = f"CH: {b.chainage:.3f}m"
            msp.add_text(first, dxfattribs={**attrs, "insert": row1})
            adv = (len(first) + 1) * h * 0.74
            msp.add_text(second, dxfattribs={**attrs, "insert": (row1[0] + ux * adv, row1[1] + uy * adv)})
        else:
            msp.add_text(f"CL OF BR.NO.{b.id} AT CH: {b.chainage:.3f}m", dxfattribs={**attrs, "insert": row1})
        msp.add_text(f"SPAN: {b.span}{b.kind_note}", dxfattribs={**attrs, "insert": row2})
        truth[b.id] = (x, y)
    for fn in plan.extra:
        fn(doc, msp, plan)
    doc.saveas(path)
    return truth


def post(plan: Plan, ch: float, level: float, before: str, after: str, kind: str = "EXG", line: str = "UP", side: int = 1):
    """A gradient post: label at the foot, a stem, and one sloped arm each way carrying a value."""

    def add(doc, msp, plan_):
        at = centreline(plan_)
        x, y, th = at(ch - plan_.start_chainage)
        h = plan_.text_h
        nx, ny = -math.sin(th) * side, math.cos(th) * side
        ux, uy = math.cos(th), math.sin(th)
        foot = (x + nx * 60 * h, y + ny * 60 * h)
        apex = (foot[0] + nx * 9 * h, foot[1] + ny * 9 * h)
        layer = "GRADES"
        if layer not in doc.layers:
            doc.layers.add(layer)
        msp.add_line(foot, apex, dxfattribs={"layer": layer})
        back = (apex[0] - ux * 5 * h - nx * h, apex[1] - uy * 5 * h - ny * h)
        fwd = (apex[0] + ux * 5 * h - nx * h, apex[1] + uy * 5 * h - ny * h)
        msp.add_line(apex, back, dxfattribs={"layer": layer})
        msp.add_line(apex, fwd, dxfattribs={"layer": layer})
        rot = math.degrees(th)
        stem = rot + 90 * side
        attrs = {"layer": layer, "height": h}
        msp.add_text(
            f"{kind} GP",
            dxfattribs={
                **attrs,
                "rotation": rot,
                "insert": (foot[0] - nx * 2 * h - ux * 2 * h, foot[1] - ny * 2 * h - uy * 2 * h),
            },
        )
        msp.add_text(
            f"FOR {line} LINE",
            dxfattribs={
                **attrs,
                "rotation": rot,
                "insert": (foot[0] - nx * 4 * h - ux * 2 * h, foot[1] - ny * 4 * h - uy * 2 * h),
            },
        )
        msp.add_text(
            f"CH: {ch:.2f}m", dxfattribs={**attrs, "rotation": stem, "insert": (foot[0] - ux * 1.5 * h, foot[1] - uy * 1.5 * h)}
        )
        msp.add_text(
            f"RL: {level:.3f}m",
            dxfattribs={**attrs, "rotation": stem, "insert": (foot[0] + ux * 1.5 * h, foot[1] + uy * 1.5 * h)},
        )
        msp.add_text(before, dxfattribs={**attrs, "rotation": rot, "insert": (back[0] + nx * h, back[1] + ny * h)})
        msp.add_text(after, dxfattribs={**attrs, "rotation": rot, "insert": (apex[0] + nx * 0.3 * h, apex[1] + ny * 0.3 * h)})

    return add


def curve_box(
    plan: Plan,
    no: str,
    start: float,
    end: float,
    radius: float,
    kind_layer: str = "CURVES",
    offset: float = 80.0,
    point_offset: float = 120.0,
    beside: float = 0.0,
):
    """A curve data box plus the written points at each end. `offset`: how far below the track the box stands, in text
    heights; `beside`: how far along the track it is moved, in text heights."""

    def add(doc, msp, plan_):
        at = centreline(plan_)
        if kind_layer not in doc.layers:
            doc.layers.add(kind_layer)
        x, y, _ = at((start + end) / 2 - plan_.start_chainage)
        h = plan_.text_h
        rows = [
            f"Curve No- {no}",
            f"R- {radius}m, D- 2.0",
            "TL: 100.0",
            f"CL: {end - start - 20}m",
            f"TCL: {end - start}m",
            "TRL: 10m",
            "SE: 50mm",
            "SPEED: 100",
        ]
        for i, r in enumerate(rows):
            msp.add_text(
                r, dxfattribs={"layer": kind_layer, "height": h, "insert": (x - 40 * h + beside * h, y - offset * h - i * 2 * h)}
            )
        for name, ch in (("TTC1", start), ("TP1", start + 10), ("TP2", end - 10), ("TTC2", end)):
            px, py, _ = at(ch - plan_.start_chainage)
            msp.add_text(
                f"EXG {name} AT CH: {ch:.3f}m",
                dxfattribs={"layer": kind_layer, "height": h, "rotation": 90, "insert": (px, py - point_offset * h)},
            )

    return add
