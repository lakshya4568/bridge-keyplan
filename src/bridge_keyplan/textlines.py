"""Rebuild what a reader sees from the pieces a drafter left.

Labels are often split into several TEXT entities along one baseline, and a label's rows are separate
lines again. Regular expressions only work after this step. Nothing here reads layer names: pieces
join on geometry alone (same direction, same baseline, close along it).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .dxfstream import DrawingModel, TextRec

# A character's advance as a fraction of text height. CAD fonts sit around this value; the joining
# tolerance below is wide enough to absorb the difference.
CHAR_ADVANCE = 0.72
MTEXT_LINE_PITCH = 5.0 / 3.0


@dataclass(slots=True)
class Piece:
    text: str
    u0: float
    u1: float
    v: float
    rec: int


@dataclass
class TextLine:
    """One readable row. Coordinates are WCS; (x0, y0)->(x1, y1) runs along the reading direction."""

    id: int
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    rotation: float
    height: float
    recs: list[int] = field(default_factory=list)

    @property
    def mid(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2

    @property
    def length(self) -> float:
        return math.hypot(self.x1 - self.x0, self.y1 - self.y0)

    def corners(self) -> list[tuple[float, float]]:
        r = math.radians(self.rotation)
        nx, ny = -math.sin(r) * self.height, math.cos(r) * self.height
        return [
            (self.x0, self.y0),
            (self.x1, self.y1),
            (self.x1 + nx, self.y1 + ny),
            (self.x0 + nx, self.y0 + ny),
        ]


@dataclass
class TextBlock:
    """Rows stacked on one direction: one label, however many entities it took to draw."""

    id: int
    lines: list[int]
    text: str


def _est_width(rec: TextRec, s: str) -> float:
    return max(1, len(s)) * rec.height * rec.width_factor * CHAR_ADVANCE


def _pieces(model: DrawingModel) -> tuple[list[tuple], list[tuple[int, str, float, float]]]:
    """Split MTEXT rows and return (rotation, height, x, y, text, rec) tuples, baseline start first."""
    out = []
    for i, t in enumerate(model.texts):
        rows = t.text.split("\n") if t.kind == "MTEXT" else [t.text]
        pitch = t.height * MTEXT_LINE_PITCH * t.line_gap
        r = math.radians(t.rotation)
        ux, uy = math.cos(r), math.sin(r)
        nx, ny = -uy, ux
        top = 0.0
        if t.kind == "MTEXT":
            # attachment on the block: rows hang down from it
            block_h = pitch * (len(rows) - 1) + t.height
            top = {2: -t.height, 1: block_h / 2 - t.height, 0: block_h - t.height}[t.valign]
        for row_i, row in enumerate(rows):
            s = row.strip()
            if not s:
                continue
            w = _est_width(t, s)
            shift_u = {0: 0.0, 1: -w / 2, 2: -w}[t.halign]
            shift_v = top - row_i * pitch if t.kind == "MTEXT" else {0: 0.0, 1: -t.height / 2, 2: -t.height}[t.valign]
            out.append((t.rotation, t.height, t.x + ux * shift_u + nx * shift_v, t.y + uy * shift_u + ny * shift_v, s, i))
    return out


def build_text_lines(model: DrawingModel, join_gap_h: float = 6.0, angle_tol: float = 0.25) -> list[TextLine]:
    """Join pieces on one baseline. `join_gap_h` is the largest gap, in text heights, between pieces."""
    raw = _pieces(model)
    if not raw:
        return []
    raw.sort(key=lambda p: p[0])
    groups: list[list[tuple]] = []
    for p in raw:
        # measured from the group's first piece: chaining neighbour to neighbour would drift across
        # the many slightly different directions of labels fanned around a curve
        if groups and p[0] - groups[-1][0][0] <= angle_tol:
            groups[-1].append(p)
        else:
            groups.append([p])
    if len(groups) > 1 and groups[0][0][0] + 360 - groups[-1][-1][0] <= angle_tol:
        groups[0].extend((q[0] - 360, *q[1:]) for q in groups.pop())

    lines: list[TextLine] = []
    for group in groups:
        rot = float(np.median([p[0] for p in group]))
        r = math.radians(rot)
        ux, uy = math.cos(r), math.sin(r)
        pieces = []
        for _, h, x, y, s, rec in group:
            u, v = x * ux + y * uy, -x * uy + y * ux
            t = model.texts[rec]
            pieces.append((Piece(s, u, u + _est_width(t, s), v, rec), h))
        pieces.sort(key=lambda ph: ph[0].v)
        i = 0
        while i < len(pieces):
            j = i + 1
            while j < len(pieces) and pieces[j][0].v - pieces[j - 1][0].v <= 0.35 * pieces[j][1]:
                j += 1
            row = sorted(pieces[i:j], key=lambda ph: ph[0].u0)
            i = j
            chain: list[tuple[Piece, float]] = []
            for ph in row:
                if chain:
                    end = max(c[0].u1 for c in chain)
                    if ph[0].u0 - end > join_gap_h * ph[1] or abs(ph[1] - chain[-1][1]) > 0.5 * ph[1]:
                        lines.append(_make_line(len(lines), chain, ux, uy, rot))
                        chain = []
                chain.append(ph)
            if chain:
                lines.append(_make_line(len(lines), chain, ux, uy, rot))
    return lines


def _make_line(i: int, chain: list[tuple[Piece, float]], ux: float, uy: float, rot: float) -> TextLine:
    seen: set[tuple[str, int]] = set()
    parts: list[str] = []
    for p, _ in chain:
        # one label is sometimes drawn twice on top of itself; keep it once
        key = (p.text, round(p.u0 / max(chain[0][1], 1e-6) * 2))
        if key in seen:
            continue
        seen.add(key)
        parts.append(p.text)
    text = " ".join(parts)
    u0 = min(p.u0 for p, _ in chain)
    u1 = max(p.u1 for p, _ in chain)
    v = float(np.median([p.v for p, _ in chain]))
    # back from (u, v) to WCS
    x0, y0 = u0 * ux - v * uy, u0 * uy + v * ux
    x1, y1 = u1 * ux - v * uy, u1 * uy + v * ux
    h = float(np.median([ph for _, ph in chain]))
    return TextLine(i, text, x0, y0, x1, y1, rot % 360, h, [p.rec for p, _ in chain])


def build_blocks(lines: list[TextLine], pitch_h: float = 2.6, angle_tol: float = 0.6) -> list[TextBlock]:
    """Stack rows of one direction that overlap along it and sit one line pitch apart."""
    parent = list(range(len(lines)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    order = sorted(range(len(lines)), key=lambda i: lines[i].rotation)
    for pos, i in enumerate(order):
        a = lines[i]
        r = math.radians(a.rotation)
        ux, uy = math.cos(r), math.sin(r)
        au0 = a.x0 * ux + a.y0 * uy
        au1 = a.x1 * ux + a.y1 * uy
        av = -a.x0 * uy + a.y0 * ux
        for k in range(pos + 1, len(order)):
            b = lines[order[k]]
            if b.rotation - a.rotation > angle_tol:
                break
            bv = -b.x0 * uy + b.y0 * ux
            limit = pitch_h * max(a.height, b.height)
            if abs(bv - av) > limit or abs(bv - av) < 0.2 * a.height:
                continue
            bu0 = b.x0 * ux + b.y0 * uy
            bu1 = b.x1 * ux + b.y1 * uy
            if min(au1, bu1) - max(au0, bu0) > -a.height:
                parent[find(order[k])] = find(i)
    groups: dict[int, list[int]] = {}
    for i in range(len(lines)):
        groups.setdefault(find(i), []).append(i)
    blocks = []
    for ids in groups.values():
        a = lines[ids[0]]
        r = math.radians(a.rotation)
        ux, uy = math.cos(r), math.sin(r)
        ids.sort(key=lambda i: -(-lines[i].x0 * uy + lines[i].y0 * ux))
        blocks.append(TextBlock(len(blocks), ids, "\n".join(lines[i].text for i in ids)))
    return blocks
