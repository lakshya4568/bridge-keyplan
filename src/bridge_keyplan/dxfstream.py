"""Streaming DXF reader.

A corridor drawing can be hundreds of megabytes, so it is never loaded as a DOM. One pass over the
text tags produces a compact columnar drawing model (flattened WCS geometry, text records, nested
block transforms) plus the byte range of every top-level entity. The byte ranges are what make
extraction lossless: a window of the drawing can later be rebuilt as a small real DXF from the
original tags, with original handles, styles and blocks (see `subdoc.py`).

The source file is only ever opened for reading.
"""

from __future__ import annotations

import hashlib
import math
import pickle
from array import array
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ezdxf.lldxf.const import DXFError
from ezdxf.tools.text import plain_mtext, plain_text

ENTITY_KINDS = (
    "LINE",
    "LWPOLYLINE",
    "POLYLINE",
    "ARC",
    "CIRCLE",
    "ELLIPSE",
    "SPLINE",
    "POINT",
    "SOLID",
    "TRACE",
    "3DFACE",
    "HATCH",
    "LEADER",
    "TEXT",
    "MTEXT",
    "ATTRIB",
    "ATTDEF",
    "INSERT",
    "DIMENSION",
    "MLEADER",
    "MULTILEADER",
    "OTHER",
)
KIND_ID = {k: i for i, k in enumerate(ENTITY_KINDS)}
# The entity types `_Walker.emit` turns into geometry or text. Any other type in a file is counted in the
# inventory and left alone, which is what the viewer reports as not read. Keep in step with `emit`.
READ_KINDS = frozenset(
    (
        "LINE",
        "LWPOLYLINE",
        "POLYLINE",
        "ARC",
        "CIRCLE",
        "ELLIPSE",
        "SPLINE",
        "POINT",
        "SOLID",
        "TRACE",
        "3DFACE",
        "HATCH",
        "LEADER",
        "TEXT",
        "ATTRIB",
        "MTEXT",
        "INSERT",
        "DIMENSION",
    )
)
MAX_BLOCK_DEPTH = 16
_ARC_TOL = 1e-4  # sagitta as a fraction of the radius, independent of drawing units


@dataclass(slots=True)
class Layer:
    name: str
    color: int = 7
    linetype: str = "Continuous"
    off: bool = False
    frozen: bool = False


@dataclass(slots=True)
class TextRec:
    """One text in WCS. `src` is the top-level entity that owns it."""

    text: str
    x: float
    y: float
    rotation: float
    height: float
    width_factor: float
    kind: str
    layer: int
    src: int
    handle: str
    block: str = ""
    line_gap: float = 1.0
    halign: int = 0  # 0 left, 1 centre, 2 right, along the text direction
    valign: int = 0  # 0 baseline/bottom, 1 middle, 2 top


@dataclass
class Sections:
    header: tuple[int, int] = (0, 0)
    classes: tuple[int, int] = (0, 0)
    tables: tuple[int, int] = (0, 0)
    blocks: tuple[int, int] = (0, 0)
    entities: tuple[int, int] = (0, 0)
    objects: tuple[int, int] = (0, 0)


@dataclass
class BlockRange:
    name: str
    start: int  # the BLOCK tag
    body: int  # first byte after the BLOCK entity
    end: int  # the ENDBLK tag
    stop: int  # first byte after the ENDBLK entity
    base: tuple[float, float] = (0.0, 0.0)


@dataclass
class DrawingModel:
    """Everything the analysis stages need, without any ezdxf DOM."""

    path: str
    sha256: str
    version: str
    encoding: str
    header: dict[str, str]
    layers: list[Layer]
    sections: Sections
    blocks: dict[str, BlockRange]
    # geometry columns; one row per flattened primitive
    xy: np.ndarray  # (M, 2) vertices
    start: np.ndarray  # (N + 1) offsets into xy
    kind: np.ndarray
    layer: np.ndarray
    color: np.ndarray
    src: np.ndarray
    # top-level entity columns
    ent_handle: list[str]
    ent_kind: np.ndarray
    ent_layer: np.ndarray
    ent_off: np.ndarray
    ent_len: np.ndarray
    ent_paper: np.ndarray
    ent_block: list[str]  # referenced block name, '' when none
    texts: list[TextRec]
    diagnostics: list[dict] = field(default_factory=list)
    inventory: dict[str, int] = field(default_factory=dict)

    @property
    def n_prims(self) -> int:
        return len(self.kind)

    def points(self, i: int) -> np.ndarray:
        return self.xy[self.start[i] : self.start[i + 1]]

    def layer_name(self, i: int) -> str:
        return self.layers[i].name

    def layer_visible(self) -> np.ndarray:
        return np.array([not (ly.off or ly.frozen) for ly in self.layers], dtype=bool)

    def save(self, path: Path) -> None:
        with path.open("wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path: Path) -> DrawingModel:
        with path.open("rb") as f:
            return pickle.load(f)


class _Reader:
    """Pairs of (code, value) lines with byte offsets, over a seekable binary file."""

    def __init__(self, f):
        self.f = f
        self.pos = f.tell()

    def seek(self, pos: int) -> None:
        self.f.seek(pos)
        self.pos = pos

    def __iter__(self):
        return self

    def __next__(self) -> tuple[bytes, bytes, int]:
        at = self.pos
        readline = self.f.readline
        code = readline()
        value = readline()
        if not value:
            raise StopIteration
        self.pos = at + len(code) + len(value)
        return code.strip(), value.rstrip(b"\r\n"), at


def _entity_groups(rd: _Reader, stop_values: tuple[bytes, ...], stop_at: int | None = None):
    """Yield (kind, tags, children, start, end), with POLYLINE/INSERT followers folded into their parent.

    `tags` is a list of (code, value) for the entity. `end` is the first byte after the entity,
    including its VERTEX/ATTRIB/SEQEND followers.
    """
    kind: str | None = None
    tags: list = []
    children: list = []
    start = 0
    open_parent = False
    child_kind: str | None = None
    child_tags: list = []

    def close_child():
        nonlocal child_kind, child_tags
        if child_kind and child_kind != "SEQEND":
            children.append((child_kind, child_tags))
        child_kind, child_tags = None, []

    for code, value, at in rd:
        if stop_at is not None and at >= stop_at:
            break
        if code == b"0":
            name = value.decode("ascii", "replace")
            if open_parent and name in ("VERTEX", "ATTRIB", "SEQEND"):
                close_child()
                child_kind, child_tags = name, []
                continue
            if kind is not None:
                close_child()
                yield kind, tags, children, start, at
            kind, tags, children, open_parent = None, [], [], False
            if value in stop_values:
                return
            kind, start = name, at
            open_parent = name == "POLYLINE"
            continue
        if child_kind is not None:
            child_tags.append((code, value))
        elif kind is not None:
            tags.append((code, value))
            if code == b"66" and kind == "INSERT" and value.strip() == b"1":
                open_parent = True
    if kind is not None:
        close_child()
        yield kind, tags, children, start, rd.pos


def _fields(tags: list) -> dict[bytes, bytes]:
    """First value of each code; repeated codes need the raw tag list."""
    d: dict[bytes, bytes] = {}
    for c, v in tags:
        d.setdefault(c, v)
    return d


def _f(d: dict, code: bytes, default: float = 0.0) -> float:
    v = d.get(code)
    return float(v) if v is not None else default


def _i(d: dict, code: bytes, default: int = 0) -> int:
    v = d.get(code)
    return int(v) if v is not None else default


Affine = tuple[float, float, float, float, float, float]
IDENT: Affine = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _mul(p: Affine, q: Affine) -> Affine:
    a, b, c, d, e, f = p
    a2, b2, c2, d2, e2, f2 = q
    return (
        a * a2 + c * b2,
        b * a2 + d * b2,
        a * c2 + c * d2,
        b * c2 + d * d2,
        a * e2 + c * f2 + e,
        b * e2 + d * f2 + f,
    )


def _apply(t: Affine, x: float, y: float) -> tuple[float, float]:
    return t[0] * x + t[2] * y + t[4], t[1] * x + t[3] * y + t[5]


def _ocs(d: dict) -> Affine:
    """Only the mirrored extrusion is common in 2D drafting; it flips X."""
    if _f(d, b"230", 1.0) < 0:
        return (-1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    return IDENT


def _arc_points(cx, cy, r, a0, a1) -> list[tuple[float, float]]:
    sweep = (a1 - a0) % (2 * math.pi)
    if sweep <= 0:
        sweep = 2 * math.pi
    step = 2 * math.acos(1 - _ARC_TOL)
    n = min(256, max(2, math.ceil(sweep / step)))
    return [(cx + r * math.cos(a0 + sweep * i / n), cy + r * math.sin(a0 + sweep * i / n)) for i in range(n + 1)]


def _bulge_points(x0, y0, x1, y1, bulge) -> list[tuple[float, float]]:
    """Intermediate points of a bulged segment, end point excluded."""
    if abs(bulge) < 1e-9:
        return [(x0, y0)]
    dx, dy = x1 - x0, y1 - y0
    chord = math.hypot(dx, dy)
    if chord < 1e-12:
        return [(x0, y0)]
    angle = 4 * math.atan(bulge)
    r = chord / (2 * math.sin(abs(angle) / 2))
    h = r * math.cos(abs(angle) / 2) * (1 if abs(bulge) <= 1 else -1)
    sign = 1 if bulge > 0 else -1
    cx = (x0 + x1) / 2 - sign * h * dy / chord
    cy = (y0 + y1) / 2 + sign * h * dx / chord
    a0 = math.atan2(y0 - cy, x0 - cx)
    step = 2 * math.acos(1 - _ARC_TOL)
    n = min(128, max(2, math.ceil(abs(angle) / step)))
    return [(cx + abs(r) * math.cos(a0 + angle * i / n), cy + abs(r) * math.sin(a0 + angle * i / n)) for i in range(n)]


def _lwpoly_points(tags: list) -> tuple[list[tuple[float, float]], bool]:
    verts: list[list[float]] = []
    closed = False
    for c, v in tags:
        if c == b"10":
            verts.append([float(v), 0.0, 0.0])
        elif c == b"20" and verts:
            verts[-1][1] = float(v)
        elif c == b"42" and verts:
            verts[-1][2] = float(v)
        elif c == b"70":
            closed = bool(int(v) & 1)
    return _expand_bulges(verts, closed), closed


def _expand_bulges(verts: list[list[float]], closed: bool) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    n = len(verts)
    for i in range(n if closed else max(0, n - 1)):
        x0, y0, b = verts[i]
        x1, y1, _ = verts[(i + 1) % n]
        pts.extend(_bulge_points(x0, y0, x1, y1, b))
    if verts:
        pts.append((verts[0][0], verts[0][1]) if closed else (verts[-1][0], verts[-1][1]))
    return pts


def _repeated_xy(tags: list, xcode: bytes = b"10", ycode: bytes = b"20") -> list[tuple[float, float]]:
    pts: list[list[float]] = []
    for c, v in tags:
        if c == xcode:
            pts.append([float(v), 0.0])
        elif c == ycode and pts:
            pts[-1][1] = float(v)
    return [(p[0], p[1]) for p in pts]


def _spline_points(tags: list) -> list[tuple[float, float]]:
    fit = _repeated_xy(tags, b"11", b"21")
    if len(fit) >= 2:
        return fit
    ctrl = _repeated_xy(tags)
    if len(ctrl) < 2:
        return ctrl
    degree = next((int(v) for c, v in tags if c == b"71"), 3)
    knots = [float(v) for c, v in tags if c == b"40"]
    weights = [float(v) for c, v in tags if c == b"41"]
    try:
        from ezdxf.math import BSpline, Vec3

        spline = BSpline([Vec3(x, y) for x, y in ctrl], order=degree + 1, knots=knots or None, weights=weights or None)
        return [(p.x, p.y) for p in spline.approximate(max(8, 4 * len(ctrl)))]
    except (DXFError, ValueError, ZeroDivisionError, IndexError):
        return ctrl


def _ellipse_points(d: dict) -> list[tuple[float, float]]:
    cx, cy = _f(d, b"10"), _f(d, b"20")
    mx, my = _f(d, b"11"), _f(d, b"21")
    ratio = _f(d, b"40", 1.0)
    t0, t1 = _f(d, b"41"), _f(d, b"42", 2 * math.pi)
    sweep = (t1 - t0) % (2 * math.pi) or 2 * math.pi
    n = max(8, math.ceil(sweep / math.radians(3)))
    out = []
    for i in range(n + 1):
        t = t0 + sweep * i / n
        cos_t, sin_t = math.cos(t), math.sin(t)
        out.append((cx + mx * cos_t - ratio * my * sin_t, cy + my * cos_t + ratio * mx * sin_t))
    return out


def _hatch_loops(tags: list) -> list[list[tuple[float, float]]]:
    """The boundary loops of a hatch, each as a polyline. Only the boundary data is read: a hatch also carries a
    seed point and a pattern definition, and taking every coordinate in it as outline stretched hatches across a whole
    drawing (one reached 469 000 units from where it sits)."""
    first = next((k for k, (c, _) in enumerate(tags) if c == b"91"), None)
    if first is None:
        return []
    loops: list[list[tuple[float, float]]] = []
    k, n = first + 1, len(tags)
    after = (b"75", b"76", b"98")  # hatch style, pattern type and seed points come after the last loop
    while k < n and tags[k][0] not in after:
        if tags[k][0] != b"92":
            k += 1
            continue
        end = k + 1
        while end < n and tags[end][0] not in (b"92", b"97", *after):
            end += 1
        pts = _hatch_path(int(tags[k][1]), tags[k + 1 : end])
        if len(pts) >= 2:
            loops.append(pts)
        k = end
    return loops


def _hatch_path(flags: int, data: list) -> list[tuple[float, float]]:
    """One boundary path: a polyline (bit 2 of its flags), else a chain of line, arc, ellipse and spline edges."""
    if flags & 2:
        verts: list[list[float]] = []
        closed = False
        for c, v in data:
            if c == b"73":
                closed = bool(int(v))
            elif c == b"10":
                verts.append([float(v), 0.0, 0.0])
            elif c == b"20" and verts:
                verts[-1][1] = float(v)
            elif c == b"42" and verts:
                verts[-1][2] = float(v)
        return _expand_bulges(verts, closed)
    edges: list[list[tuple[bytes, bytes]]] = []
    for c, v in data:
        if c == b"72":
            edges.append([(c, v)])
        elif edges:
            edges[-1].append((c, v))
    pts: list[tuple[float, float]] = []
    for edge in edges:
        f: dict[bytes, list[float]] = {}
        for c, v in edge[1:]:
            f.setdefault(c, []).append(float(v))

        def one(code: bytes, default: float = 0.0, f=f) -> float:
            return f.get(code, [default])[0]

        kind = int(edge[0][1])
        ccw = one(b"73", 1.0) != 0
        # DXF stores the angles of a clockwise edge as complements (360 - angle), start and end swapped; undo that, draw the
        # counter-clockwise arc, and run it the way the edge runs
        lo, hi = (one(b"50"), one(b"51", 360.0)) if ccw else (360.0 - one(b"51", 360.0), 360.0 - one(b"50"))
        if kind == 1:
            seg = [(one(b"10"), one(b"20")), (one(b"11"), one(b"21"))]
        elif kind == 2:
            seg = _arc_points(one(b"10"), one(b"20"), one(b"40"), math.radians(lo), math.radians(hi))
            seg = seg if ccw else seg[::-1]
        elif kind == 3:
            ratio = one(b"40", 1.0) or 1.0
            lo, hi = (
                math.atan2(math.sin(math.radians(a)) / ratio, math.cos(math.radians(a))) for a in (lo, hi)
            )  # angles to parameters
            ellipse = {
                b"10": one(b"10"),
                b"20": one(b"20"),
                b"11": one(b"11"),
                b"21": one(b"21"),
                b"40": ratio,
                b"41": lo,
                b"42": hi,
            }
            seg = _ellipse_points(ellipse)
            seg = seg if ccw else seg[::-1]
        elif kind == 4:
            seg = list(zip(f.get(b"10", []), f.get(b"20", []), strict=False))
        else:
            continue
        pts.extend(p for p in seg if not pts or abs(p[0] - pts[-1][0]) + abs(p[1] - pts[-1][1]) > 1e-9)
    return pts


class _Builder:
    def __init__(self, layers: list[Layer], encoding: str):
        self.layers = layers
        self.layer_ids = {ly.name: i for i, ly in enumerate(layers)}
        self.encoding = encoding
        self.xy = array("d")
        self.start = array("Q", [0])
        self.kind = array("B")
        self.layer = array("H")
        self.color = array("h")
        self.src = array("I")
        self.texts: list[TextRec] = []

    def layer_id(self, raw: bytes | None, inherit: int) -> int:
        name = raw.decode(self.encoding, "replace") if raw is not None else "0"
        if name == "0" and inherit >= 0:
            return inherit
        lid = self.layer_ids.get(name)
        if lid is None:
            lid = len(self.layers)
            self.layers.append(Layer(name))
            self.layer_ids[name] = lid
        return lid

    def add(self, kind: str, lid: int, color: int, src: int, t: Affine, pts: list[tuple[float, float]]) -> None:
        if len(pts) < 1:
            return
        a, b, c, d, e, f = t
        extend = self.xy.extend
        for x, y in pts:
            extend((a * x + c * y + e, b * x + d * y + f))
        self.start.append(len(self.xy) // 2)
        self.kind.append(KIND_ID[kind])
        self.layer.append(min(lid, 65535))
        self.color.append(max(-32768, min(color, 32767)))
        self.src.append(src)


class _Walker:
    """Emits flattened primitives for one entity, descending into referenced blocks."""

    def __init__(self, f, b: _Builder, blocks: dict[str, BlockRange], diagnostics: list[dict]):
        self.rd = _Reader(f)
        self.b = b
        self.blocks = blocks
        self.diag = diagnostics
        self.parsed: dict[str, list] = {}

    def block_body(self, name: str) -> list:
        cached = self.parsed.get(name)
        if cached is not None:
            return cached
        br = self.blocks.get(name)
        if br is None:
            self.parsed[name] = []
            return self.parsed[name]
        rd = _Reader(self.rd.f)
        rd.seek(br.body)
        body = [(k, t, c) for k, t, c, _, _ in _entity_groups(rd, (b"ENDBLK",), stop_at=br.end + 1)]
        self.parsed[name] = body
        return body

    def emit(self, kind, tags, children, t: Affine, inherit: int, inherit_color: int, src: int, handle, path, depth):
        b = self.b
        d = _fields(tags)
        lid = b.layer_id(d.get(b"8"), inherit)
        color = _i(d, b"62", 256)
        if color == 0:
            color = inherit_color
        if d.get(b"60", b"0").strip() == b"1":
            return
        ocs = _ocs(d)
        tt = _mul(t, ocs) if ocs is not IDENT else t
        if kind == "LINE":
            b.add(kind, lid, color, src, tt, [(_f(d, b"10"), _f(d, b"20")), (_f(d, b"11"), _f(d, b"21"))])
        elif kind == "LWPOLYLINE":
            pts, _ = _lwpoly_points(tags)
            b.add(kind, lid, color, src, tt, pts)
        elif kind == "POLYLINE":
            flags = _i(d, b"70")
            if flags & (16 | 64):  # polygon and polyface meshes have no plan outline
                return
            verts = []
            for ck, ct in children:
                if ck != "VERTEX":
                    continue
                cd = _fields(ct)
                if _i(cd, b"70") & 16:  # spline frame control point
                    continue
                verts.append([_f(cd, b"10"), _f(cd, b"20"), _f(cd, b"42")])
            b.add(kind, lid, color, src, tt, _expand_bulges(verts, bool(flags & 1)))
        elif kind == "ARC":
            b.add(
                kind,
                lid,
                color,
                src,
                tt,
                _arc_points(
                    _f(d, b"10"),
                    _f(d, b"20"),
                    _f(d, b"40"),
                    math.radians(_f(d, b"50")),
                    math.radians(_f(d, b"51")),
                ),
            )
        elif kind == "CIRCLE":
            b.add(kind, lid, color, src, tt, _arc_points(_f(d, b"10"), _f(d, b"20"), _f(d, b"40"), 0.0, 2 * math.pi))
        elif kind == "ELLIPSE":
            b.add(kind, lid, color, src, t, _ellipse_points(d))
        elif kind == "SPLINE":
            b.add(kind, lid, color, src, t, _spline_points(tags))
        elif kind == "POINT":
            b.add(kind, lid, color, src, tt, [(_f(d, b"10"), _f(d, b"20"))])
        elif kind in ("SOLID", "TRACE", "3DFACE"):
            p = [
                (_f(d, b"10"), _f(d, b"20")),
                (_f(d, b"11"), _f(d, b"21")),
                (_f(d, b"13"), _f(d, b"23")),
                (_f(d, b"12"), _f(d, b"22")),
            ]
            b.add(kind, lid, color, src, tt, p)
        elif kind == "HATCH":
            for loop in _hatch_loops(tags):
                b.add(kind, lid, color, src, tt, loop)
        elif kind == "LEADER":
            b.add(kind, lid, color, src, t, _repeated_xy(tags))
        elif kind == "TEXT" or kind == "ATTRIB":
            self.text(kind, d, tt, lid, src, handle, path)
        elif kind == "MTEXT":
            self.mtext(tags, d, tt, lid, src, handle, path)
        elif kind == "INSERT":
            self.insert(tags, d, children, tt, lid, color, src, handle, path, depth)
        elif kind == "DIMENSION":
            name = d.get(b"2", b"").decode(b.encoding, "replace")
            if name and depth < MAX_BLOCK_DEPTH:
                self.walk_block(name, t, lid, color, src, handle, path, depth)

    def walk_block(self, name, t, inherit, color, src, handle, path, depth):
        if name in path:
            self.diag.append({"code": "BLOCK_CYCLE", "severity": "WARNING", "message": name})
            return
        for kind, tags, children in self.block_body(name):
            self.emit(kind, tags, children, t, inherit, color, src, handle, (*path, name), depth + 1)

    def insert(self, tags, d, children, t, lid, color, src, handle, path, depth):
        name = d.get(b"2", b"").decode(self.b.encoding, "replace")
        br = self.blocks.get(name)
        if br is None or depth >= MAX_BLOCK_DEPTH:
            return
        sx, sy = _f(d, b"41", 1.0), _f(d, b"42", 1.0)
        rot = math.radians(_f(d, b"50"))
        cos_r, sin_r = math.cos(rot), math.sin(rot)
        ix, iy = _f(d, b"10"), _f(d, b"20")
        cols, rows = max(1, _i(d, b"70", 1)), max(1, _i(d, b"71", 1))
        dcol, drow = _f(d, b"44"), _f(d, b"45")
        for row in range(rows):
            for col in range(cols):
                ox, oy = col * dcol, row * drow
                px = ix + ox * cos_r - oy * sin_r
                py = iy + ox * sin_r + oy * cos_r
                local: Affine = (cos_r * sx, sin_r * sx, -sin_r * sy, cos_r * sy, px, py)
                tr = _mul(t, local)
                tr = _mul(tr, (1.0, 0.0, 0.0, 1.0, -br.base[0], -br.base[1]))
                self.walk_block(name, tr, lid, color, src, handle, path, depth)
        for ck, ct in children:
            if ck == "ATTRIB":
                self.emit("ATTRIB", ct, [], t, lid, color, src, handle, path, depth)

    def text(self, kind, d, t, lid, src, handle, path):
        raw = d.get(b"1", b"").decode(self.b.encoding, "replace")
        s = plain_text(raw).strip()
        if not s:
            return
        ha, va = _i(d, b"72"), _i(d, b"74" if kind == "ATTRIB" else b"73")
        if ha or va:
            x, y = _f(d, b"11"), _f(d, b"21")
        else:
            x, y = _f(d, b"10"), _f(d, b"20")
        wx, wy = _apply(t, x, y)
        rot = math.radians(_f(d, b"50"))
        ux, uy = math.cos(rot), math.sin(rot)
        dx, dy = t[0] * ux + t[2] * uy, t[1] * ux + t[3] * uy
        scale = math.hypot(t[2], t[3]) or 1.0
        self.b.texts.append(
            TextRec(
                text=s,
                x=wx,
                y=wy,
                rotation=math.degrees(math.atan2(dy, dx)) % 360,
                height=_f(d, b"40", 1.0) * scale,
                width_factor=_f(d, b"41", 1.0) or 1.0,
                kind=kind,
                layer=lid,
                src=src,
                handle=handle,
                block=path[-1] if path else "",
                halign={0: 0, 1: 1, 2: 2, 4: 1}.get(ha, 0),
                valign={0: 0, 1: 0, 2: 1, 3: 2}.get(va, 0),
            )
        )

    def mtext(self, tags, d, t, lid, src, handle, path):
        enc = self.b.encoding
        chunks = [v.decode(enc, "replace") for c, v in tags if c == b"3"]
        chunks.append(d.get(b"1", b"").decode(enc, "replace"))
        raw = "".join(chunks)
        try:
            s = plain_mtext(raw, split=False).replace("\r", "\n").strip()
        except (ValueError, IndexError):
            s = raw.strip()
        if not s:
            return
        wx, wy = _apply(t, _f(d, b"10"), _f(d, b"20"))
        if b"11" in d:
            ux, uy = _f(d, b"11"), _f(d, b"21")
        else:
            rot = math.radians(_f(d, b"50"))
            ux, uy = math.cos(rot), math.sin(rot)
        dx, dy = t[0] * ux + t[2] * uy, t[1] * ux + t[3] * uy
        scale = math.hypot(t[2], t[3]) or 1.0
        attach = _i(d, b"71", 1) or 1
        self.b.texts.append(
            TextRec(
                text=s,
                x=wx,
                y=wy,
                rotation=math.degrees(math.atan2(dy, dx)) % 360,
                height=_f(d, b"40", 1.0) * scale,
                width_factor=1.0,
                kind="MTEXT",
                layer=lid,
                src=src,
                handle=handle,
                block=path[-1] if path else "",
                line_gap=_f(d, b"44", 1.0) or 1.0,
                halign=(attach - 1) % 3,
                valign=2 - (attach - 1) // 3,
            )
        )


def _read_tables(rd: _Reader, encoding_hint: str):
    """Header variables, layer table and section ranges come from one cheap pass."""
    header: dict[str, str] = {}
    layers: list[Layer] = []
    secs = Sections()
    blocks: dict[str, BlockRange] = {}
    section: str | None = None
    sec_start = 0
    var = ""
    cur: dict | None = None
    in_block: BlockRange | None = None
    blk_state = 0
    pending_section = False
    at_section = 0
    for code, value, at in rd:
        if pending_section:
            if code == b"2":
                section = value.decode("ascii", "replace")
                sec_start = at_section
            pending_section = False
            if section == "ENTITIES":
                # the entity pass handles this section; only find its end later
                secs.entities = (rd.pos, -1)
                return header, layers, secs, blocks
            continue
        if code == b"0" and value == b"SECTION":
            pending_section = True
            at_section = at
            continue
        if code == b"0" and value == b"ENDSEC":
            rng = (sec_start, rd.pos)
            if section == "HEADER":
                secs.header = rng
            elif section == "CLASSES":
                secs.classes = rng
            elif section == "TABLES":
                secs.tables = rng
            elif section == "BLOCKS":
                secs.blocks = rng
                if blk_state == 3 and in_block is not None:
                    in_block.stop = at
                    blocks[in_block.name] = in_block
            section = None
            continue
        if section == "HEADER":
            if code == b"9":
                var = value.decode("ascii", "replace")
            elif var and var not in header:
                header[var] = value.decode("latin-1").strip()
        elif section == "TABLES":
            if code == b"0":
                cur = {} if value == b"LAYER" else None
                if cur is not None:
                    layers.append(Layer(""))
            elif cur is not None and layers:
                ly = layers[-1]
                if code == b"2":
                    ly.name = value.decode(encoding_hint, "replace")
                elif code == b"62":
                    c = int(value)
                    ly.color, ly.off = abs(c), c < 0
                elif code == b"70":
                    ly.frozen = bool(int(value) & 1)
                elif code == b"6":
                    ly.linetype = value.decode(encoding_hint, "replace")
        elif section == "BLOCKS":
            if code == b"0":
                if blk_state == 3 and in_block is not None:
                    in_block.stop = at
                    blocks[in_block.name] = in_block
                    in_block, blk_state = None, 0
                if value == b"BLOCK":
                    in_block = BlockRange("", at, 0, 0, 0)
                    blk_state = 1
                elif in_block is not None:
                    if blk_state == 1:
                        in_block.body = at
                        blk_state = 2
                    if value == b"ENDBLK":
                        in_block.end = at
                        blk_state = 3
            elif blk_state == 1 and in_block is not None:
                if code == b"2" and not in_block.name:
                    in_block.name = value.decode(encoding_hint, "replace")
                elif code == b"10":
                    in_block.base = (float(value), in_block.base[1])
                elif code == b"20":
                    in_block.base = (in_block.base[0], float(value))
    return header, layers, secs, blocks


def _encoding(header: dict[str, str]) -> str:
    version = header.get("$ACADVER", "AC1009")
    if version >= "AC1021":
        return "utf-8"
    page = header.get("$DWGCODEPAGE", "ANSI_1252").replace("ANSI_", "cp")
    return page if page.startswith("cp") else "cp1252"


def _sniff_version(path: Path) -> str:
    with path.open("rb") as f:
        head = f.read(4096)
    i = head.find(b"$ACADVER")
    if i < 0:
        return "AC1009"
    return head[i:].split(b"\n")[3].strip().decode("ascii", "replace")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def read_drawing(path: str | Path, progress=None) -> DrawingModel:
    """Build the drawing model. Malformed entities are skipped and reported, never fatal."""
    path = Path(path)
    sha = sha256_file(path)
    enc = "utf-8" if _sniff_version(path) >= "AC1021" else "cp1252"
    diagnostics: list[dict] = []
    with path.open("rb", buffering=1 << 20) as f:
        rd = _Reader(f)
        header, layers, secs, blocks = _read_tables(rd, enc)
        enc = _encoding(header)
        if not layers or layers[0].name != "0":
            if not any(ly.name == "0" for ly in layers):
                layers.insert(0, Layer("0"))
        if progress:
            progress("tables", rd.pos)
        builder = _Builder(layers, enc)
        ent_handle: list[str] = []
        ent_kind = array("B")
        ent_layer = array("H")
        ent_off = array("Q")
        ent_len = array("I")
        ent_paper = array("B")
        ent_block: list[str] = []
        inventory: Counter[str] = Counter()
        walker = _Walker(open(path, "rb", buffering=1 << 16), builder, blocks, diagnostics)
        ent_rd = _Reader(f)
        ent_rd.seek(secs.entities[0])
        bad = 0
        for kind, tags, children, start, end in _entity_groups(ent_rd, (b"ENDSEC",)):
            inventory[kind] += 1
            d = _fields(tags)
            src = len(ent_handle)
            handle = d.get(b"5", b"").decode("ascii", "replace")
            ent_handle.append(handle)
            ent_kind.append(KIND_ID.get(kind, KIND_ID["OTHER"]))
            ent_layer.append(min(builder.layer_id(d.get(b"8"), -1), 65535))
            ent_off.append(start)
            ent_len.append(end - start)
            paper = _i(d, b"67") == 1
            ent_paper.append(1 if paper else 0)
            ent_block.append(d.get(b"2", b"").decode(enc, "replace") if kind in ("INSERT", "DIMENSION") else "")
            if paper:
                continue
            try:
                walker.emit(kind, tags, children, IDENT, -1, 256, src, handle, (), 0)
            except (ValueError, KeyError, IndexError, ZeroDivisionError, OverflowError) as exc:
                bad += 1
                if bad <= 50:
                    diagnostics.append(
                        {"code": "BAD_ENTITY", "severity": "WARNING", "handle": handle, "message": f"{kind}: {exc}"}
                    )
        secs.entities = (secs.entities[0], ent_rd.pos)
        walker.rd.f.close()
    if bad:
        diagnostics.append({"code": "BAD_ENTITY_COUNT", "severity": "WARNING", "message": f"{bad} entities skipped"})
    return DrawingModel(
        path=str(path),
        sha256=sha,
        version=header.get("$ACADVER", "?"),
        encoding=enc,
        header=header,
        layers=layers,
        sections=secs,
        blocks=blocks,
        xy=np.frombuffer(builder.xy, dtype=np.float64).reshape(-1, 2).copy(),
        start=np.frombuffer(builder.start, dtype=np.uint64).astype(np.int64),
        kind=np.frombuffer(builder.kind, dtype=np.uint8).copy(),
        layer=np.frombuffer(builder.layer, dtype=np.uint16).copy(),
        color=np.frombuffer(builder.color, dtype=np.int16).copy(),
        src=np.frombuffer(builder.src, dtype=np.uint32).copy(),
        ent_handle=ent_handle,
        ent_kind=np.frombuffer(ent_kind, dtype=np.uint8).copy(),
        ent_layer=np.frombuffer(ent_layer, dtype=np.uint16).copy(),
        ent_off=np.frombuffer(ent_off, dtype=np.uint64).astype(np.int64),
        ent_len=np.frombuffer(ent_len, dtype=np.uint32).copy(),
        ent_paper=np.frombuffer(ent_paper, dtype=np.uint8).copy(),
        ent_block=ent_block,
        texts=builder.texts,
        diagnostics=diagnostics,
        inventory=dict(inventory),
    )
