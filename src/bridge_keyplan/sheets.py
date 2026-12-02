"""Sheets, and the parts of a sheet.

A drawing set often holds many sheets side by side in one file. A sheet is a big rectangular frame with a lot inside it. Its
parts are blocks of content that stand apart from each other: a plan, a long section, a key plan, tables, a title block.
Nothing here knows a drawing. Sizes are relative to the drawing's own text height, and the words that name a part come from
`profiles/sheets.json`. A part no word names is called what its shape says (a plan, a table), or "other".
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np
import shapely

from .dxfstream import ENTITY_KINDS, DrawingModel
from .dxfview import DxfView
from .network import _ranges
from .subdoc import SubdocBuilder

Box = tuple[float, float, float, float]
POLYLINE_KINDS = tuple(ENTITY_KINDS.index(k) for k in ("LWPOLYLINE", "POLYLINE"))
LINE = ENTITY_KINDS.index("LINE")
TEXT_WIDTH = 0.62  # a character is about this many text heights wide
LINE_GAP = 1.25


def load_words(path: str | Path | None = None) -> dict:
    if path:
        return json.loads(Path(path).read_text("utf-8"))
    return json.loads(resources.files("bridge_keyplan.profiles").joinpath("sheets.json").read_text("utf-8"))


# ---- frames and sheets


@dataclass
class Frame:
    box: Box
    layer: str
    content: int = 0

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]


@dataclass
class Sheet:
    index: int  # 1-based, in reading order
    number: str | None  # as the drawing writes it
    box: Box  # the outer frame
    inner: Box  # the innermost frame that still holds the content: the drawing area
    content: int  # primitives and texts inside the frame
    frames: int  # how many frames are nested in the border


def _inside(a: Box, b: Box, tol: float) -> bool:
    return a[0] >= b[0] - tol and a[1] >= b[1] - tol and a[2] <= b[2] + tol and a[3] <= b[3] + tol


def _polyline_frames(view: DxfView, min_side: float, ids: np.ndarray | None = None) -> list[Frame]:
    """Closed polylines whose four corners are the corners of their own box."""
    m = view.model
    w, h = view.x1 - view.x0, view.y1 - view.y0
    out = []
    pick = np.isin(m.kind, POLYLINE_KINDS) & (view.counts == 5) & (w >= min_side) & (h >= min_side)
    if ids is not None:
        pick &= np.isin(np.arange(m.n_prims), ids)
    for i in np.flatnonzero(pick):
        p = m.points(int(i))
        on_x = np.isclose(p[:, 0], view.x0[i]) | np.isclose(p[:, 0], view.x1[i])
        on_y = np.isclose(p[:, 1], view.y0[i]) | np.isclose(p[:, 1], view.y1[i])
        if np.allclose(p[0], p[-1]) and (on_x & on_y).all():
            out.append(
                Frame((float(view.x0[i]), float(view.y0[i]), float(view.x1[i]), float(view.y1[i])), m.layers[view.layer[i]].name)
            )
    return out


def _line_frames(view: DxfView, min_side: float, ids: np.ndarray | None = None) -> list[Frame]:
    """Four lines that meet as a rectangle: two horizontals of the same extent joined by two verticals."""
    m = view.model
    pick = (m.kind == LINE) & (view.counts == 2)
    if ids is not None:
        pick &= np.isin(np.arange(m.n_prims), ids)
    two = np.flatnonzero(pick)
    if not len(two):
        return []
    a, b = m.xy[m.start[two]], m.xy[m.start[two] + 1]
    step = min_side * 0.005
    along_x = (np.abs(a[:, 1] - b[:, 1]) <= step) & (np.abs(a[:, 0] - b[:, 0]) >= min_side)
    along_y = (np.abs(a[:, 0] - b[:, 0]) <= step) & (np.abs(a[:, 1] - b[:, 1]) >= min_side)

    def key(v: float) -> int:
        return int(round(v / step))

    horizontals: dict[tuple[int, int], dict[int, tuple[float, float, float, int]]] = defaultdict(dict)
    for k in np.flatnonzero(along_x):
        lo, hi = sorted((float(a[k, 0]), float(b[k, 0])))
        horizontals[(key(lo), key(hi))][key(float(a[k, 1]))] = (lo, hi, float(a[k, 1]), int(two[k]))
    verticals = set()
    for k in np.flatnonzero(along_y):
        lo, hi = sorted((float(a[k, 1]), float(b[k, 1])))
        verticals.add((key(float(a[k, 0])), key(lo), key(hi)))
    out = []
    for (x0, x1), rows in horizontals.items():
        ys = sorted(rows)
        for i, lo in enumerate(ys):
            for hi in ys[i + 1 : i + 40]:
                if (x0, lo, hi) in verticals and (x1, lo, hi) in verticals and (hi - lo) * step >= min_side:
                    first = rows[lo]
                    out.append(Frame((first[0], first[2], first[1], rows[hi][2]), m.layers[view.layer[first[3]]].name))
    return out


def find_frames(view: DxfView, min_side: float) -> list[Frame]:
    return _polyline_frames(view, min_side) + _line_frames(view, min_side)


def _content(view: DxfView, box: Box, tol: float, visible: np.ndarray) -> int:
    x0, y0, x1, y1 = box
    p = (view.x0 >= x0 - tol) & (view.x1 <= x1 + tol) & (view.y0 >= y0 - tol) & (view.y1 <= y1 + tol) & visible[view.layer]
    t = (view.tx >= x0 - tol) & (view.tx <= x1 + tol) & (view.ty >= y0 - tol) & (view.ty <= y1 + tol) & visible[view.tlayer]
    return int(p.sum() + t.sum())


def _sheet_number(view: DxfView, box: Box, pattern: str) -> str | None:
    """The number the sheet writes for itself: inside its frame first, else just above it."""
    rx = re.compile(pattern, re.I)
    x0, y0, x1, y1 = box
    h = y1 - y0
    near = np.flatnonzero((view.tx >= x0) & (view.tx <= x1) & (view.ty >= y0) & (view.ty <= y1 + 0.25 * h))
    found = []
    for i in near:
        hit = rx.search(view.strings[i])
        if hit:
            found.append((not (y0 <= view.ty[i] <= y1), abs(view.tx[i] - (x0 + x1) / 2), hit.group(1)))
    return min(found)[2] if found else None


def find_sheets(view: DxfView, words: dict | None = None) -> list[Sheet]:
    """The sheets of a drawing: the repeated frame with the most inside it, outermost where frames are nested. A drawing with
    no such frame is one sheet, its own body."""
    words = words or load_words()
    lim = words["limits"]
    bounds = view.meta()["bounds"]["robust"]
    if bounds is None:
        return []
    visible = view.model.layer_visible()
    span = max(bounds[2] - bounds[0], bounds[3] - bounds[1])
    tol = span * lim["min_frame_share"] * 0.02
    frames = find_frames(view, span * lim["min_frame_share"])
    for f in frames:
        f.content = _content(view, f.box, tol, visible)
    frames = [f for f in frames if f.content >= lim["min_content"]]
    if not frames:
        box = (bounds[0], bounds[1], bounds[2], bounds[3])
        return [Sheet(1, None, box, box, _content(view, box, tol, visible), 0)]

    st = lim["size_tolerance"]
    clusters: list[list[Frame]] = []
    for f in sorted(frames, key=lambda f: (-f.width, -f.height)):
        for c in clusters:
            if abs(f.width - c[0].width) <= st * c[0].width and abs(f.height - c[0].height) <= st * c[0].height:
                c.append(f)
                break
        else:
            clusters.append([f])

    def outer_of(c: list[Frame]) -> list[Frame]:
        unique = {tuple(round(v, 3) for v in f.box): f for f in c}.values()
        return [f for f in unique if not any(g is not f and _inside(f.box, g.box, tol) for g in unique)]

    scored = [(sum(f.content for f in outer_of(c)), outer_of(c)) for c in clusters]
    best = max(scored, key=lambda s: s[0])
    several = [s for s in scored if len(s[1]) >= 2 and s[0] >= lim["multi_sheet_share"] * best[0]]
    chosen = max(several, key=lambda s: s[0])[1] if several else best[1]

    median_h = float(np.median([f.height for f in chosen]))
    chosen.sort(key=lambda f: (-round((f.box[1] + f.box[3]) / 2 / (0.5 * median_h)), f.box[0]))
    sheets = []
    for n, f in enumerate(chosen, 1):
        nested = [g for g in frames if g is not f and _inside(g.box, f.box, tol) and g.content >= 0.9 * f.content]
        inner = min(nested, key=lambda g: g.width * g.height).box if nested else f.box
        sheets.append(Sheet(n, _sheet_number(view, f.box, words["sheet_number"]), f.box, inner, f.content, 1 + len(nested)))
    return sheets


def entities_in(view: DxfView, box: Box, tol: float = 0.0) -> list[int]:
    """The top-level entities that belong in a box: those with most of their geometry and text inside it. An entity that
    draws nothing the parser reads (an embedded object, say) cannot be placed, so it is left out."""
    m = view.model
    n = len(m.ent_handle)
    x0, y0, x1, y1 = box
    p_in = (view.x0 >= x0 - tol) & (view.x1 <= x1 + tol) & (view.y0 >= y0 - tol) & (view.y1 <= y1 + tol)
    text_src = np.array([t.src for t in m.texts], dtype=np.intp)
    t_in = (view.tx >= x0 - tol) & (view.tx <= x1 + tol) & (view.ty >= y0 - tol) & (view.ty <= y1 + tol)
    total = np.bincount(m.src, minlength=n) + np.bincount(text_src, minlength=n)
    inside = np.bincount(m.src[p_in], minlength=n) + np.bincount(text_src[t_in], minlength=n)
    return np.flatnonzero((total > 0) & (inside * 2 >= total)).tolist()


def entities_by_part(view: DxfView, parts: list[Part]) -> list[list[int]]:
    """The top-level entities of each part: an entity goes to the part that holds most of what it draws, so parts whose
    outlines overlap never share one."""
    m = view.model
    n, k = len(m.ent_handle), len(parts)
    owner_p = np.full(m.n_prims, -1, dtype=np.intp)
    owner_t = np.full(len(m.texts), -1, dtype=np.intp)
    for j, part in enumerate(parts):
        owner_p[part.prims] = j
        owner_t[part.texts] = j
    text_src = np.array([t.src for t in m.texts], dtype=np.intp)
    votes = np.zeros((n, k), dtype=np.int64)
    for src, own in ((m.src, owner_p), (text_src, owner_t)):
        held = own >= 0
        np.add.at(votes, (src[held], own[held]), 1)
    chosen = np.where(votes.sum(1) > 0, votes.argmax(1), -1)
    return [np.flatnonzero(chosen == j).tolist() for j in range(k)]


def write_dxf(model: DrawingModel, srcs: list[int], path: str | Path) -> int:
    """A real DXF of those entities, cut from the source by byte range, so layers, styles and blocks are the drafter's own."""
    builder = SubdocBuilder(model)
    try:
        data = builder.build_bytes(srcs)
    finally:
        builder.close()
    Path(path).write_bytes(data)
    return len(data)


# ---- the parts of a sheet


@dataclass
class Part:
    kind: str
    label: str
    box: Box
    prims: np.ndarray = field(repr=False)
    texts: np.ndarray = field(repr=False)
    evidence: dict = field(default_factory=dict)
    shape: object = field(default=None, repr=False)  # the outline of what was grouped, as a shapely geometry

    @property
    def items(self) -> int:
        return len(self.prims) + len(self.texts)


def _text_polygons(view: DxfView, ids: np.ndarray) -> np.ndarray:
    """Each text as the oriented rectangle it fills, from its height, its length and how it is anchored."""
    h = view.th[ids]
    lines = [view.strings[i].split("\n") for i in ids]
    width = np.array([max(len(s) for s in ln) for ln in lines]) * TEXT_WIDTH * h * np.where(view.twf[ids] > 0, view.twf[ids], 1.0)
    height = h * (LINE_GAP * np.array([len(ln) for ln in lines]) - (LINE_GAP - 1.0))
    align = view.talign[ids].astype(int)
    dx = -width * (align % 3) / 2.0
    dy = -height * (align // 3) / 2.0
    corners = np.stack(
        [
            np.stack([dx, dy], 1),
            np.stack([dx + width, dy], 1),
            np.stack([dx + width, dy + height], 1),
            np.stack([dx, dy + height], 1),
        ],
        1,
    )
    a = np.radians(view.trot[ids])
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    x = view.tx[ids][:, None] + corners[:, :, 0] * c - corners[:, :, 1] * s
    y = view.ty[ids][:, None] + corners[:, :, 0] * s + corners[:, :, 1] * c
    return shapely.polygons(np.stack([x, y], 2))


def _rectilinear(view: DxfView, prims: np.ndarray) -> float:
    """The share of linework, by length, that runs along an axis: tables and grids are, a plan is not."""
    if not len(prims):
        return 0.0
    m = view.model
    counts = view.counts[prims]
    xy = m.xy[_ranges(m.start[prims], counts)]
    d = np.diff(xy, axis=0)
    last = np.cumsum(counts)[:-1] - 1  # the step from one primitive to the next is not a segment
    d = np.delete(d, last, axis=0)
    if not len(d):
        return 0.0
    ax, ay = np.abs(d[:, 0]), np.abs(d[:, 1])
    length = np.hypot(ax, ay)
    along = np.minimum(ax, ay) <= 0.01 * np.maximum(ax, ay)
    return float(length[along].sum() / length.sum()) if length.sum() else 0.0


def _gap(a: Box, b: Box) -> float:
    return float(np.hypot(max(a[0] - b[2], b[0] - a[2], 0.0), max(a[1] - b[3], b[1] - a[3], 0.0)))


def _on_border(view: DxfView, inner: Box, tol: float) -> np.ndarray:
    """The frame itself, however it is drawn: a closed outline, or lines laid along its edge in pieces. It would join
    everything that stands against it."""
    x0, y0, x1, y1 = inner
    w, h = x1 - x0, y1 - y0
    outline = (view.x1 - view.x0 >= 0.97 * w) & (view.y1 - view.y0 >= 0.97 * h)
    flat = view.y1 - view.y0 <= 2 * tol
    upright = view.x1 - view.x0 <= 2 * tol
    along_edge = flat & ((np.abs(view.y0 - y0) <= 2 * tol) | (np.abs(view.y0 - y1) <= 2 * tol))
    along_edge |= upright & ((np.abs(view.x0 - x0) <= 2 * tol) | (np.abs(view.x0 - x1) <= 2 * tol))
    return outline | along_edge


def _hits(words: list[str], body: str, compact: str) -> list[str]:
    """The words found in a text. Spacing is ignored, because a heading is often spread out: "L E G E N D S"."""
    return [w for w in words if w in body or w.replace(" ", "") in compact]


def _tight(view: DxfView, prims: np.ndarray, texts: np.ndarray) -> Box:
    xs0, ys0, xs1, ys1 = [], [], [], []
    if len(prims):
        xs0.append(view.x0[prims].min())
        ys0.append(view.y0[prims].min())
        xs1.append(view.x1[prims].max())
        ys1.append(view.y1[prims].max())
    if len(texts):
        xs0.append(view.tx[texts].min())
        ys0.append(view.ty[texts].min())
        xs1.append(view.tx[texts].max())
        ys1.append(view.ty[texts].max())
    return (float(min(xs0)), float(min(ys0)), float(max(xs1)), float(max(ys1)))


def segment_sheet(view: DxfView, sheet: Sheet, words: dict | None = None) -> list[Part]:
    """Split one sheet into the blocks of content that stand apart, and say what each is.

    Every visible primitive and text inside the drawing area is thickened by 1.4 times the drawing's median text height and the
    pieces that touch are one block. Each block is then named from its layers, its words and its shape, and says why. Boxes
    that share their edges (a legend, notes and a title block in one ruled row) stay one block, named for all it holds."""
    words = words or load_words()
    lim, kinds = words["limits"], words["parts"]
    m = view.model
    visible = m.layer_visible()
    x0, y0, x1, y1 = sheet.inner
    w, h = x1 - x0, y1 - y0
    tol = 0.002 * max(w, h)
    border = _on_border(view, sheet.inner, tol)
    inside = (view.x0 >= x0 - tol) & (view.x1 <= x1 + tol) & (view.y0 >= y0 - tol) & (view.y1 <= y1 + tol)
    everything = np.flatnonzero(inside & ~border & visible[view.layer] & (view.counts >= 2))
    # a long line is held back at first: an outline that wraps several boxes would fuse everything it touches
    long = (view.x1 - view.x0 >= lim["spanner_share"] * w) | (view.y1 - view.y0 >= lim["spanner_share"] * h)
    prims, spanners = everything[~long[everything]], everything[long[everything]]
    t_in = (view.tx >= x0) & (view.tx <= x1) & (view.ty >= y0) & (view.ty <= y1) & visible[view.tlayer] & (view.th > 0)
    texts = np.flatnonzero(t_in)
    if not len(everything) and not len(texts):
        return []
    median_h = float(np.median(view.th[texts])) if len(texts) else 0.01 * max(w, h)
    radius = lim["gap_text_heights"] * median_h

    def thick(ids: np.ndarray) -> np.ndarray:
        counts = view.counts[ids]
        lines = shapely.linestrings(m.xy[_ranges(m.start[ids], counts)], indices=np.repeat(np.arange(len(ids)), counts))
        return shapely.buffer(lines, radius, quad_segs=1)

    pieces = [thick(prims)] if len(prims) else []
    # a box drawn round things holds them: its inside counts as drawn, so what floats in it is grouped with its frame
    boxes = _polyline_frames(view, 3 * median_h, everything) + _line_frames(view, 3 * median_h, everything)
    filled = [shapely.box(*f.box) for f in boxes if f.width * f.height <= 0.5 * w * h]
    if filled:
        pieces.append(shapely.buffer(np.array(filled), radius, quad_segs=1))
    if len(texts):
        pieces.append(shapely.buffer(_text_polygons(view, texts), radius, quad_segs=1))
    blobs = shapely.get_parts(shapely.union_all(np.concatenate(pieces)))
    if len(spanners):
        # a long line that touches two or more real blocks is what joins them, so it stays out; one that touches a single
        # block (a track across a plan), or only specks, is part of what it runs through
        wide = thick(spanners)
        held = shapely.STRtree(blobs)
        weight = np.zeros(len(blobs), dtype=int)
        for at in (m.xy[m.start[prims]], np.stack([view.tx[texts], view.ty[texts]], 1)):
            if len(at):
                weight += np.bincount(held.query(shapely.points(at), predicate="intersects")[1], minlength=len(blobs))
        reach = held.query(wide, predicate="intersects")
        real = weight[reach[1]] >= lim["min_part_items"]
        joins = np.bincount(reach[0][real], minlength=len(spanners)) >= 2
        prims = np.concatenate([prims, spanners[~joins]])
        spanners = spanners[joins]
        blobs = shapely.get_parts(shapely.union_all(np.concatenate([*pieces, wide[~joins]])))
    tree = shapely.STRtree(blobs)

    def owners(points: np.ndarray) -> np.ndarray:
        own = np.full(len(points), -1, dtype=np.intp)
        if len(points):
            hit = tree.query(shapely.points(points), predicate="intersects")
            own[hit[0]] = hit[1]
        return own

    own_p = owners(m.xy[m.start[prims]])
    own_t = owners(np.stack([view.tx[texts], view.ty[texts]], 1)) if len(texts) else np.zeros(0, dtype=np.intp)
    profile_layer = np.array([any(k in ly.name.lower() for k in kinds["l_section"]["layers"]) for ly in m.layers] or [False])
    text_of = [s.lower() for s in view.strings]

    def judge(pi: np.ndarray, ti: np.ndarray, box: Box) -> tuple[str, dict, list[str]]:
        body = " ".join(text_of[i] for i in ti)
        compact = re.sub(r"[\s\-_.:]+", "", body)
        n = len(pi) + len(ti)
        share = float((profile_layer[view.layer[pi]].sum() + profile_layer[view.tlayer[ti]].sum()) / n) if n else 0.0
        found = {name: _hits(spec["texts"], body, compact) for name, spec in kinds.items()}
        ortho = _rectilinear(view, pi)
        area = (box[2] - box[0]) * (box[3] - box[1]) / (w * h)
        ev = {
            "items": n,
            "profile_layer_share": round(share, 2),
            "rectilinear": round(ortho, 2),
            "area_share": round(float(area), 3),
        }
        titled = len(found["title_block"]) >= kinds["title_block"]["min_text_hits"] and ortho >= 0.75 * lim["table_rectilinear"]
        ruled = ortho >= 0.75 * lim["table_rectilinear"]
        roles = [
            r
            for r, ok in (
                ("legend", bool(found["legend"]) and ruled),
                ("notes", bool(found["notes"]) and ruled),
                ("title_block", titled),
            )
            if ok
        ]
        if found["key_plan"] and area <= lim["key_plan_share"]:
            return "key_plan", {**ev, "words": found["key_plan"]}, roles
        if share >= kinds["l_section"]["min_layer_share"]:
            return "l_section", {**ev, "rule": "its layers are profile layers"}, roles
        if roles:
            return "+".join(roles), {**ev, "words": sum((found[r] for r in roles), [])}, roles
        if len(found["l_section"]) >= kinds["l_section"]["min_text_hits"]:
            return "l_section", {**ev, "words": found["l_section"]}, roles
        if ortho >= lim["table_rectilinear"] and len(ti) >= 4:
            return "table", {**ev, "rule": "ruled cells with text"}, roles
        if ortho < lim["plan_rectilinear"]:
            return "plan", {**ev, "rule": "linework that is not ruled"}, roles
        return "other", ev, roles

    blocks = []
    for b in range(len(blobs)):
        pi, ti = prims[own_p == b], texts[own_t == b]
        if len(pi) or len(ti):
            blocks.append([_tight(view, pi, ti), pi, ti, [b]])
    big = [r for r in blocks if len(r[1]) + len(r[2]) >= lim["min_part_items"]]
    join = lim["join_text_heights"] * median_h
    for box, pi, ti, blob_ids in (
        r for r in blocks if len(r[1]) + len(r[2]) < lim["min_part_items"]
    ):  # a speck joins the block beside it
        near = min(big, key=lambda r: _gap(box, r[0]), default=None)
        if near is not None and _gap(box, near[0]) <= join:
            near[0] = (min(near[0][0], box[0]), min(near[0][1], box[1]), max(near[0][2], box[2]), max(near[0][3], box[3]))
            near[1], near[2] = np.concatenate([near[1], pi]), np.concatenate([near[2], ti])
            near[3] += blob_ids

    def key_plan_frame(box: Box, ti: np.ndarray) -> Frame | None:
        """The box drawn round a key plan that shares a block with the plan: the smallest one holding its heading."""
        for i in ti:
            body = text_of[i]
            if not _hits(kinds["key_plan"]["texts"], body, re.sub(r"[\s\-_.:]+", "", body)):
                continue
            around = [
                f
                for f in boxes
                if f.box[0] <= view.tx[i] <= f.box[2]
                and f.box[1] <= view.ty[i] <= f.box[3]
                and f.width * f.height <= lim["key_plan_share"] * w * h
            ]
            if around:
                f = min(around, key=lambda f: f.width * f.height)
                if f.width * f.height < 0.5 * (box[2] - box[0]) * (box[3] - box[1]):
                    return f
        return None

    parts: list[Part] = []

    def add(kind: str, ev: dict, box: Box, pi: np.ndarray, ti: np.ndarray, ids: list[int], shape=None) -> None:
        label = words["labels"].get(kind) or " · ".join(words["labels"].get(k, k) for k in kind.split("+"))
        parts.append(
            Part(kind, label, box, pi, ti, ev, shape if shape is not None else shapely.union_all([blobs[i] for i in ids]))
        )

    for box, pi, ti, ids in big:
        shape = None
        frame = key_plan_frame(box, ti)
        if frame is not None:  # the key plan stands against the plan: its frame sets it apart
            fx0, fy0, fx1, fy1 = frame.box
            cx, cy = (view.x0[pi] + view.x1[pi]) / 2, (view.y0[pi] + view.y1[pi]) / 2
            in_p = (cx >= fx0) & (cx <= fx1) & (cy >= fy0) & (cy <= fy1)
            in_t = (view.tx[ti] >= fx0) & (view.tx[ti] <= fx1) & (view.ty[ti] >= fy0) & (view.ty[ti] <= fy1)
            cut, whole = shapely.box(*frame.box), shapely.union_all([blobs[i] for i in ids])
            kp = (pi[in_p], ti[in_t])
            kind, ev, _ = judge(*kp, _tight(view, *kp))
            add(kind, ev, _tight(view, *kp), *kp, ids, whole.intersection(cut))
            pi, ti, shape = pi[~in_p], ti[~in_t], whole.difference(cut)
            if not len(pi) and not len(ti):
                continue
            box = _tight(view, pi, ti)
        kind, ev, _ = judge(pi, ti, box)
        add(kind, ev, box, pi, ti, ids, shape)
    # a few labels and leaders that stand beside a big part (structure labels over a long section, say) are part of it
    few = 3 * lim["min_part_items"]
    for part in sorted(parts, key=lambda q: q.items):
        if part.items >= few or part.kind not in ("plan", "l_section", "other"):
            continue
        bigger = [q for q in parts if q is not part and q.items >= few]
        near = min(bigger, key=lambda q: part.shape.distance(q.shape), default=None)
        if near is None or part.shape.distance(near.shape) > lim["fold_share"] * h:
            continue
        near.prims = np.concatenate([near.prims, part.prims])
        near.texts = np.concatenate([near.texts, part.texts])
        near.box = _tight(view, near.prims, near.texts)
        near.shape = shapely.union_all([near.shape, part.shape])
        near.evidence = {**near.evidence, "items": near.items, "folded_in": near.evidence.get("folded_in", 0) + 1}
        parts.remove(part)
    # the long lines go with the part they run through the middle of
    for i in spanners:
        mid = ((view.x0[i] + view.x1[i]) / 2, (view.y0[i] + view.y1[i]) / 2)
        owner = min(parts, key=lambda p: _gap((*mid, *mid), p.box), default=None)
        if owner is not None:
            owner.prims = np.append(owner.prims, i)
    return sorted(parts, key=lambda p: -p.items)


def coverage(view: DxfView, sheet: Sheet, parts: list[Part]) -> dict:
    """How much of what is visible in the sheet's drawing area the parts account for."""
    m = view.model
    visible = m.layer_visible()
    x0, y0, x1, y1 = sheet.inner
    w, h = x1 - x0, y1 - y0
    border = _on_border(view, sheet.inner, 0.002 * max(w, h))
    inside = (view.x0 >= x0) & (view.x1 <= x1) & (view.y0 >= y0) & (view.y1 <= y1)
    prims = int((inside & ~border & visible[view.layer] & (view.counts >= 2)).sum())
    texts = int(((view.tx >= x0) & (view.tx <= x1) & (view.ty >= y0) & (view.ty <= y1) & visible[view.tlayer]).sum())
    got_p, got_t = sum(len(p.prims) for p in parts), sum(len(p.texts) for p in parts)
    return {
        "primitives": prims,
        "texts": texts,
        "in_parts": got_p + got_t,
        "share": round((got_p + got_t) / max(prims + texts, 1), 4),
    }


def layer_map(view: DxfView, parts: list[Part], top: int = 12) -> dict[str, dict[str, int]]:
    """For each of the busiest layers, how many of its primitives and texts landed in each part: a check that a layer which
    belongs to one kind of content did not end up scattered."""
    names = [ly.name for ly in view.model.layers]
    seen: dict[str, Counter] = defaultdict(Counter)
    for k, p in enumerate(parts):
        for i in p.prims:
            seen[names[view.layer[i]]][f"{k}:{p.kind}"] += 1
        for i in p.texts:
            seen[names[view.tlayer[i]]][f"{k}:{p.kind}"] += 1
    busiest = sorted(seen, key=lambda n: -sum(seen[n].values()))[:top]
    return {n: dict(seen[n].most_common()) for n in busiest}
