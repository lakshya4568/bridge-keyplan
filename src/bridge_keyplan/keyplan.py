"""Composes one key plan: geometry chosen by role, turned so chainage runs left to right, and every annotation
set afresh on one template.

The result is a plain description (`Sheet`) of lines and texts, so laying out and validating take milliseconds
and only the final drawing step touches ezdxf. Model space is true metres; the template is in paper millimetres
and is converted at the sheet's scale, so a distance measured on the DXF is a real distance along the view.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from importlib import resources

import numpy as np
import shapely
from ezdxf.fonts import fonts

from .detect import Analysis
from .dxfstream import DrawingModel
from .engdata import Curve, EngData, GradeSegment
from .records import Bridge
from .roles import Roles

SIDE_LABELS = {"EXG": "EXG", "PRO": "PRO"}
LEGEND = [("KP_TRACK_PRO", "PROPOSED WORK"), ("KP_TRACK_EXG", "EXISTING WORK"), ("KP_BOUNDARY_EXG", "RAILWAY BOUNDARY")]
GENERAL_ACROSS = 16.0
MIN_CLUSTER = 3
SPAN_RE = re.compile(r"(\d+(?:\.\d+)?)\s*X\s*(\d+(?:\.\d+)?)", re.I)


def load_template(name: str = "keyplan_template.json") -> dict:
    return json.loads(resources.files("bridge_keyplan.profiles").joinpath(name).read_text("utf-8"))


@dataclass
class Line:
    pts: list[tuple[float, float]]
    layer: str
    closed: bool = False
    source: str = ""


@dataclass
class Txt:
    x: float
    y: float
    h: float  # model units
    text: str
    layer: str
    align: str = "LEFT"  # LEFT, CENTER, RIGHT
    rotation: float = 0.0
    group: str = ""
    style: str = "KP"  # KP is the serif face of the reference; KP_SANS carries the boundary marks


@dataclass
class Sheet:
    key: str
    scale: int
    angle_deg: float
    origin: list[float]
    half_window: float
    page: dict
    extent: list[float]
    lines: list[Line] = field(default_factory=list)
    texts: list[Txt] = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)
    counts: dict = field(default_factory=dict)


FONT_FILES = {"KP": "times.ttf", "KP_SANS": "arial.ttf"}


@lru_cache(maxsize=4)
def _font(style: str = "KP"):
    return fonts.make_font(FONT_FILES.get(style, "times.ttf"), cap_height=1.0)


@lru_cache(maxsize=8192)
def _unit_width(text: str, style: str = "KP") -> float:
    return _font(style).text_width(text)


def text_width(text: str, h: float, style: str = "KP") -> float:
    """True width from the font, for a text of cap height h, on paper or in model units alike."""
    return _unit_width(text, style) * h


def bridge_length(b: Bridge) -> float:
    if not b.span:
        return 0.0
    total = 0.0
    for part in b.span.split("+"):
        m = SPAN_RE.search(part)
        if m:
            total += float(m.group(1)) * float(m.group(2))
    return total


def chainage_direction(b: Bridge, others: list[Bridge], ux: float, uy: float) -> int:
    """+1 if chainage rises along (ux, uy). Read from neighbouring bridges, which are located independently."""
    if b.chainage is None or not b.anchor:
        return 1
    near = [
        o for o in others if o.key != b.key and o.chainage is not None and o.anchor and 20 < abs(o.chainage - b.chainage) < 1500
    ]
    near = [
        o for o in near if math.hypot(o.anchor[0] - b.anchor[0], o.anchor[1] - b.anchor[1]) < abs(o.chainage - b.chainage) * 1.2
    ]
    near.sort(key=lambda o: abs(o.chainage - b.chainage))
    vote = 0.0
    for o in near[:4]:
        dot = (o.anchor[0] - b.anchor[0]) * ux + (o.anchor[1] - b.anchor[1]) * uy
        vote += math.copysign(1.0, dot) * math.copysign(1.0, o.chainage - b.chainage)
    return -1 if vote < 0 else 1


class Mapper:
    """Paper millimetres to model metres, centred on the bridge."""

    def __init__(self, tpl: dict, scale: int, plan: tuple[float, float, float, float], y0: float):
        self.scale = scale
        self.k = scale / 1000.0
        self.cx = (plan[0] + plan[2]) / 2
        self.cy = (plan[1] + plan[3]) / 2
        self.y0 = y0

    def x(self, mm: float) -> float:
        return (mm - self.cx) * self.k

    def y(self, mm: float) -> float:
        return (mm - self.cy) * self.k + self.y0

    def px(self, m: float) -> float:
        return m / self.k + self.cx

    def py(self, m: float) -> float:
        return (m - self.y0) / self.k + self.cy

    def p(self, x: float, y: float) -> tuple[float, float]:
        return self.x(x), self.y(y)

    def h(self, mm: float) -> float:
        return mm * self.k


def _clip(pts: np.ndarray, box: shapely.Polygon) -> list[np.ndarray]:
    if len(pts) < 2:
        return []
    g = shapely.LineString(pts)
    if box.contains(g):
        return [pts]
    r = shapely.intersection(g, box)
    if r.is_empty:
        return []
    return [shapely.get_coordinates(p) for p in shapely.get_parts(r) if p.geom_type == "LineString" and p.length > 0]


def _runs_across(run: np.ndarray, limit_deg: float = 50.0) -> bool:
    """On a sheet turned to the alignment a real track stays near the x axis, even on a tight curve."""
    d = run[-1] - run[0]
    return float(np.degrees(np.arctan2(abs(d[1]), abs(d[0])))) > limit_deg


# Copies of one line in a plan are not always exact: layers that repeat each other can lie several decimetres apart. Distinct
# tracks are never this close (the narrowest spacing of tracks is more than 4 m, and the two rails of one track, if a plan
# draws them, are further apart than this).
COPY_WITHIN_M = 0.8


def _drop_covered(pieces: list[np.ndarray], tolerance: float, share: float = 0.9) -> list[np.ndarray]:
    """Leave out a piece that lies along longer ones already kept. A plan sometimes draws the same line more than once,
    each copy cut at different places; joined end to end the copies would send one line back over itself. A piece that
    only partly overlaps another is kept whole: it carries something the other does not."""
    if len(pieces) < 2:
        return pieces
    lines = [shapely.LineString(p) for p in pieces]
    tree = shapely.STRtree(lines)
    kept: set[int] = set()
    for i in sorted(range(len(pieces)), key=lambda k: -lines[k].length):
        near = [int(j) for j in tree.query(lines[i], predicate="dwithin", distance=tolerance) if int(j) in kept]
        if near:
            reach = shapely.union_all([lines[j] for j in near]).buffer(tolerance, cap_style="flat")
            if lines[i].intersection(reach).length >= share * lines[i].length:
                continue
        kept.add(i)
    return [pieces[i] for i in range(len(pieces)) if i in kept]


def _merge(
    runs: list[np.ndarray], tolerance: float, gap: float = 1.2, min_length: float = 8.0
) -> list[list[tuple[float, float]]]:
    """Rejoin a line that was exploded into pieces, across the gaps of a dashed line type.

    Each chain grows from whichever end of an unused piece is nearest. Short leftovers are ticks and glyph
    strokes, not the line itself. A junction just ends one chain and starts another. A line drawn more than once
    is joined once: copies lying on it are dropped first.
    """
    pieces = _drop_covered([r for r in runs if len(r) >= 2], max(tolerance, COPY_WITHIN_M))
    if not pieces:
        return []
    heads = np.array([r[0] for r in pieces])
    tails = np.array([r[-1] for r in pieces])
    free = np.ones(len(pieces), dtype=bool)
    out = []

    def grow(chain: list[np.ndarray], at: np.ndarray) -> None:
        while True:
            d_head = np.hypot(heads[:, 0] - at[0], heads[:, 1] - at[1])
            d_tail = np.hypot(tails[:, 0] - at[0], tails[:, 1] - at[1])
            d_head[~free] = np.inf
            d_tail[~free] = np.inf
            i, j = int(d_head.argmin()), int(d_tail.argmin())
            if min(d_head[i], d_tail[j]) > gap:
                return
            if d_head[i] <= d_tail[j]:
                free[i] = False
                chain.append(pieces[i])
                at = tails[i]
            else:
                free[j] = False
                chain.append(pieces[j][::-1])
                at = heads[j]

    for k in np.argsort(heads[:, 0]):
        k = int(k)
        if not free[k]:
            continue
        free[k] = False
        forward: list[np.ndarray] = [pieces[k]]
        grow(forward, tails[k])
        backward: list[np.ndarray] = []
        grow(backward, heads[k])
        ordered = [r[::-1] for r in reversed(backward)] + forward
        line = shapely.LineString(np.concatenate(ordered))
        if line.length >= min_length:
            out.append([tuple(p) for p in shapely.get_coordinates(shapely.simplify(line, tolerance))])
    return out


class Composer:
    def __init__(
        self, model: DrawingModel, analysis: Analysis, eng: EngData, roles: Roles, tpl: dict, stations: list | None = None
    ):
        self.model = model
        self.an = analysis
        self.eng = eng
        self.roles = roles
        self.tpl = tpl
        self.stations = stations or []
        self.bridges = [b for b in analysis.bridges if b.anchor]

    # ---- window

    def _rotation(self, b: Bridge, half: float) -> tuple[float, int, np.ndarray]:
        path = self.an.network.walk(b.anchor[0], b.anchor[1], half)
        if len(path) < 2:
            a = math.radians(b.tangent_deg or 0.0)
            return math.degrees(a), 1, path
        d = path[-1] - path[0]
        n = float(np.hypot(*d)) or 1.0
        ux, uy = d[0] / n, d[1] / n
        sign = chainage_direction(b, self.bridges, ux, uy)
        return math.degrees(math.atan2(uy * sign, ux * sign)), sign, path

    def _local(self, pts: np.ndarray, b: Bridge, angle: float) -> np.ndarray:
        a = math.radians(angle)
        c, s = math.cos(a), math.sin(a)
        d = pts - np.array(b.anchor)
        return np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]])

    def _world_box(self, b: Bridge, angle: float, x0, y0, x1, y1) -> shapely.Polygon:
        a = math.radians(angle)
        c, s = math.cos(a), math.sin(a)
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        w = np.column_stack([c * pts[:, 0] - s * pts[:, 1], s * pts[:, 0] + c * pts[:, 1]]) + np.array(b.anchor)
        return shapely.Polygon(w)

    def _corridor_extent(self, b: Bridge, angle: float, half: float) -> tuple[float, float]:
        """How far the track and boundaries reach across the view, inside this window."""
        box = self._world_box(b, angle, -half, -150, half, 150)
        ys = [0.0]
        for tree, geoms in ((self.roles.tree_track, self.roles.geom_track), (self.roles.tree_boundary, self.roles.geom_boundary)):
            for r in tree.query(box, predicate="intersects"):
                loc = self._local(shapely.get_coordinates(geoms[int(r)]), b, angle)
                inside = loc[(np.abs(loc[:, 0]) <= half) & (np.abs(loc[:, 1]) <= 150)]
                if len(inside):
                    ys.extend((float(inside[:, 1].min()), float(inside[:, 1].max())))
        return min(ys), max(ys)

    def _important_half(self, b: Bridge, base: float, limit: float) -> tuple[float, list[str]]:
        """Only a curve the bridge sits on or beside earns a wider view: the shape has to be seen. Grade changes
        off the sheet do not, because the gradient band carries them."""
        if b.chainage is None:
            return base, []
        half = base
        why = []
        for c in self.eng.curves:
            if c.start is None or c.end is None or c.kind != "EXG":
                continue
            if c.start - 60 <= b.chainage <= c.end + 60:
                reach = max(abs(c.start - b.chainage), abs(c.end - b.chainage)) + 30
                half = max(half, min(reach, limit))
                why.append(f"curve {c.number}")
        return min(half, limit), why[:3]

    def _choose(self, b: Bridge, plan_w: float, plan_h: float) -> dict:
        win = self.tpl["window"]
        base = max(win["min_half"], 3 * bridge_length(b))
        wanted, why = self._important_half(b, base, win["max_half"])
        wanted = max(base, wanted)
        best = None
        half = wanted
        while True:
            angle, sign, _ = self._rotation(b, half)
            lo, hi = self._corridor_extent(b, angle, half)
            need_h = hi - lo
            for s in win["scales"]:
                k = s / 1000.0
                if 2 * half <= plan_w * k and need_h <= (plan_h - 2 * win["plan_clearance_mm"]) * k:
                    best = {"scale": s, "angle": angle, "sign": sign, "lo": lo, "hi": hi}
                    break
            if best and best["scale"] <= win["prefer_max_scale"]:
                break
            if half <= base + 1:
                break
            half = max(base, half * 0.8)
        if best is None:
            angle, sign, _ = self._rotation(b, base)
            lo, hi = self._corridor_extent(b, angle, base)
            best = {"scale": win["scales"][-1], "angle": angle, "sign": sign, "lo": lo, "hi": hi}
        best["half"] = plan_w * best["scale"] / 2000.0  # fill the page at the chosen scale
        best["grown_for"] = why
        return best

    # ---- geometry by role

    def _add_role(self, sheet: Sheet, b: Bridge, angle: float, box_local: shapely.Polygon, world: shapely.Polygon, m: Mapper):
        roles = self.roles
        model = self.model
        count = {
            "track": 0,
            "boundary": 0,
            "symbol": 0,
            "track_exg": 0,
            "track_pro": 0,
            "boundary_exg": 0,
            "boundary_pro": 0,
            "cross_lines_dropped": 0,
        }
        for r in roles.tree_track.query(world, predicate="intersects"):
            prim = int(roles.track[int(r)])
            pro = bool(roles.proposed[prim])
            for run in _clip(self._local(model.points(prim), b, angle), box_local):
                if _runs_across(run):
                    count["cross_lines_dropped"] += 1  # a stroke or road on a track-named layer, not a track
                    continue
                sheet.lines.append(
                    Line(
                        [tuple(p) for p in run],
                        "KP_TRACK_PRO" if pro else "KP_TRACK_EXG",
                        source=model.ent_handle[model.src[prim]],
                    )
                )
                count["track"] += 1
                count["track_pro" if pro else "track_exg"] += 1
        # a boundary can be thousands of short pieces: joined up it is one line, and readable
        pieces: dict[bool, list[np.ndarray]] = {False: [], True: []}
        for r in roles.tree_boundary.query(world, predicate="intersects"):
            prim = int(roles.boundary[int(r)])
            pieces[bool(roles.proposed[prim])].extend(_clip(self._local(model.points(prim), b, angle), box_local))
        for pro, runs in pieces.items():
            for line in _merge(runs, 0.25):
                sheet.lines.append(Line(line, "KP_BOUNDARY_PRO" if pro else "KP_BOUNDARY_EXG", source="merged"))
                count["boundary"] += 1
                count["boundary_pro" if pro else "boundary_exg"] += 1
        self._add_symbol(sheet, b, angle, box_local, count)
        if count["symbol"] == 0:
            self._schematic_marker(sheet, b, m, count)
        sheet.counts.update(count)

    def _schematic_marker(self, sheet, b, m, count) -> None:
        """Where the source has no symbol at the bridge the template draws a plain one, and says so."""
        half_w = max(bridge_length(b) / 2, 1.2 * m.k)
        ys = [p[1] for ln in sheet.lines if ln.layer.startswith("KP_TRACK") for p in ln.pts if abs(p[0]) < 30]
        lo, hi = (min(ys), max(ys)) if ys else (0.0, 0.0)
        reach = 4 * m.k
        for sx in (-1, 1):
            x = sx * half_w
            flare = sx * 1.6 * m.k
            sheet.lines.append(
                Line(
                    [(x + flare, hi + reach + 1.2 * m.k), (x, hi + reach), (x, lo - reach), (x + flare, lo - reach - 1.2 * m.k)],
                    "KP_BRIDGE",
                )
            )
        sheet.facts["symbol_source"] = "TEMPLATE_MARKER"
        count["schematic_marker"] = 1

    def _symbol_reach(self, b: Bridge) -> float:
        return max(16.0, bridge_length(b) / 2 + 14.0)

    def _add_symbol(self, sheet, b, angle, box_local, count):
        """Only this bridge's symbol: near its anchor and nearer to it than to any other bridge."""
        roles, model = self.roles, self.model
        reach = self._symbol_reach(b)
        anchors = np.array([o.anchor for o in self.bridges])
        keys = [o.key for o in self.bridges]
        tree = shapely.STRtree(shapely.points(anchors))
        foreign = 0
        chosen: list[tuple[int, str]] = []

        def mine(prim: int) -> bool:
            pts = model.points(prim)
            return keys[int(tree.nearest(shapely.Point((pts[0] + pts[-1]) / 2)))] == b.key

        for r in roles.tree_symbol.query(self._world_box(b, angle, -reach, -70, reach, 70), predicate="intersects"):
            prim = int(roles.symbol[int(r)])
            if not mine(prim):
                foreign += 1
                continue
            layer = model.layers[model.layer[prim]].name.lower()
            flow = "flow" in layer or "water" in layer
            name = "KP_FLOW" if flow else ("KP_BRIDGE_PRO" if roles.proposed[prim] else "KP_BRIDGE")
            chosen.append((prim, name))
        structural = sum(1 for _, n in chosen if n != "KP_FLOW")
        source = "SOURCE_SYMBOL_LAYERS"
        if structural == 0:
            # the default layer is a mixed bag, so only a tight cluster right at the bridge counts
            tight = self._world_box(b, angle, -reach, -GENERAL_ACROSS, reach, GENERAL_ACROSS)
            leaders = set(int(p) for p in b.leader_prims)
            found = []
            for r in roles.tree_general.query(tight, predicate="intersects"):
                prim = int(roles.general[int(r)])
                if prim in leaders:
                    continue
                if mine(prim):
                    found.append((prim, "KP_BRIDGE_PRO" if roles.proposed[prim] else "KP_BRIDGE"))
                else:
                    foreign += 1
            if len(found) >= MIN_CLUSTER:
                chosen.extend(found)
                structural = len(found)
                source = "SOURCE_DEFAULT_LAYER_CLUSTER"
        for prim, name in chosen:
            for run in _clip(self._local(model.points(prim), b, angle), box_local):
                sheet.lines.append(Line([tuple(p) for p in run], name, source=model.ent_handle[model.src[prim]]))
                if name != "KP_FLOW":
                    count["symbol"] += 1
        count["foreign_symbol_skipped"] = foreign
        sheet.facts["symbol_source"] = source if structural else "TEMPLATE_MARKER"

    # ---- chainage to position

    def _set_path(self, b: Bridge, angle: float, sign: int, half: float) -> None:
        """The track under the bridge as distance along it, so a chainage lands on the curve and not on its chord."""
        path = self.an.network.walk(b.anchor[0], b.anchor[1], half * 1.3)
        loc = self._local(path, b, angle) if len(path) else np.zeros((0, 2))
        if len(loc) >= 2:
            if loc[0, 0] > loc[-1, 0]:
                loc = loc[::-1]
            arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(loc, axis=0).T))])
            arc -= float(np.interp(0.0, loc[:, 0], arc))
            self._arc, self._path = arc, loc
        else:
            self._arc, self._path = np.array([-1e7, 1e7]), np.array([[-1e7, 0.0], [1e7, 0.0]])

    def _xy(self, dx: float) -> tuple[float, float]:
        """Local position of a chainage offset from the bridge; chainage rises to the right by construction."""
        return (
            float(np.interp(dx, self._arc, self._path[:, 0])),
            float(np.interp(dx, self._arc, self._path[:, 1])),
        )

    # ---- annotation

    def _label_rows(self, b: Bridge) -> list[tuple[str, str]]:
        rows = []
        for t in b.label_rows[:6]:
            u = t.upper()
            if re.search(r"\b(TTC|TCC|TP-?\d|GP)\b", u) and "BR" not in u:
                continue  # a curve point or grade post that happened to sit in the same fan
            # the row's own subject decides, not a word further along it
            pro = bool(re.match(r"\s*(PRO\b|PRO\.|PROP|TO BE|FL\b|B\.?L\b|R\.?L\b|\d)", u)) or "EXTEND" in u or "CONVERT" in u
            rows.append((t.strip(), "KP_TEXT_PRO" if pro else "KP_TEXT"))
        return rows[:5] or [(b.label, "KP_TEXT")]

    def compose(self, b: Bridge) -> Sheet:
        tpl = self.tpl
        pg = tpl["page"]
        reg = tpl["regions"]
        T = tpl["text"]
        margin = pg["margin"]
        left, right = margin, pg["width"] - margin
        bottom, top = margin, pg["height"] - margin
        grades = self._grade_rows(b)
        n_rows = max(1, min(len(grades), reg["grade_rows_max"]))
        band_h = reg["grade_row"] * n_rows
        strip_top = bottom + reg["bottom_strip"]
        band_top = strip_top + band_h
        plan = (left + reg["header_col"], band_top, right, top - reg["top_strip"])
        plan_w, plan_h = plan[2] - plan[0], plan[3] - plan[1]
        choice = self._choose(b, plan_w, plan_h)
        scale, angle = choice["scale"], choice["angle"]
        y0 = (choice["lo"] + choice["hi"]) / 2
        m = Mapper(tpl, scale, plan, y0)
        half = choice["half"]
        self._set_path(b, angle, choice["sign"], half)
        sheet = Sheet(
            b.key,
            scale,
            angle,
            list(b.anchor),
            half,
            pg,
            [m.x(left), m.y(bottom), m.x(right), m.y(top)],
        )
        box_local = shapely.box(-half, m.y(plan[1]), half, m.y(plan[3]))
        world = self._world_box(b, angle, -half, m.y(plan[1]), half, m.y(plan[3]))
        self._add_role(sheet, b, angle, box_local, world, m)

        placed: list[tuple[float, float, float, float]] = []

        def frame_rect(x0, y0_, x1, y1, layer="KP_FRAME"):
            sheet.lines.append(Line([m.p(x0, y0_), m.p(x1, y0_), m.p(x1, y1), m.p(x0, y1)], layer, closed=True))

        def rule(x0, y0_, x1, y1, layer="KP_GRID"):
            sheet.lines.append(Line([m.p(x0, y0_), m.p(x1, y1)], layer))

        def put(x, y, h_mm, text, layer="KP_TEXT", align="LEFT", group=""):
            sheet.texts.append(Txt(m.x(x), m.y(y), m.h(h_mm), text, layer, align, 0.0, group))
            w = text_width(text, h_mm)
            x0 = x if align == "LEFT" else (x - w / 2 if align == "CENTER" else x - w)
            placed.append((x0, y, x0 + w, y + h_mm))

        # frame and regions
        frame_rect(left, bottom, right, top)
        rule(left, top - reg["top_strip"], right, top - reg["top_strip"], "KP_FRAME")
        rule(left, strip_top, right, strip_top, "KP_FRAME")
        rule(left, band_top, right, band_top, "KP_FRAME")
        rule(plan[0], band_top, plan[0], top - reg["top_strip"], "KP_GRID")

        # top strip: where the line goes, then the north box
        low, high = self._directions(b)
        put(left + 3, top - 9, T["subtitle"], f"< {low}", "KP_TEXT")
        put(right - 30, top - 9, T["subtitle"], f"{high} >", "KP_TEXT", "RIGHT")
        self._north(sheet, m, right, top, reg["top_strip"], angle, put, T)

        # bridge label with a leader down to the bridge
        rows = self._label_rows(b)
        self._label_box(sheet, m, rows, plan, placed, put, T, b, choice)

        # names at the left of the plan
        self._line_names(sheet, m, plan, put, T, placed)

        # posts and curve points on the plan
        self._post_flags(sheet, b, m, plan, put, T, placed)
        self._curve_marks(sheet, b, m, plan, put, T, placed)

        # gradient band, aligned with the plan
        self._grade_band(sheet, b, m, plan, grades[: reg["grade_rows_max"]], strip_top, band_top, left, rule, put, T)

        # bottom strip
        self._legend(sheet, m, left, bottom, strip_top, put, T)
        self._levels_table(sheet, b, m, left + 66, bottom, strip_top, put, rule, T, grades)
        self._curve_table(sheet, b, m, left + 160, bottom, strip_top, put, rule, T)
        self._title(sheet, b, m, right, bottom, strip_top, put, rule, T, scale)

        sheet.facts.update(
            {
                "window_half_m": round(half, 1),
                "scale": scale,
                "rotation_deg": round(angle, 3),
                "bridge_length_m": bridge_length(b),
                "grown_for": choice["grown_for"],
                "chainage_rises_right": self._rises_right(b, choice["sign"]),
                "transform": {
                    "origin_wcs": list(b.anchor),
                    "rotation_deg": angle,
                    "units": "model units = drawing units, origin at bridge",
                },
            }
        )
        return sheet

    def _rises_right(self, b: Bridge, sign: int) -> bool:
        """Checked against the track, not assumed: walk up the chainage and the view's x must grow."""
        return self._xy(50.0)[0] > self._xy(-50.0)[0]

    def _directions(self, b: Bridge) -> tuple[str, str]:
        low, high = None, None
        if b.chainage is not None:
            below = [s for s in self.stations if s[1] < b.chainage]
            above = [s for s in self.stations if s[1] > b.chainage]
            low = max(below, key=lambda s: s[1])[0] if below else None
            high = min(above, key=lambda s: s[1])[0] if above else None
        return (f"TO {low}" if low else "CHAINAGE DECREASING", f"TO {high}" if high else "CHAINAGE INCREASING")

    def _north(self, sheet, m, right, top, size, angle, put, T):
        x0 = right - size
        sheet.lines.append(Line([m.p(x0, top), m.p(x0, top - size), m.p(right, top - size)], "KP_FRAME"))
        cx, cy = right - size / 2, top - size / 2 - 1
        # north in the view: the drawing's +Y turned by the same rotation as the plan
        a = math.radians(90 - angle)
        r = size * 0.33
        tip = (cx + r * math.cos(a), cy + r * math.sin(a))
        tail = (cx - r * math.cos(a), cy - r * math.sin(a))
        left_w = (
            tip[0] - 0.3 * r * math.cos(a) - 0.18 * r * math.sin(a) * 1,
            tip[1] - 0.3 * r * math.sin(a) + 0.18 * r * math.cos(a),
        )
        right_w = (
            tip[0] - 0.3 * r * math.cos(a) + 0.18 * r * math.sin(a),
            tip[1] - 0.3 * r * math.sin(a) - 0.18 * r * math.cos(a),
        )
        sheet.lines.append(Line([m.p(*tail), m.p(*tip)], "KP_FRAME"))
        sheet.lines.append(Line([m.p(*left_w), m.p(*tip), m.p(*right_w)], "KP_FRAME"))
        lx = min(max(cx + (r + 3) * math.cos(a), x0 + 2.5), right - 2.5)
        ly = min(max(cy + (r + 3) * math.sin(a), top - size + 1.5), top - 3)
        put(lx, ly - 1, T["small"], "N", "KP_TEXT", "CENTER", "north")

    def _label_box(self, sheet, m, rows, plan, placed, put, T, b, choice):
        """In the clear above the corridor, as near the bridge as lines allow, with a leader down to it."""
        h = T["label"]
        pitch = h * 1.55
        width = min(max(text_width(r[0], h) for r in rows) + 6, plan[2] - plan[0] - 8)
        height = pitch * len(rows) + 3
        track = m.py(self._track_y(sheet, 0.0) or 0.0)
        cx = (plan[0] + plan[2]) / 2
        drawn = [
            shapely.LineString(ln.pts)
            for ln in sheet.lines
            if len(ln.pts) >= 2 and ln.layer.startswith(("KP_TRACK", "KP_BOUNDARY"))
        ]
        tree = shapely.STRtree(drawn) if drawn else None
        best = None
        for offset in (0, -60, 60, -120, 120, -170, 170):
            for box_top in (plan[3] - 3, plan[3] - 30):
                x0 = max(plan[0] + 3, min(cx + offset - width / 2, plan[2] - 3 - width))
                box = shapely.box(m.x(x0 - 1), m.y(box_top - height - 1), m.x(x0 + width + 1), m.y(box_top + 1))
                crossing = len(tree.query(box, predicate="intersects")) if tree is not None else 0
                score = (crossing > 0, crossing, abs(offset), plan[3] - box_top)
                if best is None or score < best[0]:
                    best = (score, x0, box_top, crossing)
        _, x0, box_top, crossing = best
        sheet.facts["label_lines_crossed"] = crossing
        sheet.lines.append(
            Line(
                [m.p(x0, box_top - height), m.p(x0 + width, box_top - height), m.p(x0 + width, box_top), m.p(x0, box_top)],
                "KP_LEADER",
                closed=True,
            )
        )
        y = box_top - pitch
        for text, layer in rows:
            put(x0 + 3, y, h, self._fit(text, h, width - 5.5), layer, "LEFT", "label")
            y -= pitch
        placed.append((x0, box_top - height, x0 + width, box_top))
        # the leader falls straight where it can and starts from the box's nearest point
        fx = min(max(cx, x0 + 2), x0 + width - 2)
        sheet.lines.append(Line([m.p(fx, box_top - height), m.p(cx, track + 1.5)], "KP_LEADER"))
        sheet.facts["label_rows"] = [r[0] for r in rows]

    @staticmethod
    def _fit(text: str, h: float, width: float) -> str:
        if text_width(text, h) <= width:
            return text
        n = len(text)
        while n > 8 and text_width(text[:n] + "..", h) > width:
            n -= 1
        return text[:n] + ".."

    def _track_y(self, sheet: Sheet, x: float) -> float | None:
        """Top of the corridor's tracks at a position along the view."""
        best = None
        for ln in sheet.lines:
            if not ln.layer.startswith("KP_TRACK"):
                continue
            pts = ln.pts
            for p, q in zip(pts, pts[1:], strict=False):
                if min(p[0], q[0]) <= x <= max(p[0], q[0]) and p[0] != q[0]:
                    y = p[1] + (q[1] - p[1]) * (x - p[0]) / (q[0] - p[0])
                    best = y if best is None else max(best, y)
        return best

    def _line_names(self, sheet, m, plan, put, T, placed):
        """Each kind of line named once, at the left, as on a drawn key plan."""
        names = {
            "KP_TRACK_EXG": ("C.L. OF EXIST. TRACK", "KP_TEXT"),
            "KP_TRACK_PRO": ("C.L. OF PROP. TRACK", "KP_TEXT_PRO"),
            "KP_BOUNDARY_EXG": ("EXIST. RLY BOUNDARY", "KP_TEXT_BDY"),
            "KP_BOUNDARY_PRO": ("PROP. RLY BOUNDARY", "KP_TEXT_BDY"),
        }
        left_edge = m.x(plan[0])
        entries = []
        for layer, (name, text_layer) in names.items():
            ys = []
            for ln in sheet.lines:
                if ln.layer == layer:
                    near = [p for p in ln.pts if p[0] <= left_edge + 25 * m.k]
                    ys.extend(p[1] for p in near)
            if ys:
                entries.append((float(np.median(ys)), name, text_layer))
        entries.sort(reverse=True)
        col = plan[0] - 32
        last = None
        pitch = T["small"] * 2.0
        for y, name, text_layer in entries:
            py = m.py(y)
            if last is not None and last - py < pitch:
                py = last - pitch
            py = max(plan[1] + 2, min(plan[3] - 4, py))
            put(col, py, T["small"], name, text_layer, "LEFT", "names")
            last = py

    def _posts_for(self, b: Bridge, half: float):
        if b.chainage is None:
            return []
        out = []
        for p in self.eng.posts:
            ref = (
                b.chainage_proposed
                if p.kind == "PRO" and b.chainage_proposed and abs(b.chainage_proposed - b.chainage) < 100
                else b.chainage
            )
            if abs(p.chainage - ref) < half * 0.92:
                out.append((p, p.chainage - ref))
        return out

    def _post_flags(self, sheet, b, m, plan, put, T, placed):
        """Grade posts on the plan: EXG above the track, PRO below, stems staggered clear of each other."""
        half = (plan[2] - plan[0]) / 2 * m.k
        posts = self._posts_for(b, half)
        keep: dict[tuple, tuple] = {}
        for p, dx in posts:
            keep.setdefault((p.kind, round(dx / 2)), (p, dx))
        drawn = 0
        for p, dx in sorted(keep.values(), key=lambda t: t[1]):
            lx, ly = self._xy(dx)
            y_track = self._track_y(sheet, lx)
            if y_track is None:
                y_track = ly
            up = p.kind == "EXG"
            x = m.px(lx)
            tiers = (20, 32, 44)
            spot = None
            arm = 15.0
            for t in tiers:
                y = m.py(y_track) + (t if up else -t - 8)
                bx = (x - arm - 2, y - 8, x + arm + 2, y + 5)
                if bx[0] < plan[0] + 2 or bx[2] > plan[2] - 2 or bx[1] < plan[1] + 2 or bx[3] > plan[3] - 2:
                    continue
                if not any(_hit(bx, q) for q in placed):
                    spot = (y, bx)
                    break
            if spot is None:
                continue
            y, bx = spot
            placed.append(bx)
            layer, tlayer = ("KP_GRADE_PRO", "KP_TEXT_PRO") if p.kind == "PRO" else ("KP_GRADE", "KP_TEXT")
            foot = m.py(y_track)
            sheet.lines.append(Line([m.p(x, foot), m.p(x, y)], layer))
            sheet.lines.append(Line([m.p(x - arm, y - 1.2), m.p(x, y), m.p(x + arm, y - 1.2)], layer))
            before = p.before.text if p.before else "N/A"
            after = p.after.text if p.after else "N/A"
            sheet.texts.append(Txt(m.x(x - 1), m.y(y + 0.4), m.h(T["small"]), before, tlayer, "RIGHT", 0.0, "post"))
            sheet.texts.append(Txt(m.x(x + 1), m.y(y + 0.4), m.h(T["small"]), after, tlayer, "LEFT", 0.0, "post"))
            sheet.texts.append(Txt(m.x(x + 1), m.y(y - 3.6), m.h(T["small"]), f"CH {p.chainage:g}", tlayer, "LEFT", 0.0, "post"))
            sheet.texts.append(
                Txt(
                    m.x(x + 1),
                    m.y(y - 6.4),
                    m.h(T["small"]),
                    f"RL {p.level if p.level is not None else 'N/A'}",
                    tlayer,
                    "LEFT",
                    0.0,
                    "post",
                )
            )
            drawn += 1
        sheet.facts["posts_on_plan"] = drawn
        sheet.facts["posts_in_window"] = len(keep)

    def _curves_near(self, b: Bridge, half: float) -> list[Curve]:
        if b.chainage is None:
            return []
        out = [
            c
            for c in self.eng.curves
            if c.start is not None and c.end is not None and c.start - half <= b.chainage <= c.end + half
        ]
        seen = {}
        for c in sorted(out, key=lambda c: (c.kind, abs((c.start + c.end) / 2 - b.chainage))):
            seen.setdefault((c.kind, c.number), c)
        return sorted(seen.values(), key=lambda c: (c.start > b.chainage or c.end < b.chainage, c.kind))

    def _curve_marks(self, sheet, b, m, plan, put, T, placed):
        half = (plan[2] - plan[0]) / 2 * m.k
        drawn: list[float] = []
        for c in self._curves_near(b, half)[:2]:
            for p in c.points:
                dx = p.chainage - b.chainage
                lx, ly = self._xy(dx)
                if abs(lx) >= half * 0.97 or any(abs(lx - d) < 4 * m.k for d in drawn):
                    continue
                x, y = m.px(lx), m.py(ly)
                bx = (x - 1.2, y - 15, x + 1.2, y - 2)
                if bx[1] < plan[1] + 1 or any(_hit(bx, q) for q in placed):
                    continue
                placed.append(bx)
                sheet.lines.append(Line([m.p(x, y + 1.5), m.p(x, y - 2)], "KP_GRADE_PRO" if c.kind == "PRO" else "KP_CURVE"))
                tl = "KP_TEXT_PRO" if c.kind == "PRO" else "KP_TEXT"
                sheet.texts.append(Txt(m.x(x + 0.7), m.y(y - 3), m.h(T["small"]), p.name, tl, "RIGHT", 90.0, "curve_point"))
                drawn.append(lx)
        sheet.facts["curve_points_on_plan"] = len(drawn)

    def _grade_rows(self, b: Bridge) -> list[dict]:
        """The lines whose grade passes under this bridge. Each is its own row, so lines never mix."""
        if b.chainage is None:
            return []
        rows = []
        for (kind, line), segs in self.eng.segments.items():
            ref = b.chainage
            if kind == "PRO" and b.chainage_proposed and abs(b.chainage_proposed - b.chainage) < 100:
                ref = b.chainage_proposed
            hit = next((i for i, s in enumerate(segs) if s.start <= ref <= s.end), None)
            if hit is None or segs[hit].end - segs[hit].start > 6000:
                continue
            rows.append({"kind": kind, "line": line, "segments": segs, "at": hit, "ref": ref})
        # a post with no line written can't be tied to a track, and its sequence skips posts; it only stands
        # in where no named line covers this chainage
        named = {r["kind"] for r in rows if r["line"]}
        rows = [r for r in rows if r["line"] or r["kind"] not in named]
        rows.sort(key=lambda r: (r["kind"] != "EXG", r["line"] not in ("UP", "DN", "UP & DN"), r["line"]))
        return rows

    def _grade_band(self, sheet, b, m, plan, rows, strip_top, band_top, left, rule, put, T):
        reg = self.tpl["regions"]
        row_h = reg["grade_row"]
        half = (plan[2] - plan[0]) / 2 * m.k
        facts = []
        if not rows:
            put(
                (plan[0] + plan[2]) / 2,
                strip_top + row_h / 2 - 1,
                T["body"],
                "GRADIENT NOT AVAILABLE FOR THIS CHAINAGE",
                "KP_TEXT_PRO",
                "CENTER",
                "grade",
            )
            put(left + 3, strip_top + row_h / 2 - 1, T["body"], "GRADIENT", "KP_TEXT", "LEFT", "grade")
            sheet.facts["gradient"] = []
            return
        for i, row in enumerate(rows):
            y_top = band_top - i * row_h
            y_bot = y_top - row_h
            if i:
                rule(left, y_top, plan[2], y_top)
            kind, line = row["kind"], row["line"]
            layer = "KP_TEXT_PRO" if kind == "PRO" else "KP_TEXT"
            g_layer = "KP_GRADE_PRO" if kind == "PRO" else "KP_GRADE"
            title = f"{kind} {line}".strip() + " LINE" if line in ("UP", "DN", "UP & DN") else f"{kind} {line}".strip()
            put(left + 3, y_top - 7, T["body"], self._fit(title, T["body"], reg["header_col"] - 5), layer, "LEFT", "grade")
            put(left + 3, y_top - 11, T["small"], "GRADE / CH / RL", "KP_TEXT", "LEFT", "grade")
            segs, at, ref = row["segments"], row["at"], row["ref"]
            used = []
            for j in range(max(0, at - 6), min(len(segs), at + 7)):
                s = segs[j]
                if self._xy(s.end - ref)[0] < -half or self._xy(s.start - ref)[0] > half:
                    continue
                used.append(s)
            if not used:
                used = [segs[at]]  # the track ends before the sheet does; the bridge's own grade still shows
            bar_y = y_top - 6
            marks: list[tuple[float, str, str]] = []
            for s in used:
                self._grade_cell(sheet, m, s, ref, half, plan, bar_y, y_bot, layer, g_layer, T, marks)
            # the end values, so 'before' and 'after' read even when the change point is off the sheet
            for edge, s in ((-1, used[0]), (1, used[-1])):
                outside = (self._xy(s.start - ref)[0] < -half) if edge < 0 else (self._xy(s.end - ref)[0] > half)
                if outside:
                    ch = s.start if edge < 0 else s.end
                    rl = s.level_start if edge < 0 else s.level_end
                    text = f"< GP CH {ch:g}, RL {rl}" if edge < 0 else f"GP CH {ch:g}, RL {rl} >"
                    width = text_width(text, T["small"])
                    x = plan[0] + 1.5 if edge < 0 else plan[2] - 1.5 - width
                    marks.append((x, text, "END"))
            omitted = self._place_marks(sheet, m, marks, y_bot, layer, T, plan)
            if omitted:
                sheet.facts.setdefault("band_labels_moved_to_record", []).extend(omitted)
            cx = (plan[0] + plan[2]) / 2
            sheet.lines.append(Line([m.p(cx, y_top), m.p(cx, y_bot)], g_layer))
            facts.append(
                {
                    "kind": kind,
                    "line": line,
                    "chainage_used": ref,
                    "segments": [_seg_fact(s) for s in used],
                }
            )
        sheet.facts["gradient"] = facts

    def _place_marks(self, sheet, m, marks, y_bot, layer, T, plan) -> list[str]:
        """Change-point labels along a band row: two tiers, end labels first, and whatever still cannot fit goes
        to the extract's record rather than overlapping."""
        h = T["small"]
        tiers = {n: y_bot + 1.0 + n * (h + 0.7) for n in range(3)}
        taken: dict[int, list[tuple[float, float]]] = {n: [] for n in tiers}
        omitted = []
        rank = {"GRADE": 0, "END": 1, "CHANGE": 2}
        for x, text, _kind in sorted(marks, key=lambda t: (rank[t[2]], t[0])):
            w = text_width(text, h)
            x = max(plan[0] + 1, min(x, plan[2] - 1 - w))
            for tier in tiers:
                if all(x + w + 1 < a or b + 1 < x for a, b in taken[tier]):
                    taken[tier].append((x, x + w))
                    sheet.texts.append(Txt(m.x(x), m.y(tiers[tier]), m.h(h), text, layer, "LEFT", 0.0, "grade_point"))
                    break
            else:
                omitted.append(text)
        return omitted

    def _grade_cell(self, sheet, m, s: GradeSegment, ref, half, plan, bar_y, y_bot, layer, g_layer, T, marks):
        start_x = self._xy(s.start - ref)[0]
        end_x = self._xy(s.end - ref)[0]
        x0, x1 = max(start_x, -half), min(end_x, half)
        p0, p1 = m.px(x0), m.px(x1)
        v = s.value
        direction = v.direction if v else s.measured_direction
        dy = 2.0 if direction == "RISE" else (-2.0 if direction == "FALL" else 0.0)
        sheet.lines.append(Line([m.p(p0, bar_y - dy / 2), m.p(p1, bar_y + dy / 2)], g_layer))
        starts_here = -half <= start_x <= half
        if starts_here:
            sheet.lines.append(Line([m.p(p0, bar_y + 3), m.p(p0, bar_y - 3)], g_layer))
        text = _grade_text(s)
        room = p1 - p0 - 2
        if text_width(text, T["body"]) <= room:
            sheet.texts.append(Txt(m.x((p0 + p1) / 2), m.y(bar_y + 2.4), m.h(T["body"]), text, layer, "CENTER", 0.0, "grade"))
        else:
            short = text.replace("1 IN ", "1/")
            if text_width(short, T["small"]) <= room:
                sheet.texts.append(
                    Txt(m.x((p0 + p1) / 2), m.y(bar_y + 2.4), m.h(T["small"]), short, layer, "CENTER", 0.0, "grade")
                )
            else:
                # too short a run for its own label: it joins the labels below, centred on the run
                marks.append(((p0 + p1) / 2 - text_width(short, T["small"]) / 2, short, "GRADE"))
        if starts_here:
            marks.append((p0 + 0.8, f"{s.start:g} / {s.level_start}", "CHANGE"))

    def _legend(self, sheet, m, left, bottom, strip_top, put, T):
        y = strip_top - 7
        for layer, text in LEGEND:
            sheet.lines.append(Line([m.p(left + 3, y + 1), m.p(left + 13, y + 1)], layer))
            put(left + 15, y, T["small"], text, "KP_TEXT", "LEFT", "legend")
            y -= 5
        put(left + 3, y - 1, T["small"], "ALL LEVELS AND CHAINAGES AS", "KP_TEXT", "LEFT", "legend")
        put(left + 3, y - 4.5, T["small"], "WRITTEN IN THE SOURCE DRAWING", "KP_TEXT", "LEFT", "legend")
        sheet.lines.append(Line([m.p(left + 64, bottom), m.p(left + 64, strip_top)], "KP_GRID"))

    def _levels_table(self, sheet, b, m, x, bottom, strip_top, put, rule, T, grades):
        put(x + 2, strip_top - 6, T["body"], "LEVELS AT BRIDGE", "KP_TEXT", "LEFT", "levels")
        rows = []
        for name in ("RL", "FL", "BL", "HFL", "RDL"):
            if name in b.levels:
                rows.append((f"{name} (WRITTEN)", f"{b.levels[name]:.3f}"))
        derived = []
        for g in grades[:3]:
            lvl, how = _level_at(g)
            if lvl is not None:
                name = f"{g['kind']} {g['line']}".strip()
                rows.append((f"RL {name} (DERIVED)", f"{lvl:.3f}"))
                derived.append({"line": name, "level": round(lvl, 3), "how": how})
                if "BL" in b.levels:
                    rows.append((f"RL-BL {name} (DERIVED)", f"{lvl - b.levels['BL']:.3f}"))
        y = strip_top - 11
        for label, value in rows[:7]:
            put(x + 2, y, T["small"], label, "KP_TEXT", "LEFT", "levels")
            put(x + 90, y, T["small"], value, "KP_TEXT", "RIGHT", "levels")
            y -= 4.8
        if not rows:
            put(x + 2, y, T["small"], "NOT AVAILABLE", "KP_TEXT_PRO", "LEFT", "levels")
        sheet.facts["levels_written"] = dict(b.levels)
        sheet.facts["levels_derived"] = derived
        sheet.lines.append(Line([m.p(x + 92, bottom), m.p(x + 92, strip_top)], "KP_GRID"))

    def _curve_table(self, sheet, b, m, x, bottom, strip_top, put, rule, T):
        half = self.tpl["window"]["max_half"]
        curves = self._curves_near(b, half)[:2]
        on_curve = any(c.start <= b.chainage <= c.end for c in curves) if curves else False
        put(x + 2, strip_top - 6, T["body"], "CURVE DETAILS" if curves else "ALIGNMENT", "KP_TEXT", "LEFT", "curve")
        if not curves:
            put(
                x + 2,
                strip_top - 11,
                T["small"],
                "NO CURVE WITHIN THE SHEET" if b.chainage is not None else "NOT AVAILABLE",
                "KP_TEXT",
                "LEFT",
                "curve",
            )
        col_w = 76
        for i, c in enumerate(curves):
            cx = x + 2 + i * col_w
            f = c.fields
            layer = "KP_TEXT_PRO" if c.kind == "PRO" else "KP_TEXT"
            where = "BRIDGE ON CURVE" if c.start <= b.chainage <= c.end else "NEAR BRIDGE"
            rows = [
                f"{c.kind} CURVE {c.number} - {where}",
                f"R {f.get('radius', '-')}   D {f.get('degree', '-')}",
                f"DELTA {f.get('delta', '-')}"[:34],
                f"TL {f.get('tl', '-')}  CL {f.get('cl', '-')}  TCL {f.get('tcl', '-')}"[:36],
                f"TRL {f.get('trl', '-')}  SE {f.get('se', '-')}  SHIFT {f.get('shift', '-')}"[:36],
                f"CH {c.start:g} TO {c.end:g}",
            ]
            y = strip_top - 11
            for r in rows:
                put(cx, y, T["small"], r, layer, "LEFT", f"curve{i}")
                y -= 4.8
        sheet.facts["curves"] = [
            {"number": c.number, "kind": c.kind, "start": c.start, "end": c.end, "fields": c.fields, "checks": c.checks}
            for c in curves
        ]
        sheet.facts["on_curve"] = bool(on_curve)
        sheet.lines.append(Line([m.p(x + 156, bottom), m.p(x + 156, strip_top)], "KP_GRID"))

    def _title(self, sheet, b, m, right, bottom, strip_top, put, rule, T, scale):
        x = right - 84
        y = strip_top - 10
        put(x + 3, y, T["title"], "KEY PLAN", "KP_TEXT", "LEFT", "title")
        sheet.lines.append(Line([m.p(x + 3, y - 1.2), m.p(x + 32, y - 1.2)], "KP_FRAME"))
        put(x + 3, y - 7, T["body"], f"SCALE 1:{scale}", "KP_TEXT", "LEFT", "title")
        head = b.label + (f" ({b.kind.replace('_', ' ')})" if b.kind and b.kind != "BRIDGE" else "")
        put(x + 3, y - 14, T["body"], self._fit(head, T["body"], 78), "KP_TEXT", "LEFT", "title")
        ch = f"CH {b.chainage:g}" if b.chainage is not None else "CHAINAGE NOT AVAILABLE"
        if b.chainage_proposed is not None:
            ch += f"   PRO CH {b.chainage_proposed:g}"
        put(x + 3, y - 19, T["small"], self._fit(ch, T["small"], 78), "KP_TEXT", "LEFT", "title")
        desc = " ".join(p for p in (b.span, b.construction) if p)
        if desc:
            put(x + 3, y - 24, T["small"], self._fit(desc, T["small"], 78), "KP_TEXT", "LEFT", "title")


def track_lines_across(sheet: Sheet) -> int:
    """For the validator: anything on a track layer that runs across the sheet."""
    return sum(1 for ln in sheet.lines if ln.layer.startswith("KP_TRACK") and _runs_across(np.array(ln.pts)))


def _hit(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _one_grade(v) -> str:
    return "LEVEL" if v.direction == "LEVEL" else f"{'R' if v.direction == 'RISE' else 'F'} 1 IN {v.n:g}"


def _grade_text(s: GradeSegment) -> str:
    """As written. When the posts at either end say different things, both are shown and neither is chosen."""
    if s.value is None:
        return "NOT WRITTEN"
    if any(c.startswith("POSTS_DISAGREE") for c in s.checks) and s.value_end is not None:
        return f"{_one_grade(s.value)} / {_one_grade(s.value_end)} (CHECK)"
    return _one_grade(s.value)


def _seg_fact(s: GradeSegment) -> dict:
    return {
        "start": s.start,
        "end": s.end,
        "level_start": s.level_start,
        "level_end": s.level_end,
        "written": s.value.text if s.value else None,
        "direction": s.value.direction if s.value else None,
        "from_levels_1_in": None if s.measured_n is None else round(s.measured_n, 1),
        "checks": s.checks,
        "handles": s.handles[:8],
    }


def _level_at(g: dict) -> tuple[float | None, str]:
    """Rail level at the bridge by straight interpolation between the two written post levels."""
    s = g["segments"][g["at"]]
    if s.level_start is None or s.level_end is None or s.end <= s.start:
        return None, ""
    t = (g["ref"] - s.start) / (s.end - s.start)
    lvl = s.level_start + (s.level_end - s.level_start) * t
    return lvl, f"{s.level_start} + ({s.level_end} - {s.level_start}) x ({g['ref']:g} - {s.start:g}) / ({s.end:g} - {s.start:g})"


def sheet_dict(sheet: Sheet) -> dict:
    return asdict(sheet)
