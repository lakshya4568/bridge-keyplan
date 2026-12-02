"""The key plan in the reference style: a clean, not-to-scale sheet built from what was read, not a copy of the drawing.

What comes from the drawing is measured: where the existing and proposed tracks run, how far apart they are at the
bridge, which way chainage runs, the grade on each side of a post. What the reader sees is the reference's own form:
existing track black and solid, proposed track red and dashed, one standard bridge symbol (black half existing, red
half proposed), a boundary drawn parallel to the tracks, grade posts in fixed places, and a label written in the
reference's wording. Sizes are the reference's, taken in its pixels and scaled to the page.

Geometry is in metres on the sheet and paper layout is in millimetres; the two never mix up, because a sheet's scale
only changes how many metres a millimetre stands for.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely

from . import linework as lw
from . import symbol as sym
from .keyplan import Composer, Line, Mapper, Sheet, Txt, _clip, _merge, _runs_across, load_template, text_width
from .readings import box_key
from .records import Bridge

LEGEND = [
    ("PROP. WORK SHOWN IN RED", "KP_TEXT_PRO"),
    ("EXIST. WORK SHOWN IN BLACK", "KP_TEXT"),
    ("EXIST. RAIL BOUNDARY SHOWN IN GREEN", "KP_TEXT_BDY"),
]
MAX_TRACK_OFFSET_M = 40.0  # a track further than this from the bridge's nearest track is not one the bridge carries
MAX_NEAREST_M = 90.0  # a bridge whose nearest track is further away than this (a footbridge anchored off the line) has none
MAX_TRACKS_PER_KIND = 3
MIN_PIECE_M = 2.0  # a piece of track shorter than this, where lines cross or a junction turns, is a speck and not a track
TRACK_SIMPLIFY_M = 0.05  # how far a drawn track may stray from the plan's own line: a curve must not turn into a polygon


def val(node, default=""):
    if isinstance(node, dict) and "value" in node:
        v = node["value"]
        return default if v is None else v
    return default if node is None else node


@dataclass(eq=False)  # a track is told apart by identity: comparing the point arrays raises when their lengths differ
class Track:
    pts: np.ndarray  # sheet metres, x ascending
    proposed: bool
    y0: float  # height at the bridge


# ---- the tracks: fetched, joined, de-duplicated


def fetch_tracks(composer: Composer, b: Bridge, angle: float, half: float) -> list[Track]:
    roles, model = composer.roles, composer.model
    world = composer._world_box(b, angle, -half, -200, half, 200)
    box = shapely.box(-half, -200, half, 200)
    runs: dict[bool, list[np.ndarray]] = {False: [], True: []}
    for r in roles.tree_track.query(world, predicate="intersects"):
        prim = int(roles.track[int(r)])
        for run in _clip(composer._local(model.points(prim), b, angle), box):
            if not _runs_across(run):
                runs[bool(roles.proposed[prim])].append(run)
    out: list[Track] = []
    for pro, pieces in runs.items():
        for pts in _merge(pieces, TRACK_SIMPLIFY_M, gap=1.5, min_length=20.0):
            arr = lw.ascending(np.array(pts))
            y0 = lw.y_at(arr, 0.0)
            if len(arr) >= 2 and y0 is not None:
                out.append(Track(arr, pro, y0))
    return out


def _coincident(a: Track, b: Track, tol: float = 1.0) -> bool:
    lo, hi = max(a.pts[0, 0], b.pts[0, 0]), min(a.pts[-1, 0], b.pts[-1, 0])
    if hi - lo < 0.3 * min(a.pts[-1, 0] - a.pts[0, 0], b.pts[-1, 0] - b.pts[0, 0]):
        return False
    xs = np.linspace(lo, hi, 9)
    return all(abs(lw.y_at(a.pts, x) - lw.y_at(b.pts, x)) < tol for x in xs)


def clean_tracks(tracks: list[Track], half: float) -> list[Track]:
    """The lines the bridge carries: long enough to be the line itself, close to the bridge's nearest track (a footbridge
    may be anchored some way off the line it crosses), each drawn once."""
    long_enough = [t for t in tracks if (t.pts[-1, 0] - t.pts[0, 0]) >= 0.5 * half]
    if not long_enough:
        return []
    nearest = min(long_enough, key=lambda t: abs(t.y0))
    if abs(nearest.y0) > MAX_NEAREST_M:
        return []
    near = [t for t in long_enough if abs(t.y0 - nearest.y0) <= MAX_TRACK_OFFSET_M]
    near.sort(key=lambda t: -(t.pts[-1, 0] - t.pts[0, 0]))
    kept: list[Track] = []
    for t in near:
        if not any(u.proposed == t.proposed and _coincident(t, u) for u in kept):
            kept.append(t)
    final: list[Track] = []
    for pro in (False, True):
        mine = sorted((t for t in kept if t.proposed == pro), key=lambda t: abs(t.y0))[:MAX_TRACKS_PER_KIND]
        final += mine
    for t in final:
        g = shapely.LineString(t.pts).simplify(TRACK_SIMPLIFY_M, preserve_topology=False)
        t.pts = lw.ascending(shapely.get_coordinates(g)) if g.length > 0 else t.pts
    return sorted(final, key=lambda t: t.y0)


def boundary_sides(composer: Composer, b: Bridge, angle: float, half: float, tracks: list[Track]) -> dict[str, bool]:
    """Does the drawing have a railway boundary above and below the tracks here?"""
    roles, model = composer.roles, composer.model
    world = composer._world_box(b, angle, -half, -150, half, 150)
    ys: list[float] = []
    for r in roles.tree_boundary.query(world, predicate="intersects"):
        pts = composer._local(model.points(int(roles.boundary[int(r)])), b, angle)
        inside = pts[(np.abs(pts[:, 0]) <= half) & (np.abs(pts[:, 1]) <= 150)]
        ys.extend(inside[:, 1].tolist())
    hi = max((t.y0 for t in tracks), default=0.0)
    lo = min((t.y0 for t in tracks), default=0.0)
    return {"top": any(y > hi + 3 for y in ys), "bottom": any(y < lo - 3 for y in ys)}


def fetch_boundary(composer: Composer, b: Bridge, angle: float, half: float) -> list[np.ndarray]:
    roles, model = composer.roles, composer.model
    world = composer._world_box(b, angle, -half, -150, half, 150)
    box = shapely.box(-half, -150, half, 150)
    pieces: list[np.ndarray] = []
    for r in roles.tree_boundary.query(world, predicate="intersects"):
        pieces.extend(_clip(composer._local(model.points(int(roles.boundary[int(r)])), b, angle), box))
    return [lw.ascending(np.array(p)) for p in _merge(pieces, 0.3, gap=0.8, min_length=8.0)]


def drawn_parts(pts: np.ndarray, win: tuple[float, float, float, float]) -> list[np.ndarray]:
    """The parts of a track inside the sheet that are long enough to be track: where lines cross, a polyline can leave a
    metre-long loop that cutting it to the sheet turns into a piece of its own."""
    return [part for part in lw.clip_box(pts, *win) if float(np.hypot(*np.diff(part, axis=0).T).sum()) >= MIN_PIECE_M]


def track_turn(tracks: list[Track], half: float) -> float | None:
    """How far the tracks turn across the view, in degrees: the angle between the line's direction over the first and
    over the last quarter of what is shown. It reads height along the sheet, so copies of a line drawn on top of each
    other cannot fool it."""
    best: float | None = None
    for t in tracks:
        lo, hi = max(float(t.pts[0, 0]), -half), min(float(t.pts[-1, 0]), half)
        if hi - lo < 0.5 * half:
            continue
        xs = np.linspace(lo, hi, 41)
        ys = [lw.y_at(t.pts, float(x)) for x in xs]
        if any(ys[i] is None for i in (0, 10, 30, 40)):
            continue
        a0 = math.degrees(math.atan2(ys[10] - ys[0], xs[10] - xs[0]))
        a1 = math.degrees(math.atan2(ys[40] - ys[30], xs[40] - xs[30]))
        best = abs(a1 - a0) if best is None else max(best, abs(a1 - a0))
    return None if best is None else round(best, 1)


# ---- the zoom


def choose_scale(
    tracks: list[Track], plan_w: float, plan_h: float, u: float, tpl: dict, fixed: int | None
) -> tuple[int, list[str]]:
    """Zoom so the tracks stand about as far apart as in the reference, as far as the curve allows."""
    SC = tpl["scale"]
    notes: list[str] = []
    scales = SC["list"]
    if fixed:
        return fixed, notes
    if not tracks:
        notes.append("NO_TRACK_FOUND")
        return 1000, notes
    ys0 = [t.y0 for t in tracks]
    spread = max(ys0) - min(ys0)
    mean0 = sum(ys0) / len(ys0)
    lo_mm, hi_mm = (v * u for v in SC["target_sep_px"])

    def fits(s: int) -> bool:
        half = plan_w * s / 2000.0
        xs = np.linspace(-half, half, 25)
        dev = 0.0
        for t in tracks:
            for x in xs:
                y = lw.y_at(t.pts, float(x))
                if y is not None:
                    dev = max(dev, abs(y - mean0))
        return dev * 1000.0 / s <= SC["fit_share"] * plan_h

    if spread > 0.5:
        usable = [s for s in scales if spread * 1000.0 / s <= hi_mm]
        for s in usable:
            if fits(s):
                if spread * 1000.0 / s < lo_mm:
                    notes.append("TRACKS_CLOSE_AT_THIS_ZOOM")
                return s, notes
        notes.append("CURVE_FORCED_WIDER_VIEW")
        return next((s for s in reversed(scales) if fits(s)), scales[-1]), notes
    want = SC["single_track_half_m"] * 2000.0 / plan_w
    return next((s for s in scales if s >= want and fits(s)), scales[-1]), notes


# ---- the sheet


# (tracks moved down the page as a fraction of its height, label lifted in reference px), in the order tried
DEFAULT_TRIES = [[0.0, 0.0], [0.02, 0.0], [-0.02, 0.0], [0.04, 0.0], [0.0, 20.0], [0.02, 20.0], [0.04, 20.0]]


def compose_reference(composer: Composer, b: Bridge, cfg: dict, tpl: dict | None = None) -> Sheet:
    """Compose the sheet. Posts stand in fixed places, so when one cannot be placed the tracks are moved a little up or
    down the page, which gives the posts above or below them more room; the first arrangement that places every post wins."""
    tpl = tpl or load_template("keyplan_reference.json")
    base = tpl["layout"]["tracks_y"]
    tries = tpl["layout"].get("tries", DEFAULT_TRIES)
    best: Sheet | None = None
    for dy, lift in tries:
        sheet = _compose(composer, b, cfg, tpl, base + dy, lift)
        if best is None or len(sheet.facts.get("posts_not_placed", [])) < len(best.facts.get("posts_not_placed", [])):
            best = sheet
        if not sheet.facts.get("posts_not_placed"):
            break
    return best


def _compose(composer: Composer, b: Bridge, cfg: dict, tpl: dict, tracks_y: float, lift: float = 0.0) -> Sheet:
    pg, T, L, SY = tpl["page"], tpl["text"], tpl["layout"], tpl["symbol"]
    u = pg["width"] / tpl["ref_px"]  # millimetres per reference pixel
    left, right = pg["margin"], pg["width"] - pg["margin"]
    bottom, top = pg["margin"], pg["height"] - pg["margin"]
    plan_w, plan_h = right - left - 4, top - bottom - 4
    view = cfg.get("views", {}).get("plan", {})
    scale_cfg = str(view.get("scale", "NTS")).upper()
    fixed = None if scale_cfg == "NTS" else int(scale_cfg.split(":")[-1])
    d = cfg.get("direction", {})
    reverse = bool(d.get("reverse"))

    base_angle, sign, _ = composer._rotation(b, 250.0)
    angle = base_angle + (180.0 if reverse else 0.0) + float(d.get("rotate_deg") or 0.0)
    far = tpl["window"]["max_half"]
    tracks = clean_tracks(fetch_tracks(composer, b, angle, far), far)
    scale, notes = choose_scale(tracks, plan_w, plan_h, u, tpl, fixed)
    k = scale / 1000.0
    half = plan_w * scale / 2000.0

    exg = [t for t in tracks if not t.proposed]
    pro = [t for t in tracks if t.proposed]
    # the bridge's own track is the existing track nearest the proposed one (or the only one)
    anchor_track = None
    if exg:
        anchor_track = min(exg, key=lambda t: min((abs(t.y0 - p.y0) for p in pro), default=abs(t.y0)))
    elif pro:
        anchor_track = pro[0]
    block = [t.y0 for t in tracks] or [0.0]
    y_mid = (max(block) + min(block)) / 2.0
    track_y = top - tracks_y * (top - bottom)
    m = Mapper(tpl, scale, (left, bottom, right, top), y_mid - (track_y - (bottom + top) / 2.0) * k)
    mid_x = (left + right) / 2.0

    composer._set_path(b, angle, sign, half)
    xy_chain = lambda dx: composer._xy((-1.0 if reverse else 1.0) * dx)  # noqa: E731

    sheet = Sheet(b.key, scale, angle, list(b.anchor), half, pg, [m.x(left), m.y(bottom), m.x(right), m.y(top)])
    placed: list[tuple[float, float, float, float]] = []

    def px(v: float) -> float:
        return v * u

    def put(x, y, h, text, layer="KP_TEXT", align="LEFT", rot=0.0, group="", style="KP", reserve=True):
        if not text:
            return
        sheet.texts.append(Txt(m.x(x), m.y(y), m.h(h), text, layer, align, rot, group, style))
        if not reserve:
            return
        placed.append(rect_of(x, y, text_width(text, h, style), h, rot, align))

    def line(pts, layer):
        sheet.lines.append(Line([m.p(*p) for p in pts], layer))

    def model_line(pts, layer):
        sheet.lines.append(Line([(float(x), float(y)) for x, y in pts], layer))

    line([(left, bottom), (right, bottom), (right, top), (left, top), (left, bottom)], "KP_FRAME")

    # ---- tracks, boundary
    win = (m.x(left + 1), m.y(bottom + 1), m.x(right - 1), m.y(top - 1))
    for t in tracks:
        for part in drawn_parts(t.pts, win):
            model_line(part, "KP_TRACK_PRO" if t.proposed else "KP_TRACK_EXG")

    mark = str(val(cfg.get("boundary_mark")))
    mode = view.get("boundary", "schematic")
    sides = boundary_sides(composer, b, angle, far, tracks) if tracks else {"top": False, "bottom": False}
    boundary_paper: dict[str, np.ndarray | None] = {"top": None, "bottom": None}
    if tracks:
        if mode == "schematic":
            gap_m = px(L["boundary_gap"]) * k
            top_t = max(tracks, key=lambda t: t.y0)
            bot_t = min(tracks, key=lambda t: t.y0)
            candidates = {"top": lw.parallel(top_t.pts, gap_m), "bottom": lw.parallel(bot_t.pts, -gap_m)}
        else:
            drawn = fetch_boundary(composer, b, angle, far)
            hi_y = max(t.y0 for t in tracks)
            candidates = {"top": None, "bottom": None}
            for pts in drawn:
                ymid = float(np.mean(pts[:, 1]))
                side = "top" if ymid > hi_y else "bottom"
                if candidates[side] is None or len(pts) > len(candidates[side]):
                    candidates[side] = pts
        for side, pts in candidates.items():
            if pts is None or not sides[side]:
                continue
            clipped = lw.clip_box(pts, *win)
            if not clipped:
                continue
            main = max(clipped, key=len)
            paper = np.column_stack([[m.px(x) for x in main[:, 0]], [m.py(y) for y in main[:, 1]]])
            boundary_paper[side] = paper
            mark_w = text_width(mark, px(T["mark"]), "KP_SANS") if mark else 0.0
            segs, marks = lw.dashes(paper, px(tpl["dash"]["boundary"]), px(tpl["dash"]["boundary_gap"] if mark else 13), mark_w)
            for seg in segs:
                line([tuple(p) for p in seg], "KP_BOUNDARY_EXG")
            h = px(T["mark"])
            for x, y, ang in marks:
                a = math.radians(ang)
                bx, by = x + math.sin(a) * 0.35 * h, y - math.cos(a) * 0.35 * h  # the mark sits centred on the line
                put(bx, by, h, mark, "KP_TEXT_BDY", "CENTER", ang, "mark", "KP_SANS", reserve=False)

    # ---- the standard bridge symbol, square to the bridge's own track
    sym_info = _symbol(sheet, m, composer, tracks, anchor_track, exg, pro, k, SY, u, line=model_line)
    spacing = _dimension(sheet, m, cfg, sym_info, tpl, u, k, put, placed) if sym_info else None
    leader_x = mid_x

    # ---- stations, north, legend, title
    _north(m, line, put, left, right, top, angle, tpl, u)
    _stations(cfg, put, line, left, right, top, reverse, tpl, u)
    legend_box = _legend(line, put, left, bottom, tpl, u)
    placed.append(legend_box)

    # ---- the label and its leader
    rows = [(val(r["text"]), "KP_TEXT_PRO" if r.get("proposed") else "KP_TEXT") for r in cfg.get("title", [])]
    rows = [r for r in rows if r[0]]
    box = _label(sheet, m, composer, rows, left, right, top, leader_x, sym_info, tpl, u, put, line, placed, lift)

    _track_names(sheet, m, cfg, exg, pro, anchor_track, left, right, tpl, u, put, placed)

    # title and curve table first: they are fixed, so the posts are set out around them
    label = "SCALE -NTS" if fixed is None else f"SCALE 1:{fixed}"
    cx = left + (right - left) * L["title"]["x"]
    ky, sy = bottom + px(L["title"]["key_y"]), bottom + px(L["title"]["scale_y"])
    put(cx, ky, px(T["title"]), "KEY PLAN", "KP_TEXT_PRO", "CENTER", group="title")
    w = text_width("KEY PLAN", px(T["title"]))
    line([(cx - w / 2, ky - px(2.5)), (cx + w / 2, ky - px(2.5))], "KP_LEADER")
    put(cx, sy, px(T["scale"]), label, "KP_TEXT_PRO", "CENTER", group="title")
    title_right = cx + max(w, text_width(label, px(T["scale"]))) / 2 + 4 * u
    curve_drawn = _curve(cfg, put, line, right, bottom, tpl, u, placed, title_right)

    used = _posts(cfg, b, tpl, u, left, right, bottom, top, boundary_paper, tracks, m, put, line, placed, reverse, sheet)

    sheet.facts.update(
        {
            "style": "reference",
            "scale": scale,
            "scale_label": label,
            "window_half_m": round(half, 1),
            "rotation_deg": round(angle, 3),
            "direction": {"reverse": reverse, "rotate_deg": float(d.get("rotate_deg") or 0.0)},
            "chainage_rises_right": (xy_chain(50.0)[0] > xy_chain(-50.0)[0]) != reverse,
            "chainage_rises_left_as_asked": (xy_chain(50.0)[0] < xy_chain(-50.0)[0]) == reverse,
            "posts_drawn": used,
            "track_spacing_m": spacing,
            "curve_drawn": curve_drawn,
            "track_turn_deg": track_turn(tracks, half),
            "track_entities": sum(1 for ln in sheet.lines if ln.layer in ("KP_TRACK_EXG", "KP_TRACK_PRO")),
            "curves_near": _curves_around(composer, b, half),
            "stations": {kk: val(v.get("name")) for kk, v in cfg.get("stations", {}).items()},
            "label_rows": [r[0] for r in rows],
            "label_box_mm": [round(v, 1) for v in box] if box else None,
            "symbol": "standard",
            "symbol_layout": sym_info["layout"] if sym_info else "none",
            "tracks": {"existing": len(exg), "proposed": len(pro)},
            "boundary": {
                "mode": mode,
                "top": bool(boundary_paper["top"] is not None),
                "bottom": bool(boundary_paper["bottom"] is not None),
                "in_drawing": sides,
            },
            "notes": notes,
            "transform": {"origin_wcs": list(b.anchor), "rotation_deg": angle, "units": "drawing units, origin at bridge"},
        }
    )
    sheet.counts.update({"track": len(tracks), "track_exg": len(exg), "track_pro": len(pro)})
    return sheet


def _curves_around(composer: Composer, b: Bridge, half: float) -> list[dict]:
    """The curves the drawing describes within the view, and whether the bridge stands on each."""
    if b.chainage is None:
        return []
    return [
        {
            "number": c.number,
            "kind": c.kind,
            "start": c.start,
            "end": c.end,
            "on": c.start <= b.chainage <= c.end,
            "box": box_key(c.number, c.kind, c.x, c.y),
        }
        for c in composer._curves_near(b, half)
    ]


# ---- the symbol and the dimension


def _symbol(sheet, m, composer, tracks, anchor_track, exg, pro, k, SY, u, line) -> dict | None:
    """Place the standard symbol square to the track at the bridge. Positions across the track are measured, so the
    halves land on the right lines; the symbol itself never changes with the type of bridge."""
    if not tracks or anchor_track is None:
        return None
    theta = lw.slope_deg(anchor_track.pts, 0.0)
    a = math.radians(theta)
    t_vec, n_vec = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
    origin = (0.0, anchor_track.y0)
    normal = shapely.LineString(
        [(origin[0] - 120 * n_vec[0], origin[1] - 120 * n_vec[1]), (origin[0] + 120 * n_vec[0], origin[1] + 120 * n_vec[1])]
    )

    def across(t: Track) -> float:
        """Distance of a track from the bridge's own track, measured square to it, in metres (up is positive)."""
        hit = shapely.intersection(normal, shapely.LineString(t.pts))
        if hit.is_empty:
            return (t.y0 - origin[1]) / max(math.cos(a), 0.3)
        pts = shapely.get_coordinates(hit)
        v = [((x - origin[0]) * n_vec[0] + (y - origin[1]) * n_vec[1]) for x, y in pts]
        return min(v, key=abs)

    exg_v = [across(t) / k for t in exg]
    pro_v = [across(t) / k for t in pro]
    spec = sym.Spec(*(SY[n] * u for n in ("half_gap", "hook_dx", "hook_dy", "pad_exg", "pad_pro", "pad_alone")))
    built = sym.build(exg_v, pro_v, spec)
    if built is None:
        return None

    def place(pts):
        return [(origin[0] + (x * t_vec[0] + v * n_vec[0]) * k, origin[1] + (x * t_vec[1] + v * n_vec[1]) * k) for x, v in pts]

    for poly in built.black:
        line(place(poly), "KP_BRIDGE")
    for poly in built.red:
        line(place(poly), "KP_BRIDGE_PRO")
    all_pts = [p for poly in built.black + built.red for p in place(poly)]
    return {
        "layout": built.layout,
        "theta": theta,
        "origin": origin,
        "t": t_vec,
        "n": n_vec,
        "exg_v": exg_v,
        "pro_v": pro_v,
        "paper_lo": min(m.py(y) for _, y in all_pts),
        "paper_hi": max(m.py(y) for _, y in all_pts),
        "paper_x": (min(m.px(x) for x, _ in all_pts), max(m.px(x) for x, _ in all_pts)),
    }


def _dimension(sheet, m, cfg, si, tpl, u, k, put, placed) -> float | None:
    """The distance between the existing and the proposed track at the bridge, measured square to the track."""
    if not cfg.get("measure", {}).get("track_spacing", True) or not si["exg_v"] or not si["pro_v"]:
        return None
    pairs = [(e, p) for e in si["exg_v"] for p in si["pro_v"]]
    ve, vp = min(pairs, key=lambda ep: abs(ep[0] - ep[1]))
    spacing = abs(ve - vp) * k
    if spacing < 0.3:
        return None
    D, T = tpl["dimension"], tpl["text"]
    h = T["dim"] * u
    text = f"{spacing:.3f}M"
    w = text_width(text, h)
    off = D["offset"] * u
    v_hi, v_lo = max(ve, vp), min(ve, vp)
    v_end = v_lo - D["end_drop"] * u - w
    ox, oy = si["origin"]
    t, n = si["t"], si["n"]

    def at(uu, vv):  # paper mm in the symbol's frame -> sheet metres
        return (ox + (uu * t[0] + vv * n[0]) * k, oy + (uu * t[1] + vv * n[1]) * k)

    def mline(a, b):
        sheet.lines.append(Line([at(*a), at(*b)], "KP_DIM"))

    mline((off, v_hi), (off, v_end))
    tick = D["tick"] * u
    for v in (ve, vp):
        mline((off - tick, v - tick), (off + tick, v + tick))
    # the figure lies along the line, to its left, reading away from the bridge's lower end
    bx, by = at(off - 1.4, v_end + 1.0)
    sheet.texts.append(Txt(bx, by, m.h(h), text, "KP_TEXT_PRO", "LEFT", si["theta"] + 90.0, "dim"))
    pts = [m.px(at(off, v)[0]) for v in (v_hi, v_end)] + [m.px(at(off - 1.4 - h, v_end)[0])]
    ys = [m.py(at(off, v)[1]) for v in (v_hi, v_end)]
    placed.append((min(pts) - 1, min(ys) - 1, max(pts) + 1, max(ys) + 1))
    return round(spacing, 3)


# ---- the lettering round the edge


def _north(m, line, put, left, right, top, angle, tpl, u):
    L = tpl["layout"]["north"]
    w, h = L["w"] * u, L["h"] * u
    x0, y0 = right - w, top - h
    line([(x0, top), (x0, y0), (right, y0)], "KP_FRAME")
    cx, cy = right - w / 2, top - h / 2 - 0.5 * u
    a = math.radians(90 - angle)
    r = min(w, h) * 0.26
    ux, uy = math.cos(a), math.sin(a)
    tip, tail = (cx + r * ux, cy + r * uy), (cx - r * ux, cy - r * uy)
    nx, ny = -uy, ux
    line([tail, tip], "KP_FRAME")
    line(
        [
            (tip[0] - 0.35 * r * ux + 0.22 * r * nx, tip[1] - 0.35 * r * uy + 0.22 * r * ny),
            tip,
            (tip[0] - 0.35 * r * ux - 0.22 * r * nx, tip[1] - 0.35 * r * uy - 0.22 * r * ny),
        ],
        "KP_FRAME",
    )
    hn = tpl["text"]["north"] * u
    lx = min(max(cx + (r + 1.0 * hn) * ux, x0 + 0.8 * hn), right - 0.8 * hn)
    ly = min(max(cy + (r + 1.0 * hn) * uy - 0.5 * hn, y0 + 0.3 * hn), top - 1.5 * hn)
    put(lx, ly, hn, "N", "KP_TEXT", "CENTER", group="north")


def _stations(cfg, put, line, left, right, top, reverse, tpl, u):
    """The stations at the two ends, each with its arrow, as in the reference: name over a rule, arrow at the outer end."""
    S, T = tpl["layout"]["station"], tpl["text"]
    st = cfg.get("stations", {})
    ends = {"left": st.get("next" if reverse else "previous", {}), "right": st.get("previous" if reverse else "next", {})}
    h, hn = T["station"] * u, T["note"] * u
    north_w = tpl["layout"]["north"]["w"] * u
    for side, s in ends.items():
        name, note = val(s.get("name")), val(s.get("note"))
        if not name and not note:
            continue
        width = max(text_width(name, h), text_width(note, hn)) + 12 * u
        y_line = top - S["arrow_y"] * u
        head, spread = 9 * u, 2.2 * u
        if side == "left":
            x0 = left + S["x"] * u
            line([(x0 + width, y_line), (x0, y_line)], "KP_FRAME")
            line([(x0 + head, y_line + spread), (x0, y_line), (x0 + head, y_line - spread)], "KP_FRAME")
            put(x0 + 5 * u, top - S["name_y"] * u, h, name, "KP_TEXT", "LEFT", group="station")
            put(x0 + 5 * u, top - S["note_y"] * u, hn, note, "KP_TEXT_PRO", "LEFT", group="station")
        else:
            x1 = right - north_w - S["x"] * u * 1.5
            line([(x1 - width, y_line), (x1, y_line)], "KP_FRAME")
            line([(x1 - head, y_line + spread), (x1, y_line), (x1 - head, y_line - spread)], "KP_FRAME")
            put(x1 - 5 * u, top - S["name_y"] * u, h, name, "KP_TEXT", "RIGHT", group="station")
            put(x1 - 5 * u, top - S["note_y"] * u, hn, note, "KP_TEXT_PRO", "RIGHT", group="station")


def _legend(line, put, left, bottom, tpl, u) -> tuple[float, float, float, float]:
    G, h = tpl["layout"]["legend"], tpl["text"]["legend"] * u
    width = max(text_width(t, h) for t, _ in LEGEND) + 2 * G["pad_x"] * u
    pitch = G["pitch"] * u
    height = pitch * len(LEGEND) + 2 * G["pad_y"] * u - (pitch - h)
    x0, y0 = left + G["x"] * u, bottom + G["y"] * u
    line([(x0, y0), (x0 + width, y0), (x0 + width, y0 + height), (x0, y0 + height), (x0, y0)], "KP_FRAME")
    y = y0 + height - G["pad_y"] * u - h
    for text, layer in LEGEND:
        put(x0 + G["pad_x"] * u, y, h, text, layer, "LEFT", group="legend", reserve=False)
        y -= pitch
    return (x0 - 1, y0 - 1, x0 + width + 1, y0 + height + 1)


def _label(sheet, m, composer, rows, left, right, top, leader_x, sym_info, tpl, u, put, line, placed, lift=0.0):
    """The red-bordered label box hangs to the right of the leader, as in the reference."""
    if not rows:
        return None
    LB, h = tpl["layout"]["label"], tpl["text"]["label"] * u
    pitch, pad = LB["pitch"] * u, LB["pad"] * u
    avail = (right - 2) - (left + 40 * u)
    width = min(max(text_width(t, h) for t, _ in rows) + 2 * pad, avail)
    height = pitch * len(rows) + pad - (pitch - h)
    box_top = top - (LB["top"] - lift) * u  # a lift gives the posts below it more room
    x0 = min(leader_x - 2 * u, right - 2 - width)
    x0 = max(x0, left + 2)
    line(
        [(x0, box_top - height), (x0 + width, box_top - height), (x0 + width, box_top), (x0, box_top), (x0, box_top - height)],
        "KP_LEADER",
    )
    y = box_top - pad - h * 0.9
    for text, layer in rows:
        put(x0 + pad, y, h, composer._fit(text, h, width - 2 * pad), layer, "LEFT", group="label", reserve=False)
        y -= pitch
    placed.append((x0 - 1, box_top - height - 1, x0 + width + 1, box_top + 1))
    attach = min(max(leader_x, x0 + 1), x0 + width - 1)
    end = (sym_info["paper_lo"] + 14.5 * u) if sym_info else (box_top - height - 20 * u)
    line([(attach, box_top - height), (leader_x, end)], "KP_LEADER_PRO")
    return (x0, box_top - height, x0 + width, box_top)


def _centre_mark(text: str) -> tuple[bool, str]:
    """A leading C/L is drawn the way drawings write it: a C with an L tucked under it."""
    m = text[:3].upper() == "C/L" or text[:2].upper() == "CL"
    rest = text[3:].strip() if text[:3].upper() == "C/L" else (text[2:].strip() if m else text)
    return m, rest


def _track_names(sheet, m, cfg, exg, pro, anchor_track, left, right, tpl, u, put, placed):
    """Each track named on its own line, in its own colour: the proposed one at the left, the existing one at the right."""
    N, h = tpl["layout"]["names"], tpl["text"]["track"] * u
    names = {
        False: (val(cfg.get("tracks", {}).get("existing")), "KP_TEXT", N["existing_x"], exg),
        True: (val(cfg.get("tracks", {}).get("proposed")), "KP_TEXT_PRO", N["proposed_x"], pro),
    }
    for is_pro, (name, layer, frac, group) in names.items():
        if not name or not group:
            continue
        track = anchor_track if (not is_pro and anchor_track in group) else min(group, key=lambda t: abs(t.y0))
        centre, rest = _centre_mark(name)
        cw = text_width("C", h)
        full = (cw + 0.5 * h + text_width(rest, h)) if centre else text_width(rest, h)
        best = None
        for step in (0.0, 0.06, -0.06, 0.12, -0.12, 0.2, -0.2):
            x_start = left + (right - left) * (frac + step)
            if x_start < left + 2 or x_start + full > right - 2:
                continue
            xm = m.x(x_start + full / 2)
            y_model = lw.y_at(track.pts, xm)
            if y_model is None:
                continue
            ang = lw.slope_deg(track.pts, xm)
            a = math.radians(ang)
            t, n = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
            cx, cy = x_start + full / 2, m.py(y_model)
            sx, sy = cx - t[0] * full / 2 + n[0] * N["lift"] * u, cy - t[1] * full / 2 + n[1] * N["lift"] * u
            box = rect_of(sx, sy, full, h, ang)
            clash = sum(1 for q in placed if q[0] < box[2] and box[0] < q[2] and q[1] < box[3] and box[1] < q[3])
            if best is None or clash < best[0]:
                best = (clash, sx, sy, ang, t, n)
            if clash == 0:
                break
        if best is None:
            continue
        _, sx, sy, ang, t, n = best
        if centre:
            put(sx, sy, h, "C", layer, "LEFT", ang, "track", reserve=False)
            # the L of the centre-line mark, tucked under and a little right of the C
            lx, ly = sx + t[0] * 0.28 * h - n[0] * 0.15 * h, sy + t[1] * 0.28 * h - n[1] * 0.15 * h
            sheet.lines.append(
                Line(
                    [
                        m.p(lx - n[0] * 0.15 * h + n[0] * 0.55 * h, ly - n[1] * 0.15 * h + n[1] * 0.55 * h),
                        m.p(lx - n[0] * 0.15 * h - n[0] * 0.55 * h, ly - n[1] * 0.15 * h - n[1] * 0.55 * h),
                        m.p(
                            lx - n[0] * 0.15 * h - n[0] * 0.55 * h + t[0] * 0.5 * h,
                            ly - n[1] * 0.15 * h - n[1] * 0.55 * h + t[1] * 0.5 * h,
                        ),
                    ],
                    layer,
                )
            )
            put(sx + t[0] * (cw + 0.5 * h), sy + t[1] * (cw + 0.5 * h), h, rest, layer, "LEFT", ang, "track", reserve=False)
        else:
            put(sx, sy, h, rest, layer, "LEFT", ang, "track", reserve=False)
        placed.append(rect_of(sx, sy, full, h, ang))


# ---- grade posts


def _posts(cfg, b, tpl, u, left, right, bottom, top, bdy, tracks, m, put, line, placed, reverse, sheet) -> list[dict]:
    """Posts in the reference form, in fixed places: previous to the left, next to the right, existing above the
    tracks and proposed below, hung just outside the boundary. Not to scale, so a post stands where it reads best;
    the chainage written on it is the real one."""
    P, T = tpl["post"], tpl["text"]
    h = T["grade"] * u
    s = math.radians(P["slope_deg"])
    cs, sn = math.cos(s), math.sin(s)
    out: list[dict] = []
    seen: set[tuple] = set()

    def edge(side: str, x: float) -> float | None:
        pts = bdy.get(side)
        if pts is not None:
            y = lw.y_at(pts, x)
            if y is not None:
                return y
        ys = [m.py(yy) for t in tracks if (yy := lw.y_at(t.pts, m.x(x))) is not None]
        if not ys:
            return None
        gap = tpl["layout"]["boundary_gap"] * u
        return max(ys) + gap if side == "top" else min(ys) - gap

    items = [g for g in cfg.get("grades", []) if g.get("show")]
    for g in sorted(items, key=lambda g: (g["kind"], g["role"])):
        ch = val(g["chainage"], None)
        if ch is None:
            continue
        left_v, right_v = (val(g["after"]), val(g["before"])) if reverse else (val(g["before"]), val(g["after"]))
        level = val(g["level"], None)
        sig = (g["kind"], round(float(ch), 2), left_v, right_v, level)
        if sig in seen:
            continue  # parallel lines writing the same post: one post says it
        seen.add(sig)
        above = g["kind"] == "EXG"
        frac = P["slots"].get(g["role"], 0.5)
        slot_x = left + (right - left) * ((1 - frac) if reverse else frac)
        arm_l = max(P["arm_min"] * u, text_width(left_v, h) + 12 * u)
        arm_r = max(P["arm_min"] * u, text_width(right_v, h) + 12 * u)
        ch_text = f"CH:{float(ch):.3f}"
        lvl_text = f"{P.get('level_label', 'RL')} {float(level):.3f}" if level not in (None, "") else ""
        need = max(text_width(ch_text, h), text_width(lvl_text, h)) + 6 * u
        stems = sorted({max(P["stem"] * u, need), need}, reverse=True)  # the reference's length, or just enough for the text
        spot = None
        for shift in [0] + [k * sgn for k in range(10, 210, 10) for sgn in (1, -1)]:
            x = slot_x + shift * u
            if x - arm_l * cs < left + 2 or x + arm_r * cs > right - 2:
                continue
            y_edge = edge("top" if above else "bottom", x)
            if y_edge is None:
                continue
            for gap, stem in [(g, st) for g in P["gaps"] for st in stems]:
                if above:
                    stem_bot = y_edge + gap * u
                    bar_y = stem_bot + stem
                else:
                    bar_y = y_edge - gap * u
                    stem_bot = bar_y - stem
                rise = max(arm_l * abs(sn), arm_r * abs(sn))
                box = (x - arm_l * cs - 1, min(stem_bot, bar_y - arm_r * abs(sn)) - 1, x + arm_r * cs + 1, bar_y + rise + h + 3)
                if box[0] < left + 2 or box[2] > right - 2 or box[1] < bottom + 2 or box[3] > top - 2:
                    continue
                if not any(_hit(box, q) for q in placed):
                    spot = (x, bar_y, stem_bot, box, shift)
                    break
            if spot:
                break
        if spot is None:
            sheet.facts.setdefault("posts_not_placed", []).append(g["id"])
            continue
        x, bar_y, stem_bot, box, shift = spot
        placed.append(box)
        layer, tlayer = ("KP_GRADE", "KP_TEXT") if above else ("KP_GRADE_PRO", "KP_TEXT_PRO")
        line([(x - arm_l * cs, bar_y - arm_l * sn), (x + arm_r * cs, bar_y + arm_r * sn)], layer)
        line([(x, bar_y), (x, stem_bot)], layer)
        gp, lift = P["label_gap"] * u, P["text_lift"] * u
        ox, oy = -sn * lift, cs * lift  # just above the bar, measured square to it
        sheet.texts.append(
            Txt(m.x(x - gp * cs + ox), m.y(bar_y - gp * sn + oy), m.h(h), left_v, tlayer, "RIGHT", P["slope_deg"], "post")
        )
        sheet.texts.append(
            Txt(m.x(x + gp * cs + ox), m.y(bar_y + gp * sn + oy), m.h(h), right_v, tlayer, "LEFT", P["slope_deg"], "post")
        )
        sheet.texts.append(Txt(m.x(x - 1.3 * u), m.y(stem_bot + 1.5 * u), m.h(h), ch_text, tlayer, "LEFT", 90.0, "post"))
        if lvl_text:
            sheet.texts.append(Txt(m.x(x + 1.3 * u + h), m.y(stem_bot + 1.5 * u), m.h(h), lvl_text, tlayer, "LEFT", 90.0, "post"))
        out.append(
            {
                "id": g["id"],
                "kind": g["kind"],
                "role": g["role"],
                "chainage": ch,
                "x_mm": round(x, 1),
                "shifted_px": shift,
                "left": left_v,
                "right": right_v,
            }
        )
    return out


def _curve(cfg, put, line, right, bottom, tpl, u, placed, clear_x=0.0) -> bool:
    """Only when the bridge sits on a curve, and only the fields the drawing wrote."""
    c = cfg.get("curve", {})
    if not c.get("show"):
        return False
    names = [
        ("radius", "R"),
        ("degree", "D"),
        ("delta", "Δ"),
        ("tl", "TL"),
        ("cl", "CL"),
        ("tcl", "TCL"),
        ("trl", "TRL"),
        ("se", "SE"),
        ("shift", "SHIFT"),
        ("speed", "SPEED"),
    ]
    rows = [f"C.NO.{val(c.get('number'))}" if val(c.get("number")) else ""]
    rows += [f"{label} = {val(c['fields'][k])}" for k, label in names if k in c.get("fields", {}) and val(c["fields"][k])]
    rows = [r for r in rows if r]
    if len(rows) <= 1:
        return False
    h = tpl["text"]["curve"] * u
    colw = max(text_width(r, h) for r in rows) + 5 * u
    for cols in (2, 1):  # two columns when they clear the title, else one narrow column
        per = math.ceil(len(rows) / cols)
        width, height = colw * cols + 4 * u, per * h * 1.6 + 4 * u
        if right - width - 2 >= clear_x:
            break
    x0, y0 = right - width - 2, bottom + 2
    line([(x0, y0), (x0 + width, y0), (x0 + width, y0 + height), (x0, y0 + height), (x0, y0)], "KP_FRAME")
    placed.append((x0 - 1, y0 - 1, x0 + width + 1, y0 + height + 1))
    layer = "KP_TEXT_PRO" if c.get("kind") == "PRO" else "KP_TEXT"
    for i, r in enumerate(rows):
        put(
            x0 + 3 * u + (i // per) * colw,
            y0 + height - 3 * u - (i % per + 1) * h * 1.6 + 0.4 * h,
            h,
            r,
            layer,
            "LEFT",
            group="curve",
        )
    return True


def rect_of(x: float, y: float, w: float, h: float, ang: float = 0.0, align: str = "LEFT") -> tuple[float, float, float, float]:
    """The box round a text of width w and cap height h set at (x, y), turned by ang degrees."""
    a = math.radians(ang)
    t, n = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
    u0 = 0.0 if align == "LEFT" else (-w / 2 if align == "CENTER" else -w)
    pts = [(u0 + du, dv) for du in (0.0, w) for dv in (-0.25 * h, 1.05 * h)]
    xs = [x + t[0] * du + n[0] * dv for du, dv in pts]
    ys = [y + t[1] * du + n[1] * dv for du, dv in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def _hit(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _retraces(pts, slack: float = 1.0) -> bool:
    """A line laid out along the sheet runs one way. One that goes forward and then back doubles over itself; one drawn
    from right to left is only drawn the other way round."""
    steps = [float(b[0]) - float(a[0]) for a, b in zip(pts, pts[1:], strict=False)]
    return any(d > slack for d in steps) and any(d < -slack for d in steps)


def reference_checks(sheet: Sheet, b: Bridge, cfg: dict) -> list[dict]:
    """What the reference sheet must carry, checked from what was composed."""
    from .kpconfig import needs_confirmation

    checks: list[dict] = []
    f = sheet.facts

    def add(name, ok, detail="", level="ERROR"):
        checks.append({"check": name, "ok": bool(ok), "level": level, "detail": str(detail)[:200]})

    tr = f.get("tracks", {})
    add("CHAINAGE_KNOWN", val(cfg["bridge"]["chainage"], None) is not None)
    add("TRACK_FOUND", bool(tr.get("existing") or tr.get("proposed")), "no track near the bridge")
    add("EXISTING_TRACK_FOUND", bool(tr.get("existing")), "none in the drawing at this bridge", "WARNING")
    add("PROPOSED_TRACK_FOUND", bool(tr.get("proposed")), "none in the drawing at this bridge", "WARNING")
    add("STANDARD_SYMBOL", f.get("symbol") == "standard" and f.get("symbol_layout") != "none", f.get("symbol_layout"))
    add(
        "SYMBOL_HALVES_MATCH_TRACKS",
        f.get("symbol_layout") == "both" or not (tr.get("existing") and tr.get("proposed")),
        f.get("symbol_layout"),
    )
    bd = f.get("boundary", {})
    for side in ("top", "bottom"):
        # worth a word only where the drawing has a boundary on this side and it was not drawn
        add(f"BOUNDARY_{side.upper()}", bool(bd.get(side)) or not bd.get("in_drawing", {}).get(side), "not drawn", "WARNING")
    add("DIRECTION_AS_CONFIGURED", f.get("chainage_rises_left_as_asked", True), f.get("direction"))
    kinds = {g["kind"] for g in cfg.get("grades", []) if g.get("show")}
    for kind in sorted(kinds):
        drawn = [p for p in f.get("posts_drawn", []) if p["kind"] == kind]
        add(f"GRADE_POSTS_{kind}", len(drawn) >= 1, f"{len(drawn)} drawn", "WARNING")
    retraced = [ln.layer for ln in sheet.lines if ln.layer in ("KP_TRACK_EXG", "KP_TRACK_PRO") and _retraces(ln.pts)]
    add("TRACKS_ONE_PASS", not retraced, "a track doubles back over itself", "WARNING")
    add("GRADE_SHOWN", bool(f.get("posts_drawn")), "no grade post for this chainage")
    add("ALL_POSTS_PLACED", not f.get("posts_not_placed"), f.get("posts_not_placed"), "WARNING")
    for side in ("previous", "next"):
        add(f"STATION_{side.upper()}", bool(f.get("stations", {}).get(side)), "not in the drawing; add it", "WARNING")
    pending = needs_confirmation(cfg)
    add("VALUES_CONFIRMED", not pending, ", ".join(pending[:6]), "WARNING")
    open_s = [s for s in cfg.get("suggestions", []) if s.get("status") == "open"]
    add("NO_OPEN_SUGGESTIONS", not open_s, f"{len(open_s)} open", "WARNING")
    add("ZOOM_ADEQUATE", "CURVE_FORCED_WIDER_VIEW" not in f.get("notes", []), "the curve needed a wider view", "WARNING")
    return checks
