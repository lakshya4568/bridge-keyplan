"""Gradient, level and curve facts read from the drawing, each with an arithmetic check.

A gradient post states the grade on each side of it, and neighbouring posts state the same grade from
opposite ends. Levels at two posts give the same grade a third way. Curve boxes give a total length that must
equal the distance between their written transition points. So nothing here is taken on trust: a value that
fails its check is reported, not used quietly, and nothing is ever worked out to fill a gap.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field

import numpy as np
import shapely

from .dxfstream import DrawingModel
from .semantics import read_chainages
from .textlines import TextLine


@dataclass
class GradeValue:
    direction: str  # RISE, FALL or LEVEL, as written
    n: float | None  # 1 in n
    text: str


@dataclass
class GradePost:
    kind: str  # EXG or PRO
    line: str
    chainage: float
    level: float | None
    a: GradeValue | None
    b: GradeValue | None
    handles: list[str]
    x: float
    y: float
    source_rows: list[str] = field(default_factory=list)
    before: GradeValue | None = None  # towards lower chainage, once the sequence has been solved
    after: GradeValue | None = None
    arm_a: tuple[float, float] | None = None  # direction each value's arm points, where the arms were traced
    arm_b: tuple[float, float] | None = None
    method: str = "NEARBY_TEXT"  # TRACED_ARMS when read by following the post's own lines


@dataclass
class GradeSegment:
    kind: str
    line: str
    start: float
    end: float
    level_start: float | None
    level_end: float | None
    value: GradeValue | None
    value_end: GradeValue | None  # as written on the far post; differs from `value` only when the posts disagree
    measured_n: float | None  # from the two levels; None when a level is missing
    measured_direction: str | None
    checks: list[str]
    handles: list[str]


@dataclass
class CurvePoint:
    kind: str
    side: str
    name: str  # TTC1, TP1, TCC1, TCC2, TP2, TTC2
    chainage: float
    x: float
    y: float
    handles: list[str]


@dataclass
class Curve:
    number: str
    kind: str
    fields: dict[str, str]
    x: float
    y: float
    start: float | None = None
    end: float | None = None
    points: list[CurvePoint] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)
    handles: list[str] = field(default_factory=list)


@dataclass
class EngData:
    posts: list[GradePost]
    segments: dict[tuple[str, str], list[GradeSegment]]
    curves: list[Curve]
    points: list[CurvePoint]
    stats: dict

    def to_dict(self) -> dict:
        return {
            "posts": [asdict(p) for p in self.posts],
            "segments": {f"{k[0]}|{k[1]}": [asdict(s) for s in v] for k, v in self.segments.items()},
            "curves": [asdict(c) for c in self.curves],
            "stats": self.stats,
        }


def _kind(word: str | None) -> str:
    w = (word or "").upper()
    return "PRO" if w.startswith("PRO") else "EXG"


def _handles(model: DrawingModel, rows: list[TextLine]) -> list[str]:
    return sorted({model.texts[i].handle for r in rows for i in r.recs if model.texts[i].handle})


def _value(m: re.Match) -> GradeValue:
    if m.group("level"):
        return GradeValue("LEVEL", None, m.group(0).upper())
    direction = "RISE" if m.group("dir").upper().startswith("R") else "FALL"
    return GradeValue(direction, float(m.group("n")), m.group(0).upper())


def _same(a: GradeValue | None, b: GradeValue | None) -> bool:
    if a is None or b is None:
        return False
    if a.direction != b.direction:
        return False
    # drafters round a grade on one post and not the next: 106.37 and 106 are the same statement
    return a.n is None or b.n is None or abs(a.n - b.n) <= max(0.02, 0.005 * a.n)


class _Rows:
    def __init__(self, lines: list[TextLine]):
        self.lines = lines
        self.tree = shapely.STRtree(shapely.points(np.array([ln.mid for ln in lines]).reshape(-1, 2)))

    def near(self, x: float, y: float, r: float) -> list[TextLine]:
        return [self.lines[int(i)] for i in self.tree.query(shapely.Point(x, y).buffer(r))]


def _angle_gap(a: float, b: float) -> float:
    """Angle between two lines, ignoring which way they read."""
    d = abs((a - b) % 180)
    return min(d, 180 - d)


def _unit(p, q) -> tuple[float, float]:
    d = math.hypot(q[0] - p[0], q[1] - p[1]) or 1.0
    return (q[0] - p[0]) / d, (q[1] - p[1]) / d


def _trace_post(seed: TextLine, index, rows: _Rows, value_re: re.Pattern):
    """Stem from the post's label to its apex, then one arm each way. Returns (stem, arms) or None.

    Reading along the lines means a value can only come from this post's own arm.
    """
    h = seed.height
    box = shapely.buffer(shapely.Polygon(seed.corners()), 3 * h)
    apex_best = None
    for r in index.tree.query(box, predicate="intersects"):
        c = shapely.get_coordinates(index.geoms[int(r)])
        if len(c) != 2:
            continue
        length = float(np.hypot(*(c[1] - c[0])))
        if not 4 * h <= length <= 40 * h:
            continue
        ang = math.degrees(math.atan2(c[1][1] - c[0][1], c[1][0] - c[0][0]))
        if _angle_gap(ang, seed.rotation) < 60:
            continue
        d0, d1 = (math.hypot(q[0] - seed.mid[0], q[1] - seed.mid[1]) for q in c)
        near_end, far_end = (c[0], c[1]) if d0 <= d1 else (c[1], c[0])
        dist = min(d0, d1)
        if apex_best is None or dist < apex_best[0]:
            apex_best = (dist, near_end, far_end, int(r))
    if apex_best is None:
        return None
    _, foot, apex, stem_row = apex_best
    arms = []
    for r in index.tree.query(shapely.Point(*apex).buffer(0.1 * h), predicate="intersects"):
        r = int(r)
        if r == stem_row:
            continue
        c = shapely.get_coordinates(index.geoms[r])
        if len(c) != 2:
            continue
        far = c[0] if math.hypot(*(c[1] - apex)) < math.hypot(*(c[0] - apex)) else c[1]
        length = math.hypot(*(far - apex))
        if length < 1.5 * h or length > 30 * h:
            continue
        arms.append((tuple(far), length))
    if len(arms) < 1:
        return None
    # each text row serves one arm: nearest pairs first, so two arms never share a value
    options = []
    for k, (far, _) in enumerate(arms[:4]):
        ang = math.degrees(math.atan2(far[1] - apex[1], far[0] - apex[0]))
        mid = ((far[0] + apex[0]) / 2, (far[1] + apex[1]) / 2)
        for row in rows.near(*mid, 12 * h):
            if _angle_gap(row.rotation, ang) > 14:
                continue
            for j, vm in enumerate(value_re.finditer(row.text)):
                d = math.hypot(row.mid[0] - mid[0], row.mid[1] - mid[1])
                options.append((d, k, row.id, j, far, _value(vm), row))
    options.sort(key=lambda o: o[:4])
    used_arms: set[int] = set()
    used_rows: set[tuple[int, int]] = set()
    found = []
    for _, k, rid, j, far, value, row in options:
        if k in used_arms or (rid, j) in used_rows:
            continue
        used_arms.add(k)
        used_rows.add((rid, j))
        found.append((_unit(apex, far), value, row, k))
    found.sort(key=lambda f: f[3])
    return tuple(foot), tuple(apex), [f[:3] for f in found]


def read_posts(model: DrawingModel, lines: list[TextLine], source: dict, profile, index=None) -> list[GradePost]:
    seed = re.compile(source["seed"], re.I)
    line_re = re.compile(source["line"], re.I)
    value_re = re.compile(source["value"], re.I)
    level_re = re.compile(source["level"], re.I)
    rows = _Rows(lines)
    used: set[int] = set()
    posts: list[GradePost] = []
    for s in lines:
        m = seed.search(s.text)
        if not m or s.id in used or len(s.text) > 40:
            continue
        h = s.height
        traced = _trace_post(s, index, rows, value_re) if index is not None else None
        near = rows.near(*s.mid, 26 * h)

        def stem_gap(r: TextLine) -> float:
            if traced is None:
                return math.hypot(r.mid[0] - s.mid[0], r.mid[1] - s.mid[1])
            return float(shapely.distance(shapely.LineString([traced[0], traced[1]]), shapely.Point(*r.mid)))

        ch_row, ch = None, None
        best = math.inf
        for r in near:
            if _angle_gap(r.rotation, s.rotation) < 50 or len(r.text) > 30:
                continue
            found = read_chainages(r.text, profile)
            if found and stem_gap(r) < best:
                best, ch_row, ch = stem_gap(r), r, found[0].value
        if ch_row is None:
            continue
        a = math.radians(ch_row.rotation)
        ux, uy = math.cos(a), math.sin(a)
        if (ch_row.mid[0] - s.mid[0]) * ux + (ch_row.mid[1] - s.mid[1]) * uy < 0:
            ux, uy = -ux, -uy
        lvl, lvl_row = None, None
        best = math.inf
        for r in near:
            if _angle_gap(r.rotation, ch_row.rotation) > 3:
                continue
            lm = level_re.search(r.text)
            if lm and stem_gap(r) < best:
                best, lvl, lvl_row = stem_gap(r), float(lm.group("v")), r
        line_name = ""
        extra: list[TextLine] = []
        for r in near:
            lm = line_re.search(r.text)
            if lm and _angle_gap(r.rotation, s.rotation) < 3 and math.hypot(r.mid[0] - s.mid[0], r.mid[1] - s.mid[1]) < 5 * h:
                line_name = re.sub(r"\s+", " ", lm.group("line").upper().replace("DOWN", "DN")).strip()
                extra.append(r)
                break
        a_v, b_v, arm_a, arm_b = None, None, None, None
        method = "NEARBY_TEXT"
        chosen_rows: list[TextLine] = []
        if traced and traced[2]:
            method = "TRACED_ARMS"
            arm = traced[2]
            a_v, arm_a = arm[0][1], arm[0][0]
            chosen_rows.append(arm[0][2])
            if len(arm) > 1:
                b_v, arm_b = arm[1][1], arm[1][0]
                chosen_rows.append(arm[1][2])
        else:
            values: list[tuple[float, GradeValue, TextLine]] = []
            for r in rows.near(*ch_row.mid, 30 * h):
                if _angle_gap(r.rotation, ch_row.rotation) < 60 or len(r.text) > 26:
                    continue
                along = (r.mid[0] - s.mid[0]) * ux + (r.mid[1] - s.mid[1]) * uy
                across = -(r.mid[0] - s.mid[0]) * uy + (r.mid[1] - s.mid[1]) * ux
                if along < h or abs(across) > 12 * h:
                    continue
                values.extend((along, _value(vm), r) for vm in value_re.finditer(r.text))
            if values:
                nearest = min(v[0] for v in values)
                near_values = [v for v in values if v[0] - nearest <= 2.5 * h][:2]
                a_v = near_values[0][1]
                b_v = near_values[1][1] if len(near_values) > 1 else None
                chosen_rows = [v[2] for v in near_values]
        used.add(s.id)
        rows_used = [s, ch_row, *extra, *([lvl_row] if lvl_row else []), *chosen_rows]
        posts.append(
            GradePost(
                kind=_kind(m.group("kind")),
                line=line_name,
                chainage=ch,
                level=lvl,
                a=a_v,
                b=b_v,
                handles=_handles(model, rows_used),
                x=s.mid[0],
                y=s.mid[1],
                source_rows=[r.text[:40] for r in rows_used],
                arm_a=arm_a,
                arm_b=arm_b,
                method=method,
            )
        )
    return posts


def _dedupe(posts: list[GradePost]) -> list[GradePost]:
    """A post is often drawn in more than one view of the sheet."""
    seen: dict[tuple, GradePost] = {}
    for p in posts:
        key = (p.kind, p.line, round(p.chainage, 1))
        keep = seen.get(key)
        score = (p.a is not None) + (p.b is not None) + (p.level is not None)
        if keep is None or score > (keep.a is not None) + (keep.b is not None) + (keep.level is not None):
            seen[key] = p
    return sorted(seen.values(), key=lambda p: p.chainage)


def _solve_order(seq: list[GradePost]) -> None:
    """Which value faces which way.

    A traced arm points up or down the line, and the neighbouring posts show which way chainage runs, so
    geometry decides where it can. Otherwise the sequence is solved as a whole: each post keeps or swaps its
    pair so that neighbours agree most often.
    """
    n = len(seq)
    if n == 0:
        return
    prefer: dict[int, int] = {}
    for i, p in enumerate(seq):
        lo, hi = seq[max(0, i - 1)], seq[min(n - 1, i + 1)]
        run = (hi.x - lo.x, hi.y - lo.y)
        dots = [None if v is None else v[0] * run[0] + v[1] * run[1] for v in (p.arm_a, p.arm_b)]
        if dots[0] is not None and dots[1] is not None and dots[0] * dots[1] < 0:
            prefer[i] = 0 if dots[1] > dots[0] else 1

    def pair(p: GradePost, flip: int):
        return (p.b, p.a) if flip else (p.a, p.b)

    # agreement between neighbours decides; an arm's direction only breaks ties, because posts sit off the
    # track at varying offsets and their positions are a weak guide to the direction of chainage
    cost = [[0.0, 0.0] for _ in range(n)]
    back = [[0, 0] for _ in range(n)]
    for f in (0, 1):
        cost[0][f] = 0.1 * (prefer.get(0, f) != f)
    for i in range(1, n):
        for f in (0, 1):
            best, arg = math.inf, 0
            for g in (0, 1):
                _, right = pair(seq[i - 1], g)
                left, _ = pair(seq[i], f)
                c = cost[i - 1][g] + (0 if _same(right, left) else 1) + 0.1 * (prefer.get(i, f) != f)
                if c < best:
                    best, arg = c, g
            cost[i][f], back[i][f] = best, arg
    f = 0 if cost[-1][0] <= cost[-1][1] else 1
    for i in range(n - 1, -1, -1):
        seq[i].before, seq[i].after = pair(seq[i], f)
        f = back[i][f]


def _levels_contradict(p: GradePost, q: GradePost, v: GradeValue) -> bool:
    """Do the two posts' written levels rule out this grade between them? Only a clear contradiction counts: the wrong
    direction, or a fall or rise more than half as large again as the grade allows."""
    if p.level is None or q.level is None or q.chainage <= p.chainage:
        return False
    drop = q.level - p.level
    length = q.chainage - p.chainage
    if v.direction == "LEVEL":
        return abs(drop) > max(0.05, length / 2000)
    if v.n is None:
        return False
    if abs(drop) > 0.02 and (drop > 0) != (v.direction == "RISE"):
        return True
    expected = length / v.n
    return abs(abs(drop) - expected) > 0.5 * expected + 0.02


def _stitch(posts: list[GradePost], reach: float = 3000.0) -> list[list[GradePost]]:
    """Follow one physical line through its posts.

    A line's written name can change along a route, so a name is a weak key. The grade is not: the value on one
    post's forward arm is the value on the next post's back arm. Each chain follows that, preferring the same
    written name when two lines happen to share a grade.
    """
    order = sorted(posts, key=lambda p: p.chainage)
    taken: set[int] = set()
    chains: list[list[GradePost]] = []
    for i, start in enumerate(order):
        if id(start) in taken:
            continue
        taken.add(id(start))
        chain = [start]
        cur = start
        incoming: GradeValue | None = None
        j = i
        while True:
            options = []
            for k in range(j + 1, len(order)):
                q = order[k]
                gap = q.chainage - cur.chainage
                if gap > reach:
                    break
                if id(q) in taken or gap <= 0:
                    continue
                for v in (cur.a, cur.b):
                    if v is None or v is incoming:
                        continue
                    for w in (q.a, q.b):
                        if _same(v, w):
                            options.append((_levels_contradict(cur, q, v), q.line != cur.line, gap, k, v, w))
            if not options:
                break
            options.sort(key=lambda o: o[:4])
            _, _, _, k, v, w = options[0]
            q = order[k]
            cur.after = v
            cur.before = incoming if incoming is not None else (cur.b if v is cur.a else cur.a)
            q.before = w
            incoming = w
            taken.add(id(q))
            chain.append(q)
            cur, j = q, k
        if len(chain) > 1:
            last = chain[-1]
            last.after = last.b if incoming is last.a else last.a
        chains.append(chain)
    return chains


def _series(posts: list[GradePost]) -> dict[tuple[str, str], list[GradePost]]:
    """Chains of one kind, joined end to end under the name most of their posts carry."""
    out: dict[tuple[str, str], list[GradePost]] = {}
    for kind in {p.kind for p in posts}:
        chains = _stitch([p for p in posts if p.kind == kind])
        single = [c[0] for c in chains if len(c) == 1]
        long_chains = [c for c in chains if len(c) > 1]
        for p in single:
            if p.before is None and p.after is None:
                p.before, p.after = p.a, p.b
        named: dict[str, list[list[GradePost]]] = defaultdict(list)
        for c in long_chains:
            names = [p.line for p in c if p.line]
            name = max(set(names), key=names.count) if names else ""
            named[name].append(c)
        for name, group in named.items():
            group.sort(key=lambda c: c[0].chainage)
            tracks: list[list[GradePost]] = []
            for c in group:
                home = next((t for t in tracks if t[-1].chainage <= c[0].chainage), None)
                if home is None:
                    tracks.append(list(c))
                else:
                    home.extend(c)
            for n, t in enumerate(tracks):
                out[(kind, name if n == 0 else f"{name} ({n + 1})".strip())] = t
        for p in single:
            key = (kind, p.line)
            if key in out and not any(q.chainage == p.chainage for q in out[key]):
                out[key].append(p)
                out[key].sort(key=lambda q: q.chainage)
            else:
                out.setdefault(key, [p])
    return out


def _segments(seq: list[GradePost], tol_mm: float = 0.02) -> list[GradeSegment]:
    out = []
    for p, q in zip(seq, seq[1:], strict=False):
        checks: list[str] = []
        value = p.after or q.before
        if p.after and q.before and not _same(p.after, q.before):
            checks.append(f"POSTS_DISAGREE:{p.after.text}|{q.before.text}")
        n, direction = None, None
        length = q.chainage - p.chainage
        if p.level is not None and q.level is not None and length > 0:
            drop = q.level - p.level
            direction = "LEVEL" if abs(drop) < 1e-4 else ("RISE" if drop > 0 else "FALL")
            n = length / abs(drop) if abs(drop) >= 1e-4 else None
            if value is not None:
                if value.direction != direction:
                    checks.append(f"DIRECTION_DIFFERS:{value.direction}|{direction}")
                elif value.n and n and abs(length / value.n - abs(drop)) > tol_mm + 0.02 * abs(drop):
                    checks.append(f"LEVELS_DIFFER:{abs(drop):.3f}|{length / value.n:.3f}")
        if p.after and q.before and not _same(p.after, q.before) and n and direction:
            # two posts disagree: the written levels are independent evidence, if they clearly back one of them
            backed = [v for v in (p.after, q.before) if v.n and v.direction == direction and abs(v.n - n) <= 0.02 * n]
            if len(backed) == 1:
                value = backed[0]
                checks = [c for c in checks if not c.startswith(("POSTS_DISAGREE", "LEVELS_DIFFER", "DIRECTION_DIFFERS"))]
                checks.append(f"RESOLVED_BY_LEVELS:{value.text}")
        out.append(
            GradeSegment(
                p.kind,
                p.line,
                p.chainage,
                q.chainage,
                p.level,
                q.level,
                value,
                q.before,
                n,
                direction,
                checks,
                p.handles + q.handles,
            )
        )
    return out


def _aligned(r: TextLine, head: TextLine, tolerance: float) -> bool:
    """Does a row stand in a heading's column: its left edge, its middle or its right edge in line with the heading's?"""
    a = math.radians(head.rotation)
    ux, uy = math.cos(a), math.sin(a)
    width = (head.x1 - head.x0) * ux + (head.y1 - head.y0) * uy
    u0 = (r.x0 - head.x0) * ux + (r.y0 - head.y0) * uy
    u1 = (r.x1 - head.x0) * ux + (r.y1 - head.y0) * uy
    return min(abs(u0), abs((u0 + u1) / 2 - width / 2), abs(u1 - width)) <= tolerance


def _below(r: TextLine, head: TextLine) -> float:
    """How far under a heading a row stands, along the heading's own up direction."""
    a = math.radians(head.rotation)
    return (r.x0 - head.x0) * math.sin(a) - (r.y0 - head.y0) * math.cos(a)


def _belongs_to_another(r: TextLine, s: TextLine, others: list[TextLine], reach: float) -> bool:
    """A row belongs to the nearest heading above it in whose column it stands. Boxes can stand side by side, with their rows
    interleaved, or one above the other; the first row of a kind found going down would otherwise be taken from the wrong
    box. A row that stands in no heading's column is left to the heading it was found near."""
    h = s.height
    mine = _aligned(r, s, 2 * h)
    best_other = None
    for o in others:
        d = _below(r, o)
        if -0.5 * h <= d <= reach and _aligned(r, o, 2 * h) and (best_other is None or d < best_other):
            best_other = d
    if best_other is None:
        return False
    return not mine or best_other < _below(r, s)


def read_curves(model: DrawingModel, lines: list[TextLine], source: dict, profile) -> tuple[list[Curve], list[CurvePoint]]:
    seed = re.compile(source["seed"], re.I)
    point = re.compile(source["point"], re.I)
    fields = {k: re.compile(v, re.I) for k, v in source["fields"].items()}
    rows = _Rows(lines)
    headings = [x for x in lines if seed.search(x.text)]
    curves: list[Curve] = []
    for s in lines:
        m = seed.search(s.text)
        if not m:
            continue
        h = s.height
        # headings of other boxes near enough to share rows with this one (a copy standing on this heading is the same box)
        others = [
            x
            for x in headings
            if x.id != s.id
            and h < math.hypot(x.mid[0] - s.mid[0], x.mid[1] - s.mid[1]) < 60 * h
            and _angle_gap(x.rotation, s.rotation) < 2
        ]
        got: dict[str, str] = {}
        used = [s]
        a = math.radians(s.rotation)
        ux, uy = math.cos(a), math.sin(a)
        stack = sorted(
            (r for r in rows.near(*s.mid, 26 * h) if _angle_gap(r.rotation, s.rotation) < 2 and r.id != s.id),
            key=lambda r: -(-(r.x0 - s.x0) * uy + (r.y0 - s.y0) * ux),
        )
        for r in stack:
            v = -(r.x0 - s.x0) * uy + (r.y0 - s.y0) * ux
            if v > 0.5 * h or -v > 20 * h:
                continue
            if others and _belongs_to_another(r, s, others, 20 * h):
                continue
            # rows in a box are split like every other label; numbers can sit further along the row
            text = r.text
            for name, pat in fields.items():
                if name not in got:
                    fm = pat.search(text)
                    if fm:
                        got[name] = fm.group("v").strip()
                        used.append(r)
        kind = "PRO" if model.layers[model.texts[s.recs[0]].layer].color == 1 else "EXG"
        curves.append(Curve(m.group("no") or m.group("no2"), kind, got, s.mid[0], s.mid[1], handles=_handles(model, used)))
    points: list[CurvePoint] = []
    for r in lines:
        pm = point.search(r.text)
        if not pm:
            continue
        found = read_chainages(r.text, profile)
        if not found:
            continue
        name = f"{pm.group('name').upper()}{pm.group('n')}"
        layer_red = model.layers[model.texts[r.recs[0]].layer].color == 1
        kind = (pm.group("kind") or ("PRO" if layer_red else "EXG")).upper()
        side = (pm.group("side") or "").upper()
        lm = re.search(r"\bFOR\s+(UP|DN)\b", r.text, re.I)
        if lm:
            side = lm.group(1).upper()
        points.append(CurvePoint(kind, side, name, found[0].value, r.mid[0], r.mid[1], _handles(model, [r])))
    return curves, points


def parse_curve_rows(rows: list[str], source: dict) -> dict[str, str]:
    """The fields written in a curve box's rows, read with the patterns the engine itself uses."""
    patterns = {k: re.compile(v, re.I) for k, v in source["fields"].items()}
    got: dict[str, str] = {}
    for text in rows:
        for name, pat in patterns.items():
            if name not in got:
                fm = pat.search(text)
                if fm:
                    got[name] = fm.group("v").strip()
    return got


def curve_numbers(rows: list[str], source: dict) -> set[str]:
    """Curve numbers named by a box heading in these rows."""
    seed = re.compile(source["seed"], re.I)
    found = (seed.search(r) for r in rows)
    return {m.group("no") or m.group("no2") for m in found if m}


def _attach_points(curves: list[Curve], points: list[CurvePoint]) -> None:
    """A box's total length must equal the span of its written start and end points."""
    by_kind: dict[str, list[CurvePoint]] = defaultdict(list)
    for p in points:
        by_kind[p.kind].append(p)
    for items in by_kind.values():
        items.sort(key=lambda p: p.chainage)
    for c in curves:
        total = _number(c.fields.get("tcl")) or _number(c.fields.get("cl"))
        if not total:
            continue
        pool = by_kind.get(c.kind, [])
        best = None
        for p in pool:
            if p.name not in ("TTC1", "TP1"):
                continue
            end_name = "TTC2" if p.name == "TTC1" else "TP2"
            for q in pool:
                if q.name == end_name and 0 < q.chainage - p.chainage < total * 1.05:
                    miss = abs(q.chainage - p.chainage - total)
                    dist = math.hypot(p.x - c.x, p.y - c.y)
                    if miss <= 1.0 and (best is None or (dist, miss) < best[0]):
                        best = ((dist, miss), p, q)
        if best:
            _, p, q = best
            c.start, c.end = p.chainage, q.chainage
            c.points = [
                x for x in pool if p.chainage <= x.chainage <= q.chainage and (not p.side or x.side == p.side or not x.side)
            ]
            c.checks.append(f"LENGTH_AGREES:{best[0][1]:.3f}")
        else:
            c.checks.append("NO_MATCHING_POINTS")


def _number(s: str | None) -> float | None:
    try:
        return float(s) if s else None
    except ValueError:
        return None


def read_engineering(model: DrawingModel, lines: list[TextLine], profile, index=None) -> EngData:
    src = profile.source
    posts = _dedupe(read_posts(model, lines, src["grade_post"], profile, index)) if src.get("grade_post") else []
    groups = _series(posts)
    segments = {key: _segments(seq) for key, seq in groups.items()}
    curves, points = read_curves(model, lines, src["curve"], profile) if src.get("curve") else ([], [])
    _attach_points(curves, points)
    seg = [s for v in segments.values() for s in v]
    stats = {
        "posts": len(posts),
        "posts_complete": sum(1 for p in posts if p.a and p.b and p.level is not None),
        "posts_traced": sum(1 for p in posts if p.method == "TRACED_ARMS"),
        "segments": len(seg),
        "segments_posts_agree": sum(1 for s in seg if not any(c.startswith("POSTS_DISAGREE") for c in s.checks)),
        "segments_resolved_by_levels": sum(1 for s in seg if any(c.startswith("RESOLVED_BY_LEVELS") for c in s.checks)),
        "segments_levels_agree": sum(
            1
            for s in seg
            if s.measured_direction and s.value and not any(c.startswith(("LEVELS", "DIRECTION")) for c in s.checks)
        ),
        "segments_with_levels": sum(1 for s in seg if s.measured_direction and s.value),
        "curves": len(curves),
        "curves_matched": sum(1 for c in curves if c.start is not None),
        "curve_points": len(points),
        "lines": {f"{k[0]} {k[1]}".strip(): len(v) for k, v in groups.items()},
    }
    return EngData(posts, segments, curves, points, stats)


def read_stations(lines: list[TextLine], pattern: str | None, bridges) -> list[tuple[str, float]]:
    """Named stations with a chainage borrowed from the nearest located bridge: only their order matters."""
    if not pattern:
        return []
    rx = re.compile(pattern, re.I)
    known = [(b.anchor, b.chainage) for b in bridges if b.anchor and b.chainage is not None and b.chainage >= 1000]
    if not known:
        return []
    anchors = np.array([k[0] for k in known])
    best: dict[str, tuple[float, float]] = {}
    for ln in lines:
        m = rx.search(ln.text.upper())
        if not m or ln.height < 2:
            continue
        name = re.sub(r"\s+", " ", re.sub(r"^.*\b(?:OF|AT|TO|FROM)\s+", "", m.group("name"))).strip(" .-")
        if len(name) < 4 or re.search(r"\b(EXG|PRO|NEW|BUILDING|YARD|PLATFORM)\b", name):
            continue
        d = np.hypot(anchors[:, 0] - ln.mid[0], anchors[:, 1] - ln.mid[1])
        i = int(d.argmin())
        if name not in best or d[i] < best[name][1]:
            best[name] = (known[i][1], float(d[i]))
    return sorted(((n, v[0]) for n, v in best.items() if v[1] < 3000), key=lambda s: s[1])
