"""Track geometry and leader tracing, found from connectivity rather than layer names.

An alignment is whatever long, smooth, connected linework the labels point at. Leader tips vote for it,
so a long land boundary or a road does not qualify merely for being long.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import shapely

from .dxfstream import ENTITY_KINDS, DrawingModel
from .textlines import TextLine

LINEAR = tuple(ENTITY_KINDS.index(k) for k in ("LINE", "LWPOLYLINE", "POLYLINE", "ARC", "SPLINE", "ELLIPSE"))
LEADERISH = tuple(ENTITY_KINDS.index(k) for k in ("LINE", "LWPOLYLINE", "POLYLINE", "LEADER"))


@dataclass
class Chain:
    id: int
    layer: int
    prims: np.ndarray
    length: float
    turn_ratio: float
    votes: int = 0
    bbox: tuple[float, float, float, float] = (0, 0, 0, 0)


class LineIndex:
    """Spatial index over visible linework. A long polyline is one row, tested on its true shape."""

    def __init__(self, model: DrawingModel, kinds: tuple[int, ...], max_vertices: int | None = None):
        self.model = model
        visible = model.layer_visible()
        layer = np.minimum(model.layer, len(visible) - 1)
        counts = np.diff(model.start)
        keep = np.isin(model.kind, kinds) & visible[layer] & (counts >= 2)
        if max_vertices:
            keep &= counts <= max_vertices
        self.ids = np.nonzero(keep)[0]
        c = counts[self.ids]
        if len(self.ids):
            take = _ranges(model.start[self.ids], c)
            self.geoms = shapely.linestrings(model.xy[take], indices=np.repeat(np.arange(len(self.ids)), c))
        else:
            self.geoms = np.zeros(0, dtype=object)
        self.tree = shapely.STRtree(self.geoms)
        self.row_of = {int(p): i for i, p in enumerate(self.ids)}


def _ranges(starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    if len(counts) == 0:
        return np.zeros(0, dtype=np.int64)
    ends = np.cumsum(counts)
    out = np.ones(ends[-1], dtype=np.int64)
    out[0] = starts[0]
    out[ends[:-1]] = starts[1:] - (starts[:-1] + counts[:-1] - 1)
    return np.cumsum(out)


def prim_lengths(model: DrawingModel) -> np.ndarray:
    d = np.diff(model.xy, axis=0)
    seg = np.hypot(d[:, 0], d[:, 1])
    if len(model.start) > 2:
        seg[model.start[1:-1] - 1] = 0.0
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    return cum[model.start[1:] - 1] - cum[model.start[:-1]]


def find_chains(model: DrawingModel, min_length: float, snap: float) -> list[Chain]:
    """Connected linework per layer, longest first, with a measure of how sharply it turns."""
    visible = model.layer_visible()
    layer = np.minimum(model.layer, len(visible) - 1)
    counts = np.diff(model.start)
    keep = np.isin(model.kind, LINEAR) & visible[layer] & (counts >= 2)
    ids = np.nonzero(keep)[0]
    if len(ids) == 0:
        return []
    a = np.round(model.xy[model.start[ids]] / snap).astype(np.int64)
    b = np.round(model.xy[model.start[ids + 1] - 1] / snap).astype(np.int64)
    key = layer[ids].astype(np.int64)
    pa = (a[:, 0] * 73856093) ^ (a[:, 1] * 19349663) ^ (key * 83492791)
    pb = (b[:, 0] * 73856093) ^ (b[:, 1] * 19349663) ^ (key * 83492791)
    # vectorised union-find: label propagation over the endpoint hashes
    points = np.concatenate([pa, pb])
    _, inverse = np.unique(points, return_inverse=True)
    node_a, node_b = inverse[: len(ids)], inverse[len(ids) :]
    parent = np.arange(inverse.max() + 1)
    for _ in range(64):
        low = np.minimum(parent[node_a], parent[node_b])
        np.minimum.at(parent, node_a, low)
        np.minimum.at(parent, node_b, low)
        new = parent[parent]
        if np.array_equal(new, parent):
            break
        parent = new
    comp = parent[node_a]
    lengths = prim_lengths(model)[ids]
    totals = np.bincount(comp, weights=lengths, minlength=len(parent))
    big = np.nonzero((totals >= min_length) & (totals > 0))[0]
    order = np.argsort(comp, kind="stable")
    sorted_comp = comp[order]
    chains: list[Chain] = []
    for c in big:
        lo, hi = np.searchsorted(sorted_comp, [c, c + 1])
        members = ids[order[lo:hi]]
        chains.append(_summarize(model, len(chains), members, float(totals[c])))
    chains.sort(key=lambda ch: -ch.length)
    return chains


def _summarize(model: DrawingModel, cid: int, members: np.ndarray, length: float) -> Chain:
    ends: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
    turns_num = 0.0
    turns_den = 0.0
    xmin = ymin = math.inf
    xmax = ymax = -math.inf
    for i in members[:20000]:
        p = model.points(int(i))
        if len(p) < 2:
            continue
        d0 = p[1] - p[0]
        d1 = p[-1] - p[-2]
        ends[(round(p[0, 0], 1), round(p[0, 1], 1))].append(tuple(d0))
        ends[(round(p[-1, 0], 1), round(p[-1, 1], 1))].append(tuple(-d1))
        xmin, ymin = min(xmin, p[:, 0].min()), min(ymin, p[:, 1].min())
        xmax, ymax = max(xmax, p[:, 0].max()), max(ymax, p[:, 1].max())
        if len(p) > 2:
            d = np.diff(p, axis=0)
            ang = np.abs(np.angle(np.exp(1j * np.diff(np.arctan2(d[:, 1], d[:, 0])))))
            turns_den += len(ang)
            turns_num += float((ang > math.radians(20)).sum())
    for dirs in ends.values():
        if len(dirs) == 2:
            # both directions point away from the joint, so a straight run has them opposite
            between = abs(
                (math.atan2(dirs[0][1], dirs[0][0]) - math.atan2(dirs[1][1], dirs[1][0]) + math.pi) % (2 * math.pi) - math.pi
            )
            turns_den += 1
            if math.pi - between > math.radians(20):
                turns_num += 1
    return Chain(
        cid,
        int(model.layer[members[0]]),
        members,
        length,
        turns_num / max(1.0, turns_den),
        bbox=(xmin, ymin, xmax, ymax),
    )


@dataclass
class Tip:
    x: float
    y: float
    prims: list[int]
    path_length: float
    gap: float  # distance from tip to the alignment
    method: str  # CONNECTED | RAY


class Network:
    """The selected alignments: nearest point, local direction, and a walk along the track."""

    def __init__(self, model: DrawingModel, chains: list[Chain], snap: float):
        self.model = model
        self.chains = chains
        self.snap = snap
        prims = np.concatenate([c.prims for c in chains]) if chains else np.zeros(0, dtype=np.int64)
        counts = np.diff(model.start)[prims]
        take = _ranges(model.start[prims], counts) if len(prims) else np.zeros(0, dtype=np.int64)
        self.prims = prims
        self.chain_of = np.concatenate([np.full(len(c.prims), c.id) for c in chains]) if chains else np.zeros(0, dtype=np.int64)
        if len(prims):
            self.geoms = shapely.linestrings(model.xy[take], indices=np.repeat(np.arange(len(prims)), counts))
        else:
            self.geoms = np.zeros(0, dtype=object)
        self.tree = shapely.STRtree(self.geoms)
        self._ends: dict[tuple[int, int], list[int]] = defaultdict(list)
        for row, p in enumerate(prims):
            pts = model.points(int(p))
            self._ends[self._key(pts[0])].append(row)
            self._ends[self._key(pts[-1])].append(row)

    def _key(self, p) -> tuple[int, int]:
        return (round(float(p[0]) / self.snap), round(float(p[1]) / self.snap))

    def voted_rows(self) -> np.ndarray:
        """Rows of chains that labels actually point at; all of them if none has been voted for."""
        voted = [c.id for c in self.chains if c.votes > 0]
        if not voted:
            return np.arange(len(self.prims))
        return np.nonzero(np.isin(self.chain_of, voted))[0]

    def nearest(self, x: float, y: float) -> tuple[float, float, float, int] | None:
        """(distance, foot x, foot y, row)."""
        if len(self.prims) == 0:
            return None
        pt = shapely.Point(x, y)
        row = int(self.tree.nearest(pt))
        g = self.geoms[row]
        s = shapely.line_locate_point(g, pt)
        foot = shapely.line_interpolate_point(g, s)
        fx, fy = shapely.get_x(foot), shapely.get_y(foot)
        return (math.hypot(fx - x, fy - y), float(fx), float(fy), row)

    def tangent(self, row: int, x: float, y: float) -> tuple[float, float]:
        g = self.geoms[row]
        L = float(shapely.length(g))
        s = float(shapely.line_locate_point(g, shapely.Point(x, y)))
        d = max(min(L * 0.01, 1.0), 1e-3)
        p = shapely.get_coordinates(shapely.line_interpolate_point(g, [max(0.0, s - d), min(L, s + d)]))
        v = p[1] - p[0]
        n = float(np.hypot(*v)) or 1.0
        return float(v[0] / n), float(v[1] / n)

    def walk(self, x: float, y: float, half: float) -> np.ndarray:
        """The track around a point: straight-through continuation both ways, up to `half` each way."""
        hit = self.nearest(x, y)
        if hit is None:
            return np.zeros((0, 2))
        _, fx, fy, row = hit
        g = self.geoms[row]
        coords = shapely.get_coordinates(g)
        s = float(shapely.line_locate_point(g, shapely.Point(fx, fy)))
        L = float(shapely.length(g))
        back = self._extend(row, coords[::-1], L - s, half)
        ahead = self._extend(row, coords, s, half)
        here = np.array([[fx, fy]])
        return np.concatenate([back[::-1], here, ahead])

    def _extend(self, row: int, coords: np.ndarray, skip: float, need: float) -> np.ndarray:
        out: list[np.ndarray] = []
        cur, used = coords, skip
        seen = {row}
        remaining = need
        while remaining > 0:
            d = np.hypot(*np.diff(cur, axis=0).T)
            cum = np.concatenate([[0.0], np.cumsum(d)])
            mask = (cum > used) & (cum < used + remaining)
            pts = cur[mask]
            if len(pts):
                out.append(pts)
            if cum[-1] >= used + remaining:
                t = used + remaining
                k = int(np.searchsorted(cum, t)) - 1
                k = max(0, min(k, len(d) - 1))
                f = (t - cum[k]) / (d[k] or 1.0)
                out.append((cur[k] + (cur[k + 1] - cur[k]) * f)[None, :])
                break
            remaining -= cum[-1] - used
            nxt = self._continue(cur[-1], cur[-1] - cur[-2], seen)
            if nxt is None:
                out.append(cur[-1:])
                break
            row, cur = nxt
            seen.add(row)
            used = 0.0
        return np.concatenate(out) if out else np.zeros((0, 2))

    def _continue(self, end, direction, seen: set[int]):
        best = None
        best_cos = -2.0
        n = float(np.hypot(*direction)) or 1.0
        u = direction / n
        for row in self._ends.get(self._key(end), []):
            if row in seen:
                continue
            c = shapely.get_coordinates(self.geoms[row])
            if self._key(c[0]) != self._key(end):
                c = c[::-1]
            v = c[1] - c[0]
            cos = float(u @ (v / (np.hypot(*v) or 1.0)))
            if cos > best_cos:
                best_cos, best = cos, (row, c)
        return best if best_cos > 0.5 else None


@dataclass
class LeaderTracer:
    """From a label, along connected linework, to the alignment."""

    model: DrawingModel
    index: LineIndex
    network: Network | None
    snap_h: float
    max_prims: int
    tip_h: float
    ray_h: float
    max_path_h: float = 150.0
    excluded: set[int] = field(default_factory=set)

    def seeds(self, line: TextLine, pad: float) -> list[int]:
        c = np.array(line.corners())
        box = shapely.buffer(shapely.Polygon(c), pad, join_style="mitre")
        rows = self.index.tree.query(box, predicate="intersects")
        out = []
        for row in rows:
            p = int(self.index.ids[row])
            if p not in self.excluded:
                out.append(int(row))
        mid = shapely.Point(*line.mid)
        return sorted(out, key=lambda q: shapely.distance(self.index.geoms[q], mid))

    def neighbours(self, row: int, tol: float) -> list[tuple[int, np.ndarray]]:
        """Rows whose linework is joined to this one at an end of either; returns the join point."""
        g = self.index.geoms[row]
        coords = shapely.get_coordinates(g)
        ends = coords[[0, -1]]
        found: dict[int, np.ndarray] = {}
        for end in ends:
            for other in self.index.tree.query(shapely.Point(*end).buffer(tol), predicate="intersects"):
                if int(other) != row:
                    found.setdefault(int(other), end)
        for other in self.index.tree.query(shapely.buffer(g, tol), predicate="intersects"):
            other = int(other)
            if other == row or other in found:
                continue
            oc = shapely.get_coordinates(self.index.geoms[other])
            for end in oc[[0, -1]]:
                if shapely.distance(g, shapely.Point(*end)) <= tol:
                    found[other] = end
                    break
        return [(k, v) for k, v in found.items() if int(self.index.ids[k]) not in self.excluded]

    def trace(self, line: TextLine) -> Tip | None:
        """Best path from any linework at the label to the track. Closest seed wins a tie."""
        h = line.height
        tol = self.snap_h * h
        best: tuple[float, Tip] | None = None
        seeds = self.seeds(line, 3.0 * h)
        for rank, seed in enumerate(seeds[:6]):
            tip = self._walk(seed, h, tol)
            if tip is None:
                continue
            seed_dist = float(shapely.distance(self.index.geoms[seed], shapely.Point(*line.mid)))
            score = tip.gap + (0.0 if tip.method == "CONNECTED" else 50 * h) + seed_dist * 0.01 + rank * 1e-3
            if best is None or score < best[0]:
                best = (score, tip)
        return best[1] if best else None

    def _walk(self, seed: int, h: float, tol: float) -> Tip | None:
        queue = [(seed, 0.0, (seed,))]
        seen = {seed}
        best: Tip | None = None
        count = 0
        while queue and count < self.max_prims:
            row, dist, path = queue.pop(0)
            count += 1
            coords = shapely.get_coordinates(self.index.geoms[row])
            seg = float(shapely.length(self.index.geoms[row]))
            if dist + seg > self.max_path_h * h:
                continue  # that far along is other linework, not this label's leader
            for pt, prev in ((coords[0], coords[1]), (coords[-1], coords[-2])):
                hit = self.network.nearest(float(pt[0]), float(pt[1])) if self.network else None
                if hit is None:
                    continue
                gap = hit[0]
                if gap <= self.tip_h * h:
                    cand = Tip(float(pt[0]), float(pt[1]), [int(self.index.ids[r]) for r in path], dist + seg, gap, "CONNECTED")
                    if best is None or (best.method != "CONNECTED") or gap < best.gap:
                        best = cand
                elif best is None and len(coords) == 2 and seg > 2 * h:
                    ray = self._ray(pt, prev, h)
                    if ray is not None:
                        best = Tip(ray[0], ray[1], [int(self.index.ids[r]) for r in path], dist + seg, ray[2], "RAY")
            if best is not None and best.method == "CONNECTED":
                return best
            for other, _ in self.neighbours(row, tol):
                if other not in seen and float(shapely.length(self.index.geoms[other])) > 0.1 * h:
                    seen.add(other)
                    queue.append((other, dist + seg, (*path, other)))
        return best

    def _ray(self, end, prev, h: float) -> tuple[float, float, float] | None:
        """Leaders that stop short of the track: extend the last leg to it."""
        d = end - prev
        n = float(np.hypot(*d)) or 1.0
        u = d / n
        far = end + u * self.ray_h * h
        ray = shapely.LineString([end, far])
        hits = self.network.tree.query(ray, predicate="intersects")
        best = None
        for r in hits:
            ip = shapely.intersection(ray, self.network.geoms[int(r)])
            if ip.is_empty:
                continue
            c = shapely.get_coordinates(ip)[0]
            dist = float(np.hypot(*(c - end)))
            if best is None or dist < best[2]:
                best = (float(c[0]), float(c[1]), dist)
        return best
