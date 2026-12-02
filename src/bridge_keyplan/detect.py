"""Label rows -> located, grouped, de-duplicated bridge records.

Order matters. Rows are read first, leaders then give each row a position, and only then can labels be
told apart, because labels in a fan sit one line pitch apart and spacing alone cannot separate them.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import shapely

from .dxfstream import DrawingModel
from .network import LEADERISH, Chain, LeaderTracer, LineIndex, Network, Tip, find_chains
from .profile import Profile
from .records import Bridge, Evidence
from .semantics import Chainage, describe, read_row
from .textlines import TextLine, build_text_lines

MAX_TURN_RATIO = 0.15
WEIGHTS = {
    "ID_LABEL": 0.45,
    "CHAINAGE": 0.25,
    "DESCRIPTION": 0.2,
    "LEADER": 0.35,
    "RAY_LEADER": 0.15,
    "ON_ALIGNMENT": 0.15,
    "SECOND_VIEW": 0.1,
    "CHAINAGE_AGREES": 0.25,
    "KEYWORD": 0.2,
}


@dataclass
class Hit:
    row: TextLine
    bridge_id: str | None
    raw_id: str | None
    kind: str | None
    chainages: list[Chainage]
    tip: Tip | None = None
    foot: tuple[float, float] | None = None
    chain: int = -1
    rows: list[TextLine] = field(default_factory=list)


@dataclass
class Analysis:
    lines: list[TextLine]
    chains: list[Chain]
    network: Network
    tracer: LeaderTracer
    bridges: list[Bridge]
    scale: dict
    conventions: list[dict]
    summary: dict


def label_extent(lines: list[TextLine]) -> float:
    """Span of the labelled area; stray text far off the sheet does not count."""
    if not lines:
        return 0.0
    xy = np.array([ln.mid for ln in lines])
    lo, hi = np.percentile(xy, [1, 99], axis=0)
    return float(np.hypot(*(hi - lo)))


def pick_alignments(model: DrawingModel, lines: list[TextLine], profile: Profile) -> tuple[list[Chain], Network]:
    t = profile.tuning
    span = label_extent(lines)
    h = float(np.median([ln.height for ln in lines])) if lines else 0.0
    # a straight leader can be long and perfectly smooth, so the floor is also set by the text size:
    # leaders run tens of text heights, tracks run hundreds
    floor = max(span * t.chain_min_share, t.chain_min_h * h)
    chains = find_chains(model, floor * 0.25, t.chain_snap)
    smooth = [c for c in chains if c.turn_ratio <= MAX_TURN_RATIO]
    if smooth:
        cutoff = min(floor, max(c.length for c in smooth) * 0.25)
        smooth = [c for c in smooth if c.length >= cutoff]
    for i, c in enumerate(smooth):
        c.id = i
    return smooth, Network(model, smooth, t.chain_snap)


def collect_hits(lines: list[TextLine], profile: Profile) -> list[Hit]:
    hits = []
    for ln in lines:
        f = read_row(ln.text, profile)
        if f.ids:
            specific = [k for k in f.kinds if k != "BRIDGE"]
            for key, raw in zip(f.ids, f.raw_ids, strict=False):
                hits.append(Hit(ln, key, raw, specific[0] if specific else "BRIDGE", f.chainages))
        else:
            # a structure with no number still counts, but only if the row says where it is
            standalone = [k for k in f.kinds if k in profile.standalone]
            if standalone and f.chainages:
                specific = [k for k in standalone if k != "BRIDGE"]
                hits.append(Hit(ln, None, None, specific[0] if specific else standalone[0], f.chainages))
    return hits


class _Rows:
    """Rows near a row: parallel neighbours and pieces further along the same baseline."""

    def __init__(self, lines: list[TextLine]):
        self.lines = lines
        self.mids = shapely.points(np.array([ln.mid for ln in lines]).reshape(-1, 2))
        self.tree = shapely.STRtree(self.mids)

    def around(self, ln: TextLine, radius: float) -> list[TextLine]:
        hits = self.tree.query(shapely.Point(*ln.mid).buffer(radius))
        return [self.lines[int(i)] for i in hits]


def gather_label(hit: Hit, rows: _Rows, tracer: LeaderTracer, trace_cache: dict, hit_rows: dict[int, str]) -> list[TextLine]:
    """Rows of one label. A neighbour row belongs here unless its leader goes somewhere else."""
    ln = hit.row
    h = ln.height
    r = math.radians(ln.rotation)
    ux, uy = math.cos(r), math.sin(r)
    u0 = ln.x0 * ux + ln.y0 * uy
    u1 = ln.x1 * ux + ln.y1 * uy
    v0 = -ln.x0 * uy + ln.y0 * ux
    picked = [ln]
    for other in rows.around(ln, ln.length + 60 * h):
        if other.id == ln.id or abs(other.height - h) > 0.5 * h:
            continue
        dr = abs((other.rotation - ln.rotation + 180) % 360 - 180)
        if dr > 1.0:
            continue
        ou0 = other.x0 * ux + other.y0 * uy
        ou1 = other.x1 * ux + other.y1 * uy
        ov = -other.x0 * uy + other.y0 * ux
        dv = abs(ov - v0)
        gap = max(ou0 - u1, u0 - ou1)
        collinear = dv <= 0.5 * h and gap <= 60 * h
        stacked = dv <= 5.5 * h and gap <= 2 * h
        if not (collinear or stacked):
            continue
        if other.id in hit_rows:
            continue  # a row that names a structure is its own label, even when the number repeats
        tip = trace_cache.setdefault(other.id, tracer.trace(other))
        if tip is not None and hit.tip is not None:
            if math.hypot(tip.x - hit.tip.x, tip.y - hit.tip.y) > 2 * h and not set(tip.prims) & set(hit.tip.prims):
                continue
        elif tip is not None or dv > 3.5 * h:
            continue
        picked.append(other)
    picked[1:] = sorted(picked[1:], key=lambda a: -(-a.x0 * uy + a.y0 * ux))
    return picked


def resolve_hits(hits, model, lines, network, tracer, profile):
    rows = _Rows(lines)
    cache: dict[int, Tip | None] = {}
    hit_rows = {}
    for hit in hits:
        hit_rows.setdefault(hit.row.id, hit.bridge_id if hit.bridge_id else f"#{hit.row.id}")
    for hit in hits:
        hit.tip = cache.setdefault(hit.row.id, tracer.trace(hit.row))
        if hit.tip is not None:
            near = network.nearest(hit.tip.x, hit.tip.y)
            if near:
                hit.foot = (near[1], near[2])
                hit.chain = int(network.chain_of[near[3]])
    for hit in hits:
        hit.rows = gather_label(hit, rows, tracer, cache, hit_rows)
        if not hit.chainages:
            for r in hit.rows:
                facts = read_row(r.text, profile)
                if facts.chainages:
                    hit.chainages = facts.chainages
                    break


def _primary_chainage(chainages: list[Chainage]) -> Chainage | None:
    return next((c for c in chainages if not c.proposed), chainages[0] if chainages else None)


def _proposed_chainage(chainages: list[Chainage]) -> Chainage | None:
    return next((c for c in chainages if c.proposed), None)


def group_hits(hits: list[Hit], profile: Profile) -> tuple[list[list[Hit]], list[dict]]:
    """One physical structure per group; every decision is logged."""
    t = profile.tuning
    audit: list[dict] = []
    groups: list[list[Hit]] = []

    def chainage_of(g: list[Hit]) -> list[float]:
        return [p.value for h in g if (p := _primary_chainage(h.chainages)) is not None]

    def near(a: Hit, g: list[Hit]) -> bool:
        for b in g:
            pa, pb = a.foot or a.row.mid, b.foot or b.row.mid
            if math.hypot(pa[0] - pb[0], pa[1] - pb[1]) <= t.identity_merge_h * a.row.height:
                return True
        return False

    by_id: dict[str, list[Hit]] = defaultdict(list)
    no_id: list[Hit] = []
    for h in hits:
        (by_id[h.bridge_id] if h.bridge_id else no_id).append(h)

    for key in sorted(by_id, key=lambda s: (int(re.match(r"\d*", s).group() or 0), s)):
        local: list[list[Hit]] = []
        for h in sorted(by_id[key], key=lambda x: -x.row.height):
            placed = False
            c = _primary_chainage(h.chainages)
            for g in local:
                known = chainage_of(g)
                agrees = c is not None and any(abs(c.value - k) <= t.chainage_tol * 5 for k in known)
                truncated = c is not None and known and (c.value < 1000) != (min(known) < 1000)
                if agrees or (near(h, g) and (c is None or not known or truncated)):
                    g.append(h)
                    placed = True
                    break
                if near(h, g):
                    audit.append(
                        {
                            "decision": "KEPT_APART",
                            "id": key,
                            "reason": "same place, conflicting chainage",
                            "row": h.row.text[:80],
                        }
                    )
            if not placed:
                local.append([h])
        # the same number with nothing to tell the mentions apart is one structure; only a second
        # stated chainage is evidence of a second one
        dated = [g for g in local if chainage_of(g)]
        if len(local) > 1 and len(dated) <= 1:
            audit.append({"decision": "MERGED_NO_CONFLICT", "id": key, "count": len(local)})
            local = [[h for g in sorted(local, key=lambda g: not chainage_of(g)) for h in g]]
        if len(local) > 1:
            audit.append({"decision": "SAME_ID_DISTINCT", "id": key, "count": len(local)})
        groups.extend(local)

    # a row with a structure word and no number joins a numbered group at the same place
    for h in sorted(no_id, key=lambda x: x.row.id):
        target = None
        for g in groups:
            if near(h, g):
                target = g
                break
        if target is not None:
            target.append(h)
            audit.append({"decision": "KEYWORD_ROW_MERGED", "id": target[0].bridge_id, "row": h.row.text[:80]})
        else:
            groups.append([h])
    return groups, audit


def measure_scale(groups: list[list[Hit]], model: DrawingModel) -> dict:
    """Drawing units per unit of chainage, from anchors whose chainage is written."""
    pts = sorted(
        (c.value, h.foot)
        for g in groups
        for h in g[:1]
        if h.foot and (c := _primary_chainage(h.chainages)) is not None and h.tip and h.tip.method == "CONNECTED"
    )
    ratios = [
        math.hypot(b[1][0] - a[1][0], b[1][1] - a[1][1]) / (b[0] - a[0])
        for a, b in zip(pts, pts[1:], strict=False)
        if b[0] - a[0] > 20
    ]
    ratios = [r for r in ratios if 0.001 < r < 1000]
    insunits = model.header.get("$INSUNITS", "0")
    if len(ratios) < 5:
        return {"units_per_chainage": None, "samples": len(ratios), "insunits": insunits, "source": "UNAVAILABLE"}
    return {
        "units_per_chainage": float(np.median(ratios)),
        "samples": len(ratios),
        "insunits": insunits,
        "source": "CHAINAGE_VS_GEOMETRY",
    }


def check_chainages(bridges: list[Bridge], network: Network, scale: float | None) -> None:
    """Walk along the track from each bridge by the written chainage difference to its neighbours.

    The walk should land on the neighbour. The median over a few neighbours is the residual, so one
    bad neighbour does not condemn the bridges around it, and a curve costs nothing because the
    distance is measured on the track.
    """
    if not scale:
        return
    items = sorted(
        (b for b in bridges if b.chainage is not None and b.chainage >= 1000 and b.anchor_method == "LEADER"),
        key=lambda b: b.chainage,
    )
    for i, b in enumerate(items):
        errors = []
        for other in items[max(0, i - 2) : i] + items[i + 1 : i + 3]:
            delta = abs(other.chainage - b.chainage) * scale
            if delta < 1 or delta > 3000:
                continue
            path = network.walk(b.anchor[0], b.anchor[1], delta)
            if len(path) < 2:
                continue
            ends = (path[0], path[-1])
            errors.append(min(math.hypot(e[0] - other.anchor[0], e[1] - other.anchor[1]) for e in ends))
        if len(errors) >= 2:
            b.chainage_residual = round(float(np.median(errors)), 2)


def noisy_or(ev: list[Evidence]) -> float:
    p = 1.0
    seen = set()
    for e in ev:
        if e.signal in seen:
            continue
        seen.add(e.signal)
        p *= 1.0 - e.weight
    return round(1.0 - p, 3)


def make_bridges(groups, model: DrawingModel, network: Network, profile: Profile) -> list[Bridge]:
    votes = Counter(h.chain for g in groups for h in g if h.chain >= 0)
    out: list[Bridge] = []
    for g in groups:

        def weight(h: Hit):
            return (
                h.tip is not None and h.tip.method == "CONNECTED",
                h.bridge_id is not None,
                round(h.row.height),
                votes.get(h.chain, 0),
                len(h.rows),
            )

        ranked = sorted(g, key=weight, reverse=True)
        main = ranked[0]
        rows = main.rows or [main.row]
        texts = [r.text for r in rows]
        desc = describe(texts, profile)
        all_ch = [c for h in ranked for c in h.chainages]
        prim = _primary_chainage(main.chainages) or _primary_chainage(all_ch)
        prop = _proposed_chainage(main.chainages) or _proposed_chainage(all_ch)

        ev: list[Evidence] = []
        warnings: list[str] = []
        handles = sorted({model.texts[i].handle for r in rows for i in r.recs if model.texts[i].handle})
        if main.bridge_id:
            ev.append(Evidence("ID_LABEL", WEIGHTS["ID_LABEL"], main.raw_id or main.bridge_id, handles[:6]))
        else:
            ev.append(Evidence("KEYWORD", WEIGHTS["KEYWORD"], main.row.text[:80], handles[:6]))
            warnings.append("NO_IDENTIFIER")
        if prim:
            ev.append(Evidence("CHAINAGE", WEIGHTS["CHAINAGE"], prim.raw))
            if prim.value < 1000 and any(c.value >= 1000 for c in all_ch):
                warnings.append("CHAINAGE_TRUNCATED")
            elif prim.value < 100:
                warnings.append("CHAINAGE_SUSPECT")
            if prop and abs(prop.value - prim.value) > profile.tuning.proposed_gap:
                warnings.append(f"PROPOSED_CHAINAGE_FAR_FROM_EXISTING:{prop.value:g}")
        else:
            warnings.append("NO_CHAINAGE")
        if desc.span or desc.construction:
            ev.append(Evidence("DESCRIPTION", WEIGHTS["DESCRIPTION"], f"{desc.span or ''} {desc.construction or ''}".strip()))

        anchor, method, tangent, layer, gap = None, "NONE", None, None, None
        if main.tip is not None and main.foot is not None:
            near = network.nearest(*main.foot)
            ux, uy = network.tangent(near[3], *main.foot)
            tangent = math.degrees(math.atan2(uy, ux))
            anchor = [main.foot[0], main.foot[1]]
            method = "LEADER" if main.tip.method == "CONNECTED" else "LEADER_RAY"
            layer = model.layers[network.chains[int(network.chain_of[near[3]])].layer].name
            gap = round(main.tip.gap, 2)
            ev.append(
                Evidence(
                    "LEADER" if method == "LEADER" else "RAY_LEADER",
                    WEIGHTS["LEADER" if method == "LEADER" else "RAY_LEADER"],
                    f"traced {main.tip.path_length:.0f} units, {len(main.tip.prims)} entities",
                    [model.ent_handle[int(model.src[p])] for p in main.tip.prims],
                )
            )
            ev.append(Evidence("ON_ALIGNMENT", WEIGHTS["ON_ALIGNMENT"], f"tip {gap} from alignment"))
            if method != "LEADER":
                warnings.append("LEADER_EXTENDED_TO_TRACK")
        else:
            near = network.nearest(*main.row.mid)
            if near is not None and near[0] <= 80 * main.row.height:
                ux, uy = network.tangent(near[3], near[1], near[2])
                tangent = math.degrees(math.atan2(uy, ux))
                anchor = [near[1], near[2]]
                method = "NEAREST_TO_LABEL"
                layer = model.layers[network.chains[int(network.chain_of[near[3]])].layer].name
                warnings.append("NO_LEADER_POSITION_ESTIMATED")
            else:
                anchor = list(main.row.mid)
                method = "LABEL_POSITION"
                warnings.append("NO_ALIGNMENT_NEARBY")

        others, merged = [], []
        for h in ranked[1:]:
            merged.append({"row": h.row.text[:100], "handle": model.texts[h.row.recs[0]].handle})
            if h.foot and main.foot and math.hypot(h.foot[0] - main.foot[0], h.foot[1] - main.foot[1]) > 20 * main.row.height:
                others.append({"anchor": [h.foot[0], h.foot[1]], "row": h.row.text[:100]})
        if others:
            ev.append(Evidence("SECOND_VIEW", WEIGHTS["SECOND_VIEW"], f"{len(others)} other view(s)"))
        vals = sorted({round(c.value) for h in ranked for c in [_primary_chainage(h.chainages)] if c and c.value >= 1000})
        if len(vals) > 1 and vals[-1] - vals[0] > profile.tuning.chainage_tol:
            warnings.append(f"CHAINAGE_DIFFERS_BETWEEN_LABELS:{vals[0]}..{vals[-1]}")

        label = _display(main, desc, prim)
        out.append(
            Bridge(
                key="",
                bridge_id=main.bridge_id,
                label=label,
                kind=desc.kind or main.kind,
                status=desc.status,
                chainage=prim.value if prim else None,
                chainage_raw=prim.raw if prim else None,
                chainage_proposed=prop.value if prop else None,
                chainage_source="LABEL" if prim else "NONE",
                anchor=anchor,
                anchor_method=method,
                tangent_deg=tangent,
                alignment_layer=layer,
                gap_to_alignment=gap,
                span=desc.span,
                construction=desc.construction,
                levels=desc.levels,
                label_rows=texts,
                label_row_ids=[r.id for r in rows],
                leader_prims=list(main.tip.prims) if main.tip else [],
                source_handles=handles,
                evidence=ev,
                confidence=noisy_or(ev),
                review_status="NEEDS_REVIEW",
                warnings=warnings,
                merged_hits=merged,
                other_views=others,
            )
        )
    return out


def _display(hit: Hit, desc, prim) -> str:
    if hit.bridge_id:
        return f"BR.NO.{hit.bridge_id}"
    name = (desc.kind or hit.kind or "STRUCTURE").replace("_", " ")
    return name + (f" CH {prim.value:g}" if prim else "")


def _sort_key(b: Bridge):
    return (b.chainage is None, b.chainage or 0.0, b.label)


def _base_key(b: Bridge) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", (b.bridge_id and f"BR_{b.bridge_id}") or b.label).strip("_") or "STRUCTURE"


def assign_keys(bridges: list[Bridge]) -> None:
    """Sanitized and unique. A repeated number gets its chainage, then a sequence, as a suffix."""
    bridges.sort(key=_sort_key)
    seen: Counter[str] = Counter()
    for b in bridges:
        seen[_base_key(b)] += 1
    used: set[str] = set()
    for b in bridges:
        base = _base_key(b)
        key = base
        if seen[base] > 1:
            key = f"{base}_CH{int(b.chainage)}" if b.chainage is not None else base
        n = 1
        candidate = key
        while candidate in used:
            n += 1
            candidate = f"{key}_{n}"
        used.add(candidate)
        b.key = candidate


def review(bridges: list[Bridge], residual_limit: float) -> None:
    ids = Counter(b.bridge_id for b in bridges if b.bridge_id)
    for b in bridges:
        if b.bridge_id and ids[b.bridge_id] > 1:
            b.warnings.append("ID_USED_MORE_THAN_ONCE")
        if b.chainage_residual is not None:
            if b.chainage_residual <= residual_limit:
                b.evidence.append(
                    Evidence("CHAINAGE_AGREES", WEIGHTS["CHAINAGE_AGREES"], f"{b.chainage_residual} from neighbours")
                )
            else:
                b.warnings.append(f"CHAINAGE_POSITION_MISMATCH:{b.chainage_residual:.0f}")
        b.confidence = noisy_or(b.evidence)
        blocking = [
            w
            for w in b.warnings
            if not w.startswith(
                ("ID_USED_MORE_THAN_ONCE", "CHAINAGE_DIFFERS_BETWEEN_LABELS", "PROPOSED_CHAINAGE_FAR_FROM_EXISTING")
            )
        ]
        if b.bridge_id and b.chainage is not None and b.anchor_method == "LEADER" and not blocking:
            b.review_status = "AUTO_CONFIRMED"
        else:
            b.review_status = "NEEDS_REVIEW"


def conventions(lines: list[TextLine], hits: list[Hit], profile: Profile, top: int = 30) -> list[dict]:
    """Label shapes on the drawing, numbers masked. This is how a new convention gets noticed."""
    used = {h.row.id for h in hits}
    counts: Counter[str] = Counter()
    example: dict[str, str] = {}
    for ln in lines:
        if ln.id in used or len(ln.text) < 6:
            continue
        f = read_row(ln.text, profile)
        if not f.chainages:
            continue
        shape = re.sub(r"\d+(?:\.\d+)?", "#", ln.text.upper())[:40]
        counts[shape] += 1
        example.setdefault(shape, ln.text[:80])
    return [{"shape": s, "count": n, "example": example[s]} for s, n in counts.most_common(top)]


def find_unlabeled(model: DrawingModel, network: Network, bridges: list[Bridge], h: float, profile: Profile) -> list[dict]:
    """Symbols on the track with no label near them.

    Only layers and blocks the profile names count. Statistics on layers were tried and flagged station
    yards and turnouts, which buried real review items.
    """
    if profile.symbol_names is None or len(network.prims) == 0:
        return []
    named = [i for i, ly in enumerate(model.layers) if profile.symbol_names.search(ly.name)]
    if not named:
        return []
    visible = model.layer_visible()
    layer = np.minimum(model.layer, len(visible) - 1)
    ids = np.nonzero(np.isin(layer, named) & visible[layer] & (model.kind <= 2))[0]
    if len(ids) == 0:
        return []
    first = model.xy[model.start[ids]]
    pts = shapely.points(first)
    near = np.unique(network.tree.query(pts, predicate="dwithin", distance=2 * h)[0])
    first = first[near]
    anchors = np.array([b.anchor for b in bridges if b.anchor])
    if len(anchors) and len(first):
        (rows, _), dist = shapely.STRtree(shapely.points(anchors)).query_nearest(shapely.points(first), return_distance=True)
        nearest = np.full(len(first), np.inf)
        np.minimum.at(nearest, rows, dist)  # ties return several rows per point
        first = first[nearest > 16 * h]
    cells: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
    for p in first:
        cells[(round(p[0] / (6 * h)), round(p[1] / (6 * h)))].append(p)
    out = []
    for group in cells.values():
        if len(group) >= 4:
            c = np.mean(group, axis=0)
            out.append({"x": float(c[0]), "y": float(c[1]), "entities": len(group)})
    return out


def unlabeled_records(clusters: list[dict], model: DrawingModel, network: Network) -> list[Bridge]:
    """A symbol nobody labelled still gets a record and an extract, plainly marked for a person."""
    out = []
    for c in clusters:
        near = network.nearest(c["x"], c["y"])
        if near is None:
            continue
        ux, uy = network.tangent(near[3], near[1], near[2])
        out.append(
            Bridge(
                key="",
                bridge_id=None,
                label=f"UNLABELED {round(near[1])} {round(near[2])}",
                kind=None,
                status="UNKNOWN",
                chainage=None,
                chainage_raw=None,
                chainage_proposed=None,
                chainage_source="NONE",
                anchor=[near[1], near[2]],
                anchor_method="SYMBOL",
                tangent_deg=math.degrees(math.atan2(uy, ux)),
                alignment_layer=model.layers[network.chains[int(network.chain_of[near[3]])].layer].name,
                gap_to_alignment=round(near[0], 2),
                span=None,
                construction=None,
                levels={},
                label_rows=[],
                label_row_ids=[],
                leader_prims=[],
                source_handles=[],
                evidence=[Evidence("SYMBOL_ON_TRACK", 0.3, f"{c['entities']} entities on a named symbol layer")],
                confidence=0.3,
                review_status="NEEDS_REVIEW",
                warnings=["NO_LABEL_FOUND"],
            )
        )
    return out


def numbering_gaps(bridges: list[Bridge]) -> list[int]:
    """Numbers absent from an otherwise running sequence: a missed bridge, or one the drawing skips."""
    nums = sorted({int(m.group()) for b in bridges if b.bridge_id and (m := re.match(r"\d+", b.bridge_id))})
    if len(nums) < 10:
        return []
    return [n for n in range(nums[0], nums[-1] + 1) if n not in set(nums)]


def analyze(model: DrawingModel, profile: Profile) -> Analysis:
    t = profile.tuning
    lines = build_text_lines(model, join_gap_h=t.join_gap_h)
    hits = collect_hits(lines, profile)
    chains, network = pick_alignments(model, lines, profile)
    index = LineIndex(model, LEADERISH, max_vertices=12)
    tracer = LeaderTracer(
        model,
        index,
        network,
        t.leader_snap_h,
        t.leader_max_prims,
        t.leader_tip_h,
        t.leader_ray_h,
        t.leader_path_h,
        excluded={int(p) for p in network.prims},
    )
    resolve_hits(hits, model, lines, network, tracer, profile)
    for hit in hits:
        if hit.chain >= 0:
            chains[hit.chain].votes += 1
    groups, audit = group_hits(hits, profile)
    scale = measure_scale(groups, model)
    bridges = make_bridges(groups, model, network, profile)
    h = float(np.median([b_h for g in groups for b_h in [g[0].row.height]])) if groups else 1.0
    check_chainages(bridges, network, scale["units_per_chainage"])
    review(bridges, residual_limit=3 * h)
    unlabeled = find_unlabeled(model, network, bridges, h, profile)
    bridges.extend(unlabeled_records(unlabeled, model, network))
    assign_keys(bridges)
    review_n = sum(b.review_status == "NEEDS_REVIEW" for b in bridges)
    summary = {
        "label_rows_read": len(lines),
        "bridge_rows": len(hits),
        "unique_structures": len(bridges),
        "auto_confirmed": len(bridges) - review_n,
        "needs_review": review_n,
        "alignments": [
            {"layer": model.layers[c.layer].name, "length": round(c.length, 1), "entities": len(c.prims), "labels": c.votes}
            for c in sorted(chains, key=lambda c: -c.votes)[:12]
            if c.votes > 0
        ],
        "text_height_median": h,
        "identity_audit": audit,
        "unlabeled_clusters": unlabeled,
        "numbering_gaps": numbering_gaps(bridges),
    }
    return Analysis(lines, chains, network, tracer, bridges, scale, conventions(lines, hits, profile), summary)
