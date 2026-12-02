"""What each piece of linework is, decided before anything is drawn.

The old route took everything inside a rectangle. Here a prim only reaches a key plan through a role, and each
role says which bridge it may serve. Tracks and boundaries are shared corridor; symbols belong to one bridge.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
import shapely

from .dxfstream import ENTITY_KINDS, DrawingModel
from .network import Network, _ranges, prim_lengths
from .records import Bridge

DRAWN = tuple(
    ENTITY_KINDS.index(k) for k in ("LINE", "LWPOLYLINE", "POLYLINE", "ARC", "CIRCLE", "SPLINE", "ELLIPSE", "SOLID", "LEADER")
)
RED = 1
SYMBOL_RADIUS = 25.0
SYMBOL_MIN_COUNT = 10
SYMBOL_MIN_SHARE = 0.45
GENERAL_MAX_LENGTH = 30.0


@dataclass
class Roles:
    track: np.ndarray  # rows into model prims
    boundary: np.ndarray
    symbol: np.ndarray
    symbol_layers: list[str]
    proposed: np.ndarray  # bool per prim
    tree_track: shapely.STRtree
    tree_boundary: shapely.STRtree
    tree_symbol: shapely.STRtree
    geom_track: np.ndarray
    geom_boundary: np.ndarray
    geom_symbol: np.ndarray
    general: np.ndarray  # short linework on the CAD default layer, which holds a bit of everything
    tree_general: shapely.STRtree
    geom_general: np.ndarray


def _geoms(model: DrawingModel, ids: np.ndarray) -> np.ndarray:
    if len(ids) == 0:
        return np.zeros(0, dtype=object)
    counts = np.diff(model.start)[ids]
    return shapely.linestrings(model.xy[_ranges(model.start[ids], counts)], indices=np.repeat(np.arange(len(ids)), counts))


def learn_symbol_layers(model: DrawingModel, bridges: list[Bridge], usable: np.ndarray) -> list[int]:
    """A layer is a bridge symbol layer if its linework sits at located bridges rather than along the route."""
    anchors = np.array([b.anchor for b in bridges if b.anchor and b.anchor_method.startswith("LEADER")])
    if len(anchors) < 5:
        return []
    ids = np.nonzero(usable)[0]
    mid = (model.xy[model.start[ids]] + model.xy[model.start[ids + 1] - 1]) / 2
    tree = shapely.STRtree(shapely.points(mid))
    hit = np.unique(tree.query(shapely.buffer(shapely.points(anchors), SYMBOL_RADIUS), predicate="intersects")[1])
    near = Counter(int(x) for x in model.layer[ids[hit]])
    total = Counter(int(x) for x in model.layer[ids])
    return [
        lid
        for lid, n in near.items()
        if n >= SYMBOL_MIN_COUNT and n / total[lid] >= SYMBOL_MIN_SHARE and total[lid] < 40 * len(anchors)
    ]


def classify(model: DrawingModel, network: Network, bridges: list[Bridge], profile) -> Roles:
    src = profile.source.get("roles", {})
    track_re = re.compile(src.get("track_layers", r"$^"), re.I)
    bound_re = re.compile(src.get("boundary_layers", r"$^"), re.I)
    prop_re = re.compile(src.get("proposed_layers", r"$^"), re.I)
    visible = model.layer_visible()
    layer = np.minimum(model.layer, len(visible) - 1)
    counts = np.diff(model.start)
    usable = np.isin(model.kind, DRAWN) & visible[layer] & (counts >= 2)
    names = [ly.name for ly in model.layers]
    n_layers = len(names)

    def mask(pattern) -> np.ndarray:
        return np.array([bool(pattern.search(x)) for x in names], dtype=bool)

    track_mask = usable & mask(track_re)[np.minimum(layer, n_layers - 1)]
    voted = network.prims[network.voted_rows()] if len(network.prims) else np.zeros(0, dtype=np.int64)
    track = np.unique(np.concatenate([np.nonzero(track_mask)[0], voted]))
    # no length filter: a boundary is often thousands of short pieces, and they are merged back when drawn
    bound_mask = usable & mask(bound_re)[np.minimum(layer, n_layers - 1)]
    boundary = np.setdiff1d(np.nonzero(bound_mask)[0], track)

    learned = learn_symbol_layers(model, bridges, usable)
    symbol = np.zeros(0, dtype=np.int64)
    if learned:
        symbol = np.nonzero(usable & np.isin(layer, learned))[0]
        symbol = np.setdiff1d(np.setdiff1d(symbol, track), boundary)

    resolved = model.color.astype(np.int32).copy()
    bylayer = resolved == 256
    colors = np.array([ly.color for ly in model.layers], dtype=np.int32)
    resolved[bylayer] = colors[layer[bylayer]]
    proposed = (resolved == RED) | mask(prop_re)[np.minimum(layer, n_layers - 1)]

    default = [i for i, n in enumerate(names) if n == "0"]
    general = np.zeros(0, dtype=np.int64)
    if default:
        short = prim_lengths(model) <= GENERAL_MAX_LENGTH
        general = np.nonzero(usable & np.isin(layer, default) & short)[0]
        general = np.setdiff1d(np.setdiff1d(general, track), boundary)

    gt, gb, gs, gg = _geoms(model, track), _geoms(model, boundary), _geoms(model, symbol), _geoms(model, general)
    return Roles(
        track,
        boundary,
        symbol,
        [names[i] for i in learned],
        proposed,
        shapely.STRtree(gt),
        shapely.STRtree(gb),
        shapely.STRtree(gs),
        gt,
        gb,
        gs,
        general,
        shapely.STRtree(gg),
        gg,
    )
