"""The parsed drawing as a viewer reads it.

A drawing can hold more than a million primitives, so a viewer is never handed all of them. It asks for a window
and a zoom and gets what lies inside the window at the detail that zoom can show: objects smaller than a pixel are
left out, long polylines are thinned to the pixel, and when a window is still too full the smallest objects go
first. The answer is one compact binary block (`encode`) that the page reads straight into typed arrays.

Coordinates are the drawing's own, unchanged. Inside the block they are relative to the window's centre, so a
single-precision number keeps its precision however far from the origin the drawing sits.
"""

from __future__ import annotations

import json
import struct

import numpy as np
import shapely
from ezdxf.colors import aci2rgb

from .dxfstream import ENTITY_KINDS, READ_KINDS, DrawingModel
from .network import _ranges

MIN_PX = 1.0  # an object smaller than this on screen is left out
THIN_PX = 0.35  # polylines are thinned to this many pixels
THIN_OVER = 8  # only polylines with more vertices than this are thinned
DEFAULT_BUDGET = 250_000  # vertices in one answer
MAX_BUDGET = 1_000_000
MIN_TEXT_PX = 3.5  # text shorter than this on screen cannot be read, so it is not sent
MAX_TEXTS = 2500
MAX_TEXT_CHARS = 240
POINT_MIN_Z = 0.5  # single points show once the view is zoomed in this far (pixels per drawing unit)
MAX_POINTS = 4000
DARK = 70  # a colour darker than this (0 to 255) is lifted, so it can be seen on a dark ground
HATCH = ENTITY_KINDS.index("HATCH")
UNITS = {"1": "in", "2": "ft", "3": "mi", "4": "mm", "5": "cm", "6": "m", "7": "km", "10": "yd", "14": "dm"}


def _layer_aci(colour: int) -> int:
    """A layer's colour index; a negative one means the layer is off, and the colour is still the magnitude."""
    c = abs(int(colour))
    return c if 1 <= c <= 255 else 7


def _css(aci: int) -> str:
    r, g, b = aci2rgb(aci if 1 <= aci <= 255 else 7)
    if 0.299 * r + 0.587 * g + 0.114 * b < DARK:
        r, g, b = (round(c + (255 - c) * 0.55) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


def encode(head: dict, xy: np.ndarray, starts: np.ndarray) -> bytes:
    """Four bytes for the header's length, the header as JSON padded to four bytes, the vertices as little-endian
    float32 pairs, then one little-endian uint32 offset per path plus the end. `head["v"]` counts the vertices and
    `head["n"]` the paths."""
    body = json.dumps(head, separators=(",", ":")).encode("ascii")
    body += b" " * (-len(body) % 4)
    return struct.pack("<I", len(body)) + body + xy.astype("<f4").tobytes() + starts.astype("<u4").tobytes()


def decode(blob: bytes) -> dict:
    """The reverse of `encode`, for tests and for anyone reading the block outside the page."""
    (size,) = struct.unpack_from("<I", blob, 0)
    head = json.loads(blob[4 : 4 + size])
    at = 4 + size
    xy = np.frombuffer(blob, "<f4", head["v"] * 2, at).reshape(-1, 2)
    starts = np.frombuffer(blob, "<u4", head["n"] + 1, at + head["v"] * 8)
    return {**head, "xy": xy, "starts": starts}


class DxfView:
    """Window queries over one parsed drawing. Built once and only read afterwards, so requests may overlap."""

    def __init__(self, model: DrawingModel) -> None:
        self.model = model
        top = max(len(model.layers) - 1, 0)
        self.counts = np.diff(model.start)
        self.kind = model.kind
        self.layer = np.minimum(model.layer, top).astype(np.intp)
        self.layer_aci = np.array([_layer_aci(ly.color) for ly in model.layers] or [7], dtype=np.int16)
        own = (model.color >= 1) & (model.color <= 255)
        self.aci = np.where(own, model.color, self.layer_aci[self.layer]).astype(np.uint8)
        if model.n_prims:
            at = model.start[:-1]
            x, y = model.xy[:, 0], model.xy[:, 1]
            self.x0, self.x1 = np.minimum.reduceat(x, at), np.maximum.reduceat(x, at)
            self.y0, self.y1 = np.minimum.reduceat(y, at), np.maximum.reduceat(y, at)
        else:
            self.x0 = self.x1 = self.y0 = self.y1 = np.zeros(0)
        self.ext = np.maximum(self.x1 - self.x0, self.y1 - self.y0).astype(np.float32)
        texts = model.texts
        self.tx = np.array([t.x for t in texts], dtype=np.float64)
        self.ty = np.array([t.y for t in texts], dtype=np.float64)
        self.th = np.array([t.height for t in texts], dtype=np.float64)
        self.trot = np.array([t.rotation for t in texts], dtype=np.float64)
        self.twf = np.array([t.width_factor for t in texts], dtype=np.float64)
        self.tlayer = np.minimum(np.array([t.layer for t in texts], dtype=np.intp), top)
        self.talign = np.array([t.halign + 3 * t.valign for t in texts], dtype=np.int8)
        self.strings = [t.text for t in texts]
        self._meta: dict | None = None

    # ---- what the drawing holds ----

    def meta(self) -> dict:
        if self._meta is None:
            self._meta = self._describe()
        return self._meta

    def _describe(self) -> dict:
        m = self.model
        layers = len(m.layers)
        prims = np.bincount(self.layer, minlength=layers)
        texts = np.bincount(self.tlayer, minlength=layers)
        rows = [
            {
                "id": i,
                "name": ly.name,
                "aci": int(self.layer_aci[i]),
                "on": not (ly.off or ly.frozen),
                "prims": int(prims[i]),
                "texts": int(texts[i]),
            }
            for i, ly in enumerate(m.layers)
            if prims[i] or texts[i]
        ]
        rows.sort(key=lambda r: -(r["prims"] + r["texts"]))
        used = {r["aci"] for r in rows} | {int(a) for a in np.unique(self.aci)} | {7}
        return {
            "prims": m.n_prims,
            "vertices": int(len(m.xy)),
            "texts": len(m.texts),
            "paper_space_skipped": int(m.ent_paper.sum()),
            "hatch_prims": int((self.kind == HATCH).sum()),
            "not_read": {k: c for k, c in sorted(m.inventory.items(), key=lambda kv: -kv[1]) if k not in READ_KINDS},
            "units": UNITS.get(str(m.header.get("$INSUNITS", "")).strip()),
            "bounds": self._bounds(),
            "layers": rows,
            "palette": {str(a): _css(a) for a in sorted(used)},
        }

    def _bounds(self) -> dict:
        """Everything, and the body of it: a stray object far from the rest would otherwise set the zoom."""
        m = self.model
        if not m.n_prims and not len(self.tx):
            return {"all": None, "robust": None}
        xs = [self.x0.min(), self.x1.max()] if m.n_prims else []
        ys = [self.y0.min(), self.y1.max()] if m.n_prims else []
        if len(self.tx):
            xs += [self.tx.min(), self.tx.max()]
            ys += [self.ty.min(), self.ty.max()]
        sample = m.xy[:: max(1, len(m.xy) // 200_000)]
        px, py = np.concatenate([sample[:, 0], self.tx]), np.concatenate([sample[:, 1], self.ty])
        (a, b), (c, d) = np.percentile(px, [0.1, 99.9]), np.percentile(py, [0.1, 99.9])
        pad_x, pad_y = (b - a) * 0.03, (d - c) * 0.03
        return {
            "all": [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))],
            "robust": [float(a - pad_x), float(c - pad_y), float(b + pad_x), float(d + pad_y)],
        }

    # ---- what a window shows ----

    def window(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        z: float,
        *,
        off=(),
        text: bool = True,
        hatch: bool = False,
        budget: int = DEFAULT_BUDGET,
    ) -> bytes:
        """The drawing inside the window at zoom `z` (screen pixels per drawing unit), as one binary block.
        `off` lists layer numbers to leave out. Hatch outlines are only the rough boundary the parser keeps, so they
        are left out unless asked for."""
        budget = int(min(max(budget, 1_000), MAX_BUDGET))
        hidden = np.zeros(max(len(self.model.layers), 1), dtype=bool)
        for i in off:
            if 0 <= i < len(hidden):
                hidden[i] = True
        ox, oy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        ids, found, min_px, cut = self._pick(x0, y0, x1, y1, z, hidden, hatch, budget)
        xy, counts, ids = self._shape(ids, z)
        colours = self.aci[ids]
        edges = np.flatnonzero(np.diff(colours)) + 1
        firsts, lasts = np.concatenate([[0], edges]), np.concatenate([edges, [len(colours)]])
        groups = [[int(colours[a]), int(a), int(b)] for a, b in zip(firsts, lasts, strict=True)] if len(colours) else []
        rows, texts_found = self._texts(x0, y0, x1, y1, z, hidden, ox, oy) if text else ([], 0)
        head = {
            "v": int(len(xy)),
            "n": int(len(counts)),
            "origin": [ox, oy],
            "z": z,
            "groups": groups,
            "of": found,
            "shown": int(len(counts)),
            "min_px": round(min_px, 2),
            "truncated": cut,
            "texts": rows,
            "texts_of": texts_found,
            "texts_shown": len(rows),
        }
        starts = np.concatenate([[0], np.cumsum(counts)])
        return encode(head, xy - np.array([ox, oy]), starts)

    def _pick(self, x0, y0, x1, y1, z, hidden, hatch, budget):
        """The primitives to send: inside the window, big enough to see, and few enough to draw."""
        none = np.zeros(0, dtype=np.intp)
        if not len(self.x0):
            return none, 0, MIN_PX, False
        inside = (self.x1 >= x0) & (self.x0 <= x1) & (self.y1 >= y0) & (self.y0 <= y1) & ~hidden[self.layer]
        if not hatch:
            inside &= self.kind != HATCH
        ids = np.flatnonzero(inside)
        found = len(ids)
        size = self.ext[ids] * z
        single = self.counts[ids] == 1
        keep = (size >= MIN_PX) | (single & (z >= POINT_MIN_Z))
        extra_points = np.flatnonzero(single & keep)[MAX_POINTS:]
        keep[extra_points] = False
        ids, size = ids[keep], size[keep]
        counts = self.counts[ids]
        # What a polyline will cost once thinned: no more vertices than it has, and about three per pixel of its
        # extent. No single object is allowed to eat the whole budget.
        cost = np.where(counts > THIN_OVER, np.minimum(counts, 16 + 3 * size), counts).astype(np.int64)
        cost = np.minimum(cost, budget // 4)
        if int(cost.sum()) <= budget:
            return ids, found, MIN_PX, False
        order = np.argsort(-size, kind="stable")
        fits = int(np.searchsorted(np.cumsum(cost[order]), budget, side="right"))
        smallest = float(size[order[fits - 1]]) if fits else float(size.max(initial=MIN_PX))
        return ids[np.sort(order[:fits])], found, smallest, True

    def _shape(self, ids, z):
        """Vertices of the chosen primitives, long polylines thinned, grouped so each colour is one run."""
        m = self.model
        counts, start = self.counts[ids], m.start[ids]
        long = counts > THIN_OVER
        short, many = np.flatnonzero(~long), np.flatnonzero(long)
        xy_short = m.xy[_ranges(start[short], counts[short])] if len(short) else np.zeros((0, 2))
        n_short = counts[short]
        if len(many):
            n_many = counts[many]
            lines = shapely.linestrings(m.xy[_ranges(start[many], n_many)], indices=np.repeat(np.arange(len(many)), n_many))
            xy_many, owner = shapely.get_coordinates(
                shapely.simplify(lines, THIN_PX / z, preserve_topology=False), return_index=True
            )
            n_many = np.bincount(owner, minlength=len(many))
        else:
            xy_many, n_many = np.zeros((0, 2)), np.zeros(0, dtype=np.intp)
        xy = np.concatenate([xy_short, xy_many])
        counts = np.concatenate([n_short, n_many])
        ids = np.concatenate([ids[short], ids[many]])
        first = np.concatenate([[0], np.cumsum(counts)[:-1]])
        live = np.flatnonzero(counts > 0)
        order = live[np.argsort(self.aci[ids[live]], kind="stable")]
        if not len(order):
            return np.zeros((0, 2)), np.zeros(0, dtype=np.intp), ids[order]
        return xy[_ranges(first[order], counts[order])], counts[order], ids[order]

    def _texts(self, x0, y0, x1, y1, z, hidden, ox, oy):
        if not len(self.tx):
            return [], 0
        inside = (self.tx >= x0) & (self.tx <= x1) & (self.ty >= y0) & (self.ty <= y1)
        at = np.flatnonzero(inside & (self.th * z >= MIN_TEXT_PX) & ~hidden[self.tlayer])
        found = len(at)
        if found > MAX_TEXTS:  # the biggest first, so a crowded window keeps what can be read
            at = np.sort(at[np.argsort(-self.th[at], kind="stable")[:MAX_TEXTS]])
        rows = [
            [
                round(float(self.tx[i] - ox), 3),
                round(float(self.ty[i] - oy), 3),
                round(float(self.trot[i]), 2),
                round(float(self.th[i]), 3),
                self.strings[i][:MAX_TEXT_CHARS],
                int(self.layer_aci[self.tlayer[i]]),
                int(self.talign[i]),
                round(float(self.twf[i]), 3),
            ]
            for i in at
        ]
        return rows, found
