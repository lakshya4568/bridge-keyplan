"""Pictures of a drawing's sheets and of the parts of one sheet, on white, for looking at and for showing."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ezdxf.colors import aci2rgb
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch, Rectangle
from shapely.geometry import Point
from shapely.ops import nearest_points

from .dxfview import HATCH, DxfView
from .sheets import Box, Part, Sheet

PART_COLOURS = {
    "plan": "#2563eb",
    "l_section": "#ea580c",
    "key_plan": "#16a34a",
    "table": "#a16207",
    "legend": "#0d9488",
    "notes": "#db2777",
    "title_block": "#7c3aed",
    "other": "#6b7280",
}
COMBINED = "#7c3aed"
IDLE = "#c4c9d0"


def part_colour(kind: str) -> str:
    return PART_COLOURS.get(kind, COMBINED)


def _ink(aci: int) -> str:
    """A drawing colour that shows on white: pale and white indices are made dark."""
    r, g, b = aci2rgb(aci if 1 <= aci <= 255 else 7)
    if 0.299 * r + 0.587 * g + 0.114 * b > 170:
        return "#2b2f36"
    return f"#{r:02x}{g:02x}{b:02x}"


def _figure(box: Box, width_px: int, pad: float = 0.0):
    x0, y0, x1, y1 = box
    dpi = 100
    fig = plt.figure(figsize=(width_px / dpi, width_px / dpi * (y1 - y0) / (x1 - x0)), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax, width_px / (x1 - x0 + 2 * pad)


def _lines(view: DxfView, ids: np.ndarray, colour) -> LineCollection:
    m = view.model
    segs = [m.xy[m.start[i] : m.start[i + 1]] for i in ids]
    cols = colour if isinstance(colour, str) else [colour(i) for i in ids]
    return LineCollection(segs, colors=cols, linewidths=0.45)


def _texts(ax, view: DxfView, ids: np.ndarray, px_per_unit: float, colour) -> None:
    for i in ids:
        hpx = view.th[i] * px_per_unit
        if hpx < 3.5:
            continue
        ax.text(
            view.tx[i],
            view.ty[i],
            view.strings[i].replace("\n", " ")[:80],
            fontsize=hpx * 0.72 * 0.8,
            color=colour if isinstance(colour, str) else colour(i),
            rotation=view.trot[i],
            rotation_mode="anchor",
            va="baseline",
            ha="left",
            clip_on=True,
        )


def draw_overview(view: DxfView, sheets: list[Sheet], chosen: int, path: str | Path, width_px: int = 3600) -> None:
    """Every sheet found, numbered, with the chosen one marked, over a light picture of the drawing."""
    bounds = np.array([s.box for s in sheets])
    box = (bounds[:, 0].min(), bounds[:, 1].min(), bounds[:, 2].max(), bounds[:, 3].max())
    height = box[3] - box[1]
    fig, ax, k = _figure((box[0], box[1], box[2], box[3] + 0.32 * height), width_px, 0.02 * (box[2] - box[0]))
    vis = view.model.layer_visible()
    inside = (view.x1 >= box[0]) & (view.x0 <= box[2]) & (view.y1 >= box[1]) & (view.y0 <= box[3])
    ids = np.flatnonzero(inside & (view.counts >= 2) & (view.kind != HATCH) & vis[view.layer] & (view.ext * k >= 1.2))
    ax.add_collection(_lines(view, ids, "#9aa1ab"))
    for s in sheets:
        on = s.index == chosen
        ax.add_patch(
            Rectangle(
                (s.box[0], s.box[1]),
                s.box[2] - s.box[0],
                s.box[3] - s.box[1],
                fill=on,
                facecolor="#2563eb",
                alpha=0.10 if on else 1,
                edgecolor="#2563eb" if on else "#111827",
                linewidth=3.4 if on else 1.4,
            )
        )
        cx = (s.box[0] + s.box[2]) / 2
        ax.text(
            cx,
            s.box[3] + 0.17 * height,
            f"Sheet {s.number or s.index}",
            ha="center",
            va="bottom",
            fontsize=width_px / 100 * 0.95,
            fontweight="bold",
            color="#1d4ed8" if on else "#111827",
        )
        ax.text(
            cx,
            s.box[3] + 0.06 * height,
            f"{s.content:,} items" + ("  ·  worked on" if on else ""),
            ha="center",
            va="bottom",
            fontsize=width_px / 100 * 0.5,
            color="#1d4ed8" if on else "#4b5563",
        )
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)


def _outline(ax, shape, colour: str) -> None:
    for g in getattr(shape, "geoms", [shape]):
        x, y = g.exterior.xy
        ax.fill(x, y, facecolor=colour, alpha=0.07, edgecolor="none")
        ax.plot(x, y, color=colour, linewidth=2.6, solid_joinstyle="round")


def draw_sheet(view: DxfView, sheet: Sheet, parts: list[Part], path: str | Path, width_px: int = 2800) -> None:
    """One sheet with every item drawn in the colour of the part it was assigned to, and each part outlined and numbered."""
    x0, y0, x1, y1 = sheet.box
    top = 0.075 * (y1 - y0)
    fig, ax, k = _figure((x0, y0, x1, y1 + top), width_px, 0.0)
    m = view.model
    vis = m.layer_visible()
    inner = sheet.inner
    inside = (view.x0 >= inner[0] - 1) & (view.x1 <= inner[2] + 1) & (view.y0 >= inner[1] - 1) & (view.y1 <= inner[3] + 1)
    every = np.flatnonzero(inside & (view.counts >= 2) & vis[view.layer])
    taken = np.concatenate([p.prims for p in parts]) if parts else np.zeros(0, dtype=np.intp)
    ax.add_collection(_lines(view, np.setdiff1d(every, taken), IDLE))
    for frame in (sheet.box, sheet.inner):
        ax.add_patch(
            Rectangle(
                (frame[0], frame[1]), frame[2] - frame[0], frame[3] - frame[1], fill=False, edgecolor="#9ca3af", linewidth=1.0
            )
        )
    for p in parts:
        ax.add_collection(_lines(view, p.prims, part_colour(p.kind)))
        _texts(ax, view, p.texts, k, part_colour(p.kind))
    handles = []
    for n, p in enumerate(parts, 1):
        c = part_colour(p.kind)
        if p.shape is not None:
            _outline(ax, p.shape, c)
            corner = nearest_points(p.shape, Point(p.shape.bounds[0], p.shape.bounds[3]))[0]
        else:
            corner = Point(p.box[0], p.box[3])
        ax.text(
            corner.x,
            corner.y,
            f" {n} ",
            fontsize=width_px / 100 * 0.62,
            fontweight="bold",
            color="white",
            va="bottom",
            ha="left",
            bbox={"facecolor": c, "edgecolor": "none", "boxstyle": "circle,pad=0.25"},
        )
        handles.append(Patch(facecolor=c, edgecolor=c, label=f"{n}  {p.label}  ·  {p.items:,} items"))
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=min(len(handles), 3),
        frameon=False,
        fontsize=width_px / 100 * 0.62,
        handlelength=1.2,
        columnspacing=2.0,
    )
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)


def draw_part(view: DxfView, part: Part, path: str | Path, width_px: int = 2400) -> None:
    """One part on its own, in the drawing's own colours."""
    box = part.box
    pad = 0.02 * max(box[2] - box[0], box[3] - box[1])
    fig, ax, k = _figure((box[0], box[1], box[2], box[3]), width_px, pad)
    ax.add_collection(_lines(view, part.prims, lambda i: _ink(int(view.aci[i]))))
    _texts(ax, view, part.texts, k, lambda i: _ink(int(view.layer_aci[view.tlayer[i]])))
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)
