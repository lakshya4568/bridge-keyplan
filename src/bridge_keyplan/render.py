"""Visual key plans: PNG, SVG and PDF from one recorded drawing, cropped to the frame.

The crop is real clipping of what is drawn, so a track polyline that crosses the whole sheet appears only
inside the frame. Marks (frame, title, anchor ring, north arrow) are ordinary entities on layers of our
own, added to the temporary window document and never to the source.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from ezdxf.addons.drawing import Frontend, RenderContext, layout, pymupdf, svg
from ezdxf.addons.drawing.config import BackgroundPolicy, ColorPolicy, Configuration, LineweightPolicy
from ezdxf.addons.drawing.recorder import Recorder
from ezdxf.math import Matrix44

from .frame import Frame, suggested_scale
from .records import Bridge

MARK_LAYERS = {"KP_FRAME": 8, "KP_TITLE": 7, "KP_ANCHOR": 6}


def title_rows(b: Bridge) -> list[str]:
    head = b.label
    if b.kind and b.kind not in ("BRIDGE",):
        head += f" ({b.kind.replace('_', ' ')})"
    second = []
    if b.chainage is not None:
        second.append(f"CH {b.chainage:g}")
    if b.chainage_proposed is not None:
        second.append(f"PRO CH {b.chainage_proposed:g}")
    if b.span:
        second.append(b.span)
    if b.construction:
        second.append(b.construction)
    return [head, "   ".join(second)]


def add_marks(doc, b: Bridge, fr: Frame, text_height: float) -> None:
    """Frame and anchor ring on the drawing; title and north arrow in a band above it."""
    for name, color in MARK_LAYERS.items():
        if name not in doc.layers:
            doc.layers.add(name, color=color)
    msp = doc.modelspace()
    msp.add_lwpolyline([tuple(p) for p in fr.corners_wcs()], close=True, dxfattribs={"layer": "KP_FRAME"})
    msp.add_circle(tuple(fr.anchor), text_height * 3, dxfattribs={"layer": "KP_ANCHOR", "lineweight": 50})
    band = title_band(fr)
    top = fr.v1 + band
    msp.add_lwpolyline(
        [tuple(p) for p in fr.to_wcs(np.array([[fr.u0, fr.v1], [fr.u0, top], [fr.u1, top], [fr.u1, fr.v1]]))],
        dxfattribs={"layer": "KP_FRAME"},
    )
    rows = title_rows(b)
    big = band * 0.36
    small = band * 0.24
    first = fr.to_wcs(np.array([[fr.u0 + band * 0.2, fr.v1 + band * 0.55]]))[0]
    second = fr.to_wcs(np.array([[fr.u0 + band * 0.2, fr.v1 + band * 0.15]]))[0]
    text = {"layer": "KP_TITLE"}
    msp.add_text(rows[0], height=big, rotation=fr.angle_deg, dxfattribs={**text, "insert": tuple(first)})
    msp.add_text(rows[1], height=small, rotation=fr.angle_deg, dxfattribs={**text, "insert": tuple(second)})
    # north arrow: true WCS +Y, whichever way the frame is turned
    base = fr.to_wcs(np.array([[fr.u1 - band * 0.6, fr.v1 + band * 0.5]]))[0]
    length = band * 0.4
    a = math.radians(90)
    tip = base + np.array([math.cos(a), math.sin(a)]) * length
    tail = base - np.array([math.cos(a), math.sin(a)]) * length
    side = (tail - tip) * 0.35
    n = np.array([-side[1], side[0]]) * 0.6
    msp.add_line(tuple(tail), tuple(tip), dxfattribs=text)
    msp.add_line(tuple(tip), tuple(tip + side + n), dxfattribs=text)
    msp.add_line(tuple(tip), tuple(tip + side - n), dxfattribs=text)
    label = fr.to_wcs(np.array([[fr.u1 - band * 0.28, fr.v1 + band * 0.3]]))[0]
    msp.add_text("N", height=small, dxfattribs={**text, "insert": tuple(label)})


def title_band(fr: Frame) -> float:
    return fr.height * 0.095


def _is_mark(e) -> bool:
    return e.dxf.layer.startswith("KP_")


def render_frame(
    doc, fr: Frame, outputs: dict[str, Path], theme: str = "light", dpi: int = 220, page_mm: tuple[float, float] = (297, 210)
) -> dict[str, int]:
    """Write the requested formats ('png', 'svg', 'pdf'). Returns byte sizes."""
    cfg = Configuration(
        background_policy=BackgroundPolicy.WHITE if theme == "light" else BackgroundPolicy.BLACK,
        color_policy=ColorPolicy.COLOR,
        lineweight_policy=LineweightPolicy.ABSOLUTE,
        min_lineweight=0.12,
    )
    # two passes so the crop applies to the drawing and not to the title band; draw_layout, not
    # draw_entities, because the layout pass is what sets the page background
    msp = doc.modelspace()
    ctx = RenderContext(doc)
    content_rec = Recorder()
    Frontend(ctx, content_rec, config=cfg).draw_layout(msp, filter_func=lambda e: not _is_mark(e))
    marks_rec = Recorder()
    Frontend(ctx, marks_rec, config=cfg).draw_layout(msp, filter_func=_is_mark)
    a = math.radians(fr.angle_deg)
    to_local = Matrix44.translate(-fr.anchor[0], -fr.anchor[1], 0) @ Matrix44.z_rotate(-a)
    player = content_rec.player()
    player.transform(to_local)
    # clips what is drawn; a line across the whole sheet only appears inside the frame
    player.crop_rect((fr.u0, fr.v0), (fr.u1, fr.v1), distance=fr.width / 5000)
    mark_player = marks_rec.player()
    mark_player.transform(to_local)

    page = layout.Page(page_mm[0], page_mm[1], layout.Units.mm, margins=layout.Margins.all(5))
    settings = layout.Settings(fit_page=True)

    def fill(back):
        player.copy().replay(back)
        mark_player.copy().replay(back)

    sizes: dict[str, int] = {}
    if "svg" in outputs:
        back = svg.SVGBackend()
        fill(back)
        text = back.get_string(page, settings=settings)
        outputs["svg"].write_text(text, "utf-8")
        sizes["svg"] = len(text)
    if "png" in outputs or "pdf" in outputs:
        back = pymupdf.PyMuPdfBackend()
        fill(back)
        if "pdf" in outputs:
            data = back.get_pdf_bytes(page, settings=settings)
            outputs["pdf"].write_bytes(data)
            sizes["pdf"] = len(data)
        if "png" in outputs:
            data = back.get_pixmap_bytes(page, fmt="png", settings=settings, dpi=dpi)
            outputs["png"].write_bytes(data)
            sizes["png"] = len(data)
    return sizes


__all__ = ["add_marks", "render_frame", "suggested_scale", "title_band", "title_rows"]
