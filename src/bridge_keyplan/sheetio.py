"""Sheet to files, and the independent check of what was written.

The validator reads the DXF back and measures it. It shares only the text-width estimate with the composer, so
it can catch what layout logic thought it had avoided.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import ezdxf
import shapely
from ezdxf.addons.drawing import Frontend, RenderContext, layout, pymupdf, svg
from ezdxf.addons.drawing.config import BackgroundPolicy, ColorPolicy, Configuration, LineweightPolicy
from ezdxf.enums import TextEntityAlignment

from .clip import TRACE_APP
from .keyplan import FONT_FILES, Sheet, text_width, track_lines_across

ALIGN = {"LEFT": TextEntityAlignment.LEFT, "CENTER": TextEntityAlignment.CENTER, "RIGHT": TextEntityAlignment.RIGHT}


def sheet_to_doc(sheet: Sheet, tpl: dict):
    doc = ezdxf.new("R2013", setup=["linetypes"])
    doc.header["$INSUNITS"] = 6
    doc.appids.add(TRACE_APP)
    for style, font in FONT_FILES.items():
        doc.styles.add(style, font=font)
    if "linetypes" in tpl:
        # patterns are written in reference pixels; a model unit here is a metre, so scale them to this sheet
        unit = sheet.page["width"] / tpl["ref_px"] * sheet.scale / 1000.0
        for name, pattern in tpl["linetypes"].items():
            lengths = [round(abs(v) * unit, 6) * (1 if v > 0 else -1) for v in pattern]
            doc.linetypes.add(name, pattern=[sum(abs(v) for v in lengths), *lengths], description=name)
    for name, st in tpl["layers"].items():
        doc.layers.add(name, color=st["color"], lineweight=st["lw"], linetype=st.get("ltype", "Continuous"))
    msp = doc.modelspace()
    for ln in sheet.lines:
        e = msp.add_lwpolyline(ln.pts, close=ln.closed, dxfattribs={"layer": ln.layer})
        if ln.source:
            e.set_xdata(TRACE_APP, [(1000, ln.source)])
    for t in sheet.texts:
        e = msp.add_text(t.text, height=t.h, rotation=t.rotation, dxfattribs={"layer": t.layer, "style": t.style})
        e.set_placement((t.x, t.y), align=ALIGN[t.align])
    x0, y0, x1, y1 = sheet.extent
    doc.header["$LTSCALE"] = 1.0 if "linetypes" in tpl else sheet.scale / 200.0
    doc.set_modelspace_vport(height=(y1 - y0) * 1.05, center=((x0 + x1) / 2, (y0 + y1) / 2))
    return doc


def render_doc(doc, sheet: Sheet, outputs: dict[str, Path], theme: str = "light", dpi: int = 200) -> dict[str, int]:
    cfg = Configuration(
        background_policy=BackgroundPolicy.WHITE if theme == "light" else BackgroundPolicy.BLACK,
        color_policy=ColorPolicy.COLOR,
        lineweight_policy=LineweightPolicy.ABSOLUTE,
        lineweight_scaling=1.0,
    )
    page = layout.Page(
        sheet.page["width"], sheet.page["height"], layout.Units.mm, margins=layout.Margins.all(sheet.page["margin"] / 2)
    )
    settings = layout.Settings(fit_page=True)
    sizes: dict[str, int] = {}
    if "svg" in outputs:
        back = svg.SVGBackend()
        Frontend(RenderContext(doc), back, config=cfg).draw_layout(doc.modelspace())
        text = back.get_string(page, settings=settings)
        outputs["svg"].write_text(text, "utf-8")
        sizes["svg"] = len(text)
    if "png" in outputs or "pdf" in outputs:
        back = pymupdf.PyMuPdfBackend()
        Frontend(RenderContext(doc), back, config=cfg).draw_layout(doc.modelspace())
        if "pdf" in outputs:
            data = back.get_pdf_bytes(page, settings=settings)
            outputs["pdf"].write_bytes(data)
            sizes["pdf"] = len(data)
        if "png" in outputs:
            data = back.get_pixmap_bytes(page, fmt="png", settings=settings, dpi=dpi)
            outputs["png"].write_bytes(data)
            sizes["png"] = len(data)
    return sizes


def text_boxes(doc) -> list[tuple[str, str, tuple[float, float, float, float], shapely.Polygon]]:
    """Each text's true outline, rotation included, plus its bounding box."""
    out = []
    for e in doc.modelspace().query("TEXT"):
        h = e.dxf.height
        w = text_width(e.dxf.text, h, e.dxf.get("style", "KP"))
        halign = e.dxf.get("halign", 0)
        x, y = (e.dxf.align_point.x, e.dxf.align_point.y) if halign else (e.dxf.insert.x, e.dxf.insert.y)
        u0 = 0.0 if halign == 0 else (-w / 2 if halign == 1 else -w)
        a = math.radians(e.dxf.rotation)
        c, sn = math.cos(a), math.sin(a)
        corners = [(u0, 0.0), (u0 + w, 0.0), (u0 + w, h), (u0, h)]
        poly = shapely.Polygon([(x + c * u - sn * v, y + sn * u + c * v) for u, v in corners])
        out.append((e.dxf.text, e.dxf.layer, poly.bounds, poly))
    return out


def overlap_pairs(boxes, shrink: float = 0.0) -> list[tuple[str, str]]:
    """Pairs of texts whose outlines overlap by more than a hair."""
    if not boxes:
        return []
    polys = [b[3].buffer(-shrink) if shrink else b[3] for b in boxes]
    tree = shapely.STRtree(polys)
    found = []
    for i, j in zip(*tree.query(polys, predicate="intersects"), strict=False):
        if i < j and polys[i].intersection(polys[j]).area > 1e-9:
            found.append((boxes[i][0][:30], boxes[j][0][:30]))
    return found


def validate_file(path: Path, sheet: Sheet, foreign_ids: list[str]) -> list[dict]:
    """Checks on the reopened DXF."""
    doc = ezdxf.readfile(path)
    aud = doc.audit()
    boxes = text_boxes(doc)
    checks: list[dict] = []

    def add(name, ok, detail="", level="ERROR"):
        checks.append({"check": name, "ok": bool(ok), "level": level, "detail": str(detail)[:200]})

    add("DXF_AUDIT_CLEAN", not aud.errors, len(aud.errors))
    x0, y0, x1, y1 = sheet.extent
    add("LANDSCAPE", (x1 - x0) > (y1 - y0), f"{x1 - x0:.0f} x {y1 - y0:.0f}")
    pairs = overlap_pairs(boxes, shrink=sheet.scale / 1000.0 * 0.25)
    add("NO_TEXT_OVERLAP", not pairs, pairs[:4])
    outside = [b[0][:30] for b in boxes if b[2][0] < x0 or b[2][2] > x1 or b[2][1] < y0 or b[2][3] > y1]
    add("NO_CLIPPED_TEXT", not outside, outside[:4])
    words = " ".join(b[0].upper() for b in boxes) + " "
    strays = [i for i in foreign_ids if re.search(rf"BR\.?\s*NO\.?\s*0*{re.escape(i)}\b", words)]
    add("NO_OTHER_BRIDGE_TEXT", not strays, strays[:4])
    layers = {e.dxf.layer for e in doc.modelspace()}
    add("TRACK_SHOWN", any(x.startswith("KP_TRACK") for x in layers))
    add("BOUNDARY_SHOWN", any(x.startswith("KP_BOUNDARY") for x in layers), "", "WARNING")
    add("BRIDGE_SYMBOL_SHOWN", "KP_BRIDGE" in layers or "KP_BRIDGE_PRO" in layers)
    return checks


def validate_facts(sheet: Sheet, b) -> list[dict]:
    """Checks on the engineering content, recorded while composing."""
    checks: list[dict] = []
    f = sheet.facts

    def add(name, ok, detail="", level="ERROR"):
        checks.append({"check": name, "ok": bool(ok), "level": level, "detail": str(detail)[:200]})

    add("ALIGNMENT_LEFT_TO_RIGHT", f.get("chainage_rises_right", True), "")
    grades = f.get("gradient") or []
    add("GRADIENT_SHOWN", bool(grades), "no written gradient covers this chainage")
    for g in grades:
        segs = g["segments"]
        ref = g["chainage_used"]
        add(f"GRADIENT_BEFORE_{g['kind']}_{g['line']}", any(s["start"] < ref for s in segs), "", "WARNING")
        add(f"GRADIENT_AFTER_{g['kind']}_{g['line']}", any(s["end"] > ref for s in segs), "", "WARNING")
        written = [s for s in segs if s["written"]]
        add(
            f"GRADIENT_WRITTEN_{g['kind']}_{g['line']}",
            len(written) == len(segs),
            f"{len(segs) - len(written)} segment(s) unwritten",
            "WARNING",
        )
        conflicts = sorted({c for s in segs for c in s["checks"] if c.startswith(("POSTS_DISAGREE", "DIRECTION_DIFFERS"))})
        add(f"GRADIENT_CONSISTENT_{g['kind']}_{g['line']}", not conflicts, conflicts[:3], "WARNING")
    add("LEVELS_SHOWN", bool(f.get("levels_written") or f.get("levels_derived")), "", "WARNING")
    add("SYMBOL_FROM_SOURCE", f.get("symbol_source") != "TEMPLATE_MARKER", "drawn by template", "INFO")
    add("TRACKS_RUN_ALONG_SHEET", track_lines_across(sheet) == 0, track_lines_across(sheet))
    add("ZOOM_IN_RANGE", 100 <= 2 * sheet.half_window <= 1500, f"{2 * sheet.half_window:.0f} m at 1:{sheet.scale}")
    add("CURVE_DETAILS_SHOWN", not f.get("on_curve") or bool(f.get("curves")), "", "WARNING")
    add("LABEL_CLEAR_OF_LINES", not f.get("label_lines_crossed"), f.get("label_lines_crossed"), "WARNING")
    add("NO_LABELS_LEFT_OUT", not f.get("band_labels_moved_to_record"), f.get("band_labels_moved_to_record", [])[:3], "WARNING")
    add("IDENTIFIED", bool(b.bridge_id), "no number written", "WARNING")
    add("CHAINAGE_KNOWN", b.chainage is not None, "", "ERROR")
    add(
        "DETECTION_CONFIRMED",
        b.review_status in ("AUTO_CONFIRMED", "USER_CONFIRMED", "USER_MODIFIED"),
        b.review_status,
        "WARNING",
    )
    return checks


def sizes_ok(values: list[float]) -> bool:
    return all(math.isfinite(v) for v in values)
