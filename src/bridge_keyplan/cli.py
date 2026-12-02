"""Command line: inspect a new drawing, detect, export, serve the review page."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from .pipeline import DEFAULT_FORMATS, export_all, load_session


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("dxf", help="source DXF, opened read-only")
    p.add_argument("--profile", help="profile JSON for a different drawing convention")
    p.add_argument("--overrides", help="corrections JSON from a previous review")


def cmd_inspect(a) -> int:
    s = load_session(a.dxf, a.profile, a.overrides)
    m, an = s.model, s.analysis
    print(f"DXF {m.version}, {len(m.ent_handle):,} entities, {m.n_prims:,} primitives, {len(m.texts):,} texts")
    print(f"{len(m.layers)} layers")
    sc = an.scale
    if sc["units_per_chainage"]:
        units = sc["units_per_chainage"]
        print(f"Scale: 1 chainage unit = {units:.5f} drawing units from {sc['samples']} pairs")
        print(f"Header $INSUNITS={sc['insunits']}")
    else:
        print(f"Scale could not be measured ($INSUNITS={sc['insunits']})")
    print("Alignments found:")
    for c in an.summary["alignments"]:
        print(f"  {c['length']:>11,.0f}  {c['labels']:>4} labels  {c['layer']}")
    print(f"Structures: {len(s.bridges)}  " + ", ".join(f"{k}={v}" for k, v in Counter(b.kind for b in s.bridges).most_common()))
    print(f"Auto-confirmed {an.summary['auto_confirmed']}, needs review {an.summary['needs_review']}")
    print("Label shapes with a chainage that were NOT read as structures (check these on a new convention):")
    for c in an.conventions[: a.top]:
        print(f"  {c['count']:>5}  {c['shape']}")
    return 0


def cmd_detect(a) -> int:
    t = time.time()
    s = load_session(a.dxf, a.profile, a.overrides)
    print(f"{len(s.bridges)} structures in {time.time() - t:.0f} s")
    if a.json:
        Path(a.json).write_text(json.dumps([b.to_dict() for b in s.bridges], indent=1), "utf-8")
        print(a.json)
    for b in s.bridges[: a.top]:
        ch = "-" if b.chainage is None else f"{b.chainage:g}"
        print(f"{b.key:<24} {ch:>11} {b.kind or '':<12} {b.confidence:.2f} {b.review_status:<15} {' '.join(b.warnings)[:60]}")
    return 0


def cmd_export(a) -> int:
    s = load_session(a.dxf, a.profile, a.overrides)
    if a.ai:
        from .vlm import review_session

        print(review_session(s, limit=a.ai_limit))
    formats = tuple(f.strip() for f in a.formats.split(","))
    only = [k.strip() for k in a.only.split(",")] if a.only else None
    r = export_all(
        s,
        Path(a.out),
        formats=formats,
        orientation=a.orientation,
        only=only,
        workers=a.workers,
        theme=a.theme,
        dpi=a.dpi,
        replace=a.replace,
        mode=a.mode,
    )
    print(json.dumps(r["summary"], indent=1)[:1500])
    print(r["root"])
    return 0 if r["summary"]["extracts_failed"] == 0 else 2


def cmd_sheets(a) -> int:
    """List the sheets of a drawing; with --sheet, cut that sheet and each of its parts out as DXF files, draw them, and
    with --keyplans run the key plan extractor on that sheet alone."""
    from .dxfview import DxfView
    from .pipeline import drawing_id, open_model
    from .sheets import coverage, entities_by_part, entities_in, find_sheets, load_words, segment_sheet, write_dxf

    model = open_model(a.dxf)
    view = DxfView(model)
    sheets = find_sheets(view, load_words(a.words) if a.words else None)
    print(f"{len(sheets)} sheet(s) in {Path(a.dxf).name}")
    for s in sheets:
        width, height = s.box[2] - s.box[0], s.box[3] - s.box[1]
        print(f"  sheet {s.number or s.index:>3}  {s.content:>7,} items  frame {width:,.0f} x {height:,.0f}")
    if a.sheet is None:
        return 0
    sheet = next((s for s in sheets if a.sheet in (s.number, str(s.index))), None)
    if sheet is None:
        print(f"no sheet {a.sheet}; the sheets are numbered " + ", ".join(str(s.number or s.index) for s in sheets))
        return 1
    folder = Path(a.out) / drawing_id(model) / f"sheet_{sheet.number or sheet.index}"
    folder.mkdir(parents=True, exist_ok=True)
    words = load_words(a.words) if a.words else load_words()
    parts = segment_sheet(view, sheet, words)
    reach = 0.001 * (sheet.box[2] - sheet.box[0])
    cut = folder / f"sheet_{sheet.number or sheet.index}.dxf"
    srcs = entities_in(view, sheet.box, reach)
    print(f"sheet {sheet.number or sheet.index}: {len(srcs):,} entities -> {cut} ({write_dxf(model, srcs, cut) / 1e6:.1f} MB)")
    record = {"sheet": sheet.number or sheet.index, "box": sheet.box, "drawing_area": sheet.inner, "file": cut.name, "parts": []}
    for k, (part, ids) in enumerate(zip(parts, entities_by_part(view, parts), strict=True), 1):
        name = f"part_{k}_{part.kind.replace('+', '_')}"
        size = write_dxf(model, ids, folder / f"{name}.dxf")
        print(f"  part {k}: {part.label:36s} {part.items:>6,} items  {len(ids):>5,} entities  {size / 1e6:.2f} MB")
        record["parts"].append(
            {
                "number": k,
                "kind": part.kind,
                "label": part.label,
                "box": [float(v) for v in part.box],
                "items": part.items,
                "entities": len(ids),
                "file": f"{name}.dxf",
                "evidence": part.evidence,
            }
        )
    record["coverage"] = coverage(view, sheet, parts)
    print(f"the parts hold {record['coverage']['share']:.1%} of what is visible in the sheet")
    (folder / "parts.json").write_text(json.dumps(record, indent=1, default=float), "utf-8")
    if not a.no_pictures:
        from .sheetviz import draw_overview, draw_part, draw_sheet

        draw_overview(view, sheets, sheet.index, folder / "all_sheets.png")
        draw_sheet(view, sheet, parts, folder / "sheet_parts.png")
        for k, part in enumerate(parts, 1):
            draw_part(view, part, folder / f"part_{k}_{part.kind.replace('+', '_')}.png")
        print(f"pictures in {folder}")
    if not a.keyplans:
        return 0
    # a long section carries its own copy of every structure label and a straight frame line the labels point at, so the
    # extractor reads the plan alone: that is where the track is
    plans = [(part, k) for k, part in enumerate(parts, 1) if part.kind == "plan"]
    if plans:
        part, k = max(plans, key=lambda t: t[0].items)
        source = folder / f"part_{k}_plan.dxf"
        print(f"the extractor reads the plan (part {k}), not the long section")
    else:
        source = cut
        print("no plan was found in the sheet, so the extractor reads all of it")
    session = load_session(str(source), a.profile, None)
    r = export_all(session, folder / "keyplans", replace=True)
    print(
        json.dumps(
            {
                k: r["summary"][k]
                for k in ("unique_structures", "auto_confirmed", "needs_review", "extracts_ok", "extracts_failed")
            }
        )
    )
    print(r["root"])
    return 0 if r["summary"]["extracts_failed"] == 0 else 2


def _review_curves(s, root: Path, around: str | None = None, workers: int = 1, recheck: bool = False) -> dict | None:
    """The vision model reads each curve box and the readings are set against the engine's."""
    from .curveboxes import analyse_boxes, recheck_boxes, record_boxes, save_boxes

    if recheck:
        path = root / "curve-review.json"
        if not path.is_file():
            print(f"{path} does not exist: read the curve boxes first")
            return None
        summary = record_boxes(s, root, recheck_boxes(s, json.loads(path.read_text("utf-8"))))
        print(json.dumps(summary, indent=1))
        return summary
    curves = s.composer.eng.curves
    if around:
        b = s.bridge(around)
        if b is None or b.chainage is None:
            print(f"no bridge {around} with a chainage")
            return None
        curves = [c for c in s.composer._curves_near(b, 0.0)]
    print(
        f"{len(curves)} curve box(es) to read, about {len(curves) * 45 / 60 / max(1, workers):.0f} minutes at roughly 45 s each"
    )
    results = analyse_boxes(s, curves, workers=workers, on_result=lambda rs: save_boxes(root, rs))
    summary = record_boxes(s, root, results)
    print(json.dumps(summary, indent=1))
    print(root / "curve-review.json")
    return summary


def cmd_sections(a) -> int:
    from .pipeline import drawing_id
    from .sections import SECTION_M, analyse, record, save_readings, section_of

    s = load_session(a.dxf, a.profile, a.overrides)
    root = Path(a.out) / drawing_id(s.model)
    if a.curves_only:
        return 0 if _review_curves(s, root, a.around, a.workers, a.recheck) is not None else 2
    if a.around:
        b = s.bridge(a.around)
        if b is None or b.chainage is None:
            print(f"no bridge {a.around} with a chainage")
            return 2
        i = section_of(b.chainage)
        indices = list(range(i - a.context, i + a.context + 1))
    elif a.bridges:
        # every section that holds a structure; the stretches between bridges are not read
        indices = sorted({section_of(b.chainage) for b in s.bridges if b.chainage is not None})
    else:
        if a.start is None or a.end is None:
            print("give --from and --to, --around or --bridges")
            return 2
        indices = list(range(section_of(a.start), section_of(a.end) + 1))
    minutes = len(indices) * 50 / 60 / max(1, a.workers)
    print(
        f"{len(indices)} section(s) of {SECTION_M:g} m; about {minutes:.0f} minutes at roughly 50 s each, {a.workers} at a time"
    )
    results = analyse(s, indices, workers=a.workers, on_result=lambda rs: save_readings(root, rs))  # kept as it goes
    summary = record(s, root, results)
    print(json.dumps(summary, indent=1))
    print(root / "section-review.json")
    if a.curves:
        _review_curves(s, root, None, a.workers)
    return 0


def cmd_audit(a) -> int:
    from .audit import audit_run, load_rules, render_brief, resolve_run, write_audit

    root = resolve_run(a.run)
    report = audit_run(root, load_rules(a.rules))
    jpath, mpath = write_audit(root, report)
    print(render_brief(report))
    print(mpath)
    print(jpath)
    return 0 if report["headline"]["tiers"]["failed"] == 0 else 2


def cmd_serve(a) -> int:
    import uvicorn

    from .server import create_app

    app = create_app(a.dxf, a.profile, a.overrides, Path(a.out))
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bridge-keyplan", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inspect", help="what the drawing holds and which label shapes were not recognised")
    _common(p)
    p.add_argument("--top", type=int, default=25)
    p.set_defaults(func=cmd_inspect)
    p = sub.add_parser("detect", help="list the structures found")
    _common(p)
    p.add_argument("--json")
    p.add_argument("--top", type=int, default=40)
    p.set_defaults(func=cmd_detect)
    p = sub.add_parser("export", help="write key plans, index, manifest and review report")
    _common(p)
    p.add_argument("--out", default="output")
    p.add_argument("--formats", default=",".join(DEFAULT_FORMATS))
    p.add_argument("--orientation", choices=("original", "alignment"))
    p.add_argument("--only", help="comma separated bridge keys")
    p.add_argument("--workers", type=int)
    p.add_argument("--theme", choices=("light", "dark"), default="light")
    p.add_argument("--dpi", type=int, default=220)
    p.add_argument("--replace", action="store_true", help="write over an existing run of this drawing")
    p.add_argument("--mode", choices=("keyplan", "crop"), default="keyplan", help="composed key plan, or the raw cropped extract")
    p.add_argument("--ai", action="store_true", help="ask the vision model about review items (sends crops to NVIDIA)")
    p.add_argument("--ai-limit", type=int, default=20)
    p.set_defaults(func=cmd_export)
    p = sub.add_parser("sections", help="the vision model reads the line section by section, with neighbours as context")
    _common(p)
    p.add_argument("--from", dest="start", type=float, help="first chainage")
    p.add_argument("--to", dest="end", type=float, help="last chainage")
    p.add_argument("--around", help="a bridge key: read its section and the sections either side")
    p.add_argument(
        "--bridges",
        action="store_true",
        help="read every section that holds a structure",
    )
    p.add_argument("--context", type=int, default=1, help="with --around: sections each side")
    p.add_argument("--workers", type=int, default=1, help="sections read at once, in unbroken stretches; the model is the wait")
    p.add_argument("--curves", action="store_true", help="afterwards read every curve box too and compare it with the engine's")
    p.add_argument(
        "--curves-only", action="store_true", help="read the curve boxes only (with --around: those under that bridge)"
    )
    p.add_argument(
        "--recheck", action="store_true", help="with --curves-only: set the boxes read earlier against the engine as it is now"
    )
    p.add_argument("--out", default="output/v3")
    p.set_defaults(func=cmd_sections)
    p = sub.add_parser("audit", help="judge a finished run: what is validated, what is missing, how the engine did")
    p.add_argument("run", help="a run folder, or an output folder holding runs (the newest is taken)")
    p.add_argument("--rules", help="your own audit rules (see profiles/audit.json)")
    p.set_defaults(func=cmd_audit)
    p = sub.add_parser("sheets", help="find the sheets of a drawing; cut one out, with its parts, as DXF files of its own")
    p.add_argument("dxf", help="source DXF, opened read-only")
    p.add_argument("--sheet", help="the sheet to cut out, by the number the drawing writes on it")
    p.add_argument("--out", default="output/sheets")
    p.add_argument("--words", help="your own sheet words (see profiles/sheets.json)")
    p.add_argument("--no-pictures", action="store_true")
    p.add_argument("--keyplans", action="store_true", help="then run the key plan extractor on that sheet alone")
    p.add_argument("--profile", help="profile JSON for the key plan extractor, for a different drawing convention")
    p.set_defaults(func=cmd_sheets)
    p = sub.add_parser("serve", help="review page and API")
    p.add_argument("dxf", nargs="?", help="open this drawing at start; otherwise upload one on the page")
    p.add_argument("--profile")
    p.add_argument("--overrides")
    p.add_argument("--out", default="output")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8791)
    p.set_defaults(func=cmd_serve)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
