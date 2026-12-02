"""The vision model reads each curve's data box, and what it read is set against what the engine parsed.

A curve's box can stand far from the track, outside what a section view shows, so every box gets its own close view, turned
so its text reads level. The model sees the picture and the text rows inside it and says which rows make up the box; those
rows are read with the engine's own patterns and compared field by field. The model only reports: a row it names must be
written in the drawing or it is discarded, and nothing here changes a key plan except as a suggestion to accept.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import shapely

from .engdata import Curve, curve_numbers, parse_curve_rows
from .frame import Frame
from .pipeline import Session, default_cache
from .readings import box_key, summarise_boxes
from .render import render_frame
from .subdoc import SubdocBuilder

ALONG_H = 30.0  # the view runs this many text heights either side of the heading...
BELOW_H = 26.0  # ...this far below it (the engine reads 20 below, so a row it missed would show)...
ABOVE_H = 6.0  # ...and a little above
PAGE_W_MM = 210.0
DPI = 130
RENDER_VERSION = "1"  # change it when the view changes, so a reading made on the old one is not taken for the new

PROMPT = """You are reading one data box from a railway plan. It describes a curve. Its heading gives the curve number,
written like "C.NO.<n>", and each row below gives one element of the curve: radius, degree, deflection angle, tangent
length, curve length, transition length, super-elevation, speed. Rows may stand in one column or two. A red box describes a
curve of the proposed track and a black box one of the existing track. Other writing may be near the box: leave it out.

Text rows the drawing holds inside this view, numbered:
{rows}

Answer with JSON only:
{{"number": "the number written in the heading, as written after C.NO.",
"kind": "EXG for a black box, PRO for a red box, null if you cannot tell",
"rows": ["each element of the box as its own string, exactly as written, e.g. R = <value>"],
"notes": "one sentence"}}
Copy every string exactly as written. Leave out anything you are unsure of. Never make up a value."""


def _norm(s) -> str:
    return re.sub(r"\s+", "", str(s)).upper()


def _line_mids(session: Session) -> np.ndarray:
    mids = getattr(session, "_line_mids", None)
    if mids is None:
        mids = np.array([ln.mid for ln in session.analysis.lines], dtype=float).reshape(-1, 2)
        session._line_mids = mids
    return mids


def heading_of(session: Session, curve: Curve):
    """The text row the engine took as this curve's heading: the nearest row to where it recorded the curve."""
    d = np.hypot(*(_line_mids(session) - np.array([curve.x, curve.y])).T)
    i = int(d.argmin())
    return session.analysis.lines[i] if d[i] < 1e-3 else None


def box_frame(session: Session, curve: Curve) -> Frame | None:
    head = heading_of(session, curve)
    if head is None:
        return None
    h = head.height
    return Frame([curve.x, curve.y], head.rotation, -ALONG_H * h, -BELOW_H * h, ALONG_H * h, ABOVE_H * h, "alignment")


def rows_in_view(session: Session, fr: Frame) -> list[str]:
    """The text inside the view, in reading order: the rows the model may quote."""
    poly = shapely.Polygon(fr.corners_wcs())
    mids = _line_mids(session)
    inside = np.flatnonzero(shapely.contains_xy(poly, mids[:, 0], mids[:, 1]))
    loc = fr.to_local(mids[inside]) if len(inside) else np.empty((0, 2))
    order = sorted(range(len(inside)), key=lambda k: (-round(float(loc[k, 1]), 1), float(loc[k, 0])))
    rows, seen = [], set()
    for k in order:
        t = session.analysis.lines[int(inside[k])].text.strip()
        if t and t not in seen:
            seen.add(t)
            rows.append(t)
    return rows


def render(session: Session, fr: Frame) -> bytes:
    builder = SubdocBuilder(session.model)
    try:
        doc, _ = builder.load(session.entities_in(fr))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b.png"
            page = (PAGE_W_MM, PAGE_W_MM * fr.height / fr.width)
            render_frame(doc, fr, {"png": path}, dpi=DPI, page_mm=page)
            return path.read_bytes()
    finally:
        builder.close()


def check_box(data: dict, rows: list[str], source: dict) -> tuple[dict | None, int]:
    """Keep only what is written: each row the model names must be a row of the drawing, and the number must head a box
    there. The fields are read from the rows with the engine's own patterns, so the two readings can be compared."""
    pool = [_norm(r) for r in rows]

    def written(v) -> bool:
        n = _norm(v)
        if len(n) < 2:
            return False
        pat = re.compile(r"(?<![0-9.])" + re.escape(n) + r"(?![0-9.])")
        return any(pat.search(r) for r in pool)

    asked = [str(r) for r in data.get("rows") or [] if r]
    kept = [r for r in asked if written(r)]
    dropped = len(asked) - len(kept)
    fields = parse_curve_rows(kept, source)
    number = str(data.get("number") or "").strip()
    if number not in curve_numbers(rows, source):
        named = curve_numbers(kept, source)
        number = next(iter(named)) if len(named) == 1 else ""
    if not number or not fields:
        return None, dropped + 1
    kind = str(data.get("kind") or "").strip().upper()
    found = {"number": number, "kind": kind if kind in ("EXG", "PRO") else None, "fields": fields, "rows": kept}
    return found, dropped


def compare_box(curve: Curve, found: dict | None) -> dict:
    """The model's reading of a box against the engine's, field by field. A row the model did not copy says nothing about
    the engine; a value that differs, or one only the model read, is a difference. Which curve a box belongs to is another
    matter: a view can hold two headings, so a number or colour read differently is noted, not counted as a difference."""
    if found is None:
        return {"status": "UNREAD", "issues": [], "attribution": [], "confirmed": [], "unconfirmed": sorted(curve.fields)}
    attribution: list[dict] = []
    if found["number"] != curve.number:
        attribution.append({"field": "number", "engine": curve.number, "model": found["number"]})
    if found["kind"] and found["kind"] != curve.kind:
        attribution.append({"field": "kind", "engine": curve.kind, "model": found["kind"]})
    issues: list[dict] = []
    confirmed: list[str] = []
    for name, theirs in sorted(found["fields"].items()):
        ours = curve.fields.get(name)
        if ours is not None and _norm(ours) == _norm(theirs):
            confirmed.append(name)
        else:
            issues.append({"field": name, "engine": ours, "model": theirs})
    return {
        "status": "DIFFERS" if issues else "AGREE",
        "issues": issues,
        "attribution": attribution,
        "confirmed": confirmed,
        "unconfirmed": sorted(set(curve.fields) - set(confirmed) - {i["field"] for i in issues}),
    }


def recheck_boxes(session: Session, stored: dict) -> list[dict]:
    """Set what the model read earlier against the engine's reading as it stands now, without asking the model again."""
    by_key = {box_key(c.number, c.kind, c.x, c.y): c for c in session.composer.eng.curves}
    out = []
    for key, r in stored.items():
        curve = by_key.get(key)
        out.append(r if curve is None or r.get("status") != "READ" else {**r, "compare": compare_box(curve, r.get("found"))})
    return out


def _record(curve: Curve, status: str, **more) -> dict:
    return {
        "key": box_key(curve.number, curve.kind, curve.x, curve.y),
        "number": curve.number,
        "kind": curve.kind,
        "status": status,
        **more,
    }


def analyse_boxes(
    session: Session,
    curves: list[Curve],
    client=None,
    cache: Path | None = None,
    progress=print,
    workers: int = 1,
    on_result=None,
) -> list[dict]:
    """Read every box. Pictures and rows are made one at a time (drawing is not thread safe); the model is asked in
    parallel. `on_result` is called with all results so far after each box."""
    from . import vlm

    client = client or vlm._client()
    if client is None:
        raise RuntimeError("NVIDIA_API_KEY is not set")
    source = session.profile.source.get("curve")
    if not source:
        raise RuntimeError("the profile has no curve patterns, so there is nothing to compare with")
    session.composer  # noqa: B018  built once here, before threads share it
    folder = (cache or default_cache()) / "curveboxes" / session.model.sha256[:16]
    folder.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    results: list[dict] = []
    done = [0]

    def keep(r: dict) -> None:
        with lock:
            results.append(r)
            done[0] += 1
            progress(f"curve box {done[0]}/{len(curves)} C.NO.{r['number']} {r['kind']}: {r['status']}{_why(r)}")
            if on_result:
                on_result(list(results))

    def one(curve: Curve) -> None:
        with lock:
            fr = box_frame(session, curve)
            rows = rows_in_view(session, fr) if fr is not None else []
        if fr is None:
            keep(_record(curve, "NOT_LOCATED"))
            return
        prompt = PROMPT.format(rows="\n".join(f"{k}: {r}" for k, r in enumerate(rows)) or "(none)")
        where = f"{RENDER_VERSION}|{box_key(curve.number, curve.kind, curve.x, curve.y)}|{ALONG_H},{BELOW_H},{ABOVE_H},{DPI}|"
        file = folder / f"{hashlib.sha256((where + prompt + vlm._model()).encode()).hexdigest()[:32]}.json"
        if file.exists():
            raw, origin = json.loads(file.read_text("utf-8")), "cache"
        else:
            try:
                with lock:  # drawing is not thread safe
                    image = render(session, fr)
                try:
                    raw = vlm._json(vlm.ask_images(client, [image], prompt))
                except ValueError:
                    raw = vlm._json(
                        vlm.ask_images(client, [image], prompt + "\nReply with one JSON object and nothing else.", seed=43)
                    )
            except Exception as exc:  # one box failing leaves the rest standing
                keep(_record(curve, f"MODEL_FAILED {type(exc).__name__}"))
                return
            file.write_text(json.dumps(raw), "utf-8")
            origin = "model"
        found, dropped = check_box(raw, rows, source)
        keep(_record(curve, "READ", source=origin, found=found, discarded=dropped, compare=compare_box(curve, found)))

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(one, curves))
    return sorted(results, key=lambda r: r["key"])


def _why(r: dict) -> str:
    if r["status"] != "READ":
        return ""
    c = r["compare"]
    return f" ({c['status'].lower()}; {len(c['confirmed'])} field(s) confirmed, {len(c['issues'])} difference(s)) [{r['source']}]"


def save_boxes(root: Path, results: list[dict]) -> Path:
    """Write the readings into curve-review.json, over whatever was read before."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / "curve-review.json"
    old = json.loads(path.read_text("utf-8")) if path.is_file() else {}
    for r in results:
        old[r["key"]] = r
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(old, indent=1), "utf-8")
    tmp.replace(path)
    return path


def suggestions_from_boxes(session: Session, results: list[dict]) -> dict[str, list[dict]]:
    """A box the model read differently becomes a suggestion on each bridge that stands on that curve."""
    from .kpconfig import new_suggestion
    from .refplan import val

    out: dict[str, list[dict]] = {}
    for r in results:
        if r.get("status") != "READ" or r["compare"]["status"] != "DIFFERS":
            continue
        for b in session.bridges:
            if b.chainage is None:
                continue
            if not any(
                box_key(c.number, c.kind, c.x, c.y) == r["key"] and c.start is not None and c.start <= b.chainage <= c.end
                for c in session.composer.eng.curves
            ):
                continue
            for issue in r["compare"]["issues"]:
                current = val(session.kp_config(b).get("curve", {}).get("fields", {}).get(issue["field"]), None)
                out.setdefault(b.key, []).append(
                    new_suggestion(
                        f"curve.fields.{issue['field']}",
                        current,
                        issue["model"],
                        f"curve box reading: C.NO.{r['number']} {issue['field']} reads {issue['model']}, "
                        f"the engine read {issue['engine']}",
                        0.5,
                    )
                )
    return out


def record_boxes(session: Session, root: Path, results: list[dict]) -> dict:
    """Keep the readings with the run, and hand each bridge the suggestions that concern it."""
    save_boxes(root, results)
    session.load_configs(root)
    added = 0
    for key, sugs in suggestions_from_boxes(session, results).items():
        cfg = session.kp_config(session.bridge(key))
        known = {(x["field"], json.dumps(x["value"])) for x in cfg.get("suggestions", [])}
        for sg in sugs:
            if (sg["field"], json.dumps(sg["value"])) not in known:
                cfg.setdefault("suggestions", []).append(sg)
                added += 1
        session.kp_saved[key] = cfg
    session.save_configs(root)
    return {**summarise_boxes(results), "suggestions_added": added}
