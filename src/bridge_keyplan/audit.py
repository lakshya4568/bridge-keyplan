"""An audit of a finished run: what was found, how far each key plan can be trusted, what is still missing, and how an
independent reading of the drawing sets against the engine's.

It reads the run folder alone (manifest, index, review report, section readings, configuration), so it works on the output
of any drawing, at any time, without the drawing. What counts as a gap, and in what words, is in profiles/audit.json.

A key plan is put in one of four tiers by what is wrong with it, worst first:
  failed            a hard check failed, or the export did
  needs_data        nothing failed, but something is missing or doubtful
  ready_to_confirm  every check passed; only inferred values wait for a person
  confirmed         every check passed and a person confirmed the inferred values
The engine can reach "ready_to_confirm" on its own. "confirmed" is a person's act and is never claimed for them.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from importlib import resources
from pathlib import Path

from . import __version__
from .readings import SECTION_M, agreement, summarise, summarise_boxes

TIERS = ("failed", "needs_data", "ready_to_confirm", "confirmed")
TURN_CLASSES = ("straight", "gentle curve", "clear bend", "sharp turn")
SEVERITY_ORDER = {"critical": 0, "review": 1, "confirm": 2, "info": 3}


def load_rules(path: str | Path | None = None) -> dict:
    if path:
        return json.loads(Path(path).read_text("utf-8"))
    return json.loads(resources.files("bridge_keyplan.profiles").joinpath("audit.json").read_text("utf-8"))


def resolve_run(path: str | Path) -> Path:
    """A run folder, or an output folder holding runs (the newest is taken)."""
    path = Path(path)
    if (path / "manifest.json").is_file():
        return path
    runs = sorted(path.glob("*/manifest.json"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise FileNotFoundError(f"no run with a manifest.json in {path}")
    return runs[-1].parent


def _read(path: Path, problems: list[str]):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        problems.append(f"{path.name} could not be read: {exc}")
        return None


def turn_class(turn: float | None, limits: dict) -> str | None:
    if turn is None:
        return None
    if turn < limits["straight_deg"]:
        return "straight"
    if turn < limits["bend_deg"]:
        return "gentle curve"
    if turn < limits["sharp_deg"]:
        return "clear bend"
    return "sharp turn"


def _role(check: str, level: str, rules: dict) -> str:
    return rules["roles"].get(check) or rules["level_roles"].get(level, "data")


def _gap(code: str, role: str, detail: str, rules: dict) -> dict:
    words = rules["gaps"].get(code, {})
    return {
        "code": code,
        "role": role,
        "severity": rules["severity_of_role"][role],
        "title": words.get("title", code.replace("_", " ").capitalize()),
        "detail": str(detail)[:240],
        "action": words.get("action", "Look at the sheet and at the drawing round this bridge."),
    }


def _seen_by_reading(results: list[dict], detected: dict[str, dict]) -> dict[str, bool]:
    """Bridge key -> whether the model listed it, for bridges in sections it read."""
    by_section = {r["index"]: r for r in results if r.get("status") == "READ"}
    seen: dict[str, bool] = {}
    for key, b in detected.items():
        ch, bid = b.get("chainage"), b.get("bridge_id")
        r = by_section.get(int(ch // SECTION_M)) if ch is not None else None
        if r is None or not bid:
            continue
        if bid in r["compare"]["agree"]:
            seen[key] = True
        elif bid in r["compare"]["engine_only"]:
            seen[key] = False
    return seen


def _record(ex: dict, det: dict, cfg: dict | None, seen: bool | None, boxes: dict, rules: dict) -> dict:
    lim = rules["limits"]
    facts = ex.get("facts") or {}
    checks = ex.get("checks") or []
    gaps: list[dict] = []
    ok_by_name = {c["check"]: bool(c["ok"]) for c in checks}
    failing = {c["check"] for c in checks if not c["ok"]}
    implied = rules.get("implied_by", {})
    also: dict[str, list[str]] = defaultdict(list)
    for c in checks:
        if c["ok"]:
            continue
        root = implied.get(c["check"])
        if root in failing:
            also[root].append(c["check"])  # a consequence is told under its cause, not as a gap of its own
            continue
        gaps.append(_gap(c["check"], _role(c["check"], c["level"], rules), c.get("detail", ""), rules))
    for g in gaps:
        if g["code"] in also:
            g["also"] = also[g["code"]]
            g["detail"] = f"{g['detail']} (and so: {', '.join(also[g['code']])})"[:240]
    if not ex.get("ok", True) and not any(g["severity"] == "critical" for g in gaps):
        gaps.append(_gap("EXPORT_FAILED", "hard", ", ".join(ex.get("errors") or []), rules))

    turn = facts.get("track_turn_deg")
    table = bool(facts.get("curve_drawn"))
    near = facts.get("curves_near") or []
    bent = turn is not None and turn >= lim["bend_deg"]
    if bent and not table:
        nearest = f"; the nearest curve the drawing describes is C.NO.{near[0]['number']}" if near else ""
        gaps.append(_gap("CURVE_BEND_NO_TABLE", "data", f"the track turns {turn:.0f} degrees across the sheet{nearest}", rules))
    reading = None
    for c in near:
        box = boxes.get(c.get("box")) if c.get("on") else None
        if box is None:
            continue
        status = box.get("compare", {}).get("status") if box.get("status") == "READ" else "UNREAD"
        reading = {"AGREE": "agrees", "DIFFERS": "differs"}.get(status, "unread")
        if status == "DIFFERS":
            said = "; ".join(f"{i['field']}: engine {i['engine']}, reading {i['model']}" for i in box["compare"]["issues"][:4])
            gaps.append(_gap("CURVE_DETAILS_DISPUTED", "data", f"C.NO.{c['number']} {said}", rules))
        break
    confidence = det.get("confidence")
    if det.get("review_status") == "NEEDS_REVIEW" or (confidence is not None and confidence < lim["low_confidence"]):
        why = ", ".join(det.get("warnings") or []) or f"confidence {confidence}"
        gaps.append(_gap("LOW_CONFIDENCE", "data", why, rules))
    if seen is False:
        gaps.append(_gap("NOT_SEEN_IN_READING", "data", "the section was read and this bridge was not listed", rules))
    open_n = sum(1 for s in (cfg or {}).get("suggestions", []) if s.get("status") == "open")
    if open_n and "NO_OPEN_SUGGESTIONS" not in {g["code"] for g in gaps}:
        gaps.append(_gap("OPEN_SUGGESTIONS", "confirm", f"{open_n} open", rules))

    gaps.sort(key=lambda g: SEVERITY_ORDER[g["severity"]])  # worst first, in the order found within a severity
    severities = {g["severity"] for g in gaps}
    tier = (
        "failed"
        if "critical" in severities
        else "needs_data"
        if "review" in severities
        else "ready_to_confirm"
        if "confirm" in severities
        else "confirmed"
    )
    items: list[tuple[str, bool]] = []
    for it in rules["items"]:
        if it.get("derived") == "curve":
            if bent or table:
                items.append((it["item"], table))
            continue
        names = [n for n in it["checks"] if n in ok_by_name]
        if names:
            items.append((it["item"], all(ok_by_name[n] for n in names)))
    return {
        "key": ex.get("bridge_key") or ex["key"],
        "label": det.get("label") or ex.get("bridge_key") or ex["key"],
        "kind": det.get("kind"),
        "chainage": det.get("chainage"),
        "tier": tier,
        "completeness": round(sum(1 for _, ok in items if ok) / len(items), 2) if items else None,
        "missing": [name for name, ok in items if not ok],
        "gaps": gaps,
        "curve": {
            "turn_deg": turn,
            "class": turn_class(turn, lim),
            "table": table,
            "number": next((c["number"] for c in near if c.get("on")), None),
            "reading": reading,
            "near": near,
        },
        "detection": {"confidence": confidence, "review_status": det.get("review_status"), "warnings": det.get("warnings", [])},
        "reading": None if seen is None else ("listed" if seen else "not listed"),
        "tracks": facts.get("tracks"),
        "symbol": facts.get("symbol_layout"),
    }


def _check_table(extracts: list[dict], rules: dict) -> list[dict]:
    cap = rules["limits"]["list_cap"]
    rows: dict[str, dict] = defaultdict(lambda: {"passed": 0, "failed": 0, "keys": [], "level": ""})
    for ex in extracts:
        key = ex.get("bridge_key") or ex["key"]
        for c in ex.get("checks") or []:
            r = rows[c["check"]]
            r["level"] = c["level"]
            if c["ok"]:
                r["passed"] += 1
            else:
                r["failed"] += 1
                r["keys"].append(key)
    table = [
        {
            "check": name,
            "level": r["level"],
            "role": _role(name, r["level"], rules),
            "passed": r["passed"],
            "failed": r["failed"],
            "keys": r["keys"][:cap],
        }
        for name, r in rows.items()
    ]
    return sorted(table, key=lambda r: (-r["failed"], r["check"]))


def _gaps_by_code(records: list[dict], cap: int) -> list[dict]:
    agg: dict[str, dict] = {}
    for rec in records:
        for g in rec["gaps"]:
            a = agg.setdefault(
                g["code"],
                {k: g[k] for k in ("code", "severity", "title", "action")} | {"count": 0, "keys": []},
            )
            a["count"] += 1
            if len(a["keys"]) < cap:
                a["keys"].append(rec["key"])
    return sorted(agg.values(), key=lambda a: (SEVERITY_ORDER[a["severity"]], -a["count"], a["code"]))


def _detection(detected: dict[str, dict], summary: dict, review: dict, lim: dict) -> dict:
    rows = list(detected.values())
    confidence: Counter = Counter()
    for b in rows:
        c = b.get("confidence")
        if c is not None:
            confidence["high" if c >= lim["high_confidence"] else "low" if c < lim["low_confidence"] else "medium"] += 1
    chainages = [b["chainage"] for b in rows if b.get("chainage") is not None]
    return {
        "structures": len(rows) or summary.get("unique_structures"),
        "by_kind": dict(Counter(b.get("kind") for b in rows)),
        "with_chainage": len(chainages),
        "chainage_range": [min(chainages), max(chainages)] if chainages else None,
        "review_status": dict(Counter(b.get("review_status") for b in rows)),
        "confidence": dict(confidence),
        "warnings": Counter(w for b in rows for w in b.get("warnings", [])).most_common(10),
        "numbering_gaps": review.get("numbering_gaps") or [],
        "possible_unlabeled": len(review.get("possible_unlabeled") or []),
        "label_rows_read": summary.get("label_rows_read"),
    }


def _curves(records: list[dict], summary: dict, results: list[dict], boxes: dict, rules: dict) -> dict:
    classes: Counter = Counter()
    with_table: Counter = Counter()
    unmeasured = 0
    for rec in records:
        cls = rec["curve"]["class"]
        if cls is None:
            unmeasured += 1
            continue
        classes[cls] += 1
        with_table[cls] += bool(rec["curve"]["table"])
    eng = summary.get("engineering") or {}
    reading = agreement(results) if results else None
    return {
        "sheets_with_curve_table": sum(1 for r in records if r["curve"]["table"]),
        "turn": [{"class": c, "sheets": classes[c], "with_table": with_table[c]} for c in TURN_CLASSES],
        "turn_not_recorded": unmeasured,
        "bend_without_table": [r["key"] for r in records if any(g["code"] == "CURVE_BEND_NO_TABLE" for g in r["gaps"])],
        "table_on_straight": [r["key"] for r in records if r["curve"]["table"] and r["curve"]["class"] == "straight"],
        "drawing": {
            "curve_boxes": eng.get("curves"),
            "boxes_tied_to_a_chainage_range": eng.get("curves_matched"),
            "curve_points": eng.get("curve_points"),
        }
        if eng
        else None,
        "reading": {"curve_points": reading["curve_points"]} if reading else None,
        "boxes_reading": {
            **summarise_boxes(list(boxes.values())),
            "disputed": [
                {"key": k, "number": b["number"], "kind": b["kind"], "issues": b["compare"]["issues"][:6]}
                for k, b in boxes.items()
                if b.get("status") == "READ" and b["compare"]["status"] == "DIFFERS"
            ],
            "bridges_on_a_curve": sum(1 for r in records if r["curve"]["number"] is not None),
            "bridges_with_curve_details_agreed": sum(1 for r in records if r["curve"]["reading"] == "agrees"),
            "bridges_with_curve_details_disputed": sum(1 for r in records if r["curve"]["reading"] == "differs"),
        }
        if boxes
        else None,
    }


def _independent(results: list[dict], records: list[dict], detected: dict[str, dict]) -> dict | None:
    if not results:
        return None
    s = summarise(results)
    wanted = {int(b["chainage"] // SECTION_M) for b in detected.values() if b.get("chainage") is not None}
    read = {r["index"] for r in results if r.get("status") == "READ"}
    return {
        "sections_read": s["read"],
        "sections_not_read": s["failed"],
        "sections_holding_bridges": len(wanted),
        "of_those_read": len(wanted & read),
        "bridges_listed_by_reading": sum(1 for r in records if r["reading"] == "listed"),
        "bridges_not_listed": [r["key"] for r in records if r["reading"] == "not listed"],
        "structures_only_the_model_listed": s["model_only"],
        "rates": agreement(results),
        "discarded_as_not_written": s["discarded"],
        "note": "Agreement between two readers, not proof either is right. Every difference is a place to look.",
    }


def _engine(summary: dict) -> dict | None:
    eng = summary.get("engineering")
    if not eng:
        return None

    def rate(a, b):
        return round(100.0 * a / b, 1) if b else None

    return {
        **{k: v for k, v in eng.items() if k != "lines"},
        "post_completeness_pct": rate(eng.get("posts_complete", 0), eng.get("posts", 0)),
        "grade_arithmetic_agrees_pct": rate(eng.get("segments_levels_agree", 0), eng.get("segments_with_levels", 0)),
        "curve_boxes_tied_pct": rate(eng.get("curves_matched", 0), eng.get("curves", 0)),
    }


def audit_run(root: str | Path, rules: dict | None = None) -> dict:
    root = Path(root)
    rules = rules or load_rules()
    lim = rules["limits"]
    problems: list[str] = []
    manifest = _read(root / "manifest.json", problems)
    if manifest is None:
        raise FileNotFoundError(f"{root} holds no readable manifest.json; export the drawing first")
    detected = {b["key"]: b for b in _read(root / "index" / "bridges.json", problems) or []}
    review = _read(root / "review-report.json", problems) or {}
    readings = _read(root / "section-review.json", problems) or {}
    configs = _read(root / "keyplan-config.json", problems) or {}
    boxes = _read(root / "curve-review.json", problems) or {}
    results = [readings[k] for k in sorted(readings, key=int)]
    seen = _seen_by_reading(results, detected)
    summary = manifest.get("summary", {})
    extracts = manifest["extracts"]

    records = []
    for ex in extracts:
        key = ex.get("bridge_key") or ex["key"]
        records.append(_record(ex, detected.get(key, {}), configs.get(key), seen.get(key), boxes, rules))
    tiers = Counter(r["tier"] for r in records)
    n = len(records)
    validated = tiers["ready_to_confirm"] + tiers["confirmed"]
    scores = [r["completeness"] for r in records if r["completeness"] is not None]
    by_code = _gaps_by_code(records, lim["list_cap"])
    independent = _independent(results, records, detected)
    headline = {
        "structures_found": len(detected) or summary.get("unique_structures"),
        "key_plans": n,
        "tiers": {t: tiers[t] for t in TIERS},
        "validated": validated,
        "validated_pct": round(100.0 * validated / n, 1) if n else None,
        "average_completeness_pct": round(100.0 * sum(scores) / len(scores), 1) if scores else None,
        "gaps_to_work": sum(a["count"] for a in by_code if a["severity"] in ("critical", "review")),
        "curve_boxes_agreement_pct": summarise_boxes(list(boxes.values()))["agreement_pct"] if boxes else None,
        "agreement_with_independent_reading": {k: v["rate"] for k, v in independent["rates"].items()} if independent else None,
    }
    worst = sorted(
        (r for r in records if r["completeness"] is not None),
        key=lambda r: (TIERS.index(r["tier"]), r["completeness"]),
    )[: lim["worst"]]
    return {
        "run": str(root),
        "drawing": (manifest.get("source") or {}).get("path"),
        "sha256": (manifest.get("source") or {}).get("sha256"),
        "tool_version": manifest.get("tool"),
        "audit_version": __version__,
        "generated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "problems": problems,
        "headline": headline,
        "tier_meaning": rules["tiers"],
        "detection": _detection(detected, summary, review, lim),
        "key_plans": {"checks": _check_table(extracts, rules), "worst": [_brief(r) for r in worst]},
        "gaps_by_code": by_code,
        "curves": _curves(records, summary, results, boxes, rules),
        "independent_reading": independent,
        "engine": _engine(summary),
        "bridges": records,
    }


def _brief(rec: dict) -> dict:
    return {k: rec[k] for k in ("key", "label", "tier", "completeness", "missing")} | {
        "gaps": [g["code"] for g in rec["gaps"] if g["severity"] in ("critical", "review")]
    }


def write_audit(root: str | Path, report: dict) -> tuple[Path, Path]:
    root = Path(root)
    jpath, mpath = root / "audit-report.json", root / "AUDIT.md"
    jpath.write_text(json.dumps(report, indent=1, default=str), "utf-8")
    mpath.write_text(render_markdown(report), "utf-8")
    return jpath, mpath


def _pct(v) -> str:
    return "n/a" if v is None else f"{v:g}%"


def _keys(keys: list[str], total: int) -> str:
    more = f" and {total - len(keys)} more" if total > len(keys) else ""
    return ", ".join(keys) + more


def render_markdown(r: dict) -> str:
    h, d = r["headline"], r["detection"]
    out = [f"# Audit of {Path(r['drawing'] or r['run']).name}", ""]
    out.append(
        f"Run `{r['run']}`, audited {r['generated']}. It reads the run's own files; it does not look at the drawing again."
    )
    for p in r["problems"]:
        out.append(f"\n**Problem:** {p}")
    out += ["", "## Headline", "", "| | |", "|---|---|"]
    out.append(f"| Structures found | {h['structures_found']} |")
    out.append(f"| Key plans | {h['key_plans']} |")
    for t in TIERS:
        out.append(f"| {t.replace('_', ' ')} | {h['tiers'][t]} |")
    out.append(f"| Passing every engine check (ready to confirm or confirmed) | {h['validated']} ({_pct(h['validated_pct'])}) |")
    out.append(f"| Average completeness | {_pct(h['average_completeness_pct'])} |")
    if h["agreement_with_independent_reading"]:
        for k, v in h["agreement_with_independent_reading"].items():
            out.append(f"| Agreement with the independent reading: {k.replace('_', ' ')} | {_pct(v)} |")
    out += ["", "What the tiers mean:", ""]
    out += [f"- **{t.replace('_', ' ')}**: {r['tier_meaning'][t]}" for t in TIERS]

    out += ["", "## What is missing", ""]
    if r["gaps_by_code"]:
        out += ["| Severity | Gap | Bridges | What to do |", "|---|---|---|---|"]
        for g in r["gaps_by_code"]:
            out.append(f"| {g['severity']} | {g['title']} | {g['count']} | {g['action']} |")
        out.append("")
        for g in r["gaps_by_code"]:
            if g["severity"] in ("critical", "review"):
                out.append(f"- **{g['title']}** ({g['count']}): {_keys(g['keys'], g['count'])}")
    else:
        out.append("Nothing is missing.")

    out += ["", "## Every check", "", "| Check | Role | Passed | Failed |", "|---|---|---|---|"]
    out += [f"| {c['check']} | {c['role']} | {c['passed']} | {c['failed']} |" for c in r["key_plans"]["checks"]]

    c = r["curves"]
    out += ["", "## Curves", "", f"{c['sheets_with_curve_table']} key plans carry a curve table.", ""]
    if c["turn_not_recorded"] < h["key_plans"]:
        out += ["| Track across the sheet | Sheets | With a curve table |", "|---|---|---|"]
        out += [f"| {t['class']} | {t['sheets']} | {t['with_table']} |" for t in c["turn"]]
        out.append("")
    else:
        out.append("The run did not record how far each track turns; export again to measure it.")
    if c["drawing"]:
        dr = c["drawing"]
        out.append(
            f"The drawing holds {dr['curve_boxes']} curve boxes; {dr['boxes_tied_to_a_chainage_range']} could be tied to a "
            f"chainage range by their written end points; {dr['curve_points']} curve points were read."
        )
    if c["bend_without_table"]:
        out.append(f"Bends with no curve details: {_keys(c['bend_without_table'][:12], len(c['bend_without_table']))}.")
    if c["boxes_reading"]:
        br = c["boxes_reading"]
        out.append(
            f"The vision model read {br['read']} of the {br['boxes']} curve boxes it was shown: {br['agree']} agree with the "
            f"engine's parse, {br['differs']} differ, {br['unread']} could not be compared "
            f"(agreement {_pct(br['agreement_pct'])}). "
            f"{br['fields_confirmed']} fields were confirmed; {br['fields_only_the_model_read']} were read only by the model."
        )
        out.append(
            f"Of {br['bridges_on_a_curve']} bridges on a curve, {br['bridges_with_curve_details_agreed']} have curve details "
            f"confirmed by the reading and {br['bridges_with_curve_details_disputed']} have them disputed."
        )
        for dispute in br["disputed"][:10]:
            said = "; ".join(f"{i['field']}: engine {i['engine']}, reading {i['model']}" for i in dispute["issues"][:3])
            out.append(f"- C.NO.{dispute['number']} ({dispute['kind']}): {said}")
    else:
        out.append("No curve box has been read by the model for this run: `bridge-keyplan sections DXF --curves-only`.")

    ind = r["independent_reading"]
    out += ["", "## Independent reading by the vision model", ""]
    if ind:
        out.append(
            f"{ind['sections_read']} sections read, {ind['of_those_read']} of the {ind['sections_holding_bridges']} that hold "
            f"bridges; {len(ind['sections_not_read'])} not read."
        )
        out.append(
            f"{ind['bridges_listed_by_reading']} bridges were listed by the reading; {len(ind['bridges_not_listed'])} were not."
        )
        for name, v in ind["rates"].items():
            out.append(
                f"- {name.replace('_', ' ')}: {_pct(v['rate'])}  ({', '.join(f'{k} {x}' for k, x in v.items() if k != 'rate')})"
            )
        if ind["structures_only_the_model_listed"]:
            out.append(f"- Structures only the model listed: {', '.join(ind['structures_only_the_model_listed'][:20])}")
        out.append(f"\n{ind['note']}")
    else:
        out.append("Not run for this drawing. `bridge-keyplan sections DXF --bridges` reads every section that holds a bridge.")

    out += ["", "## Detection", ""]
    out.append(f"{d['structures']} structures, {d['with_chainage']} with a chainage. By kind: {d['by_kind']}.")
    out.append(f"The engine's own review status: {d['review_status']}. Confidence: {d['confidence']}.")
    if d["numbering_gaps"]:
        out.append(f"Numbers missing from the sequence (look for these in the drawing): {d['numbering_gaps']}.")
    if d["possible_unlabeled"]:
        out.append(f"{d['possible_unlabeled']} clusters look like structures but carry no label.")
    if d["warnings"]:
        out.append("Most common warnings: " + ", ".join(f"{w} ({n})" for w, n in d["warnings"]) + ".")

    e = r["engine"]
    if e:
        out += ["", "## The engine's own consistency", ""]
        out.append(
            f"Grade posts read complete: {_pct(e['post_completeness_pct'])}. Written grades that agree with the levels: "
            f"{_pct(e['grade_arithmetic_agrees_pct'])}. Curve boxes tied to a chainage range: {_pct(e['curve_boxes_tied_pct'])}."
        )

    out += ["", "## Key plans furthest from complete", ""]
    for w in r["key_plans"]["worst"]:
        done = None if w["completeness"] is None else round(100 * w["completeness"])
        missing = ", ".join(w["missing"]) or "nothing listed"
        out.append(f"- {w['label']} ({w['key']}): {w['tier'].replace('_', ' ')}, {_pct(done)} complete; missing {missing}")
    return "\n".join(out) + "\n"


def render_brief(r: dict) -> str:
    """The few lines worth printing after an export."""
    h = r["headline"]
    t = h["tiers"]
    lines = [
        f"audit: {h['key_plans']} key plans — failed {t['failed']}, needs data {t['needs_data']}, "
        f"ready to confirm {t['ready_to_confirm']}, confirmed {t['confirmed']}; "
        f"{h['validated']} ({_pct(h['validated_pct'])}) pass every engine check",
    ]
    lines += [f"  {g['count']:4d}  {g['severity']:8s} {g['title']}" for g in r["gaps_by_code"][:8]]
    return "\n".join(lines)
