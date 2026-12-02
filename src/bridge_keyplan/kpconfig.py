"""One editable configuration per key plan.

Every value records where it came from: the drawing, the vision model (only once a person accepted it) or the
user. Nothing a user typed is ever replaced by anything else; a value read with doubt is marked for confirmation
rather than guessed. The composer reads only this configuration, so changing one field redraws one plan, with no
new detection.
"""

from __future__ import annotations

import copy
import math
import re
import uuid

from .keyplan import Composer, bridge_length
from .records import Bridge

DRAWING, VLM, USER = "drawing", "vlm", "user"
SCALE_NTS = "NTS"


def _field(value, source: str = DRAWING, confirm: bool = False) -> dict:
    return {"value": value, "source": source, "confirm": confirm}


def _grade_label(v) -> str:
    """As the reference writes it: the '1 in' number first, then R or F."""
    if v is None:
        return ""
    if v.direction == "LEVEL":
        return "LEVEL"
    return f"{v.n:g} {'R' if v.direction == 'RISE' else 'F'}"


LEVEL_RE = re.compile(r"[,;]?\s*\b(?:BL|HFL|FL|RL|RDL|PFL|B\.L|R\.L|H\.F\.L)\b\s*[:=\-]?\s*\d[\d ]*(?:\.\d+)?\s*m?\b", re.I)
IDENTITY_RE = re.compile(r"\bBR\.?\s*NO\.?|\bBRIDGE\s+NO\b", re.I)
SPANLIKE_RE = re.compile(
    r"\d+(?:\.\d+)?\s*[xX×]\s*\d|\b(?:RCC|PSC|PIPE|SLAB|GIRDER|ARCH|BOX|CULVERT|STONE|STEEL|COMPOSITE)\b", re.I
)
NOISE_RE = re.compile(r"\b(?:TTC|TCC|TP-?\d|GP)\b|\bLINE\s+AT\s+CH\b|^\(?(?:UP|DN)\s*LINE\)?$", re.I)
PRO_LEAD_RE = re.compile(r"^\s*(?:PRO\b\.?|PROP\b\.?|PROPOSED|TO\s+BE\b|CONVERTED)", re.I)


def _tidy(text: str) -> str:
    t = LEVEL_RE.sub("", text)
    t = re.sub(r"\s+", " ", t).strip(" ,;")
    return re.sub(r"\s+,", ",", t)


def _row_colours(composer: Composer, b: Bridge) -> list[tuple[str, bool]]:
    """Each label row with whether the drawing wrote it in red, by the colour of the layer it sits on."""
    out = []
    for lid in b.label_row_ids:
        line = composer.an.lines[lid]
        rec = composer.model.texts[line.recs[0]]
        out.append((line.text.strip(), composer.model.layers[rec.layer].color == 1))
    return out or [(t, False) for t in b.label_rows]


def normalise_label(composer: Composer, b: Bridge) -> list[dict]:
    """The bridge's label in the reference's wording, built from what was read rather than copied row for row.

    First row: the existing bridge and its chainage. Then its span, in black. Then what is proposed, in red, ending
    with the proposed chainage. Levels are left out, as in the reference. Nothing is added that the drawing did not say.
    """
    existing: list[str] = []
    proposed: list[str] = []
    for text, red in _row_colours(composer, b):
        if NOISE_RE.search(text) or IDENTITY_RE.search(text):
            continue
        t = _tidy(text)
        if not t or not (SPANLIKE_RE.search(t) or PRO_LEAD_RE.match(t)):
            continue
        pro = red or bool(PRO_LEAD_RE.match(t))
        target = proposed if pro else existing
        if pro:
            t = re.sub(r"^\s*(?:PRO\b\.?|PROP\b\.?|PROPOSED)\s*", "PROP. ", t, flags=re.I)
            if not t.upper().startswith("PROP."):
                t = "PROP. " + t
        # a row that only finishes the one before it (a row ending mid-phrase, continued on the next line) joins it
        if target and not re.match(r"^(?:PROP\.|SPAN)", t, re.I) and re.search(r"AS$|BY$|OF$", target[-1].strip(), re.I):
            target[-1] = f"{target[-1]} {t}"
        else:
            target.append(t)
    inferred = False
    if not proposed and len(existing) >= 2 and all(re.match(r"SPAN", t, re.I) for t in existing[1:]):
        # two SPAN rows and nothing marked proposed: by the drawing's habit the later one is what is proposed;
        # a person is asked to confirm, since nothing in the text says so
        proposed = ["PROP. " + t for t in existing[1:]]
        existing, inferred = existing[:1], True
    rows: list[dict] = []
    if b.bridge_id:
        ident = f"BR.NO.{b.bridge_id}"
        suffix = f" ({b.kind})" if b.kind in ("RUB", "ROB", "LHS") else ""
    else:
        ident, suffix = (b.kind or "STRUCTURE").replace("_", " "), ""
    head = f"C/L OF EXIST. {ident}{suffix}"
    if b.chainage is not None:
        head += f" AT CH: {b.chainage:.3f}"
    rows.append({"text": head, "proposed": False, "confirm": False})
    rows += [{"text": t, "proposed": False, "confirm": False} for t in existing]
    rows += [{"text": t, "proposed": True, "confirm": inferred} for t in proposed]
    if b.chainage_proposed is not None:
        # a proposed chainage far from the existing one is almost always a typing slip in the source: show it, ask
        far = b.chainage is not None and abs(b.chainage_proposed - b.chainage) > 100
        rows.append({"text": f"PROP. AT CH: {b.chainage_proposed:.3f}", "proposed": True, "confirm": far})
    seen, out = set(), []
    for r in rows:
        key = re.sub(r"\s+", "", r["text"]).upper()
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _posts_near(composer: Composer, b: Bridge) -> list[dict]:
    """The grade posts on each line around the bridge: the one before it, the one after, and the one after that."""
    out = []
    rows = composer._grade_rows(b)
    shown_kind: set[str] = set()
    ordered = [r for k in ("EXG", "PRO") for r in rows if r["kind"] == k][:6]
    for row in ordered:
        primary = row["kind"] not in shown_kind  # the first line of each kind is the one drawn; the rest wait to be switched on
        shown_kind.add(row["kind"])
        segs, at = row["segments"], row["at"]
        kind, line = row["kind"], row["line"]
        picks = [("previous", at, True), ("next", at, False), ("following", at + 1, False)]
        for role, i, at_start in picks:
            if not 0 <= i < len(segs):
                continue
            s = segs[i]
            # a post's two arms: the grade arriving at it and the grade leaving it, as that post writes them
            if at_start:
                ch, level = s.start, s.level_start
                before = (segs[i - 1].value_end or segs[i - 1].value) if i > 0 else None
                after = s.value
            else:
                ch, level = s.end, s.level_end
                before = s.value_end or s.value
                after = segs[i + 1].value if i + 1 < len(segs) else None
            flagged = any(c.startswith(("POSTS_DISAGREE", "DIRECTION_DIFFERS")) for c in s.checks)
            out.append(
                {
                    "id": f"{kind}-{line}-{role}".replace(" ", "_"),
                    "kind": kind,
                    "line": line,
                    "role": role,
                    "chainage": _field(ch),
                    "level": _field(level),
                    "before": _field(_grade_label(before), confirm=flagged or before is None),
                    "after": _field(_grade_label(after), confirm=flagged or after is None),
                    "show": primary and role != "following",
                }
            )
    return out


def initial_config(composer: Composer, b: Bridge) -> dict:
    """What the drawing says, before anyone edits it."""
    rows = normalise_label(composer, b)
    stations = composer.stations
    lower = [s for s in stations if b.chainage is not None and s[1] < b.chainage]
    higher = [s for s in stations if b.chainage is not None and s[1] > b.chainage]
    prev = max(lower, key=lambda s: s[1])[0] if lower else ""
    nxt = min(higher, key=lambda s: s[1])[0] if higher else ""
    curves = composer._curves_near(b, 0.0)
    on = [c for c in curves if c.start is not None and c.start <= (b.chainage or -1) <= c.end]
    curve = on[0] if on else None
    return {
        "version": 1,
        "key": b.key,
        "title": [{"text": _field(r["text"], confirm=r["confirm"]), "proposed": r["proposed"]} for r in rows],
        "title_edited": False,
        "title_source": list(b.label_rows),
        # a station's chainage comes from the nearest located bridge, so its order is right but needs a look
        "stations": {
            "previous": {"name": _field(f"{prev} STN" if prev else "", confirm=bool(prev)), "note": _field("", source=USER)},
            "next": {"name": _field(f"{nxt} STN" if nxt else "", confirm=bool(nxt)), "note": _field("", source=USER)},
        },
        "bridge": {
            "id": _field(b.bridge_id or "", confirm=not b.bridge_id),
            "chainage": _field(b.chainage, confirm=b.chainage is None),
            "length_m": _field(bridge_length(b) or None),
        },
        "direction": {"reverse": False, "rotate_deg": 0.0, "instruction": "", "explanation": ""},
        "views": {"plan": {"scale": SCALE_NTS, "boundary": "schematic"}},
        "boundary_mark": _field("", source=USER),
        "grades": _posts_near(composer, b),
        "curve": {
            "show": curve is not None,
            "fields": {k: _field(v) for k, v in (curve.fields if curve else {}).items()},
            "number": _field(curve.number if curve else ""),
            "kind": curve.kind if curve else "",
        },
        "measure": {"track_spacing": True},
        "tracks": {
            "existing": _field("C/L OF EXIST. TRACK", source=USER),
            "proposed": _field("C/L OF PROP. TRACK", source=USER),
        },
        "suggestions": [],
    }


def merge(base: dict, saved: dict | None) -> dict:
    """The fresh reading under whatever a person set. Only a person's own values and choices carry over, so a better
    reading of the drawing is never held back by an old saved copy of it."""
    if not saved:
        return base
    out = copy.deepcopy(base)

    def walk(dst, src):
        for k, v in src.items():
            if k in ("title", "title_source", "grades", "title_edited"):
                continue
            if isinstance(v, dict) and "value" in v and "source" in v:
                if v["source"] in (USER, VLM) or k not in dst:
                    dst[k] = v
            elif isinstance(v, dict) and isinstance(dst.get(k), dict):
                walk(dst[k], v)
            else:
                dst[k] = v  # settings, switches and lists are the person's whole choice

    walk(out, saved)
    if saved.get("title_edited") and saved.get("title"):
        out["title"], out["title_edited"] = saved["title"], True
    old = {g.get("id"): g for g in saved.get("grades", [])}
    for g in out["grades"]:
        was = old.get(g["id"])
        if not was:
            continue
        g["show"] = was.get("show", g["show"])
        for f in ("chainage", "level", "before", "after"):
            if was.get(f, {}).get("source") in (USER, VLM):
                g[f] = was[f]
    return out


def set_value(cfg: dict, path: str, value, source: str = USER) -> dict:
    """Set one field by a dotted path, e.g. 'stations.next.name' or 'grades.2.after'. Marks it as the user's."""
    node = cfg
    parts = path.split(".")
    for p in parts[:-1]:
        node = node[int(p)] if isinstance(node, list) else node[p]
    last = parts[-1]
    target = node[int(last)] if isinstance(node, list) else node.get(last)
    if isinstance(target, dict) and "value" in target:
        target.update(value=value, source=source, confirm=False)
    elif isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value
    return cfg


def needs_confirmation(cfg: dict) -> list[str]:
    found = []

    def walk(node, path):
        if isinstance(node, dict):
            if "value" in node and "source" in node:
                if node.get("confirm"):
                    found.append(path)
                return
            for k, v in node.items():
                if k != "suggestions":
                    walk(v, f"{path}.{k}" if path else k)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}.{i}")

    walk(cfg, "")
    return found


# ---- direction: a free instruction becomes two numbers, and the result is said back in words

CARDINAL = {"north": (0.0, 1.0), "south": (0.0, -1.0), "east": (1.0, 0.0), "west": (-1.0, 0.0)}


def sheet_axes(base_angle: float, direction: dict) -> tuple[float, tuple[float, float], tuple[float, float]]:
    """The view rotation and where the sheet's right and up point in the drawing's own axes."""
    angle = base_angle + (180.0 if direction.get("reverse") else 0.0) + float(direction.get("rotate_deg") or 0.0)
    a = math.radians(angle)
    return angle, (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))


def interpret_direction(text: str, base_angle: float, current: dict) -> dict | None:
    """Rules first. Returns the new direction, or None when the words don't say anything the rules know."""
    t = text.lower().strip()
    d = {"reverse": bool(current.get("reverse")), "rotate_deg": float(current.get("rotate_deg") or 0.0)}
    hit = False
    if re.search(r"\b(reset|default|original|horizontal again|undo)\b", t):
        d, hit = {"reverse": False, "rotate_deg": 0.0}, True
    if re.search(r"\b(reverse|flip|opposite|other way|swap|turn (it )?around|180)\b", t):
        d["reverse"], hit = not d["reverse"], True
    m = re.search(r"chainage\w*\s+(?:\w+\s+){0,5}(left|right)", t) or re.search(r"(left|right)\s+(?:\w+\s+){0,5}chainage", t)
    if m:
        d["reverse"], hit = m.group(1) == "left", True
    m = re.search(r"rotate\w*\s*(?:by\s*)?(-?\d+(?:\.\d+)?)\s*(?:deg|degrees|°)?\s*(anti|counter)?", t)
    if m:
        step = float(m.group(1)) * (1 if not m.group(2) and "clockwise" not in t else 1)
        if "clockwise" in t and "anti" not in t and "counter" not in t:
            step = -step
        d["rotate_deg"], hit = d["rotate_deg"] + step, True
    words = re.findall(r"\b(north|south|east|west)\b", t)
    if words and not m:
        want = CARDINAL[words[-1]]
        updown = re.search(r"\b(up|upward|upwards|top)\b", t)
        downward = re.search(r"\b(down|downward|downwards|bottom)\b", t)
        # 'north up' means north towards the top of the sheet; otherwise the cardinal is where the line runs
        # towards, i.e. the direction in which chainage increases on the sheet
        best = None
        for rev in (False, True):
            _, right, up = sheet_axes(base_angle, {"reverse": rev, "rotate_deg": d["rotate_deg"]})
            axis = up if (updown or downward) else right
            score = (axis[0] * want[0] + axis[1] * want[1]) * (-1 if downward else 1)
            if best is None or score > best[0]:
                best = (score, rev)
        d["reverse"], hit = best[1], True
    elif re.search(r"\b(downward|downwards|down)\b", t) and not hit:
        d["reverse"], hit = not d["reverse"], True
    elif re.search(r"\b(upward|upwards|up)\b", t) and not hit:
        d["reverse"], hit = d["reverse"], True
    if not hit:
        return None
    d["rotate_deg"] = ((d["rotate_deg"] + 180) % 360) - 180
    return d


def explain_direction(base_angle: float, d: dict) -> str:
    """Plain words for what the sheet now shows, so a person can see the instruction was understood."""
    _, right, up = sheet_axes(base_angle, d)
    names = ("east", "north", "west", "south")

    def compass(v):
        a = (math.degrees(math.atan2(v[1], v[0])) + 360) % 360
        return names[int(((a + 45) % 360) // 90)]

    side = "left" if d.get("reverse") else "right"
    rot = float(d.get("rotate_deg") or 0.0)
    tail = "" if abs(rot) < 1e-9 else f"; turned a further {rot:g} degrees, so the track is no longer horizontal"
    return f"Chainage increases to the {side}; the sheet's right points roughly {compass(right)}, its top {compass(up)}{tail}."


def new_suggestion(field: str, current, value, reason: str, confidence: float) -> dict:
    return {
        "id": uuid.uuid4().hex[:10],
        "field": field,
        "current": current,
        "value": value,
        "reason": reason[:240],
        "confidence": round(float(confidence), 2),
        "status": "open",
    }
