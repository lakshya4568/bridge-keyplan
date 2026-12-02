"""The vision model reads the line one short section at a time, like a person turning pages.

Each request shows the section in detail with the sections either side as smaller context images, lists the text the
drawing holds in that section, and passes on what was found in the section before, so a grade or curve that carries on
is read as continuing rather than as new. The model only reports; anything it names must be written in the drawing or it
is discarded. Its findings are then set against the engine's, section by section.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely

from .frame import Frame
from .keyplan import chainage_direction
from .pipeline import Session, default_cache
from .readings import SECTION_M, summarise
from .records import Bridge
from .render import render_frame
from .subdoc import SubdocBuilder

OVERLAP_M = 40.0
RENDER_VERSION = "1"  # change it when the pictures change, so a reading made on the old ones is not taken for the new
ACROSS_M = 280.0
PAGE = (210.0, 297.0)  # portrait: labels fan out far across the track
MAX_ROWS = 140

PROMPT = """You are checking a railway corridor plan one short section at a time.
Image 1 is the PREVIOUS section (context only), image 2 is the CURRENT section {span}, image 3 is the NEXT section (context only).
In every image chainage increases to the right.

How things are drawn on this kind of plan:
- A bridge has a label such as "CL OF BR.NO.<n> AT CH: <chainage>" with a leader line to the track; its rows also give the span.
- A grade post is labelled "EXG GP" or "PRO GP". Its two sloped arms carry the grade either side, written like "R 2000"
  (rising 1 in 2000), "F 151.31" (falling) or "LEVEL". Its stem carries "CH: <chainage>" and "RL: <level>".
- Curve points are TTC1, TP1, TCC1, TCC2, TP2, TTC2 with a chainage. They are NOT structures.
- Marks like "76@ KM:53.367" or "53/900" are boundary offsets and kilometre marks, NOT grade posts.

What was found in the previous section:
{memory}

What the engine read in the CURRENT section (check it; do not trust it):
{engine}

Text rows written in the CURRENT section, numbered:
{rows}

Answer with JSON only:
{{"structures": [{{"id": "bridge number as written, e.g. BR.NO.75", "chainage_text": string|null}}],
"grade_posts": [{{"chainage_text": "as written after CH", "before": "grade on the left arm as written",
  "after": "grade on the right arm as written"}}],
"curve_points": [{{"name": "TTC1|TP1|TCC1|TCC2|TP2|TTC2", "chainage_text": string}}],
"disagreements": [{{"item": "what the engine read", "drawing_says": "the text as written in the rows", "why": "short"}}],
"continues": "one sentence: what carries on from the previous section into this one (a grade, a curve) or none",
"notes": "one sentence"}}
Copy every string exactly as written. Leave out anything you are unsure of. Never make up a value."""


@dataclass
class Section:
    index: int
    start: float
    end: float
    centre: tuple[float, float] | None = None
    angle_deg: float = 0.0
    rows: list[str] = field(default_factory=list)
    context_rows: list[str] = field(default_factory=list)  # what the neighbouring sections' text adds


class Line:
    """Chainage to a place on the track, from bridges whose leaders put them on it."""

    def __init__(self, session: Session):
        self.s = session
        net = session.analysis.network
        voted = {c.id for c in net.chains if c.votes > 0}
        self.known = [
            b
            for b in session.bridges
            if b.anchor
            and b.chainage is not None
            and b.chainage >= 1000
            and b.anchor_method == "LEADER"
            and _chain_of(session, b) in voted
            and "CHAINAGE_POSITION_MISMATCH" not in " ".join(b.warnings)
        ]
        self.known.sort(key=lambda b: b.chainage)
        self.chs = np.array([b.chainage for b in self.known])

    def at(self, ch: float) -> tuple[tuple[float, float], float] | None:
        """(position, direction of rising chainage in degrees) or None where no located bridge is near."""
        if not len(self.known):
            return None
        i = int(np.abs(self.chs - ch).argmin())
        b = self.known[i]
        delta = ch - b.chainage
        if abs(delta) > 3000:
            return None
        net = self.s.analysis.network
        path = net.walk(b.anchor[0], b.anchor[1], max(abs(delta), 30.0))
        if len(path) < 2:
            return None
        d = path[-1] - path[0]
        n = float(np.hypot(*d)) or 1.0
        sign = chainage_direction(b, self.known, d[0] / n, d[1] / n)
        # walk returns the track behind then ahead of the bridge; pick the end that lies the asked way along chainage
        ahead = (delta >= 0) == (sign > 0)
        p = path[-1] if ahead else path[0]
        if abs(delta) < 30.0:
            k = int(np.argmin(np.hypot(*(path - np.array(b.anchor)).T)))
            arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
            target = arc[k] + (delta if sign > 0 else -delta)
            p = np.array([np.interp(target, arc, path[:, 0]), np.interp(target, arc, path[:, 1])])
        hit = net.nearest(float(p[0]), float(p[1]))
        ux, uy = net.tangent(hit[3], hit[1], hit[2])
        if sign < 0:
            ux, uy = -ux, -uy
        return (hit[1], hit[2]), math.degrees(math.atan2(uy, ux))


def _chain_of(session: Session, b: Bridge) -> int:
    net = session.analysis.network
    hit = net.nearest(*b.anchor)
    return int(net.chain_of[hit[3]]) if hit else -1


def section_of(ch: float, length: float = SECTION_M) -> int:
    return int(math.floor(ch / length))


def section_polygon(sec: Section) -> shapely.Polygon:
    """The ground a section's image shows, in drawing coordinates."""
    return shapely.Polygon(frame_for(sec).corners_wcs())


def frame_for(sec: Section) -> Frame:
    half = (sec.end - sec.start) / 2 + OVERLAP_M
    return Frame([sec.centre[0], sec.centre[1]], sec.angle_deg, -half, -ACROSS_M, half, ACROSS_M, "alignment")


def locate(line: Line, index: int, length: float = SECTION_M) -> Section:
    sec = Section(index, index * length, (index + 1) * length)
    found = line.at((sec.start + sec.end) / 2)
    if found:
        sec.centre, sec.angle_deg = found
    return sec


def rows_in(session: Session, fr: Frame, start: float | None = None, end: float | None = None) -> list[str]:
    """Text that belongs to bridges and posts in this chainage range, wherever it sits on the sheet (labels fan out far
    from the track, so a window alone misses them), then the rest of the text inside the window."""
    extra: list[str] = []
    if start is not None:
        for b in session.bridges:
            if b.chainage is not None and start <= b.chainage < end:
                extra.extend(b.label_rows)
        for p in session.composer.eng.posts:
            if start <= p.chainage < end:
                extra.extend(p.source_rows)
    poly = shapely.Polygon(fr.corners_wcs())
    inside = [ln for ln in session.analysis.lines if poly.contains(shapely.Point(*ln.mid))]
    loc = fr.to_local(np.array([ln.mid for ln in inside]).reshape(-1, 2))
    order = np.argsort(loc[:, 0]) if len(loc) else []
    rows, seen = [], set()
    for t in extra + [inside[int(i)].text for i in order]:
        t = t.strip()
        if t and t not in seen and len(t) > 1:
            seen.add(t)
            rows.append(t)
    return rows[:MAX_ROWS]


def render(session: Session, sec: Section, dpi: int) -> bytes | None:
    if sec.centre is None:
        return None
    fr = frame_for(sec)
    builder = SubdocBuilder(session.model)
    try:
        doc, _ = builder.load(session.entities_in(fr))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.png"
            render_frame(doc, fr, {"png": path}, dpi=dpi, page_mm=PAGE)
            return path.read_bytes()
    finally:
        builder.close()


def _norm(s) -> str:
    return re.sub(r"\s+", "", str(s)).upper()


def _number(text) -> float | None:
    """A chainage as a number, in whichever form it was written: '53/510' and '53+510' are km and metres."""
    t = str(text)
    km = re.search(r"(\d{1,4})\s*[/+]\s*(\d{1,3}(?:\.\d+)?)", t)
    if km:
        return int(km.group(1)) * 1000 + float(km.group(2))
    m = re.search(r"\d[\d ]*(?:\.\d+)?", t)
    try:
        return float(m.group(0).replace(" ", "")) if m else None
    except ValueError:
        return None


GRADE_RE = re.compile(r"^\s*((R|F|RISE|FALL)\s*[:\-]?\s*(1\s*IN\s*)?\d+(\.\d+)?|\d+(\.\d+)?\s*(R|F)|LEVEL)\s*$", re.I)
ID_RE = re.compile(r"\b(BR|BRIDGE|BRG|RUB|ROB|LHS|CULVERT)\b.*\d|^\s*\d+[A-Z]?\s*$", re.I)
CURVE_RE = re.compile(r"^(TTC|TP|TCC)\s*-?\s*[12]$", re.I)


def check_findings(data: dict, rows: list[str], context_rows: list[str]) -> tuple[dict, int]:
    """Keep only what is written, and only under the right name: a curve point is not a bridge, an offset mark is not a
    grade. A value must occur in the section's own text, or in a neighbour's for context."""
    pool = [_norm(r) for r in rows + context_rows]

    def written(v) -> bool:
        # whole values only: 'CH:1' must not pass because 'CH:10500' is written
        n = _norm(v)
        if len(n) < 2:
            return False
        pat = re.compile(r"(?<![0-9.])" + re.escape(n) + r"(?![0-9.])")
        return any(pat.search(r) for r in pool)

    dropped = 0
    out = {"structures": [], "grade_posts": [], "curve_points": [], "stations": [], "disagreements": []}
    for st in data.get("structures") or []:
        if not isinstance(st, dict):
            dropped += 1
            continue
        sid, ct = st.get("id"), st.get("chainage_text")
        if not sid or not written(sid) or not ID_RE.search(str(sid)):
            dropped += 1
            continue
        if ct and not written(ct):
            ct, dropped = None, dropped + 1
        out["structures"].append({"id": sid, "chainage_text": ct, "chainage": _number(ct) if ct else None})
    for gp in data.get("grade_posts") or []:
        if not isinstance(gp, dict) or not written(gp.get("chainage_text")):
            dropped += 1
            continue
        keep = {"chainage_text": gp["chainage_text"], "chainage": _number(gp["chainage_text"]), "line": gp.get("line")}
        for arm in ("before", "after"):
            v = gp.get(arm)
            keep[arm] = v if v and written(v) and GRADE_RE.match(str(v)) else None
            dropped += bool(v) and keep[arm] is None
        if keep["before"] or keep["after"]:
            out["grade_posts"].append(keep)
        else:
            dropped += 1  # a chainage with no grade on it is not a grade post
    for cp in data.get("curve_points") or []:
        if isinstance(cp, dict) and written(cp.get("chainage_text")) and CURVE_RE.match(str(cp.get("name") or "").strip()):
            out["curve_points"].append({"name": str(cp["name"]).strip()[:10], "chainage": _number(cp["chainage_text"])})
        else:
            dropped += 1
    for name in data.get("stations") or []:
        if written(name):
            out["stations"].append(str(name))
        else:
            dropped += 1
    for d in data.get("disagreements") or []:
        if isinstance(d, dict) and written(d.get("drawing_says")):
            out["disagreements"].append({k: str(d.get(k) or "")[:160] for k in ("item", "drawing_says", "why")})
        else:
            dropped += 1
    out["continues"] = str(data.get("continues") or "")[:200]
    out["notes"] = str(data.get("notes") or "")[:200]
    return out, dropped


def engine_reading(session: Session, start: float, end: float) -> str:
    """The engine's own reading, given to the model to check rather than to copy."""
    bridges = [
        {"id": f"BR.NO.{b.bridge_id}" if b.bridge_id else b.label, "chainage": b.chainage}
        for b in session.bridges
        if b.chainage is not None and start <= b.chainage < end
    ]
    posts = [
        {
            "kind": p.kind,
            "line": p.line,
            "chainage": p.chainage,
            "before": p.before.text if p.before else None,
            "after": p.after.text if p.after else None,
            "rl": p.level,
        }
        for p in session.composer.eng.posts
        if start <= p.chainage < end
    ]
    points = sorted({(c.name, c.chainage) for c in session.composer.eng.points if start <= c.chainage < end})
    return json.dumps({"bridges": bridges, "grade_posts": posts, "curve_points": [{"name": n, "chainage": c} for n, c in points]})


def memory_of(found: dict | None) -> str:
    """What the next section needs to know, kept short so every request stays small."""
    if not found:
        return "nothing yet (this is the first section read)"
    last_post = (found.get("grade_posts") or [None])[-1]
    return json.dumps(
        {
            "structures": [s.get("id") or s.get("chainage_text") for s in found.get("structures", [])][-4:],
            "last_grade_post": last_post,
            "curve_points": found.get("curve_points", [])[-3:],
            "carries_on": found.get("continues"),
        }
    )


def _written_together(name: str, chainage: float, rows: list[str]) -> bool:
    """A curve point is a name and a chainage in one row of the drawing. The model's pairing of the two is the weak part of
    its reading, so a point it paired differently from the drawing is not set against the engine's."""
    n = _norm(name)
    for r in rows:
        if n in _norm(r) and any(abs(float(v) - chainage) < 0.01 for v in re.findall(r"\d+(?:\.\d+)?", r)):
            return True
    return False


def compare_points(session: Session, sec: Section, found: dict) -> dict:
    """Curve points the model read against the engine's: the same name at the same chainage."""
    left = [(p.name, p.chainage) for p in session.composer.eng.points if sec.start <= p.chainage < sec.end]
    agree, model_only, unpaired = 0, [], 0
    for cp in found.get("curve_points", []):
        if cp.get("chainage") is None:
            continue
        if not _written_together(cp["name"], cp["chainage"], sec.rows + sec.context_rows):
            unpaired += 1
            continue
        hit = next((o for o in left if o[0] == cp["name"] and abs(o[1] - cp["chainage"]) < 0.5), None)
        if hit:
            left.remove(hit)
            agree += 1
        else:
            model_only.append({"name": cp["name"], "chainage": cp["chainage"]})
    return {
        "agree": agree,
        "model_only": model_only,
        "engine_only": [{"name": n, "chainage": c} for n, c in left],
        "not_paired_in_the_drawing": unpaired,
    }


def compare(session: Session, sec: Section, found: dict) -> dict:
    """The model's reading of a section against the engine's."""
    from .semantics import normalize_id

    engine = [b for b in session.bridges if b.chainage is not None and sec.start <= b.chainage < sec.end]
    seen_ids = set()
    for st in found["structures"]:
        m = re.search(r"(\d+)\s*([A-Z]?)\b", str(st.get("id") or "").upper().split("NO")[-1])
        if m:
            seen_ids.add(normalize_id(m.group(1) + m.group(2)))
    engine_ids = {b.bridge_id for b in engine if b.bridge_id}
    posts = [p for p in session.composer.eng.posts if sec.start <= p.chainage < sec.end]
    post_issues = []
    for gp in found["grade_posts"]:
        if gp["chainage"] is None:
            continue
        match = [p for p in posts if abs(p.chainage - gp["chainage"]) < 0.5]
        if not match:
            post_issues.append({"chainage": gp["chainage"], "issue": "post the engine did not read", "model": gp})
            continue
        mb, ma = _norm(gp.get("before") or ""), _norm(gp.get("after") or "")
        # the post the model means is the one written with the same values; then compare which side each is on
        same = [x for x in match if {mb, ma} - {""} <= {_norm(x.a.text if x.a else ""), _norm(x.b.text if x.b else "")}]
        if not same:
            post_issues.append(
                {
                    "chainage": gp["chainage"],
                    "issue": "values differ",
                    "model": [gp.get("before"), gp.get("after")],
                    "engine": [[x.a.text if x.a else None, x.b.text if x.b else None] for x in match],
                }
            )
            continue
        x = same[0]
        eb, ea = _norm(x.before.text if x.before else ""), _norm(x.after.text if x.after else "")
        if mb and ma and (eb, ea) == (ma, mb):
            post_issues.append(
                {
                    "chainage": gp["chainage"],
                    "issue": "sides differ",
                    "model": [gp.get("before"), gp.get("after")],
                    "engine": [x.before.text if x.before else None, x.after.text if x.after else None],
                }
            )
    return {
        "disagreements": found.get("disagreements", []),
        "agree": sorted(seen_ids & engine_ids),
        "model_only": sorted(i for i in seen_ids - engine_ids if i),
        "engine_only": sorted(engine_ids - seen_ids),
        "posts": post_issues,
        "curve_points": compare_points(session, sec, found),
    }


def analyse(
    session: Session,
    indices: list[int],
    client=None,
    cache: Path | None = None,
    progress=print,
    on_result=None,
    workers: int = 1,
) -> list[dict]:
    """Read the sections in order, each with its neighbours and the memory of the one before.

    With several workers the sections are cut into that many unbroken stretches, each read in order by one worker, so
    memory still passes between neighbours; it starts afresh only where one stretch ends. Pictures and prompts are made one
    at a time (drawing is not thread safe); only the wait for the model is shared. `on_result` is called with the results so
    far after every section, so a long walk can be kept as it goes."""
    from . import vlm

    client = client or vlm._client()
    if client is None:
        raise RuntimeError("NVIDIA_API_KEY is not set")
    folder = (cache or default_cache()) / "sections" / session.model.sha256[:16]
    folder.mkdir(parents=True, exist_ok=True)
    session.composer  # noqa: B018  built once here, before threads share it
    line = Line(session)
    results: list[dict] = []
    lock = threading.Lock()
    total = len(indices)

    def keep(result: dict, message: str) -> None:
        with lock:
            results.append(result)
            progress(f"section {len(results)}/{total} {message}")
            if on_result:
                on_result(sorted(results, key=lambda r: r["index"]))

    def walk(chunk: list[int]) -> None:
        memory: dict | None = None
        last = None
        for i in chunk:
            if last is not None and i != last + 1:
                memory = None  # the section before this one was not the one next door, so what it said does not carry over
            last = i
            span = {"index": i}
            try:
                with lock:
                    prev, cur, nxt = (locate(line, j) for j in (i - 1, i, i + 1))
                    span.update(start=cur.start, end=cur.end)
                    if cur.centre is None:
                        keep_note = None
                    else:
                        cur.rows = rows_in(session, frame_for(cur), cur.start, cur.end)
                        context_rows = [r for s in (prev, nxt) if s.centre is not None for r in rows_in(session, frame_for(s))]
                        cur.context_rows = context_rows
                        prompt = PROMPT.format(
                            span=f"(chainage {cur.start:g} to {cur.end:g})",
                            memory=memory_of(memory),
                            engine=engine_reading(session, cur.start, cur.end),
                            rows="\n".join(f"{k}: {r}" for k, r in enumerate(cur.rows)) or "(none)",
                        )
                        keep_note = True
            except Exception as exc:  # one section that will not draw leaves the rest of the walk standing
                keep(
                    {**span, "status": f"RENDER_FAILED {type(exc).__name__}"},
                    f"CH {span.get('start', i * SECTION_M):g}: could not draw ({type(exc).__name__})",
                )
                memory = None
                continue
            if keep_note is None:
                keep({**span, "status": "NOT_LOCATED"}, f"CH {cur.start:g}: not located")
                memory = None
                continue
            where = "|".join(
                str(x)
                for x in (RENDER_VERSION, i, prev.centre, prev.angle_deg, cur.centre, cur.angle_deg, nxt.centre, nxt.angle_deg)
            )
            quick = folder / f"q{hashlib.sha256((where + prompt + vlm._model()).encode()).hexdigest()[:32]}.json"
            file = None
            if quick.exists():
                raw, source = json.loads(quick.read_text("utf-8")), "cache"
            else:
                try:
                    with lock:  # drawing is not thread safe
                        images = [
                            img for img in (render(session, prev, 70), render(session, cur, 130), render(session, nxt, 70)) if img
                        ]
                except Exception as exc:
                    keep(
                        {**span, "status": f"RENDER_FAILED {type(exc).__name__}"},
                        f"CH {cur.start:g}: could not draw ({type(exc).__name__})",
                    )
                    memory = None
                    continue
                # readings made before the quick name existed are kept under the name of their pictures
                file = (
                    folder / f"{hashlib.sha256(b''.join(images) + prompt.encode() + vlm._model().encode()).hexdigest()[:32]}.json"
                )
                raw, source = (json.loads(file.read_text("utf-8")), "cache") if file.exists() else (None, "model")
            if raw is None:
                try:
                    try:
                        raw = vlm._json(vlm.ask_images(client, images, prompt))
                    except ValueError:
                        # a broken answer is asked for once more, differently seeded, before the section counts as failed
                        raw = vlm._json(
                            vlm.ask_images(client, images, prompt + "\nReply with one JSON object and nothing else.", seed=43)
                        )
                except Exception as exc:  # one section failing leaves the rest of the walk standing
                    keep(
                        {**span, "status": f"MODEL_FAILED {type(exc).__name__}"},
                        f"CH {cur.start:g}: model failed ({type(exc).__name__})",
                    )
                    memory = None
                    continue
                file.write_text(json.dumps(raw), "utf-8")
            if not quick.exists():
                quick.write_text(json.dumps(raw), "utf-8")
            with lock:
                found, dropped = check_findings(raw, cur.rows, context_rows)
                cmp = compare(session, cur, found)
            memory = found
            keep(
                {
                    **span,
                    "status": "READ",
                    "source": source,
                    "rows": len(cur.rows),
                    "found": found,
                    "discarded": dropped,
                    "compare": cmp,
                },
                f"CH {cur.start:g}-{cur.end:g}: {len(found['structures'])} structure(s), "
                f"{len(found['grade_posts'])} post(s), agree {len(cmp['agree'])}, model only {len(cmp['model_only'])}, "
                f"post issues {len(cmp['posts'])}, discarded {dropped} [{source}]",
            )

    chunks = [list(map(int, c)) for c in np.array_split(np.array(indices), max(1, min(workers, total)))] if total else []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(walk, chunks))
    return sorted(results, key=lambda r: r["index"])


def as_label(text: str) -> str:
    """'R 2000' as the key plan writes it: '2000 R'."""
    t = str(text).upper()
    if "LEVEL" in t:
        return "LEVEL"
    m = re.search(r"\b(R|F|RISE|FALL)\b\s*[:\-]?\s*(?:1\s*IN\s*)?(\d+(?:\.\d+)?)", t)
    if not m:
        return text
    return f"{float(m.group(2)):g} {'R' if m.group(1).startswith('R') else 'F'}"


def suggestions_from(session: Session, results: list[dict]) -> dict[str, list[dict]]:
    """Section findings that bear on a bridge's configuration, as suggestions for that bridge."""
    from .kpconfig import new_suggestion
    from .refplan import val

    out: dict[str, list[dict]] = {}
    for r in results:
        if r.get("status") != "READ":
            continue
        for issue in r["compare"]["posts"]:
            if issue["issue"] not in ("sides differ", "values differ"):
                continue
            for b in session.bridges:
                if b.chainage is None or not (r["start"] - SECTION_M <= b.chainage < r["end"] + SECTION_M):
                    continue
                cfg = session.kp_config(b)
                for k, g in enumerate(cfg.get("grades", [])):
                    if abs(float(val(g["chainage"], -1e9)) - issue["chainage"]) >= 0.5 or not g.get("show"):
                        continue
                    for arm, said in zip(("before", "after"), issue["model"], strict=False):
                        label = as_label(said) if said else None
                        if label and label != val(g[arm]):
                            out.setdefault(b.key, []).append(
                                new_suggestion(
                                    f"grades.{k}.{arm}",
                                    val(g[arm]),
                                    label,
                                    f"section reading at CH {issue['chainage']:g}: {issue['issue']}",
                                    0.5,
                                )
                            )
    return out


def save_readings(root: Path, results: list[dict]) -> Path:
    """Write the readings into section-review.json, over whatever was read before."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / "section-review.json"
    old = json.loads(path.read_text("utf-8")) if path.is_file() else {}
    for r in results:
        old[str(r["index"])] = r
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(old, indent=1), "utf-8")
    tmp.replace(path)  # a walk stopped halfway never leaves half a file
    return path


def record(session: Session, root: Path, results: list[dict]) -> dict:
    """Keep the readings with the run, and hand each bridge the suggestions that concern it."""
    save_readings(root, results)
    session.load_configs(root)
    added = 0
    for key, sugs in suggestions_from(session, results).items():
        b = session.bridge(key)
        cfg = session.kp_config(b)
        known = {(x["field"], json.dumps(x["value"])) for x in cfg.get("suggestions", [])}
        for sg in sugs:
            if (sg["field"], json.dumps(sg["value"])) not in known:
                cfg.setdefault("suggestions", []).append(sg)
                added += 1
        session.kp_saved[key] = cfg
    session.save_configs(root)
    return {**summarise(results), "suggestions_added": added}
