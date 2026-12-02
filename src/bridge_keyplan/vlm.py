"""Optional second opinion from a vision model on the cases the engine could not settle.

The model only ever sees a crop of one review item plus a numbered list of the real text rows, and its
answer is checked: rows must be from that list and an identifier must literally occur in that text. Its
answer is stored as an opinion for the reviewer. It never moves geometry, never confirms a bridge, and with
no key, no network or a bad reply the pipeline carries on exactly as before.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from .pipeline import Session, default_cache
from .records import Bridge
from .render import add_marks, render_frame
from .subdoc import SubdocBuilder

BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
# a busy machine or a busy service needs longer: BRIDGE_KEYPLAN_VLM_TIMEOUT, in seconds
TIMEOUT_S = float(os.environ.get("BRIDGE_KEYPLAN_VLM_TIMEOUT", "90"))
PROMPT = """This is a crop of a railway plan drawing. The magenta ring marks a place on the track.
Question: is there a bridge, culvert, subway or road crossing structure at the ring?

Text rows near the ring, numbered:
{rows}

Answer with JSON only:
{{"is_structure": true|false, "bridge_id": string or null, "rows": [row numbers that describe this structure],
"confidence": number 0..1, "reason": "one short sentence"}}
Use only row numbers from the list. bridge_id must be copied from those rows, or null if none is written."""


def validate_answer(raw: str, rows: list[str]) -> dict:
    """Keep only what can be traced to the drawing. Anything invented is dropped and counted."""
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError("no JSON object in reply")
    data = json.loads(m.group(0))
    if not isinstance(data.get("is_structure"), bool):
        raise ValueError("is_structure missing")
    conf = data.get("confidence", 0)
    if not isinstance(conf, (int, float)) or not 0 <= conf <= 1:
        raise ValueError("confidence out of range")
    listed = data.get("rows") or []
    good = [r for r in listed if isinstance(r, int) and 0 <= r < len(rows)]
    bid = data.get("bridge_id")
    joined = " ".join(rows).upper()
    invented = bool(bid) and str(bid).upper() not in joined
    return {
        "is_structure": data["is_structure"],
        "bridge_id": None if invented else bid,
        "rows": good,
        "confidence": float(conf),
        "reason": str(data.get("reason", ""))[:200],
        "dropped_rows": len(listed) - len(good),
        "dropped_id": invented,
    }


def nearby_rows(session: Session, b: Bridge, limit: int = 24) -> list[str]:
    rows = list(b.label_rows)
    x, y = b.anchor
    near = sorted(session.analysis.lines, key=lambda ln: (ln.mid[0] - x) ** 2 + (ln.mid[1] - y) ** 2)
    for ln in near[: limit * 2]:
        if ln.text not in rows and len(rows) < limit:
            rows.append(ln.text)
    return rows


def ask(client, model: str, image: bytes, prompt: str) -> str:
    url = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": url}}]}
        ],
        temperature=0.2,
        top_p=0.95,
        max_tokens=16384,
        seed=42,
        stream=True,
        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
    )
    out = []
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content is not None:
            out.append(chunk.choices[0].delta.content)
    return "".join(out)


def crop_png(session: Session, b: Bridge) -> bytes:
    fr = session.frame(b)
    builder = SubdocBuilder(session.model)
    try:
        doc, _ = builder.load(session.entities_in(fr))
        add_marks(doc, b, fr, session.analysis.summary["text_height_median"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "crop.png"
            render_frame(doc, fr, {"png": path}, dpi=110)
            return path.read_bytes()
    finally:
        builder.close()


def review_session(session: Session, limit: int = 20, client=None, cache: Path | None = None) -> str:
    """Ask about review items. Returns a one-line account of what happened."""
    load_dotenv()
    if client is None:
        key = os.environ.get("NVIDIA_API_KEY")
        if not key:
            return "vision review skipped: NVIDIA_API_KEY is not set"
        client = OpenAI(base_url=BASE_URL, api_key=key, timeout=TIMEOUT_S, max_retries=1)
    model = os.environ.get("BRIDGE_KEYPLAN_VLM_MODEL", DEFAULT_MODEL)
    folder = (cache or default_cache()) / "ai"
    folder.mkdir(parents=True, exist_ok=True)
    items = [b for b in session.bridges if b.review_status == "NEEDS_REVIEW" and b.anchor][:limit]
    asked = cached = failed = 0
    for b in items:
        rows = nearby_rows(session, b)
        numbered = "\n".join(f"{i}: {r}" for i, r in enumerate(rows))
        prompt = PROMPT.format(rows=numbered)
        image = crop_png(session, b)
        key = hashlib.sha256(image + prompt.encode() + model.encode()).hexdigest()[:32]
        file = folder / f"{key}.json"
        if file.exists():
            b.ai_opinion = json.loads(file.read_text("utf-8"))
            cached += 1
            continue
        try:
            answer = validate_answer(ask(client, model, image, prompt), rows)
        except (OpenAIError, ValueError, json.JSONDecodeError) as exc:
            failed += 1
            b.warnings.append(f"AI_UNAVAILABLE:{type(exc).__name__}")
            continue
        answer["model"] = model
        b.ai_opinion = answer
        file.write_text(json.dumps(answer), "utf-8")
        asked += 1
    return f"vision review: {asked} asked, {cached} cached, {failed} failed of {len(items)}"


# ---- key plan assistant: the model reads and checks; the engine draws; a person decides

DETECT_PROMPT = """This is a crop of a railway plan drawing around one bridge (magenta ring) and the text rows found near it.
Numbered rows:
{rows}

Station-like rows found in the drawing: {stations}

Read what the drawing says about THIS bridge. Answer with JSON only:
{{"bridge_present": true|false, "bridge_id": string|null, "chainage_text": string|null,
"label_rows": [row numbers that make up this bridge's label],
"previous_station": string|null, "next_station": string|null,
"grade_posts": [{{"chainage_text": string, "before": string, "after": string}}],
"confidence": number 0..1, "notes": "one sentence"}}
Copy every string exactly as it appears in the rows; use null when unsure. Never make up a value."""

VALIDATE_PROMPT = """Image 1 is a generated railway key plan. Image 2 is the source drawing around the same bridge.
The key plan's settings are:
{config}

Source text rows near the bridge:
{rows}

List what on the key plan disagrees with the source drawing. Answer with JSON only:
{{"issues": [{{"field": one of {fields}, "problem": "short sentence", "value": the correct value copied from the source rows,
or true/false for direction.reverse, "confidence": number 0..1}}], "ok": true|false}}
Report only disagreements you can see in the source. Do not suggest new information."""

DIRECTION_PROMPT = """A railway key plan is drawn horizontally. The user wrote: "{text}".
The sheet can only be turned, never mirrored. Its current state: {state}.
Answer with JSON only: {{"reverse": true|false|null, "rotate_deg": number|null, "explanation": "short sentence"}}
reverse=true makes chainage increase to the left. rotate_deg turns the sheet further (0 keeps the track horizontal).
Use null for anything the instruction does not ask to change."""


def _client():
    load_dotenv()
    key = os.environ.get("NVIDIA_API_KEY")
    if not key:
        return None
    return OpenAI(base_url=BASE_URL, api_key=key, timeout=TIMEOUT_S, max_retries=1)


def _model() -> str:
    return os.environ.get("BRIDGE_KEYPLAN_VLM_MODEL", DEFAULT_MODEL)


def ask_images(client, images: list[bytes], prompt: str, seed: int = 42) -> str:
    content = [{"type": "text", "text": prompt}] + [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(i).decode("ascii")}}
        for i in images
    ]
    stream = client.chat.completions.create(
        model=_model(),
        messages=[{"role": "user", "content": content}],
        temperature=0.2,
        top_p=0.95,
        max_tokens=16384,
        seed=seed,
        stream=True,
        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
    )
    return "".join(c.choices[0].delta.content for c in stream if c.choices and c.choices[0].delta.content is not None)


def _json(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError("no JSON object in reply")
    return json.loads(m.group(0))


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s)).upper()


def _found(value, rows: list[str]) -> bool:
    """A string the model returns counts only if the drawing actually holds it."""
    if not value:
        return False
    v = _norm(value)
    return any(v in _norm(r) for r in rows) if len(v) >= 2 else False


def _number(text: str) -> float | None:
    m = re.search(r"\d[\d ]*(?:\.\d+)?", str(text))
    try:
        return float(m.group(0).replace(" ", "")) if m else None
    except ValueError:
        return None


def detect_bridge(session: Session, b: Bridge, cfg: dict, client=None) -> dict:
    """Reads the source around one bridge. Returns suggestions; never writes the configuration itself."""
    from .kpconfig import new_suggestion
    from .refplan import val

    client = client or _client()
    if client is None:
        return {"ok": False, "message": "NVIDIA_API_KEY is not set", "suggestions": []}
    rows = nearby_rows(session, b, 30)
    stations = [n for n, _ in session.composer.stations]
    numbered = "\n".join(f"{i}: {r}" for i, r in enumerate(rows))
    try:
        data = _json(ask_images(client, [crop_png(session, b)], DETECT_PROMPT.format(rows=numbered, stations=stations)))
    except (OpenAIError, ValueError, json.JSONDecodeError) as exc:
        return {"ok": False, "message": f"model unavailable: {type(exc).__name__}", "suggestions": []}
    out, dropped = [], 0
    conf = float(data.get("confidence") or 0) if isinstance(data.get("confidence"), (int, float)) else 0.0
    if data.get("bridge_present") is False:
        out.append(new_suggestion("bridge.present", True, False, data.get("notes") or "model sees no structure here", conf))
    bid = data.get("bridge_id")
    if bid:
        if _found(bid, rows):
            from .semantics import normalize_id

            key = normalize_id(re.sub(r"^\D*", "", str(bid)) or str(bid))
            if key != val(cfg["bridge"]["id"]):
                out.append(new_suggestion("bridge.id", val(cfg["bridge"]["id"]), key, f"label reads {bid}", conf))
        else:
            dropped += 1
    ct = data.get("chainage_text")
    if ct:
        n = _number(ct)
        if _found(ct, rows) and n is not None:
            cur = val(cfg["bridge"]["chainage"], None)
            if cur is None or abs(n - float(cur)) > 0.01:
                out.append(new_suggestion("bridge.chainage", cur, n, f"label reads {ct}", conf))
        else:
            dropped += 1
    for side in ("previous", "next"):
        name = data.get(f"{side}_station")
        if name:
            if _found(name, rows + stations):
                cur = val(cfg["stations"][side]["name"])
                if _norm(name) not in _norm(cur):
                    out.append(
                        new_suggestion(f"stations.{side}.name", cur, str(name).upper(), "station named in the drawing", conf)
                    )
            else:
                dropped += 1
    for post in data.get("grade_posts") or []:
        n = _number(post.get("chainage_text", ""))
        if n is None or not _found(post.get("chainage_text"), rows):
            dropped += 1
            continue
        for i, g in enumerate(cfg.get("grades", [])):
            if abs(float(val(g["chainage"], -1e9)) - n) < 0.5:
                for arm in ("before", "after"):
                    v = post.get(arm)
                    if v and _found(v, rows) and _norm(v) != _norm(val(g[arm])):
                        out.append(new_suggestion(f"grades.{i}.{arm}", val(g[arm]), str(v), f"post at CH {n:g} reads {v}", conf))
    msg = f"{len(out)} suggestion(s)" + (f"; {dropped} value(s) not found in the drawing were discarded" if dropped else "")
    return {"ok": True, "message": msg, "suggestions": out, "notes": str(data.get("notes", ""))[:240]}


def validate_plan(session: Session, b: Bridge, cfg: dict, plan_png: bytes, client=None) -> dict:
    """The model compares the drawn key plan with the source; each issue becomes a suggestion a person can accept."""
    from .kpconfig import new_suggestion
    from .refplan import val

    client = client or _client()
    if client is None:
        return {"ok": False, "message": "NVIDIA_API_KEY is not set", "suggestions": []}
    rows = nearby_rows(session, b, 30)
    fields = ["bridge.id", "bridge.chainage", "stations.previous.name", "stations.next.name", "direction.reverse"]
    fields += [f"title.{i}.text" for i in range(len(cfg.get("title", [])))]
    fields += [f"grades.{i}.{arm}" for i, g in enumerate(cfg.get("grades", [])) if g.get("show") for arm in ("before", "after")]
    summary = {
        "bridge": val(cfg["bridge"]["id"]),
        "chainage": val(cfg["bridge"]["chainage"], None),
        "stations": {k: val(v["name"]) for k, v in cfg["stations"].items()},
        "direction_reverse": cfg["direction"]["reverse"],
        "title": [val(t["text"]) for t in cfg.get("title", [])],
        "grades": {
            f"grades.{i}": [val(g["chainage"], None), val(g["before"]), val(g["after"])]
            for i, g in enumerate(cfg["grades"])
            if g.get("show")
        },
    }
    prompt = VALIDATE_PROMPT.format(
        config=json.dumps(summary), rows="\n".join(f"{i}: {r}" for i, r in enumerate(rows)), fields=fields
    )
    try:
        data = _json(ask_images(client, [plan_png, crop_png(session, b)], prompt))
    except (OpenAIError, ValueError, json.JSONDecodeError) as exc:
        return {"ok": False, "message": f"model unavailable: {type(exc).__name__}", "suggestions": []}
    out, dropped = [], 0
    for issue in data.get("issues") or []:
        field, value = issue.get("field"), issue.get("value")
        conf = issue.get("confidence") if isinstance(issue.get("confidence"), (int, float)) else 0.0
        if field not in fields:
            dropped += 1
            continue
        if field == "direction.reverse":
            if isinstance(value, bool) and value != cfg["direction"]["reverse"]:
                out.append(new_suggestion(field, cfg["direction"]["reverse"], value, issue.get("problem", ""), conf))
            continue
        if field == "bridge.chainage":
            n = _number(value)
            if n is None or not _found(str(value), rows):
                dropped += 1
                continue
            value = n
        elif not _found(value, rows + [n for n, _ in session.composer.stations]):
            dropped += 1
            continue
        out.append(new_suggestion(field, _current(cfg, field), value, issue.get("problem", ""), conf))
    msg = (f"{len(out)} issue(s)" if out else "no issue the model could support from the source") + (
        f"; {dropped} unsupported claim(s) discarded" if dropped else ""
    )
    return {"ok": True, "message": msg, "suggestions": out}


def direction_from_model(text: str, state: dict, client=None) -> dict | None:
    client = client or _client()
    if client is None:
        return None
    try:
        data = _json(ask_images(client, [], DIRECTION_PROMPT.format(text=text[:300], state=json.dumps(state))))
    except (OpenAIError, ValueError, json.JSONDecodeError):
        return None
    out = dict(state)
    if isinstance(data.get("reverse"), bool):
        out["reverse"] = data["reverse"]
    if isinstance(data.get("rotate_deg"), (int, float)) and -180 <= data["rotate_deg"] <= 180:
        out["rotate_deg"] = float(data["rotate_deg"])
    return out if out != state else None


def _current(cfg: dict, field: str):
    from .refplan import val

    node = cfg
    for p in field.split("."):
        node = node[int(p)] if isinstance(node, list) else node[p]
    return val(node, None)
