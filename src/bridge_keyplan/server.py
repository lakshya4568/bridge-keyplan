"""Review page and API. Binds to localhost by default; files are served by bridge key only."""

from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from importlib import resources
from pathlib import Path

import numpy as np
import shapely
from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from PIL import Image
from pydantic import BaseModel

from . import vlm
from .audit import audit_run
from .dxfview import DEFAULT_BUDGET
from .kpconfig import explain_direction, interpret_direction, needs_confirmation, set_value
from .pipeline import DEFAULT_FORMATS, Session, default_cache, drawing_id, export_all, load_session
from .refplan import reference_checks
from .sheetio import render_doc, sheet_to_doc

CONFIG_PATH = re.compile(
    r"^(title(\.\d+\.(text|proposed))?|stations\.(previous|next)\.(name|note)|bridge\.(id|chainage)|"
    r"views\.plan\.(scale|boundary)|boundary_mark|grades(\.\d+\.(before|after|chainage|level|show))?|curve\.(show|fields\.\w+|number)|"
    r"tracks\.(existing|proposed)|measure\.track_spacing)$"
)
BOUNDARY_MODES = {"schematic", "drawn"}
SAFE_KEY = re.compile(r"^[A-Za-z0-9_]+$")
SAFE_FILE = re.compile(r"^[A-Za-z0-9_]+\.(png|svg|pdf|dxf|json)$")
LAYER_LIST = re.compile(r"[0-9,]{0,6000}")
EDITABLE = {
    "bridge_id",
    "label",
    "kind",
    "status",
    "chainage",
    "chainage_proposed",
    "anchor",
    "span",
    "construction",
    "review_status",
    "duplicate_of",
    "orientation",
    "margin",
    "frame",
}
STATUSES = {"USER_CONFIRMED", "USER_MODIFIED", "NEEDS_REVIEW", "REJECTED"}


class PreviewRequest(BaseModel):
    dpi: int = 110


class ExportRequest(BaseModel):
    keys: list[str] | None = None
    formats: list[str] = list(DEFAULT_FORMATS)
    orientation: str | None = None
    replace: bool = True


class State:
    def __init__(self, out: Path):
        self.out = out
        self.session: Session | None = None
        self.loading: dict = {"state": "idle", "message": ""}
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()  # a Session and its builder are not thread safe

    def need(self) -> Session:
        if self.session is None:
            raise HTTPException(409, f"no drawing loaded: {self.loading['state']} {self.loading['message']}")
        return self.session

    def open(self, dxf: str, profile: str | None, overrides: str | None) -> None:
        self.session = None
        self.loading = {"state": "loading", "message": Path(dxf).name, "started": time.time()}

        def work():
            try:
                session = load_session(dxf, profile, overrides, progress=lambda m: self.loading.update(message=m))
                stored = self.out / drawing_id(session.model) / "overrides.json"
                if stored.exists() and not session.overrides:
                    session.overrides = json.loads(stored.read_text("utf-8"))
                    session.apply_overrides()
                self.session = session
                self.loading = {"state": "ready", "message": Path(dxf).name}
            except Exception as exc:  # shown on the page; a bad upload must not kill the server
                self.loading = {"state": "failed", "message": f"{type(exc).__name__}: {exc}"}

        threading.Thread(target=work, daemon=True).start()


def tracks(session: Session) -> list[list[list[float]]]:
    out = []
    net = session.analysis.network
    for g in net.geoms[net.voted_rows()]:
        c = shapely.get_coordinates(shapely.simplify(g, 3.0))
        out.append(np.round(c, 1).tolist())
    return out


def create_app(dxf: str | None, profile: str | None, overrides: str | None, out: Path) -> FastAPI:
    app = FastAPI(title="bridge-keyplan")
    st = State(out)
    if dxf:
        st.open(dxf, profile, overrides)

    def bridge_or_404(key: str):
        if not SAFE_KEY.match(key):
            raise HTTPException(400, "bad key")
        b = st.need().bridge(key)
        if b is None:
            raise HTTPException(404, "no such bridge")
        return b

    @app.get("/", response_class=HTMLResponse)
    def page():
        return resources.files("bridge_keyplan.static").joinpath("index.html").read_text("utf-8")

    @app.get("/api/status")
    def status():
        s = st.session
        info = {"loading": st.loading}
        if s:
            info |= {
                "drawing": Path(s.model.path).name,
                "summary": {k: v for k, v in s.analysis.summary.items() if k not in ("identity_audit", "unlabeled_clusters")},
                "scale": s.analysis.scale,
            }
        return info

    @app.post("/api/upload")
    async def upload(file: UploadFile):
        name = re.sub(r"[^A-Za-z0-9._() -]+", "_", Path(file.filename or "drawing.dxf").name)
        if not name.lower().endswith(".dxf"):
            raise HTTPException(400, "a .dxf file is expected")
        folder = default_cache() / "uploads"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{uuid.uuid4().hex[:8]}_{name}"
        with target.open("wb") as f:
            shutil.copyfileobj(file.file, f, length=1 << 20)
        st.open(str(target), profile, None)
        return {"accepted": name}

    @app.get("/api/overview")
    def overview():
        s = st.need()
        return {"tracks": tracks(s), "bridges": [_row(b) for b in s.bridges]}

    @app.get("/api/bridges")
    def bridges():
        return [_row(b) for b in st.need().bridges]

    @app.get("/api/bridges/{key}")
    def bridge(key: str):
        b = bridge_or_404(key)
        s = st.need()
        with st.lock:
            composer = s.composer
            s.load_configs(st.out / drawing_id(s.model))
            sheet, _, cfg = s.compose_plan(b)
            h = sheet.half_window
            ys = (sheet.extent[1], sheet.extent[3])
            box = composer._world_box(b, sheet.angle_deg, -h, ys[0], h, ys[1])
            frame = {"corners_wcs": shapely.get_coordinates(box)[:4].tolist()}
            return {
                **b.to_dict(),
                "frame": frame,
                "scale": sheet.scale,
                "checks": reference_checks(sheet, b, cfg) if cfg else [],
                "facts": sheet.facts,
            }

    @app.patch("/api/bridges/{key}")
    def patch(key: str, change: dict):
        bridge_or_404(key)
        unknown = set(change) - EDITABLE
        if unknown:
            raise HTTPException(422, f"not editable: {sorted(unknown)}")
        if "review_status" in change and change["review_status"] not in STATUSES:
            raise HTTPException(422, "bad review_status")
        s = st.need()
        if "duplicate_of" in change and s.bridge(str(change["duplicate_of"])) is None:
            raise HTTPException(422, "duplicate_of names no bridge")
        with st.lock:
            b = s.set_override(key, change)
            folder = st.out / drawing_id(s.model)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "overrides.json").write_text(json.dumps(s.overrides, indent=1), "utf-8")
        return b.to_dict()

    @app.post("/api/bridges/{key}/preview")
    def preview(key: str, req: PreviewRequest):
        """Recalculated from the engine; nothing is saved."""
        b = bridge_or_404(key)
        s = st.need()
        with st.lock:
            sheet, tpl, _ = s.compose_plan(b)
            doc = sheet_to_doc(sheet, tpl)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "p.png"
                render_doc(doc, sheet, {"png": path}, dpi=max(60, min(req.dpi, 300)))
                return Response(path.read_bytes(), media_type="image/png")

    # ---- key plan configuration

    def root_of(s) -> Path:
        return st.out / drawing_id(s.model)

    def config_view(s, b) -> dict:
        s.load_configs(root_of(s))
        cfg = s.kp_config(b)
        sheet, _, _ = s.compose_plan(b)
        return {
            "config": cfg,
            "needs_confirmation": needs_confirmation(cfg),
            "checks": reference_checks(sheet, b, cfg),
            "facts": {
                k: sheet.facts.get(k)
                for k in (
                    "scale_label",
                    "track_spacing_m",
                    "posts_drawn",
                    "posts_not_placed",
                    "direction",
                    "curve_drawn",
                    "boundary",
                    "symbol_layout",
                    "tracks",
                )
            },
            "explanation": explain_direction(s.composer._rotation(b, 180.0)[0], cfg["direction"]),
        }

    def store(s, b, cfg) -> None:
        s.kp_saved[b.key] = cfg
        s.save_configs(root_of(s))

    @app.get("/api/config/{key}")
    def get_config(key: str):
        b = bridge_or_404(key)
        with st.lock:
            return config_view(st.need(), b)

    @app.patch("/api/config/{key}")
    def patch_config(key: str, body: dict):
        """Each change is a dotted path and a value; it becomes the person's value and is never replaced unasked."""
        b = bridge_or_404(key)
        s = st.need()
        with st.lock:
            s.load_configs(root_of(s))
            cfg = s.kp_config(b)
            for ch in body.get("changes", []):
                path = str(ch.get("path", ""))
                if not CONFIG_PATH.match(path):
                    raise HTTPException(422, f"not editable: {path}")
                if path == "views.plan.boundary" and ch.get("value") not in BOUNDARY_MODES:
                    raise HTTPException(422, f"boundary must be one of {sorted(BOUNDARY_MODES)}")
                if path == "title" or path.startswith("title."):
                    cfg["title_edited"] = True  # the person's wording is never replaced by a later reading
                try:
                    set_value(cfg, path, ch.get("value"))
                except (KeyError, IndexError, ValueError, TypeError) as exc:
                    raise HTTPException(422, f"bad path {path}: {exc}") from exc
            store(s, b, cfg)
            if body.get("apply_to_same_stations"):
                spread_stations(s, b, cfg)
            return config_view(s, b)

    def spread_stations(s, b, cfg) -> int:
        """A station name is a fact about a stretch of line: set it once for every bridge between the same two stations."""
        from .kpconfig import initial_config

        mine = initial_config(s.composer, b)["stations"]
        n = 0
        for other in s.bridges:
            if other.key == b.key or not other.anchor:
                continue
            theirs = initial_config(s.composer, other)["stations"]
            if all(theirs[k]["name"]["value"] == mine[k]["name"]["value"] for k in ("previous", "next")):
                oc = s.kp_config(other)
                for k in ("previous", "next"):
                    for f in ("name", "note"):
                        set_value(oc, f"stations.{k}.{f}", cfg["stations"][k][f]["value"])
                s.kp_saved[other.key] = oc
                n += 1
        s.save_configs(root_of(s))
        return n

    @app.post("/api/config/{key}/reset")
    def reset_config(key: str):
        b = bridge_or_404(key)
        s = st.need()
        with st.lock:
            s.load_configs(root_of(s))
            s.kp_saved.pop(b.key, None)
            s.save_configs(root_of(s))
            return config_view(s, b)

    @app.post("/api/config/{key}/direction")
    def direction(key: str, body: dict):
        """Free words in; rules first, the model only if the rules cannot read them; the result said back in words."""
        b = bridge_or_404(key)
        s = st.need()
        text = str(body.get("instruction", ""))[:300]
        with st.lock:
            s.load_configs(root_of(s))
            cfg = s.kp_config(b)
            base = s.composer._rotation(b, 180.0)[0]
            state = {"reverse": cfg["direction"]["reverse"], "rotate_deg": cfg["direction"]["rotate_deg"]}
            new = interpret_direction(text, base, state)
            how = "rules"
            if new is None:
                new = vlm.direction_from_model(text, state)
                how = "vision model"
            if new is None:
                raise HTTPException(422, "could not read a direction in that instruction; try 'reverse' or 'north up'")
            cfg["direction"].update(new, instruction=text, explanation=explain_direction(base, new), read_by=how)
            store(s, b, cfg)
            return config_view(s, b)

    def read_sections(s, b, cfg) -> dict:
        """The section before the bridge, then the bridge's own with that reading as memory and both neighbours shown."""
        from .sections import analyse, record, section_of

        if b.chainage is None:
            return {"ok": False, "message": "no chainage, so no section to read", "suggestions": []}
        i = section_of(b.chainage)
        try:
            results = analyse(s, [i - 1, i], progress=lambda m: None)
        except RuntimeError as exc:
            return {"ok": False, "message": str(exc), "suggestions": []}
        summary = record(s, root_of(s), results)
        mine = next((r for r in results if r["index"] == i), {})
        if mine.get("status") != "READ":
            return {"ok": False, "message": f"section not read: {mine.get('status')}", "suggestions": []}
        c = mine["compare"]
        msg = (
            f"read CH {mine['start']:g}-{mine['end']:g}: agrees on {', '.join(c['agree']) or 'none'}"
            + (f"; model also sees {', '.join(c['model_only'])}" if c["model_only"] else "")
            + (f"; engine has {', '.join(c['engine_only'])} the model did not see" if c["engine_only"] else "")
            + f"; {len(c['posts'])} grade post note(s); {summary['discarded']} unwritten value(s) discarded"
        )
        return {"ok": True, "message": msg, "suggestions": [], "notes": mine["found"].get("continues", "")}

    @app.post("/api/config/{key}/vlm/{task}")
    def vlm_task(key: str, task: str):
        """Detect reads the source; validate compares the drawn plan with it. Both only add suggestions."""
        b = bridge_or_404(key)
        s = st.need()
        if task not in ("detect", "validate"):
            raise HTTPException(404, "unknown task")
        with st.lock:
            s.load_configs(root_of(s))
            cfg = s.kp_config(b)
            if task == "detect":
                res = read_sections(s, b, cfg)
            else:
                sheet, tpl, _ = s.compose_plan(b)
                doc = sheet_to_doc(sheet, tpl)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "p.png"
                    render_doc(doc, sheet, {"png": path}, dpi=110)
                    res = vlm.validate_plan(s, b, cfg, path.read_bytes())
            cfg = s.kp_config(b)  # the section run may have filed suggestions of its own meanwhile
            known = {(x["field"], json.dumps(x["value"])) for x in cfg.get("suggestions", [])}
            for sug in res["suggestions"]:
                if (sug["field"], json.dumps(sug["value"])) not in known:
                    cfg.setdefault("suggestions", []).append(sug)
            store(s, b, cfg)
            return {**config_view(s, b), "model": {"ok": res["ok"], "message": res["message"], "notes": res.get("notes", "")}}

    @app.post("/api/config/{key}/suggestions/{sid}")
    def act_on_suggestion(key: str, sid: str, body: dict):
        b = bridge_or_404(key)
        s = st.need()
        action = body.get("action")
        if action not in ("accept", "dismiss"):
            raise HTTPException(422, "action is accept or dismiss")
        with st.lock:
            s.load_configs(root_of(s))
            cfg = s.kp_config(b)
            sug = next((x for x in cfg.get("suggestions", []) if x["id"] == sid), None)
            if sug is None:
                raise HTTPException(404, "no such suggestion")
            if action == "accept" and sug["field"] != "bridge.present":
                # a person chose it, so it carries the model's name and the person's confirmation
                set_value(cfg, sug["field"], sug["value"], source="vlm")
            sug["status"] = "accepted" if action == "accept" else "dismissed"
            store(s, b, cfg)
            return config_view(s, b)

    @app.post("/api/export")
    def export(req: ExportRequest):
        s = st.need()
        bad = set(req.formats) - set(DEFAULT_FORMATS)
        if bad:
            raise HTTPException(422, f"unknown formats {sorted(bad)}")
        job = uuid.uuid4().hex[:10]
        st.jobs[job] = {"state": "running", "message": "starting", "started": time.time()}

        def work():
            try:
                with st.lock:
                    r = export_all(
                        s,
                        st.out,
                        formats=tuple(req.formats),
                        orientation=req.orientation,
                        only=req.keys,
                        replace=req.replace,
                        progress=lambda m: st.jobs[job].update(message=m),
                    )
                st.jobs[job] = {"state": "done", "message": "finished", "result": r["summary"]}
            except Exception as exc:  # the page shows it, the server stays up
                st.jobs[job] = {"state": "failed", "message": f"{type(exc).__name__}: {exc}"}

        threading.Thread(target=work, daemon=True).start()
        return {"job": job}

    @app.get("/api/jobs/{job}")
    def job_status(job: str):
        if job not in st.jobs:
            raise HTTPException(404, "no such job")
        return st.jobs[job]

    @app.get("/api/files/{key}/{name}")
    def files(key: str, name: str):
        s = st.need()
        if not SAFE_KEY.match(key) or not SAFE_FILE.match(name):
            raise HTTPException(400, "bad name")
        path = st.out / drawing_id(s.model) / "keyplans" / key / name
        if not path.is_file():
            raise HTTPException(404, "not generated yet")
        return FileResponse(path)

    def generated() -> list[dict]:
        """What is really on disk, per the last run's manifest; a listed file that has gone is left out."""
        s = st.need()
        root = st.out / drawing_id(s.model)
        path = root / "manifest.json"
        if not path.is_file():
            return []
        rows = []
        for e in json.loads(path.read_text("utf-8"))["extracts"]:
            key = e["bridge_key"]
            folder = root / "keyplans" / key
            files = {
                fmt: {"name": info["path"], "bytes": (folder / info["path"]).stat().st_size}
                for fmt, info in e.get("files", {}).items()
                if (folder / info["path"]).is_file()
            }
            if not files:
                continue
            b = s.bridge(key)
            rows.append(
                {
                    "key": key,
                    "label": b.label if b else key,
                    "kind": b.kind if b else None,
                    "chainage": b.chainage if b else None,
                    "span": b.span if b else None,
                    "scale": e.get("scale"),
                    "validation": e.get("validation"),
                    "reasons": e.get("errors", []) + e.get("warnings", []),
                    "files": files,
                }
            )
        return sorted(rows, key=lambda r: (r["chainage"] is None, r["chainage"] or 0.0, r["key"]))

    @app.get("/api/thumb/{key}")
    def thumb(key: str):
        """A small copy for the gallery, made once. The full plans are too heavy to load by the hundred."""
        s = st.need()
        if not SAFE_KEY.match(key):
            raise HTTPException(400, "bad name")
        folder = st.out / drawing_id(s.model) / "keyplans" / key
        source = folder / f"{key}.png"
        if not source.is_file():
            raise HTTPException(404, "not generated yet")
        small = folder / "thumb.jpg"
        if not small.is_file() or small.stat().st_mtime < source.stat().st_mtime:
            with Image.open(source) as im:
                im = im.convert("RGB")
                im.thumbnail((720, 720), Image.LANCZOS)
                im.save(small, quality=82)
        return FileResponse(small, media_type="image/jpeg")

    @app.get("/api/generated")
    def generated_list():
        return generated()

    @app.get("/api/download")
    def download(background: BackgroundTasks, format: str = "dxf", status: str = "", q: str = ""):
        """A zip of the generated files, narrowed the same way the page narrows its list."""
        wanted = list(DEFAULT_FORMATS) if format == "all" else [format]
        if not set(wanted) <= set(DEFAULT_FORMATS):
            raise HTTPException(422, "unknown format")
        s = st.need()
        root = st.out / drawing_id(s.model) / "keyplans"
        needle = q.lower()
        rows = [
            r
            for r in generated()
            if (not status or r["validation"] == status)
            and (not needle or needle in f"{r['label']} {r['chainage']} {r['span']} {r['kind']}".lower())
        ]
        tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
        tmp.close()
        count = 0
        with zipfile.ZipFile(tmp.name, "w", zipfile.ZIP_DEFLATED) as z:
            for r in rows:
                for fmt in wanted:
                    info = r["files"].get(fmt)
                    if info:
                        z.write(root / r["key"] / info["name"], f"{r['key']}/{info['name']}" if format == "all" else info["name"])
                        count += 1
        if not count:
            Path(tmp.name).unlink(missing_ok=True)
            raise HTTPException(404, "no generated files match")
        background.add_task(Path(tmp.name).unlink, missing_ok=True)
        return FileResponse(tmp.name, filename=f"key-plans-{format}.zip", media_type="application/zip")

    @app.get("/api/audit")
    def audit():
        """How the last export stands: what is validated, what is missing, how the engine did. Read fresh each time, so
        readings and suggestions added since the export show at once; the checks themselves refresh on the next export."""
        s = st.need()
        root = st.out / drawing_id(s.model)
        if not (root / "manifest.json").is_file():
            raise HTTPException(404, "export first: there is nothing to audit yet")
        return audit_run(root)

    @app.get("/api/report/{name}")
    def report(name: str):
        s = st.need()
        allowed = {
            "manifest.json": "manifest.json",
            "review-report.json": "review-report.json",
            "bridges.csv": "index/bridges.csv",
            "audit-report.json": "audit-report.json",
            "AUDIT.md": "AUDIT.md",
            "section-review.json": "section-review.json",
            "curve-review.json": "curve-review.json",
        }
        if name not in allowed:
            raise HTTPException(404, "unknown report")
        path = st.out / drawing_id(s.model) / allowed[name]
        if not path.is_file():
            raise HTTPException(404, "not generated yet")
        return FileResponse(path, filename=name)

    @app.get("/api/dxf/meta")
    def dxf_meta():
        """What the parser read from the drawing: layers and their colours, counts, extents, and what it left alone."""
        return st.need().viewer.meta()

    @app.get("/api/dxf/view")
    def dxf_view(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        z: float,
        off: str = "",
        text: bool = True,
        hatch: bool = False,
        budget: int = DEFAULT_BUDGET,
    ):
        """The parsed drawing inside a window, at the detail that zoom `z` (screen pixels per drawing unit) can show.
        One binary block, laid out as `dxfview.encode` describes."""
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1, z)) or x1 <= x0 or y1 <= y0 or z <= 0:
            raise HTTPException(422, "the window must be finite with x1 > x0 and y1 > y0, and the zoom above zero")
        if not LAYER_LIST.fullmatch(off):
            raise HTTPException(422, "off lists layer numbers separated by commas")
        hidden = [int(i) for i in off.split(",") if i]
        blob = st.need().viewer.window(x0, y0, x1, y1, z, off=hidden, text=text, hatch=hatch, budget=budget)
        return Response(blob, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})

    return app


def _row(b) -> dict:
    return {
        "key": b.key,
        "label": b.label,
        "kind": b.kind,
        "status": b.status,
        "chainage": b.chainage,
        "span": b.span,
        "construction": b.construction,
        "anchor": b.anchor,
        "confidence": b.confidence,
        "review_status": b.review_status,
        "warnings": b.warnings,
    }
