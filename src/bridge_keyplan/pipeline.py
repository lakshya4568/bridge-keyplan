"""Ties the stages together: cache, session, overrides, batch export, reports."""

from __future__ import annotations

import csv
import dataclasses
import json
import os
import pickle
import re
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import ezdxf
import numpy as np
import shapely

from . import __version__
from .clip import MARK_PREFIX, clip_document
from .detect import Analysis, analyze
from .dxfstream import ENTITY_KINDS, DrawingModel, read_drawing, sha256_file
from .dxfview import DxfView
from .engdata import read_engineering, read_stations
from .frame import Frame, bridge_height, compute_frame, label_points, leader_points, suggested_scale
from .keyplan import Composer, Sheet, load_template
from .kpconfig import initial_config
from .kpconfig import merge as merge_config
from .network import LEADERISH, LineIndex
from .profile import Profile, load_profile
from .records import Bridge
from .refplan import compose_reference, reference_checks
from .render import add_marks, render_frame
from .roles import classify
from .sheetio import render_doc, sheet_to_doc, validate_facts, validate_file
from .subdoc import SubdocBuilder

CACHE_VERSION = 2  # 2: hatches are read from their boundary loops only
MIN_TEXT_MM = 1.5
DEFAULT_FORMATS = ("png", "svg", "pdf", "dxf")
OVERRIDABLE = (
    "bridge_id",
    "label",
    "kind",
    "status",
    "chainage",
    "chainage_proposed",
    "anchor",
    "span",
    "construction",
)


def default_cache() -> Path:
    return Path(os.environ.get("BRIDGE_KEYPLAN_CACHE", Path.cwd() / ".cache"))


def open_model(path: str | Path, cache: Path | None = None, progress=print) -> DrawingModel:
    """Parse once per file content; the model is cheap to reload."""
    path = Path(path)
    cache = cache or default_cache()
    cache.mkdir(parents=True, exist_ok=True)
    sha = sha256_file(path)
    file = cache / f"{sha[:24]}.v{CACHE_VERSION}.model.pkl"
    if file.exists():
        progress(f"reading cached model of {path.name}")
        model = DrawingModel.load(file)
        model.path = str(path)
        return model
    progress(f"parsing {path.name} ({path.stat().st_size / 1e6:.0f} MB)")
    model = read_drawing(path)
    model.save(file)
    return model


def drawing_id(model: DrawingModel) -> str:
    stem = re.sub(r"[^A-Za-z0-9]+", "_", Path(model.path).stem).strip("_")[:48]
    return f"{stem}_{model.sha256[:8]}"


class Session:
    """One drawing, analysed. Holds what later steps need, so previews do not re-parse."""

    def __init__(self, model: DrawingModel, profile: Profile, overrides: dict | None = None):
        self.model = model
        self.profile = profile
        self.analysis: Analysis = analyze(model, profile)
        self.bridges: list[Bridge] = self.analysis.bridges
        self.overrides: dict = overrides or {}
        self.apply_overrides()
        self.index = LineIndex(model, tuple(range(len(ENTITY_KINDS))))
        pts = np.array([[t.x, t.y] for t in model.texts]) if model.texts else np.zeros((0, 2))
        self.text_tree = shapely.STRtree(shapely.points(pts))
        self._composer: Composer | None = None
        self.kp_saved: dict[str, dict] = {}  # the person's key plan settings, by bridge
        self.style = "reference"
        self._viewer: DxfView | None = None
        self._viewer_lock = threading.Lock()

    def kp_config(self, b: Bridge) -> dict:
        """The drawing's reading under whatever the person set."""
        return merge_config(initial_config(self.composer, b), self.kp_saved.get(b.key))

    def compose_plan(self, b: Bridge) -> tuple[Sheet, dict, dict]:
        """(sheet, template, config) in the session's style."""
        if self.style == "reference":
            cfg = self.kp_config(b)
            tpl = load_template("keyplan_reference.json")
            return compose_reference(self.composer, b, cfg, tpl), tpl, cfg
        return self.composer.compose(b), self.composer.tpl, {}

    def load_configs(self, root: Path) -> None:
        path = root / "keyplan-config.json"
        if path.is_file() and not self.kp_saved:
            self.kp_saved = json.loads(path.read_text("utf-8"))

    def save_configs(self, root: Path) -> None:
        root.mkdir(parents=True, exist_ok=True)
        (root / "keyplan-config.json").write_text(json.dumps(self.kp_saved, indent=1, default=str), "utf-8")

    @property
    def viewer(self) -> DxfView:
        """The drawing as the page's DXF view reads it, built when the page first asks."""
        with self._viewer_lock:
            if self._viewer is None:
                self._viewer = DxfView(self.model)
            return self._viewer

    @property
    def composer(self) -> Composer:
        """Engineering facts and roles, read once when first needed."""
        if self._composer is None:
            index = LineIndex(self.model, LEADERISH, max_vertices=6)
            eng = read_engineering(self.model, self.analysis.lines, self.profile, index)
            roles = classify(self.model, self.analysis.network, self.bridges, self.profile)
            stations = read_stations(self.analysis.lines, self.profile.source.get("station_pattern"), self.bridges)
            self._composer = Composer(self.model, self.analysis, eng, roles, load_template(), stations)
        return self._composer

    def bridge(self, key: str) -> Bridge | None:
        return next((b for b in self.bridges if b.key == key), None)

    def apply_overrides(self) -> None:
        """Corrections are data on top of the detection, so re-running never loses them."""
        for key, change in self.overrides.items():
            b = self.bridge(key)
            if b is None:
                continue
            for name in OVERRIDABLE:
                if name in change:
                    setattr(b, name, change[name])
            status = change.get("review_status")
            if status:
                b.review_status = status
            elif any(name in change for name in OVERRIDABLE):
                b.review_status = "USER_MODIFIED"
            if "duplicate_of" in change:
                b.review_status = "REJECTED"
                b.warnings.append(f"USER_MARKED_DUPLICATE_OF:{change['duplicate_of']}")

    def set_override(self, key: str, change: dict) -> Bridge:
        merged = {**self.overrides.get(key, {}), **change}
        self.overrides[key] = merged
        self.apply_overrides()
        return self.bridge(key)

    def frame(self, b: Bridge, orientation: str | None = None, margin: float | None = None) -> Frame:
        change = self.overrides.get(b.key, {})
        orient = orientation or change.get("orientation", "original")
        scale = margin if margin is not None else change.get("margin", 1.0)
        fr = compute_frame(b, self.analysis, self.model, self.profile, self.bridges, orient, scale)
        box = change.get("frame")
        if box:
            fr.u0, fr.v0, fr.u1, fr.v1 = box
            fr.expansions.append("user")
        return fr

    def entities_in(self, fr: Frame) -> list[int]:
        poly = shapely.Polygon(fr.corners_wcs())
        rows = self.index.tree.query(poly, predicate="intersects")
        srcs = {int(s) for s in self.model.src[self.index.ids[rows]]}
        srcs |= {self.model.texts[int(i)].src for i in self.text_tree.query(poly, predicate="intersects")}
        return sorted(srcs)


def check_frame(b: Bridge, fr: Frame, session: Session) -> list[dict]:
    """Checks that need the drawing model. They run before the slow rendering."""
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str = "", level: str = "ERROR"):
        checks.append({"check": name, "ok": bool(ok), "level": level, "detail": detail})

    def outside(pts: np.ndarray) -> int:
        if not len(pts):
            return 0
        loc = fr.to_local(pts)
        return int(((loc[:, 0] < fr.u0) | (loc[:, 0] > fr.u1) | (loc[:, 1] < fr.v0) | (loc[:, 1] > fr.v1)).sum())

    add("ANCHOR_IN_FRAME", outside(np.array([b.anchor])) == 0)
    n = outside(label_points(b, session.analysis))
    add("LABEL_IN_FRAME", n == 0, f"{n} corners outside")
    n = outside(leader_points(b, session.model))
    add("LEADER_IN_FRAME", n == 0, f"{n} vertices outside", "WARNING")
    h = bridge_height(b, session.analysis)
    scale = suggested_scale(fr)
    mm = h * 1000 / scale
    add("TEXT_READABLE", mm >= MIN_TEXT_MM, f"{mm:.1f} mm at 1:{scale}", "WARNING")
    # normal where bridges sit closer together than a frame is wide, so it informs and does not warn
    add("NO_NEIGHBOUR_IN_FRAME", not fr.neighbours, ",".join(fr.neighbours[:6]), "INFO")
    add("FRAME_NOT_DEGENERATE", fr.width > 0 and fr.height > 0, f"{fr.width:.0f} x {fr.height:.0f}")
    return checks


def verify_dxf(path: Path, fr: Frame, expected_layers: set[str]) -> dict:
    """Reopen the written file. A file that saves is not yet a file that is right."""
    doc = ezdxf.readfile(path)
    aud = doc.audit()
    msp = doc.modelspace()
    n_outside = 0
    tol = max(fr.width, fr.height) * 1e-6
    u0, v0, u1, v1 = fr.u0 - tol, fr.v0 - tol, fr.u1 + tol, fr.v1 + tol
    count = 0
    pts: list[tuple[float, float]] = []
    for e in msp:
        count += 1
        if e.dxf.layer.startswith(MARK_PREFIX):
            continue
        kind = e.dxftype()
        if kind == "LINE":
            pts += [(e.dxf.start.x, e.dxf.start.y), (e.dxf.end.x, e.dxf.end.y)]
        elif kind == "LWPOLYLINE":
            pts += (
                [(x, y) for x, y in e.vertices_in_wcs_xy()]
                if hasattr(e, "vertices_in_wcs_xy")
                else [(v.x, v.y) for v in e.vertices_in_wcs()]
            )
    if pts:
        loc = fr.to_local(np.array(pts))
        n_outside = int(((loc[:, 0] < u0) | (loc[:, 0] > u1) | (loc[:, 1] < v0) | (loc[:, 1] > v1)).sum())
    missing = sorted(expected_layers - {ly.dxf.name for ly in doc.layers})
    return {
        "audit_errors": len(aud.errors),
        "entities": count,
        "vertices_outside_frame": n_outside,
        "missing_layers": missing,
        "layers": len(doc.layers),
    }


# ---- worker side: keeps only what a sub-document needs, so several can run in 8 GB


_worker: dict = {}


def _slim(model: DrawingModel) -> DrawingModel:
    return dataclasses.replace(
        model,
        xy=np.zeros((0, 2)),
        start=np.zeros(1, dtype=np.int64),
        kind=model.kind[:0],
        layer=model.layer[:0],
        color=model.color[:0],
        src=model.src[:0],
        texts=[],
    )


def _init_worker(path: str) -> None:
    with open(path, "rb") as f:
        _worker["model"] = pickle.load(f)
    _worker["builder"] = SubdocBuilder(_worker["model"])


def export_one(job: dict) -> dict:
    t0 = time.time()
    b: Bridge = job["bridge"]
    fr: Frame = job["frame"]
    folder = Path(job["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    result: dict = {"key": b.key, "files": {}, "ok": True, "errors": []}
    try:
        builder: SubdocBuilder = _worker["builder"]
        doc, audit = builder.load(job["srcs"])
        add_marks(doc, b, fr, job["height"])
        formats = job["formats"]
        visual = {f: folder / f"{b.key}.{f}" for f in formats if f != "dxf"}
        if visual:
            sizes = render_frame(doc, fr, visual, theme=job["theme"], dpi=job["dpi"])
            for f, n in sizes.items():
                result["files"][f] = {"path": visual[f].name, "bytes": n}
        if "dxf" in formats:
            layers = {e.dxf.layer for e in doc.modelspace()}
            report = clip_document(doc, fr)
            fix = doc.audit()
            path = folder / f"{b.key}.dxf"
            doc.saveas(path)
            check = verify_dxf(path, fr, layers)
            result["files"]["dxf"] = {"path": path.name, "bytes": path.stat().st_size}
            result["dxf_check"] = check
            result["clip"] = {
                "kept": report.kept,
                "trimmed": report.trimmed,
                "removed": report.removed,
                "exploded": report.exploded,
                "approximated": len(report.approximated),
                "unclipped": report.unclipped[:20],
                "audit_fixes": len(fix.fixes),
            }
            result["source_handles"] = len(report.trace)
            (folder / "trace.json").write_text(json.dumps(report.trace), "utf-8")
            if check["audit_errors"]:
                result["ok"] = False
                result["errors"].append(f"{check['audit_errors']} audit errors")
            if check["vertices_outside_frame"]:
                result["ok"] = False
                result["errors"].append(f"{check['vertices_outside_frame']} vertices outside frame")
    except Exception as exc:  # one bridge must not take the batch down; the failure is reported by name
        result["ok"] = False
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["seconds"] = round(time.time() - t0, 2)
    return result


def export_sheet(job: dict) -> dict:
    """One composed key plan. Needs no drawing data, so a worker holds almost nothing."""
    t0 = time.time()
    sheet: Sheet = job["sheet"]
    b: Bridge = job["bridge"]
    folder = Path(job["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    key = sheet.key
    result: dict = {"key": key, "bridge_key": key, "files": {}, "ok": True, "errors": [], "scale": sheet.scale}
    try:
        doc = sheet_to_doc(sheet, job["template"])
        path = folder / f"{key}.dxf"
        doc.saveas(path)
        result["files"]["dxf"] = {"path": path.name, "bytes": path.stat().st_size}
        visual = {f: folder / f"{key}.{f}" for f in job["formats"] if f != "dxf"}
        for f, n in render_doc(doc, sheet, visual, theme=job["theme"], dpi=job["dpi"]).items():
            result["files"][f] = {"path": visual[f].name, "bytes": n}
        content = reference_checks(sheet, b, job["config"]) if job.get("config") else validate_facts(sheet, b)
        result["checks"] = validate_file(path, sheet, job["foreign_ids"]) + content
    except Exception as exc:  # a failure is reported by name; the rest of the batch carries on
        result["ok"] = False
        result["checks"] = []
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["seconds"] = round(time.time() - t0, 2)
    return result


def export_keyplans(session: Session, root: Path, formats, only, workers, theme, dpi, progress) -> tuple[dict, float]:
    _ = session.composer  # read the drawing's engineering facts once, before any plan
    session.load_configs(root)
    selected = [b for b in session.bridges if b.review_status != "REJECTED" and b.anchor and (not only or b.key in only)]
    ids = sorted({b.bridge_id for b in session.bridges if b.bridge_id})
    jobs, sheets = [], {}
    extracts: dict = {}
    for b in selected:
        try:
            sheet, tpl, cfg = session.compose_plan(b)
        except Exception as exc:  # reported by name; every other bridge still gets its plan
            extracts[b.key] = {
                "key": b.key,
                "bridge_key": b.key,
                "ok": False,
                "checks": [],
                "files": {},
                "scale": None,
                "errors": [f"COMPOSE_FAILED {type(exc).__name__}: {exc}"],
                "facts": {},
                "counts": {},
                "frame": {},
            }
            continue
        sheets[b.key] = sheet
        jobs.append(
            {
                "sheet": sheet,
                "bridge": b,
                "folder": str(root / "keyplans" / b.key),
                "formats": tuple(formats),
                "theme": theme,
                "dpi": dpi,
                "template": tpl,
                "config": cfg,
                "foreign_ids": [i for i in ids if i != b.bridge_id],
            }
        )
    t0 = time.time()
    workers = workers or max(1, min(4, (os.cpu_count() or 2) - 2))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, fut in enumerate(as_completed([pool.submit(export_sheet, j) for j in jobs]), 1):
            r = fut.result()
            extracts[r["key"]] = r
            if n % 25 == 0 or n == len(jobs):
                progress(f"{n}/{len(jobs)} key plans, {time.time() - t0:.0f} s")
    for key, sheet in sheets.items():
        ex = extracts[key]
        ex["frame"] = {
            "scale": sheet.scale,
            "half_window_m": sheet.half_window,
            "rotation_deg": sheet.angle_deg,
            "origin_wcs": sheet.origin,
        }
        ex["facts"] = sheet.facts
        ex["counts"] = sheet.counts
    return extracts, time.time() - t0


def _bridge_row(b: Bridge, extract: dict | None) -> dict:
    return {
        "key": b.key,
        "bridge_id": b.bridge_id or "",
        "label": b.label,
        "kind": b.kind or "",
        "status": b.status,
        "chainage": "" if b.chainage is None else b.chainage,
        "chainage_proposed": "" if b.chainage_proposed is None else b.chainage_proposed,
        "span": b.span or "",
        "construction": b.construction or "",
        "anchor_x": "" if not b.anchor else round(b.anchor[0], 3),
        "anchor_y": "" if not b.anchor else round(b.anchor[1], 3),
        "anchor_method": b.anchor_method,
        "confidence": b.confidence,
        "review_status": b.review_status,
        "warnings": ";".join(b.warnings),
        "export_ok": "" if extract is None else extract.get("ok"),
    }


def overview(session: Session, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    net = session.analysis.network
    fig, ax = plt.subplots(figsize=(16, 11), dpi=150)
    segs = [session.model.points(int(net.prims[r])) for r in net.voted_rows()]
    ax.add_collection(LineCollection(segs, colors="#8a8f98", linewidths=0.6))
    groups = {
        "AUTO_CONFIRMED": ("#1b7f4b", "auto-confirmed"),
        "NEEDS_REVIEW": ("#d97706", "needs review"),
        "USER_CONFIRMED": ("#2563eb", "user confirmed"),
        "USER_MODIFIED": ("#2563eb", "user modified"),
    }
    for status, (color, name) in groups.items():
        pts = np.array([b.anchor for b in session.bridges if b.review_status == status and b.anchor] or np.zeros((0, 2)))
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=9, c=color, label=f"{name} ({len(pts)})", zorder=3)
    if segs:
        allp = np.concatenate(segs)
        lo, hi = np.percentile(allp, [0.1, 99.9], axis=0)
        pad = (hi - lo) * 0.03
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.set_aspect("equal")
    ax.legend(loc="lower right", frameon=False)
    ax.set_title(Path(session.model.path).name, fontsize=10)
    ax.ticklabel_format(useOffset=False, style="plain")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def export_all(
    session: Session,
    out_root: Path,
    formats=DEFAULT_FORMATS,
    orientation: str | None = None,
    only: list[str] | None = None,
    workers: int | None = None,
    theme: str = "light",
    dpi: int = 200,
    replace: bool = False,
    cache: Path | None = None,
    progress=print,
    mode: str = "keyplan",
) -> dict:
    model = session.model
    root = out_root / drawing_id(model)
    manifest_path = root / "manifest.json"
    if manifest_path.exists() and not replace and not only:
        raise FileExistsError(f"{root} already holds a run; pass --replace to write over it")
    for sub in ("keyplans", "index", "previews"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    if mode == "keyplan":
        extracts, seconds = export_keyplans(session, root, formats, only, workers, theme, dpi, progress)
        _finish_extracts(session, root, extracts)
        return write_reports(session, root, extracts, list(formats), "alignment", seconds, partial=bool(only))

    cache = cache or default_cache()
    cache.mkdir(parents=True, exist_ok=True)
    slim = cache / f"{model.sha256[:24]}.v{CACHE_VERSION}.worker.pkl"
    if not slim.exists():
        with slim.open("wb") as f:
            pickle.dump(_slim(model), f, protocol=pickle.HIGHEST_PROTOCOL)

    selected = [b for b in session.bridges if b.review_status != "REJECTED" and b.anchor and (not only or b.key in only)]
    jobs, extracts = [], {}
    for b in selected:
        fr = session.frame(b, orientation)
        extracts[b.key] = {
            "bridge_key": b.key,
            "frame": fr.to_dict(),
            "scale": suggested_scale(fr),
            "checks": check_frame(b, fr, session),
        }
        jobs.append(
            {
                "bridge": b,
                "frame": fr,
                "srcs": session.entities_in(fr),
                "height": bridge_height(b, session.analysis),
                "folder": str(root / "keyplans" / b.key),
                "formats": tuple(formats),
                "theme": theme,
                "dpi": dpi,
            }
        )
    workers = workers or max(1, min(4, (os.cpu_count() or 2) - 2))
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(slim),)) as pool:
        futures = [pool.submit(export_one, j) for j in jobs]
        for fut in as_completed(futures):
            r = fut.result()
            extracts[r["key"]].update(r)
            done += 1
            if done % 10 == 0 or done == len(jobs):
                progress(f"{done}/{len(jobs)} extracts, {time.time() - t0:.0f} s")

    _finish_extracts(session, root, extracts)
    return write_reports(session, root, extracts, list(formats), orientation or "original", time.time() - t0, partial=bool(only))


def _finish_extracts(session: Session, root: Path, extracts: dict) -> None:
    """Nothing is called finished until its checks are. Warnings send a plan to a person; errors fail it."""
    for key, ex in extracts.items():
        failed = [c["check"] for c in ex["checks"] if not c["ok"] and c["level"] == "ERROR"]
        if failed:
            ex["ok"] = False
            ex.setdefault("errors", []).extend(failed)
        warned = [c["check"] for c in ex["checks"] if not c["ok"] and c["level"] == "WARNING"]
        ex["warnings"] = warned
        ex["validation"] = "FAILED" if not ex.get("ok") else ("NEEDS_REVIEW" if warned else "PASSED")
        folder = root / "keyplans" / key
        folder.mkdir(parents=True, exist_ok=True)
        b = session.bridge(key)
        (folder / "extract.json").write_text(json.dumps({"bridge": b.to_dict(), **ex}, indent=1, default=str), "utf-8")


def write_reports(session: Session, root: Path, extracts: dict, formats, orientation, seconds, partial=False) -> dict:
    model = session.model
    previous = {}
    if partial and (root / "manifest.json").exists():
        previous = {e["bridge_key"]: e for e in json.loads((root / "manifest.json").read_text("utf-8"))["extracts"]}
    merged = {**previous, **extracts}
    rows = [_bridge_row(b, merged.get(b.key)) for b in session.bridges]
    with (root / "index" / "bridges.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["key"])
        w.writeheader()
        w.writerows(rows)
    (root / "index" / "bridges.json").write_text(json.dumps([b.to_dict() for b in session.bridges], indent=1), "utf-8")
    overview(session, root / "previews" / "overview.png")
    (root / "overrides.json").write_text(json.dumps(session.overrides, indent=1), "utf-8")
    ok = sum(1 for e in merged.values() if e.get("ok"))
    summary = {
        **{k: v for k, v in session.analysis.summary.items() if k not in ("identity_audit", "unlabeled_clusters", "alignments")},
        "extracts_requested": len(merged),
        "extracts_ok": ok,
        "extracts_failed": len(merged) - ok,
        "validated_clean": sum(1 for e in merged.values() if e.get("validation") == "PASSED"),
        "validated_with_warnings": sum(
            1 for e in merged.values() if e.get("validation") in ("NEEDS_REVIEW", "PASSED_WITH_WARNINGS")
        ),
        "possible_unlabeled": len(session.analysis.summary["unlabeled_clusters"]),
        "engineering": session.composer.eng.stats,
        "seconds": round(seconds, 1),
    }
    manifest = {
        "tool": "bridge-keyplan",
        "version": __version__,
        "source": {"path": model.path, "sha256": model.sha256, "dxf_version": model.version},
        "profile": session.profile.name,
        "scale": session.analysis.scale,
        "formats": formats,
        "orientation": orientation,
        "summary": summary,
        "extracts": sorted(merged.values(), key=lambda e: e["bridge_key"]),
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str), "utf-8")
    review = {
        "needs_review": [
            {
                "key": b.key,
                "label": b.label,
                "chainage": b.chainage,
                "kind": b.kind,
                "warnings": b.warnings,
                "rows": b.label_rows[:4],
                "anchor_method": b.anchor_method,
            }
            for b in session.bridges
            if b.review_status == "NEEDS_REVIEW"
        ],
        "failed_exports": [{"key": k, "errors": e.get("errors", [])} for k, e in merged.items() if not e.get("ok")],
        "possible_unlabeled": session.analysis.summary["unlabeled_clusters"],
        "numbering_gaps": session.analysis.summary["numbering_gaps"],
        "identity_audit": session.analysis.summary["identity_audit"],
        "label_shapes_not_used": session.analysis.conventions,
    }
    (root / "review-report.json").write_text(json.dumps(review, indent=1), "utf-8")
    from .audit import audit_run, render_brief, write_audit

    report = audit_run(root)
    write_audit(root, report)
    print(render_brief(report))
    return {"root": str(root), "summary": summary, "audit": report["headline"]}


def load_session(dxf: str | Path, profile_path: str | None = None, overrides_path: str | None = None, progress=print) -> Session:
    model = open_model(dxf, progress=progress)
    overrides = json.loads(Path(overrides_path).read_text("utf-8")) if overrides_path else None
    return Session(model, load_profile(profile_path), overrides)


__all__ = ["DEFAULT_FORMATS", "Session", "export_sheet", "drawing_id", "export_all", "load_session", "open_model"]
