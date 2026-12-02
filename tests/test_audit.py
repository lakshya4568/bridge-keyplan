"""The audit of a finished run: tiers, gaps, completeness, curves, and the independent reading, from the run's own files."""

import json
import os
import time
from pathlib import Path

import pytest
from factory import Plan, Spec, build, post
from fastapi.testclient import TestClient

from bridge_keyplan import audit as au
from bridge_keyplan.cli import main
from bridge_keyplan.dxfstream import read_drawing
from bridge_keyplan.pipeline import Session, export_all
from bridge_keyplan.profile import load_profile
from bridge_keyplan.server import create_app

ERRORS = (
    "CHAINAGE_KNOWN TRACK_FOUND STANDARD_SYMBOL SYMBOL_HALVES_MATCH_TRACKS DIRECTION_AS_CONFIGURED GRADE_SHOWN "
    "NO_TEXT_OVERLAP NO_CLIPPED_TEXT NO_OTHER_BRIDGE_TEXT DXF_AUDIT_CLEAN LANDSCAPE TRACK_SHOWN BRIDGE_SYMBOL_SHOWN"
).split()
WARNINGS = (
    "EXISTING_TRACK_FOUND PROPOSED_TRACK_FOUND BOUNDARY_TOP BOUNDARY_BOTTOM BOUNDARY_SHOWN GRADE_POSTS_EXG ALL_POSTS_PLACED "
    "STATION_PREVIOUS STATION_NEXT VALUES_CONFIRMED NO_OPEN_SUGGESTIONS ZOOM_ADEQUATE TRACKS_ONE_PASS"
).split()


def checks(**broken):
    """Every check passing, except those named (value = the detail to give)."""
    out = [{"check": n, "ok": n not in broken, "level": "ERROR", "detail": broken.get(n, "")} for n in ERRORS]
    out += [{"check": n, "ok": n not in broken, "level": "WARNING", "detail": broken.get(n, "")} for n in WARNINGS]
    return out


def extract(key, ok=True, facts=None, **broken):
    return {"key": key, "bridge_key": key, "ok": ok, "errors": [], "checks": checks(**broken), "facts": facts or {}}


def detected(key, chainage, bridge_id, status="AUTO_CONFIRMED", confidence=0.9, warnings=()):
    return {
        "key": key,
        "label": f"BR.NO.{bridge_id}",
        "kind": "BRIDGE",
        "chainage": chainage,
        "bridge_id": bridge_id,
        "confidence": confidence,
        "review_status": status,
        "warnings": list(warnings),
    }


NEAR = {"number": "7", "kind": "EXG", "start": 100.0, "end": 400.0, "on": True, "box": "7|EXG|1,2"}


@pytest.fixture
def run(tmp_path):
    """A run folder with one bridge of every kind of trouble, and one of none."""
    root = tmp_path / "run"
    (root / "index").mkdir(parents=True)
    tracks_gone = {
        "TRACK_FOUND": "no track near the bridge",
        "STANDARD_SYMBOL": "none",
        "BRIDGE_SYMBOL_SHOWN": "",
        "TRACK_SHOWN": "",
        "GRADE_SHOWN": "",
        "VALUES_CONFIRMED": "stations.next.name",
    }
    extracts = [
        extract("A_NO_TRACK", ok=False, **tracks_gone),
        extract("B_STATION", STATION_NEXT="not in the drawing", VALUES_CONFIRMED="x"),
        extract("C_READY", VALUES_CONFIRMED="stations.next.name"),
        extract("D_DONE"),
        extract(
            "E_BEND",
            VALUES_CONFIRMED="x",
            facts={"track_turn_deg": 24.0, "curve_drawn": False, "curves_near": [NEAR | {"on": False}]},
        ),
        extract("F_DISPUTE", VALUES_CONFIRMED="x", facts={"track_turn_deg": 12.0, "curve_drawn": True, "curves_near": [NEAR]}),
        extract("G_DOUBT", VALUES_CONFIRMED="x"),
        extract("H_UNSEEN", VALUES_CONFIRMED="x"),
        extract("I_NO_PROPOSAL", PROPOSED_TRACK_FOUND="none in the drawing", VALUES_CONFIRMED="x"),
        extract("J_SUGGESTED"),
        extract("K_STRAIGHT", facts={"track_turn_deg": 0.5, "curve_drawn": True, "curves_near": []}),
    ]
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "tool": "bridge-keyplan",
                "source": {"path": "/x/plan.dxf", "sha256": "ab"},
                "summary": {
                    "unique_structures": 11,
                    "engineering": {
                        "posts": 10,
                        "posts_complete": 9,
                        "segments_with_levels": 5,
                        "segments_levels_agree": 4,
                        "curves": 8,
                        "curves_matched": 6,
                        "curve_points": 40,
                        "lines": {"UP": 3},
                    },
                },
                "extracts": extracts,
            }
        )
    )
    index = [
        detected("A_NO_TRACK", 1000.0, "1"),
        detected("B_STATION", 1100.0, "2"),
        detected("C_READY", 1200.0, "3"),
        detected("D_DONE", 1300.0, "4"),
        detected("E_BEND", 1400.0, "5"),
        detected("F_DISPUTE", 250.0, "6"),
        detected("G_DOUBT", 1500.0, "7", "NEEDS_REVIEW", 0.5, ["CHAINAGE_TRUNCATED"]),
        detected("H_UNSEEN", 1600.0, "11"),
        detected("I_NO_PROPOSAL", 1700.0, "8"),
        detected("J_SUGGESTED", 1800.0, "9"),
        detected("K_STRAIGHT", 1900.0, "10"),
    ]
    (root / "index" / "bridges.json").write_text(json.dumps(index))
    (root / "review-report.json").write_text(json.dumps({"numbering_gaps": [12], "possible_unlabeled": [{"x": 1}]}))
    (root / "keyplan-config.json").write_text(
        json.dumps({"J_SUGGESTED": {"suggestions": [{"status": "open"}, {"status": "dismissed"}]}})
    )
    compare = {
        "agree": ["10"],
        "model_only": ["99"],
        "engine_only": ["11"],
        "posts": [{"issue": "x"}],
        "curve_points": {"agree": 3, "model_only": [], "engine_only": []},
    }
    (root / "section-review.json").write_text(
        json.dumps(
            {
                "5": {
                    "index": 5,
                    "start": 1500.0,
                    "end": 1800.0,
                    "status": "READ",
                    "found": {"grade_posts": [{}, {}, {}, {}]},
                    "compare": compare,
                    "discarded": 2,
                },
                "6": {"index": 6, "start": 1800.0, "end": 2100.0, "status": "MODEL_FAILED TimeoutError"},
            }
        )
    )
    box = {
        "key": "7|EXG|1,2",
        "number": "7",
        "kind": "EXG",
        "status": "READ",
        "compare": {
            "status": "DIFFERS",
            "confirmed": ["radius"],
            "unconfirmed": [],
            "issues": [{"field": "se", "engine": "50", "model": "60"}],
        },
    }
    other = {
        "key": "9|PRO|5,5",
        "number": "9",
        "kind": "PRO",
        "status": "READ",
        "compare": {"status": "AGREE", "confirmed": ["radius", "degree"], "unconfirmed": [], "issues": []},
    }
    (root / "curve-review.json").write_text(json.dumps({box["key"]: box, other["key"]: other}))
    return root


def by_key(report):
    return {b["key"]: b for b in report["bridges"]}


def test_every_key_plan_lands_in_the_tier_its_worst_problem_gives(run):
    r = au.audit_run(run)
    tier = {k: b["tier"] for k, b in by_key(r).items()}
    assert tier["A_NO_TRACK"] == "failed"
    assert tier["B_STATION"] == tier["E_BEND"] == tier["F_DISPUTE"] == tier["G_DOUBT"] == tier["H_UNSEEN"] == "needs_data"
    assert tier["C_READY"] == tier["I_NO_PROPOSAL"] == tier["J_SUGGESTED"] == "ready_to_confirm"
    assert tier["D_DONE"] == tier["K_STRAIGHT"] == "confirmed"
    h = r["headline"]
    assert h["tiers"] == {"failed": 1, "needs_data": 5, "ready_to_confirm": 3, "confirmed": 2}
    assert h["validated"] == 5 and h["validated_pct"] == round(100 * 5 / 11, 1) and h["key_plans"] == 11


def test_consequences_are_told_under_their_cause_not_as_gaps_of_their_own(run):
    a = by_key(au.audit_run(run))["A_NO_TRACK"]
    codes = [g["code"] for g in a["gaps"]]
    assert codes == ["TRACK_FOUND", "VALUES_CONFIRMED"]
    track = a["gaps"][0]
    assert track["severity"] == "critical" and set(track["also"]) == {
        "STANDARD_SYMBOL",
        "BRIDGE_SYMBOL_SHOWN",
        "TRACK_SHOWN",
        "GRADE_SHOWN",
    }
    assert "no track near the bridge" in track["detail"] and track["action"]
    assert a["completeness"] < 1.0 and "track" in a["missing"]  # the score still sees every check


def test_a_missing_proposal_is_information_not_a_gap_that_blocks(run):
    i = by_key(au.audit_run(run))["I_NO_PROPOSAL"]
    assert {g["code"]: g["severity"] for g in i["gaps"]} == {"PROPOSED_TRACK_FOUND": "info", "VALUES_CONFIRMED": "confirm"}


def test_derived_gaps_come_from_curves_detection_the_reading_and_suggestions(run):
    b = by_key(au.audit_run(run))
    assert [g["code"] for g in b["E_BEND"]["gaps"]] == ["CURVE_BEND_NO_TABLE", "VALUES_CONFIRMED"]
    assert "24 degrees" in b["E_BEND"]["gaps"][0]["detail"] and "C.NO.7" in b["E_BEND"]["gaps"][0]["detail"]
    assert (
        "CURVE_DETAILS_DISPUTED" in [g["code"] for g in b["F_DISPUTE"]["gaps"]]
        and b["F_DISPUTE"]["curve"]["reading"] == "differs"
    )
    assert "se: engine 50, reading 60" in b["F_DISPUTE"]["gaps"][0]["detail"] + b["F_DISPUTE"]["gaps"][1]["detail"]
    assert "CHAINAGE_TRUNCATED" in [g for g in b["G_DOUBT"]["gaps"] if g["code"] == "LOW_CONFIDENCE"][0]["detail"]
    assert "NOT_SEEN_IN_READING" in [g["code"] for g in b["H_UNSEEN"]["gaps"]] and b["H_UNSEEN"]["reading"] == "not listed"
    assert [g["code"] for g in b["J_SUGGESTED"]["gaps"]] == ["OPEN_SUGGESTIONS"] and "1 open" in b["J_SUGGESTED"]["gaps"][0][
        "detail"
    ]


def test_completeness_counts_what_the_sheet_needs_and_ignores_what_does_not_apply(run):
    b = by_key(au.audit_run(run))
    assert b["D_DONE"]["completeness"] == 1.0 and b["D_DONE"]["missing"] == []
    assert b["B_STATION"]["missing"] == ["stations"] and b["B_STATION"]["completeness"] < 1.0
    assert b["E_BEND"]["missing"] == ["curve details"]  # a bend with no table is a missing item
    assert "curve details" not in b["D_DONE"]["missing"]  # no bend, no table: it does not apply


def test_curves_are_counted_by_how_far_the_track_turns_and_checked_against_the_reading(run):
    c = au.audit_run(run)["curves"]
    classes = {t["class"]: (t["sheets"], t["with_table"]) for t in c["turn"]}
    assert classes == {"straight": (1, 1), "gentle curve": (0, 0), "clear bend": (2, 1), "sharp turn": (0, 0)}
    assert c["turn_not_recorded"] == 8 and c["bend_without_table"] == ["E_BEND"] and c["table_on_straight"] == ["K_STRAIGHT"]
    assert c["drawing"] == {"curve_boxes": 8, "boxes_tied_to_a_chainage_range": 6, "curve_points": 40}
    boxes = c["boxes_reading"]
    assert (boxes["read"], boxes["agree"], boxes["differs"], boxes["agreement_pct"]) == (2, 1, 1, 50.0)
    assert boxes["bridges_on_a_curve"] == 1 and boxes["bridges_with_curve_details_disputed"] == 1
    assert boxes["disputed"][0]["number"] == "7" and boxes["disputed"][0]["issues"][0]["field"] == "se"


def test_the_independent_reading_is_reported_as_agreement_between_two_readers(run):
    ind = au.audit_run(run)["independent_reading"]
    assert ind["sections_read"] == 1 and ind["sections_not_read"] == [6] and ind["of_those_read"] == 1
    assert ind["rates"]["structures"] == {"agree": 1, "model_only": 1, "engine_only": 1, "rate": 33.3}
    assert ind["rates"]["grade_posts"]["rate"] == 75.0
    assert ind["structures_only_the_model_listed"] == ["99"] and "not proof" in ind["note"]
    assert ind["bridges_not_listed"] == ["H_UNSEEN"]


def test_gaps_are_listed_worst_first_with_what_to_do(run):
    r = au.audit_run(run)
    sev = [g["severity"] for g in r["gaps_by_code"]]
    assert sev == sorted(sev, key=au.SEVERITY_ORDER.__getitem__)
    first = r["gaps_by_code"][0]
    assert first["severity"] == "critical" and first["count"] == 1 and first["keys"] == ["A_NO_TRACK"] and first["action"]
    confirm = next(g for g in r["gaps_by_code"] if g["code"] == "VALUES_CONFIRMED")
    assert confirm["count"] == 8


def test_detection_and_engine_sections(run):
    r = au.audit_run(run)
    d = r["detection"]
    assert d["structures"] == 11 and d["numbering_gaps"] == [12] and d["possible_unlabeled"] == 1
    assert d["review_status"] == {"AUTO_CONFIRMED": 10, "NEEDS_REVIEW": 1} and d["confidence"]["low"] == 1
    e = r["engine"]
    assert e["post_completeness_pct"] == 90.0 and e["grade_arithmetic_agrees_pct"] == 80.0 and e["curve_boxes_tied_pct"] == 75.0
    assert "lines" not in e


def test_the_report_is_written_as_json_and_readable_text(run):
    r = au.audit_run(run)
    jpath, mpath = au.write_audit(run, r)
    assert json.loads(jpath.read_text())["headline"]["key_plans"] == 11
    text = mpath.read_text()
    for must in (
        "## Headline",
        "## What is missing",
        "## Every check",
        "## Curves",
        "## Independent reading",
        "A_NO_TRACK",
        "not proof",
    ):
        assert must in text
    assert "Track bends but the sheet has no curve details" in text and "E_BEND" in text
    assert au.render_brief(r).startswith("audit: 11 key plans")


def test_an_audit_needs_only_the_manifest_and_says_what_it_could_not_read(tmp_path):
    root = tmp_path / "bare"
    root.mkdir()
    with pytest.raises(FileNotFoundError):
        au.audit_run(root)
    (root / "manifest.json").write_text(json.dumps({"extracts": [extract("A")], "summary": {}}))
    (root / "section-review.json").write_text("{not json")
    r = au.audit_run(root)
    assert r["headline"]["key_plans"] == 1 and r["independent_reading"] is None and r["engine"] is None
    assert r["problems"] and "section-review.json" in r["problems"][0]
    assert "Not run for this drawing" in au.render_markdown(r)


def test_a_check_the_rules_do_not_know_is_still_judged_by_its_level(tmp_path):
    root = tmp_path / "r"
    root.mkdir()
    ex = {
        "key": "A",
        "bridge_key": "A",
        "ok": True,
        "checks": [{"check": "SOMETHING_NEW", "ok": False, "level": "ERROR", "detail": "d"}],
    }
    (root / "manifest.json").write_text(json.dumps({"extracts": [ex], "summary": {}}))
    g = au.audit_run(root)["bridges"][0]["gaps"][0]
    assert (g["code"], g["severity"], g["title"]) == ("SOMETHING_NEW", "critical", "Something new") and g["action"]


def test_the_newest_run_is_taken_when_given_an_output_folder(tmp_path):
    for name, age in (("old", 100), ("new", 0)):
        d = tmp_path / name
        d.mkdir()
        (d / "manifest.json").write_text("{}")
        os.utime(d / "manifest.json", (time.time() - age, time.time() - age))
    assert au.resolve_run(tmp_path).name == "new" and au.resolve_run(tmp_path / "old").name == "old"
    with pytest.raises(FileNotFoundError):
        au.resolve_run(tmp_path / "old" / "nothing")


def test_the_audit_command_prints_the_headline_and_fails_when_a_key_plan_failed(run, capsys):
    assert main(["audit", str(run)]) == 2
    out = capsys.readouterr().out
    assert "11 key plans" in out and "failed 1" in out and (run / "AUDIT.md").is_file()
    assert Path(out.strip().splitlines()[-1]).name == "audit-report.json"


# ---- with a real export


def plan_files(tmp_path):
    plan = Plan([Spec("1", 10500.0), Spec("2", 11000.0)])
    plan.extra = [post(plan, 10300.0, 700.0, "R 500", "R 200"), post(plan, 10700.0, 702.0, "R 200", "F 400")]
    p = tmp_path / "plan.dxf"
    build(plan, p)
    return p


def test_an_export_writes_its_own_audit_and_records_what_the_audit_reads(tmp_path):
    s = Session(read_drawing(plan_files(tmp_path)), load_profile())
    r = export_all(s, tmp_path / "out", workers=1)
    root = Path(r["root"])
    assert (root / "audit-report.json").is_file() and (root / "AUDIT.md").is_file()
    assert r["audit"]["key_plans"] == 2
    m = json.loads((root / "manifest.json").read_text())
    f = m["extracts"][0]["facts"]
    assert {"track_turn_deg", "track_entities", "curves_near"} <= set(f) and f["track_entities"] == 1
    assert m["summary"]["engineering"]["posts"] == 2
    checks = {c["check"]: c for c in m["extracts"][0]["checks"]}
    assert checks["TRACKS_ONE_PASS"]["ok"]
    report = json.loads((root / "audit-report.json").read_text())
    assert report["engine"]["post_completeness_pct"] == 100.0


def test_the_page_can_ask_for_the_audit(tmp_path, monkeypatch):
    monkeypatch.setenv("BRIDGE_KEYPLAN_CACHE", str(tmp_path / "cache"))
    c = TestClient(create_app(str(plan_files(tmp_path)), None, None, tmp_path / "out"))
    for _ in range(100):
        if c.get("/api/status").json()["loading"]["state"] == "ready":
            break
        time.sleep(0.1)
    assert c.get("/api/audit").status_code == 404  # nothing exported yet
    job = c.post("/api/export", json={"formats": ["png", "dxf"]}).json()["job"]
    for _ in range(300):
        state = c.get(f"/api/jobs/{job}").json()
        if state["state"] != "running":
            break
        time.sleep(0.1)
    assert state["state"] == "done", state
    a = c.get("/api/audit").json()
    assert a["headline"]["key_plans"] == 2 and a["bridges"] and a["gaps_by_code"] is not None
    assert c.get("/api/report/AUDIT.md").status_code == 200 and c.get("/api/report/audit-report.json").status_code == 200
