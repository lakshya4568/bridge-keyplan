"""Reference-style key plans driven by an editable configuration."""

import time

import pytest
from factory import Plan, Spec, build, post
from fastapi.testclient import TestClient

from bridge_keyplan import vlm
from bridge_keyplan.dxfstream import read_drawing
from bridge_keyplan.kpconfig import explain_direction, interpret_direction, merge, needs_confirmation, set_value
from bridge_keyplan.pipeline import Session
from bridge_keyplan.profile import load_profile
from bridge_keyplan.refplan import compose_reference, reference_checks, val
from bridge_keyplan.server import create_app

P = load_profile()


def second_track(plan):
    def add(doc, msp, p):
        doc.layers.add("PRO TRACK", color=1)
        ox, oy = p.offset
        msp.add_lwpolyline([(ox, oy - 6.0), (ox + p.length, oy - 6.0)], dxfattribs={"layer": "PRO TRACK"})

    return add


def make(tmp_path, specs=None, **kw):
    plan = Plan(specs or [Spec("1", 10500.0)], **kw)
    plan.extra = [
        post(plan, 10300.0, 700.000, "R 500", "R 200"),
        post(plan, 10700.0, 702.000, "R 200", "F 400"),
        post(plan, 11300.0, 700.500, "F 400", "LEVEL"),
        second_track(plan),
    ]
    p = tmp_path / "plan.dxf"
    build(plan, p)
    return Session(read_drawing(p), P)


def test_initial_config_reads_the_drawing_and_marks_doubt(tmp_path):
    s = make(tmp_path)
    cfg = s.kp_config(s.bridges[0])
    assert val(cfg["bridge"]["chainage"]) == 10500.0
    g = {(x["kind"], x["role"]): x for x in cfg["grades"]}
    assert val(g[("EXG", "previous")]["chainage"]) == 10300.0
    assert val(g[("EXG", "previous")]["after"]) == "200 R"
    assert val(g[("EXG", "next")]["before"]) == "200 R" and val(g[("EXG", "next")]["after"]) == "400 F"
    assert cfg["views"]["plan"]["scale"] == "NTS"


def test_user_values_survive_a_new_reading(tmp_path):
    s = make(tmp_path)
    cfg = s.kp_config(s.bridges[0])
    set_value(cfg, "stations.next.name", "MATHURA STN")
    fresh = s.kp_config(s.bridges[0])
    merged = merge(fresh, cfg)
    assert val(merged["stations"]["next"]["name"]) == "MATHURA STN"
    assert merged["stations"]["next"]["name"]["source"] == "user"
    assert "stations.next.name" not in needs_confirmation(merged)


@pytest.mark.parametrize(
    ("text", "reverse", "rotate"),
    [
        ("reverse", True, 0.0),
        ("flip it", True, 0.0),
        ("chainage increasing to the left", True, 0.0),
        ("chainage should increase to the right", False, 0.0),
        ("rotate 15", False, 15.0),
        ("reset", False, 0.0),
    ],
)
def test_direction_words(text, reverse, rotate):
    d = interpret_direction(text, 0.0, {"reverse": False, "rotate_deg": 0.0})
    assert d == {"reverse": reverse, "rotate_deg": rotate}


@pytest.mark.parametrize(("base", "word", "reverse"), [(0.0, "east", False), (0.0, "west", True), (180.0, "east", True)])
def test_cardinal_directions_pick_the_turn_that_points_that_way(base, word, reverse):
    assert interpret_direction(f"towards the {word}", base, {"reverse": False, "rotate_deg": 0})["reverse"] is reverse


def test_north_up_points_north_to_the_top():
    d = interpret_direction("north up", 180.0, {"reverse": False, "rotate_deg": 0})
    assert "top north" in explain_direction(180.0, d) or "top roughly north" in explain_direction(180.0, d)


def test_unknown_words_are_not_guessed():
    assert interpret_direction("make it nicer", 0.0, {"reverse": False, "rotate_deg": 0}) is None


def test_reference_sheet_has_the_reference_elements(tmp_path):
    s = make(tmp_path)
    b = s.bridges[0]
    cfg = s.kp_config(b)
    set_value(cfg, "stations.previous.name", "NAGDA STN")
    set_value(cfg, "stations.next.name", "MATHURA STN")
    sheet = compose_reference(s.composer, b, cfg)
    words = [t.text for t in sheet.texts]
    assert "KEY PLAN" in words and "SCALE -NTS" in words
    assert "NAGDA STN" in words and "MATHURA STN" in words
    assert any(w.startswith("CH:10300") for w in words) and "200 R" in words
    assert sheet.facts["track_spacing_m"] == pytest.approx(6.0, abs=0.01)
    assert not [c for c in reference_checks(sheet, b, cfg) if not c["ok"] and c["level"] == "ERROR"]


def test_reverse_moves_the_previous_station_to_the_right_and_keeps_geometry(tmp_path):
    s = make(tmp_path)
    b = s.bridges[0]
    cfg = s.kp_config(b)
    set_value(cfg, "stations.previous.name", "NAGDA STN")
    plain = compose_reference(s.composer, b, cfg)
    cfg["direction"]["reverse"] = True
    turned = compose_reference(s.composer, b, cfg)

    def x_of(sheet, word):
        return next(t.x for t in sheet.texts if t.text == word)

    assert x_of(plain, "NAGDA STN") < 0 < x_of(turned, "NAGDA STN")
    assert turned.facts["chainage_rises_left_as_asked"] is True
    assert turned.facts["track_spacing_m"] == plain.facts["track_spacing_m"]  # turning never changes a measurement


def test_a_fixed_scale_is_labelled_and_changes_the_view_not_the_geometry(tmp_path):
    s = make(tmp_path)
    b = s.bridges[0]
    cfg = s.kp_config(b)
    nts = compose_reference(s.composer, b, cfg)
    set_value(cfg, "views.plan.scale", "1:2500")
    fixed = compose_reference(s.composer, b, cfg)
    assert "SCALE 1:2500" in [t.text for t in fixed.texts]
    assert fixed.scale == 2500 and fixed.half_window > nts.half_window
    assert fixed.facts["track_spacing_m"] == nts.facts["track_spacing_m"]


class Fake:
    def __init__(self, reply):
        self.reply = reply
        self.chat = self
        self.completions = self

    def create(self, **kw):
        class D:
            content = self.reply

        class C:
            delta = D

        class Chunk:
            choices = [C]

        return iter([Chunk])


def test_model_reading_only_suggests_and_drops_what_the_drawing_does_not_hold(tmp_path):
    s = make(tmp_path)
    b = s.bridges[0]
    cfg = s.kp_config(b)
    reply = (
        '{"bridge_present": true, "bridge_id": "BR.NO.77", "chainage_text": "CH: 10500.000m", '
        '"previous_station": "NOWHERE STN", "next_station": null, "grade_posts": [{"chainage_text": "CH: 10700.00m", '
        '"before": "R 200", "after": "F 400"}], "confidence": 0.8, "notes": "x"}'
    )
    res = vlm.detect_bridge(s, b, cfg, client=Fake(reply))
    fields = {x["field"] for x in res["suggestions"]}
    assert "bridge.id" not in fields  # BR.NO.77 is not written anywhere
    assert "stations.previous.name" not in fields
    assert "discarded" in res["message"]
    assert val(cfg["bridge"]["id"]) == "1"  # nothing was written


def test_model_direction_answer_is_range_checked():
    bad = vlm.direction_from_model(
        "x", {"reverse": False, "rotate_deg": 0.0}, client=Fake('{"reverse": "yes", "rotate_deg": 999}')
    )
    assert bad is None
    good = vlm.direction_from_model(
        "x", {"reverse": False, "rotate_deg": 0.0}, client=Fake('{"reverse": true, "rotate_deg": null}')
    )
    assert good == {"reverse": True, "rotate_deg": 0.0}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("BRIDGE_KEYPLAN_CACHE", str(tmp_path / "cache"))
    plan = Plan([Spec("1", 10500.0)])
    plan.extra = [post(plan, 10300.0, 700.0, "R 500", "R 200"), post(plan, 10700.0, 702.0, "R 200", "F 400"), second_track(plan)]
    p = tmp_path / "plan.dxf"
    build(plan, p)
    c = TestClient(create_app(str(p), None, None, tmp_path / "out"))
    for _ in range(100):
        if c.get("/api/status").json()["loading"]["state"] == "ready":
            break
        time.sleep(0.1)
    return c


def test_config_api_edits_persist_and_redraw(client, tmp_path):
    r = client.get("/api/config/BR_1").json()
    assert r["config"]["key"] == "BR_1"
    r = client.patch("/api/config/BR_1", json={"changes": [{"path": "stations.next.name", "value": "MATHURA STN"}]}).json()
    assert r["config"]["stations"]["next"]["name"] == {"value": "MATHURA STN", "source": "user", "confirm": False}
    assert client.patch("/api/config/BR_1", json={"changes": [{"path": "anchor", "value": 1}]}).status_code == 422
    r = client.post("/api/config/BR_1/direction", json={"instruction": "reverse it"}).json()
    assert r["config"]["direction"]["reverse"] is True and "left" in r["explanation"]
    again = client.get("/api/config/BR_1").json()
    assert again["config"]["stations"]["next"]["name"]["value"] == "MATHURA STN"
    assert (tmp_path / "out").rglob("keyplan-config.json")
    img = client.post("/api/bridges/BR_1/preview", json={"dpi": 60})
    assert img.headers["content-type"] == "image/png"
    r = client.post("/api/config/BR_1/reset").json()
    assert r["config"]["direction"]["reverse"] is False


def test_boundary_style_and_mark_are_editable_and_checked(client):
    r = client.get("/api/config/BR_1").json()
    assert r["config"]["views"]["plan"]["boundary"] == "schematic"
    assert r["facts"]["boundary"]["mode"] == "schematic" and r["facts"]["symbol_layout"] == "both"
    r = client.patch("/api/config/BR_1", json={"changes": [{"path": "views.plan.boundary", "value": "drawn"}]}).json()
    assert r["config"]["views"]["plan"]["boundary"] == "drawn" and r["facts"]["boundary"]["mode"] == "drawn"
    bad = client.patch("/api/config/BR_1", json={"changes": [{"path": "views.plan.boundary", "value": "wavy"}]})
    assert bad.status_code == 422
    r = client.patch("/api/config/BR_1", json={"changes": [{"path": "boundary_mark", "value": "WR"}]}).json()
    assert r["config"]["boundary_mark"] == {"value": "WR", "source": "user", "confirm": False}


def test_editing_the_label_keeps_the_wording_through_a_new_reading(client):
    before = client.get("/api/config/BR_1").json()["config"]
    assert before["title_edited"] is False
    client.patch("/api/config/BR_1", json={"changes": [{"path": "title.0.text", "value": "MY OWN WORDING"}]})
    after = client.get("/api/config/BR_1").json()["config"]
    assert after["title_edited"] is True and after["title"][0]["text"]["value"] == "MY OWN WORDING"
    reset = client.post("/api/config/BR_1/reset").json()["config"]
    assert reset["title_edited"] is False


def test_suggestions_apply_only_when_accepted(client, monkeypatch):
    from bridge_keyplan.kpconfig import new_suggestion

    monkeypatch.setattr(
        vlm,
        "validate_plan",
        lambda s, b, cfg, png, client=None: {
            "ok": True,
            "message": "1",
            "suggestions": [new_suggestion("stations.previous.name", "", "NAGDA STN", "r", 0.9)],
        },
    )
    r = client.post("/api/config/BR_1/vlm/validate").json()
    assert r["config"]["stations"]["previous"]["name"]["value"] == ""
    sid = r["config"]["suggestions"][0]["id"]
    r = client.post(f"/api/config/BR_1/suggestions/{sid}", json={"action": "accept"}).json()
    assert r["config"]["stations"]["previous"]["name"] == {"value": "NAGDA STN", "source": "vlm", "confirm": False}


def test_sloped_texts_are_judged_by_their_true_outline(tmp_path):
    from bridge_keyplan.keyplan import Txt
    from bridge_keyplan.sheetio import overlap_pairs, sheet_to_doc, text_boxes

    s = make(tmp_path)
    b = s.bridges[0]
    sheet = compose_reference(s.composer, b, s.kp_config(b))
    # two sloped texts whose bounding boxes overlap while the texts themselves do not touch
    sheet.texts += [Txt(0, 0, 2, "AAAAAAAAAA", "KP_TEXT", "LEFT", 45.0), Txt(6, -6, 2, "BBBBBBBBBB", "KP_TEXT", "LEFT", 45.0)]
    doc = sheet_to_doc(sheet, s.composer.tpl)
    assert ("AAAAAAAAAA", "BBBBBBBBBB") not in overlap_pairs(text_boxes(doc))


def test_long_grade_values_get_longer_arms(tmp_path):
    from bridge_keyplan.sheetio import overlap_pairs, sheet_to_doc, text_boxes

    s = make(tmp_path)
    b = s.bridges[0]
    cfg = s.kp_config(b)
    set_value(cfg, "grades.0.before", "12345.678 R")
    sheet = compose_reference(s.composer, b, cfg)
    assert not overlap_pairs(text_boxes(sheet_to_doc(sheet, s.composer.tpl)), shrink=sheet.scale / 1000 * 0.25)


def test_station_names_spread_to_bridges_between_the_same_stations(client):
    r = client.patch(
        "/api/config/BR_1",
        json={"changes": [{"path": "stations.previous.name", "value": "NAGDA STN"}], "apply_to_same_stations": True},
    )
    assert r.status_code == 200
