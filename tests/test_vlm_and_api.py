import io
import json
import zipfile

import pytest
from factory import Plan, Spec, build
from fastapi.testclient import TestClient
from openai import APITimeoutError

from bridge_keyplan import vlm
from bridge_keyplan.dxfstream import read_drawing
from bridge_keyplan.pipeline import Session
from bridge_keyplan.profile import load_profile
from bridge_keyplan.server import create_app

P = load_profile()
ROWS = ["CL OF BR.NO.12 AT CH: 100m", "SPAN: 1x4m RCC BOX"]


def test_answer_with_real_rows_is_kept():
    a = vlm.validate_answer(
        'thinking... {"is_structure": true, "bridge_id": "12", "rows": [0, 1], "confidence": 0.8, "reason": "x"}', ROWS
    )
    assert a["rows"] == [0, 1] and a["bridge_id"] == "12"


def test_invented_row_and_id_are_dropped():
    a = vlm.validate_answer('{"is_structure": true, "bridge_id": "999", "rows": [0, 57], "confidence": 0.9, "reason": "x"}', ROWS)
    assert a["bridge_id"] is None and a["dropped_id"]
    assert a["rows"] == [0] and a["dropped_rows"] == 1


@pytest.mark.parametrize(
    "bad", ["no json here", '{"bridge_id": 1}', '{"is_structure": true, "confidence": 7}', '{"is_structure": tr']
)
def test_malformed_answers_are_refused(bad):
    with pytest.raises((ValueError, json.JSONDecodeError)):
        vlm.validate_answer(bad, ROWS)


@pytest.fixture
def session(tmp_path):
    specs = [Spec("1", 10500.0), Spec("2", 11300.0, leader=False), Spec("3", 12000.0)]
    p = tmp_path / "plan.dxf"
    build(Plan(specs), p)
    return Session(read_drawing(p), P)


class Fake:
    """Stands in for the API client."""

    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.calls = reply, error, 0
        self.chat = self
        self.completions = self

    def create(self, **kw):
        self.calls += 1
        if self.error:
            raise self.error

        class D:
            content = self.reply
            reasoning_content = None

        class C:
            delta = D

        class Chunk:
            choices = [C]

        return iter([Chunk])


def test_no_key_changes_nothing(session, tmp_path, monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.setattr(vlm, "load_dotenv", lambda: None)
    before = [b.to_dict() for b in session.bridges]
    msg = vlm.review_session(session, cache=tmp_path)
    assert "not set" in msg
    assert [b.to_dict() for b in session.bridges] == before


def test_timeout_falls_back_and_marks_the_item(session, tmp_path):
    import httpx

    fake = Fake(error=APITimeoutError(httpx.Request("POST", "http://x")))
    msg = vlm.review_session(session, client=fake, cache=tmp_path)
    assert "1 failed" in msg
    b = session.bridge("BR_2")
    assert b.review_status == "NEEDS_REVIEW" and b.ai_opinion is None


def test_opinion_never_confirms_or_moves_anything_and_is_cached(session, tmp_path):
    b = session.bridge("BR_2")
    anchor = list(b.anchor)
    fake = Fake(reply='{"is_structure": true, "bridge_id": "2", "rows": [0], "confidence": 1.0, "reason": "seen"}')
    vlm.review_session(session, client=fake, cache=tmp_path)
    assert b.ai_opinion["confidence"] == 1.0
    assert b.review_status == "NEEDS_REVIEW" and b.anchor == anchor
    calls = fake.calls
    vlm.review_session(session, client=fake, cache=tmp_path)
    assert fake.calls == calls


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("BRIDGE_KEYPLAN_CACHE", str(tmp_path / "cache"))
    p = tmp_path / "plan.dxf"
    build(Plan([Spec("1", 10500.0), Spec("2", 11500.0)]), p)
    c = TestClient(create_app(str(p), None, None, tmp_path / "out"))
    import time

    for _ in range(100):
        if c.get("/api/status").json()["loading"]["state"] == "ready":
            break
        time.sleep(0.1)
    return c


def test_api_walkthrough(client):
    assert "Bridge Key Plans" in client.get("/").text
    rows = client.get("/api/bridges").json()
    assert [r["key"] for r in rows] == ["BR_1", "BR_2"]
    assert client.get("/api/overview").json()["tracks"]
    d = client.get("/api/bridges/BR_1").json()
    assert len(d["frame"]["corners_wcs"]) == 4
    assert d["scale"] >= 500 and d["facts"]["chainage_rises_right"] is True
    img = client.post("/api/bridges/BR_1/preview", json={"dpi": 60})
    assert img.headers["content-type"] == "image/png"
    assert client.patch("/api/bridges/BR_1", json={"review_status": "USER_CONFIRMED"}).json()["review_status"] == "USER_CONFIRMED"
    j = client.post("/api/export", json={"keys": ["BR_1"], "formats": ["png", "dxf"]}).json()["job"]
    import time

    for _ in range(300):
        s = client.get(f"/api/jobs/{j}").json()
        if s["state"] != "running":
            break
        time.sleep(0.1)
    assert s["state"] == "done", s
    assert client.get("/api/files/BR_1/BR_1.dxf").status_code == 200
    assert client.get("/api/report/manifest.json").status_code == 200
    small = client.get("/api/thumb/BR_1")
    assert small.headers["content-type"] == "image/jpeg" and len(small.content) > 500
    assert client.get("/api/thumb/NOPE").status_code == 404
    rows = client.get("/api/generated").json()
    assert [r["key"] for r in rows] == ["BR_1"] and set(rows[0]["files"]) == {"png", "dxf"}
    z = client.get("/api/download?format=dxf")
    assert z.headers["content-type"] == "application/zip"
    names = zipfile.ZipFile(io.BytesIO(z.content)).namelist()
    assert names == ["BR_1.dxf"]
    everything = zipfile.ZipFile(io.BytesIO(client.get("/api/download?format=all").content)).namelist()
    assert sorted(everything) == ["BR_1/BR_1.dxf", "BR_1/BR_1.png"]
    assert client.get("/api/download?format=svg").status_code == 404
    assert client.get("/api/download?format=exe").status_code == 422
    assert client.get("/api/download?format=dxf&q=nothing-like-this").status_code == 404


def test_api_refuses_bad_input(client):
    assert client.get("/api/bridges/NOPE").status_code == 404
    assert client.patch("/api/bridges/BR_1", json={"anchor_method": "X"}).status_code == 422
    assert client.patch("/api/bridges/BR_1", json={"review_status": "AUTO_CONFIRMED"}).status_code == 422
    assert client.patch("/api/bridges/BR_1", json={"duplicate_of": "NOPE"}).status_code == 422
    assert client.get("/api/files/BR_1/..%2F..%2Fsecret.dxf").status_code in (400, 404)
    assert client.get("/api/files/BR_1/secret.exe").status_code == 400
    assert client.get("/api/report/secret").status_code == 404
    assert client.post("/api/export", json={"formats": ["exe"]}).status_code == 422
    assert client.post("/api/upload", files={"file": ("x.exe", b"1")}).status_code == 400
