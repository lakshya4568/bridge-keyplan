"""Section-by-section reading: placement, context, memory, and what is kept of the model's answer."""

import json

from factory import Plan, Spec, build, curve_box, post

from bridge_keyplan import sections
from bridge_keyplan.dxfstream import read_drawing
from bridge_keyplan.pipeline import Session
from bridge_keyplan.profile import load_profile

P = load_profile()


def session(tmp_path):
    specs = [Spec(str(i), 10200.0 + i * 400) for i in range(1, 7)]
    plan = Plan(specs, length=3200)
    plan.extra = [post(plan, 10550.0, 700.0, "R 500", "R 200"), post(plan, 11150.0, 703.0, "R 200", "F 400")]
    p = tmp_path / "plan.dxf"
    build(plan, p)
    return Session(read_drawing(p), P)


def test_a_chainage_lands_on_the_track_where_its_bridge_is(tmp_path):
    s = session(tmp_path)
    line = sections.Line(s)
    for b in line.known:
        (x, y), _ = line.at(b.chainage)
        assert abs(x - b.anchor[0]) < 0.5 and abs(y - b.anchor[1]) < 0.5
    (x, y), ang = line.at(10750.0)  # between two bridges: 150 m on from bridge 1
    one = s.bridge("BR_1")
    assert abs(x - one.anchor[0] - 150.0) < 0.5 and abs(ang) < 1


def test_section_text_and_render(tmp_path):
    s = session(tmp_path)
    line = sections.Line(s)
    sec = sections.locate(line, sections.section_of(11000.0))
    rows = sections.rows_in(s, sections.frame_for(sec))
    assert any("BR.NO.2" in r for r in rows)
    assert sections.render(s, sec, 60)[:4] == b"\x89PNG"


def test_only_written_values_are_kept():
    rows = ["CL OF BR.NO.12 AT", "CH: 10500.000m", "R 200", "F 400", "CH: 10550.00m"]
    data = {
        "structures": [{"id": "BR.NO.12", "kind": "bridge", "chainage_text": "CH: 10500.000m"}, {"id": "BR.NO.99", "kind": "x"}],
        "disagreements": [{"item": "x", "drawing_says": "R 200", "why": "y"}],
        "grade_posts": [{"chainage_text": "CH: 10550.00m", "before": "R 200", "after": "F 999"}, {"chainage_text": "CH: 1"}],
        "curve_points": [{"name": "TP1", "chainage_text": "CH: 77777"}],
        "stations": ["NOWHERE STN"],
    }
    found, dropped = sections.check_findings(data, rows, [])
    assert [x["id"] for x in found["structures"]] == ["BR.NO.12"]
    assert found["grade_posts"] == [
        {"chainage_text": "CH: 10550.00m", "chainage": 10550.0, "line": None, "before": "R 200", "after": None}
    ]
    assert found["curve_points"] == [] and found["stations"] == []
    assert dropped == 5


def test_memory_carries_the_last_post_forward():
    m = json.loads(
        sections.memory_of(
            {"structures": [{"id": "12"}], "grade_posts": [{"chainage": 1}, {"chainage": 2}], "continues": "grade R 200"}
        )
    )
    assert m["last_grade_post"] == {"chainage": 2} and m["carries_on"] == "grade R 200"


class Fake:
    """Answers from the rows it was given, and remembers what each request contained."""

    def __init__(self):
        self.calls = []
        self.chat = self
        self.completions = self

    def create(self, **kw):
        content = kw["messages"][0]["content"]
        text = content[0]["text"]
        self.calls.append(
            {"images": len(content) - 1, "memory": text.split("previous section:")[1].split("Text rows")[0].strip()}
        )
        reply = json.dumps(
            {
                "structures": [],
                "grade_posts": [{"chainage_text": "CH: 10550.00m", "before": "R 500", "after": "F 999"}],
                "curve_points": [],
                "stations": [],
                "continues": "grade carries on",
                "notes": "",
            }
        )

        class D:
            content = reply

        class C:
            delta = D

        class Chunk:
            choices = [C]

        return iter([Chunk])


def test_walk_shows_neighbours_passes_memory_and_caches(tmp_path):
    s = session(tmp_path)
    fake = Fake()
    i = sections.section_of(10550.0)
    res = sections.analyse(s, [i, i + 1], client=fake, cache=tmp_path / "c", progress=lambda m: None)
    assert [r["status"] for r in res] == ["READ", "READ"]
    assert fake.calls[0]["images"] == 3
    assert "nothing yet" in fake.calls[0]["memory"] and "grade carries on" in fake.calls[1]["memory"]
    again = sections.analyse(s, [i], client=fake, cache=tmp_path / "c", progress=lambda m: None)
    assert again[0]["source"] == "cache" and len(fake.calls) == 2


def test_memory_does_not_cross_a_gap_between_sections(tmp_path):
    s = session(tmp_path)
    fake = Fake()
    i = sections.section_of(10550.0)
    sections.analyse(s, [i - 1, i], client=fake, cache=tmp_path / "c1", progress=lambda m: None)
    assert "grade carries on" in fake.calls[1]["memory"]  # neighbours: the memory passes
    fake2 = Fake()
    sections.analyse(s, [i - 1, i + 1], client=fake2, cache=tmp_path / "c2", progress=lambda m: None)
    assert "nothing yet" in fake2.calls[1]["memory"]  # a section further on starts clean


def test_a_wrong_reading_becomes_a_suggestion_never_a_change(tmp_path):
    s = session(tmp_path)
    i = sections.section_of(10550.0)
    res = sections.analyse(s, [i], client=Fake(), cache=tmp_path / "c", progress=lambda m: None)
    # 'F 999' is not written anywhere, so it was dropped before it could become anything
    assert all(p.get("after") is None for p in res[0]["found"]["grade_posts"])
    summary = sections.record(s, tmp_path / "out", res)
    assert summary["read"] == 1 and (tmp_path / "out" / "section-review.json").is_file()


def test_grade_text_is_converted_to_the_plan_form():
    assert sections.as_label("R 2000") == "2000 R" and sections.as_label("F 1 IN 151.31") == "151.31 F"
    assert sections.as_label("LEVEL") == "LEVEL"


def test_curve_points_and_marks_are_not_taken_for_bridges_or_posts():
    rows = ["PRO TTC1 FOR DN LINE AT CH: 53540.367 m", "76@ KM:53.367", "53/900", "TTC1"]
    data = {
        "structures": [{"id": "TTC1", "chainage_text": "CH: 53540.367 m"}],
        "grade_posts": [{"chainage_text": "KM:53.367", "before": "76", "after": None}, {"chainage_text": "53/900"}],
        "curve_points": [{"name": "TTC1", "chainage_text": "CH: 53540.367 m"}],
    }
    found, _ = sections.check_findings(data, rows, [])
    assert found["structures"] == [] and found["grade_posts"] == []
    assert found["curve_points"] == [{"name": "TTC1", "chainage": 53540.367}]


def test_the_section_text_includes_labels_that_sit_far_from_the_track(tmp_path):
    s = session(tmp_path)
    line = sections.Line(s)
    b = s.bridge("BR_2")
    sec = sections.locate(line, sections.section_of(b.chainage))
    rows = sections.rows_in(s, sections.frame_for(sec), sec.start, sec.end)
    assert all(r.strip() in rows for r in b.label_rows)


def test_chainage_forms():
    assert sections._number("53/510") == 53510.0 and sections._number("KM: 116/637.50") == 116637.5
    assert sections._number("CH:53180m") == 53180.0 and sections._number("CH: 421 99.747m") == 42199.747


def test_sides_reported_when_the_model_reads_a_post_the_other_way(tmp_path):
    s = session(tmp_path)
    i = sections.section_of(10550.0)
    sec = sections.locate(sections.Line(s), i)
    post = next(p for p in s.composer.eng.posts if abs(p.chainage - 10550.0) < 0.5)
    found = {"structures": [], "grade_posts": [{"chainage": 10550.0, "before": post.after.text, "after": post.before.text}]}
    issues = sections.compare(s, sec, found)["posts"]
    assert issues and issues[0]["issue"] == "sides differ"


def test_a_broken_answer_is_asked_once_more(tmp_path):
    s = session(tmp_path)

    class Flaky(Fake):
        def create(self, **kw):
            if not self.calls:
                self.calls.append({"images": 0, "memory": ""})

                class D:
                    content = "not json at all"

                class C:
                    delta = D

                class Chunk:
                    choices = [C]

                return iter([Chunk])
            return super().create(**kw)

    res = sections.analyse(s, [sections.section_of(10550.0)], client=Flaky(), cache=tmp_path / "c", progress=lambda m: None)
    assert res[0]["status"] == "READ"


# ---- curve points, parallel walks, failures that must not stop the walk


def curve_session(tmp_path):
    specs = [Spec(str(i), 10200.0 + i * 400) for i in range(1, 7)]
    plan = Plan(specs, length=3200)
    plan.extra = [
        post(plan, 10550.0, 700.0, "R 500", "R 200"),
        post(plan, 11150.0, 703.0, "R 200", "F 400"),
        curve_box(plan, "2", 10500.0, 10900.0, 800, offset=30.0, point_offset=30.0),
    ]
    p = tmp_path / "plan.dxf"
    build(plan, p)
    return Session(read_drawing(p), P)


def test_curve_points_are_compared_by_name_and_chainage(tmp_path):
    s = curve_session(tmp_path)
    sec = sections.locate(sections.Line(s), sections.section_of(10750.0))
    sec.rows = sections.rows_in(s, sections.frame_for(sec), sec.start, sec.end)
    ours = sorted((p.name, p.chainage) for p in s.composer.eng.points if sec.start <= p.chainage < sec.end)
    assert ours, "the fixture writes curve points in this section"
    name, ch = ours[0]
    got = sections.compare_points(s, sec, {"curve_points": [{"name": name, "chainage": ch}]})
    assert got["agree"] == 1 and got["model_only"] == [] and len(got["engine_only"]) == len(ours) - 1


def test_a_curve_point_the_model_paired_differently_from_the_drawing_is_not_held_against_the_engine(tmp_path):
    """The model read the name of one point and the chainage of another: no row of the drawing writes that pair."""
    s = curve_session(tmp_path)
    sec = sections.locate(sections.Line(s), sections.section_of(10750.0))
    sec.rows = sections.rows_in(s, sections.frame_for(sec), sec.start, sec.end)
    ours = sorted((p.name, p.chainage) for p in s.composer.eng.points if sec.start <= p.chainage < sec.end)
    (a, ach), (_, bch) = ours[0], next(o for o in ours if o[0] != ours[0][0])
    got = sections.compare_points(s, sec, {"curve_points": [{"name": a, "chainage": bch}]})
    assert got["agree"] == 0 and got["model_only"] == [] and got["not_paired_in_the_drawing"] == 1
    assert (a, ach) in [(p["name"], p["chainage"]) for p in got["engine_only"]]


def test_a_walk_with_several_workers_reads_every_section_once_and_keeps_memory_inside_each_stretch(tmp_path):
    s = session(tmp_path)
    fake, seen = Fake(), []
    base = sections.section_of(10550.0)
    indices = [base - 1, base, base + 1, base + 2]
    res = sections.analyse(
        s, indices, client=fake, cache=tmp_path / "c", progress=lambda m: None, workers=2, on_result=lambda r: seen.append(len(r))
    )
    assert [r["index"] for r in res] == indices and all(r["status"] == "READ" for r in res)
    assert len(fake.calls) == 4 and seen == [1, 2, 3, 4]
    # two stretches of two: each starts clean, and the second section of each is told what the first found
    assert sum("nothing yet" in c["memory"] for c in fake.calls) == 2
    assert sum("grade carries on" in c["memory"] for c in fake.calls) == 2


def test_a_section_that_will_not_draw_is_reported_and_the_walk_goes_on(tmp_path, monkeypatch):
    s = session(tmp_path)
    base = sections.section_of(10550.0)
    real = sections.render

    def broken(session_, sec, dpi):
        if sec.index == base and dpi == 130:  # the section itself; as a neighbour it still draws
            raise ValueError("cannot draw")
        return real(session_, sec, dpi)

    monkeypatch.setattr(sections, "render", broken)
    res = sections.analyse(s, [base, base + 1], client=Fake(), cache=tmp_path / "c", progress=lambda m: None)
    assert res[0]["status"].startswith("RENDER_FAILED") and res[1]["status"] == "READ"


def test_readings_are_kept_as_the_walk_goes_and_never_half_written(tmp_path):
    results = [{"index": 3, "status": "READ"}, {"index": 4, "status": "NOT_LOCATED"}]
    path = sections.save_readings(tmp_path, results[:1])
    sections.save_readings(tmp_path, results)
    assert sorted(json.loads(path.read_text())) == ["3", "4"] and not list(tmp_path.glob("*.tmp"))


def test_a_reading_already_made_is_found_without_drawing_the_pictures_again(tmp_path, monkeypatch):
    s = session(tmp_path)
    fake = Fake()
    base = sections.section_of(10550.0)
    sections.analyse(s, [base, base + 1], client=fake, cache=tmp_path / "c", progress=lambda m: None)
    assert len(fake.calls) == 2

    def no_drawing(*a, **k):
        raise AssertionError("a reading that exists must not need the pictures")

    monkeypatch.setattr(sections, "render", no_drawing)
    again = sections.analyse(s, [base, base + 1], client=fake, cache=tmp_path / "c", progress=lambda m: None)
    assert [r["source"] for r in again] == ["cache", "cache"] and len(fake.calls) == 2


def test_readings_kept_under_the_name_of_their_pictures_are_still_found(tmp_path):
    s = session(tmp_path)
    fake = Fake()
    base = sections.section_of(10550.0)
    sections.analyse(s, [base], client=fake, cache=tmp_path / "c", progress=lambda m: None)
    folder = next((tmp_path / "c" / "sections").iterdir())
    for quick in folder.glob("q*.json"):
        quick.unlink()  # as a reading made before the quick name existed
    again = sections.analyse(s, [base], client=fake, cache=tmp_path / "c", progress=lambda m: None)
    assert again[0]["source"] == "cache" and len(fake.calls) == 1 and list(folder.glob("q*.json"))
