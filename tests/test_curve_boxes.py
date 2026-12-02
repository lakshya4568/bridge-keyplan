"""The vision model reads each curve box; what it read is set against what the engine parsed."""

import json

from factory import Plan, Spec, build, curve_box, post

from bridge_keyplan import curveboxes as cb
from bridge_keyplan.dxfstream import read_drawing
from bridge_keyplan.pipeline import Session
from bridge_keyplan.profile import load_profile
from bridge_keyplan.readings import box_key

P = load_profile()
SOURCE = P.source["curve"]


def session(tmp_path, radius=800):
    specs = [Spec(str(i), 10200.0 + i * 400) for i in range(1, 7)]
    plan = Plan(specs, length=3200)
    plan.extra = [
        post(plan, 10550.0, 700.0, "R 500", "R 200"),
        curve_box(plan, "2", 10500.0, 10900.0, radius, offset=30.0, point_offset=30.0),
    ]
    p = tmp_path / "plan.dxf"
    build(plan, p)
    return Session(read_drawing(p), P)


class FakeModel:
    """Answers the way a model that read the box would, and remembers what each request held."""

    def __init__(self, rows=None, number="2", kind="EXG"):
        self.rows = ["Curve No- 2", "R- 800m, D- 2.0", "TL: 100.0"] if rows is None else rows
        self.number, self.kind = number, kind
        self.calls = []
        self.chat = self
        self.completions = self

    def create(self, **kw):
        content = kw["messages"][0]["content"]
        self.calls.append({"images": len(content) - 1, "prompt": content[0]["text"]})
        reply = json.dumps({"number": self.number, "kind": self.kind, "rows": self.rows, "notes": ""})

        class D:
            content = reply

        class C:
            delta = D

        class Chunk:
            choices = [C]

        return iter([Chunk])


def test_a_box_gets_its_own_level_view_and_the_text_inside_it(tmp_path):
    s = session(tmp_path)
    (curve,) = s.composer.eng.curves
    fr = cb.box_frame(s, curve)
    assert fr is not None and fr.angle_deg == cb.heading_of(s, curve).rotation
    rows = cb.rows_in_view(s, fr)
    assert "Curve No- 2" in rows and "R- 800m, D- 2.0" in rows and "CL: 380.0m" in rows
    assert cb.render(s, fr)[:4] == b"\x89PNG"


def test_only_rows_the_drawing_writes_are_kept_and_they_are_read_with_the_engines_patterns():
    rows = ["Curve No- 2", "R- 800m, D- 2.0", "TL: 100.0"]
    data = {"number": "2", "kind": "exg", "rows": ["Curve No- 2", "R- 800m, D- 2.0", "SE: 999mm"]}
    found, dropped = cb.check_box(data, rows, SOURCE)
    assert found == {"number": "2", "kind": "EXG", "fields": {"radius": "800", "degree": "2.0"}, "rows": rows[:2]}
    assert dropped == 1
    # a heading the drawing does not write, and rows that name none, are not a box
    assert cb.check_box({"number": "9", "rows": ["R- 800m, D- 2.0"]}, rows, SOURCE)[0] is None
    # the number is taken from the heading row when the model leaves it out
    assert cb.check_box({"rows": ["Curve No- 2", "TL: 100.0"]}, rows, SOURCE)[0]["number"] == "2"


def test_a_box_is_compared_field_by_field(tmp_path):
    (curve,) = session(tmp_path).composer.eng.curves
    same = {"number": "2", "kind": "EXG", "fields": {"radius": "800", "degree": "2.0"}, "rows": []}
    got = cb.compare_box(curve, same)
    assert got["status"] == "AGREE" and got["confirmed"] == ["degree", "radius"] and "speed" in got["unconfirmed"]
    other = {**same, "kind": "PRO", "fields": {"radius": "801", "degree": "2.0", "shift": "3"}}
    got = cb.compare_box(curve, other)
    assert got["status"] == "DIFFERS" and got["confirmed"] == ["degree"]
    assert {(i["field"], i["engine"], i["model"]) for i in got["issues"]} == {("radius", "800", "801"), ("shift", None, "3")}
    # a view can hold two headings, so a colour or number read differently is noted but is not a difference in a value
    assert got["attribution"] == [{"field": "kind", "engine": "EXG", "model": "PRO"}]
    named = cb.compare_box(curve, {**same, "number": "2A"})
    assert named["status"] == "AGREE" and named["attribution"] == [{"field": "number", "engine": "2", "model": "2A"}]
    assert cb.compare_box(curve, None)["status"] == "UNREAD"


def test_every_box_is_read_once_cached_and_compared(tmp_path):
    s = session(tmp_path)
    fake, seen = FakeModel(), []
    curves = s.composer.eng.curves
    res = cb.analyse_boxes(
        s, curves, client=fake, cache=tmp_path / "c", progress=lambda m: None, on_result=lambda r: seen.append(len(r))
    )
    (r,) = res
    assert (
        r["status"] == "READ" and r["compare"]["status"] == "AGREE" and r["key"] == box_key("2", "EXG", curves[0].x, curves[0].y)
    )
    assert fake.calls[0]["images"] == 1 and "R- 800m, D- 2.0" in fake.calls[0]["prompt"] and seen == [1]
    assert "Curve No- 2" in fake.calls[0]["prompt"]
    again = cb.analyse_boxes(s, curves, client=fake, cache=tmp_path / "c", progress=lambda m: None, workers=2)
    assert again[0]["source"] == "cache" and len(fake.calls) == 1
    summary = cb.summarise_boxes(res)
    assert (
        summary["boxes"] == 1 and summary["agree"] == 1 and summary["agreement_pct"] == 100.0 and summary["fields_confirmed"] == 3
    )


def test_a_value_the_drawing_does_not_write_is_never_compared(tmp_path):
    s = session(tmp_path)
    fake = FakeModel(rows=["Curve No- 2", "R- 801m, D- 2.0"])  # 801 is written nowhere
    (r,) = cb.analyse_boxes(s, s.composer.eng.curves, client=fake, cache=tmp_path / "c", progress=lambda m: None)
    # the unwritten row is dropped, and the box is left with no field to compare, so it counts as dropped too
    assert r["discarded"] == 2 and r["compare"]["status"] == "UNREAD"


def test_a_box_that_differs_becomes_a_suggestion_on_the_bridge_that_stands_on_it_and_changes_nothing(tmp_path):
    s = session(tmp_path)
    (curve,) = s.composer.eng.curves
    differ = {"field": "radius", "engine": "800", "model": "801"}
    res = [
        {
            "key": box_key("2", "EXG", curve.x, curve.y),
            "number": "2",
            "kind": "EXG",
            "status": "READ",
            "compare": {
                "status": "DIFFERS",
                "issues": [differ],
                "attribution": [{"field": "kind", "engine": "EXG", "model": "PRO"}],
                "confirmed": [],
            },
        }
    ]
    sugg = cb.suggestions_from_boxes(s, res)
    on = s.bridge("BR_1")  # at 10600, inside 10500-10900
    assert [x["field"] for x in sugg[on.key]] == ["curve.fields.radius"]  # a box's number and kind are not values on the sheet
    assert sugg[on.key][0]["value"] == "801" and sugg[on.key][0]["current"] == "800"
    assert s.bridge("BR_4").key not in sugg
    assert s.kp_config(on)["curve"]["fields"]["radius"]["value"] == "800"
    summary = cb.record_boxes(s, tmp_path / "out", res)
    assert summary["suggestions_added"] == 1 and (tmp_path / "out" / "curve-review.json").is_file()
    again = cb.record_boxes(s, tmp_path / "out", res)
    assert again["suggestions_added"] == 0  # the same suggestion is not added twice


def test_readings_are_kept_as_they_come_and_never_half_written(tmp_path):
    cb.save_boxes(tmp_path, [{"key": "a", "status": "READ"}])
    path = cb.save_boxes(tmp_path, [{"key": "b", "status": "NOT_LOCATED"}])
    assert sorted(json.loads(path.read_text())) == ["a", "b"] and not list(tmp_path.glob("*.tmp"))


def two_boxes(tmp_path, beside_rows_higher=True):
    """The right-hand box stands higher than the left, so its rows lie between the left box's."""
    plan = Plan([Spec("1", 10500.0)], length=3000)
    plan.extra = [
        curve_box(plan, "2", 10500.0, 10900.0, 800, offset=30.0, point_offset=60.0),
        curve_box(plan, "3", 10600.0, 10800.0, 500, offset=23.0 if beside_rows_higher else 30.0, point_offset=60.0, beside=15.0),
    ]
    p = tmp_path / "plan.dxf"
    build(plan, p)
    return {c.number: c for c in Session(read_drawing(p), P).composer.eng.curves}


def test_two_curve_boxes_side_by_side_with_interleaved_rows_are_read_apart(tmp_path):
    """Going down the left box, the first row of each kind found belongs to the box beside it: that took its CL, TCL, TRL, SE
    and SPEED from the wrong box and gave a bridge another curve's super-elevation and speed."""
    by_no = two_boxes(tmp_path)
    assert by_no["2"].fields["radius"] == "800" and by_no["2"].fields["cl"] == "380.0" and by_no["2"].fields["tcl"] == "400.0"
    assert by_no["3"].fields["radius"] == "500" and by_no["3"].fields["cl"] == "180.0" and by_no["3"].fields["tcl"] == "200.0"
    assert (by_no["2"].start, by_no["2"].end) == (10500.0, 10900.0)
    assert (by_no["3"].start, by_no["3"].end) == (10600.0, 10800.0)


def test_a_box_that_stands_alone_is_read_as_before(tmp_path):
    plan = Plan([Spec("1", 10500.0)], length=3000)
    plan.extra = [curve_box(plan, "2", 10500.0, 10900.0, 800, offset=30.0, point_offset=60.0)]
    p = tmp_path / "plan.dxf"
    build(plan, p)
    (c,) = Session(read_drawing(p), P).composer.eng.curves
    assert c.fields["radius"] == "800" and c.fields["speed"] == "100" and c.fields["se"] == "50" and c.start == 10500.0


def test_the_old_reading_would_have_mixed_the_boxes(tmp_path, monkeypatch):
    """The control: with the boxes' columns ignored the same plan is read wrongly, so the test above means something."""
    from bridge_keyplan import engdata

    monkeypatch.setattr(engdata, "_belongs_to_another", lambda *a, **k: False)
    assert two_boxes(tmp_path)["2"].fields["tcl"] == "200.0"  # the right-hand box's, not its own 400


def test_a_box_read_before_is_found_without_drawing_its_view_again(tmp_path, monkeypatch):
    s = session(tmp_path)
    fake = FakeModel()
    curves = s.composer.eng.curves
    cb.analyse_boxes(s, curves, client=fake, cache=tmp_path / "c", progress=lambda m: None)

    def no_drawing(*a, **k):
        raise AssertionError("a reading that exists must not need the view")

    monkeypatch.setattr(cb, "render", no_drawing)
    again = cb.analyse_boxes(s, curves, client=fake, cache=tmp_path / "c", progress=lambda m: None)
    assert again[0]["source"] == "cache" and len(fake.calls) == 1


def test_a_failed_box_is_asked_again_next_time(tmp_path):
    s = session(tmp_path)

    class Down(FakeModel):
        def create(self, **kw):
            raise TimeoutError("the service did not answer")

    curves = s.composer.eng.curves
    (first,) = cb.analyse_boxes(s, curves, client=Down(), cache=tmp_path / "c", progress=lambda m: None)
    assert first["status"].startswith("MODEL_FAILED")
    fake = FakeModel()
    (second,) = cb.analyse_boxes(s, curves, client=fake, cache=tmp_path / "c", progress=lambda m: None)
    assert second["status"] == "READ" and len(fake.calls) == 1


def test_what_the_model_read_earlier_is_set_against_the_engine_as_it_stands_now(tmp_path):
    """After the engine's parse is corrected, the boxes read before are compared again without asking the model."""
    s = session(tmp_path)
    (curve,) = s.composer.eng.curves
    curve.fields["radius"] = "795"  # the engine as it read before a fix: wrong
    (first,) = cb.analyse_boxes(s, [curve], client=FakeModel(), cache=tmp_path / "c", progress=lambda m: None)
    assert first["compare"]["status"] == "DIFFERS"
    stored = {first["key"]: first}
    curve.fields["radius"] = "800"  # the parse as it is read now
    (again,) = cb.recheck_boxes(s, stored)
    assert again["compare"]["status"] == "AGREE" and again["found"] == first["found"]
    # a box the engine no longer has, and one that was never read, are left as they were
    other = {"key": "9|EXG|1,1", "status": "NOT_LOCATED"}
    assert cb.recheck_boxes(s, {"9|EXG|1,1": other, first["key"]: first})[0] == other


def test_the_curve_command_rechecks_stored_readings_and_says_when_there_are_none(tmp_path, monkeypatch, capsys):
    from bridge_keyplan import cli

    s = session(tmp_path)
    root = tmp_path / "run"
    assert cli._review_curves(s, root, None, 1, recheck=True) is None and "read the curve boxes first" in capsys.readouterr().out
    (curve,) = s.composer.eng.curves
    (read,) = cb.analyse_boxes(s, [curve], client=FakeModel(), cache=tmp_path / "c", progress=lambda m: None)
    cb.save_boxes(root, [read])
    summary = cli._review_curves(s, root, None, 1, recheck=True)
    assert summary["agree"] == 1 and summary["boxes"] == 1
