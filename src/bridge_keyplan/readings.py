"""The numbers in a set of section readings: what the vision model saw, and how it set against the engine.

Kept apart from the walk itself so an audit can use it without drawing anything."""

from __future__ import annotations

SECTION_M = 300.0


def box_key(number, kind, x: float, y: float) -> str:
    """A curve box is told apart from others of the same number by where it stands in the drawing."""
    return f"{number}|{kind}|{round(x)},{round(y)}"


def _part(r: dict, name: str) -> dict:
    return r["compare"].get(name) or {}


def summarise(results: list[dict]) -> dict:
    """What the readings say in numbers, for the console and for the audit."""
    read = [r for r in results if r.get("status") == "READ"]
    return {
        "sections": len(results),
        "read": len(read),
        "agree": sum(len(r["compare"]["agree"]) for r in read),
        "model_only": sorted({i for r in read for i in r["compare"]["model_only"]}),
        "engine_only": sorted({i for r in read for i in r["compare"]["engine_only"]}),
        "post_issues": sum(len(r["compare"]["posts"]) for r in read),
        "curve_points_agree": sum(_part(r, "curve_points").get("agree", 0) for r in read),
        "curve_points_model_only": sum(len(_part(r, "curve_points").get("model_only", [])) for r in read),
        "curve_points_engine_only": sum(len(_part(r, "curve_points").get("engine_only", [])) for r in read),
        "discarded": sum(r["discarded"] for r in read),
        "failed": [r["index"] for r in results if r.get("status") != "READ"],
    }


def _rate(agree: int, *others: int) -> float | None:
    total = agree + sum(others)
    return round(100.0 * agree / total, 1) if total else None


def agreement(results: list[dict]) -> dict:
    """How often the model's reading matched the engine's, by kind of thing read. Each rate is a share of what either
    reader found. It measures how far two readers agree, not whether either is right: every difference is a place to look."""
    read = [r for r in results if r.get("status") == "READ"]
    s = summarise(results)
    structures_only_model = sum(len(r["compare"]["model_only"]) for r in read)
    structures_only_engine = sum(len(r["compare"]["engine_only"]) for r in read)
    posts_read = sum(len(r["found"].get("grade_posts", [])) for r in read)
    return {
        "structures": {
            "agree": s["agree"],
            "model_only": structures_only_model,
            "engine_only": structures_only_engine,
            "rate": _rate(s["agree"], structures_only_model, structures_only_engine),
        },
        "grade_posts": {
            "read_by_model": posts_read,
            "differences": s["post_issues"],
            "rate": _rate(max(posts_read - s["post_issues"], 0), min(s["post_issues"], posts_read)),
        },
        "curve_points": {
            "agree": s["curve_points_agree"],
            "model_only": s["curve_points_model_only"],
            "engine_only": s["curve_points_engine_only"],
            "rate": _rate(s["curve_points_agree"], s["curve_points_model_only"], s["curve_points_engine_only"]),
        },
    }


def summarise_boxes(results: list[dict]) -> dict:
    """What the curve box readings say in numbers."""
    read = [x for x in results if x.get("status") == "READ"]
    by = {name: sum(1 for x in read if x["compare"]["status"] == name) for name in ("AGREE", "DIFFERS", "UNREAD")}
    checked = by["AGREE"] + by["DIFFERS"]
    return {
        "boxes": len(results),
        "read": len(read),
        "agree": by["AGREE"],
        "differs": by["DIFFERS"],
        "unread": by["UNREAD"],
        "not_asked": [x["key"] for x in results if x.get("status") != "READ"],
        "agreement_pct": round(100.0 * by["AGREE"] / checked, 1) if checked else None,
        "fields_confirmed": sum(len(x["compare"]["confirmed"]) for x in read),
        "field_differences": sum(len(x["compare"]["issues"]) for x in read),
        "fields_only_the_model_read": sum(1 for x in read for i in x["compare"]["issues"] if i["engine"] is None),
        "read_as_another_curve": sum(1 for x in read if x["compare"].get("attribution")),
        "discarded": sum(x.get("discarded", 0) for x in read),
    }
