"""Drawing conventions as data.

Everything that names a word lives in a profile JSON. The engine holds mechanisms only, so a new
convention is a new profile, not a code change. Tuning values are in drawing-relative terms (text
heights) because a drawing's units cannot be trusted before the scale has been measured.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path


@dataclass
class Tuning:
    join_gap_h: float = 6.0
    seed_pad_h: float = 3.0
    leader_snap_h: float = 0.25
    leader_max_prims: int = 30
    leader_tip_h: float = 3.0
    leader_ray_h: float = 24.0
    leader_path_h: float = 150.0
    chain_min_share: float = 0.02  # of the labelled extent
    chain_min_h: float = 150.0
    chain_snap: float = 0.05
    label_near_h: float = 40.0
    identity_merge_h: float = 8.0
    chainage_tol: float = 5.0
    proposed_gap: float = 100.0
    context_along_h: float = 40.0  # half corridor along the alignment, in label text heights
    context_across_h: float = 16.0
    text_pad_h: float = 1.5
    max_extent_h: float = 500.0
    neighbor_share: float = 0.55


@dataclass
class Profile:
    name: str
    identity: list[re.Pattern]
    keywords: dict[str, list[re.Pattern]]
    standalone: set[str]
    construction: list[str]
    chainage: list[tuple[str, re.Pattern]]
    status: dict[str, list[re.Pattern]]
    levels: dict[str, re.Pattern]
    span: re.Pattern
    symbol_names: re.Pattern | None = None
    tuning: Tuning = field(default_factory=Tuning)
    source: dict = field(default_factory=dict)


def _compile(x: str) -> re.Pattern:
    return re.compile(x, re.IGNORECASE)


def from_dict(d: dict) -> Profile:
    tuning = Tuning(**d.get("tuning", {}))
    return Profile(
        name=d.get("name", "custom"),
        identity=[_compile(x) for x in d["identity_patterns"]],
        keywords={k: [_compile(x) for x in v] for k, v in d["structure_keywords"].items()},
        standalone=set(d.get("standalone_kinds", [])),
        construction=sorted(d.get("construction_types", []), key=len, reverse=True),
        chainage=[(c["form"], _compile(c["regex"])) for c in d["chainage_patterns"]],
        status={k: [_compile(x) for x in v] for k, v in d.get("status_patterns", {}).items()},
        levels={k: _compile(v) for k, v in d.get("level_patterns", {}).items()},
        span=_compile(d["span_pattern"]),
        symbol_names=_compile(d["symbol_name_pattern"]) if d.get("symbol_name_pattern") else None,
        tuning=tuning,
        source=d,
    )


def load_profile(path: str | Path | None = None) -> Profile:
    """Load a profile. A custom file only states what differs from the default."""
    base = json.loads(resources.files("bridge_keyplan.profiles").joinpath("default.json").read_text("utf-8"))
    if path:
        custom = json.loads(Path(path).read_text("utf-8"))
        extend = custom.pop("extend", {})
        base.update(custom)
        for key, value in extend.items():
            if isinstance(base.get(key), list):
                base[key] = base[key] + value
            elif isinstance(base.get(key), dict):
                base[key] = {**base[key], **value}
    return from_dict(base)
