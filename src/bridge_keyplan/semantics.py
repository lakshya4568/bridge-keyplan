"""Reading label rows. Patterns come from the profile; this module only applies them."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .profile import Profile


def normalize_id(raw: str) -> str:
    """'O2' and '02' and '2' are one identifier; the letter suffix stays."""
    s = re.sub(r"\s+", "", raw.upper())
    if s.startswith("O"):
        s = "0" + s[1:]
    m = re.match(r"0*(\d+)([A-Z]?)$", s)
    return f"{int(m.group(1))}{m.group(2)}" if m else s


@dataclass
class Chainage:
    value: float
    raw: str
    proposed: bool = False
    form: str = "value"


@dataclass
class RowFacts:
    ids: list[str] = field(default_factory=list)
    raw_ids: list[str] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    chainages: list[Chainage] = field(default_factory=list)


def read_ids(text: str, profile: Profile) -> tuple[list[str], list[str]]:
    ids, raw = [], []
    for pat in profile.identity:
        for m in pat.finditer(text):
            key = normalize_id(m.group("id"))
            if key not in ids:
                ids.append(key)
                raw.append(m.group(0).strip())
    return ids, raw


def read_kinds(text: str, profile: Profile) -> list[str]:
    return [k for k, pats in profile.keywords.items() if any(p.search(text) for p in pats)]


def read_chainages(text: str, profile: Profile) -> list[Chainage]:
    found: list[tuple[int, int, Chainage]] = []
    for form, pat in profile.chainage:
        for m in pat.finditer(text):
            if any(a <= m.start() < b for a, b, _ in found):
                continue
            g = m.groupdict()
            try:
                if "km" in g and g.get("km") is not None:
                    value = int(g["km"]) * 1000 + float(g["m"])
                else:
                    value = float(g["value"].replace(" ", ""))
            except ValueError:
                continue
            prefix = text[max(0, m.start() - 5) : m.start()].upper()
            proposed = bool(g.get("prefix")) or "PRO" in prefix
            found.append((m.start(), m.end(), Chainage(value, m.group(0).strip(), proposed, form)))
    found.sort(key=lambda f: f[0])
    return [f[2] for f in found]


def read_row(text: str, profile: Profile) -> RowFacts:
    ids, raw = read_ids(text, profile)
    return RowFacts(ids, raw, read_kinds(text, profile), read_chainages(text, profile))


@dataclass
class Description:
    kind: str | None = None
    status: str = "UNKNOWN"
    span: str | None = None
    construction: str | None = None
    levels: dict[str, float] = field(default_factory=dict)


def describe(rows: list[str], profile: Profile) -> Description:
    """Facts of a whole label. Rows are in reading order, so the first statement wins."""
    d = Description()
    joined = " | ".join(rows)
    specific = [k for k in read_kinds(joined, profile) if k != "BRIDGE"]
    d.kind = specific[0] if specific else ("BRIDGE" if read_kinds(joined, profile) else None)
    for status, pats in profile.status.items():
        if any(p.search(joined) for p in pats):
            d.status = "EXISTING+PROPOSED" if d.status not in ("UNKNOWN", status) else status
    m = profile.span.search(joined)
    if m:
        d.span = re.sub(r"\s+", "", m.group(0)).upper()
    up = joined.upper()
    for c in profile.construction:
        if c in up:
            d.construction = c
            break
    for name, pat in profile.levels.items():
        lm = pat.search(joined)
        if lm:
            d.levels[name] = float(lm.group(1))
    return d
