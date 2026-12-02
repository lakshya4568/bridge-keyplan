"""Records passed between stages and written to JSON. No geometry objects, so everything serialises."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Evidence:
    signal: str
    weight: float
    detail: str
    handles: list[str] = field(default_factory=list)


@dataclass
class Bridge:
    key: str  # unique, file-safe; stable for the same input and settings
    bridge_id: str | None
    label: str
    kind: str | None
    status: str
    chainage: float | None
    chainage_raw: str | None
    chainage_proposed: float | None
    chainage_source: str
    anchor: list[float] | None
    anchor_method: str
    tangent_deg: float | None
    alignment_layer: str | None
    gap_to_alignment: float | None
    span: str | None
    construction: str | None
    levels: dict[str, float]
    label_rows: list[str]
    label_row_ids: list[int]
    leader_prims: list[int]
    source_handles: list[str]
    evidence: list[Evidence]
    confidence: float
    review_status: str  # AUTO_CONFIRMED | NEEDS_REVIEW | USER_CONFIRMED | USER_MODIFIED | REJECTED
    warnings: list[str] = field(default_factory=list)
    merged_hits: list[dict] = field(default_factory=list)
    other_views: list[dict] = field(default_factory=list)
    chainage_residual: float | None = None
    ai_opinion: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)
