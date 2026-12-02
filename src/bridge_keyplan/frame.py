"""The extraction boundary: an oriented rectangle with an explicit coordinate system.

Local coordinates have their origin at the bridge anchor. `angle_deg` is the rotation from WCS to local
axes: 0 keeps the drawing's own orientation, the local tangent makes the track horizontal.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from .detect import Analysis
from .dxfstream import DrawingModel
from .profile import Profile
from .records import Bridge


@dataclass
class Frame:
    anchor: list[float]
    angle_deg: float
    u0: float
    v0: float
    u1: float
    v1: float
    orientation: str
    warnings: list[str] = field(default_factory=list)
    neighbours: list[str] = field(default_factory=list)
    expansions: list[str] = field(default_factory=list)

    def to_local(self, pts: np.ndarray) -> np.ndarray:
        a = math.radians(self.angle_deg)
        c, s = math.cos(a), math.sin(a)
        d = pts - np.array(self.anchor)
        return np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]])

    def to_wcs(self, pts: np.ndarray) -> np.ndarray:
        a = math.radians(self.angle_deg)
        c, s = math.cos(a), math.sin(a)
        return np.column_stack([c * pts[:, 0] - s * pts[:, 1], s * pts[:, 0] + c * pts[:, 1]]) + np.array(self.anchor)

    def corners_wcs(self) -> np.ndarray:
        return self.to_wcs(np.array([[self.u0, self.v0], [self.u1, self.v0], [self.u1, self.v1], [self.u0, self.v1]]))

    @property
    def width(self) -> float:
        return self.u1 - self.u0

    @property
    def height(self) -> float:
        return self.v1 - self.v0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["corners_wcs"] = self.corners_wcs().tolist()
        return d


def bridge_height(b: Bridge, analysis: Analysis) -> float:
    if b.label_row_ids:
        return float(np.median([analysis.lines[i].height for i in b.label_row_ids]))
    return analysis.summary["text_height_median"]


def label_points(b: Bridge, analysis: Analysis) -> np.ndarray:
    corners = [c for i in b.label_row_ids for c in analysis.lines[i].corners()]
    return np.array(corners) if corners else np.zeros((0, 2))


def leader_points(b: Bridge, model: DrawingModel) -> np.ndarray:
    pts = [model.points(p) for p in b.leader_prims]
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def compute_frame(
    b: Bridge,
    analysis: Analysis,
    model: DrawingModel,
    profile: Profile,
    others: list[Bridge],
    orientation: str = "original",
    margin_scale: float = 1.0,
    aspect: float = 297 / 210,
) -> Frame:
    t = profile.tuning
    h = bridge_height(b, analysis)
    anchor = np.array(b.anchor)
    angle = 0.0
    if orientation == "alignment" and b.tangent_deg is not None:
        angle = (b.tangent_deg + 90) % 180 - 90  # keep text the right way up
    fr = Frame([float(anchor[0]), float(anchor[1])], angle, 0, 0, 0, 0, orientation)

    along = t.context_along_h * h * margin_scale
    across = t.context_across_h * h * margin_scale

    # the neighbour's own side of the track is theirs: stop the context at the midpoint between anchors
    near_u = [
        other
        for other in others
        if other.key != b.key
        and other.anchor
        and other.chainage is not None
        and b.chainage is not None
        and abs(other.chainage - b.chainage) < 2 * along
    ]
    u_lo, u_hi = -along, along
    for other in near_u:
        u = float(fr.to_local(np.array([other.anchor]))[0, 0])
        if 0 < u < along / t.neighbor_share:
            u_hi = min(u_hi, max(u * t.neighbor_share, 8 * h))
        elif -along / t.neighbor_share < u < 0:
            u_lo = max(u_lo, min(u * t.neighbor_share, -8 * h))

    track = analysis.network.walk(anchor[0], anchor[1], along)
    required = [np.array([[0.0, 0.0], [u_lo, -across], [u_hi, across]])]
    if len(track):
        lt = fr.to_local(track)
        required.append(lt[(lt[:, 0] >= u_lo) & (lt[:, 0] <= u_hi) & (np.abs(lt[:, 1]) <= across * 2)])
    lab = label_points(b, analysis)
    lead = leader_points(b, model)
    pad = t.text_pad_h * h
    for name, pts in (("label", lab), ("leader", lead)):
        if len(pts):
            loc = fr.to_local(pts)
            lo, hi = loc.min(axis=0) - pad, loc.max(axis=0) + pad
            required.append(np.array([lo, hi]))
            fr.expansions.append(name)
    env = np.concatenate(required)
    u0, v0 = env.min(axis=0)
    u1, v1 = env.max(axis=0)
    # by the drawing's usual text, or a tiny label would be given a tiny limit and lose its own text
    limit = t.max_extent_h * max(h, analysis.summary["text_height_median"])
    if u1 - u0 > limit or v1 - v0 > limit:
        fr.warnings.append("REQUIRED_CONTENT_EXCEEDS_MAX_EXTENT")
        u0, u1 = max(u0, -limit / 2), min(u1, limit / 2)
        v0, v1 = max(v0, -limit / 2), min(v1, limit / 2)

    # page aspect: grow the short side, centred, so nothing required moves out
    w, ht = u1 - u0, v1 - v0
    if w / ht < aspect:
        grow = (ht * aspect - w) / 2
        u0, u1 = u0 - grow, u1 + grow
    else:
        grow = (w / aspect - ht) / 2
        v0, v1 = v0 - grow, v1 + grow
    fr.u0, fr.v0, fr.u1, fr.v1 = float(u0), float(v0), float(u1), float(v1)

    for other in others:
        if other.key == b.key or not other.anchor:
            continue
        ou, ov = fr.to_local(np.array([other.anchor]))[0]
        if u0 <= ou <= u1 and v0 <= ov <= v1:
            fr.neighbours.append(other.key)
    return fr


def suggested_scale(fr: Frame, page_w_mm: float = 277.0, nice=(100, 200, 250, 500, 1000, 1250, 2000, 2500, 5000, 10000)) -> int:
    need = fr.width * 1000 / page_w_mm
    return next((s for s in nice if s >= need), int(math.ceil(need)))
