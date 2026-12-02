"""The one bridge symbol, used for every kind of bridge.

Taken from the reference key plan: two stacked bracket halves, each a pair of thick lines square to the track with a
short hook flaring outward at both ends. The black half is the existing bridge and spans the existing track; the
red half is the proposed bridge and runs from the proposed track outward. Where the halves meet, each hook flares
into the other's span, which gives the small crossed shape the reference shows at that joint.

Everything here is in paper millimetres in a frame whose u axis runs along the track and v across it (v up). The
caller places and turns it. Nothing depends on the type of bridge, its span or its size.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Spec:
    """Dimensions in paper mm, measured from the reference."""

    half_gap: float  # each bracket line sits this far either side of the bridge centre
    hook_dx: float  # a hook runs this far sideways ...
    hook_dy: float  # ... and this far further along the line
    pad_exg: float  # the black half reaches this far past the outermost existing track
    pad_pro: float  # the red half reaches this far past the outermost proposed track
    pad_alone: float  # a half drawn with no partner reaches this far either side of its track


@dataclass
class Symbol:
    black: list[list[tuple[float, float]]]  # polylines for the existing half
    red: list[list[tuple[float, float]]]  # polylines for the proposed half
    v_lo: float
    v_hi: float
    joint: float | None
    layout: str  # which arrangement was used; recorded so a person can see it


def _half(v_a: float, v_b: float, spec: Spec) -> list[list[tuple[float, float]]]:
    """One bracket half spanning v_a..v_b: two lines, each with a hook flaring outward at both ends."""
    lo, hi = min(v_a, v_b), max(v_a, v_b)
    lines = []
    for side in (-1.0, 1.0):
        u = side * spec.half_gap
        lines.append(
            [
                (u + side * spec.hook_dx, lo - spec.hook_dy),
                (u, lo),
                (u, hi),
                (u + side * spec.hook_dx, hi + spec.hook_dy),
            ]
        )
    return lines


def build(exg_v: list[float], pro_v: list[float], spec: Spec) -> Symbol | None:
    """The symbol for the tracks at the bridge, given each track's across-track position v in mm.

    Both kinds present: the black half runs from the far side of the existing track(s) to the joint, which sits on
    the proposed track nearest them; the red half runs from the joint out past the farthest proposed track. Only one
    kind present: just that half, centred on its track. No tracks at all: nothing, and the caller says so.
    """
    if exg_v and pro_v:
        mid_e = sum(exg_v) / len(exg_v)
        mid_p = sum(pro_v) / len(pro_v)
        up = mid_p >= mid_e  # the proposed track is above the existing one
        joint = min(pro_v) if up else max(pro_v)
        if up:
            black = _half(min(exg_v) - spec.pad_exg, joint, spec)
            red = _half(joint, max(pro_v) + spec.pad_pro, spec)
            lo, hi = min(exg_v) - spec.pad_exg, max(pro_v) + spec.pad_pro
        else:
            black = _half(joint, max(exg_v) + spec.pad_exg, spec)
            red = _half(min(pro_v) - spec.pad_pro, joint, spec)
            lo, hi = min(pro_v) - spec.pad_pro, max(exg_v) + spec.pad_exg
        return Symbol(black, red, lo, hi, joint, "both")
    if exg_v:
        lo, hi = min(exg_v) - spec.pad_alone, max(exg_v) + spec.pad_alone
        return Symbol(_half(lo, hi, spec), [], lo, hi, None, "existing_only")
    if pro_v:
        lo, hi = min(pro_v) - spec.pad_alone, max(pro_v) + spec.pad_alone
        return Symbol([], _half(lo, hi, spec), lo, hi, None, "proposed_only")
    return None
