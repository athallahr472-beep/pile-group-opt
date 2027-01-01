"""Pile cap geometry and strength checks for an irregular layout.

Concrete rules follow ACI 318-14, the basis of SNI 2847:2019. Every check is evaluated for all
trial thicknesses at once, and the smallest thickness that passes is returned.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CapRules:
    fc: float = 30.0              # MPa
    fy: float = 420.0             # MPa
    column: tuple[float, float] = (0.5, 0.5)    # size in x and y, m
    edge: float = 0.15            # clear distance from pile face to cap edge, m
    cover: float = 0.15           # bottom face to centre of steel (pile embedment included), m
    h_min: float = 0.5
    h_max: float = 2.5
    phi_shear: float = 0.75
    phi_flexure: float = 0.90


@dataclass
class CapDesign:
    ok: bool
    h: float
    area: float
    polygon: np.ndarray
    ratios: dict[str, float]      # demand / capacity at thickness h
    As: tuple[float, float]       # bottom steel along x and y, mm2 per m
    governing: str                # check that rules out a cap one step (50 mm) thinner


def cap_polygon(xy: np.ndarray, D: float, rules: CapRules) -> np.ndarray:
    """Convex outline (counter-clockwise) around square pile zones and the column."""
    r = D / 2 + rules.edge
    corners = np.array([[-r, -r], [r, -r], [r, r], [-r, r]])
    c = np.array(rules.column) / 2 + 0.05
    pts = np.concatenate([(xy[:, None] + corners).reshape(-1, 2), corners / r * c])
    pts = np.unique(pts.round(6), axis=0)

    def half(points):
        out: list[np.ndarray] = []
        for p in points:
            while len(out) > 1 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                    - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 1e-12:
                out.pop()
            out.append(p)
        return out[:-1]

    return np.array(half(pts) + half(pts[::-1]))


def polygon_area(p: np.ndarray) -> float:
    q = np.roll(p, -1, axis=0)
    return 0.5 * float(np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]))


def chord(p: np.ndarray, axis: int, at: np.ndarray) -> np.ndarray:
    """Width of a convex polygon along the line (coordinate ``axis`` = ``at``)."""
    at = np.atleast_1d(at)
    a, b = p, np.roll(p, -1, axis=0)
    u0, u1, v0, v1 = a[:, axis], b[:, axis], a[:, 1 - axis], b[:, 1 - axis]
    du = np.where(np.abs(u1 - u0) < 1e-12, np.nan, u1 - u0)
    t = (at[:, None] - u0) / du
    v = np.where((t >= 0) & (t <= 1), v0 + t * (v1 - v0), np.nan)
    hit = ~np.all(np.isnan(v), axis=1)
    out = np.zeros(at.size)
    if hit.any():
        out[hit] = np.nanmax(v[hit], axis=1) - np.nanmin(v[hit], axis=1)
    return out


_ANGLE = np.linspace(0, 2 * np.pi, 48, endpoint=False)
_CIRCLE = np.column_stack([np.cos(_ANGLE), np.sin(_ANGLE)])


def _inside_share(p: np.ndarray, centre: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """Share of each circle (one per radius) that lies inside a convex polygon."""
    pts = centre + radius[:, None, None] * _CIRCLE
    a, e = p, np.roll(p, -1, axis=0) - p
    cross = e[:, 0] * (pts[..., None, 1] - a[:, 1]) - e[:, 1] * (pts[..., None, 0] - a[:, 0])
    return np.all(cross >= -1e-9, axis=-1).mean(axis=1)


def design_cap(xy: np.ndarray, D: float, N: np.ndarray, rules: CapRules = CapRules()) -> CapDesign:
    """Smallest cap thickness for factored pile loads ``N`` (cases, piles), compression positive.

    Cap self-weight is left out of ``N``; it flows straight into the piles.
    """
    poly = cap_polygon(xy, D, rules)
    h = np.arange(rules.h_min, rules.h_max + 1e-9, 0.05)
    d = h - rules.cover
    root = np.sqrt(rules.fc) * 1000.0                                  # kPa
    cx, cy = rules.column

    def share_outside(distance):                                       # ACI 318-14, 13.4.2.5
        return np.clip(distance / D + 0.5, 0.0, 1.0)

    # two-way shear at the column, d/2 from its faces, with unbalanced moment
    bx, by = cx + d, cy + d
    out = share_outside(np.maximum(np.abs(xy[None, :, 0]) - bx[:, None] / 2, np.abs(xy[None, :, 1]) - by[:, None] / 2))
    V = np.einsum("hp,cp->hc", out, N)
    bo = 2 * (bx + by)
    M = np.abs(N @ xy)                                                  # about the column centre: (cases, [x, y])
    stress = np.abs(V) / (bo * d)[:, None]
    for m, b1, b2 in ((M[:, 0], bx, by), (M[:, 1], by, bx)):
        J = d * b1**3 / 6 + b1 * d**3 / 6 + d * b2 * b1**2 / 2
        gamma_v = 1 - 1 / (1 + 2 / 3 * np.sqrt(b1 / b2))
        stress = stress + (gamma_v * b1 / 2 / J)[:, None] * m
    beta = max(cx, cy) / min(cx, cy)
    vc = np.minimum(min(0.33, 0.17 * (1 + 2 / beta)), 0.083 * (2 + 40 * d / bo)) * root
    ratio = {"column punching": stress.max(axis=1) / (rules.phi_shear * vc)}

    # two-way shear around each pile, counting only the part of the perimeter inside the cap
    worst = np.zeros(h.size)
    peak = np.abs(N).max(axis=0)
    for i in np.argsort(-peak):
        if peak[i] < 0.3 * peak.max():
            break
        b = np.pi * (D + d) * _inside_share(poly, xy[i], (D + d) / 2)
        worst = np.maximum(worst, peak[i] / (rules.phi_shear * 0.33 * root * np.maximum(b, 1e-3) * d))
    ratio["pile punching"] = worst

    # one-way shear at d and bending at the face, for the four sides of the column
    shear, As = np.zeros(h.size), [np.zeros(h.size), np.zeros(h.size)]
    for axis, c in ((0, cx / 2), (1, cy / 2)):
        for sign in (1, -1):
            u = sign * xy[:, axis]
            bw = np.maximum(chord(poly, axis, sign * (c + d)), 1e-3)
            q = np.abs(np.einsum("hp,cp->hc", share_outside(u[None] - (c + d)[:, None]), N)).max(axis=1)
            shear = np.maximum(shear, q / (rules.phi_shear * 0.17 * root * bw * d))
            width = max(float(chord(poly, axis, sign * c)[0]), 1e-3)
            m = np.abs(N @ np.maximum(u - c, 0.0)).max()
            k = m / (rules.phi_flexure * width * d**2 * rules.fc * 1000.0)     # = w (1 - 0.59 w)
            w = np.where(k < 0.25, (1 - np.sqrt(np.maximum(1 - 2.36 * k, 0))) / 1.18, np.inf)
            As[axis] = np.maximum(As[axis], w * rules.fc / rules.fy * d * 1e6)
    ratio["one-way shear"] = shear
    limit = 0.85 * 0.85 * 0.375 * rules.fc / rules.fy                  # tension-controlled section
    ratio["bending"] = np.maximum(*As) / (limit * d * 1e6)

    total = np.max(np.stack(list(ratio.values())), axis=0)
    good = np.nonzero(total <= 1.0)[0]
    i = int(good[0]) if good.size else h.size - 1
    governing = "the minimum thickness" if i == 0 else max(ratio, key=lambda k: ratio[k][i - 1])
    minimum = 0.0018 * h[i] * 1e6
    return CapDesign(bool(good.size), float(h[i]), polygon_area(poly), poly, {k: float(v[i]) for k, v in ratio.items()},
                     (float(max(As[0][i], minimum)), float(max(As[1][i], minimum))), governing)
