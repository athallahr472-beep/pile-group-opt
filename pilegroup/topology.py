"""Topology optimization of the pile field under a flexible cap.

The cap is a Mindlin plate on a square patch of ground. Every node may hold pile stiffness,
with a density from 0 (no pile) to 1 (piles at the closest allowed spacing). SIMP moves a
fixed amount of pile stiffness to where it carries the column loads with the least compliance,
so the result shows the natural load path. ``place_piles`` then turns the density field into
separate piles by weighted Lloyd iterations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

_G = 1 / np.sqrt(3)


def plate_matrix(E: float, nu: float, t: float, a: float) -> np.ndarray:
    """Q4 Mindlin plate of side a, dofs (w, tx, ty) with tx = -dw/dx, ty = -dw/dy in thin plates.

    Bending 2x2, shear 1x1.
    """
    sx, sy = np.array([-1, 1, 1, -1]), np.array([-1, -1, 1, 1])
    Db = E * t**3 / (12 * (1 - nu**2)) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    Ds = 5 / 6 * E / (2 * (1 + nu)) * t
    K = np.zeros((12, 12))

    def shape(x, y):
        return (1 + sx * x) * (1 + sy * y) / 4, sx * (1 + sy * y) / (2 * a), sy * (1 + sx * x) / (2 * a)

    for x in (-_G, _G):
        for y in (-_G, _G):
            _, dx, dy = shape(x, y)
            B = np.zeros((3, 12))
            B[0, 1::3], B[1, 2::3], B[2, 1::3], B[2, 2::3] = dx, dy, dy, dx
            K += B.T @ Db @ B * a * a / 4
    N, dx, dy = shape(0.0, 0.0)
    S = np.zeros((2, 12))
    S[0, 0::3], S[0, 1::3], S[1, 0::3], S[1, 2::3] = dx, N, dy, N
    return K + Ds * S.T @ S * a * a


@dataclass
class PileField:
    x: np.ndarray                 # node coordinates along one side
    rho: np.ndarray               # (ny, nx)
    history: list[float]
    spacing: float


def optimize_field(loads: np.ndarray, n_piles: float, spacing: float, stiffness: float, half_width: float,
                   column: tuple[float, float], thickness: float = 1.0, Ec: float = 2.5e7, m: int = 24,
                   penal: float = 3.0, iters: int = 60) -> PileField:
    """Spread the stiffness of ``n_piles`` piles for minimum compliance over all load cases."""
    a = 2 * half_width / m
    x = np.linspace(-half_width, half_width, m + 1)
    X, Y = (g.ravel() for g in np.meshgrid(x, x))
    n1 = (np.arange(m)[:, None] * (m + 1) + np.arange(m)).ravel()
    el = np.stack([n1, n1 + 1, n1 + m + 2, n1 + m + 1], axis=1)
    dof = (3 * el[:, :, None] + np.arange(3)).reshape(-1, 12)
    Ke = plate_matrix(Ec, 0.2, thickness, a)
    nd = 3 * X.size
    K0 = sp.coo_matrix((np.tile(Ke.ravel(), len(el)), (np.repeat(dof, 12, 1).ravel(), np.tile(dof, (1, 12)).ravel())),
                       shape=(nd, nd)).tocsc()
    near = (np.abs(X) <= max(column[0] / 2, a) + 1e-9) & (np.abs(Y) <= max(column[1] / 2, a) + 1e-9)
    F = np.zeros((nd, len(loads)))
    Xc, Yc = X[near], Y[near]
    for c, (P, My, Mx) in enumerate(loads):
        F[3 * np.nonzero(near)[0], c] = P / near.sum() + My * Xc / (Xc**2).sum() + Mx * Yc / (Yc**2).sum()
    share = a * a / (np.sqrt(3) / 2 * spacing**2)            # piles per node at the closest (triangular) packing
    full = stiffness * share
    budget = min(n_piles / share, 0.95 * X.size)
    R = 1.5 * a
    d2 = (X[:, None] - X) ** 2 + (Y[:, None] - Y) ** 2
    H = np.maximum(0, R - np.sqrt(d2))
    H /= H.sum(axis=1, keepdims=True)
    v = np.full(X.size, budget / X.size)
    w = np.arange(X.size) * 3
    history, scale = [], None
    for _ in range(iters):
        rho = H @ v
        k = full * (1e-4 + rho**penal)
        U = splu(K0 + sp.csc_matrix((k, (w, w)), shape=(nd, nd))).solve(F)
        comp = np.einsum("ic,ic->c", F, U)
        scale = comp if scale is None else scale
        history.append(float(np.mean(comp / scale)))
        g = H.T @ ((U[w] ** 2 / scale).sum(axis=1) * full * penal * rho ** (penal - 1)) / H.sum(axis=0)
        lo, hi = 0.0, 1e12 * max(g.max(), 1e-30)
        for _ in range(100):                                 # optimality criteria update
            mid = np.sqrt(max(lo, 1e-30) * hi) if lo else hi * 1e-9
            new = np.clip(v * np.sqrt(g / mid), np.maximum(v - 0.15, 1e-3), np.minimum(v + 0.15, 1.0))
            if (H @ new).sum() > budget:
                lo = mid
            else:
                hi = mid
            if lo and hi / lo < 1 + 1e-6:
                break
        if np.abs(new - v).max() < 5e-3:
            break
        v = new
    return PileField(x, (H @ v).reshape(m + 1, m + 1), history, spacing)


def place_piles(field: PileField, n: int, rng: np.random.Generator, iters: int = 60) -> np.ndarray:
    """Put n piles at the weighted centres of the density field (centroidal Voronoi cells)."""
    X, Y = (g.ravel() for g in np.meshgrid(field.x, field.x))
    pts = np.column_stack([X, Y])
    weight = field.rho.ravel() ** 2
    weight = np.where(weight > 0.01 * weight.max(), weight, 0.0)
    xy = pts[rng.choice(len(pts), n, replace=False, p=weight / weight.sum())] + rng.normal(0, 1e-3, (n, 2))
    for _ in range(iters):
        owner = ((pts[:, None] - xy) ** 2).sum(-1).argmin(axis=1)
        total = np.bincount(owner, weight, n)
        new = np.column_stack([np.bincount(owner, weight * pts[:, j], n) for j in (0, 1)]) / np.maximum(total, 1e-30)[:, None]
        xy = np.where(total[:, None] > 0, new, xy)
    return xy
