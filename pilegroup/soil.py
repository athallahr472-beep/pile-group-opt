"""Soil profile, axial capacity and axial stiffness of one pile. Units: kN, m, kPa."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GAMMA_W = 9.81


@dataclass(frozen=True)
class Layer:
    """One soil layer. Missing values are estimated from the SPT blow count."""

    thickness: float
    kind: str                     # "clay" or "sand"
    gamma: float = 18.0           # bulk unit weight, kN/m3
    N: float = 0.0                # SPT blows / 300 mm
    cu: float | None = None       # undrained strength, kPa (clay)
    E: float | None = None        # Young's modulus, kPa

    def __post_init__(self):
        if self.kind not in ("clay", "sand"):
            raise ValueError(f"layer kind must be 'clay' or 'sand', not '{self.kind}'")
        if self.thickness <= 0:
            raise ValueError("layer thickness must be positive")
        if self.kind == "sand" and self.N <= 0:
            raise ValueError("a sand layer needs its SPT value N")
        if self.kind == "clay" and not self.cu and self.N <= 0:
            raise ValueError("a clay layer needs cu or its SPT value N")

    def strength(self) -> float:
        """cu in kPa; 6 N when only the SPT is known (common correlation, check locally)."""
        return float(self.cu) if self.cu else 6.0 * self.N

    def modulus(self) -> float:
        """E in kPa; 300 cu for clay and 1000 N for sand when not given."""
        return float(self.E) if self.E else (300.0 * self.strength() if self.kind == "clay" else 1000.0 * self.N)


class SoilProfile:
    def __init__(self, layers: list[Layer], water_table: float = 1e9, dz: float = 0.1):
        if not layers:
            raise ValueError("the soil profile is empty")
        self.layers, self.water_table = list(layers), water_table
        top = np.concatenate([[0.0], np.cumsum([la.thickness for la in layers])])
        self.depth = float(top[-1])
        n = int(round(self.depth / dz))
        self.dz = self.depth / n
        self.z = (np.arange(n) + 0.5) * self.dz
        self.index = np.clip(np.searchsorted(top, self.z, side="right") - 1, 0, len(layers) - 1)
        pick = lambda f: np.array([f(la) for la in layers])[self.index]  # noqa: E731
        self.clay = pick(lambda la: la.kind == "clay")
        self.cu = pick(lambda la: la.strength() if la.kind == "clay" else 0.0)
        self.N = pick(lambda la: la.N)
        self.G = pick(lambda la: la.modulus() / (2 * (1.5 if la.kind == "clay" else 1.3)))
        self.nu = pick(lambda la: 0.5 if la.kind == "clay" else 0.3)
        gamma = pick(lambda la: la.gamma) - np.where(self.z > water_table, GAMMA_W, 0.0)
        self.sigma_v = np.cumsum(gamma * self.dz) - 0.5 * gamma * self.dz      # effective vertical stress

    @classmethod
    def from_csv(cls, path: str | Path, water_table: float = 1e9) -> "SoilProfile":
        """CSV header: thickness,kind,gamma,N,cu,E. Empty cells are allowed."""
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = [{k.strip(): (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(f)]
        num = lambda r, k: float(r[k]) if r.get(k) else None  # noqa: E731
        return cls([Layer(float(r["thickness"]), r["kind"].lower(), num(r, "gamma") or 18.0, num(r, "N") or 0.0,
                          num(r, "cu"), num(r, "E")) for r in rows], water_table)


@dataclass(frozen=True)
class PileType:
    """Circular pile."""

    method: str = "bored"         # "bored" or "driven"
    fc: float = 30.0              # MPa
    fs_compression: float = 2.5
    fs_tension: float = 3.0
    stress_limit: float = 0.25    # allowable concrete stress / fc

    def __post_init__(self):
        if self.method not in ("bored", "driven"):
            raise ValueError("pile method must be 'bored' or 'driven'")

    @property
    def E(self) -> float:
        return 4700.0 * np.sqrt(self.fc) * 1000.0


def unit_shaft(soil: SoilProfile, method: str) -> np.ndarray:
    """Ultimate shaft friction with depth (kPa).

    Clay: alpha method of API RP 2A. Sand: Meyerhof (1976), 2 N for driven and N for bored piles.
    """
    psi = soil.cu / np.maximum(soil.sigma_v, 1.0)
    alpha = np.minimum(0.5 * np.maximum(psi, 1e-6) ** np.where(psi <= 1, -0.5, -0.25), 1.0)
    sand = np.minimum((2.0 if method == "driven" else 1.0) * soil.N, 100.0 if method == "driven" else 50.0)
    return np.where(soil.clay, alpha * soil.cu, sand)


def unit_base(soil: SoilProfile, D: float, L: float, method: str) -> float:
    """Ultimate base resistance (kPa), averaged from 1 D above to 2 D below the toe.

    Clay: 9 cu. Sand: Meyerhof (1976), 40 N L/D up to 400 N for driven piles, one third for bored piles.
    """
    zone = (soil.z >= L - D) & (soil.z <= L + 2 * D)
    limit = np.minimum(40.0 * soil.N * L / D, 400.0 * soil.N) / (1.0 if method == "driven" else 3.0)
    return float(np.where(soil.clay, 9.0 * soil.cu, limit)[zone].mean())


@dataclass(frozen=True)
class PileCapacity:
    D: float
    L: float
    shaft: float                  # ultimate, kN
    base: float                   # ultimate, kN
    allow_compression: float
    allow_tension: float
    stiffness: float              # single pile head stiffness, kN/m
    rm: float                     # radius of influence, m


def pile_capacity(soil: SoilProfile, D: float, L: float, pile: PileType = PileType()) -> PileCapacity:
    """Allowable loads and head stiffness of a pile whose head is at ground level."""
    if L + 2 * D > soil.depth + 1e-9:
        raise ValueError(f"a {L:g} m pile needs soil data to {L + 2 * D:.1f} m, the profile ends at {soil.depth:g} m")
    on = soil.z < L
    area = np.pi * D**2 / 4
    shaft = float(np.pi * D * np.sum(unit_shaft(soil, pile.method)[on]) * soil.dz)
    base = unit_base(soil, D, L, pile.method) * area
    structural = pile.stress_limit * pile.fc * 1000.0 * area
    k, rm = head_stiffness(soil, D, L, pile.E)
    return PileCapacity(D, L, shaft, base, min((shaft + base) / pile.fs_compression, structural),
                        shaft / pile.fs_tension, k, rm)


def head_stiffness(soil: SoilProfile, D: float, L: float, Ep: float) -> tuple[float, float]:
    """Elastic head stiffness after Randolph and Wroth (1978), layer by layer.

    Shaft springs 2 pi G / ln(rm / r0), rigid punch 4 G r0 / (1 - nu) at the base. Each slice
    of the pile is solved exactly, from the toe up.
    """
    on = soil.z < L
    G = soil.G[on]
    r0 = D / 2
    G_toe, nu_toe = float(np.interp(L, soil.z, soil.G)), float(np.interp(L, soil.z, soil.nu))
    rm = max(2.5 * L * (1 - float(soil.nu[on].mean())) * min(G.mean() / G_toe, 1.0), 2.0 * D)
    zeta = np.log(rm / r0)
    EA = Ep * np.pi * r0**2
    K = 4 * G_toe * r0 / (1 - nu_toe)
    dz = L / G.size
    for g in G[::-1]:
        m = np.sqrt(2 * np.pi * g / zeta / EA)
        t = np.tanh(m * dz)
        K = EA * m * (K + EA * m * t) / (EA * m + K * t)
    return float(K), float(rm)


def block_capacity(soil: SoilProfile, width_x: float, width_y: float, L: float) -> float:
    """Ultimate capacity of the group failing as one block (Terzaghi and Peck), kN.

    Only meaningful when the toe is in clay; returns infinity for a toe in sand.
    """
    toe = (soil.z >= L) & (soil.z <= L + min(width_x, width_y))
    if not toe.any() or not soil.clay[toe].all():
        return float("inf")
    on = soil.z < L
    friction = np.where(soil.clay, soil.cu, np.minimum(soil.N, 50.0))[on].sum() * soil.dz
    b, l = sorted((width_x, width_y))
    Nc = min(5.0 * (1 + 0.2 * b / l) * (1 + 0.2 * L / b), 9.0)
    return float(2 * (width_x + width_y) * friction + Nc * soil.cu[toe].mean() * width_x * width_y)


