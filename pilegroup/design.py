"""From loads and soil data to a finished pile layout."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import nsga2
from .cap import CapDesign, CapRules, design_cap
from .group import LoadCase, carries_moment, group_response, load_matrix, pile_loads
from .soil import PileCapacity, PileType, SoilProfile, block_capacity, pile_capacity
from .topology import PileField, optimize_field, place_piles

GAMMA_C = 24.0
OBJECTIVES = ("concrete volume (m3)", "load path length (m)", "peak / mean pile utilization")


@dataclass(frozen=True)
class Settings:
    diameters: tuple[float, ...] = (0.4, 0.5, 0.6, 0.8, 1.0)
    lengths: tuple[float, ...] | None = None        # default: every metre the soil data allow
    length_types: int = 3                           # different pile lengths allowed in one group; 1 = all equal
    length_types_min: int = 1                       # 2 or more asks for different lengths even when equal ones are lighter
    n_min: int = 3                                  # two piles cannot resist moment about their own line
    n_max: int = 20
    spacing: float = 3.0                            # minimum centre distance / D
    slenderness: float = 60.0                       # largest L / D
    grid: float = 0.05                              # coordinates are rounded to this, m
    symmetry: str = "none"                          # "none", "x", "y" or "xy": mirrored x and/or y coordinates
    keepout: tuple[tuple[float, float, float, float], ...] = ()     # xmin, ymin, xmax, ymax of areas without piles
    settlement_limit: float = 0.025                 # m
    tilt_limit: float = 1 / 500
    load_factor: float = 1.4                        # used only when no ultimate cases are given
    volume_range: float = 1.6                       # search up to this times the concrete of the best regular grid
    extra_volume: float = 0.10                      # concrete above the lightest design allowed in the recommendation
    population: int = 100
    generations: int = 150
    seed: int = 1


@dataclass(frozen=True)
class Layout:
    """One candidate: index of the diameter, index of the length of each pile, and coordinates."""

    iD: int
    iL: np.ndarray                                  # one index for all piles is also accepted
    xy: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "iL", np.broadcast_to(np.asarray(self.iL, int), len(self.xy)).copy())


@dataclass
class Check:
    layout: Layout
    D: float
    lengths: np.ndarray                             # length of each pile, m
    objectives: tuple[float, float, float]
    violation: float
    cap: CapDesign
    piles: list[PileCapacity]                       # capacity and stiffness of each pile
    service: np.ndarray                             # pile loads with cap weight, (cases, piles)
    reactions: np.ndarray                           # same loads with pile-soil-pile interaction
    settlement: float
    tilt: float
    ratios: dict[str, float] = field(default_factory=dict)

    @property
    def feasible(self) -> bool:
        return self.violation <= 0

    @property
    def n(self) -> int:
        return len(self.layout.xy)

    @property
    def L(self) -> float:
        """Longest pile, m."""
        return float(self.lengths.max())

    @property
    def length_text(self) -> str:
        """All lengths in the group, such as "24" or "20 / 24"."""
        return " / ".join(f"{v:g}" for v in np.unique(self.lengths))

    @property
    def allow_compression(self) -> np.ndarray:
        return np.array([p.allow_compression for p in self.piles])

    @property
    def allow_tension(self) -> np.ndarray:
        return np.array([p.allow_tension for p in self.piles])

    @property
    def utilization(self) -> np.ndarray:
        """Governing share of the allowable load in each pile (rigid cap on pile springs)."""
        return np.maximum(self.service / self.allow_compression, -self.service / self.allow_tension).max(axis=0)

    @property
    def elastic_peak(self) -> float:
        """Highest pile load with pile-soil-pile interaction / allowable load, for information."""
        return float((self.reactions / self.allow_compression).max())


class Problem:
    def __init__(self, service: list[LoadCase], soil: SoilProfile, pile: PileType = PileType(),
                 cap: CapRules = CapRules(), ultimate: list[LoadCase] | None = None, settings: Settings = Settings()):
        if not service:
            raise ValueError("at least one service load case is needed")
        if all(c.P <= 0 for c in service):
            raise ValueError("P must be positive (downward) in at least one service case")
        if settings.symmetry not in ("none", "x", "y", "xy"):
            raise ValueError("symmetry must be none, x, y or xy")
        if not 1 <= settings.length_types_min <= settings.length_types:
            raise ValueError("length_types must be at least length_types_min, and both at least 1")
        self.service, self.soil, self.pile, self.cap, self.settings = list(service), soil, pile, cap, settings
        self.ultimate = list(ultimate) if ultimate else [
            LoadCase(c.name, *(settings.load_factor * v for v in (c.P, c.Mx, c.My))) for c in service]
        self.Ws, self.Wu = load_matrix(self.service), load_matrix(self.ultimate)
        self.diameters = tuple(sorted(settings.diameters))
        deepest = soil.depth - 2 * max(self.diameters)
        self.lengths = tuple(sorted(settings.lengths)) if settings.lengths else tuple(
            np.arange(max(6.0, 10 * min(self.diameters)), deepest + 1e-9, 1.0))
        if not self.lengths or max(self.lengths) > deepest + 1e-9:
            raise ValueError(f"soil data to {soil.depth:g} m allow piles up to {deepest:g} m; check the lengths")
        self.volume_cap = np.inf
        self.table = {(i, j): pile_capacity(soil, D, L, pile)
                      for i, D in enumerate(self.diameters) for j, L in enumerate(self.lengths)}

    # ------------------------------------------------------------------ evaluation
    def check(self, layout: Layout) -> Check:
        """All checks and objectives for one layout. ``ratios`` are demand / capacity."""
        s, xy, n, D = self.settings, layout.xy, len(layout.xy), self.diameters[layout.iD]
        piles = [self.table[layout.iD, int(j)] for j in layout.iL]
        L, k, comp, tens = np.array([(p.L, p.stiffness, p.allow_compression, p.allow_tension) for p in piles]).T
        cap = design_cap(xy, D, pile_loads(xy, self.Wu, k), self.cap)
        loads = self.Ws.copy()
        weight = cap.area * cap.h * GAMMA_C
        centroid = (np.roll(cap.polygon, -1, 0) + cap.polygon).mean(axis=0) / 2
        loads += weight * np.array([1.0, centroid[0], centroid[1]])
        N = pile_loads(xy, loads, k)
        R, move = group_response(xy, loads, piles)
        slope = float(np.hypot(move[:, 1], move[:, 2]).max())
        settle = float((move[:, :1] + move[:, 1:] @ cap.polygon.T).max())
        gap = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) + np.eye(n) * 1e9
        size = np.ptp(xy, axis=0) + D
        ratios = {
            "pile compression": float((N / comp).max()),
            "pile tension": float(max((-N / tens).max(), 0.0)),
            "block failure": float(loads[:, 0].max() * self.pile.fs_compression / block_capacity(self.soil, *size, L.min())),
            "pile spacing": float(s.spacing * D / gap.min()),
            "pile slenderness": float(L.max() / D / s.slenderness),
            "settlement": settle / s.settlement_limit,
            "tilt": slope / s.tilt_limit,
            **{f"cap {k}": v for k, v in cap.ratios.items()},
        }
        if s.keepout:
            clash = max(float((D / 2 - self._clearance(xy, box)).max()) for box in s.keepout)
            ratios["blocked area"] = 1.0 + max(clash, -D) / D
        violation = sum(max(0.0, v - 1.0 - 1e-6) for v in ratios.values())
        if n < s.n_min or not carries_moment(xy, np.array([[1.0, 1.0, 1.0]])):
            violation += 10.0                       # too few piles, or all of them in one line
        volume = np.pi * D**2 / 4 * L.sum() + cap.area * cap.h
        reach = np.linalg.norm(np.maximum(np.abs(xy) - np.array(self.cap.column) / 2, 0.0), axis=1)
        path = float(np.mean((np.abs(N) @ reach) / np.abs(N).sum(axis=1)))
        peak = float(np.max(np.abs(R / comp).max(axis=1) / np.abs(R / comp).mean(axis=1)))
        return Check(layout, D, L, (float(volume), path, peak), float(violation), cap, piles, N, R, settle, slope, ratios)

    def evaluate(self, layout: Layout) -> tuple[tuple[float, float, float], float]:
        r = self.check(layout)
        missing = max(0, self.settings.length_types_min - len(np.unique(r.lengths)))
        return r.objectives, r.violation + missing + max(0.0, r.objectives[0] / self.volume_cap - 1.0)

    # ------------------------------------------------------------------ layouts
    @staticmethod
    def _clearance(xy: np.ndarray, box) -> np.ndarray:
        """Distance from each pile centre to a rectangle, negative inside it."""
        q = np.maximum(np.array(box[:2]) - xy, xy - np.array(box[2:]))
        return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)

    def _leave_keepout(self, xy: np.ndarray, D: float) -> np.ndarray:
        for box in self.settings.keepout:
            out = D / 2 + self.settings.grid / 2
            lo, hi = np.array(box[:2]) - out, np.array(box[2:]) + out
            for i in np.nonzero(self._clearance(xy, box) < D / 2 - 1e-9)[0]:
                moves = np.concatenate([lo - xy[i], hi - xy[i]])
                k = int(np.abs(moves).argmin())
                xy[i, k % 2] += moves[k]
        return xy

    def tidy(self, layout: Layout, rng: np.random.Generator) -> Layout:
        """Push piles apart to the minimum spacing, then round the coordinates."""
        g = self.settings.grid
        layout = self._mirror(layout)
        xy, smin = layout.xy.copy(), self.settings.spacing * self.diameters[layout.iD] + 1.5 * g
        xy = self._leave_keepout(xy, self.diameters[layout.iD])
        least = self.settings.spacing * self.diameters[layout.iD]
        rounded = np.round(xy / g) * g
        if (np.hypot(*(rounded[:, None] - rounded[None]).transpose(2, 0, 1)) + np.eye(len(xy)) * 1e9).min() >= least - 1e-9:
            return Layout(layout.iD, layout.iL, rounded)
        for _ in range(60):
            d = xy[:, None] - xy[None]
            r = np.hypot(d[..., 0], d[..., 1]) + np.eye(len(xy)) * 1e9
            if r.min() >= smin - 1e-3:
                break
            same = r < 1e-6
            if same.any():
                xy = xy + rng.normal(0, 0.05, xy.shape)
                continue
            push = np.where(r < smin, (smin - r) / 2 / r, 0.0)
            xy = xy + 1.02 * np.einsum("ij,ijk->ik", push, d)
            xy = self._leave_keepout(xy, self.diameters[layout.iD])
        return Layout(layout.iD, layout.iL, np.round(xy / g) * g)

    def _mirror(self, layout: Layout) -> Layout:
        pts = np.column_stack([layout.xy, layout.iL])            # x, y, length index
        for axis, name in enumerate("xy"):
            if name in self.settings.symmetry and self.settings.symmetry != "none":
                edge = 0.5 * self.settings.spacing * self.diameters[layout.iD]
                keep, mid = pts[pts[:, axis] >= edge], pts[np.abs(pts[:, axis]) < edge].copy()
                flip = np.array([-1.0, 1.0, 1.0] if axis == 0 else [1.0, -1.0, 1.0])
                mid[:, axis] = 0.0
                new = np.vstack([keep, keep * flip, mid])
                pts = new if 2 <= len(new) <= self.settings.n_max else pts
        return Layout(layout.iD, self._limit_lengths(pts[:, 2].astype(int)), pts[:, :2])

    def _limit_lengths(self, iL: np.ndarray) -> np.ndarray:
        """Keep at most ``length_types`` different lengths; the rarest one joins its nearest neighbour."""
        iL = iL.copy()
        while True:
            values, count = np.unique(iL, return_counts=True)
            if len(values) <= self.settings.length_types:
                return iL
            rare = values[count.argmin()]
            rest = values[values != rare]
            iL[iL == rare] = rest[np.abs(rest - rare).argmin()]

    def vary(self, a: Layout, b: Layout, rng: np.random.Generator) -> Layout:
        """Crossover of matched piles, then one or more small changes."""
        nD, nL = len(self.diameters), len(self.lengths)
        iD, from_b = (a if rng.random() < 0.5 else b).iD, rng.random() < 0.5
        xy, iL = a.xy.copy(), a.iL.copy()
        if rng.random() < 0.8:
            i, j = linear_sum_assignment(((a.xy[:, None] - b.xy[None]) ** 2).sum(-1))
            t = rng.uniform(-0.2, 1.2, (len(i), 1)) if rng.random() < 0.5 else (rng.random((len(i), 1)) < 0.5)
            xy[i] = a.xy[i] + t * (b.xy[j] - a.xy[i])
            if from_b:
                iL[i] = b.iL[j]
        D = self.diameters[iD]
        u = rng.random(7)
        if u[0] < 0.25:
            iL = np.clip(iL + rng.integers(-3, 4), 0, nL - 1)
        if self.settings.length_types > 1 and rng.random() < 0.3:          # some piles get another length
            hit = rng.random(len(iL)) < 0.3
            hit[rng.integers(len(iL))] = True
            iL[hit] = np.clip(iL[hit] + rng.integers(-6, 7), 0, nL - 1) if rng.random() < 0.6 else iL[rng.integers(len(iL))]
        if len(np.unique(iL)) < self.settings.length_types_min:
            hit = rng.random(len(iL)) < 0.5
            iL[hit] = np.clip(iL[hit] + rng.integers(-6, 7), 0, nL - 1)
        if u[1] < 0.10:
            new = int(np.clip(iD + rng.choice((-1, 1)), 0, nD - 1))
            xy, iD = xy * self.diameters[new] / D, new
            D = self.diameters[iD]
        if u[2] < 0.12 and len(xy) > self.settings.n_min:
            gone = rng.integers(len(xy))
            xy, iL = np.delete(xy, gone, axis=0), np.delete(iL, gone)
        elif u[2] > 0.88 and len(xy) < self.settings.n_max:
            near = rng.integers(len(xy))
            xy, iL = np.vstack([xy, xy[near] + rng.normal(0, 2 * D, 2)]), np.append(iL, iL[near])
        if u[3] < 0.5:
            hit = rng.random(len(xy)) < max(0.3, 1 / len(xy))
            xy = xy + hit[:, None] * rng.normal(0, 0.8 * D * 10 ** rng.uniform(-1.3, 0), xy.shape)
        if u[4] < 0.25:
            xy = xy * rng.uniform(0.85, 1.15, 2)
        if u[5] < 0.10:
            xy = xy - xy.mean(axis=0)
        if u[6] < 0.08:                             # mirror one half onto the other
            axis = rng.integers(2)
            keep, mid = xy[:, axis] > 0.5 * D, np.abs(xy[:, axis]) <= 0.5 * D
            mirror = np.array([-1, 1] if axis == 0 else [1, -1])
            both = np.vstack([xy[keep], xy[keep] * mirror, xy[mid]])
            if 2 <= len(both) <= self.settings.n_max:
                xy, iL = both, np.concatenate([iL[keep], iL[keep], iL[mid]])
        return self.tidy(Layout(iD, iL, xy), rng)

    def grid(self, iD: int, iL: int, nx: int, ny: int, pitch: float, centre=(0.0, 0.0)) -> Layout:
        g = self.settings.grid
        step = np.ceil(pitch * self.diameters[iD] / g - 1e-9) * g
        x, y = (np.arange(k) - (k - 1) / 2 for k in (nx, ny))
        xy = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2) * step
        return Layout(iD, iL, xy + np.round(np.asarray(centre) / g) * g)

    def best_grid(self) -> Check | None:
        """Conventional answer: the lightest regular grid that passes every check.

        All sizes, lengths and pitches are tried, with the grid centred under the column and
        under the average load resultant.
        """
        best, centres = None, [np.zeros(2)]
        resultant = self.Ws[:, 1:].sum(axis=0) / self.Ws[:, 0].sum()
        if np.abs(resultant).max() > self.settings.grid / 2:
            centres.append(resultant)
        counts = [(nx, ny) for nx in range(2, 7) for ny in range(2, 7)
                  if self.settings.n_min <= nx * ny <= self.settings.n_max]
        for iD, D in enumerate(self.diameters):
            for nx, ny in counts:
                for pitch in np.arange(self.settings.spacing, self.settings.spacing + 2.01, 0.5):
                    for centre in centres:
                        for iL, L in enumerate(self.lengths):
                            if best and nx * ny * np.pi * D**2 / 4 * L >= best.objectives[0]:
                                break
                            lay = self.grid(iD, iL, nx, ny, pitch, centre)
                            if pile_loads(lay.xy, self.Ws).max() > self.table[iD, iL].allow_compression:
                                continue            # cheap rejection before the full check
                            r = self.check(lay)
                            if r.feasible:
                                if best is None or r.objectives[0] < best.objectives[0]:
                                    best = r
                                break
        return best

    # ------------------------------------------------------------------ optimization
    def pile_field(self, iD: int, iL: int, n: int) -> PileField:
        s = self.settings.spacing * self.diameters[iD]
        half = 0.5 * s * np.sqrt(n) * 1.6 + 0.5 * max(self.cap.column)
        return optimize_field(self.Ws, n, s, self.table[iD, iL].stiffness, half, self.cap.column,
                              thickness=min(max(1.5 * self.diameters[iD], self.cap.h_min), self.cap.h_max))

    def first_population(self, rng: np.random.Generator) -> tuple[list[Layout], PileField, Check | None]:
        """Seeds: layouts read from topology-optimized pile fields for several sizes and counts."""
        P = self.Ws[:, 0].max()
        wanted = []
        for iD in range(len(self.diameters)):
            for iL in np.unique(np.linspace(0, len(self.lengths) - 1, 5).round().astype(int)):
                n = int(np.ceil(1.25 * P / self.table[iD, iL].allow_compression))
                if n <= self.settings.n_max:
                    wanted.append((iD, int(iL), max(n, self.settings.n_min)))
        if not wanted:
            raise ValueError("the loads need more piles than n_max allows: raise n_max, the diameters or the lengths")
        wanted.sort(key=lambda w: w[2] * self.diameters[w[0]] ** 2 * self.lengths[w[1]])
        wanted = wanted[:6]
        fields = [self.pile_field(*w) for w in wanted]
        grid = self.best_grid()                     # the conventional answer competes from the start
        out = [self.tidy(grid.layout, rng)] if grid else []
        if grid and self.settings.length_types_min > 1:             # the same grid with some other lengths
            for _ in range(self.settings.population // 5):
                iL = grid.layout.iL.copy()
                hit = rng.choice(grid.n, rng.integers(1, grid.n), replace=False)
                iL[hit] = np.clip(iL[hit] + rng.choice((-2, -1, 1, 2)), 0, len(self.lengths) - 1)
                out.append(self.tidy(Layout(grid.layout.iD, iL, grid.layout.xy), rng))
        while len(out) < self.settings.population:
            k = len(out) % len(wanted)
            iD, iL, n = wanted[k]
            n = int(np.clip(n + rng.integers(-1, 4), self.settings.n_min, self.settings.n_max))
            out.append(self.tidy(Layout(iD, iL, place_piles(fields[k], n, rng)), rng))
        return out, fields[0], grid

    def solve(self, progress: Callable[[int, nsga2.Population], None] | None = None) -> "Result":
        rng = np.random.default_rng(self.settings.seed)
        first, pile_field, grid = self.first_population(rng)
        if grid:                                    # keep the search away from oversized designs
            self.volume_cap = self.settings.volume_range * grid.objectives[0]
        history = []

        def record(g, pop):
            ok = np.nonzero((pop.rank == 0) & (pop.CV <= 0))[0]
            if ok.size:
                best = ok[recommend(pop.F[ok], self.settings.extra_volume)]
                history.append((g, pop.F[ok].copy(), pop.items[best]))
            if progress:
                progress(g, pop)

        pop = nsga2.minimize(first, self.evaluate, self.vary, self.settings.generations, rng, callback=record)
        ok = [i for i in range(len(pop.items)) if pop.rank[i] == 0 and pop.CV[i] <= 0]
        if not ok:
            worst = self.check(pop.items[int(np.argmin(pop.CV))])
            failing = ", ".join(f"{k} {v:.2f}" for k, v in worst.ratios.items() if v > 1)
            raise RuntimeError(f"no layout passes every check; the closest one fails: {failing}")
        front = [self.check(pop.items[i]) for i in ok]
        F = np.array([c.objectives for c in front])
        _, unique = np.unique(F.round(6), axis=0, return_index=True)
        front = [front[i] for i in unique]
        F = F[unique]
        return Result(self, front, front[recommend(F, self.settings.extra_volume)], front[int(F[:, 0].argmin())], pile_field, grid, history)


def recommend(F: np.ndarray, extra_volume: float = 0.10) -> int:
    """Best load path and evenness among the designs that stay close to the lightest one.

    Load path and evenness are scaled to 0-1 and the point nearest to their ideal is taken.
    """
    near = np.nonzero(F[:, 0] <= (1 + extra_volume) * F[:, 0].min())[0]
    f = F[near, 1:]
    span = np.ptp(f, axis=0)
    return int(near[np.linalg.norm((f - f.min(axis=0)) / np.where(span > 0, span, 1.0), axis=1).argmin()])


@dataclass
class Result:
    problem: Problem
    front: list[Check]
    recommended: Check
    lightest: Check
    field: PileField
    grid: Check | None
    history: list[tuple[int, np.ndarray, Layout]]


def design(service: list[LoadCase], soil: SoilProfile, **kw) -> Result:
    """One call from loads and soil to the optimized layouts."""
    settings = kw.pop("settings", Settings())
    names = set(Settings.__dataclass_fields__)
    settings = replace(settings, **{k: kw.pop(k) for k in list(kw) if k in names})
    return Problem(service, soil, settings=settings, **kw).solve()
