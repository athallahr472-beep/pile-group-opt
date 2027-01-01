"""NSGA-II (Deb et al., 2002) for any kind of individual.

The caller supplies ``evaluate(individual) -> (objectives, violation)`` and
``vary(parent_a, parent_b, rng) -> child``. All objectives are minimized; a violation of zero
means feasible.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass
class Population:
    items: list[Any]
    F: np.ndarray                 # (n, objectives)
    CV: np.ndarray                # (n,)
    rank: np.ndarray | None = None
    crowd: np.ndarray | None = None

    def take(self, idx) -> "Population":
        idx = np.asarray(idx, int)
        return Population([self.items[i] for i in idx], self.F[idx], self.CV[idx])


def non_dominated_rank(F: np.ndarray, CV: np.ndarray) -> np.ndarray:
    """Front number of each individual with the constraint-domination rule."""
    better = np.all(F[:, None] <= F[None], axis=2) & np.any(F[:, None] < F[None], axis=2)
    ok = CV <= 0
    dom = np.where(ok[:, None] & ok[None], better, CV[:, None] < CV[None])
    count, rank, r = dom.sum(axis=0), np.full(len(F), -1), 0
    while np.any(rank < 0):
        front = (rank < 0) & (count == 0)
        rank[front] = r
        count = count - dom[front].sum(axis=0)
        r += 1
    return rank


def crowding(F: np.ndarray, rank: np.ndarray) -> np.ndarray:
    out = np.zeros(len(F))
    for r in np.unique(rank):
        idx = np.nonzero(rank == r)[0]
        for f in F[idx].T:
            o = np.argsort(f, kind="stable")
            span = f[o[-1]] - f[o[0]]
            out[idx[o[[0, -1]]]] = np.inf
            if idx.size > 2 and span > 0:
                out[idx[o[1:-1]]] += (f[o[2:]] - f[o[:-2]]) / span
    return out


def _rank(pop: Population) -> Population:
    pop.rank = non_dominated_rank(pop.F, pop.CV)
    pop.crowd = crowding(pop.F, pop.rank)
    return pop


def minimize(first: list[Any], evaluate: Callable, vary: Callable, generations: int, rng: np.random.Generator,
             size: int | None = None, callback: Callable[[int, Population], None] | None = None) -> Population:
    """Run NSGA-II and return the final ranked population."""
    size = size or len(first)

    def assess(items):
        F, CV = zip(*(evaluate(i) for i in items))
        return Population(list(items), np.array(F, float), np.array(CV, float))

    def select(pop):
        _rank(pop)
        keep = np.lexsort((-pop.crowd, pop.rank))[:size]
        return _rank(pop.take(keep))

    pop = select(assess(first))
    for g in range(generations):
        def parent():
            i, j = rng.integers(len(pop.items), size=2)
            a, b = (pop.rank[i], -pop.crowd[i]), (pop.rank[j], -pop.crowd[j])
            return pop.items[i if a <= b else j]

        child = assess([vary(parent(), parent(), rng) for _ in range(size)])
        pop = select(Population(pop.items + child.items, np.concatenate([pop.F, child.F]),
                                np.concatenate([pop.CV, child.CV])))
        if callback:
            callback(g + 1, pop)
    return pop
