"""Pile loads, settlement and group stiffness under a rigid cap."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .soil import PileCapacity


@dataclass(frozen=True)
class LoadCase:
    """Loads at the column base. P is positive downward.

    Positive Mx loads the piles at +y, positive My loads the piles at +x.
    """

    name: str
    P: float
    Mx: float = 0.0
    My: float = 0.0


def load_matrix(cases: list[LoadCase]) -> np.ndarray:
    return np.array([[c.P, c.My, c.Mx] for c in cases], float)


def pile_loads(xy: np.ndarray, loads: np.ndarray, k: np.ndarray | None = None) -> np.ndarray:
    """Pile springs under a rigid cap, general axes. (cases, piles)

    With equal springs this is N = P/n + M x / sum(x^2). ``k`` gives each pile its own head
    stiffness, for piles of different length.
    """
    A = np.column_stack([np.ones(len(xy)), xy])
    w = np.ones(len(xy)) if k is None else np.asarray(k, float) / np.mean(k)
    return loads @ np.linalg.pinv(A.T @ (w[:, None] * A)) @ A.T * w


def flexibility(xy: np.ndarray, piles: list[PileCapacity]) -> np.ndarray:
    """Head flexibility with pile-soil-pile interaction, ln(rm/s) / ln(rm/r0).

    Piles of different length share the average radius of influence rm, and the term between
    two piles uses the geometric mean of their flexibilities, which keeps the matrix symmetric.
    """
    D, rm = piles[0].D, float(np.mean([p.rm for p in piles]))
    s = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
    np.fill_diagonal(s, D / 2)
    a = np.clip(np.log(rm / np.maximum(s, D / 2)) / np.log(2 * rm / D), 0.0, 1.0)
    root = np.array([p.stiffness for p in piles]) ** -0.5
    return a * root[:, None] * root


def group_response(xy: np.ndarray, loads: np.ndarray, piles: list[PileCapacity]) -> tuple[np.ndarray, np.ndarray]:
    """Pile reactions and cap movement (settlement, slope x, slope y) for interacting piles."""
    A = np.column_stack([np.ones(len(xy)), xy])
    K = np.linalg.inv(flexibility(xy, piles))
    move = np.linalg.lstsq(A.T @ K @ A, loads.T, rcond=1e-10)[0].T
    return move @ A.T @ K, move


def carries_moment(xy: np.ndarray, loads: np.ndarray, tol: float = 1e-6) -> bool:
    """True when the layout can balance every load case by pile axial forces alone."""
    N = pile_loads(xy, loads)
    back = N @ np.column_stack([np.ones(len(xy)), xy])
    return bool(np.abs(back - loads).max() <= tol * max(np.abs(loads).max(), 1.0))
