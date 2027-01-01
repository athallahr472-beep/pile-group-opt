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


def pile_loads(xy: np.ndarray, loads: np.ndarray) -> np.ndarray:
    """Equal pile springs under a rigid cap: N = P/n + M x / sum(x^2), general axes. (cases, piles)"""
    A = np.column_stack([np.ones(len(xy)), xy])
    return loads @ np.linalg.pinv(A.T @ A) @ A.T


def flexibility(xy: np.ndarray, pile: PileCapacity) -> np.ndarray:
    """Head flexibility with pile-soil-pile interaction, ln(rm/s) / ln(rm/r0)."""
    s = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
    np.fill_diagonal(s, pile.D / 2)
    a = np.clip(np.log(pile.rm / np.maximum(s, pile.D / 2)) / np.log(2 * pile.rm / pile.D), 0.0, 1.0)
    return a / pile.stiffness


def group_response(xy: np.ndarray, loads: np.ndarray, pile: PileCapacity) -> tuple[np.ndarray, np.ndarray]:
    """Pile reactions and cap movement (settlement, slope x, slope y) for interacting piles."""
    A = np.column_stack([np.ones(len(xy)), xy])
    K = np.linalg.inv(flexibility(xy, pile))
    move = np.linalg.lstsq(A.T @ K @ A, loads.T, rcond=1e-10)[0].T
    return move @ A.T @ K, move


def carries_moment(xy: np.ndarray, loads: np.ndarray, tol: float = 1e-6) -> bool:
    """True when the layout can balance every load case by pile axial forces alone."""
    N = pile_loads(xy, loads)
    back = N @ np.column_stack([np.ones(len(xy)), xy])
    return bool(np.abs(back - loads).max() <= tol * max(np.abs(loads).max(), 1.0))
