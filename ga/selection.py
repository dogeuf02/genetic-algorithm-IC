"""Selection operators for binary-coded Genetic Algorithms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class SelectionOperatorSpec:
    """Registry entry describing a selection operator."""

    key: str
    name: str
    requires_positive_shift: bool
    parameter_names: tuple[str, ...]
    selector: Callable[..., np.ndarray]


def _compute_shifted_positive_fitness(
    objective_values: np.ndarray,
    maximize: bool,
    eps: float = 1e-6,
) -> np.ndarray:
    """Shift objective values to strictly positive fitness for proportional selection.

    F_i = f_i - f_min + eps   if maximize
    F_i = f_max - f_i + eps   if minimize
    """
    vals = np.asarray(objective_values, dtype=np.float64)
    if maximize:
        return vals - np.min(vals) + eps
    return np.max(vals) - vals + eps


def _to_maximization_fitness(objective_values: np.ndarray, maximize: bool) -> np.ndarray:
    """Convert objective values to maximization sense without scaling."""
    vals = np.asarray(objective_values, dtype=np.float64)
    return vals if maximize else -vals


def roulette_selection(
    objective_values: np.ndarray,
    maximize: bool,
    rng: np.random.Generator,
    n_select: int = 2,
    **_: object,
) -> np.ndarray:
    """Proportional roulette-wheel selection with positive fitness shifting."""
    pop_size = len(objective_values)
    if pop_size == 0:
        raise ValueError("Cannot select from an empty population.")

    fitness = _compute_shifted_positive_fitness(objective_values, maximize=maximize)
    total = float(np.sum(fitness))
    if total <= 0.0 or not np.isfinite(total):
        probs = np.full(pop_size, 1.0 / pop_size, dtype=np.float64)
    else:
        probs = fitness / total

    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    draws = rng.random(size=n_select)
    indices = np.searchsorted(cdf, draws, side="left")
    return np.clip(indices, 0, pop_size - 1)


def tournament_selection(
    objective_values: np.ndarray,
    maximize: bool,
    rng: np.random.Generator,
    n_select: int = 2,
    tournament_size: int = 3,
    **_: object,
) -> np.ndarray:
    """k-way tournament selection using direct maximization/minimization comparison."""
    pop_size = len(objective_values)
    if pop_size == 0:
        raise ValueError("Cannot select from an empty population.")
    if not (2 <= tournament_size <= 10):
        raise ValueError(f"tournament_size k must be in [2, 10], got {tournament_size}.")

    fitness = _to_maximization_fitness(objective_values, maximize=maximize)
    k = int(tournament_size)
    selected = np.empty(n_select, dtype=np.int64)
    replace = k > pop_size

    for idx in range(n_select):
        competitors = rng.choice(pop_size, size=k, replace=replace)
        winner_local = int(np.argmax(fitness[competitors]))
        selected[idx] = competitors[winner_local]

    return selected


def ranking_selection(
    objective_values: np.ndarray,
    maximize: bool,
    rng: np.random.Generator,
    n_select: int = 2,
    ranking_pressure: float = 1.5,
    **_: object,
) -> np.ndarray:
    """Linear ranking selection with selective pressure s in [1.0, 2.0].

    p_i = (1/N) * [(2 - s) + 2*(s - 1)*(r_i - 1)/(N - 1)]
    where r_i = 1 for the worst and r_i = N for the best.
    """
    pop_size = len(objective_values)
    if pop_size == 0:
        raise ValueError("Cannot select from an empty population.")
    if not (1.0 <= ranking_pressure <= 2.0):
        raise ValueError(f"ranking_pressure s must be in [1.0, 2.0], got {ranking_pressure}.")

    if pop_size == 1:
        return np.zeros(n_select, dtype=np.int64)

    fitness = _to_maximization_fitness(objective_values, maximize=maximize)
    # Shuffle before stable sort to break ties uniformly at random
    perm = rng.permutation(pop_size)
    sorted_perm_idx = np.argsort(fitness[perm], kind="mergesort")
    ordered_indices = perm[sorted_perm_idx]  # worst -> best

    ranks = np.arange(1, pop_size + 1, dtype=np.float64)
    s = float(ranking_pressure)
    rank_probs = (1.0 / pop_size) * (
        (2.0 - s) + 2.0 * (s - 1.0) * (ranks - 1.0) / (pop_size - 1.0)
    )

    probs = np.empty(pop_size, dtype=np.float64)
    probs[ordered_indices] = rank_probs

    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    draws = rng.random(size=n_select)
    indices = np.searchsorted(cdf, draws, side="left")
    return np.clip(indices, 0, pop_size - 1)


SELECTION_OPERATORS: dict[str, SelectionOperatorSpec] = {
    "roulette": SelectionOperatorSpec(
        key="roulette",
        name="Ruleta (proporcional)",
        requires_positive_shift=True,
        parameter_names=(),
        selector=roulette_selection,
    ),
    "tournament": SelectionOperatorSpec(
        key="tournament",
        name="Torneo",
        requires_positive_shift=False,
        parameter_names=("tournament_size",),
        selector=tournament_selection,
    ),
    "ranking": SelectionOperatorSpec(
        key="ranking",
        name="Ranking lineal",
        requires_positive_shift=False,
        parameter_names=("ranking_pressure",),
        selector=ranking_selection,
    ),
}


def get_selection_operator(name: str) -> SelectionOperatorSpec:
    """Look up a registered selection operator by key."""
    key = name.strip().lower()
    if key not in SELECTION_OPERATORS:
        available = ", ".join(SELECTION_OPERATORS.keys())
        raise ValueError(f"Unknown selection method '{name}'. Available: {available}.")
    return SELECTION_OPERATORS[key]
