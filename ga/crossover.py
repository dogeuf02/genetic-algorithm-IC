"""Binary crossover operators over complete bitstrings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class CrossoverOperatorSpec:
    """Registry entry describing a crossover operator."""

    key: str
    name: str
    parameter_names: tuple[str, ...]
    crossover: Callable[..., tuple[np.ndarray, np.ndarray]]


def one_point_crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    rng: np.random.Generator,
    **_: object,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-point crossover at a random cut c in [1, length - 1]."""
    length = parent1.shape[0]
    if length < 2:
        return parent1.copy(), parent2.copy()

    cut = int(rng.integers(1, length))
    child1 = np.concatenate((parent1[:cut], parent2[cut:]))
    child2 = np.concatenate((parent2[:cut], parent1[cut:]))
    return child1, child2


def two_point_crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    rng: np.random.Generator,
    **_: object,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-point crossover exchanging the central segment [c1, c2)."""
    length = parent1.shape[0]
    if length < 2:
        return parent1.copy(), parent2.copy()
    if length == 2:
        return one_point_crossover(parent1, parent2, rng)

    c1 = int(rng.integers(1, length))
    c2 = int(rng.integers(1, length - 1))
    if c2 >= c1:
        c2 += 1
    if c1 > c2:
        c1, c2 = c2, c1

    child1 = parent1.copy()
    child2 = parent2.copy()
    child1[c1:c2] = parent2[c1:c2]
    child2[c1:c2] = parent1[c1:c2]
    return child1, child2


def uniform_crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    rng: np.random.Generator,
    uniform_swap_prob: float = 0.5,
    **_: object,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform crossover with binary mask m_i = 1 with probability p0.

    Where m = 1: child1 copies parent1, child2 copies parent2.
    Where m = 0: child1 copies parent2, child2 copies parent1.
    """
    if not (0.1 <= uniform_swap_prob <= 0.9):
        raise ValueError(
            f"uniform_swap_prob p0 must be in [0.1, 0.9], got {uniform_swap_prob}."
        )

    length = parent1.shape[0]
    mask = rng.random(length) < float(uniform_swap_prob)
    child1 = np.where(mask, parent1, parent2)
    child2 = np.where(mask, parent2, parent1)
    return child1, child2


CROSSOVER_OPERATORS: dict[str, CrossoverOperatorSpec] = {
    "one_point": CrossoverOperatorSpec(
        key="one_point",
        name="Cruce de un punto",
        parameter_names=(),
        crossover=one_point_crossover,
    ),
    "two_point": CrossoverOperatorSpec(
        key="two_point",
        name="Cruce de dos puntos",
        parameter_names=(),
        crossover=two_point_crossover,
    ),
    "uniform": CrossoverOperatorSpec(
        key="uniform",
        name="Cruce uniforme",
        parameter_names=("uniform_swap_prob",),
        crossover=uniform_crossover,
    ),
}


def get_crossover_operator(name: str) -> CrossoverOperatorSpec:
    """Look up a registered crossover operator by key."""
    key = name.strip().lower()
    if key not in CROSSOVER_OPERATORS:
        available = ", ".join(CROSSOVER_OPERATORS.keys())
        raise ValueError(f"Unknown crossover method '{name}'. Available: {available}.")
    return CROSSOVER_OPERATORS[key]
