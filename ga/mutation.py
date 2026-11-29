"""Binary mutation operators over individual bitstrings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class MutationOperatorSpec:
    """Registry entry describing a mutation operator."""

    key: str
    name: str
    parameter_names: tuple[str, ...]
    mutator: Callable[..., np.ndarray]


def bit_flip_mutation(
    chromosome: np.ndarray,
    rng: np.random.Generator,
    mutation_bit_prob: float | None = None,
    **_: object,
) -> np.ndarray:
    """Flip each bit independently with probability Pm (default 1 / length)."""
    length = chromosome.shape[0]
    prob = (1.0 / length) if mutation_bit_prob is None else float(mutation_bit_prob)
    if not (0.0 <= prob <= 1.0):
        raise ValueError(f"mutation_bit_prob Pm must be in [0, 1], got {prob}.")

    mutated = chromosome.copy()
    flip_mask = rng.random(length) < prob
    mutated[flip_mask] ^= 1
    return mutated


def one_bit_mutation(
    chromosome: np.ndarray,
    rng: np.random.Generator,
    mutation_ind_prob: float = 0.2,
    **_: object,
) -> np.ndarray:
    """Flip exactly one random bit with per-individual probability Pm_i."""
    prob = float(mutation_ind_prob)
    if not (0.0 <= prob <= 1.0):
        raise ValueError(f"mutation_ind_prob Pm_i must be in [0, 1], got {prob}.")

    mutated = chromosome.copy()
    length = mutated.shape[0]
    if length == 0:
        return mutated

    if rng.random() < prob:
        pos = int(rng.integers(0, length))
        mutated[pos] ^= 1
    return mutated


def inversion_mutation(
    chromosome: np.ndarray,
    rng: np.random.Generator,
    mutation_ind_prob: float = 0.2,
    **_: object,
) -> np.ndarray:
    """Invert bit order inside a random inclusive segment [i, j] with probability Pm_i."""
    prob = float(mutation_ind_prob)
    if not (0.0 <= prob <= 1.0):
        raise ValueError(f"mutation_ind_prob Pm_i must be in [0, 1], got {prob}.")

    mutated = chromosome.copy()
    length = mutated.shape[0]
    if length < 2:
        return mutated

    if rng.random() < prob:
        i = int(rng.integers(0, length))
        j = int(rng.integers(0, length - 1))
        if j >= i:
            j += 1
        if i > j:
            i, j = j, i
        mutated[i : j + 1] = mutated[i : j + 1][::-1]
    return mutated


MUTATION_OPERATORS: dict[str, MutationOperatorSpec] = {
    "bit_flip": MutationOperatorSpec(
        key="bit_flip",
        name="Bit-flip por bit",
        parameter_names=("mutation_bit_prob",),
        mutator=bit_flip_mutation,
    ),
    "one_bit": MutationOperatorSpec(
        key="one_bit",
        name="Mutación de un bit",
        parameter_names=("mutation_ind_prob",),
        mutator=one_bit_mutation,
    ),
    "inversion": MutationOperatorSpec(
        key="inversion",
        name="Inversión de segmento",
        parameter_names=("mutation_ind_prob",),
        mutator=inversion_mutation,
    ),
}


def get_mutation_operator(name: str) -> MutationOperatorSpec:
    """Look up a registered mutation operator by key."""
    key = name.strip().lower()
    if key not in MUTATION_OPERATORS:
        available = ", ".join(MUTATION_OPERATORS.keys())
        raise ValueError(f"Unknown mutation method '{name}'. Available: {available}.")
    return MUTATION_OPERATORS[key]
