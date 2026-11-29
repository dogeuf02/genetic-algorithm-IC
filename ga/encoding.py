"""Binary encoding, precision-based bit calculation, and vectorized decoding."""

from __future__ import annotations

import math

import numpy as np


def compute_bits_from_precision(lower: float, upper: float, precision: float) -> int:
    """Compute required bits L per variable for target resolution epsilon.

    Formula: L = ceil(log2((b - a) / epsilon + 1))
    """
    if upper <= lower:
        raise ValueError(f"Upper bound ({upper}) must be strictly greater than lower bound ({lower}).")
    if precision <= 0.0:
        raise ValueError(f"Precision epsilon must be positive, got {precision}.")

    raw_bits = math.log2((upper - lower) / precision + 1.0)
    return max(1, int(math.ceil(raw_bits)))


def compute_resolution(lower: float, upper: float, bits_per_var: int) -> float:
    """Compute grid resolution (b - a) / (2^L - 1) for L bits."""
    if upper <= lower:
        raise ValueError(f"Upper bound ({upper}) must be strictly greater than lower bound ({lower}).")
    if bits_per_var < 1:
        raise ValueError(f"bits_per_var must be at least 1, got {bits_per_var}.")
    return (upper - lower) / float((2**bits_per_var) - 1)


def initialize_population(
    pop_size: int,
    n_vars: int,
    bits_per_var: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Initialize a binary population matrix of shape (pop_size, n_vars * bits_per_var)."""
    if pop_size < 1:
        raise ValueError(f"pop_size must be >= 1, got {pop_size}.")
    if n_vars < 1:
        raise ValueError(f"n_vars must be >= 1, got {n_vars}.")
    if bits_per_var < 1:
        raise ValueError(f"bits_per_var must be >= 1, got {bits_per_var}.")

    chrom_length = n_vars * bits_per_var
    return rng.integers(0, 2, size=(pop_size, chrom_length), dtype=np.uint8)


def decode_population(
    population: np.ndarray,
    n_vars: int,
    bits_per_var: int,
    bounds: tuple[float, float],
) -> np.ndarray:
    """Decode binary chromosomes (N, n_vars * L) into real vectors (N, n_vars).

    Uses MSB-first segment representation:
      D_j = sum_{k=0}^{L-1} s_k * 2^k
      x_j = a_j + (b_j - a_j) * D_j / (2^L - 1)
    """
    pop = np.asarray(population, dtype=np.uint8)
    if pop.ndim == 1:
        pop = pop[np.newaxis, :]
        single = True
    elif pop.ndim == 2:
        single = False
    else:
        raise ValueError(f"population must be 1D or 2D, got {pop.ndim}D.")

    expected_len = n_vars * bits_per_var
    if pop.shape[1] != expected_len:
        raise ValueError(
            f"Expected chromosome length {expected_len} (n_vars={n_vars} * L={bits_per_var}), "
            f"got {pop.shape[1]}."
        )

    lower, upper = float(bounds[0]), float(bounds[1])
    if upper <= lower:
        raise ValueError(f"Invalid bounds {bounds}: upper must be > lower.")

    pop_size = pop.shape[0]
    segments = pop.reshape(pop_size, n_vars, bits_per_var)
    exponents = np.arange(bits_per_var - 1, -1, -1, dtype=np.float64)
    weights = np.power(2.0, exponents)
    integers = segments @ weights
    max_int = (2.0**bits_per_var) - 1.0
    decoded = lower + (upper - lower) * (integers / max_int)
    return decoded[0] if single else decoded


def chromosome_to_bitstring(chromosome: np.ndarray) -> str:
    """Convert a 1D binary chromosome array into a compact bitstring."""
    arr = np.asarray(chromosome, dtype=np.uint8).ravel()
    return "".join(str(int(b)) for b in arr)
