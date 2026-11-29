"""Vectorized benchmark objective functions and metadata for GA evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class BenchmarkFunction:
    """Metadata and vectorized evaluator for a benchmark optimization function."""

    key: str
    name: str
    maximize: bool
    default_dim: int
    variable_dim: bool
    bounds: tuple[float, float]
    known_optimum_value: float
    known_optima_coords: tuple[tuple[float, ...], ...]
    description: str
    evaluator: Callable[[np.ndarray], np.ndarray | float]

    def evaluate(self, x: np.ndarray) -> np.ndarray | float:
        """Evaluate the objective function on a vector, population, or grid."""
        return self.evaluator(x)

    def get_optima_for_dim(self, n_vars: int) -> tuple[tuple[float, ...], ...]:
        """Return known optimum coordinates adjusted to the requested dimension."""
        if self.key == "rastrigin":
            return (tuple(0.0 for _ in range(n_vars)),)
        return self.known_optima_coords


def rastrigin(x: np.ndarray) -> np.ndarray | float:
    """Evaluate the n-dimensional Rastrigin function (minimization).

    f(x) = 10*n + sum_{i=1}^n [x_i^2 - 10*cos(2*pi*x_i)]
    Domain: [-5.12, 5.12]^n, global minimum f(0, ..., 0) = 0.
    """
    arr = np.asarray(x, dtype=np.float64)
    n_vars = arr.shape[-1]
    result = 10.0 * n_vars + np.sum(
        arr * arr - 10.0 * np.cos(2.0 * np.pi * arr),
        axis=-1,
    )
    return float(result) if arr.ndim == 1 else result


def himmelblau(x: np.ndarray) -> np.ndarray | float:
    """Evaluate the 2D Himmelblau function (minimization).

    f(x, y) = (x^2 + y - 11)^2 + (x + y^2 - 7)^2
    Domain: [-5, 5]^2, four global minima with f = 0.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1] != 2:
        raise ValueError(f"Himmelblau requires 2 variables, got {arr.shape[-1]}.")
    x1 = arr[..., 0]
    x2 = arr[..., 1]
    result = (x1 * x1 + x2 - 11.0) ** 2 + (x1 + x2 * x2 - 7.0) ** 2
    return float(result) if arr.ndim == 1 else result


def peaks(x: np.ndarray) -> np.ndarray | float:
    """Evaluate MATLAB's 2D Peaks function (maximization).

    f(x, y) = 3*(1-x)^2*exp(-x^2 - (y+1)^2)
              - 10*(x/5 - x^3 - y^5)*exp(-x^2 - y^2)
              - (1/3)*exp(-(x+1)^2 - y^2)
    Domain: [-3, 3]^2, global maximum f ≈ 8.1062 at (-0.0093, 1.5814).
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1] != 2:
        raise ValueError(f"Peaks requires 2 variables, got {arr.shape[-1]}.")
    x1 = arr[..., 0]
    x2 = arr[..., 1]
    term1 = 3.0 * ((1.0 - x1) ** 2) * np.exp(-(x1 * x1) - ((x2 + 1.0) ** 2))
    term2 = -10.0 * (x1 / 5.0 - x1**3 - x2**5) * np.exp(-(x1 * x1) - (x2 * x2))
    term3 = -(1.0 / 3.0) * np.exp(-((x1 + 1.0) ** 2) - (x2 * x2))
    result = term1 + term2 + term3
    return float(result) if arr.ndim == 1 else result


BENCHMARK_FUNCTIONS: dict[str, BenchmarkFunction] = {
    "rastrigin": BenchmarkFunction(
        key="rastrigin",
        name="Rastrigin",
        maximize=False,
        default_dim=2,
        variable_dim=True,
        bounds=(-5.12, 5.12),
        known_optimum_value=0.0,
        known_optima_coords=((0.0, 0.0),),
        description="Multimodal minimization function with a regular grid of local minima.",
        evaluator=rastrigin,
    ),
    "himmelblau": BenchmarkFunction(
        key="himmelblau",
        name="Himmelblau",
        maximize=False,
        default_dim=2,
        variable_dim=False,
        bounds=(-5.0, 5.0),
        known_optimum_value=0.0,
        known_optima_coords=(
            (3.0, 2.0),
            (-2.805118, 3.131312),
            (-3.779310, -3.283186),
            (3.584428, -1.848126),
        ),
        description="2D minimization function with four equivalent global minima at f = 0.",
        evaluator=himmelblau,
    ),
    "peaks": BenchmarkFunction(
        key="peaks",
        name="Peaks",
        maximize=True,
        default_dim=2,
        variable_dim=False,
        bounds=(-3.0, 3.0),
        known_optimum_value=8.10621359,
        known_optima_coords=((-0.0093, 1.5814),),
        description="2D maximization function (MATLAB peaks) with nearby local peaks and valleys.",
        evaluator=peaks,
    ),
}


def get_benchmark(name: str) -> BenchmarkFunction:
    """Retrieve a benchmark function specification by key (case-insensitive)."""
    key = name.strip().lower()
    if key not in BENCHMARK_FUNCTIONS:
        available = ", ".join(BENCHMARK_FUNCTIONS.keys())
        raise ValueError(f"Unknown benchmark function '{name}'. Available: {available}.")
    return BENCHMARK_FUNCTIONS[key]
