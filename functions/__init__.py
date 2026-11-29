"""Benchmark objective functions package."""

from functions.benchmarks import (
    BENCHMARK_FUNCTIONS,
    BenchmarkFunction,
    get_benchmark,
    himmelblau,
    peaks,
    rastrigin,
)

__all__ = [
    "BENCHMARK_FUNCTIONS",
    "BenchmarkFunction",
    "get_benchmark",
    "himmelblau",
    "peaks",
    "rastrigin",
]
