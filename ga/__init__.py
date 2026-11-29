"""Core binary-coded Genetic Algorithm engine package."""

from ga.config import GAConfig
from ga.crossover import CROSSOVER_OPERATORS, get_crossover_operator
from ga.encoding import (
    chromosome_to_bitstring,
    compute_bits_from_precision,
    compute_resolution,
    decode_population,
    initialize_population,
)
from ga.engine import GAResult, GenerationStats, run_ga
from ga.mutation import MUTATION_OPERATORS, get_mutation_operator
from ga.selection import SELECTION_OPERATORS, get_selection_operator

__all__ = [
    "CROSSOVER_OPERATORS",
    "GAConfig",
    "GAResult",
    "GenerationStats",
    "MUTATION_OPERATORS",
    "SELECTION_OPERATORS",
    "chromosome_to_bitstring",
    "compute_bits_from_precision",
    "compute_resolution",
    "decode_population",
    "get_crossover_operator",
    "get_mutation_operator",
    "get_selection_operator",
    "initialize_population",
    "run_ga",
]
