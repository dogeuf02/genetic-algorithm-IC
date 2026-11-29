"""Configuration dataclass and range validations for the Genetic Algorithm."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from functions.benchmarks import get_benchmark
from ga.crossover import get_crossover_operator
from ga.encoding import compute_bits_from_precision
from ga.mutation import get_mutation_operator
from ga.selection import get_selection_operator


@dataclass
class GAConfig:
    """Complete parameter specification for a binary-coded GA run."""

    # Problem & encoding
    function_name: str = "rastrigin"
    n_vars: int = 2
    bits_per_var: int = 16
    encoding_precision: float | None = None

    # General GA parameters (defaults from guide table 6.2)
    population_size: int = 50
    max_generations: int = 200
    crossover_prob: float = 0.8
    elitism_count: int = 1
    seed: int | None = 1

    # Operators & operator-specific parameters
    selection_method: str = "tournament"
    tournament_size: int = 3
    ranking_pressure: float = 1.5

    crossover_method: str = "two_point"
    uniform_swap_prob: float = 0.5

    mutation_method: str = "bit_flip"
    mutation_bit_prob: float | None = None
    mutation_ind_prob: float = 0.2

    # Combinable stopping criteria (guide section 6.3)
    stop_on_max_generations: bool = True
    stop_on_tolerance: bool = False
    tolerance_eps: float = 1e-3
    stop_on_stagnation: bool = False
    stagnation_generations: int = 30

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate all parameters and raise clear ValueError messages on invalid input."""
        benchmark = get_benchmark(self.function_name)
        self.function_name = benchmark.key

        if self.n_vars < 1:
            raise ValueError(f"Number of variables n must be >= 1, got {self.n_vars}.")
        if not benchmark.variable_dim and self.n_vars != benchmark.default_dim:
            raise ValueError(
                f"Function '{benchmark.name}' requires exactly {benchmark.default_dim} variables, "
                f"got {self.n_vars}."
            )

        if self.encoding_precision is not None:
            if self.encoding_precision <= 0.0:
                raise ValueError(
                    f"Encoding precision epsilon must be > 0, got {self.encoding_precision}."
                )
            computed_bits = compute_bits_from_precision(
                benchmark.bounds[0],
                benchmark.bounds[1],
                self.encoding_precision,
            )
            self.bits_per_var = computed_bits
        elif self.bits_per_var < 1:
            raise ValueError(f"Bits per variable L must be >= 1, got {self.bits_per_var}.")

        if self.population_size < 2:
            raise ValueError(
                f"Population size N must be >= 2, got {self.population_size}."
            )
        if self.max_generations < 1:
            raise ValueError(
                f"Maximum generations T must be >= 1, got {self.max_generations}."
            )
        if not (0.0 <= self.crossover_prob <= 1.0):
            raise ValueError(
                f"Crossover probability Pc must be in [0, 1], got {self.crossover_prob}."
            )
        if not (0 <= self.elitism_count < self.population_size):
            raise ValueError(
                f"Elitism count e must satisfy 0 <= e < N ({self.population_size}), "
                f"got {self.elitism_count}."
            )
        if self.seed is not None and self.seed < 0:
            raise ValueError(f"Random seed must be >= 0 or None, got {self.seed}.")

        sel_spec = get_selection_operator(self.selection_method)
        self.selection_method = sel_spec.key
        if not (2 <= self.tournament_size <= 10):
            raise ValueError(
                f"Tournament size k must be in [2, 10], got {self.tournament_size}."
            )
        if not (1.0 <= self.ranking_pressure <= 2.0):
            raise ValueError(
                f"Ranking selective pressure s must be in [1.0, 2.0], "
                f"got {self.ranking_pressure}."
            )

        cross_spec = get_crossover_operator(self.crossover_method)
        self.crossover_method = cross_spec.key
        if not (0.1 <= self.uniform_swap_prob <= 0.9):
            raise ValueError(
                f"Uniform crossover swap probability p0 must be in [0.1, 0.9], "
                f"got {self.uniform_swap_prob}."
            )

        mut_spec = get_mutation_operator(self.mutation_method)
        self.mutation_method = mut_spec.key
        if self.mutation_bit_prob is not None and not (0.0 <= self.mutation_bit_prob <= 1.0):
            raise ValueError(
                f"Bit-flip mutation probability Pm must be in [0, 1], "
                f"got {self.mutation_bit_prob}."
            )
        if not (0.0 <= self.mutation_ind_prob <= 1.0):
            raise ValueError(
                f"Per-individual mutation probability Pm_i must be in [0, 1], "
                f"got {self.mutation_ind_prob}."
            )

        if not (
            self.stop_on_max_generations
            or self.stop_on_tolerance
            or self.stop_on_stagnation
        ):
            raise ValueError("At least one stopping criterion must be enabled.")
        if self.tolerance_eps <= 0.0:
            raise ValueError(
                f"Stopping tolerance epsilon must be > 0, got {self.tolerance_eps}."
            )
        if self.stagnation_generations < 1:
            raise ValueError(
                f"Stagnation generations G must be >= 1, got {self.stagnation_generations}."
            )

    @property
    def effective_bits_per_var(self) -> int:
        """Return bits per variable L (computed from precision if set)."""
        if self.encoding_precision is not None:
            benchmark = get_benchmark(self.function_name)
            return compute_bits_from_precision(
                benchmark.bounds[0],
                benchmark.bounds[1],
                self.encoding_precision,
            )
        return self.bits_per_var

    @property
    def chromosome_length(self) -> int:
        """Return total chromosome length l = n_vars * L."""
        return self.n_vars * self.effective_bits_per_var

    @property
    def effective_mutation_bit_prob(self) -> float:
        """Return Pm, defaulting to 1 / l when None."""
        if self.mutation_bit_prob is None:
            return 1.0 / float(self.chromosome_length)
        return float(self.mutation_bit_prob)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration including resolved derived fields."""
        data = asdict(self)
        data["effective_bits_per_var"] = self.effective_bits_per_var
        data["chromosome_length"] = self.chromosome_length
        data["effective_mutation_bit_prob"] = self.effective_mutation_bit_prob
        return data
