"""Core generational Genetic Algorithm engine (100% NumPy, GUI-independent)."""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from functions.benchmarks import BenchmarkFunction, get_benchmark
from ga.config import GAConfig
from ga.crossover import get_crossover_operator
from ga.encoding import chromosome_to_bitstring, decode_population, initialize_population
from ga.mutation import get_mutation_operator
from ga.selection import get_selection_operator


@dataclass
class GenerationStats:
    """Per-generation metrics recorded in the original objective function scale."""

    generation: int
    best_fitness_original: float
    mean_fitness_original: float
    worst_fitness_original: float
    best_so_far_original: float
    best_individual_decoded: np.ndarray
    best_chromosome: np.ndarray
    population_decoded: np.ndarray
    error_to_optimum: float


@dataclass
class GAResult:
    """Final output and full convergence history of a GA execution."""

    config: GAConfig
    best_chromosome: np.ndarray
    best_bitstring: str
    best_variables: np.ndarray
    best_value: float
    error_to_optimum: float
    best_generation: int
    generations_executed: int
    elapsed_seconds: float
    stop_reason: str
    history: list[GenerationStats]


def _is_better(candidate: float, incumbent: float, maximize: bool) -> bool:
    return candidate > incumbent if maximize else candidate < incumbent


def _evaluate_population(
    population: np.ndarray,
    benchmark: BenchmarkFunction,
    n_vars: int,
    bits_per_var: int,
) -> tuple[np.ndarray, np.ndarray]:
    decoded = decode_population(population, n_vars, bits_per_var, benchmark.bounds)
    objective_values = np.asarray(benchmark.evaluate(decoded), dtype=np.float64)
    return decoded, objective_values


def _extract_generation_extremes(
    objective_values: np.ndarray,
    maximize: bool,
) -> tuple[int, float, float, float]:
    if maximize:
        best_idx = int(np.argmax(objective_values))
        best_val = float(objective_values[best_idx])
        worst_val = float(np.min(objective_values))
    else:
        best_idx = int(np.argmin(objective_values))
        best_val = float(objective_values[best_idx])
        worst_val = float(np.max(objective_values))
    mean_val = float(np.mean(objective_values))
    return best_idx, best_val, mean_val, worst_val


def run_ga(
    config: GAConfig,
    on_generation: Callable[[GenerationStats], None] | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> GAResult:
    """Execute the binary-coded Genetic Algorithm according to ``config``.

    Args:
        config: Validated GA configuration.
        on_generation: Optional callback invoked after each generation (including gen 0).
        stop_check: Optional predicate polled each generation to abort early.

    Returns:
        GAResult with final best solution and per-generation convergence history.
    """
    start_time = time.perf_counter()
    config.validate()

    benchmark = get_benchmark(config.function_name)
    bits_per_var = config.effective_bits_per_var
    pm_bit = config.effective_mutation_bit_prob
    rng = np.random.default_rng(config.seed)

    selection_spec = get_selection_operator(config.selection_method)
    crossover_spec = get_crossover_operator(config.crossover_method)
    mutation_spec = get_mutation_operator(config.mutation_method)

    # Generation 0: random initialization and initial evaluation
    population = initialize_population(
        config.population_size,
        config.n_vars,
        bits_per_var,
        rng,
    )
    decoded, obj_values = _evaluate_population(
        population,
        benchmark,
        config.n_vars,
        bits_per_var,
    )

    best_idx, gen_best, gen_mean, gen_worst = _extract_generation_extremes(
        obj_values,
        benchmark.maximize,
    )
    best_so_far_val = gen_best
    best_so_far_vars = decoded[best_idx].copy()
    best_so_far_chrom = population[best_idx].copy()
    best_generation = 0
    stagnation_count = 0

    history: list[GenerationStats] = []
    gen0_stats = GenerationStats(
        generation=0,
        best_fitness_original=gen_best,
        mean_fitness_original=gen_mean,
        worst_fitness_original=gen_worst,
        best_so_far_original=best_so_far_val,
        best_individual_decoded=best_so_far_vars.copy(),
        best_chromosome=best_so_far_chrom.copy(),
        population_decoded=decoded.copy(),
        error_to_optimum=abs(best_so_far_val - benchmark.known_optimum_value),
    )
    history.append(gen0_stats)
    if on_generation is not None:
        on_generation(gen0_stats)

    stop_reason = "max_generations"
    generations_executed = 0

    if stop_check is not None and stop_check():
        stop_reason = "stopped_by_user"
    elif (
        config.stop_on_tolerance
        and gen0_stats.error_to_optimum < config.tolerance_eps
    ):
        stop_reason = "tolerance"
    else:
        gen_iterator = (
            range(1, config.max_generations + 1)
            if config.stop_on_max_generations
            else itertools.count(1)
        )

        for gen in gen_iterator:
            if stop_check is not None and stop_check():
                stop_reason = "stopped_by_user"
                break

            # Elitism: preserve the e best chromosomes intact
            if config.elitism_count > 0:
                sort_key = -obj_values if benchmark.maximize else obj_values
                elite_indices = np.argsort(sort_key, kind="mergesort")[: config.elitism_count]
                elites = population[elite_indices].copy()
            else:
                elites = None

            # Selection, crossover, and mutation for offspring Q
            needed = config.population_size - config.elitism_count
            offspring: list[np.ndarray] = []
            while len(offspring) < needed:
                parent_indices = selection_spec.selector(
                    obj_values,
                    benchmark.maximize,
                    rng,
                    n_select=2,
                    tournament_size=config.tournament_size,
                    ranking_pressure=config.ranking_pressure,
                )
                p1 = population[int(parent_indices[0])]
                p2 = population[int(parent_indices[1])]

                if rng.random() < config.crossover_prob:
                    h1, h2 = crossover_spec.crossover(
                        p1,
                        p2,
                        rng,
                        uniform_swap_prob=config.uniform_swap_prob,
                    )
                else:
                    h1, h2 = p1.copy(), p2.copy()

                h1 = mutation_spec.mutator(
                    h1,
                    rng,
                    mutation_bit_prob=pm_bit,
                    mutation_ind_prob=config.mutation_ind_prob,
                )
                h2 = mutation_spec.mutator(
                    h2,
                    rng,
                    mutation_bit_prob=pm_bit,
                    mutation_ind_prob=config.mutation_ind_prob,
                )

                offspring.append(h1)
                if len(offspring) < needed:
                    offspring.append(h2)

            offspring_matrix = np.vstack(offspring)
            population = (
                np.vstack((elites, offspring_matrix))
                if elites is not None
                else offspring_matrix
            )

            decoded, obj_values = _evaluate_population(
                population,
                benchmark,
                config.n_vars,
                bits_per_var,
            )
            best_idx, gen_best, gen_mean, gen_worst = _extract_generation_extremes(
                obj_values,
                benchmark.maximize,
            )

            if _is_better(gen_best, best_so_far_val, benchmark.maximize):
                best_so_far_val = gen_best
                best_so_far_vars = decoded[best_idx].copy()
                best_so_far_chrom = population[best_idx].copy()
                best_generation = gen
                stagnation_count = 0
            else:
                stagnation_count += 1

            generations_executed = gen
            error = abs(best_so_far_val - benchmark.known_optimum_value)

            stats = GenerationStats(
                generation=gen,
                best_fitness_original=gen_best,
                mean_fitness_original=gen_mean,
                worst_fitness_original=gen_worst,
                best_so_far_original=best_so_far_val,
                best_individual_decoded=decoded[best_idx].copy(),
                best_chromosome=population[best_idx].copy(),
                population_decoded=decoded.copy(),
                error_to_optimum=error,
            )
            history.append(stats)
            if on_generation is not None:
                on_generation(stats)

            if stop_check is not None and stop_check():
                stop_reason = "stopped_by_user"
                break
            if config.stop_on_tolerance and error < config.tolerance_eps:
                stop_reason = "tolerance"
                break
            if (
                config.stop_on_stagnation
                and stagnation_count >= config.stagnation_generations
            ):
                stop_reason = "stagnation"
                break
            if config.stop_on_max_generations and gen >= config.max_generations:
                stop_reason = "max_generations"
                break

    elapsed_seconds = time.perf_counter() - start_time
    return GAResult(
        config=config,
        best_chromosome=best_so_far_chrom,
        best_bitstring=chromosome_to_bitstring(best_so_far_chrom),
        best_variables=best_so_far_vars,
        best_value=best_so_far_val,
        error_to_optimum=abs(best_so_far_val - benchmark.known_optimum_value),
        best_generation=best_generation,
        generations_executed=generations_executed,
        elapsed_seconds=elapsed_seconds,
        stop_reason=stop_reason,
        history=history,
    )
