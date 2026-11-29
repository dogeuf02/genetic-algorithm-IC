"""Phase 3 checkpoint tests for benchmark functions, encoding, operators, and GA engine."""

from __future__ import annotations

import unittest

import numpy as np

from functions import get_benchmark, himmelblau, peaks, rastrigin
from ga import (
    CROSSOVER_OPERATORS,
    MUTATION_OPERATORS,
    SELECTION_OPERATORS,
    GAConfig,
    compute_bits_from_precision,
    decode_population,
    run_ga,
)


class TestBenchmarksCheckpoint(unittest.TestCase):
    """Checkpoint 1: Benchmark functions return expected values at known optima."""

    def test_rastrigin_known_optimum(self) -> None:
        self.assertEqual(rastrigin(np.zeros(2)), 0.0)
        self.assertEqual(rastrigin(np.zeros(10)), 0.0)
        batch = np.zeros((5, 10))
        np.testing.assert_allclose(rastrigin(batch), np.zeros(5), atol=1e-12)

    def test_himmelblau_known_optima(self) -> None:
        exact_opt = np.array([3.0, 2.0])
        self.assertEqual(himmelblau(exact_opt), 0.0)

        optima = np.array(
            [
                [3.0, 2.0],
                [-2.805118, 3.131312],
                [-3.779310, -3.283186],
                [3.584428, -1.848126],
            ]
        )
        values = himmelblau(optima)
        np.testing.assert_allclose(values, np.zeros(4), atol=1e-9)

    def test_peaks_known_optimum(self) -> None:
        opt = np.array([-0.0093, 1.5814])
        val = peaks(opt)
        self.assertAlmostEqual(val, 8.1062, places=4)

        batch = np.array([opt, [0.0, 0.0]])
        vals = peaks(batch)
        self.assertEqual(vals.shape, (2,))
        self.assertAlmostEqual(float(vals[0]), 8.1062, places=4)


class TestEncodingAndConfig(unittest.TestCase):
    """Verify binary encoding examples from the guide and config validations."""

    def test_guide_decoding_and_precision_examples(self) -> None:
        bits = np.array([1, 0, 1, 1, 0, 1, 0, 0], dtype=np.uint8)
        decoded = decode_population(bits, n_vars=1, bits_per_var=8, bounds=(-5.12, 5.12))
        self.assertAlmostEqual(float(decoded[0]), 2.108, places=3)
        self.assertEqual(compute_bits_from_precision(-5.12, 5.12, 0.01), 11)

    def test_config_validations_raise_value_error(self) -> None:
        invalid_cases = [
            {"crossover_prob": 1.2},
            {"tournament_size": 11},
            {"ranking_pressure": 2.5},
            {"uniform_swap_prob": 0.95},
            {"elitism_count": 50, "population_size": 50},
            {"function_name": "himmelblau", "n_vars": 4},
            {
                "stop_on_max_generations": False,
                "stop_on_tolerance": False,
                "stop_on_stagnation": False,
            },
        ]
        for kwargs in invalid_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    GAConfig(**kwargs)


class TestReproducibilityCheckpoint(unittest.TestCase):
    """Checkpoint 2: Same seed yields bit-by-bit identical population and curves."""

    def test_bit_for_bit_reproducibility(self) -> None:
        configs = [
            GAConfig(
                function_name="rastrigin",
                n_vars=4,
                max_generations=25,
                seed=7,
                selection_method="tournament",
                crossover_method="two_point",
                mutation_method="bit_flip",
            ),
            GAConfig(
                function_name="himmelblau",
                n_vars=2,
                max_generations=25,
                seed=13,
                selection_method="roulette",
                crossover_method="one_point",
                mutation_method="one_bit",
            ),
            GAConfig(
                function_name="peaks",
                n_vars=2,
                max_generations=25,
                seed=99,
                selection_method="ranking",
                crossover_method="uniform",
                mutation_method="inversion",
            ),
        ]

        for cfg in configs:
            with self.subTest(cfg=cfg.function_name):
                res1 = run_ga(cfg)
                res2 = run_ga(cfg)

                self.assertEqual(res1.best_bitstring, res2.best_bitstring)
                self.assertEqual(res1.best_value, res2.best_value)
                self.assertEqual(res1.best_generation, res2.best_generation)
                self.assertEqual(len(res1.history), len(res2.history))
                np.testing.assert_array_equal(res1.best_chromosome, res2.best_chromosome)
                np.testing.assert_array_equal(res1.best_variables, res2.best_variables)

                for s1, s2 in zip(res1.history, res2.history):
                    self.assertEqual(s1.generation, s2.generation)
                    self.assertEqual(s1.best_fitness_original, s2.best_fitness_original)
                    self.assertEqual(s1.mean_fitness_original, s2.mean_fitness_original)
                    self.assertEqual(s1.worst_fitness_original, s2.worst_fitness_original)
                    np.testing.assert_array_equal(s1.best_chromosome, s2.best_chromosome)
                    np.testing.assert_array_equal(
                        s1.population_decoded, s2.population_decoded
                    )

    def test_different_seeds_produce_different_runs(self) -> None:
        res_a = run_ga(GAConfig(function_name="himmelblau", max_generations=5, seed=1))
        res_b = run_ga(GAConfig(function_name="himmelblau", max_generations=5, seed=2))
        self.assertFalse(
            np.array_equal(
                res_a.history[0].population_decoded,
                res_b.history[0].population_decoded,
            )
        )


class TestElitismMonotonicityCheckpoint(unittest.TestCase):
    """Checkpoint 3: Best curve is monotone (non-worsening) whenever e >= 1."""

    def test_monotone_best_curve_across_operators_and_functions(self) -> None:
        scenarios = [
            ("rastrigin", 5, "roulette", "one_point", "bit_flip", 1),
            ("rastrigin", 5, "tournament", "two_point", "one_bit", 2),
            ("himmelblau", 2, "ranking", "uniform", "inversion", 1),
            ("peaks", 2, "roulette", "two_point", "bit_flip", 1),
            ("peaks", 2, "tournament", "one_point", "inversion", 2),
            ("peaks", 2, "ranking", "uniform", "one_bit", 1),
        ]

        for fn_name, n_vars, sel, cross, mut, elites in scenarios:
            with self.subTest(fn=fn_name, sel=sel, cross=cross, mut=mut, e=elites):
                benchmark = get_benchmark(fn_name)
                cfg = GAConfig(
                    function_name=fn_name,
                    n_vars=n_vars,
                    population_size=30,
                    max_generations=40,
                    elitism_count=elites,
                    selection_method=sel,
                    crossover_method=cross,
                    mutation_method=mut,
                    seed=5,
                )
                result = run_ga(cfg)
                gen_bests = [s.best_fitness_original for s in result.history]
                so_far_bests = [s.best_so_far_original for s in result.history]

                for prev, curr in zip(gen_bests, gen_bests[1:]):
                    if benchmark.maximize:
                        self.assertGreaterEqual(curr, prev)
                    else:
                        self.assertLessEqual(curr, prev)

                for prev, curr in zip(so_far_bests, so_far_bests[1:]):
                    if benchmark.maximize:
                        self.assertGreaterEqual(curr, prev)
                    else:
                        self.assertLessEqual(curr, prev)


class TestStoppingAndOperatorsCoverage(unittest.TestCase):
    """Verify all registered operators and stopping criteria behave properly."""

    def test_all_registered_operators_present(self) -> None:
        self.assertEqual(set(SELECTION_OPERATORS.keys()), {"roulette", "tournament", "ranking"})
        self.assertEqual(set(CROSSOVER_OPERATORS.keys()), {"one_point", "two_point", "uniform"})
        self.assertEqual(set(MUTATION_OPERATORS.keys()), {"bit_flip", "one_bit", "inversion"})

    def test_stop_check_and_stagnation_criteria(self) -> None:
        seen_gens: list[int] = []
        res_stopped = run_ga(
            GAConfig(function_name="himmelblau", max_generations=100, seed=1),
            on_generation=lambda s: seen_gens.append(s.generation),
            stop_check=lambda: len(seen_gens) >= 6,
        )
        self.assertEqual(res_stopped.stop_reason, "stopped_by_user")
        self.assertEqual(res_stopped.generations_executed, 5)

        res_stag = run_ga(
            GAConfig(
                function_name="rastrigin",
                n_vars=10,
                population_size=10,
                max_generations=500,
                stop_on_max_generations=True,
                stop_on_stagnation=True,
                stagnation_generations=3,
                seed=1,
            )
        )
        self.assertIn(res_stag.stop_reason, {"stagnation", "max_generations"})


if __name__ == "__main__":
    unittest.main()
