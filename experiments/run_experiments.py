"""Headless batch runner for experiments E1, E2, and E3 (90 GA runs total).

Directly invokes the NumPy GA engine (`ga/`) without opening the GUI,
computes the 5 required metrics across seeds 1..10, analyzes Himmelblau's
4 optima distribution in E2, and exports CSV/JSON/LaTeX tables plus
300-DPI convergence plots ready for Overleaf.
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Allow running directly as `python experiments/run_experiments.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from functions.benchmarks import get_benchmark
from ga.config import GAConfig
from ga.engine import GAResult, run_ga

SEEDS = tuple(range(1, 11))
SUCCESS_EPS = 1e-3
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"


@dataclass(frozen=True)
class VariantSpec:
    """One experimental configuration differing by a single factor from baseline."""

    experiment_id: str
    experiment_title: str
    variant_id: str
    variant_label: str
    function_name: str
    n_vars: int
    overrides: dict[str, Any]


def build_experiment_specs() -> list[VariantSpec]:
    """Build the 9 configurations across E1 (Selection), E2 (Crossover), E3 (Mutation)."""
    return [
        # E1: Selection on Rastrigin (n = 10, minimize)
        VariantSpec(
            experiment_id="E1",
            experiment_title="E1: Operadores de selección en Rastrigin (n = 10)",
            variant_id="roulette",
            variant_label="Ruleta (proporcional)",
            function_name="rastrigin",
            n_vars=10,
            overrides={"selection_method": "roulette"},
        ),
        VariantSpec(
            experiment_id="E1",
            experiment_title="E1: Operadores de selección en Rastrigin (n = 10)",
            variant_id="tournament",
            variant_label="Torneo (k = 3)",
            function_name="rastrigin",
            n_vars=10,
            overrides={"selection_method": "tournament", "tournament_size": 3},
        ),
        VariantSpec(
            experiment_id="E1",
            experiment_title="E1: Operadores de selección en Rastrigin (n = 10)",
            variant_id="ranking",
            variant_label="Ranking lineal (s = 1.5)",
            function_name="rastrigin",
            n_vars=10,
            overrides={"selection_method": "ranking", "ranking_pressure": 1.5},
        ),
        # E2: Crossover on Himmelblau (n = 2, minimize)
        VariantSpec(
            experiment_id="E2",
            experiment_title="E2: Operadores de cruce en Himmelblau (n = 2)",
            variant_id="one_point",
            variant_label="Cruce de un punto",
            function_name="himmelblau",
            n_vars=2,
            overrides={"crossover_method": "one_point"},
        ),
        VariantSpec(
            experiment_id="E2",
            experiment_title="E2: Operadores de cruce en Himmelblau (n = 2)",
            variant_id="two_point",
            variant_label="Cruce de dos puntos",
            function_name="himmelblau",
            n_vars=2,
            overrides={"crossover_method": "two_point"},
        ),
        VariantSpec(
            experiment_id="E2",
            experiment_title="E2: Operadores de cruce en Himmelblau (n = 2)",
            variant_id="uniform",
            variant_label="Cruce uniforme (p₀ = 0.5)",
            function_name="himmelblau",
            n_vars=2,
            overrides={"crossover_method": "uniform", "uniform_swap_prob": 0.5},
        ),
        # E3: Mutation on Peaks (n = 2, maximize)
        VariantSpec(
            experiment_id="E3",
            experiment_title="E3: Operadores de mutación en Peaks (n = 2)",
            variant_id="bit_flip",
            variant_label="Bit-flip por bit (Pm = 1/ℓ)",
            function_name="peaks",
            n_vars=2,
            overrides={"mutation_method": "bit_flip", "mutation_bit_prob": None},
        ),
        VariantSpec(
            experiment_id="E3",
            experiment_title="E3: Operadores de mutación en Peaks (n = 2)",
            variant_id="one_bit",
            variant_label="Mutación de un bit (Pmᵢ = 0.2)",
            function_name="peaks",
            n_vars=2,
            overrides={"mutation_method": "one_bit", "mutation_ind_prob": 0.2},
        ),
        VariantSpec(
            experiment_id="E3",
            experiment_title="E3: Operadores de mutación en Peaks (n = 2)",
            variant_id="inversion",
            variant_label="Inversión de segmento (Pmᵢ = 0.2)",
            function_name="peaks",
            n_vars=2,
            overrides={"mutation_method": "inversion", "mutation_ind_prob": 0.2},
        ),
    ]


def build_base_config(spec: VariantSpec, seed: int) -> GAConfig:
    """Construct the baseline GAConfig with only the single factor overridden."""
    params: dict[str, Any] = {
        "function_name": spec.function_name,
        "n_vars": spec.n_vars,
        "bits_per_var": 16,
        "population_size": 50,
        "max_generations": 200,
        "crossover_prob": 0.8,
        "elitism_count": 1,
        "seed": seed,
        "selection_method": "tournament",
        "tournament_size": 3,
        "ranking_pressure": 1.5,
        "crossover_method": "two_point",
        "uniform_swap_prob": 0.5,
        "mutation_method": "bit_flip",
        "mutation_bit_prob": None,
        "mutation_ind_prob": 0.2,
        "stop_on_max_generations": True,
        "stop_on_tolerance": False,
        "stop_on_stagnation": False,
    }
    params.update(spec.overrides)
    return GAConfig(**params)


def first_generation_reaching_eps(result: GAResult, eps: float = SUCCESS_EPS) -> int | None:
    """Return the first generation where error_to_optimum < eps, or None."""
    for stats in result.history:
        if stats.error_to_optimum < eps:
            return stats.generation
    return None


def classify_himmelblau_optimum(coords: np.ndarray) -> tuple[int, tuple[float, float], float]:
    """Identify which of Himmelblau's 4 global optima a solution is closest to."""
    optima = get_benchmark("himmelblau").known_optima_coords
    opt_arr = np.asarray(optima, dtype=np.float64)
    distances = np.linalg.norm(opt_arr - coords.reshape(1, 2), axis=1)
    idx = int(np.argmin(distances))
    return idx + 1, (float(optima[idx][0]), float(optima[idx][1])), float(distances[idx])


def run_variant_batch(spec: VariantSpec) -> dict[str, Any]:
    """Execute 10 independent runs (seeds 1..10) for a single variant and aggregate metrics."""
    benchmark = get_benchmark(spec.function_name)
    runs: list[GAResult] = []
    run_rows: list[dict[str, Any]] = []
    himmelblau_counts = {1: 0, 2: 0, 3: 0, 4: 0}

    for seed in SEEDS:
        cfg = build_base_config(spec, seed)
        result = run_ga(cfg, on_generation=None)
        runs.append(result)

        gens_to_eps = first_generation_reaching_eps(result, SUCCESS_EPS)
        reached_eps = result.error_to_optimum < SUCCESS_EPS

        row: dict[str, Any] = {
            "experiment_id": spec.experiment_id,
            "function_name": spec.function_name,
            "variant_id": spec.variant_id,
            "variant_label": spec.variant_label,
            "seed": seed,
            "best_value": result.best_value,
            "error_to_optimum": result.error_to_optimum,
            "best_generation": result.best_generation,
            "reached_eps": reached_eps,
            "gens_to_eps": gens_to_eps,
            "elapsed_seconds": result.elapsed_seconds,
            "best_variables": [float(v) for v in result.best_variables],
        }

        if spec.function_name == "himmelblau":
            opt_idx, opt_coord, dist = classify_himmelblau_optimum(result.best_variables)
            himmelblau_counts[opt_idx] += 1
            row["closest_optimum_idx"] = opt_idx
            row["closest_optimum_coord"] = list(opt_coord)
            row["distance_to_closest_optimum"] = dist

        run_rows.append(row)

    final_vals = np.array([r.best_value for r in runs], dtype=np.float64)
    final_errors = np.array([r.error_to_optimum for r in runs], dtype=np.float64)
    best_final = float(np.max(final_vals) if benchmark.maximize else np.min(final_vals))
    mean_final = float(np.mean(final_vals))
    std_final = float(np.std(final_vals, ddof=1))
    mean_error = float(np.mean(final_errors))

    successful_gens = [
        r["gens_to_eps"]
        for r in run_rows
        if r["reached_eps"] and r["gens_to_eps"] is not None
    ]
    success_rate_pct = 100.0 * len(successful_gens) / float(len(runs))
    mean_gens_to_eps = (
        float(np.mean(successful_gens)) if successful_gens else None
    )

    # Generation-by-generation curves (0..200) averaged across the 10 seeds
    best_matrix = np.array(
        [[s.best_fitness_original for s in r.history] for r in runs],
        dtype=np.float64,
    )
    mean_matrix = np.array(
        [[s.mean_fitness_original for s in r.history] for r in runs],
        dtype=np.float64,
    )

    avg_best_curve = np.mean(best_matrix, axis=0)
    std_best_curve = np.std(best_matrix, axis=0, ddof=1)
    avg_mean_curve = np.mean(mean_matrix, axis=0)

    metrics = {
        "experiment_id": spec.experiment_id,
        "experiment_title": spec.experiment_title,
        "function_name": benchmark.name,
        "function_key": spec.function_name,
        "maximize": benchmark.maximize,
        "n_vars": spec.n_vars,
        "variant_id": spec.variant_id,
        "variant_label": spec.variant_label,
        "best_final": best_final,
        "mean_final": mean_final,
        "std_final": std_final,
        "mean_error": mean_error,
        "success_rate_pct": success_rate_pct,
        "successful_runs": len(successful_gens),
        "total_runs": len(runs),
        "mean_gens_to_eps": mean_gens_to_eps,
        "himmelblau_optima_counts": (
            himmelblau_counts if spec.function_name == "himmelblau" else None
        ),
    }

    return {
        "spec": spec,
        "metrics": metrics,
        "runs": runs,
        "run_rows": run_rows,
        "avg_best_curve": avg_best_curve,
        "std_best_curve": std_best_curve,
        "avg_mean_curve": avg_mean_curve,
    }


def save_experiment_convergence_plot(
    experiment_id: str,
    variants_data: list[dict[str, Any]],
    output_dir: Path,
) -> Path:
    """Save a high-resolution (300 DPI) average convergence plot for one experiment."""
    first_metrics = variants_data[0]["metrics"]
    benchmark = get_benchmark(first_metrics["function_key"])
    generations = np.arange(variants_data[0]["avg_best_curve"].shape[0])

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=300)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    linestyles = ["-", "--", "-."]

    for idx, vdata in enumerate(variants_data):
        avg_curve = vdata["avg_best_curve"]
        std_curve = vdata["std_best_curve"]
        label = vdata["metrics"]["variant_label"]
        color = colors[idx % len(colors)]
        ls = linestyles[idx % len(linestyles)]

        ax.plot(generations, avg_curve, color=color, linestyle=ls, linewidth=2.0, label=label)
        ax.fill_between(
            generations,
            avg_curve - std_curve,
            avg_curve + std_curve,
            color=color,
            alpha=0.12,
        )

    ax.axhline(
        benchmark.known_optimum_value,
        color="#d62728",
        linestyle=":",
        linewidth=1.5,
        label=f"Óptimo conocido ({benchmark.known_optimum_value:.4g})",
    )

    ax.set_title(first_metrics["experiment_title"], fontsize=12, fontweight="bold")
    ax.set_xlabel("Generación", fontsize=10)
    ax.set_ylabel("Mejor f(x) promedio (10 semillas)", fontsize=10)
    ax.set_xlim(0, generations[-1])
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="best", fontsize=9, framealpha=0.9)
    fig.tight_layout()

    filename = f"{experiment_id}_{benchmark.key}_convergence.png"
    out_path = output_dir / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_2d_contour_snapshot(
    experiment_id: str,
    variant_data: dict[str, Any],
    output_dir: Path,
) -> Path:
    """Save a high-resolution 2D contour plot with final populations across the 10 seeds."""
    benchmark = get_benchmark(variant_data["metrics"]["function_key"])
    low, high = benchmark.bounds
    grid_1d = np.linspace(low, high, 200)
    xx, yy = np.meshgrid(grid_1d, grid_1d)
    zz = np.asarray(benchmark.evaluate(np.stack((xx, yy), axis=-1)), dtype=np.float64)

    fig, ax = plt.subplots(figsize=(6.0, 5.0), dpi=300)
    filled = ax.contourf(xx, yy, zz, levels=30, cmap="viridis", alpha=0.88)
    ax.contour(xx, yy, zz, levels=16, colors="white", linewidths=0.4, alpha=0.4)
    cbar = fig.colorbar(filled, ax=ax, pad=0.02)
    cbar.set_label("f(x₁, x₂)")

    opt_arr = np.asarray(benchmark.known_optima_coords, dtype=np.float64)
    ax.scatter(
        opt_arr[:, 0],
        opt_arr[:, 1],
        marker="*",
        s=150,
        c="#00e676",
        edgecolors="black",
        linewidths=0.7,
        zorder=4,
        label="Óptimo(s) conocido(s)",
    )

    final_bests = np.array([r.best_variables for r in variant_data["runs"]], dtype=np.float64)
    ax.scatter(
        final_bests[:, 0],
        final_bests[:, 1],
        s=55,
        c="#ff1744",
        edgecolors="white",
        linewidths=0.8,
        marker="o",
        zorder=5,
        label="Mejor solución por semilla (1–10)",
    )

    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_title(
        f"{experiment_id} — {benchmark.name} ({variant_data['metrics']['variant_label']})",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=8, framealpha=0.88)
    fig.tight_layout()

    out_path = output_dir / f"{experiment_id}_{benchmark.key}_{variant_data['metrics']['variant_id']}_contours.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def export_csv_outputs(
    all_results: list[dict[str, Any]],
    output_dir: Path,
) -> tuple[Path, Path, Path]:
    """Export metrics summary, per-run details, and generation-by-generation average curves."""
    metrics_path = output_dir / "metrics_summary.csv"
    runs_path = output_dir / "runs_detail.csv"
    curves_path = output_dir / "convergence_curves.csv"

    metrics_fields = [
        "experiment_id",
        "function_name",
        "n_vars",
        "variant_id",
        "variant_label",
        "best_final",
        "mean_final",
        "std_final",
        "mean_error",
        "success_rate_pct",
        "successful_runs",
        "total_runs",
        "mean_gens_to_eps",
    ]
    with metrics_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=metrics_fields)
        writer.writeheader()
        for item in all_results:
            m = item["metrics"]
            writer.writerow({k: m[k] for k in metrics_fields})

    run_fields = [
        "experiment_id",
        "function_name",
        "variant_id",
        "variant_label",
        "seed",
        "best_value",
        "error_to_optimum",
        "best_generation",
        "reached_eps",
        "gens_to_eps",
        "elapsed_seconds",
        "best_variables",
        "closest_optimum_idx",
        "closest_optimum_coord",
        "distance_to_closest_optimum",
    ]
    with runs_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=run_fields)
        writer.writeheader()
        for item in all_results:
            for row in item["run_rows"]:
                writer.writerow({k: row.get(k, "") for k in run_fields})

    curve_fields = [
        "experiment_id",
        "function_key",
        "variant_id",
        "variant_label",
        "generation",
        "avg_best_f",
        "std_best_f",
        "avg_mean_f",
    ]
    with curves_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=curve_fields)
        writer.writeheader()
        for item in all_results:
            m = item["metrics"]
            for gen, (avg_b, std_b, avg_m) in enumerate(
                zip(
                    item["avg_best_curve"],
                    item["std_best_curve"],
                    item["avg_mean_curve"],
                )
            ):
                writer.writerow(
                    {
                        "experiment_id": m["experiment_id"],
                        "function_key": m["function_key"],
                        "variant_id": m["variant_id"],
                        "variant_label": m["variant_label"],
                        "generation": gen,
                        "avg_best_f": float(avg_b),
                        "std_best_f": float(std_b),
                        "avg_mean_f": float(avg_m),
                    }
                )

    return metrics_path, runs_path, curves_path


def export_latex_tables(
    grouped: dict[str, list[dict[str, Any]]],
    output_dir: Path,
) -> Path:
    """Export ready-to-use LaTeX tables for Overleaf."""
    tex_path = output_dir / "tables_overleaf.tex"
    lines: list[str] = [
        "% Tablas generadas automáticamente por experiments/run_experiments.py",
        "% Requiere \\usepackage{booktabs} en el preámbulo de LaTeX.",
        "",
    ]

    for exp_id, items in grouped.items():
        title = items[0]["metrics"]["experiment_title"]
        lines.extend(
            [
                f"% {title}",
                "\\begin{table}[htbp]",
                "  \\centering",
                f"  \\caption{{Resultados de {title} (10 corridas, semillas 1--10).}}",
                f"  \\label{{tab:{exp_id.lower()}}}",
                "  \\begin{tabular}{lcccccc}",
                "    \\toprule",
                "    Configuración & Mejor & Media & Desv. Est. & Error medio & Tasa éxito (\\%) & Gen. hasta $\\varepsilon$ \\\\",
                "    \\midrule",
            ]
        )
        for item in items:
            m = item["metrics"]
            gens_str = (
                f"{m['mean_gens_to_eps']:.1f}"
                if m["mean_gens_to_eps"] is not None
                else "--"
            )
            label_tex = m["variant_label"].replace("₀", "$_0$").replace("ᵢ", "$_i$").replace("ℓ", "$\\ell$")
            lines.append(
                f"    {label_tex} & {m['best_final']:.6f} & {m['mean_final']:.6f} & "
                f"{m['std_final']:.6f} & {m['mean_error']:.6f} & "
                f"{m['success_rate_pct']:.1f}\\% & {gens_str} \\\\"
            )
        lines.extend(
            [
                "    \\bottomrule",
                "  \\end{tabular}",
                "\\end{table}",
                "",
            ]
        )

    tex_path.write_text("\n".join(lines), encoding="utf-8")
    return tex_path


def export_json_summary(
    all_results: list[dict[str, Any]],
    output_dir: Path,
) -> Path:
    """Export complete experimental metrics, configurations, and curves to JSON."""
    json_path = output_dir / "summary.json"
    payload = {
        "protocol": {
            "baseline": {
                "population_size": 50,
                "max_generations": 200,
                "bits_per_var": 16,
                "crossover_prob": 0.8,
                "mutation_bit_prob": "1/l",
                "elitism_count": 1,
                "selection_method": "tournament (k=3)",
                "crossover_method": "two_point",
                "mutation_method": "bit_flip",
            },
            "seeds": list(SEEDS),
            "success_epsilon": SUCCESS_EPS,
            "total_runs": len(all_results) * len(SEEDS),
        },
        "configurations": [
            {
                "metrics": item["metrics"],
                "runs": item["run_rows"],
                "avg_best_curve": [float(v) for v in item["avg_best_curve"]],
                "std_best_curve": [float(v) for v in item["std_best_curve"]],
            }
            for item in all_results
        ],
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return json_path


def print_console_report(grouped: dict[str, list[dict[str, Any]]]) -> None:
    """Print formatted tables of all 9 configurations and E2 optima counts."""
    for exp_id, items in grouped.items():
        print("=" * 108)
        print(items[0]["metrics"]["experiment_title"])
        print("-" * 108)
        header = (
            f"{'Variante':<34} {'Mejor':>11} {'Media':>11} {'Desv.Est':>11} "
            f"{'ErrorMed':>11} {'Exito%':>8} {'Gen<=1e-3':>10}"
        )
        print(header)
        print("-" * 108)
        for item in items:
            m = item["metrics"]
            gens_str = (
                f"{m['mean_gens_to_eps']:.1f}"
                if m["mean_gens_to_eps"] is not None
                else "N/A"
            )
            print(
                f"{m['variant_label']:<34} "
                f"{m['best_final']:>11.6f} "
                f"{m['mean_final']:>11.6f} "
                f"{m['std_final']:>11.6f} "
                f"{m['mean_error']:>11.6f} "
                f"{m['success_rate_pct']:>7.1f}% "
                f"{gens_str:>10}"
            )
        if exp_id == "E2":
            print("-" * 108)
            print("Distribución por óptimo de Himmelblau (1:(3,2), 2:(-2.81,3.13), 3:(-3.78,-3.28), 4:(3.58,-1.85)):")
            for item in items:
                m = item["metrics"]
                print(f"  - {m['variant_label']}: {m['himmelblau_optima_counts']}")
    print("=" * 108)


def main() -> int:
    """Run all 90 experiments (E1, E2, E3) and save tables and 300-DPI figures."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    specs = build_experiment_specs()

    print(f"Ejecutando {len(specs) * len(SEEDS)} corridas en lote (sin GUI)...")
    all_results: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, Any]]] = {"E1": [], "E2": [], "E3": []}

    for idx, spec in enumerate(specs, start=1):
        print(f"[{idx}/{len(specs)}] {spec.experiment_id} — {spec.variant_label} (semillas 1..10)...")
        data = run_variant_batch(spec)
        all_results.append(data)
        grouped[spec.experiment_id].append(data)

    generated_plots: list[Path] = []
    for exp_id, items in grouped.items():
        generated_plots.append(save_experiment_convergence_plot(exp_id, items, RESULTS_DIR))
        if exp_id in {"E2", "E3"}:
            for item in items:
                generated_plots.append(save_2d_contour_snapshot(exp_id, item, RESULTS_DIR))

    metrics_csv, runs_csv, curves_csv = export_csv_outputs(all_results, RESULTS_DIR)
    tex_path = export_latex_tables(grouped, RESULTS_DIR)
    json_path = export_json_summary(all_results, RESULTS_DIR)

    print()
    print_console_report(grouped)
    print("\nArchivos exportados en:", RESULTS_DIR)
    print(f"  - Resumen métricas CSV: {metrics_csv.name}")
    print(f"  - Detalle 90 corridas CSV: {runs_csv.name}")
    print(f"  - Curvas promedio (0..200) CSV: {curves_csv.name}")
    print(f"  - Resumen completo JSON: {json_path.name}")
    print(f"  - Tablas LaTeX (Overleaf): {tex_path.name}")
    for p in generated_plots:
        print(f"  - Gráfica 300 DPI: {p.name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
