"""Qt controller layer bridging the desktop GUI and the NumPy GA engine."""

from __future__ import annotations

import copy
import csv
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

from functions.benchmarks import get_benchmark
from ga.config import GAConfig
from ga.engine import GAResult, GenerationStats, run_ga


@dataclass
class MultiRunSummary:
    """Aggregated statistics across one or more consecutive-seed GA runs."""

    base_config: GAConfig
    n_runs_requested: int
    runs: list[GAResult]
    best_overall_run: GAResult
    mean_final_value: float
    std_final_value: float
    mean_error_to_optimum: float
    total_elapsed_seconds: float
    stopped_early: bool

    @classmethod
    def from_runs(
        cls,
        base_config: GAConfig,
        n_runs_requested: int,
        runs: list[GAResult],
        stopped_early: bool,
    ) -> MultiRunSummary:
        """Compute summary statistics from a non-empty list of GAResult objects."""
        if not runs:
            raise ValueError("Cannot summarize an empty list of GA runs.")

        benchmark = get_benchmark(base_config.function_name)
        final_values = np.array([r.best_value for r in runs], dtype=np.float64)
        errors = np.array([r.error_to_optimum for r in runs], dtype=np.float64)

        best_idx = (
            int(np.argmax(final_values))
            if benchmark.maximize
            else int(np.argmin(final_values))
        )
        ddof = 1 if len(runs) > 1 else 0

        return cls(
            base_config=base_config,
            n_runs_requested=n_runs_requested,
            runs=runs,
            best_overall_run=runs[best_idx],
            mean_final_value=float(np.mean(final_values)),
            std_final_value=float(np.std(final_values, ddof=ddof)),
            mean_error_to_optimum=float(np.mean(errors)),
            total_elapsed_seconds=float(sum(r.elapsed_seconds for r in runs)),
            stopped_early=stopped_early,
        )


class GAWorker(QThread):
    """Background QThread executing single or multi-run GA without blocking the UI."""

    generation_updated = Signal(int, int, object)
    run_finished = Signal(int, int, object)
    experiment_finished = Signal(object)
    error_occurred = Signal(str)

    def __init__(
        self,
        config: GAConfig,
        n_runs: int = 1,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._base_config = copy.deepcopy(config)
        self._n_runs = int(n_runs)
        self._stop_event = threading.Event()

    @property
    def stop_requested(self) -> bool:
        """Thread-safe flag checked each generation to interrupt execution."""
        return self._stop_event.is_set()

    def request_stop(self) -> None:
        """Signal the running GA loop to stop safely at the next generation check."""
        self._stop_event.set()

    def _config_for_run(self, run_offset: int) -> GAConfig:
        cfg = copy.deepcopy(self._base_config)
        if cfg.seed is not None:
            cfg.seed = cfg.seed + run_offset
        cfg.validate()
        return cfg

    def run(self) -> None:
        """Execute ``n_runs`` sequential runs with consecutive seeds."""
        try:
            self._base_config.validate()
            if self._n_runs < 1:
                raise ValueError(f"Number of runs must be >= 1, got {self._n_runs}.")

            completed_runs: list[GAResult] = []
            stopped_early = False

            for run_idx in range(1, self._n_runs + 1):
                if self.stop_requested:
                    stopped_early = True
                    break

                run_cfg = self._config_for_run(run_idx - 1)

                def _on_generation(
                    stats: GenerationStats,
                    current_run: int = run_idx,
                ) -> None:
                    self.generation_updated.emit(current_run, self._n_runs, stats)

                result = run_ga(
                    run_cfg,
                    on_generation=_on_generation,
                    stop_check=self._stop_event.is_set,
                )
                completed_runs.append(result)
                self.run_finished.emit(run_idx, self._n_runs, result)

                if result.stop_reason == "stopped_by_user" or self.stop_requested:
                    stopped_early = True
                    break

            if completed_runs:
                summary = MultiRunSummary.from_runs(
                    base_config=self._base_config,
                    n_runs_requested=self._n_runs,
                    runs=completed_runs,
                    stopped_early=stopped_early,
                )
                self.experiment_finished.emit(summary)
        except Exception as exc:
            self.error_occurred.emit(str(exc))


def export_history_csv(
    data: GAResult | MultiRunSummary,
    file_path: str | Path,
) -> Path:
    """Export per-generation convergence history for one or multiple runs to CSV."""
    target = Path(file_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    runs = data.runs if isinstance(data, MultiRunSummary) else [data]
    fieldnames = [
        "run_index",
        "seed",
        "generation",
        "best_f",
        "mean_f",
        "worst_f",
        "best_so_far_f",
        "error_to_optimum",
    ]

    with target.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for idx, run in enumerate(runs, start=1):
            seed_val = "" if run.config.seed is None else run.config.seed
            for stats in run.history:
                writer.writerow(
                    {
                        "run_index": idx,
                        "seed": seed_val,
                        "generation": stats.generation,
                        "best_f": stats.best_fitness_original,
                        "mean_f": stats.mean_fitness_original,
                        "worst_f": stats.worst_fitness_original,
                        "best_so_far_f": stats.best_so_far_original,
                        "error_to_optimum": stats.error_to_optimum,
                    }
                )

    return target


def export_config_json(
    data: GAConfig | GAResult | MultiRunSummary,
    file_path: str | Path,
) -> Path:
    """Export GA configuration and optional run/multi-run results to JSON."""
    target = Path(file_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(data, GAConfig):
        payload: dict[str, Any] = {"config": data.to_dict()}
    elif isinstance(data, GAResult):
        payload = {
            "config": data.config.to_dict(),
            "result": {
                "best_bitstring": data.best_bitstring,
                "best_variables": data.best_variables.tolist(),
                "best_value": data.best_value,
                "error_to_optimum": data.error_to_optimum,
                "best_generation": data.best_generation,
                "generations_executed": data.generations_executed,
                "elapsed_seconds": data.elapsed_seconds,
                "stop_reason": data.stop_reason,
            },
        }
    else:
        best = data.best_overall_run
        payload = {
            "config": data.base_config.to_dict(),
            "summary": {
                "n_runs_requested": data.n_runs_requested,
                "n_runs_completed": len(data.runs),
                "stopped_early": data.stopped_early,
                "mean_final_value": data.mean_final_value,
                "std_final_value": data.std_final_value,
                "mean_error_to_optimum": data.mean_error_to_optimum,
                "total_elapsed_seconds": data.total_elapsed_seconds,
                "best_overall": {
                    "seed": best.config.seed,
                    "best_bitstring": best.best_bitstring,
                    "best_variables": best.best_variables.tolist(),
                    "best_value": best.best_value,
                    "error_to_optimum": best.error_to_optimum,
                    "best_generation": best.best_generation,
                    "stop_reason": best.stop_reason,
                },
            },
        }

    with target.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    return target


def export_figure_png(
    figure: Any,
    file_path: str | Path,
    dpi: int = 150,
) -> Path:
    """Save a Matplotlib figure to a PNG image file."""
    target = Path(file_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=dpi, bbox_inches="tight")
    return target


class GAController(QObject):
    """Application controller managing GAWorker lifecycle, validation, and exports."""

    generation_updated = Signal(int, int, object)
    run_finished = Signal(int, int, object)
    experiment_finished = Signal(object)
    error_occurred = Signal(str)
    running_changed = Signal(bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._worker: GAWorker | None = None
        self._last_summary: MultiRunSummary | None = None

    @property
    def is_running(self) -> bool:
        """Return True while a GAWorker thread is actively running."""
        return self._worker is not None and self._worker.isRunning()

    @property
    def last_summary(self) -> MultiRunSummary | None:
        """Return the most recent completed MultiRunSummary, if any."""
        return self._last_summary

    def build_config(self, **params: Any) -> GAConfig:
        """Construct and validate a GAConfig from UI parameters."""
        config = GAConfig(**params)
        config.validate()
        return config

    def start_run(self, config: GAConfig, n_runs: int = 1) -> bool:
        """Validate parameters and launch GA execution in a background QThread."""
        if self.is_running:
            self.error_occurred.emit("Ya hay una ejecución en curso.")
            return False

        try:
            if n_runs < 1:
                raise ValueError(f"El número de corridas debe ser >= 1, se recibió {n_runs}.")
            validated = copy.deepcopy(config)
            validated.validate()
        except Exception as exc:
            self.error_occurred.emit(str(exc))
            return False

        worker = GAWorker(validated, n_runs=n_runs, parent=self)
        worker.generation_updated.connect(self.generation_updated)
        worker.run_finished.connect(self.run_finished)
        worker.experiment_finished.connect(self._handle_experiment_finished)
        worker.error_occurred.connect(self.error_occurred)
        worker.finished.connect(self._handle_worker_finished)

        self._worker = worker
        self.running_changed.emit(True)
        worker.start()
        return True

    def stop_run(self) -> None:
        """Request safe interruption of the active GAWorker."""
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()

    def _handle_experiment_finished(self, summary: MultiRunSummary) -> None:
        self._last_summary = summary
        self.experiment_finished.emit(summary)

    def _handle_worker_finished(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.deleteLater()
        self.running_changed.emit(False)

    def export_csv(self, file_path: str | Path) -> Path:
        """Export the last run summary history to CSV."""
        if self._last_summary is None:
            raise RuntimeError("No hay resultados disponibles para exportar a CSV.")
        return export_history_csv(self._last_summary, file_path)

    def export_json(self, file_path: str | Path) -> Path:
        """Export the last run summary and configuration to JSON."""
        if self._last_summary is None:
            raise RuntimeError("No hay resultados disponibles para exportar a JSON.")
        return export_config_json(self._last_summary, file_path)

    def export_png(self, figure: Any, file_path: str | Path, dpi: int = 150) -> Path:
        """Export a Matplotlib figure to PNG."""
        return export_figure_png(figure, file_path, dpi=dpi)
