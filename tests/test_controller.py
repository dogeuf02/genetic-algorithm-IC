"""Tests for Phase 4 Qt controller, QThread worker, safe stop, and exports."""

from __future__ import annotations

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from matplotlib.figure import Figure
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from controller import (
    GAController,
    MultiRunSummary,
    export_config_json,
    export_figure_png,
    export_history_csv,
)
from ga import GAConfig


def _get_or_create_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class TestGAController(unittest.TestCase):
    """Verify concurrent QThread execution, stop flag, multi-run stats, and exports."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _get_or_create_qapp()

    def test_multirun_consecutive_seeds_and_exports(self) -> None:
        controller = GAController()
        gen_events: list[tuple[int, int, int]] = []
        run_results = []
        summaries: list[MultiRunSummary] = []
        running_states: list[bool] = []
        errors: list[str] = []

        loop = QEventLoop()
        QTimer.singleShot(10000, loop.quit)

        controller.generation_updated.connect(
            lambda r, total, stats: gen_events.append((r, total, stats.generation))
        )
        controller.run_finished.connect(
            lambda r, total, res: run_results.append((r, total, res))
        )
        controller.experiment_finished.connect(lambda summary: summaries.append(summary))
        controller.error_occurred.connect(lambda msg: errors.append(msg))
        controller.running_changed.connect(
            lambda active: (running_states.append(active), None if active else loop.quit())
        )

        cfg = GAConfig(
            function_name="himmelblau",
            population_size=20,
            max_generations=10,
            seed=10,
        )
        started = controller.start_run(cfg, n_runs=3)
        self.assertTrue(started)
        loop.exec()

        self.assertEqual(errors, [])
        self.assertEqual(running_states, [True, False])
        self.assertEqual(len(run_results), 3)
        self.assertEqual([res.config.seed for _, _, res in run_results], [10, 11, 12])
        self.assertEqual(len(summaries), 1)

        summary = summaries[0]
        self.assertFalse(summary.stopped_early)
        self.assertEqual(len(summary.runs), 3)
        expected_vals = np.array([r.best_value for r in summary.runs], dtype=np.float64)
        self.assertAlmostEqual(summary.mean_final_value, float(np.mean(expected_vals)))
        self.assertAlmostEqual(
            summary.std_final_value, float(np.std(expected_vals, ddof=1))
        )
        self.assertGreater(len(gen_events), 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            csv_path = controller.export_csv(tmp / "history.csv")
            json_path = controller.export_json(tmp / "summary.json")

            fig = Figure()
            ax = fig.add_subplot(111)
            ax.plot([0, 1], [1, 0])
            png_path = controller.export_png(fig, tmp / "plot.png")

            self.assertTrue(csv_path.exists())
            self.assertTrue(json_path.exists())
            self.assertTrue(png_path.exists())
            self.assertGreater(png_path.stat().st_size, 0)

            with csv_path.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            # 3 runs * (gen 0..10 = 11 rows each) = 33 rows
            self.assertEqual(len(rows), 33)

            with json_path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
            self.assertEqual(payload["summary"]["n_runs_completed"], 3)
            self.assertEqual(payload["config"]["function_name"], "himmelblau")

    def test_stop_run_interrupts_safely(self) -> None:
        controller = GAController()
        summaries: list[MultiRunSummary] = []
        loop = QEventLoop()
        QTimer.singleShot(10000, loop.quit)

        def on_gen(run_idx: int, total_runs: int, stats: object) -> None:
            if getattr(stats, "generation", 0) >= 3:
                controller.stop_run()

        controller.generation_updated.connect(on_gen)
        controller.experiment_finished.connect(lambda s: summaries.append(s))
        controller.running_changed.connect(
            lambda active: None if active else loop.quit()
        )

        cfg = GAConfig(
            function_name="rastrigin",
            n_vars=10,
            population_size=40,
            max_generations=500,
            seed=1,
        )
        self.assertTrue(controller.start_run(cfg, n_runs=2))
        loop.exec()

        self.assertEqual(len(summaries), 1)
        self.assertTrue(summaries[0].stopped_early)
        self.assertEqual(summaries[0].runs[0].stop_reason, "stopped_by_user")
        self.assertLess(summaries[0].runs[0].generations_executed, 500)

    def test_invalid_n_runs_emits_error_without_crash(self) -> None:
        controller = GAController()
        errors: list[str] = []
        controller.error_occurred.connect(lambda msg: errors.append(msg))

        started = controller.start_run(GAConfig(), n_runs=0)
        self.assertFalse(started)
        self.assertEqual(len(errors), 1)

    def test_standalone_export_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = GAConfig(function_name="peaks", seed=3)
            json_path = export_config_json(cfg, tmp / "cfg.json")
            self.assertTrue(json_path.exists())

            fig = Figure()
            png_path = export_figure_png(fig, tmp / "fig.png")
            self.assertTrue(png_path.exists())

            # Ensure export_history_csv handles single GAResult via controller run
            controller = GAController()
            loop = QEventLoop()
            QTimer.singleShot(10000, loop.quit)
            controller.running_changed.connect(
                lambda active: None if active else loop.quit()
            )
            controller.start_run(GAConfig(function_name="peaks", max_generations=5, seed=1), n_runs=1)
            loop.exec()
            self.assertIsNotNone(controller.last_summary)
            single_csv = export_history_csv(controller.last_summary.runs[0], tmp / "single.csv")
            self.assertTrue(single_csv.exists())


if __name__ == "__main__":
    unittest.main()
