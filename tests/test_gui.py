"""GUI smoke and interaction tests for Phase 5 (MainWindow and Matplotlib canvases)."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from gui import MainWindow


def _get_or_create_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class TestMainWindow(unittest.TestCase):
    """Verify MainWindow defaults, dynamic operator controls, tooltips, and live run."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _get_or_create_qapp()

    def test_defaults_dynamic_controls_and_tooltips(self) -> None:
        win = MainWindow()
        try:
            # Verify default values from guide table 6.2
            self.assertEqual(win.pop_size_spin.value(), 50)
            self.assertEqual(win.max_gen_spin.value(), 200)
            self.assertEqual(win.bits_spin.value(), 16)
            self.assertAlmostEqual(win.pc_spin.value(), 0.8)
            self.assertEqual(win.elitism_spin.value(), 1)
            self.assertEqual(win.tournament_k_spin.value(), 3)
            self.assertAlmostEqual(win.ranking_s_spin.value(), 1.5)
            self.assertIn("ℓ = 32 bits", win.encoding_info_label.text())

            # Tooltips present on key parameter controls
            for widget in (
                win.function_combo,
                win.n_vars_spin,
                win.bits_spin,
                win.precision_spin,
                win.pop_size_spin,
                win.max_gen_spin,
                win.pc_spin,
                win.elitism_spin,
                win.seed_spin,
                win.selection_combo,
                win.crossover_combo,
                win.mutation_combo,
            ):
                self.assertTrue(bool(widget.toolTip()))

            # Dynamic selection operator parameter visibility
            win.selection_combo.setCurrentIndex(win.selection_combo.findData("roulette"))
            self.assertFalse(win.tournament_k_spin.isVisibleTo(win))
            self.assertFalse(win.ranking_s_spin.isVisibleTo(win))

            win.selection_combo.setCurrentIndex(win.selection_combo.findData("tournament"))
            self.assertTrue(win.tournament_k_spin.isVisibleTo(win))
            self.assertFalse(win.ranking_s_spin.isVisibleTo(win))

            win.selection_combo.setCurrentIndex(win.selection_combo.findData("ranking"))
            self.assertFalse(win.tournament_k_spin.isVisibleTo(win))
            self.assertTrue(win.ranking_s_spin.isVisibleTo(win))

            # Dynamic crossover operator parameter visibility
            win.crossover_combo.setCurrentIndex(win.crossover_combo.findData("uniform"))
            self.assertTrue(win.uniform_p0_spin.isVisibleTo(win))
            win.crossover_combo.setCurrentIndex(win.crossover_combo.findData("two_point"))
            self.assertFalse(win.uniform_p0_spin.isVisibleTo(win))

            # Dynamic mutation operator parameter visibility
            win.mutation_combo.setCurrentIndex(win.mutation_combo.findData("bit_flip"))
            self.assertTrue(win.pm_bit_container.isVisibleTo(win))
            self.assertFalse(win.pm_ind_spin.isVisibleTo(win))
            win.mutation_combo.setCurrentIndex(win.mutation_combo.findData("inversion"))
            self.assertFalse(win.pm_bit_container.isVisibleTo(win))
            self.assertTrue(win.pm_ind_spin.isVisibleTo(win))

            # Problem metadata updates for Peaks and Rastrigin (n=10)
            win.function_combo.setCurrentIndex(win.function_combo.findData("peaks"))
            self.assertEqual(win.problem_type_label.text(), "Maximizar")
            self.assertFalse(win.n_vars_spin.isEnabled())

            win.function_combo.setCurrentIndex(win.function_combo.findData("rastrigin"))
            self.assertEqual(win.problem_type_label.text(), "Minimizar")
            self.assertTrue(win.n_vars_spin.isEnabled())
            win.n_vars_spin.setValue(10)
            self.assertIn("ℓ = 160 bits", win.encoding_info_label.text())

            # Precision-based L calculation
            win.mode_precision_radio.setChecked(True)
            win.precision_spin.setValue(0.01)
            self.assertEqual(win.bits_spin.value(), 11)
            self.assertIn("ℓ = 110 bits", win.encoding_info_label.text())
        finally:
            win.close()

    def test_gui_end_to_end_short_run(self) -> None:
        win = MainWindow()
        try:
            win.function_combo.setCurrentIndex(win.function_combo.findData("himmelblau"))
            win.pop_size_spin.setValue(20)
            win.max_gen_spin.setValue(8)
            win.n_runs_spin.setValue(2)
            win.seed_spin.setValue(1)

            loop = QEventLoop()
            QTimer.singleShot(10000, loop.quit)
            win.controller.running_changed.connect(
                lambda active: None if active else loop.quit()
            )

            win.start_btn.click()
            loop.exec()

            self.assertEqual(win.progress_bar.value(), 100)
            self.assertNotEqual(win.best_value_label.text(), "-")
            self.assertIn("Media =", win.multirun_stats_label.text())
            self.assertTrue(bool(win.best_bits_edit.toPlainText()))
            self.assertTrue(win.export_csv_btn.isEnabled())
            self.assertTrue(win.export_json_btn.isEnabled())
        finally:
            win.close()


if __name__ == "__main__":
    unittest.main()
