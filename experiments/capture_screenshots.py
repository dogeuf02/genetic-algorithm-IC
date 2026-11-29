"""Capture real PySide6 MainWindow screenshots and gather figures for the IEEE report."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gui import MainWindow

RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
FIGURES_DIR = PROJECT_ROOT / "informe" / "figures"


def _run_window_scenario(
    win: MainWindow,
    function_key: str,
    n_vars: int = 2,
    seed: int = 1,
) -> None:
    win.function_combo.setCurrentIndex(win.function_combo.findData(function_key))
    if win.n_vars_spin.isEnabled():
        win.n_vars_spin.setValue(n_vars)
    win.pop_size_spin.setValue(50)
    win.max_gen_spin.setValue(200)
    win.bits_spin.setValue(16)
    win.pc_spin.setValue(0.8)
    win.elitism_spin.setValue(1)
    win.n_runs_spin.setValue(1)
    win.seed_spin.setValue(seed)

    loop = QEventLoop()
    QTimer.singleShot(30000, loop.quit)
    win.controller.running_changed.connect(
        lambda active: None if active else loop.quit()
    )
    win.start_btn.click()
    loop.exec()
    QApplication.processEvents()


def _configure_offscreen_font(app: QApplication) -> None:
    """Load a crisp TrueType UI font when running with the offscreen Qt plugin."""
    font_candidates = [
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path(sys.prefix)
        / "Lib"
        / "site-packages"
        / "matplotlib"
        / "mpl-data"
        / "fonts"
        / "ttf"
        / "DejaVuSans.ttf",
    ]
    for font_path in font_candidates:
        if font_path.exists():
            font_id = QFontDatabase.addApplicationFont(str(font_path))
            families = QFontDatabase.applicationFontFamilies(font_id)
            if families:
                app.setFont(QFont(families[0], 9))
                return


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    _configure_offscreen_font(app)

    # Copy high-resolution convergence figures from Phase 6
    for fname in (
        "E1_rastrigin_convergence.png",
        "E2_himmelblau_convergence.png",
        "E3_peaks_convergence.png",
    ):
        src = RESULTS_DIR / fname
        if src.exists():
            shutil.copy2(src, FIGURES_DIR / fname)

    win = MainWindow()
    win.resize(1380, 840)
    win.show()
    QApplication.processEvents()

    # 1. Himmelblau full GUI screenshot (combined view) + contour canvas
    win.plot_tabs.setCurrentIndex(0)
    _run_window_scenario(win, "himmelblau", n_vars=2, seed=1)
    win.convergence_canvas_side.draw()
    win.contour_canvas_side.draw()
    QApplication.processEvents()
    win.grab().save(str(FIGURES_DIR / "gui_himmelblau_full.png"))

    win.plot_tabs.setCurrentIndex(2)
    win.contour_canvas.draw()
    QApplication.processEvents()
    win.contour_canvas.fig.savefig(
        FIGURES_DIR / "gui_himmelblau_contour.png", dpi=220, bbox_inches="tight"
    )

    # 2. Peaks contour canvas after full run
    win.plot_tabs.setCurrentIndex(2)
    _run_window_scenario(win, "peaks", n_vars=2, seed=1)
    win.contour_canvas.draw()
    QApplication.processEvents()
    win.contour_canvas.fig.savefig(
        FIGURES_DIR / "gui_peaks_contour.png", dpi=220, bbox_inches="tight"
    )

    # 3. Rastrigin (n=2) contour canvas after full run
    win.plot_tabs.setCurrentIndex(2)
    _run_window_scenario(win, "rastrigin", n_vars=2, seed=1)
    win.contour_canvas.draw()
    QApplication.processEvents()
    win.contour_canvas.fig.savefig(
        FIGURES_DIR / "gui_rastrigin_2d_contour.png", dpi=220, bbox_inches="tight"
    )

    win.close()
    print("Generated figures in:", FIGURES_DIR)
    for p in sorted(FIGURES_DIR.glob("*.png")):
        print(" -", p.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
