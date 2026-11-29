"""Embedded Matplotlib canvases for real-time GA convergence and 2D contour plots."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from PySide6.QtWidgets import QSizePolicy, QWidget

from functions.benchmarks import BenchmarkFunction


class ConvergencePlotCanvas(FigureCanvasQTAgg):
    """Real-time convergence curve (best, mean, worst f and known optimum)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        self.fig = Figure(figsize=(6.0, 4.0), dpi=100)
        super().__init__(self.fig)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.ax = self.fig.add_subplot(111)
        self._generations: list[int] = []
        self._best_vals: list[float] = []
        self._mean_vals: list[float] = []
        self._worst_vals: list[float] = []
        self._known_optimum: float | None = None

        (self._best_line,) = self.ax.plot(
            [], [], color="#1f77b4", linewidth=2.0, label="Mejor f"
        )
        (self._mean_line,) = self.ax.plot(
            [], [], color="#ff7f0e", linewidth=1.6, label="Media f"
        )
        (self._worst_line,) = self.ax.plot(
            [], [], color="#d62728", linewidth=1.2, alpha=0.8, label="Peor f"
        )
        self._opt_line = self.ax.axhline(
            0.0,
            color="#2ca02c",
            linestyle="--",
            linewidth=1.4,
            label="Óptimo conocido",
            visible=False,
        )

        self._configure_axes("Curva de convergencia")
        self.fig.tight_layout()

    def _configure_axes(self, title: str) -> None:
        self.ax.set_title(title, fontsize=11, fontweight="bold")
        self.ax.set_xlabel("Generación")
        self.ax.set_ylabel("f(x) (escala original)")
        self.ax.grid(True, linestyle=":", alpha=0.55)
        self.ax.legend(loc="best", fontsize=8)

    def reset(self, benchmark: BenchmarkFunction, run_label: str = "") -> None:
        """Clear curves and set known optimum line for a new run."""
        self._generations.clear()
        self._best_vals.clear()
        self._mean_vals.clear()
        self._worst_vals.clear()
        self._known_optimum = benchmark.known_optimum_value

        self._best_line.set_data([], [])
        self._mean_line.set_data([], [])
        self._worst_line.set_data([], [])

        self._opt_line.set_ydata([self._known_optimum, self._known_optimum])
        self._opt_line.set_label(f"Óptimo conocido ({self._known_optimum:.4g})")
        self._opt_line.set_visible(True)

        title = f"Convergencia — {benchmark.name}"
        if run_label:
            title = f"{title} ({run_label})"
        self._configure_axes(title)
        self.ax.relim()
        self.ax.autoscale_view()
        self.draw_idle()

    def append_generation(
        self,
        generation: int,
        best_val: float,
        mean_val: float,
        worst_val: float,
    ) -> None:
        """Append one generation point and refresh the plot."""
        self._generations.append(generation)
        self._best_vals.append(best_val)
        self._mean_vals.append(mean_val)
        self._worst_vals.append(worst_val)

        self._best_line.set_data(self._generations, self._best_vals)
        self._mean_line.set_data(self._generations, self._mean_vals)
        self._worst_line.set_data(self._generations, self._worst_vals)

        self.ax.relim()
        self.ax.autoscale_view()
        self.draw_idle()


class ContourPlotCanvas(FigureCanvasQTAgg):
    """2D contour plot displaying the decoded population and highlighted best individual."""

    def __init__(self, parent: QWidget | None = None) -> None:
        self.fig = Figure(figsize=(6.0, 4.5), dpi=100)
        super().__init__(self.fig)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.ax = self.fig.add_subplot(111)
        self._colorbar = None
        self._pop_scatter: PathCollection | None = None
        self._best_scatter: PathCollection | None = None
        self._active_2d = False
        self._cached_key: tuple[str, int] | None = None

    def prepare_background(self, benchmark: BenchmarkFunction, n_vars: int) -> None:
        """Render the 2D contour background if n_vars == 2, or an informative placeholder."""
        if self._cached_key == (benchmark.key, n_vars) and self._pop_scatter is not None:
            self.clear_population()
            return

        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        self._colorbar = None
        self._pop_scatter = None
        self._best_scatter = None
        self._cached_key = (benchmark.key, n_vars)

        if n_vars != 2:
            self._active_2d = False
            self.ax.text(
                0.5,
                0.5,
                f"Curvas de nivel disponibles solo para n = 2 variables.\n"
                f"Configuración actual: {benchmark.name} con n = {n_vars}.",
                ha="center",
                va="center",
                fontsize=10,
                color="#555555",
                transform=self.ax.transAxes,
            )
            self.ax.set_title("Curvas de nivel y población", fontsize=11, fontweight="bold")
            self.ax.set_xticks([])
            self.ax.set_yticks([])
            self.fig.tight_layout()
            self.draw_idle()
            return

        self._active_2d = True
        low, high = benchmark.bounds
        grid_1d = np.linspace(low, high, 140)
        xx, yy = np.meshgrid(grid_1d, grid_1d)
        grid_points = np.stack((xx, yy), axis=-1)
        zz = np.asarray(benchmark.evaluate(grid_points), dtype=np.float64)

        filled = self.ax.contourf(xx, yy, zz, levels=28, cmap="viridis", alpha=0.88)
        self.ax.contour(xx, yy, zz, levels=16, colors="white", linewidths=0.45, alpha=0.45)
        self._colorbar = self.fig.colorbar(filled, ax=self.ax, pad=0.02)
        self._colorbar.set_label("f(x₁, x₂)")

        opt_coords = benchmark.get_optima_for_dim(2)
        opt_arr = np.asarray(opt_coords, dtype=np.float64)
        self.ax.scatter(
            opt_arr[:, 0],
            opt_arr[:, 1],
            marker="*",
            s=140,
            c="#00e676",
            edgecolors="black",
            linewidths=0.7,
            zorder=4,
            label="Óptimo conocido",
        )

        empty_xy = np.empty((0, 2), dtype=np.float64)
        self._pop_scatter = self.ax.scatter(
            empty_xy[:, 0],
            empty_xy[:, 1],
            s=28,
            c="#ffffff",
            edgecolors="#111111",
            linewidths=0.6,
            alpha=0.85,
            zorder=5,
            label="Población",
        )
        self._best_scatter = self.ax.scatter(
            empty_xy[:, 0],
            empty_xy[:, 1],
            s=110,
            c="#ff1744",
            edgecolors="white",
            linewidths=1.0,
            marker="D",
            zorder=6,
            label="Mejor individuo",
        )

        self.ax.set_xlim(low, high)
        self.ax.set_ylim(low, high)
        self.ax.set_xlabel("x₁")
        self.ax.set_ylabel("x₂")
        self.ax.set_title(
            f"Curvas de nivel — {benchmark.name}", fontsize=11, fontweight="bold"
        )
        self.ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
        self.fig.tight_layout()
        self.draw_idle()

    def clear_population(self) -> None:
        """Clear population scatter points while preserving cached contour background."""
        if not self._active_2d or self._pop_scatter is None or self._best_scatter is None:
            return
        empty_xy = np.empty((0, 2), dtype=np.float64)
        self._pop_scatter.set_offsets(empty_xy)
        self._best_scatter.set_offsets(empty_xy)
        self.draw_idle()

    def update_population(
        self,
        population_decoded: np.ndarray,
        best_individual: np.ndarray,
    ) -> None:
        """Update scatter coordinates for all individuals and highlight the best one."""
        if not self._active_2d or self._pop_scatter is None or self._best_scatter is None:
            return
        if population_decoded.ndim != 2 or population_decoded.shape[1] != 2:
            return

        self._pop_scatter.set_offsets(population_decoded)
        self._best_scatter.set_offsets(np.asarray(best_individual, dtype=np.float64).reshape(1, 2))
        self.draw_idle()
