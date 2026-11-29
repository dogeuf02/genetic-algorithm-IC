"""Main PySide6 desktop window for the parametrizable Genetic Algorithm."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from controller.ga_controller import GAController, MultiRunSummary
from functions.benchmarks import BENCHMARK_FUNCTIONS, get_benchmark
from ga.config import GAConfig
from ga.crossover import CROSSOVER_OPERATORS
from ga.encoding import compute_bits_from_precision, compute_resolution
from ga.engine import GAResult, GenerationStats
from ga.mutation import MUTATION_OPERATORS
from ga.selection import SELECTION_OPERATORS
from gui.plots import ContourPlotCanvas, ConvergencePlotCanvas


class MainWindow(QMainWindow):
    """Desktop GUI organizing GA parameters, live plots, and results."""

    def __init__(self, controller: GAController | None = None) -> None:
        super().__init__()
        self.controller = controller or GAController(self)

        self.setWindowTitle("Algoritmo Genético Binario Parametrizable — ICA")
        self.resize(1380, 860)

        self._build_ui()
        self._connect_signals()
        self._sync_problem_metadata()
        self._sync_encoding_mode()
        self._sync_operator_params()
        self._sync_stopping_inputs()
        self._refresh_contour_preview()

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(8, 8, 8, 8)

        splitter = QSplitter(Qt.Orientation.Horizontal, central)
        root_layout.addWidget(splitter)

        # Left side: scrollable parameter configuration panels
        scroll = QScrollArea(splitter)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(410)
        scroll.setMaximumWidth(520)

        controls_container = QWidget()
        controls_layout = QVBoxLayout(controls_container)
        controls_layout.setSpacing(10)

        controls_layout.addWidget(self._create_problem_group())
        controls_layout.addWidget(self._create_encoding_group())
        controls_layout.addWidget(self._create_operators_group())
        controls_layout.addWidget(self._create_general_params_group())
        controls_layout.addWidget(self._create_stopping_group())
        controls_layout.addWidget(self._create_execution_group())
        controls_layout.addStretch(1)

        scroll.setWidget(controls_container)

        # Right side: plots + results summary
        right_panel = QWidget(splitter)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(8)

        self.plot_tabs = QTabWidget(right_panel)
        self.convergence_canvas = ConvergencePlotCanvas(self.plot_tabs)
        self.contour_canvas = ContourPlotCanvas(self.plot_tabs)

        # Also provide a side-by-side combined tab so both charts are visible simultaneously
        both_tab = QWidget()
        both_layout = QHBoxLayout(both_tab)
        both_layout.setContentsMargins(4, 4, 4, 4)
        self.convergence_canvas_side = ConvergencePlotCanvas(both_tab)
        self.contour_canvas_side = ContourPlotCanvas(both_tab)
        both_layout.addWidget(self.convergence_canvas_side, stretch=1)
        both_layout.addWidget(self.contour_canvas_side, stretch=1)

        self.plot_tabs.addTab(both_tab, "Vista combinada")
        self.plot_tabs.addTab(self.convergence_canvas, "Convergencia")
        self.plot_tabs.addTab(self.contour_canvas, "Curvas de nivel (2D)")
        right_layout.addWidget(self.plot_tabs, stretch=3)

        right_layout.addWidget(self._create_results_group(), stretch=1)

        splitter.addWidget(scroll)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        self.statusBar().showMessage("Listo. Configure los parámetros y pulse Iniciar.")

    def _create_problem_group(self) -> QGroupBox:
        group = QGroupBox("1. Problema")
        form = QFormLayout(group)

        self.function_combo = QComboBox()
        for key, spec in BENCHMARK_FUNCTIONS.items():
            self.function_combo.addItem(spec.name, userData=key)
        self.function_combo.setToolTip(
            "Función objetivo a optimizar. Al elegirla se cargan su tipo, dominio y óptimo conocido."
        )

        self.n_vars_spin = QSpinBox()
        self.n_vars_spin.setRange(1, 100)
        self.n_vars_spin.setValue(2)
        self.n_vars_spin.setToolTip(
            "Número de variables n del problema (configurable en Rastrigin; fijo en 2 para Himmelblau y Peaks)."
        )

        self.problem_type_label = QLabel("-")
        self.problem_type_label.setToolTip("Sentido de optimización cargado automáticamente.")
        self.bounds_label = QLabel("-")
        self.bounds_label.setToolTip("Intervalo [a, b] de cada variable.")
        self.optimum_label = QLabel("-")
        self.optimum_label.setWordWrap(True)
        self.optimum_label.setToolTip("Valor y coordenadas del óptimo conocido para calcular el error.")

        form.addRow("Función objetivo:", self.function_combo)
        form.addRow("Tipo de problema:", self.problem_type_label)
        form.addRow("Variables (n):", self.n_vars_spin)
        form.addRow("Dominio [a, b]:", self.bounds_label)
        form.addRow("Óptimo conocido:", self.optimum_label)
        return group

    def _create_encoding_group(self) -> QGroupBox:
        group = QGroupBox("2. Codificación binaria")
        form = QFormLayout(group)

        mode_row = QHBoxLayout()
        self.mode_bits_radio = QRadioButton("Fijar bits (L)")
        self.mode_precision_radio = QRadioButton("Calcular desde precisión (ε)")
        self.mode_bits_radio.setChecked(True)
        self.mode_bits_radio.setToolTip("Define directamente cuántos bits usa cada variable.")
        self.mode_precision_radio.setToolTip(
            "Calcula L automáticamente con L = ceil(log2((b - a) / ε + 1))."
        )
        mode_row.addWidget(self.mode_bits_radio)
        mode_row.addWidget(self.mode_precision_radio)
        form.addRow("Modo:", mode_row)

        self.bits_spin = QSpinBox()
        self.bits_spin.setRange(1, 52)
        self.bits_spin.setValue(16)
        self.bits_spin.setToolTip(
            "Bits por variable L (sugerido: 16). Más bits dan mayor resolución pero alargan el cromosoma."
        )

        self.precision_spin = QDoubleSpinBox()
        self.precision_spin.setDecimals(6)
        self.precision_spin.setRange(1e-6, 10.0)
        self.precision_spin.setSingleStep(0.001)
        self.precision_spin.setValue(0.001)
        self.precision_spin.setToolTip(
            "Precisión deseada ε entre dos valores consecutivos representables."
        )

        self.encoding_info_label = QLabel("-")
        self.encoding_info_label.setWordWrap(True)
        self.encoding_info_label.setToolTip(
            "Longitud total del cromosoma ℓ = n·L y resolución resultante."
        )

        form.addRow("Bits por variable (L):", self.bits_spin)
        form.addRow("Precisión deseada (ε):", self.precision_spin)
        form.addRow("Resumen:", self.encoding_info_label)
        return group

    def _create_operators_group(self) -> QGroupBox:
        group = QGroupBox("3. Operadores genéticos")
        form = QFormLayout(group)

        self.selection_combo = QComboBox()
        for key, spec in SELECTION_OPERATORS.items():
            self.selection_combo.addItem(spec.name, userData=key)
        self.selection_combo.setCurrentIndex(
            max(0, self.selection_combo.findData("tournament"))
        )
        self.selection_combo.setToolTip(
            "Operador de selección: Ruleta (proporcional), Torneo (k individuos) o Ranking lineal."
        )

        self.tournament_k_label = QLabel("Tamaño de torneo (k):")
        self.tournament_k_spin = QSpinBox()
        self.tournament_k_spin.setRange(2, 10)
        self.tournament_k_spin.setValue(3)
        self.tournament_k_spin.setToolTip(
            "Individuos por torneo (2 a 10, defecto 3). Valores altos aumentan la presión selectiva."
        )

        self.ranking_s_label = QLabel("Presión selectiva (s):")
        self.ranking_s_spin = QDoubleSpinBox()
        self.ranking_s_spin.setDecimals(2)
        self.ranking_s_spin.setRange(1.0, 2.0)
        self.ranking_s_spin.setSingleStep(0.1)
        self.ranking_s_spin.setValue(1.5)
        self.ranking_s_spin.setToolTip(
            "Presión selectiva del ranking lineal (1.0 sin presión a 2.0 máxima, defecto 1.5)."
        )

        self.crossover_combo = QComboBox()
        for key, spec in CROSSOVER_OPERATORS.items():
            self.crossover_combo.addItem(spec.name, userData=key)
        self.crossover_combo.setCurrentIndex(
            max(0, self.crossover_combo.findData("two_point"))
        )
        self.crossover_combo.setToolTip(
            "Operador de cruce sobre bits completos: 1 punto, 2 puntos o Uniforme."
        )

        self.uniform_p0_label = QLabel("Prob. intercambio (p₀):")
        self.uniform_p0_spin = QDoubleSpinBox()
        self.uniform_p0_spin.setDecimals(2)
        self.uniform_p0_spin.setRange(0.1, 0.9)
        self.uniform_p0_spin.setSingleStep(0.05)
        self.uniform_p0_spin.setValue(0.5)
        self.uniform_p0_spin.setToolTip(
            "Probabilidad de máscara p₀ en cruce uniforme (0.1 a 0.9, defecto 0.5)."
        )

        self.mutation_combo = QComboBox()
        for key, spec in MUTATION_OPERATORS.items():
            self.mutation_combo.addItem(spec.name, userData=key)
        self.mutation_combo.setCurrentIndex(
            max(0, self.mutation_combo.findData("bit_flip"))
        )
        self.mutation_combo.setToolTip(
            "Operador de mutación sobre bits: Bit-flip por bit, Mutación de 1 bit o Inversión de segmento."
        )

        self.pm_bit_label = QLabel("Prob. mutación por bit (Pm):")
        pm_container = QWidget()
        pm_layout = QHBoxLayout(pm_container)
        pm_layout.setContentsMargins(0, 0, 0, 0)
        self.pm_auto_check = QCheckBox("Auto (1/ℓ)")
        self.pm_auto_check.setChecked(True)
        self.pm_auto_check.setToolTip(
            "Usa automáticamente el valor de referencia Pm = 1/ℓ (un bit mutado en promedio)."
        )
        self.pm_bit_spin = QDoubleSpinBox()
        self.pm_bit_spin.setDecimals(5)
        self.pm_bit_spin.setRange(-1.0, 2.0)
        self.pm_bit_spin.setSingleStep(0.005)
        self.pm_bit_spin.setValue(1.0 / 32.0)
        self.pm_bit_spin.setToolTip(
            "Probabilidad Pm de invertir cada bit en bit-flip (rango válido [0, 1])."
        )
        pm_layout.addWidget(self.pm_auto_check)
        pm_layout.addWidget(self.pm_bit_spin, stretch=1)
        self.pm_bit_container = pm_container

        self.pm_ind_label = QLabel("Prob. mutación por individuo (Pmᵢ):")
        self.pm_ind_spin = QDoubleSpinBox()
        self.pm_ind_spin.setDecimals(3)
        self.pm_ind_spin.setRange(-1.0, 2.0)
        self.pm_ind_spin.setSingleStep(0.05)
        self.pm_ind_spin.setValue(0.2)
        self.pm_ind_spin.setToolTip(
            "Probabilidad por individuo Pmᵢ en mutación de 1 bit o inversión (rango [0, 1], defecto 0.2)."
        )

        form.addRow("Selección:", self.selection_combo)
        form.addRow(self.tournament_k_label, self.tournament_k_spin)
        form.addRow(self.ranking_s_label, self.ranking_s_spin)
        form.addRow("Cruce:", self.crossover_combo)
        form.addRow(self.uniform_p0_label, self.uniform_p0_spin)
        form.addRow("Mutación:", self.mutation_combo)
        form.addRow(self.pm_bit_label, self.pm_bit_container)
        form.addRow(self.pm_ind_label, self.pm_ind_spin)
        return group

    def _create_general_params_group(self) -> QGroupBox:
        group = QGroupBox("4. Parámetros generales")
        form = QFormLayout(group)

        self.pop_size_spin = QSpinBox()
        self.pop_size_spin.setRange(2, 5000)
        self.pop_size_spin.setValue(50)
        self.pop_size_spin.setToolTip(
            "Tamaño de población N (defecto 50). Más individuos mejoran la exploración pero aumentan el costo."
        )

        self.max_gen_spin = QSpinBox()
        self.max_gen_spin.setRange(1, 20000)
        self.max_gen_spin.setValue(200)
        self.max_gen_spin.setToolTip(
            "Número máximo de generaciones T (defecto 200)."
        )

        self.pc_spin = QDoubleSpinBox()
        self.pc_spin.setDecimals(3)
        self.pc_spin.setRange(-1.0, 2.0)
        self.pc_spin.setSingleStep(0.05)
        self.pc_spin.setValue(0.8)
        self.pc_spin.setToolTip(
            "Probabilidad de cruce Pc (rango válido [0, 1], defecto 0.8)."
        )

        self.elitism_spin = QSpinBox()
        self.elitism_spin.setRange(0, 5000)
        self.elitism_spin.setValue(1)
        self.elitism_spin.setToolTip(
            "Número de élites e que pasan intactos a la siguiente generación (0 <= e < N, defecto 1)."
        )

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 99999999)
        self.seed_spin.setValue(1)
        self.seed_spin.setToolTip(
            "Semilla aleatoria inicial para garantizar reproducibilidad exacta."
        )

        form.addRow("Tamaño de población (N):", self.pop_size_spin)
        form.addRow("Generaciones máx. (T):", self.max_gen_spin)
        form.addRow("Probabilidad de cruce (Pc):", self.pc_spin)
        form.addRow("Número de élites (e):", self.elitism_spin)
        form.addRow("Semilla aleatoria:", self.seed_spin)
        return group

    def _create_stopping_group(self) -> QGroupBox:
        group = QGroupBox("5. Criterios de parada (combinables)")
        form = QFormLayout(group)

        self.stop_max_gen_check = QCheckBox("Máximo de generaciones (T)")
        self.stop_max_gen_check.setChecked(True)
        self.stop_max_gen_check.setToolTip(
            "Detiene el AG al alcanzar el número máximo de generaciones T."
        )

        self.stop_tol_check = QCheckBox("Tolerancia al óptimo |f(x*) - f*| < ε")
        self.stop_tol_check.setChecked(False)
        self.stop_tol_check.setToolTip(
            "Detiene el AG cuando el error absoluto respecto al óptimo conocido sea menor que ε."
        )

        self.tol_eps_spin = QDoubleSpinBox()
        self.tol_eps_spin.setDecimals(6)
        self.tol_eps_spin.setRange(1e-8, 100.0)
        self.tol_eps_spin.setSingleStep(1e-4)
        self.tol_eps_spin.setValue(1e-3)
        self.tol_eps_spin.setToolTip("Tolerancia ε de parada respecto al óptimo conocido.")

        self.stop_stag_check = QCheckBox("Estancamiento (G generaciones sin mejora)")
        self.stop_stag_check.setChecked(False)
        self.stop_stag_check.setToolTip(
            "Detiene el AG si la mejor aptitud no mejora durante G generaciones consecutivas."
        )

        self.stag_gen_spin = QSpinBox()
        self.stag_gen_spin.setRange(1, 10000)
        self.stag_gen_spin.setValue(30)
        self.stag_gen_spin.setToolTip("Número G de generaciones consecutivas sin mejora (ej. 30).")

        form.addRow(self.stop_max_gen_check)
        form.addRow(self.stop_tol_check, self.tol_eps_spin)
        form.addRow(self.stop_stag_check, self.stag_gen_spin)
        return group

    def _create_execution_group(self) -> QGroupBox:
        group = QGroupBox("6. Ejecución y exportación")
        layout = QVBoxLayout(group)

        runs_form = QFormLayout()
        self.n_runs_spin = QSpinBox()
        self.n_runs_spin.setRange(1, 100)
        self.n_runs_spin.setValue(1)
        self.n_runs_spin.setToolTip(
            "Número de corridas independientes con semillas consecutivas (seed, seed+1, ...)."
        )
        runs_form.addRow("Número de corridas:", self.n_runs_spin)
        layout.addLayout(runs_form)

        btn_row = QHBoxLayout()
        self.start_btn = QPushButton("Iniciar")
        self.start_btn.setToolTip("Valida la configuración e inicia la ejecución en segundo plano.")
        self.stop_btn = QPushButton("Detener")
        self.stop_btn.setEnabled(False)
        self.stop_btn.setToolTip("Detiene de forma segura la ejecución en curso.")
        btn_row.addWidget(self.start_btn)
        btn_row.addWidget(self.stop_btn)
        layout.addLayout(btn_row)

        self.progress_label = QLabel("Generación: 0 / 0 | Corrida: 0 / 0")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_label)
        layout.addWidget(self.progress_bar)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        layout.addWidget(sep)

        export_row = QHBoxLayout()
        self.export_csv_btn = QPushButton("CSV")
        self.export_csv_btn.setEnabled(False)
        self.export_csv_btn.setToolTip("Exportar historial de generaciones a archivo CSV.")
        self.export_json_btn = QPushButton("JSON")
        self.export_json_btn.setEnabled(False)
        self.export_json_btn.setToolTip("Exportar configuración y resumen a JSON.")
        self.export_png_btn = QPushButton("PNG")
        self.export_png_btn.setEnabled(False)
        self.export_png_btn.setToolTip("Exportar la gráfica activa actual a imagen PNG.")
        export_row.addWidget(self.export_csv_btn)
        export_row.addWidget(self.export_json_btn)
        export_row.addWidget(self.export_png_btn)
        layout.addLayout(export_row)

        return group

    def _create_results_group(self) -> QGroupBox:
        group = QGroupBox("Resultados de la ejecución")
        form = QFormLayout(group)

        self.best_value_label = QLabel("-")
        self.error_label = QLabel("-")
        self.best_gen_label = QLabel("-")
        self.elapsed_label = QLabel("-")
        self.multirun_stats_label = QLabel("-")
        self.multirun_stats_label.setWordWrap(True)

        self.best_vars_edit = QLineEdit()
        self.best_vars_edit.setReadOnly(True)
        self.best_vars_edit.setPlaceholderText("Variables decodificadas x*")

        self.best_bits_edit = QPlainTextEdit()
        self.best_bits_edit.setReadOnly(True)
        self.best_bits_edit.setMaximumHeight(54)
        self.best_bits_edit.setPlaceholderText("Mejor cromosoma binario")

        form.addRow("Mejor f(x*):", self.best_value_label)
        form.addRow("Error al óptimo:", self.error_label)
        form.addRow("Generación de hallazgo / Parada:", self.best_gen_label)
        form.addRow("Tiempo de ejecución:", self.elapsed_label)
        form.addRow("Estadísticas multicorrida:", self.multirun_stats_label)
        form.addRow("Variables x*:", self.best_vars_edit)
        form.addRow("Mejor cromosoma:", self.best_bits_edit)
        return group

    def _connect_signals(self) -> None:
        self.function_combo.currentIndexChanged.connect(self._on_problem_changed)
        self.n_vars_spin.valueChanged.connect(self._on_problem_changed)

        self.mode_bits_radio.toggled.connect(self._sync_encoding_mode)
        self.bits_spin.valueChanged.connect(self._update_encoding_summary)
        self.precision_spin.valueChanged.connect(self._update_encoding_summary)

        self.selection_combo.currentIndexChanged.connect(self._sync_operator_params)
        self.crossover_combo.currentIndexChanged.connect(self._sync_operator_params)
        self.mutation_combo.currentIndexChanged.connect(self._sync_operator_params)
        self.pm_auto_check.toggled.connect(self._sync_operator_params)

        self.stop_tol_check.toggled.connect(self._sync_stopping_inputs)
        self.stop_stag_check.toggled.connect(self._sync_stopping_inputs)

        self.start_btn.clicked.connect(self._on_start_clicked)
        self.stop_btn.clicked.connect(self._on_stop_clicked)
        self.export_csv_btn.clicked.connect(self._on_export_csv)
        self.export_json_btn.clicked.connect(self._on_export_json)
        self.export_png_btn.clicked.connect(self._on_export_png)

        self.controller.generation_updated.connect(self._on_generation_updated)
        self.controller.run_finished.connect(self._on_run_finished)
        self.controller.experiment_finished.connect(self._on_experiment_finished)
        self.controller.error_occurred.connect(self._on_error_occurred)
        self.controller.running_changed.connect(self._on_running_changed)

    def _current_benchmark(self):
        return get_benchmark(self.function_combo.currentData())

    def _on_problem_changed(self) -> None:
        self._sync_problem_metadata()
        self._update_encoding_summary()
        if not self.controller.is_running:
            self._refresh_contour_preview()

    def _sync_problem_metadata(self) -> None:
        benchmark = self._current_benchmark()
        self.problem_type_label.setText(
            "Maximizar" if benchmark.maximize else "Minimizar"
        )
        low, high = benchmark.bounds
        self.bounds_label.setText(f"[{low}, {high}]")

        if benchmark.variable_dim:
            self.n_vars_spin.setEnabled(True)
        else:
            self.n_vars_spin.blockSignals(True)
            self.n_vars_spin.setValue(benchmark.default_dim)
            self.n_vars_spin.blockSignals(False)
            self.n_vars_spin.setEnabled(False)

        n_vars = self.n_vars_spin.value()
        if benchmark.key == "rastrigin":
            coords_text = "(0, ..., 0)"
        else:
            coords_text = ", ".join(
                "(" + ", ".join(f"{c:.4g}" for c in pt) + ")"
                for pt in benchmark.get_optima_for_dim(n_vars)
            )
        self.optimum_label.setText(
            f"f* = {benchmark.known_optimum_value:.4g} en {coords_text}"
        )

    def _sync_encoding_mode(self) -> None:
        use_bits = self.mode_bits_radio.isChecked()
        self.bits_spin.setEnabled(use_bits)
        self.precision_spin.setEnabled(not use_bits)
        self._update_encoding_summary()

    def _effective_bits_per_var(self) -> int:
        benchmark = self._current_benchmark()
        if self.mode_bits_radio.isChecked():
            return self.bits_spin.value()
        return compute_bits_from_precision(
            benchmark.bounds[0],
            benchmark.bounds[1],
            self.precision_spin.value(),
        )

    def _update_encoding_summary(self) -> None:
        benchmark = self._current_benchmark()
        low, high = benchmark.bounds
        bits = self._effective_bits_per_var()
        n_vars = self.n_vars_spin.value()
        total_len = n_vars * bits
        res = compute_resolution(low, high, bits)

        if not self.mode_bits_radio.isChecked():
            self.bits_spin.blockSignals(True)
            self.bits_spin.setValue(min(bits, self.bits_spin.maximum()))
            self.bits_spin.blockSignals(False)

        self.encoding_info_label.setText(
            f"L = {bits} bits/var | ℓ = {total_len} bits | Resolución ≈ {res:.6g}"
        )

        if self.pm_auto_check.isChecked() and total_len > 0:
            self.pm_bit_spin.blockSignals(True)
            self.pm_bit_spin.setValue(1.0 / total_len)
            self.pm_bit_spin.blockSignals(False)

    def _sync_operator_params(self) -> None:
        sel = self.selection_combo.currentData()
        show_k = sel == "tournament"
        show_s = sel == "ranking"
        self.tournament_k_label.setVisible(show_k)
        self.tournament_k_spin.setVisible(show_k)
        self.ranking_s_label.setVisible(show_s)
        self.ranking_s_spin.setVisible(show_s)

        cross = self.crossover_combo.currentData()
        show_p0 = cross == "uniform"
        self.uniform_p0_label.setVisible(show_p0)
        self.uniform_p0_spin.setVisible(show_p0)

        mut = self.mutation_combo.currentData()
        show_pm_bit = mut == "bit_flip"
        show_pm_ind = mut in {"one_bit", "inversion"}
        self.pm_bit_label.setVisible(show_pm_bit)
        self.pm_bit_container.setVisible(show_pm_bit)
        self.pm_ind_label.setVisible(show_pm_ind)
        self.pm_ind_spin.setVisible(show_pm_ind)

        self.pm_bit_spin.setEnabled(not self.pm_auto_check.isChecked())
        self._update_encoding_summary()

    def _sync_stopping_inputs(self) -> None:
        self.tol_eps_spin.setEnabled(self.stop_tol_check.isChecked())
        self.stag_gen_spin.setEnabled(self.stop_stag_check.isChecked())

    def _refresh_contour_preview(self) -> None:
        benchmark = self._current_benchmark()
        n_vars = self.n_vars_spin.value()
        self.contour_canvas.prepare_background(benchmark, n_vars)
        self.contour_canvas_side.prepare_background(benchmark, n_vars)

    def _build_config_from_inputs(self) -> GAConfig:
        use_precision = self.mode_precision_radio.isChecked()
        pm_bit = None if self.pm_auto_check.isChecked() else self.pm_bit_spin.value()
        return self.controller.build_config(
            function_name=self.function_combo.currentData(),
            n_vars=self.n_vars_spin.value(),
            bits_per_var=self.bits_spin.value(),
            encoding_precision=self.precision_spin.value() if use_precision else None,
            population_size=self.pop_size_spin.value(),
            max_generations=self.max_gen_spin.value(),
            crossover_prob=self.pc_spin.value(),
            elitism_count=self.elitism_spin.value(),
            seed=self.seed_spin.value(),
            selection_method=self.selection_combo.currentData(),
            tournament_size=self.tournament_k_spin.value(),
            ranking_pressure=self.ranking_s_spin.value(),
            crossover_method=self.crossover_combo.currentData(),
            uniform_swap_prob=self.uniform_p0_spin.value(),
            mutation_method=self.mutation_combo.currentData(),
            mutation_bit_prob=pm_bit,
            mutation_ind_prob=self.pm_ind_spin.value(),
            stop_on_max_generations=self.stop_max_gen_check.isChecked(),
            stop_on_tolerance=self.stop_tol_check.isChecked(),
            tolerance_eps=self.tol_eps_spin.value(),
            stop_on_stagnation=self.stop_stag_check.isChecked(),
            stagnation_generations=self.stag_gen_spin.value(),
        )

    def _on_start_clicked(self) -> None:
        try:
            config = self._build_config_from_inputs()
        except Exception as exc:
            self._on_error_occurred(str(exc))
            return

        n_runs = self.n_runs_spin.value()
        benchmark = get_benchmark(config.function_name)

        self._current_run_idx = 0
        self.progress_bar.setValue(0)
        self.progress_label.setText(f"Generación: 0 / {config.max_generations} | Corrida: 1 / {n_runs}")
        self._clear_results_labels()

        self.convergence_canvas.reset(benchmark, f"Corrida 1/{n_runs}")
        self.convergence_canvas_side.reset(benchmark, f"Corrida 1/{n_runs}")
        self.contour_canvas.prepare_background(benchmark, config.n_vars)
        self.contour_canvas_side.prepare_background(benchmark, config.n_vars)

        self.controller.start_run(config, n_runs=n_runs)

    def _on_stop_clicked(self) -> None:
        self.controller.stop_run()
        self.stop_btn.setEnabled(False)
        self.statusBar().showMessage("Deteniendo ejecución al finalizar la generación actual...")

    def _on_running_changed(self, running: bool) -> None:
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        has_summary = self.controller.last_summary is not None and not running
        self.export_csv_btn.setEnabled(has_summary)
        self.export_json_btn.setEnabled(has_summary)
        self.export_png_btn.setEnabled(not running)
        if running:
            self.statusBar().showMessage("Ejecutando Algoritmo Genético...")

    def _on_generation_updated(
        self,
        run_index: int,
        total_runs: int,
        stats: GenerationStats,
    ) -> None:
        if run_index != getattr(self, "_current_run_idx", 0):
            self._current_run_idx = run_index
            benchmark = self._current_benchmark()
            self.convergence_canvas.reset(benchmark, f"Corrida {run_index}/{total_runs}")
            self.convergence_canvas_side.reset(benchmark, f"Corrida {run_index}/{total_runs}")

        self.convergence_canvas.append_generation(
            stats.generation,
            stats.best_fitness_original,
            stats.mean_fitness_original,
            stats.worst_fitness_original,
        )
        self.convergence_canvas_side.append_generation(
            stats.generation,
            stats.best_fitness_original,
            stats.mean_fitness_original,
            stats.worst_fitness_original,
        )

        self.contour_canvas.update_population(
            stats.population_decoded, stats.best_individual_decoded
        )
        self.contour_canvas_side.update_population(
            stats.population_decoded, stats.best_individual_decoded
        )

        max_gen = max(1, self.max_gen_spin.value())
        if self.stop_max_gen_check.isChecked():
            run_frac = min(1.0, stats.generation / float(max_gen))
            total_pct = int(((run_index - 1 + run_frac) / float(total_runs)) * 100.0)
            self.progress_bar.setValue(min(100, total_pct))
        self.progress_label.setText(
            f"Generación: {stats.generation} / {max_gen} | Corrida: {run_index} / {total_runs}"
        )

    def _on_run_finished(
        self,
        run_index: int,
        total_runs: int,
        result: GAResult,
    ) -> None:
        self._display_single_result(result)

    def _on_experiment_finished(self, summary: MultiRunSummary) -> None:
        best = summary.best_overall_run
        self._display_single_result(best)

        if len(summary.runs) > 1:
            self.multirun_stats_label.setText(
                f"Corridas: {len(summary.runs)}/{summary.n_runs_requested} | "
                f"Media = {summary.mean_final_value:.6g} | "
                f"Desv. estándar = {summary.std_final_value:.6g} | "
                f"Error medio = {summary.mean_error_to_optimum:.6g}"
            )
        else:
            self.multirun_stats_label.setText("N/A (ejecución de 1 sola corrida)")

        self.elapsed_label.setText(f"{summary.total_elapsed_seconds:.3f} s")
        if not summary.stopped_early:
            self.progress_bar.setValue(100)
            self.statusBar().showMessage("Ejecución completada.")
        else:
            self.statusBar().showMessage("Ejecución detenida por el usuario.")

        self.export_csv_btn.setEnabled(True)
        self.export_json_btn.setEnabled(True)
        self.export_png_btn.setEnabled(True)

    def _display_single_result(self, result: GAResult) -> None:
        self.best_value_label.setText(f"{result.best_value:.8g}")
        self.error_label.setText(f"{result.error_to_optimum:.6e}")
        self.best_gen_label.setText(
            f"Gen {result.best_generation} de {result.generations_executed} ({result.stop_reason})"
        )
        self.elapsed_label.setText(f"{result.elapsed_seconds:.3f} s")

        vars_str = ", ".join(f"{val:.6f}" for val in np.asarray(result.best_variables))
        self.best_vars_edit.setText(f"[{vars_str}]")
        self.best_bits_edit.setPlainText(result.best_bitstring)

    def _clear_results_labels(self) -> None:
        self.best_value_label.setText("-")
        self.error_label.setText("-")
        self.best_gen_label.setText("-")
        self.elapsed_label.setText("-")
        self.multirun_stats_label.setText("-")
        self.best_vars_edit.clear()
        self.best_bits_edit.clear()

    def _on_error_occurred(self, message: str) -> None:
        self.statusBar().showMessage(f"Error de validación: {message}")
        QMessageBox.warning(self, "Entrada o ejecución inválida", message)

    def _on_export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar historial a CSV", "historial_ag.csv", "CSV (*.csv)"
        )
        if not path:
            return
        try:
            saved = self.controller.export_csv(path)
            self.statusBar().showMessage(f"CSV exportado en {saved}")
        except Exception as exc:
            self._on_error_occurred(str(exc))

    def _on_export_json(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar configuración y resumen a JSON", "resumen_ag.json", "JSON (*.json)"
        )
        if not path:
            return
        try:
            saved = self.controller.export_json(path)
            self.statusBar().showMessage(f"JSON exportado en {saved}")
        except Exception as exc:
            self._on_error_occurred(str(exc))

    def _on_export_png(self) -> None:
        idx = self.plot_tabs.currentIndex()
        if idx == 2:
            fig = self.contour_canvas.fig
            default_name = "curvas_nivel.png"
        elif idx == 1:
            fig = self.convergence_canvas.fig
            default_name = "convergencia.png"
        else:
            fig = self.convergence_canvas_side.fig
            default_name = "convergencia.png"

        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar gráfica a PNG", default_name, "PNG (*.png)"
        )
        if not path:
            return
        try:
            saved = self.controller.export_png(fig, path)
            self.statusBar().showMessage(f"PNG exportado en {saved}")
        except Exception as exc:
            self._on_error_occurred(str(exc))
