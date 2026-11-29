# Parametrizable Genetic Algorithm GUI

Binary-coded Genetic Algorithm (GA) desktop application with configurable operators, real-time Matplotlib visualization, and decoupled headless experimental runner for *Inteligencia Computacional Aplicada*.

## Features

- **Binary-coded GA engine (`ga/`, `functions/`):** 100% NumPy implementation independent of the GUI, with deterministic seed control (`np.random.default_rng`), elitism, and three combinable stopping criteria (maximum generations $T$, optimum error tolerance $|f(x^*) - f_{\text{opt}}| < \varepsilon$, and stagnation generations $G$).
- **Benchmark functions:** Vectorized **Rastrigin** (minimization, $n$ variables), **Himmelblau** (minimization, 2 variables, 4 global optima), and **Peaks** (maximization, 2 variables), with automatic loading of domain, optimization sense, and known optima.
- **Custom operators (Strategy pattern):**
  - **Selection:** Proportional Roulette (with positive fitness shift), Tournament ($k \in [2, 10]$), and Linear Ranking ($s \in [1.0, 2.0]$).
  - **Crossover:** One-point, Two-point, and Uniform ($p_0 \in [0.1, 0.9]$).
  - **Mutation:** Bit-flip per bit ($P_m$, default $1/\ell$), One-bit per individual ($P_{mi}$), and Segment inversion ($P_{mi}$).
- **Desktop GUI (`gui/`, `controller/`, `main.py`):** Built with PySide6 and embedded Matplotlib (`FigureCanvasQTAgg`), background execution via `QThread` with safe stop (`stop_requested`), dynamic operator-specific inputs, tooltips, input validation, multi-run statistics, and CSV/JSON/PNG export.

## Project Structure

```text
.
├── ga/                             # Core binary-coded GA engine (100% NumPy, GUI-independent)
│   ├── config.py                   # GAConfig dataclass and range validations
│   ├── encoding.py                 # Binary initialization, L-from-precision, vectorized decoding
│   ├── selection.py                # Roulette, Tournament, Linear Ranking (SELECTION_OPERATORS)
│   ├── crossover.py                # One-point, Two-point, Uniform (CROSSOVER_OPERATORS)
│   ├── mutation.py                 # Bit-flip, One-bit, Inversion (MUTATION_OPERATORS)
│   └── engine.py                   # Generational loop, elitism, stopping criteria, callbacks
├── functions/
│   └── benchmarks.py               # Vectorized Rastrigin, Himmelblau, and Peaks + metadata
├── controller/
│   └── ga_controller.py            # QThread worker, safe stop, multi-run manager, CSV/JSON/PNG export
├── gui/
│   ├── main_window.py              # Parameter panels, Start/Stop controls, results summary
│   └── plots.py                    # Real-time convergence curve and 2D contour plot canvases
├── experiments/
│   ├── run_experiments.py          # Headless batch runner for E1, E2, E3 (90 runs, seeds 1..10)
│   ├── capture_screenshots.py      # Headless GUI screenshot and contour capture helper
│   └── results/                    # Exported metrics, JSON summary, LaTeX tables, and 300-DPI PNGs
├── tests/
│   ├── test_engine.py              # Engine, benchmark optima, reproducibility, and monotonicity tests
│   ├── test_controller.py          # QThread controller, stop flag, multi-run, and export tests
│   └── test_gui.py                 # MainWindow defaults, dynamic controls, and end-to-end GUI tests
├── informe/
│   ├── main.tex                    # IEEE 4-page scientific article report (LaTeX)
│   ├── main.pdf                    # Compiled IEEE report
│   └── figures/                    # Figures and GUI screenshots used in the report
├── main.py                         # Desktop application entry point
├── requirements.txt                # Pinned Python dependencies (numpy, matplotlib, PySide6)
└── LICENSE                         # MIT License
```

## Setup

Requires **Python 3.10+** (verified on Python 3.12.10).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### 1. Launch the Desktop Application

```powershell
.\.venv\Scripts\python.exe main.py
```

### 2. Run Unit & Integration Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 3. Run Batch Experiments (Headless, 90 Runs)

Executes E1 (Selection on Rastrigin, $n=10$), E2 (Crossover on Himmelblau, $n=2$), and E3 (Mutation on Peaks, $n=2$) across seeds `1..10` without opening the GUI, exporting CSV/JSON/LaTeX summaries and 300-DPI plots to `experiments/results/`:

```powershell
.\.venv\Scripts\python.exe experiments/run_experiments.py
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
