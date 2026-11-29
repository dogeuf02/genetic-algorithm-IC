"""Desktop application entry point for the Parametrizable Genetic Algorithm GUI."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from controller import GAController
from gui import MainWindow


def main() -> int:
    """Initialize QApplication, controller, and main window."""
    app = QApplication(sys.argv)
    app.setApplicationName("Parametrizable Genetic Algorithm GUI")

    controller = GAController()
    window = MainWindow(controller=controller)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
