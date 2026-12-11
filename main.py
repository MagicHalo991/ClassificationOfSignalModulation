"""Приложение для демонстрации классификации модуляции.

Запуск из корня проекта:  py main.py
"""

import sys

from PyQt6.QtWidgets import QApplication


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    from ui.main_window import MainWindow     # импорт после QApplication: pyqtgraph создаёт шрифты
    w = MainWindow()
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
