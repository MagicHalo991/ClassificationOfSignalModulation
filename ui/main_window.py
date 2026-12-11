"""Главное окно: вкладки «Сигнал и классификация» и «Итоги исследования»."""

from PyQt6.QtWidgets import QMainWindow, QMessageBox, QTabWidget

from ui.data import EvaluationResults
from ui.results_tab import ResultsTab
from ui.signal_tab import SignalTab
from ui.worker import Engine


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Классификация модуляции радиосигналов: спектрограмма, скалограмма, созвездие")
        self.resize(1600, 980)
        results = EvaluationResults() if EvaluationResults.available() else None
        self.engine = Engine()
        self.tabs = QTabWidget()
        self.signal_tab = SignalTab(self.engine, results)
        self.tabs.addTab(self.signal_tab, "Сигнал и классификация")
        self.tabs.addTab(ResultsTab(results), "Итоги исследования")
        self.setCentralWidget(self.tabs)
        self.statusBar().showMessage("Загрузка моделей…")
        self.engine.ready.connect(lambda dev: self.statusBar().showMessage(
            f"Модели загружены, вычисления: {dev}. Двигайте ползунок SNR — представления и ответы "
            f"моделей обновляются сразу."))
        self.engine.failed.connect(self._failed)

    def _failed(self, msg):
        self.statusBar().showMessage("Ошибка вычислений, подробности в окне")
        QMessageBox.critical(self, "Ошибка", msg[-3000:])

    def closeEvent(self, e):
        self.engine.stop()
        super().closeEvent(e)
