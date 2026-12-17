"""Главное окно: вкладки «Сигнал и классификация» и «Итоги исследования», переключатель оформления."""

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPolygonF
from PyQt6.QtWidgets import (QApplication, QGroupBox, QMainWindow, QMessageBox, QPushButton, QTabWidget,
                             QVBoxLayout, QWidget)

from ui import theme
from ui.data import EvaluationResults
from ui.results_tab import ResultsTab
from ui.signal_tab import SignalTab
from ui.worker import Engine


class Banner(QWidget):
    """Шапка в духе плакатов конструктивизма: геометрия, диагональ, рубленый шрифт. Только для этой темы."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(70)

    def paintEvent(self, _):
        paper, ink, red = QColor(theme.PAPER), QColor(theme.INK), QColor(theme.RED)
        w, h = self.width(), self.height()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), paper)
        p.setPen(Qt.PenStyle.NoPen)
        # слева: чёрный квадрат, на него наезжает красный круг
        p.setBrush(ink)
        p.drawRect(QRectF(10, 8, 54, 54))
        p.setBrush(red)
        p.drawEllipse(QRectF(40, 20, 44, 44))
        # заголовок
        f = QFont(theme.FONT, 22)
        f.setBold(True)
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 2)
        p.setFont(f)
        p.setPen(ink)
        title = "КЛАССИФИКАЦИЯ МОДУЛЯЦИИ"
        p.drawText(QRectF(100, 0, w, 38), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)
        tw = p.fontMetrics().horizontalAdvance(title)
        # красный клин под заголовком: тонкий слева, расширяется вправо и уходит вверх
        x1 = 100 + tw + 140
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(red)
        p.drawPolygon(QPolygonF([QPointF(100, 42), QPointF(x1, 33), QPointF(x1, 45), QPointF(100, 45)]))
        # подзаголовок под клином
        f3 = QFont(theme.FONT, 9)
        f3.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 2)
        p.setFont(f3)
        p.setPen(QColor(theme.CONSTRUCTIVISM["text2"]))
        p.drawText(QRectF(100, 48, w, 20), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   "РАДИОСИГНАЛЫ · СВЁРТОЧНЫЕ НЕЙРОСЕТИ · RADIOML 2018.01A")
        # справа: наклонная чёрная полоса и надпись над ней
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(ink)
        p.drawPolygon(QPolygonF([QPointF(w * 0.70, h - 14), QPointF(w - 10, h - 30), QPointF(w - 10, h - 20),
                                 QPointF(w * 0.70, h - 4)]))
        f2 = QFont(theme.FONT, 11)
        f2.setBold(True)
        f2.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 3)
        p.setFont(f2)
        p.save()
        p.translate(w * 0.70, h - 18)
        p.rotate(-2.5)
        p.setPen(ink)
        p.drawText(QRectF(0, -26, w * 0.30 - 14, 20), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                   "СПЕКТРОГРАММА · СКАЛОГРАММА · СОЗВЕЗДИЕ")
        p.restore()
        p.end()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Классификация модуляции радиосигналов: спектрограмма, скалограмма, созвездие")
        self.resize(1600, 980)
        results = EvaluationResults() if EvaluationResults.available() else None
        self.engine = Engine()
        self.tabs = QTabWidget()
        self.signal_tab = SignalTab(self.engine, results)
        self.results_tab = ResultsTab(results)
        self.tabs.addTab(self.signal_tab, "Сигнал и классификация")
        self.tabs.addTab(self.results_tab, "Итоги исследования")
        self.tab_titles = [self.tabs.tabText(i) for i in range(self.tabs.count())]

        self.bt_theme = QPushButton()
        self.bt_theme.setCheckable(True)
        self.bt_theme.setToolTip("Переключить оформление: обычное (светлое) или в стиле конструктивизма 1920-х")
        self.bt_theme.toggled.connect(lambda on: self.set_theme("constructivism" if on else "classic"))
        self.tabs.setCornerWidget(self.bt_theme, Qt.Corner.TopRightCorner)

        self.banner = Banner()
        central = QWidget()
        lay = QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.banner)
        lay.addWidget(self.tabs)
        self.setCentralWidget(central)

        self.statusBar().showMessage("Загрузка моделей…")
        self.engine.ready.connect(lambda dev: self.statusBar().showMessage(
            f"Модели загружены, вычисления: {dev}. Двигайте ползунок SNR — представления и ответы "
            f"моделей обновляются сразу."))
        self.engine.failed.connect(self._failed)
        self.set_theme("classic")

    def set_theme(self, name):
        """Включает оформление name ("classic" или "constructivism") во всём окне."""
        # рамкам — свой цвет заголовка по кругу (правила QGroupBox[accent=…] в таблице стилей темы)
        for k, gb in enumerate(self.findChildren(QGroupBox)):
            gb.setProperty("accent", theme.ACCENT_NAMES[k % len(theme.ACCENT_NAMES)])
        t = theme.apply(QApplication.instance(), name)
        self.banner.setVisible(t["banner"])
        for i, title in enumerate(self.tab_titles):
            self.tabs.setTabText(i, title.upper() if t["upper_tabs"] else title)
        other = theme.THEMES["classic" if name == "constructivism" else "constructivism"]["title"]
        self.bt_theme.setText(f"Оформление: {other}")
        self.bt_theme.blockSignals(True)
        self.bt_theme.setChecked(name == "constructivism")
        self.bt_theme.blockSignals(False)
        self.signal_tab.apply_theme(t)
        self.results_tab.apply_theme(t)
        self.banner.update()

    def _failed(self, msg):
        self.statusBar().showMessage("Ошибка вычислений, подробности в окне")
        QMessageBox.critical(self, "Ошибка", msg[-3000:])

    def closeEvent(self, e):
        self.engine.stop()
        super().closeEvent(e)
