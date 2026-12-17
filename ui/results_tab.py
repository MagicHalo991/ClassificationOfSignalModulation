"""Вкладка «Итоги исследования»: точность от SNR, таблица метрик, матрица ошибок с выбором SNR."""

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (QComboBox, QHBoxLayout, QHeaderView, QLabel, QSplitter, QTableWidget,
                             QTableWidgetItem, QVBoxLayout, QWidget)

from source import config
from ui import theme
from ui.data import MODEL_COLORS, MODEL_TITLES
from ui.widgets import SHORT, Heatmap, model_pen

VARIANTS = (("ens_tta", "ансамбль 3 seed + TTA"), ("ens", "ансамбль 3 seed"), ("s0", "одна модель (seed 0)"))
RANGES = (("все SNR", -20, 30), ("SNR ≥ 0", 0, 30), ("SNR ≥ +10", 10, 30), ("SNR < 0", -20, -2))


def _pct(x):
    return f"{x * 100:.1f}".replace(".", ",")


class ResultsTab(QWidget):
    def __init__(self, results):
        super().__init__()
        self.res = results
        v = QVBoxLayout(self)
        v.setContentsMargins(6, 6, 6, 6)
        if results is None:
            v.addWidget(QLabel("Нет результатов оценки: запустите  py -m scripts.run_eval --part test"))
            return
        n = results.metrics["n"]
        v.addWidget(QLabel(f"Оценка на тестовой части RadioML 2018.01A: {n} сигналов, 24 класса, "
                           f"SNR от −20 до +30 дБ. Подробно — results/evaluation/test/summary.md."))
        if results.data_size is not None:
            d = results.data_size["models"]
            parts = [f"{MODEL_TITLES[m]} — {_pct(d[m]['no_tta'][4]['acc_snr_ge10'])}"
                     for m in d if d[m]["no_tta"][4] is not None]
            note = QLabel("Ниже — основные модели исследования (обучены на 1024 сигналах пары). На вкладке "
                          "«Сигнал» работают модели, обученные на всех 4096 сигналах пары; их точность на test "
                          "при SNR ≥ +10: " + ", ".join(parts) + ". Подробно — docs/experiments.md.")
            note.setWordWrap(True)
            v.addWidget(note)

        split = QSplitter(Qt.Orientation.Horizontal)
        # --- слева: кривые и таблица
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        hv = QHBoxLayout()
        hv.addWidget(QLabel("Вариант:"))
        self.cb_var = QComboBox()
        for key, title in VARIANTS:
            self.cb_var.addItem(title, key)
        self.cb_var.currentIndexChanged.connect(self._draw_curves)
        hv.addWidget(self.cb_var)
        hv.addStretch(1)
        lv.addLayout(hv)

        self.plot = pg.PlotWidget()
        self.plot.setMinimumWidth(560)
        self.plot.setTitle("Точность от SNR", size="11pt")
        self.plot.setLabel("bottom", "SNR по разметке RadioML, дБ")
        self.plot.setLabel("left", "Точность, %")
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.plot.setYRange(0, 100)
        self.plot.setXRange(-20, 30)
        self.plot.setMenuEnabled(False)
        self.legend = self.plot.addLegend(offset=(-10, -40))
        lv.addWidget(self.plot, 3)

        self.table = QTableWidget(len(results.models), 6)
        self.table.setHorizontalHeaderLabels(["Модель", "Accuracy, %", "Macro F1, %", "SNR ≥ 0, %",
                                              "SNR ≥ +10, %", "Seed"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        lv.addWidget(self.table, 2)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color:#666666")
        lv.addWidget(self.note)
        split.addWidget(left)

        # --- справа: матрица ошибок
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        hr = QHBoxLayout()
        hr.addWidget(QLabel("Матрица ошибок:"))
        self.cb_model = QComboBox()
        for m in results.models:
            self.cb_model.addItem(MODEL_TITLES[m], m)
        self.cb_model.setCurrentIndex(results.models.index("fusion") if "fusion" in results.models else 0)
        hr.addWidget(self.cb_model)
        hr.addWidget(QLabel("SNR:"))
        self.cb_snr = QComboBox()
        for title, lo, hi in RANGES:
            self.cb_snr.addItem(title, (lo, hi))
        for s in config.SNRS:
            self.cb_snr.addItem(f"{s:+d} дБ", (s, s))
        self.cb_snr.setCurrentIndex(2)
        hr.addWidget(self.cb_snr)
        hr.addStretch(1)
        rv.addLayout(hr)
        self.cm_title = QLabel()
        rv.addWidget(self.cm_title)
        self.cm = Heatmap(config.CLASSES, [SHORT[c] for c in config.CLASSES], min_text=0.05, font_pt=7)
        self.cm.setMinimumSize(420, 420)
        self.cm.getPlotItem().setLabel("bottom", "предсказанный класс")
        self.cm.getPlotItem().setLabel("left", "истинный класс")
        self.cm.setToolTip("Строки — истинный класс, столбцы — ответ модели; % по строке.")
        rv.addWidget(self.cm, 1)
        split.addWidget(right)
        split.setStretchFactor(0, 5)
        split.setStretchFactor(1, 6)
        v.addWidget(split, 1)
        self.split = split

        self.cb_model.currentIndexChanged.connect(self._draw_cm)
        self.cb_snr.currentIndexChanged.connect(self._draw_cm)
        if not results.has_probs():
            for w in (self.cb_model, self.cb_snr):
                w.setEnabled(False)
        self._draw_curves()
        self._draw_cm()

    def _draw_curves(self):
        var = self.cb_var.currentData()
        self.plot.clear()
        self.legend.clear()
        x = np.array(config.SNRS)
        for m in self.res.models:
            if var not in self.res.metrics["models"][m]:
                continue
            y = self.res.by_snr(m, var) * 100
            ref = m == config.IQ_MODEL
            c = MODEL_COLORS[m]
            self.plot.plot(x, y, pen=model_pen(c, ref), symbol="o", symbolSize=5, symbolBrush=c,
                           symbolPen=None, name=MODEL_TITLES[m])
        t = theme.get()
        chance = pg.InfiniteLine(100 / config.NUM_CLASSES, angle=0, pen=pg.mkPen(t["chance"], style=Qt.PenStyle.DotLine),
                                 label="случайное угадывание", labelOpts={"position": 0.55, "color": t["text2"]})
        self.plot.addItem(chance)

        for i, m in enumerate(self.res.models):
            r = self.res.metrics["models"][m]
            mv = r[var]
            seeds = r["seed_mean"]["n_seeds"] if var != "s0" else 1
            cells = [MODEL_TITLES[m], _pct(mv["acc"]), _pct(mv["macro_f1"]), _pct(mv["acc_snr_ge0"]),
                     _pct(mv["acc_snr_ge10"]), str(seeds)]
            for j, t in enumerate(cells):
                it = QTableWidgetItem(t)
                if j == 0:
                    it.setForeground(QColor(MODEL_COLORS[m]))
                else:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(i, j, it)
        self.note.setText(
            "Все попарные различия моделей значимы (критерий Мак-Немара с поправкой Холма). "
            "Эталон на исходных I/Q лучше всех моделей на изображениях: при SNR ≥ +10 разница 8 п.п. — "
            "это цена перехода к изображению 64×64. Объединённая модель лучше созвездия на 4,8 п.п. в целом, "
            "но при высоком SNR — только на 0,6 п.п.: спектрограмма помогает при среднем шуме.")

    def apply_theme(self, t):
        """Перекрашивает график, легенду, таблицу и матрицу ошибок под тему (ui.theme)."""
        if self.res is None:
            return
        theme.style_plot(self.plot, t, title="Точность от SNR", title_size="11pt",
                         labels={"bottom": "SNR по разметке RadioML, дБ", "left": "Точность, %"})
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.legend.setLabelTextColor(t["fg"])
        self.note.setStyleSheet(f"color:{t['text2']}")
        self.cm.apply_theme(t)
        self._draw_curves()

    def _draw_cm(self):
        if not self.res.has_probs():
            self.cm_title.setText("Нет файлов вероятностей (results/evaluation/test/probs)")
            return
        m = self.cb_model.currentData()
        lo, hi = self.cb_snr.currentData()
        cm, n = self.res.confusion(m, lo, hi)
        acc = np.trace(cm) / config.NUM_CLASSES
        self.cm.set(cm)
        self.cm_title.setText(f"<b>{MODEL_TITLES[m]}</b>, {self.cb_snr.currentText()}: {n} сигналов, "
                              f"средняя точность по классам {acc * 100:.1f} % (ансамбль + TTA). "
                              f"% по строке.")
