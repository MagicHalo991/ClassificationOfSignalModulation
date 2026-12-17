"""Общие виджеты на pyqtgraph: изображение-представление и тепловая карта с подписями."""

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QFontMetrics

pg.setConfigOptions(imageAxisOrder="row-major", antialias=True, background="w", foreground="#191919")

TEXT2 = "#666666"

# Короткие подписи классов для столбцов матриц (полные — по строкам и во всплывающих подсказках)
SHORT = {"OOK": "OOK", "4ASK": "4A", "8ASK": "8A", "BPSK": "B", "QPSK": "Q", "8PSK": "8P",
         "16PSK": "16P", "32PSK": "32P", "16APSK": "16AP", "32APSK": "32AP", "64APSK": "64AP",
         "128APSK": "128AP", "16QAM": "16Q", "32QAM": "32Q", "64QAM": "64Q", "128QAM": "128Q",
         "256QAM": "256Q", "AM-SSB-WC": "SSBw", "AM-SSB-SC": "SSBs", "AM-DSB-WC": "DSBw",
         "AM-DSB-SC": "DSBs", "FM": "FM", "GMSK": "GMSK", "OQPSK": "OQ"}


def blues():
    """Последовательная шкала: белый -> тёмно-синий (для гистограмм и матриц)."""
    return pg.ColorMap([0.0, 0.15, 0.5, 1.0], ["#ffffff", "#cce3fd", "#338ced", "#0e3d7e"])


CMAPS = {
    "spectrogram": pg.colormap.get("inferno"),
    "scalogram": pg.colormap.get("inferno"),
    "constellation": blues(),
    "iq_density": blues(),
}


class ImagePanel(pg.GraphicsLayoutWidget):
    """Одно представление 64x64 с заголовком и подписями осей."""

    def __init__(self, title, xlabel="", ylabel="", cmap=None):
        super().__init__()
        self.setMinimumSize(170, 190)
        self.title = title
        self.lb_title = self.addLabel(f"<b>{title}</b>", row=0, col=0, colspan=2, size="10pt")
        self.lb_y = self.addLabel(ylabel, row=1, col=0, angle=-90, color=TEXT2, size="8pt")
        self.vb = self.addViewBox(row=1, col=1, lockAspect=True, invertY=True, enableMouse=False,
                                  enableMenu=False)
        self.lb_x = self.addLabel(xlabel, row=2, col=1, color=TEXT2, size="8pt")
        self.img = pg.ImageItem()
        if cmap is not None:
            self.img.setColorMap(cmap)
        self.vb.addItem(self.img)
        self.vb.setRange(xRange=(0, 64), yRange=(0, 64), padding=0)
        self.set(np.zeros((64, 64), np.uint8))

    def set(self, img):
        self.img.setImage(img, levels=(0, 255), autoLevels=False)

    def apply_theme(self, t, cmap):
        """Фон, подписи и цветовая шкала под тему (ui.theme)."""
        self.setBackground(t["bg"])
        up = t["upper_tabs"]
        self.lb_title.setText(f"<b>{self.title.upper() if up else self.title}</b>", color=t["fg"])
        self.lb_y.setText(self.lb_y.text, color=t["text2"])
        self.lb_x.setText(self.lb_x.text, color=t["text2"])
        self.img.setColorMap(cmap)


class Heatmap(pg.PlotWidget):
    """Матрица значений 0..1 с подписями строк и столбцов и числами в ячейках."""

    def __init__(self, row_labels, col_labels, min_text=0.05, font_pt=7):
        super().__init__()
        self.rows, self.cols = list(row_labels), list(col_labels)
        self.min_text = min_text
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        pi = self.getPlotItem()
        pi.invertY(True)
        self.img = pg.ImageItem()
        self.img.setColorMap(blues())
        pi.addItem(self.img)
        pi.getAxis("left").setTicks([[(i + 0.5, n) for i, n in enumerate(self.rows)]])
        bottom = pi.getAxis("bottom")
        bottom.setTicks([[(j + 0.5, n) for j, n in enumerate(self.cols)]])
        for ax in ("left", "bottom"):
            pi.getAxis(ax).setTickFont(QFont("Segoe UI", font_pt))
            pi.getAxis(ax).setPen(pg.mkPen("#cccccc"))
            pi.getAxis(ax).setTextPen(pg.mkPen("#191919"))
        pi.setRange(xRange=(0, len(self.cols)), yRange=(0, len(self.rows)), padding=0)
        font = QFont("Segoe UI", font_pt)
        # иначе pyqtgraph прячет длинные подписи строк, которые не помещаются в ось
        fm = QFontMetrics(font)
        pi.getAxis("left").setWidth(max(fm.horizontalAdvance(n) for n in self.rows) + 16)
        self.texts = []
        for i in range(len(self.rows)):
            row = []
            for j in range(len(self.cols)):
                t = pg.TextItem("", anchor=(0.5, 0.5))
                t.setFont(font)
                t.setPos(j + 0.5, i + 0.5)
                pi.addItem(t)
                row.append(t)
            self.texts.append(row)
        self.marks = []
        self.font_pt = font_pt
        self.text_colors = ("#191919", "#ffffff")
        self.highlight = ("#ec4647", 2)
        self.set(np.zeros((len(self.rows), len(self.cols))))

    def apply_theme(self, t):
        """Фон, шкала, оси, шрифт и цвета подписей под тему (ui.theme); перерисовывает значения."""
        from ui import theme
        self.setBackground(t["bg"])
        self.img.setColorMap(t["heat"])
        pi = self.getPlotItem()
        family = t["font"].family() if t["font"] is not None else "Segoe UI"
        font = QFont(family, self.font_pt)
        for ax in ("left", "bottom"):
            pi.getAxis(ax).setTickFont(font)
            if ax == "bottom":
                theme.reset_axis_size(pi.getAxis(ax))
            pi.getAxis(ax).setPen(pg.mkPen(t["axis"]))
            pi.getAxis(ax).setTextPen(pg.mkPen(t["fg"]))
            lab = pi.getAxis(ax).labelText
            if lab:
                pi.setLabel(ax, lab, color=t["fg"])
        # ширина левой оси — под самую длинную подпись строки этим шрифтом (как в __init__)
        pi.getAxis("left").setWidth(max(QFontMetrics(font).horizontalAdvance(n) for n in self.rows) + 16)
        for row in self.texts:
            for txt in row:
                txt.setFont(font)
        self.text_colors = t["heat_text"]
        self.highlight = t["highlight"]
        self.set(*self._last[0], **self._last[1])

    def set(self, values, fmt="{:.0f}", scale=100.0, highlight_rows=()):
        self._last = ((values,), {"fmt": fmt, "scale": scale, "highlight_rows": highlight_rows})
        values = np.asarray(values, float)
        self.img.setImage(values, levels=(0, 1), autoLevels=False)
        self.img.setRect(0, 0, values.shape[1], values.shape[0])
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                v = values[i, j]
                t = self.texts[i][j]
                if v >= self.min_text:
                    t.setText(fmt.format(v * scale))
                    t.setColor(self.text_colors[1] if v > 0.55 else self.text_colors[0])
                else:
                    t.setText("")
        pi = self.getPlotItem()
        for m in self.marks:
            pi.removeItem(m)
        self.marks = []
        for r in highlight_rows:
            rect = pg.QtWidgets.QGraphicsRectItem(0, r, values.shape[1], 1)
            rect.setPen(pg.mkPen(self.highlight[0], width=self.highlight[1]))
            pi.addItem(rect)
            self.marks.append(rect)


def model_pen(color, reference=False, width=2):
    return pg.mkPen(color, width=width, style=Qt.PenStyle.DashLine if reference else Qt.PenStyle.SolidLine)
