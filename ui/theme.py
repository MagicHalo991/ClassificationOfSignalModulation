"""Оформление приложения: «обычное» (светлое, как было) и «конструктивизм» (плакаты 1920-х,
палитра: красный, белый, чёрный, синий, охра и тёмно-зелёный).

Изображения сигнала (спектрограмма, скалограмма, созвездие, плотность I/Q, осциллограмма I/Q) в обеих
темах одинаковые — в исходных цветах, чтобы их можно было сравнивать с рисунками работы.

Тема переключается на лету кнопкой в главном окне: theme.apply(app, name) меняет таблицу стилей,
шрифт и цвета моделей, затем окно просит вкладки перекрасить графики (их методы apply_theme).
Текущие параметры — theme.get().
"""

import pyqtgraph as pg
from PyQt6.QtGui import QFont

from source import config
from ui.data import MODEL_COLORS


def _cmap(stops, colors):
    return pg.ColorMap(stops, colors)


# ---------------------------------------------------------------- обычное оформление (как было)
CLASSIC = {
    "title": "обычное",
    "qss": "",
    "font": None,                     # шрифт системы по умолчанию
    "bg": "w", "fg": "#191919", "text2": "#666666", "axis": "#cccccc",
    "plot_axis": "#191919",
    "cmaps": {"spectrogram": pg.colormap.get("inferno"), "scalogram": pg.colormap.get("inferno"),
              "constellation": _cmap([0.0, 0.15, 0.5, 1.0], ["#ffffff", "#cce3fd", "#338ced", "#0e3d7e"]),
              "iq_density": _cmap([0.0, 0.15, 0.5, 1.0], ["#ffffff", "#cce3fd", "#338ced", "#0e3d7e"])},
    "heat": _cmap([0.0, 0.15, 0.5, 1.0], ["#ffffff", "#cce3fd", "#338ced", "#0e3d7e"]),
    "heat_text": ("#191919", "#ffffff"), "highlight": ("#ec4647", 2), "highlight_name": "красная",
    "warn_mark": "⚠",
    "wave": ("#257de0", "#f47230"), "wave_names": ("синий", "оранжевый"),
    "chance": "#999999", "ok": "#008a17", "bad": "#d03b3b", "warn": "#8a5a00",
    "upper_tabs": False, "banner": False,
    "model_colors": {"fusion": "#257de0", "constellation": "#f47230", "constellation_1ch": "#00b894",
                     "spectrogram": "#f2a600", "scalogram": "#ee7fac", config.IQ_MODEL: "#4d4d4d",
                     "constellation_128": "#a8430f", "spectrogram_128": "#9a6a00"},
}

# ---------------------------------------------------------------- конструктивизм
# Палитра из шести цветов: красный, белый (бумага), чёрный (типографская краска), синий, охра,
# тёмно-зелёный. Остальные цвета ниже — только их светлые и тёмные оттенки.
PAPER, PAPER2, INK, RED, DARKRED, OCHRE, BLUE, GREEN = (
    "#f4f1e8", "#fcfbf7", "#1a1a1a", "#c8221d", "#8e1612", "#c98a0a", "#1d3f8f", "#1f5634")
# цвета акцентов по кругу: заголовки рамок (текст на них — бумажный или чёрный)
ACCENTS = [(RED, PAPER), (BLUE, PAPER), (OCHRE, INK), (GREEN, PAPER)]
ACCENT_NAMES = ["red", "blue", "ochre", "green"]
FONT = "Bahnschrift"              # узкий рубленый гротеск из Windows, близок к плакатным шрифтам

QSS_CONSTRUCTIVISM = f"""
* {{ font-family: "{FONT}"; }}
QWidget {{ background: {PAPER}; color: {INK}; }}
QMainWindow, QTabWidget::pane {{ background: {PAPER}; }}
QTabWidget::pane {{ border: 3px solid {INK}; top: -3px; }}
QTabBar::tab {{ background: {INK}; color: {PAPER}; padding: 7px 18px; margin-right: 4px;
               font-weight: bold; letter-spacing: 1px; border: none; }}
QTabBar::tab:selected {{ background: {RED}; }}
QTabBar::tab:last:selected {{ background: {BLUE}; }}
QTabBar::tab:hover:!selected {{ background: #3a3a3a; }}
QGroupBox {{ border: 3px solid {INK}; margin-top: 16px; padding: 10px 6px 6px 6px; font-weight: bold; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 2px 8px; background: {RED}; color: {PAPER}; }}
QGroupBox:disabled {{ border-color: #a59d8c; }}
QGroupBox::title:disabled {{ background: #a59d8c; }}
QGroupBox[accent="red"] {{ border-left: 8px solid {RED}; }}
QGroupBox[accent="red"]::title {{ background: {RED}; color: {PAPER}; }}
QGroupBox[accent="blue"] {{ border-left: 8px solid {BLUE}; }}
QGroupBox[accent="blue"]::title {{ background: {BLUE}; color: {PAPER}; }}
QGroupBox[accent="ochre"] {{ border-left: 8px solid {OCHRE}; }}
QGroupBox[accent="ochre"]::title {{ background: {OCHRE}; color: {INK}; }}
QGroupBox[accent="green"] {{ border-left: 8px solid {GREEN}; }}
QGroupBox[accent="green"]::title {{ background: {GREEN}; color: {PAPER}; }}
QGroupBox[accent]:disabled {{ border-color: #a59d8c; }}
QGroupBox[accent]::title:disabled {{ background: #a59d8c; color: {PAPER}; }}
QPushButton {{ background: {INK}; color: {PAPER}; border: none; padding: 5px 6px; font-weight: bold; }}
QPushButton:hover {{ background: {BLUE}; }}
QPushButton:pressed {{ background: {GREEN}; }}
QPushButton:checked {{ background: {OCHRE}; color: {INK}; }}
QPushButton:checked:hover {{ background: {RED}; color: {PAPER}; }}
QComboBox, QSpinBox, QDoubleSpinBox {{ background: {PAPER2}; border: 2px solid {INK}; padding: 2px 4px;
                                      selection-background-color: {RED}; selection-color: {PAPER}; }}
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{ color: #a59d8c; border-color: #a59d8c; }}
QComboBox::drop-down {{ width: 16px; border: none; background: {BLUE}; }}
QComboBox::down-arrow {{ image: none; width: 0; height: 0; }}
QComboBox QAbstractItemView {{ background: {PAPER2}; border: 2px solid {INK};
                              selection-background-color: {RED}; selection-color: {PAPER}; }}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button
    {{ width: 14px; background: {INK}; border: none; }}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{ background: {GREEN}; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ width: 0; height: 0; border-left: 4px solid {INK};
    border-right: 4px solid {INK}; border-bottom: 5px solid {PAPER}; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ width: 0; height: 0; border-left: 4px solid {INK};
    border-right: 4px solid {INK}; border-top: 5px solid {PAPER}; }}
QSlider::groove:horizontal {{ height: 4px; background: {INK}; }}
QSlider::sub-page:horizontal {{ background: {OCHRE}; }}
QSlider::handle:horizontal {{ background: {RED}; border: 2px solid {INK}; width: 12px; margin: -7px 0; }}
QRadioButton::indicator, QCheckBox::indicator {{ width: 11px; height: 11px; border: 2px solid {INK};
                                                background: {PAPER2}; }}
QRadioButton::indicator {{ border-radius: 7px; }}
QRadioButton::indicator:checked {{ background: {RED}; }}
QCheckBox::indicator:checked {{ background: {GREEN}; }}
QRadioButton:disabled, QCheckBox:disabled {{ color: #a59d8c; }}
QTableWidget {{ background: {PAPER2}; border: 3px solid {INK}; gridline-color: {INK}; }}
QHeaderView::section {{ background: {INK}; color: {PAPER}; font-weight: bold; border: none;
                       border-right: 1px solid {PAPER}; border-bottom: 4px solid {OCHRE}; padding: 4px; }}
QTextBrowser {{ background: {PAPER2}; border: 3px solid {INK}; }}
QSplitter::handle {{ background: {PAPER}; }}
QSplitter::handle:hover {{ background: {OCHRE}; }}
QStatusBar {{ background: {INK}; color: {PAPER}; border-top: 4px solid {GREEN}; }}
QStatusBar QLabel {{ background: {INK}; color: {PAPER}; }}
QToolTip {{ background: {INK}; color: {PAPER}; border: 2px solid {RED}; padding: 3px; }}
QScrollBar:vertical, QScrollBar:horizontal {{ background: {PAPER2}; border: none; width: 10px; height: 10px; }}
QScrollBar::handle {{ background: {BLUE}; min-height: 20px; min-width: 20px; }}
QScrollBar::handle:hover {{ background: {RED}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
"""

CONSTRUCTIVISM = {
    "title": "конструктивизм",
    "qss": QSS_CONSTRUCTIVISM,
    "font": QFont(FONT, 10),
    "bg": PAPER, "fg": INK, "text2": "#5e554a", "axis": INK,
    "plot_axis": INK,
    "cmaps": CLASSIC["cmaps"],        # изображения сигнала — в исходных цветах
    "heat": _cmap([0.0, 0.15, 0.4, 0.65, 1.0], [PAPER2, "#ecd49a", OCHRE, RED, "#4a0b09"]),
    "heat_text": (INK, PAPER), "highlight": (INK, 3), "highlight_name": "чёрная",
    "warn_mark": "■",                 # в Bahnschrift нет знака ⚠
    "wave": CLASSIC["wave"], "wave_names": CLASSIC["wave_names"],     # осциллограмма — как в обычной
    "chance": "#8c8373", "ok": GREEN, "bad": RED, "warn": DARKRED,
    "upper_tabs": True, "banner": True,
    "model_colors": {"fusion": RED, "constellation": BLUE, "constellation_1ch": "#6d8cc8",
                     "spectrogram": OCHRE, "scalogram": GREEN, config.IQ_MODEL: INK,
                     "constellation_128": "#0b1d4a", "spectrogram_128": "#7a5205"},
}

THEMES = {"classic": CLASSIC, "constructivism": CONSTRUCTIVISM}
_current = "classic"
_default_font = None


def name():
    return _current


def get():
    return THEMES[_current]


def apply(app, theme_name):
    """Включает тему для всего приложения (таблица стилей, шрифт, цвета моделей)."""
    global _current, _default_font
    if _default_font is None:
        _default_font = QFont(app.font())
    _current = theme_name
    t = get()
    MODEL_COLORS.clear()
    MODEL_COLORS.update(t["model_colors"])        # словарь общий для всех модулей интерфейса
    pg.setConfigOptions(background=t["bg"], foreground=t["fg"])
    app.setFont(t["font"] or _default_font)
    app.setStyleSheet(t["qss"])
    return t


def reset_axis_size(a):
    """Забыть запомненный размер подписей оси: pyqtgraph его только наращивает, и после смены
    шрифта поля графика не возвращались бы к прежним."""
    a.textWidth, a.textHeight = 30, 18          # начальные значения AxisItem
    if a.orientation in ("left", "right"):
        a._updateWidth()
    else:
        a._updateHeight()
    a.picture = None
    a.update()


def style_plot(pw, t, title=None, title_size="9pt", labels=None):
    """Фон, оси и подписи графика pyqtgraph под тему."""
    pw.setBackground(t["bg"])
    pi = pw.getPlotItem()
    for ax in ("left", "bottom"):
        a = pi.getAxis(ax)
        a.setPen(pg.mkPen(t["plot_axis"]))
        a.setTextPen(pg.mkPen(t["fg"]))
        a.setTickFont(QFont(t["font"].family(), 8) if t["font"] is not None else None)
        reset_axis_size(a)
    if title is not None:
        pw.setTitle(title, size=title_size, color=t["fg"])
    for side, text in (labels or {}).items():
        pw.setLabel(side, text, color=t["fg"])
