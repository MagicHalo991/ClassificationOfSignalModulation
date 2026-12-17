"""Вкладка «Сигнал»: выбор или генерация сигнала, три представления, ответы моделей, вывод."""

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox,
                             QHBoxLayout, QHeaderView, QLabel, QPushButton, QRadioButton, QSlider, QSpinBox,
                             QSplitter, QTableWidget, QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget)

from source import config
from source.generator import dataset_to_true_snr
from ui.data import APP_MODELS, APP_SUFFIX, MODEL_COLORS, MODEL_TITLES, SignalRequest
from ui import theme
from ui.widgets import CMAPS, SHORT, Heatmap, ImagePanel

REPS = (("spectrogram", "Спектрограмма", "время →", "частота ↑"),
        ("scalogram", "Скалограмма", "время →", "частота ↑"),
        ("constellation", "Созвездие", "I →", "Q ↑"),
        ("iq_density", "Плотность I/Q", "I →", "Q ↑"))
IMAGE_MODELS = tuple(m for m in APP_MODELS if m != config.IQ_MODEL)


def _pct(x):
    return f"{x * 100:.0f} %"


def _low(m):
    """Название модели с маленькой буквы (кроме аббревиатур)."""
    t = MODEL_TITLES[m]
    return t[0].lower() + t[1:]


class SignalTab(QWidget):
    def __init__(self, engine, results=None):
        super().__init__()
        self.engine = engine
        self.results = results              # EvaluationResults или None
        self.last = None
        self.timer = QTimer(self, singleShot=True, interval=20)
        self.timer.timeout.connect(self._send)

        root = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(self._controls())
        root.addWidget(self._content())
        root.setStretchFactor(1, 1)
        root.setSizes([290, 1300])
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(root)

        engine.result.connect(self.show_result)
        engine.ready.connect(lambda _: self._on_ready())
        self._update_controls()

    # ------------------------------------------------------------ панель управления
    def _controls(self):
        w = QWidget()
        w.setMaximumWidth(330)
        v = QVBoxLayout(w)

        src = QGroupBox("Источник сигнала")
        sl = QVBoxLayout(src)
        self.rb_gen = QRadioButton("Генератор")
        self.rb_test = QRadioButton("Тестовая часть RadioML")
        self.rb_gen.setChecked(True)
        self.rb_test.setEnabled(False)
        self.rb_test.setToolTip("Нужны data/cache/iq_raw.npy и data/splits/split.npz")
        grp = QButtonGroup(self)
        for b in (self.rb_gen, self.rb_test):
            grp.addButton(b)
            sl.addWidget(b)
            b.toggled.connect(self._changed)
        v.addWidget(src)

        par = QGroupBox("Сигнал")
        f = QFormLayout(par)
        self.cb_mod = QComboBox()
        self.cb_mod.addItems(config.CLASSES)
        self.cb_mod.setCurrentText("16QAM")
        self.cb_mod.setMaxVisibleItems(24)
        self.cb_mod.currentTextChanged.connect(self._changed)
        f.addRow("Модуляция", self.cb_mod)

        self.sl_snr = QSlider(Qt.Orientation.Horizontal)
        self.sl_snr.setRange(config.SNRS[0], config.SNRS[-1])
        self.sl_snr.setValue(10)
        self.sl_snr.setTickInterval(10)
        self.sl_snr.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.sl_snr.valueChanged.connect(self._changed)
        self.lb_snr = QLabel()
        self.lb_snr.setWordWrap(True)
        f.addRow("SNR", self.sl_snr)
        f.addRow("", self.lb_snr)
        self.ch_clean = QCheckBox("без шума")
        self.ch_clean.toggled.connect(self._changed)
        f.addRow("", self.ch_clean)

        self.sp_seed = QSpinBox()
        self.sp_seed.setRange(0, 999_999)
        self.sp_seed.valueChanged.connect(self._changed)
        self.bt_new = QPushButton("Другой сигнал")
        self.bt_new.clicked.connect(self._new_seed)
        hs = QHBoxLayout()
        hs.addWidget(self.sp_seed)
        hs.addWidget(self.bt_new)
        self.lb_seed = QLabel("Номер")
        f.addRow(self.lb_seed, hs)
        v.addWidget(par)

        gen = QGroupBox("Параметры генератора")
        self.box_gen = gen
        g = QFormLayout(gen)
        self.sp_freq = QDoubleSpinBox()
        self.sp_freq.setRange(-20.0, 20.0)
        self.sp_freq.setSingleStep(0.1)
        self.sp_freq.setDecimals(2)
        self.sp_freq.setSuffix(" ×10⁻³ fs")
        self.sp_freq.setToolTip("Сдвиг частоты в тысячных долях частоты дискретизации.\n"
                                "Символ — 8 отсчётов, полоса сигнала около ±0,08 fs.\n"
                                "В RadioML сдвига почти нет, модели к нему не обучены.")
        self.sp_freq.valueChanged.connect(self._changed)
        g.addRow("Сдвиг частоты", self.sp_freq)
        self.sp_phase = QSpinBox()
        self.sp_phase.setRange(0, 359)
        self.sp_phase.setSuffix("°")
        self.sp_phase.setWrapping(True)
        self.sp_phase.valueChanged.connect(self._changed)
        g.addRow("Сдвиг фазы", self.sp_phase)
        self.cb_style = QComboBox()
        self.cb_style.addItem("как в RadioML", "dataset")
        self.cb_style.addItem("учебные AM и FM", "textbook")
        self.cb_style.setToolTip("Аналоговые классы RadioML устроены не по учебнику (docs/generator.md).\n"
                                 "Учебные AM и FM модели не узнают.")
        self.cb_style.currentIndexChanged.connect(self._changed)
        g.addRow("Аналоговые", self.cb_style)
        v.addWidget(gen)

        self.lb_status = QLabel("Загрузка моделей…")
        self.lb_status.setWordWrap(True)
        self.lb_status.setStyleSheet("color:#666666")
        v.addWidget(self.lb_status)
        v.addStretch(1)
        return w

    # ------------------------------------------------------------ правая часть
    def _content(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)

        top = QWidget()
        h = QHBoxLayout(top)
        h.setContentsMargins(0, 0, 0, 0)
        self.panels = {}
        for key, title, xl, yl in REPS:
            p = ImagePanel(title + (" (вспомогат.)" if key == "iq_density" else ""), xl, yl, CMAPS[key])
            self.panels[key] = p
            h.addWidget(p)

        self.wave = pg.PlotWidget()
        self.wave.setMaximumHeight(150)
        self.wave.setMenuEnabled(False)
        self.wave.setMouseEnabled(x=True, y=False)
        self.wave.setLabel("bottom", "отсчёт")
        self.wave.setTitle(self._wave_title(theme.get()), size="9pt")
        self.wave.showGrid(x=True, y=True, alpha=0.2)
        self.curve_i = self.wave.plot(pen=pg.mkPen("#257de0", width=1.5))
        self.curve_q = self.wave.plot(pen=pg.mkPen("#f47230", width=1.5))

        bottom = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.table = QTableWidget(len(APP_MODELS), 7)
        self.table.setHorizontalHeaderLabels(["Модель", "Ответ", "Уверенность", "2-й вариант", "Верно",
                                              "Точность на test\nпри этом SNR", "Время, мс"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        for i, m in enumerate(APP_MODELS):
            it = QTableWidgetItem("■ " + MODEL_TITLES[m])
            it.setForeground(QColor(MODEL_COLORS[m]))
            self.table.setItem(i, 0, it)
        self.table.setMinimumHeight(190)
        lv.addWidget(self.table)
        self.lb_bench = QLabel()
        self.lb_bench.setWordWrap(True)
        self.lb_bench.setStyleSheet("color:#666666")
        lv.addWidget(self.lb_bench)
        self.conclusion = QTextBrowser()
        self.conclusion.setMinimumHeight(150)
        lv.addWidget(self.conclusion, 1)
        bottom.addWidget(left)

        self.heat = Heatmap(config.CLASSES, [MODEL_TITLES[m] for m in APP_MODELS], min_text=0.02, font_pt=7)
        self.heat.setMinimumWidth(430)
        self.heat.setToolTip(self._heat_tip(theme.get()))
        hv = QWidget()
        hl = QVBoxLayout(hv)
        hl.setContentsMargins(0, 0, 0, 0)
        self.lb_heat = QLabel(self._heat_caption(theme.get()))
        hl.addWidget(self.lb_heat)
        hl.addWidget(self.heat)
        bottom.addWidget(hv)
        bottom.setSizes([700, 480])

        vs = QSplitter(Qt.Orientation.Vertical)
        up = QWidget()
        uv = QVBoxLayout(up)
        uv.setContentsMargins(0, 0, 0, 0)
        uv.addWidget(top, 1)
        uv.addWidget(self.wave)
        vs.addWidget(up)
        vs.addWidget(bottom)
        vs.setSizes([420, 520])
        v.addWidget(vs)
        return w

    # ------------------------------------------------------------ оформление
    @staticmethod
    def _wave_title(t):
        i, q = t["wave_names"]
        return f"Сигнал во времени (первые 256 отсчётов): I — {i}, Q — {q}"

    @staticmethod
    def _heat_caption(t):
        return f"<b>Вероятности по всем классам, %</b> ({t['highlight_name']} рамка — истинный класс)"

    @staticmethod
    def _heat_tip(t):
        return f"Вероятности классов, %, у каждой модели. {t['highlight_name'].capitalize()} рамка — истинный класс."

    def apply_theme(self, t):
        """Перекрашивает графики и таблицу под тему (ui.theme) и перерисовывает последний результат."""
        self.lb_heat.setText(self._heat_caption(t))
        self.heat.setToolTip(self._heat_tip(t))
        for key, p in self.panels.items():
            p.apply_theme(t, t["cmaps"][key])
        theme.style_plot(self.wave, t, title=self._wave_title(t), labels={"bottom": "отсчёт"})
        self.wave.showGrid(x=True, y=True, alpha=0.2)
        self.curve_i.setPen(pg.mkPen(t["wave"][0], width=1.5))
        self.curve_q.setPen(pg.mkPen(t["wave"][1], width=1.5))
        for i, m in enumerate(APP_MODELS):
            self.table.item(i, 0).setForeground(QColor(MODEL_COLORS[m]))
        for lb in (self.lb_status, self.lb_bench):
            lb.setStyleSheet(f"color:{t['text2']}")
        self.heat.apply_theme(t)
        if self.last is not None:
            self.show_result(self.last)

    # ------------------------------------------------------------ логика
    def _is_test(self):
        return self.rb_test.isChecked()

    def _update_controls(self):
        test = self._is_test()
        self.box_gen.setEnabled(not test)
        self.ch_clean.setEnabled(not test)
        self.sl_snr.setSingleStep(2 if test else 1)
        self.sl_snr.setPageStep(2 if test else 4)
        snr = self._snr()
        if snr is None:
            self.lb_snr.setText("шума нет")
        else:
            self.lb_snr.setText(f"<b>{snr:+d} дБ</b> по разметке RadioML "
                                f"(отношение мощностей ≈ {dataset_to_true_snr(snr):+.0f} дБ)")
        self.lb_seed.setText("Сигнал №" if test else "Seed")
        if test and self.engine.test is not None:
            n = self.engine.test.count(self.cb_mod.currentText(), snr)
            self.sp_seed.setToolTip(f"{n} тестовых сигналов в паре (модуляция, SNR)")
        else:
            self.sp_seed.setToolTip("Seed задаёт символы, тактовый сдвиг и реализацию шума")

    def _snr(self):
        v = self.sl_snr.value()
        if self._is_test():
            return int(round(v / 2) * 2)
        return None if self.ch_clean.isChecked() else v

    def _new_seed(self):
        self.sp_seed.setValue(int(np.random.default_rng().integers(0, 999_999)))

    def _changed(self, *_):
        if self._is_test() and self.sl_snr.value() % 2:
            self.sl_snr.blockSignals(True)
            self.sl_snr.setValue(int(round(self.sl_snr.value() / 2) * 2))
            self.sl_snr.blockSignals(False)
        self._update_controls()
        self.timer.start()

    def _request(self):
        return SignalRequest(
            source="test" if self._is_test() else "generator",
            modulation=self.cb_mod.currentText(), snr=self._snr(), seed=self.sp_seed.value(),
            freq_offset=self.sp_freq.value() * 1e-3, phase_deg=self.sp_phase.value(),
            style=self.cb_style.currentData())

    def _send(self):
        self.engine.request(self._request())

    def _on_ready(self):
        self.rb_test.setEnabled(self.engine.test is not None)
        self._update_controls()
        self._send()

    def set_status(self, text):
        self.lb_status.setText(text)

    # ------------------------------------------------------------ вывод результата
    def show_result(self, res):
        req = res["req"]
        if req is None:
            return
        self.last = res
        for key, p in self.panels.items():
            p.set(res["images"][key])
        z = res["z"][:256]
        self.curve_i.setData(z.real)
        self.curve_q.setData(z.imag)

        true = config.CLASSES.index(req.modulation)
        probs = res["probs"]
        mat = np.stack([probs[m] for m in APP_MODELS], 1)
        self.heat.set(mat, highlight_rows=[true])
        bold = QFont()
        bold.setBold(True)
        for i, m in enumerate(APP_MODELS):
            p = probs[m]
            order = np.argsort(p)[::-1]
            top, second = order[0], order[1]
            ok = top == true
            cells = [config.CLASSES[top], _pct(p[top]), f"{config.CLASSES[second]} ({_pct(p[second])})",
                     "да" if ok else "нет"]
            if self.results is not None and req.snr is not None:
                cells.append(_pct(self.results.app_acc_at(m, req.snr, self.engine.sources)))
            else:
                cells.append("—")
            cells.append(f"{res['times'][f'model:{m}'] * 1000:.1f}")
            for j, text in enumerate(cells, start=1):
                it = QTableWidgetItem(text)
                if j == 4:
                    it.setForeground(QColor(theme.get()["ok"] if ok else theme.get()["bad"]))
                    it.setFont(bold)
                self.table.setItem(i, j, it)
        t = res["times"]
        rep_ms = " · ".join(f"{title.lower()} {t[k] * 1000:.1f}" for k, title, _, _ in REPS)
        self.lb_bench.setText(f"Время построения представлений, мс: {rep_ms}. "
                              f"Время моделей — на одном сигнале; {self._models_note()}.")
        self.conclusion.setHtml(self._conclusion(res, true))
        self.set_status(f"Сигнал: {res['info']}")

    def _models_note(self):
        src = self.engine.sources
        if src and all(len(v) == 1 and v[0].endswith(APP_SUFFIX) for v in src.values()):
            return "модели обучены на всех 4096 сигналах пары (класс, SNR), по одной на представление"
        return "ансамбль из 3 seed" if src else "модели не загружены"

    def _conclusion(self, res, true):
        req, probs = res["req"], res["probs"]
        C = config.CLASSES
        tops = {m: int(np.argmax(probs[m])) for m in APP_MODELS}
        img_votes = np.bincount([tops[m] for m in IMAGE_MODELS], minlength=len(C))
        mean_img = np.mean([probs[m] for m in IMAGE_MODELS], axis=0)
        avg_top = int(np.argmax(mean_img))
        L = []
        n_ok = sum(tops[m] == true for m in APP_MODELS)
        L.append(f"<p><b>Истинный класс: {C[true]}.</b> Правы {n_ok} из {len(APP_MODELS)} моделей.</p>")

        agree = img_votes.max()
        if agree == len(IMAGE_MODELS):
            verdict = f"все модели на изображениях согласны: <b>{C[avg_top]}</b>"
        elif agree * 2 > len(IMAGE_MODELS):
            verdict = (f"большинство моделей на изображениях ({agree} из {len(IMAGE_MODELS)}) за "
                       f"<b>{C[int(img_votes.argmax())]}</b>")
        elif agree >= 2 and np.sum(img_votes == agree) == 1:
            verdict = (f"чаще других ({agree} из {len(IMAGE_MODELS)}) модели на изображениях называют "
                       f"<b>{C[int(img_votes.argmax())]}</b>")
        else:
            verdict = "модели на изображениях расходятся"
        mark = "✔" if avg_top == true else "✘"
        L.append(f"<p>Общий ответ: {verdict}. По средним вероятностям четырёх моделей на изображениях — "
                 f"<b>{C[avg_top]}</b> ({_pct(mean_img[avg_top])}) {mark}. "
                 f"Эталон на I/Q: <b>{C[tops[config.IQ_MODEL]]}</b> "
                 f"({_pct(probs[config.IQ_MODEL][tops[config.IQ_MODEL]])}).</p>")

        conf = {m: probs[m][tops[m]] for m in APP_MODELS}
        best = max(conf, key=conf.get)
        doubt = [m for m in APP_MODELS if conf[m] < 0.5]
        s = f"Увереннее всех — {_low(best)} ({_pct(conf[best])})"
        if doubt:
            s += "; сомневаются (уверенность ниже 50 %): " + ", ".join(_low(m) for m in doubt)
        L.append(f"<p>{s}.</p>")

        if self.results is not None and req.snr is not None:
            accs = {m: self.results.app_acc_at(m, req.snr, self.engine.sources) for m in APP_MODELS}
            b = max((m for m in IMAGE_MODELS), key=accs.get)
            L.append(f"<p>При SNR {req.snr:+d} дБ на test лучшая модель на изображениях — "
                     f"{_low(b)} ({_pct(accs[b])}), эталон — {_pct(accs[config.IQ_MODEL])}, "
                     f"случайное угадывание — 4 %."
                     + (" При таком шуме ошибки ожидаемы." if accs[b] < 0.4 else "") + "</p>")

        warn = []
        name = C[true]
        if req.source == "generator" and name == "OQPSK":
            warn.append("OQPSK датасета устроен иначе, чем стандартный: сгенерированный OQPSK модели не узнают.")
        if name.startswith("AM-") and req.style == "dataset":
            warn.append("WC и SC в RadioML различаются только глубиной слабой модуляции огибающей — "
                        "путаница WC/SC (~30 %) есть у всех моделей, включая эталон.")
        if req.source == "generator" and req.style == "textbook" and name in ("FM",) + tuple(
                c for c in C if c.startswith("AM-")):
            warn.append("Учебные AM и FM не похожи на аналоговые классы RadioML, модели их не узнают.")
        if req.source == "generator" and abs(req.freq_offset) >= 5e-4:
            warn.append("Сдвиг частоты вращает созвездие и размывает его в кольцо; в RadioML сдвига почти нет, "
                        "модели к нему не обучены.")
        if name in ("16PSK", "32PSK", "32QAM", "64QAM", "128QAM", "256QAM", "64APSK", "128APSK"):
            warn.append("Высокие порядки модуляции модели на изображениях 64×64 различают хуже "
                        "(при SNR ≥ +10 у созвездия и объединённой 64QAM и 256QAM — около 70 %, "
                        "скалограмма почти не различает QAM); эталон на I/Q различает их почти всегда.")
        if warn:
            L.append(f"<p style='color:{theme.get()['warn']}'>" + "<br>".join(theme.get()["warn_mark"] + " " + w for w in warn) + "</p>")
        return "".join(L)
