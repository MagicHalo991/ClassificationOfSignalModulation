"""Данные для приложения: сигналы (из test RadioML или из генератора) и итоги оценки."""

import json
from dataclasses import dataclass, field

import numpy as np

from source import config
from source import generator as G
from source.evaluate import MODEL_ORDER, confusion, out_dir

# Модели в приложении: три базовые, объединённая и эталон (абляция constellation_1ch — только в итогах)
APP_MODELS = ("spectrogram", "scalogram", "constellation", "fusion", config.IQ_MODEL)
# Чекпойнты приложения: обученные на всех 4096 сигналах пары (класс, SNR), seed 0 (docs/experiments.md).
# Каждая точнее ансамбля из 3 seed на основном train (test, без TTA, SNR ≥ +10: спектрограмма
# 86,4 против 73,6 %, fusion 92,7 против 89,0 %) и считается втрое быстрее. "" — основные ансамбли.
APP_SUFFIX = "_d4096"
APP_DATA_STEP = 4                  # номер шага "_d4096" в data_size.json (source.evaluate.DATA_STEPS)
MODEL_TITLES = {
    "spectrogram": "Спектрограмма",
    "scalogram": "Скалограмма",
    "constellation": "Созвездие",
    "constellation_1ch": "Созвездие (1 канал)",
    "fusion": "Объединённая",
    config.IQ_MODEL: "Эталон: I/Q",
    "constellation_128": "Созвездие 128×128",
    "spectrogram_128": "Спектрограмма 128×128",
}
# Цвета моделей — те же, что на графиках оценки (source/evaluate.py)
MODEL_COLORS = {"fusion": "#257de0", "constellation": "#f47230", "constellation_1ch": "#00b894",
                "spectrogram": "#f2a600", "scalogram": "#ee7fac", config.IQ_MODEL: "#4d4d4d",
                "constellation_128": "#a8430f", "spectrogram_128": "#9a6a00"}


@dataclass
class SignalRequest:
    """Что нужно построить. source: "generator" или "test"."""
    source: str
    modulation: str
    snr: float | None              # None — без шума (только генератор)
    seed: int = 0
    freq_offset: float = 0.0       # доли fs
    phase_deg: float = 0.0
    style: str = "dataset"
    extra: dict = field(default_factory=dict)


class TestSignals:
    """Сигналы тестовой части RadioML.

    Читаются из исходного HDF5 (float32), если он есть: тогда представления в приложении
    совпадают с кэшем, по которому считалась оценка, бит в бит. Без HDF5 — из кэша I/Q
    (float16): из-за округления спектрограмма отличается от кэша примерно в половине пикселей,
    и ответы моделей расходятся с оценкой на ~3–5 % сигналов."""

    def __init__(self):
        from source.dataset import load_split
        split = load_split()
        self.rows = split["test"]
        self.indices = split["indices"]
        self.labels = split["labels"][self.rows]
        self.snrs = split["snrs"][self.rows]
        self.h5 = None
        if config.RAW_FILE.exists():
            import h5py
            self.h5 = h5py.File(config.RAW_FILE, "r")
        self.iq = None if self.h5 is not None else np.load(config.IQ_CACHE, mmap_mode="r")

    @staticmethod
    def available():
        return config.SPLIT_FILE.exists() and (config.RAW_FILE.exists() or config.IQ_CACHE.exists())

    def count(self, modulation, snr):
        c = config.CLASSES.index(modulation)
        return int(np.sum((self.labels == c) & (self.snrs == snr)))

    def get(self, modulation, snr, k):
        """k-й (по кругу) тестовый сигнал пары (модуляция, SNR)."""
        c = config.CLASSES.index(modulation)
        pos = np.flatnonzero((self.labels == c) & (self.snrs == snr))
        row = self.rows[pos[k % len(pos)]]
        if self.h5 is not None:          # как есть (complex64, мощность ≈ 1): так же строился кэш
            from source.dataset import read_signals
            return read_signals(self.h5, [int(self.indices[row])])[0], int(row)
        x = self.iq[row].astype(np.float32)
        return (x[0] + 1j * x[1]).astype(np.complex64), int(row)


def make_signal(req, test=None):
    """Комплексный сигнал (1024,) по запросу и подпись о нём.

    У генератора при движении ползунка SNR меняется только уровень шума: чистый сигнал и
    реализация шума определяются seed, поэтому картинка «размывается» плавно."""
    if req.source == "test":
        snr = int(round(req.snr / 2) * 2)
        z, row = test.get(req.modulation, snr, req.seed)
        return z, f"RadioML test, строка {row}, SNR {snr:+d} дБ"
    clean = G.generate(req.modulation, None, freq_offset=req.freq_offset,
                       phase=np.deg2rad(req.phase_deg), style=req.style, rng=req.seed)
    if req.snr is None:
        return clean, "генератор, без шума"
    z = G.add_noise(clean.astype(np.complex128), req.snr, rng=10_000 + req.seed)
    z = z / np.sqrt(np.mean(np.abs(z) ** 2))
    return z.astype(np.complex64), f"генератор, SNR {req.snr:+.0f} дБ"


# ---------------------------------------------------------------- итоги оценки
class EvaluationResults:
    """results/evaluation/test: метрики (metrics.json) и вероятности для матриц ошибок."""

    def __init__(self, part="test"):
        self.dir = out_dir(part)
        self.metrics = json.load(open(self.dir / "metrics.json", encoding="utf-8"))
        ds = self.dir / "data_size.json"            # опыт с объёмом данных: точность моделей приложения
        self.data_size = json.load(open(ds, encoding="utf-8")) if ds.exists() else None
        self.models = [m for m in MODEL_ORDER if m in self.metrics["models"]]
        self._y = self._snr = None
        self._pred = {}

    @staticmethod
    def available(part="test"):
        return (out_dir(part) / "metrics.json").exists()

    def by_snr(self, model, variant="ens_tta"):
        d = self.metrics["models"][model][variant]["by_snr"]
        return np.array([d[str(s)] for s in config.SNRS])

    def acc_at(self, model, snr, variant="ens"):
        """Точность модели на test при данном SNR разметки (ближайший уровень датасета)."""
        s = int(np.clip(round(snr / 2) * 2, config.SNRS[0], config.SNRS[-1]))
        return self.metrics["models"][model][variant]["by_snr"][str(s)]

    def app_acc_at(self, model, snr, sources=None):
        """Точность на test при данном SNR той модели, что загружена в приложение (без TTA, как в приложении).

        sources — Classifier.sources: если загружен чекпойнт APP_SUFFIX, точность берётся из
        data_size.json, иначе — основной ансамбль из metrics.json."""
        s = int(np.clip(round(snr / 2) * 2, config.SNRS[0], config.SNRS[-1]))
        use_app = (APP_SUFFIX and self.data_size is not None and model in self.data_size["models"]
                   and (sources is None or any(x.endswith(APP_SUFFIX) for x in sources.get(model, []))))
        if use_app:
            m = self.data_size["models"][model]["no_tta"][APP_DATA_STEP]
            if m is not None:
                return m["by_snr"][str(s)]
        return self.acc_at(model, snr)

    def has_probs(self):
        return (self.dir / "probs" / "labels.npy").exists()

    def confusion(self, model, snr_lo, snr_hi, variant="tta"):
        """Матрица ошибок (доли по строкам) ансамбля с TTA для SNR в [snr_lo, snr_hi]."""
        pdir = self.dir / "probs"
        if self._y is None:
            self._y, self._snr = np.load(pdir / "labels.npy"), np.load(pdir / "snrs.npy")
        if model not in self._pred:
            files = sorted(pdir.glob(f"{model}_s[0-9]_tta.npy"))
            self._pred[model] = np.mean([np.load(f) for f in files], axis=0).argmax(1)
        mask = (self._snr >= snr_lo) & (self._snr <= snr_hi)
        return confusion(self._pred[model], self._y, mask), int(mask.sum())
