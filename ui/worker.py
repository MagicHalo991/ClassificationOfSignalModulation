"""Вычисления в отдельном потоке: загрузка моделей, построение сигнала, представлений и классификация.

Пока идёт расчёт, новые запросы не копятся: выполняется только последний (ползунок SNR
можно двигать быстро, интерфейс не подвисает).
"""

import time
import traceback

import numpy as np
from PyQt6.QtCore import QObject, QThread, pyqtSignal, pyqtSlot

from source import config
from source.transforms import TRANSFORMS, normalize_power
from ui.data import APP_MODELS, APP_SUFFIX, TestSignals, make_signal


class _Worker(QObject):
    ready = pyqtSignal(str)                 # описание устройства
    failed = pyqtSignal(str)
    result = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.clf = None
        self.test = None

    @pyqtSlot()
    def load(self):
        try:
            import torch
            from source.inference import Classifier
            self.clf = Classifier(APP_MODELS, suffix=APP_SUFFIX)
            if TestSignals.available():
                self.test = TestSignals()
            dev = torch.cuda.get_device_name(0) if self.clf.dev.type == "cuda" else "CPU"
            self.compute_one(None)          # прогрев (cuDNN, первые вызовы)
            self.ready.emit(dev)
        except Exception:  # noqa: BLE001
            self.failed.emit(traceback.format_exc())

    def compute_one(self, req):
        """Один расчёт; req=None — прогрев на случайном шуме."""
        t0 = time.perf_counter()
        if req is None:
            z, info = (np.random.default_rng(0).standard_normal(1024) * (1 + 1j)).astype(np.complex64), ""
        else:
            z, info = make_signal(req, self.test)
        t_sig = time.perf_counter() - t0
        times = {"signal": t_sig}
        inputs = {}
        for name in config.ALL_REPRESENTATIONS:
            t = time.perf_counter()
            inputs[name] = TRANSFORMS[name](z)[None]
            times[name] = time.perf_counter() - t
        zn = normalize_power(z)
        inputs["iq_raw"] = np.stack([zn.real, zn.imag])[None].astype(np.float32)
        probs = self.clf.predict(inputs=inputs)
        times.update({f"model:{k}": v for k, v in self.clf.last_times.items()})
        return {"req": req, "z": z, "info": info, "images": {k: inputs[k][0] for k in config.ALL_REPRESENTATIONS},
                "probs": {k: v[0] for k, v in probs.items()}, "times": times}

    @pyqtSlot(object)
    def compute(self, req):
        try:
            self.result.emit(self.compute_one(req))
        except Exception:  # noqa: BLE001
            self.failed.emit(traceback.format_exc())


class Engine(QObject):
    """Интерфейс к фоновому потоку для окна."""

    ready = pyqtSignal(str)
    failed = pyqtSignal(str)
    result = pyqtSignal(object)
    _load = pyqtSignal()
    _compute = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.thread = QThread()
        self.worker = _Worker()
        self.worker.moveToThread(self.thread)
        self._load.connect(self.worker.load)
        self._compute.connect(self.worker.compute)
        self.worker.ready.connect(self._on_ready)
        self.worker.failed.connect(self._on_failed)
        self.worker.result.connect(self._on_result)
        self.busy = True
        self.pending = None
        self.loaded = False
        self.thread.start()
        self._load.emit()

    @property
    def sources(self):
        """{модель: [загруженные чекпойнты]} — после загрузки."""
        return self.worker.clf.sources if self.worker.clf is not None else {}

    @property
    def test(self):
        return self.worker.test

    def request(self, req):
        if self.busy:
            self.pending = req              # выполнится после текущего, промежуточные отбрасываются
            return
        self.busy = True
        self._compute.emit(req)

    def _next(self):
        self.busy = False
        if self.pending is not None:
            req, self.pending = self.pending, None
            self.request(req)

    def _on_ready(self, dev):
        self.loaded = True
        self.ready.emit(dev)
        self._next()

    def _on_failed(self, msg):
        self.failed.emit(msg)
        self._next()

    def _on_result(self, res):
        self.result.emit(res)
        self._next()

    def stop(self):
        self.thread.quit()
        self.thread.wait(3000)
