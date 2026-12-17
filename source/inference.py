"""Классификация произвольных сигналов обученными моделями (для приложения и проверок).

    clf = Classifier()                       # все модели, все seed (ансамбль)
    clf = Classifier(suffix="_d4096")        # модели, обученные на всех 4096 сигналах пары (seed 0)
    probs = clf.predict(signals)             # {модель: (N, 24) вероятности}

signals — комплексный массив (N, 1024). Представления считаются так же, как кэш
для обучения (source.transforms), I/Q — с нормировкой мощности, как iq_raw.npy.
"""

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from source import config
from source.evaluate import MODEL_ORDER, available_runs, load_model
from source.train import _tta_views, normalize
from source.transforms import get_transform, normalize_power


def _images(z, names):
    return [get_transform(n)(z) for n in names]     # список: размеры бывают 64 и 128


def compute_inputs(signals, channels, workers=None):
    """{канал: массив} для набора сигналов: uint8 (N, H, W) для изображений, float32 (N, 2, 1024) для I/Q."""
    signals = np.asarray(signals)
    out = {}
    if "iq_raw" in channels:
        z = np.stack([normalize_power(s) for s in signals])
        out["iq_raw"] = np.stack([z.real, z.imag], 1).astype(np.float32)
    names = [c for c in config.CACHE_REPRESENTATIONS if c in channels]
    if names:
        if workers == 1 or len(signals) < 64:
            imgs = [_images(s, names) for s in signals]
        else:
            with ProcessPoolExecutor(workers) as ex:
                imgs = list(ex.map(_images, signals, [names] * len(signals), chunksize=32))
        for i, n in enumerate(names):
            out[n] = np.stack([im[i] for im in imgs])
    return out


class Classifier:
    """Ансамбли обученных моделей: вероятности классов усредняются по seed.

    suffix — вариант чекпойнтов (например "_d4096": обучены на всех 4096 сигналах пары, один seed).
    Если для модели такого чекпойнта нет, берётся основной ансамбль; что загружено — в self.sources.
    """

    def __init__(self, models=None, device=None, suffix=""):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        runs = available_runs()
        self.models = {}
        self.sources = {}            # {модель: [имя чекпойнта, ...]}
        for name in models or MODEL_ORDER:
            seeds = [s for s in range(10) if suffix and (config.CHECKPOINT_DIR / f"{name}_s{s}{suffix}.pt").exists()]
            suf = suffix if seeds else ""
            seeds = seeds or runs.get(name, [])
            if not seeds:
                continue
            self.models[name] = []
            self.sources[name] = []
            for seed in seeds:
                model, ck = load_model(name, seed, self.dev, suf)
                self.models[name].append((model, ck["norms"], [(k, tuple(c)) for k, c in ck["groups"]]))
                self.sources[name].append(f"{name}_s{seed}{suf}")
        self.last_times = {}         # время последнего predict по моделям, с (все seed, на устройстве)

    def channels(self):
        return {c for runs in self.models.values() for _, _, groups in runs for _, ch in groups for c in ch}

    @torch.no_grad()
    def predict(self, signals=None, inputs=None, tta=False, bs=1024, workers=None):
        """{модель: (N, 24) вероятности}. Можно передать готовые inputs (compute_inputs)."""
        if inputs is None:
            inputs = compute_inputs(signals, self.channels(), workers)
        n = len(next(iter(inputs.values())))
        res = {}
        for name, runs in self.models.items():
            t0 = time.perf_counter()
            acc = np.zeros((n, config.NUM_CLASSES))
            for model, norms, groups in runs:
                for s in range(0, n, bs):
                    xs = []
                    for kind, ch in groups:
                        arr = np.stack([inputs[c][s:s + bs] for c in ch], 1) if kind == "image" \
                            else inputs["iq_raw"][s:s + bs]
                        xs.append(torch.from_numpy(arr).to(self.dev))
                    views = _tta_views(xs, groups) if tta else [xs]
                    p = 0
                    for v in views:
                        inp = [normalize(x, kind, *norms[i]) for i, (x, (kind, _)) in enumerate(zip(v, groups))]
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
                            logits = model(inp if len(inp) > 1 else inp[0])
                        p = p + logits.float().softmax(1)
                    acc[s:s + bs] += (p / len(views)).cpu().numpy()
            res[name] = acc / len(runs)
            self.last_times[name] = time.perf_counter() - t0
        return res
