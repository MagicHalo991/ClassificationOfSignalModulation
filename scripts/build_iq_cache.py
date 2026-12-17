"""Кэш исходных I/Q-отсчётов для эталонной модели: data/cache/iq_raw.npy.

float16 (N, 2, 1024): каналы I и Q, мощность каждого сигнала нормирована к 1
(та же normalize_power, что перед построением изображений). Строки — в порядке
split["indices"], как у кэша изображений.
Запуск из корня проекта:  py -m scripts.build_iq_cache [--data 4096]
"""

import argparse
import time

import h5py
import numpy as np

from source import config
from source.dataset import load_split, read_signals
from source.transforms import normalize_power

READ_CHUNK = 8192


def main(argv=None):
    ap = argparse.ArgumentParser(description="Кэш исходных I/Q")
    ap.add_argument("--data", choices=config.DATA_VARIANTS, default="1024")
    config.use_data(ap.parse_args(argv).data)
    config.IQ_CACHE.parent.mkdir(parents=True, exist_ok=True)
    indices = load_split(config.SPLIT_FILE)["indices"]
    n = len(indices)
    out_path = config.IQ_CACHE
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16,
                                    shape=(n, 2, config.SIGNAL_LEN))
    t0 = last = time.perf_counter()
    with h5py.File(config.RAW_FILE, "r") as h5:
        for start in range(0, n, READ_CHUNK):
            z = read_signals(h5, indices[start:start + READ_CHUNK])
            z = np.stack([normalize_power(s) for s in z])
            out[start:start + len(z), 0] = z.real
            out[start:start + len(z), 1] = z.imag
            now = time.perf_counter()
            if now - last >= 10 or start + READ_CHUNK >= n:
                done = min(start + READ_CHUNK, n)
                print(f"  iq_raw: {done}/{n} ({100 * done / n:5.1f}%), {done / (now - t0):.0f} сигн./с", flush=True)
                last = now
    out.flush()
    del out
    print(f"-> {out_path} ({time.perf_counter() - t0:.0f} с)")


if __name__ == "__main__":
    main()
