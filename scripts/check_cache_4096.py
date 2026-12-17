"""Проверка кэша варианта «4096» по основному кэшу и пометка его готовым (data/cache_4096/READY).

Каждый сигнал основного разбиения (1024 на пару: train, val, test) есть и в варианте 4096,
где строка кэша = номер сигнала в HDF5. Его изображения и I/Q в обоих кэшах должны совпадать
бит в бит. Дополнительно — что в новом кэше нет пустых строк в конце (запись прошла до конца).

Запуск из корня проекта:  py -m scripts.check_cache_4096
"""

import sys

import numpy as np

from source import config
from source.dataset import load_split

REPS = ("spectrogram", "scalogram", "constellation", "iq_density", "iq_raw")
CHUNK = 65_536


def main():
    base = load_split(config.SPLIT_FILE)
    rows = base["indices"]                        # строки нового кэша = номера сигналов
    n_full = len(load_split(config.DATA_4096_SPLIT)["indices"])
    ok = True
    for rep in REPS:
        old = np.load(config.CACHE_DIR / f"{rep}.npy", mmap_mode="r")
        new = np.load(config.DATA_4096_CACHE / f"{rep}.npy", mmap_mode="r")
        if new.shape[0] != n_full or new.shape[1:] != old.shape[1:]:
            print(f"{rep}: форма {new.shape}, ожидалась ({n_full}, {old.shape[1:]})")
            ok = False
            continue
        bad = sum(int(np.any(old[s:s + CHUNK] != new[rows[s:s + CHUNK]], axis=tuple(range(1, old.ndim))).sum())
                  for s in range(0, len(rows), CHUNK))
        tail_empty = not np.any(new[-1000:])
        print(f"{rep:14s} несовпадающих строк: {bad} из {len(rows)}; последние 1000 строк "
              f"{'ПУСТЫЕ' if tail_empty else 'заполнены'}")
        ok &= bad == 0 and not tail_empty
    if ok:
        (config.DATA_4096_CACHE / "READY").write_text("проверено scripts.check_cache_4096\n", encoding="utf-8")
        print(f"Кэш в порядке -> {config.DATA_4096_CACHE / 'READY'}")
    else:
        print("Кэш НЕ прошёл проверку, READY не создан")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
