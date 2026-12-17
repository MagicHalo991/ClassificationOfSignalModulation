"""Построение стратифицированного разбиения train/val/test и сохранение в SPLIT_FILE.

Запуск из корня проекта:
    py -m scripts.make_split               # основное: 1024 на пару, 70/15/15
    py -m scripts.make_split --data 4096   # опыт с объёмом данных: все сигналы,
                                           # val/test — из основного разбиения, остальное — train
"""

import argparse

import numpy as np

from source import config
from source.dataset import load_labels, load_split, make_split, make_split_full, save_split


def main(argv=None):
    ap = argparse.ArgumentParser(description="Разбиение train/val/test")
    ap.add_argument("--data", choices=config.DATA_VARIANTS, default="1024")
    args = ap.parse_args(argv)

    print(f"Чтение меток из {config.RAW_FILE} ...")
    labels, snrs = load_labels(config.RAW_FILE)
    if args.data == "1024":
        split = make_split(labels, snrs, config.SAMPLES_PER_CELL, config.SPLIT_FRACTIONS, config.SEED)
    else:
        base = load_split(config.SPLIT_FILE)          # основное разбиение (до переключения)
        config.use_data(args.data)
        split = make_split_full(base, labels, snrs)
        for part in ("val", "test"):                  # проверка: те же сигналы
            assert np.array_equal(split[part], np.sort(base["indices"][base[part]])), part
        assert not np.intersect1d(split["train"], np.concatenate([split["val"], split["test"]])).size
    save_split(split, config.SPLIT_FILE)

    n_cells = len(np.unique(split["labels"])) * len(np.unique(split["snrs"]))
    print(f"Сохранено: {config.SPLIT_FILE}")
    print(f"Ячеек (класс, SNR): {n_cells}")
    print(f"Всего выбрано: {len(split['indices'])}")
    for part in ("train", "val", "test"):
        n = len(split[part])
        print(f"  {part:5s}: {n:7d}  ({n / n_cells:.1f} на ячейку)")


if __name__ == "__main__":
    main()
