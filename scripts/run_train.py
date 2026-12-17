"""Обучение моделей.

Одна модель:     py -m scripts.run_train --model constellation --seed 0
Вся очередь:     py -m scripts.run_train --queue        (уже законченные запуски пропускаются)
Пробный запуск:  py -m scripts.run_train --model spectrogram --epochs 1
Опыт с объёмом данных (14 декабря):  py -m scripts.run_train --data-size
    1) доли train 1, 5, 20 % основного разбиения (100 % — уже обученные модели seed 0);
    2) контрольный запуск: созвездие на 1024 с тем же числом шагов, что на 4096;
    3) все 4096 на пару (config.use_data("4096")): четыре модели и fusion.
    Перед п. 3 очередь ждёт файл data/cache_4096/READY (ставится после проверки кэша).
Одна модель на 4096:  py -m scripts.run_train --data 4096 --model iq_raw

Порядок очереди: сначала по одному seed каждой модели (чтобы ранние результаты
были полными), затем объединённая модель и абляция, затем остальные seed.
"""

import argparse
import math
import sys
import time
import traceback

from source import config
from source.dataset import load_split
from source.train import is_finished, train

SINGLE = ("spectrogram", "scalogram", "constellation", config.IQ_MODEL)


def queue():
    q = [(m, 0) for m in SINGLE] + [("fusion", 0), ("constellation_1ch", 0)]
    for seed in config.SEEDS[1:]:
        q += [(m, seed) for m in SINGLE]
    q += [("fusion", s) for s in config.SEEDS[1:]]
    return q


FRACTIONS = (0.01, 0.05, 0.2)


def control_epochs():
    """Эпох на 1024, чтобы шагов было столько же, сколько за config.EPOCHS эпох на 4096."""
    n1024 = len(load_split(config.SPLIT_FILE)["train"])
    n4096 = len(load_split(config.DATA_4096_SPLIT)["train"])
    bs = config.BATCH_SIZE
    return round(config.EPOCHS * math.ceil(n4096 / bs) / math.ceil(n1024 / bs))


def data_size_queue():
    """Задания опыта: (модель, seed, доля, эпох или None, вариант данных)."""
    q = [(m, 0, f, None, "1024") for f in FRACTIONS for m in SINGLE]
    q.append(("constellation", 0, 1.0, control_epochs(), "1024"))
    q += [(m, 0, 1.0, None, "4096") for m in SINGLE + ("fusion",)]
    return q


def run_data_size():
    jobs = data_size_queue()
    ready = config.DATA_4096_CACHE / "READY"
    t0 = time.time()
    for i, (m, s, f, e, d) in enumerate(jobs, 1):
        if d == "4096" and not ready.exists():
            print(f"=== жду {ready} (кэш 4096 ещё не проверен) ...")
            while not ready.exists():
                time.sleep(60)
        config.use_data(d)
        label = f"{m} seed {s} доля {f:g} данные {d}" + (f" эпох {e}" if e else "")
        if is_finished(m, s, f, e):
            print(f"=== {i}/{len(jobs)} {label}: уже обучена, пропуск")
            continue
        print(f"=== {i}/{len(jobs)} {label}  (прошло {(time.time() - t0) / 3600:.2f} ч)")
        try:
            train(m, s, e, f)
        except Exception:  # noqa: BLE001 — одна упавшая модель не должна останавливать очередь
            traceback.print_exc()
            print(f"=== {label}: ОШИБКА, перехожу к следующей")
    config.use_data("1024")
    print(f"=== опыт с объёмом данных завершён за {(time.time() - t0) / 3600:.2f} ч")


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser(description="Обучение моделей классификации модуляции")
    ap.add_argument("--model", choices=config.ALL_MODELS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None, help="переопределить число эпох (для проверки)")
    ap.add_argument("--fraction", type=float, default=1.0, help="доля train (опыт с малым объёмом данных)")
    ap.add_argument("--queue", action="store_true", help="обучить все модели по очереди")
    ap.add_argument("--data", choices=config.DATA_VARIANTS, default="1024", help="вариант данных")
    ap.add_argument("--data-size", action="store_true", help="очередь опыта с объёмом данных")
    args = ap.parse_args(argv)
    if args.data_size:
        run_data_size()
        return
    config.use_data(args.data)

    if args.queue:
        jobs = queue()
        t0 = time.time()
        for i, (m, s) in enumerate(jobs, 1):
            if is_finished(m, s):
                print(f"=== {i}/{len(jobs)} {m} seed {s}: уже обучена, пропуск")
                continue
            print(f"=== {i}/{len(jobs)} {m} seed {s}  (прошло {(time.time() - t0) / 3600:.2f} ч)")
            try:
                train(m, s)
            except Exception:  # noqa: BLE001 — одна упавшая модель не должна останавливать очередь
                traceback.print_exc()
                print(f"=== {m} seed {s}: ОШИБКА, перехожу к следующей")
        print(f"=== очередь завершена за {(time.time() - t0) / 3600:.2f} ч")
        return
    if not args.model:
        ap.error("нужно --model или --queue")
    train(args.model, args.seed, args.epochs, args.fraction)


if __name__ == "__main__":
    main()
