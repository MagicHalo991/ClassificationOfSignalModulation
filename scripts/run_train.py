"""Обучение моделей.

Одна модель:     py -m scripts.run_train --model constellation --seed 0
Вся очередь:     py -m scripts.run_train --queue        (уже законченные запуски пропускаются)
Пробный запуск:  py -m scripts.run_train --model spectrogram --epochs 1

Порядок очереди: сначала по одному seed каждой модели (чтобы ранние результаты
были полными), затем объединённая модель и абляция, затем остальные seed.
"""

import argparse
import sys
import time
import traceback

from source import config
from source.train import is_finished, train

SINGLE = ("spectrogram", "scalogram", "constellation", config.IQ_MODEL)


def queue():
    q = [(m, 0) for m in SINGLE] + [("fusion", 0), ("constellation_1ch", 0)]
    for seed in config.SEEDS[1:]:
        q += [(m, seed) for m in SINGLE]
    q += [("fusion", s) for s in config.SEEDS[1:]]
    return q


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser(description="Обучение моделей классификации модуляции")
    ap.add_argument("--model", choices=config.ALL_MODELS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None, help="переопределить число эпох (для проверки)")
    ap.add_argument("--fraction", type=float, default=1.0, help="доля train (опыт с малым объёмом данных)")
    ap.add_argument("--queue", action="store_true", help="обучить все модели по очереди")
    args = ap.parse_args(argv)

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
