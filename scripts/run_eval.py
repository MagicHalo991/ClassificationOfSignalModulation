"""Оценка обученных моделей.

Проверка скрипта на val:   py -m scripts.run_eval --part val
Итоговая оценка на test:   py -m scripts.run_eval --part test       (test — один раз)
Только пересчёт метрик и графиков по уже сохранённым вероятностям:
                           py -m scripts.run_eval --part test --analyze-only

Результаты — results/evaluation/<часть>/: summary.md, metrics.json, графики, probs/.
"""

import argparse
import sys

from source.evaluate import analyze, compute_probs, out_dir


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser(description="Оценка моделей классификации модуляции")
    ap.add_argument("--part", choices=("val", "test"), default="val")
    ap.add_argument("--analyze-only", action="store_true", help="не прогонять модели, взять сохранённые вероятности")
    args = ap.parse_args(argv)
    if not args.analyze_only:
        if args.part == "test" and (out_dir("test") / "run_info.json").exists():
            print("вероятности на test уже посчитаны; для пересчёта метрик — --analyze-only")
            return
        compute_probs(args.part)
    analyze(args.part)


if __name__ == "__main__":
    main()
