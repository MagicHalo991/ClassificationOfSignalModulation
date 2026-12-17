"""Оценка обученных моделей.

Проверка скрипта на val:   py -m scripts.run_eval --part val
Итоговая оценка на test:   py -m scripts.run_eval --part test       (test — один раз)
Только пересчёт метрик и графиков по уже сохранённым вероятностям:
                           py -m scripts.run_eval --part test --analyze-only
Только новые модели (остальные вероятности не пересчитываются):
                           py -m scripts.run_eval --part test --models constellation_128 spectrogram_128

Опыт с объёмом данных (чекпойнты _f0010/_f0050/_f0200/_d4096/_e159, seed 0):
                           py -m scripts.run_eval --part test --data-size
  (прогоняет только чекпойнты без сохранённых вероятностей, затем data_size.md/.json/.png;
   с --analyze-only — только отчёт)

Результаты — results/evaluation/<часть>/: summary.md, metrics.json, графики, probs/.
"""

import argparse
import sys

from source.evaluate import analyze, analyze_data_size, available_runs, compute_probs, data_size_runs, out_dir


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser(description="Оценка моделей классификации модуляции")
    ap.add_argument("--part", choices=("val", "test"), default="val")
    ap.add_argument("--analyze-only", action="store_true", help="не прогонять модели, взять сохранённые вероятности")
    ap.add_argument("--models", nargs="+", help="прогнать только эти модели (новые), остальные вероятности не трогать")
    ap.add_argument("--data-size", action="store_true", help="опыт с объёмом данных (отдельный отчёт data_size.md)")
    args = ap.parse_args(argv)
    if args.data_size:
        if not args.analyze_only:
            pdir = out_dir(args.part) / "probs"
            todo = [(n, suf) for n, suf in data_size_runs() if not (pdir / f"{n}_s0{suf}_tta.npy").exists()]
            print(f"к прогону: {[n + '_s0' + suf for n, suf in todo] or 'нет, всё посчитано'}")
            for n, suf in todo:
                compute_probs(args.part, {n: [0]}, suffix=suf)
        analyze_data_size(args.part)
        return
    if args.models and not args.analyze_only:
        runs = available_runs()
        missing = [m for m in args.models if m not in runs]
        if missing:
            raise SystemExit(f"нет чекпойнтов: {missing}")
        done = [m for m in args.models if any((out_dir(args.part) / "probs").glob(f"{m}_s[0-9].npy"))]
        if args.part == "test" and done:
            raise SystemExit(f"вероятности на test для {done} уже посчитаны; для пересчёта метрик — --analyze-only")
        compute_probs(args.part, {m: runs[m] for m in args.models})
    elif not args.analyze_only:
        if args.part == "test" and (out_dir("test") / "run_info.json").exists():
            print("вероятности на test уже посчитаны; для пересчёта метрик — --analyze-only")
            return
        compute_probs(args.part)
    analyze(args.part)


if __name__ == "__main__":
    main()
