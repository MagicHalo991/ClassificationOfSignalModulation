"""Проверка генератора: насколько сгенерированные сигналы похожи на RadioML для обученных моделей.

Для каждого класса и SNR генерируется --count сигналов, их классифицируют ансамбли моделей
(без TTA). Точность сравнивается с точностью тех же моделей на test (по сохранённым
вероятностям results/evaluation/test/probs). Если генератор похож на датасет, точности близки.

    py -m scripts.validate_generator                    # стиль "dataset"
    py -m scripts.validate_generator --style textbook   # учебные AM/FM — для сравнения

Результат — results/validation/generator_<стиль>.md и .json.
"""

import argparse
import json
import sys
import time

import numpy as np

from source import config
from source.evaluate import load_probs
from source.generator import generate_batch
from source.inference import Classifier

SNRS = (-10, -4, 0, 4, 10, 20, 30)
HIGH = 10


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=200, help="сигналов на пару (класс, SNR)")
    ap.add_argument("--style", choices=("dataset", "textbook"), default="dataset")
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args(argv)

    t0 = time.time()
    sig, y, snr = [], [], []
    for c, name in enumerate(config.CLASSES):
        for i, s in enumerate(SNRS):
            sig.append(generate_batch(name, s, args.count, seed=args.seed + 1000 * c + i, style=args.style))
            y += [c] * args.count
            snr += [s] * args.count
    sig, y, snr = np.concatenate(sig), np.array(y), np.array(snr)
    print(f"сгенерировано {len(y)} сигналов, {time.time() - t0:.0f} с")
    probs = Classifier().predict(sig)
    print(f"классифицировано, {time.time() - t0:.0f} с")

    ty, tsnr, tprobs = load_probs("test")
    res = {"style": args.style, "count": args.count, "snrs": SNRS, "models": {}}
    for m, p in probs.items():
        gp, tp = p.argmax(1), tprobs[m]["ens"].argmax(1)
        r = {"by_snr": {}, "by_class_high": {}}
        for s in SNRS:
            r["by_snr"][s] = [float((gp[snr == s] == y[snr == s]).mean()),
                              float((tp[tsnr == s] == ty[tsnr == s]).mean())]
        hi, thi = snr >= HIGH, tsnr >= HIGH
        for c, name in enumerate(config.CLASSES):
            g = gp[hi & (y == c)]
            r["by_class_high"][name] = [float((g == c).mean()), float((tp[thi & (ty == c)] == c).mean()),
                                        config.CLASSES[np.bincount(g, minlength=config.NUM_CLASSES).argmax()]]
        res["models"][m] = r

    out = config.RESULTS_DIR / "validation"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"generator_{args.style}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    models = list(res["models"])
    L = [f"# Проверка генератора (стиль {args.style}, {args.count} сигналов на пару класс×SNR)", "",
         "Точность ансамблей без TTA, %: сгенерированные / test.", "",
         "| SNR | " + " | ".join(f"`{m}`" for m in models) + " |", "|---|" + "---|" * len(models)]
    for s in SNRS:
        L.append(f"| {s:+d} | " + " | ".join(
            f"{res['models'][m]['by_snr'][s][0] * 100:.0f} / {res['models'][m]['by_snr'][s][1] * 100:.0f}"
            for m in models) + " |")
    L += ["", f"## По классам при SNR ≥ +{HIGH}: сгенерированные / test (чаще всего предсказанный класс)", "",
          "| Класс | " + " | ".join(f"`{m}`" for m in models) + " |", "|---|" + "---|" * len(models)]
    for name in config.CLASSES:
        cells = []
        for m in models:
            g, t, top = res["models"][m]["by_class_high"][name]
            cells.append(f"{g * 100:.0f} / {t * 100:.0f}" + ("" if top == name else f" ({top})"))
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    (out / f"generator_{args.style}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
