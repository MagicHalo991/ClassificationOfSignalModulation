"""Оценка обученных моделей (план — docs/models.md, раздел 7).

Два шага:
1. compute_probs — прогон чекпойнтов по части разбиения (обычно test, один раз):
   вероятности классов для каждой модели и seed, без TTA и с TTA. Сохраняются в
   results/evaluation/<часть>/probs/, дальше все расчёты идут по этим файлам.
2. analyze — метрики, ансамбли, критерий Мак-Немара, таблицы и графики.
"""

import itertools
import json
import time

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from source import config
from source.dataset import load_split
from source.models import build_model
from source.train import PartData, predict

# Порядок моделей в таблицах и на графиках
MODEL_ORDER = (config.IQ_MODEL, "fusion", "constellation", "constellation_1ch",
               "spectrogram", "scalogram") + config.HIRES_MODELS
# Опыты с одним seed: сравниваются со своей основной моделью (тот же seed, с TTA), а не со всеми
SIDE_PAIRS = (("constellation", "constellation_1ch"),
              ("constellation_128", "constellation"), ("spectrogram_128", "spectrogram"))
MAIN_VARIANT = "ens_tta"          # ансамбль seed + TTA — основной вариант для графиков и сравнений
HIGH_SNR = 10


def out_dir(part):
    return config.RESULTS_DIR / "evaluation" / part


def available_runs():
    """{модель: [seed, ...]} по имеющимся чекпойнтам."""
    runs = {}
    for name in MODEL_ORDER:
        seeds = [s for s in range(10) if (config.CHECKPOINT_DIR / f"{name}_s{s}.pt").exists()]
        if seeds:
            runs[name] = seeds
    return runs


def load_model(name, seed, dev, suffix=""):
    ck = torch.load(config.CHECKPOINT_DIR / f"{name}_s{seed}{suffix}.pt", map_location="cpu", weights_only=False)
    model = build_model(name)
    model.load_state_dict(ck["state_dict"])
    return model.to(dev).eval(), ck


# ---------------------------------------------------------------- шаг 1: вероятности
def compute_probs(part="test", runs=None, log=print, suffix=""):
    """Вероятности классов для всех чекпойнтов на части part; файлы probs/<модель>_s<seed><suffix>[_tta].npy.

    suffix — опыт с объёмом данных (_f0010, _d4096, _e159 ...): сигналы test те же, что в основном
    разбиении, поэтому входы берутся из основного кэша в его порядке (labels.npy общий).
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = load_split()
    pdir = out_dir(part) / "probs"
    pdir.mkdir(parents=True, exist_ok=True)
    np.save(pdir / "labels.npy", split["labels"][split[part]].astype(np.int64))
    np.save(pdir / "snrs.npy", split["snrs"][split[part]].astype(np.int64))
    runs = runs or available_runs()
    info = out_dir(part) / "run_info.json"
    old = json.load(open(info, encoding="utf-8")) if info.exists() else {}
    meta = {"part": part, "runs": dict(old.get("runs", {})), "started": old.get("started"),
            "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
    if meta["started"] is None:
        meta["started"] = meta["updated"]
    for name, seeds in runs.items():
        t0 = time.time()
        data = PartData(name, part, split, dev)
        log(f"[{name}] {part}: {len(data)} сигналов, загрузка {time.time() - t0:.0f} с")
        for seed in seeds:
            model, ck = load_model(name, seed, dev, suffix)
            if [tuple(g[1]) for g in ck["groups"]] != [tuple(g[1]) for g in data.groups]:
                raise RuntimeError(f"{name}_s{seed}: входы чекпойнта {ck['groups']} не совпадают с {data.groups}")
            for tta in (False, True):
                t1 = time.time()
                probs = predict(model, data, ck["norms"], dev, tta=tta).exp().cpu().numpy()
                tag = f"{name}_s{seed}{suffix}{'_tta' if tta else ''}"
                np.save(pdir / f"{tag}.npy", probs.astype(np.float32))
                acc = (probs.argmax(1) == data.y.cpu().numpy()).mean()
                log(f"  {tag}: точность {acc * 100:.2f}%  ({time.time() - t1:.0f} с)")
            meta["runs"][f"{name}_s{seed}{suffix}"] = {"epoch": ck["epoch"], "val_acc": ck["val_acc"]}
            del model
        del data
        torch.cuda.empty_cache()
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(meta, open(info, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def load_probs(part):
    """labels, snrs, {модель: {вариант: вероятности}}.

    Варианты: s<seed>, s<seed>_tta (отдельные запуски), ens, ens_tta (среднее вероятностей по seed).
    У модели с одним seed ансамбль совпадает с единственным запуском.
    """
    pdir = out_dir(part) / "probs"
    y, snr = np.load(pdir / "labels.npy"), np.load(pdir / "snrs.npy")
    out = {}
    for name in MODEL_ORDER:
        files = sorted(pdir.glob(f"{name}_s[0-9].npy")) + sorted(pdir.glob(f"{name}_s[0-9]_tta.npy"))
        if not files:
            continue
        v = {f.stem[len(name) + 1:]: np.load(f) for f in files}
        for suf in ("", "_tta"):
            seeds = [k for k in v if k.startswith("s") and k.endswith(suf) and (suf or "_tta" not in k)]
            v["ens" + suf] = np.mean([v[k] for k in seeds], axis=0)
        out[name] = v
    return y, snr, out


# ---------------------------------------------------------------- шаг 2: метрики
def metrics(pred, y, snr):
    """Точность, macro F1, точность по SNR, средняя при SNR ≥ 0 и ≥ +10, по классам при SNR ≥ +10."""
    ok = pred == y
    by_snr = {int(s): float(ok[snr == s].mean()) for s in config.SNRS}
    hi = snr >= HIGH_SNR
    return {
        "acc": float(ok.mean()),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "acc_snr_ge0": float(np.mean([by_snr[s] for s in config.SNRS if s >= 0])),
        "acc_snr_ge10": float(np.mean([by_snr[s] for s in config.SNRS if s >= HIGH_SNR])),
        "macro_f1_snr_ge10": float(f1_score(y[hi], pred[hi], average="macro")),
        "by_snr": by_snr,
        "by_class_snr_ge10": [float(ok[hi & (y == c)].mean()) for c in range(config.NUM_CLASSES)],
    }


def confusion(pred, y, mask):
    """Матрица ошибок (строки — истинный класс, доли по строке)."""
    cm = np.zeros((config.NUM_CLASSES, config.NUM_CLASSES), np.int64)
    np.add.at(cm, (y[mask], pred[mask]), 1)
    return cm / cm.sum(1, keepdims=True).clip(min=1)


def mcnemar(ok_a, ok_b):
    """Точный критерий Мак-Немара: b — права только A, c — права только B."""
    b = int((ok_a & ~ok_b).sum())
    c = int((~ok_a & ok_b).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, float(p)


def holm(pvalues):
    """Поправка Холма на множественные сравнения."""
    order = np.argsort(pvalues)
    m = len(pvalues)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = run
    return adj.tolist()


def analyze(part="test", log=print):
    """Метрики всех вариантов, сравнения, таблицы и графики в results/evaluation/<part>/."""
    od = out_dir(part)
    y, snr, probs = load_probs(part)
    res = {"part": part, "n": int(len(y)), "models": {}}
    preds = {}
    for name, variants in probs.items():
        r = {k: metrics(p.argmax(1), y, snr) for k, p in variants.items()}
        preds[name] = {k: p.argmax(1) for k, p in variants.items()}
        # среднее и разброс по seed (отдельные запуски)
        for suf in ("", "_tta"):
            keys = [k for k in variants if k.startswith("s") and k.endswith(suf) and (suf or "_tta" not in k)]
            for m in ("acc", "macro_f1", "acc_snr_ge0", "acc_snr_ge10"):
                vals = [r[k][m] for k in keys]
                r.setdefault("seed_mean" + suf, {})[m] = float(np.mean(vals))
                r.setdefault("seed_std" + suf, {})[m] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            r.setdefault("seed_mean" + suf, {})["n_seeds"] = len(keys)
        res["models"][name] = r

    # критерий Мак-Немара: основной вариант, все SNR и SNR ≥ +10
    side = {"constellation_1ch"} | set(config.HIRES_MODELS)
    main = [m for m in MODEL_ORDER if m in preds and m not in side]
    comps = []
    for subset, mask in (("all", np.ones_like(y, bool)), (f"snr_ge{HIGH_SNR}", snr >= HIGH_SNR)):
        pairs = [(a, b, MAIN_VARIANT) for a, b in itertools.combinations(main, 2)]
        for a, b in SIDE_PAIRS:              # абляция и опыт 128x128: один seed против того же seed, с TTA
            if a in preds and b in preds:
                pairs.append((a, b, "s0_tta"))
        rows = []
        for a, b, var in pairs:
            ka = var if var in preds[a] else MAIN_VARIANT
            ok_a = preds[a][ka][mask] == y[mask]
            ok_b = preds[b][var][mask] == y[mask]
            n_b, n_c, p = mcnemar(ok_a, ok_b)
            rows.append({"a": a, "b": b, "variant": var, "subset": subset, "only_a": n_b, "only_b": n_c,
                         "diff_pp": (ok_a.mean() - ok_b.mean()) * 100, "p": p})
        for row, pa in zip(rows, holm([r["p"] for r in rows])):
            row["p_holm"] = pa
        comps += rows
    res["mcnemar"] = comps

    hi = snr >= HIGH_SNR
    res["confusion_snr_ge10"] = {n: confusion(preds[n][MAIN_VARIANT], y, hi).tolist() for n in preds}
    json.dump(res, open(od / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    (od / "summary.md").write_text(summary_markdown(res), encoding="utf-8")
    plots(res, od)
    log(f"готово: {od}")
    return res


# ---------------------------------------------------------------- отчёт
def _pct(x):
    return f"{x * 100:.1f}".replace(".", ",")


def summary_markdown(res):
    L = [f"# Оценка на {res['part']}: {res['n']} сигналов", ""]
    L += ["## Основной вариант: ансамбль seed + TTA", "",
          "| Модель | seed | accuracy | macro F1 | SNR ≥ 0 | SNR ≥ +10 | macro F1, SNR ≥ +10 |",
          "|---|---|---|---|---|---|---|"]
    for n, r in res["models"].items():
        m = r[MAIN_VARIANT]
        L.append(f"| `{n}` | {r['seed_mean']['n_seeds']} | {_pct(m['acc'])} | {_pct(m['macro_f1'])} | "
                 f"{_pct(m['acc_snr_ge0'])} | {_pct(m['acc_snr_ge10'])} | {_pct(m['macro_f1_snr_ge10'])} |")
    L += ["", "## Вклад ансамбля и TTA (accuracy по всем SNR / при SNR ≥ +10)", "",
          "| Модель | один seed (среднее ± откл.) | + TTA | ансамбль | ансамбль + TTA |", "|---|---|---|---|---|"]
    for n, r in res["models"].items():
        sm, ss, st = r["seed_mean"], r["seed_std"], r["seed_mean_tta"]
        L.append(f"| `{n}` | {_pct(sm['acc'])} ± {f"{ss['acc'] * 100:.2f}".replace(".", ",")} / {_pct(sm['acc_snr_ge10'])} | "
                 f"{_pct(st['acc'])} / {_pct(st['acc_snr_ge10'])} | "
                 f"{_pct(r['ens']['acc'])} / {_pct(r['ens']['acc_snr_ge10'])} | "
                 f"{_pct(r['ens_tta']['acc'])} / {_pct(r['ens_tta']['acc_snr_ge10'])} |")
    L += ["", "## Попарное сравнение (точный критерий Мак-Немара, поправка Холма)", "",
          "«Только A» — сигналы, на которых права только первая модель.", "",
          "| Сигналы | A | B | только A | только B | A − B, п.п. | p (Холм) |", "|---|---|---|---|---|---|---|"]
    for c in res["mcnemar"]:
        sub = "все" if c["subset"] == "all" else f"SNR ≥ +{HIGH_SNR}"
        p = c["p_holm"]
        ps = "< 1e-10" if p < 1e-10 else f"{p:.2g}"
        L.append(f"| {sub} | `{c['a']}` | `{c['b']}` | {c['only_a']} | {c['only_b']} | "
                 f"{c['diff_pp']:+.2f} | {ps} |".replace(".", ","))
    L += ["", f"## Точность по классам при SNR ≥ +{HIGH_SNR} (ансамбль + TTA), %", "",
          "| Класс | " + " | ".join(f"`{n}`" for n in res["models"]) + " |",
          "|---|" + "---|" * len(res["models"])]
    for c, cname in enumerate(config.CLASSES):
        L.append(f"| {cname} | " + " | ".join(_pct(r[MAIN_VARIANT]["by_class_snr_ge10"][c])
                                             for r in res["models"].values()) + " |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- графики
# Категориальная палитра (фиксированный порядок слотов); эталон — серый пунктир.
COLORS = {"fusion": "#257de0", "constellation": "#f47230", "constellation_1ch": "#00b894",
          "spectrogram": "#f2a600", "scalogram": "#ee7fac", config.IQ_MODEL: "#4d4d4d",
          "constellation_128": "#a8430f", "spectrogram_128": "#9a6a00"}   # 128x128 — темнее, штрихпунктир
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plots(res, od):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(res["models"])
    # 1. точность от SNR
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    _style(ax)
    for n in names:
        acc = [res["models"][n][MAIN_VARIANT]["by_snr"][s] for s in config.SNRS]
        ref = n == config.IQ_MODEL
        ax.plot(config.SNRS, np.array(acc) * 100, color=COLORS[n], linewidth=2,
                linestyle="--" if ref else ("-." if n in config.HIRES_MODELS else "-"), marker="o", markersize=3.5,
                label=f"{n} (эталон, I/Q)" if ref else n)
    ax.axhline(100 / config.NUM_CLASSES, color=TEXT2, linewidth=1, linestyle=":")
    ax.text(config.SNRS[-1], 100 / config.NUM_CLASSES + 1.5, "случайное угадывание", color=TEXT2,
            fontsize=8, ha="right")
    ax.set_xlabel("SNR по разметке датасета, дБ", color=TEXT)
    ax.set_ylabel("Точность, %", color=TEXT)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(-20, 31, 5))
    ax.set_title(f"Точность от SNR на {res['part']} (ансамбль 3 seed + TTA)", color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(od / "accuracy_vs_snr.png")
    plt.close(fig)

    # 2. матрицы ошибок при SNR ≥ +10
    for n in names:
        cm = np.array(res["confusion_snr_ge10"][n]) * 100
        fig, ax = plt.subplots(figsize=(8.5, 7.5), dpi=150)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        k = config.NUM_CLASSES
        ax.set_xticks(range(k), config.CLASSES, rotation=90, fontsize=8)
        ax.set_yticks(range(k), config.CLASSES, fontsize=8)
        for i in range(k):
            for j in range(k):
                if cm[i, j] >= 5:
                    ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=6,
                            color="white" if cm[i, j] > 55 else TEXT)
        ax.set_xlabel("Предсказанный класс", color=TEXT)
        ax.set_ylabel("Истинный класс", color=TEXT)
        acc = res["models"][n][MAIN_VARIANT]["acc_snr_ge10"]
        ax.set_title(f"{n}: матрица ошибок при SNR ≥ +{HIGH_SNR} дБ, % по строке "
                     f"(точность {acc * 100:.1f}%)", color=TEXT, fontsize=10, loc="left")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        fig.tight_layout()
        fig.savefig(od / f"confusion_{n}.png")
        plt.close(fig)

    # 3. точность по классам при SNR ≥ +10: модели × классы
    mat = np.array([res["models"][n][MAIN_VARIANT]["by_class_snr_ge10"] for n in names]) * 100
    fig, ax = plt.subplots(figsize=(11, 3.6), dpi=150)
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(config.NUM_CLASSES), config.CLASSES, rotation=90, fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=9)
    for i in range(len(names)):
        for j in range(config.NUM_CLASSES):
            ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if mat[i, j] > 55 else TEXT)
    ax.set_title(f"Точность по классам при SNR ≥ +{HIGH_SNR} дБ, % (ансамбль + TTA)",
                 color=TEXT, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(od / "accuracy_by_class.png")
    plt.close(fig)


# ---------------------------------------------------------------- опыт с объёмом данных
# Шаги по объёму train (seed 0): доля основного train (1024 сигнала на пару класс-SNR, из них 717 в train)
# или расширенное разбиение — все 4096 на пару (3789 в train, в 5,28 раза больше; val и test те же).
# "" — основная модель (100 %), её вероятности уже есть.
DATA_STEPS = (("_f0010", "1 %", 0.01), ("_f0050", "5 %", 0.05), ("_f0200", "20 %", 0.2),
              ("", "100 %", 1.0), ("_d4096", "4096 (×5,3)", 2364336 / 447408))
DATA_MODELS = (config.IQ_MODEL, "fusion", "constellation", "spectrogram", "scalogram")
DATA_CONTROL = ("constellation", "_e159")   # 159 эпох на 1024: столько же шагов, сколько у _d4096
DATA_COMPARE = ((1, 3), (3, 4))              # пары шагов для критерия Мак-Немара: 5 % против 100 %, 100 % против 4096


def data_size_runs():
    """[(модель, суффикс)] — все чекпойнты опыта с объёмом данных, которые есть на диске (seed 0)."""
    runs = [(n, suf) for n in DATA_MODELS for suf, _, _ in DATA_STEPS if suf]
    runs.append(DATA_CONTROL)
    return [(n, suf) for n, suf in runs if (config.CHECKPOINT_DIR / f"{n}_s0{suf}.pt").exists()]


def analyze_data_size(part="test", log=print):
    """Точность от объёма train (seed 0 + TTA, как и у одиночных опытов) -> data_size.md/.json/.png."""
    od = out_dir(part)
    pdir = od / "probs"
    y, snr = np.load(pdir / "labels.npy"), np.load(pdir / "snrs.npy")
    hi = snr >= HIGH_SNR

    def get(name, suf, tta=True):
        f = pdir / f"{name}_s0{suf}{'_tta' if tta else ''}.npy"
        return np.load(f).argmax(1) if f.exists() else None

    res = {"part": part, "steps": [s[1] for s in DATA_STEPS], "models": {}, "mcnemar": []}
    rows = []
    for name in DATA_MODELS:
        preds = [get(name, suf) for suf, _, _ in DATA_STEPS]
        r = {"tta": [metrics(p, y, snr) if p is not None else None for p in preds],
             "no_tta": [metrics(p, y, snr) if p is not None else None
                        for p in (get(name, suf, False) for suf, _, _ in DATA_STEPS)]}
        res["models"][name] = r
        for i, j in DATA_COMPARE:
            if preds[i] is None or preds[j] is None:
                continue
            for subset, mask in (("all", np.ones_like(y, bool)), (f"snr_ge{HIGH_SNR}", hi)):
                n_b, n_c, p = mcnemar(preds[j][mask] == y[mask], preds[i][mask] == y[mask])
                rows.append({"model": name, "a": DATA_STEPS[j][1], "b": DATA_STEPS[i][1], "subset": subset,
                             "only_a": n_b, "only_b": n_c,
                             "diff_pp": float(((preds[j] == y)[mask].mean() - (preds[i] == y)[mask].mean()) * 100),
                             "p": p})
    name, suf = DATA_CONTROL
    ctrl = get(name, suf)
    if ctrl is not None:
        res["control"] = {"model": name, "suffix": suf, "tta": metrics(ctrl, y, snr)}
        for step in (3, 4):                    # контроль против 100 % (30 эпох) и против 4096
            ref = get(name, DATA_STEPS[step][0])
            for subset, mask in (("all", np.ones_like(y, bool)), (f"snr_ge{HIGH_SNR}", hi)):
                n_b, n_c, p = mcnemar(ref[mask] == y[mask], ctrl[mask] == y[mask])
                rows.append({"model": name, "a": DATA_STEPS[step][1], "b": f"100 %, {suf[2:]} эпох",
                             "subset": subset, "only_a": n_b, "only_b": n_c,
                             "diff_pp": float(((ref == y)[mask].mean() - (ctrl == y)[mask].mean()) * 100), "p": p})
    for row, pa in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = pa
    res["mcnemar"] = rows
    json.dump(res, open(od / "data_size.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    (od / "data_size.md").write_text(data_size_markdown(res), encoding="utf-8")
    data_size_plot(res, od)
    log(f"готово: {od / 'data_size.md'}")
    return res


def data_size_markdown(res):
    steps = res["steps"]
    L = [f"# Опыт с объёмом данных на {res['part']}: seed 0 + TTA", "",
         "Доли — от основного train (1024 сигнала на пару класс-SNR, из них 717 в train, всего 447 408); "
         "4096 — все сигналы датасета (3789 на пару в train, всего 2 364 336, в 5,3 раза больше). "
         "Val и test во всех запусках одни и те же.", ""]
    for key, title in (("acc", "Точность по всем SNR, %"), ("acc_snr_ge0", "Точность при SNR ≥ 0, %"),
                       ("acc_snr_ge10", f"Точность при SNR ≥ +{HIGH_SNR}, %")):
        L += [f"## {title}", "", "| Модель | " + " | ".join(steps) + " |", "|---|" + "---|" * len(steps)]
        for n, r in res["models"].items():
            L.append(f"| `{n}` | " + " | ".join(_pct(m[key]) if m else "—" for m in r["tta"]) + " |")
        L.append("")
    if "control" in res:
        c = res["control"]["tta"]
        L += ["## Контроль: больше шагов без новых данных", "",
              f"`constellation`, 1024 на пару, {res['control']['suffix'][2:]} эпох: "
              f"{_pct(c['acc'])} / {_pct(c['acc_snr_ge0'])} / {_pct(c['acc_snr_ge10'])} "
              "(все / SNR ≥ 0 / SNR ≥ +10).", ""]
    L += ["## Критерий Мак-Немара (точный, поправка Холма по всем строкам)", "",
          "| Модель | Сигналы | A | B | только A | только B | A − B, п.п. | p (Холм) |",
          "|---|---|---|---|---|---|---|---|"]
    for c in res["mcnemar"]:
        sub = "все" if c["subset"] == "all" else f"SNR ≥ +{HIGH_SNR}"
        p = c["p_holm"]
        ps = "< 1e-10" if p < 1e-10 else f"{p:.2g}".replace(".", ",")
        diff = f"{c['diff_pp']:+.2f}".replace(".", ",")
        L.append(f"| `{c['model']}` | {sub} | {c['a']} | {c['b']} | {c['only_a']} | {c['only_b']} | {diff} | {ps} |")
    return "\n".join(L) + "\n"


def data_size_plot(res, od):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [s[2] for s in DATA_STEPS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150, sharey=True)
    for ax, key, title in ((axes[0], "acc", "все SNR"), (axes[1], "acc_snr_ge10", f"SNR ≥ +{HIGH_SNR} дБ")):
        _style(ax)
        for n, r in res["models"].items():
            pts = [(xi, m[key] * 100) for xi, m in zip(x, r["tta"]) if m]
            ref = n == config.IQ_MODEL
            ax.plot(*zip(*pts), color=COLORS[n], linewidth=2, linestyle="--" if ref else "-",
                    marker="o", markersize=4, label=f"{n} (эталон, I/Q)" if ref else n)
        if "control" in res:
            ax.plot([1.0], [res["control"]["tta"][key] * 100], marker="x", markersize=8, color=COLORS["constellation"],
                    linestyle="none", label="constellation, 159 эпох")
        ax.set_xscale("log")
        ax.set_xticks(x, [s[1] for s in DATA_STEPS], fontsize=8)
        ax.minorticks_off()
        ax.set_xlabel("Объём train (от основного: 717 сигналов на пару класс-SNR)", color=TEXT)
        ax.set_title(f"Точность, {title}", color=TEXT, fontsize=11, loc="left")
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Точность на test, %", color=TEXT)
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(od / "data_size.png")
    plt.close(fig)
