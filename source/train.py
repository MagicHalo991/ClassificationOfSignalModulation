"""Обучение моделей (описание режима — docs/models.md, раздел 6).

Данные части (train/val) целиком загружаются в память: в видеокарту, если помещаются,
иначе в оперативную. Пакеты собираются индексами, аугментации выполняются на GPU.
Сохраняется лучшая по точности на val эпоха: checkpoints/<модель>_s<seed>.pt
(для моделей из config.EMA_MODELS — скользящее среднее весов, проверяется на val оно же),
история — results/training/<модель>_s<seed>/history.json.
"""

import copy
import json
import math
import os
import time

# Меньше дробления видеопамяти: без этого на 128x128 с 3-й эпохи занималось ~16 ГБ из 16
# и часть уходила в общую память (замедление до 11 раз). Должно стоять до первого обращения к CUDA.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from source import config
from source.dataset import load_split
from source.models import build_model

GPU_DATA_BUDGET = 7 * 2**30     # данные train+val больше этого держим в оперативной памяти


# ---------------------------------------------------------------- данные
def input_groups(name):
    """Группы входов модели: список (вид, каналы). Вид — 'image' или 'iq'."""
    if name == config.IQ_MODEL:
        return [("iq", ("iq_raw",))]
    if name == "fusion":
        return [("image", config.MODEL_INPUTS[b]) for b in config.FUSION_BRANCHES]
    return [("image", config.MODEL_INPUTS[name])]


def _load_group(kind, channels, positions):
    """Массив группы для заданных строк кэша: uint8 (n, C, H, W) или float16 (n, 2, 1024)."""
    if kind == "iq":
        arr = np.load(config.IQ_CACHE, mmap_mode="r")
        return torch.from_numpy(np.ascontiguousarray(arr[positions]))
    arrays = [np.load(config.CACHE_DIR / f"{c}.npy", mmap_mode="r") for c in channels]
    size = config.rep_size(channels[0])
    out = np.empty((len(positions), len(channels), size, size), np.uint8)
    for i, a in enumerate(arrays):
        for s in range(0, len(positions), 262_144):   # порциями: без временной копии канала целиком
            out[s:s + 262_144, i] = a[positions[s:s + 262_144]]
    return torch.from_numpy(out)


class PartData:
    """Одна часть разбиения для одной модели: входы (по группам), метки и SNR."""

    def __init__(self, name, part, split, device, fraction=1.0, seed=0):
        positions = split[part]
        if fraction < 1.0:                       # стратифицированная доля по парам (класс, SNR)
            rng = np.random.default_rng(seed)
            key = split["labels"][positions].astype(np.int64) * 100 + split["snrs"][positions]
            keep = [rng.choice(np.where(key == k)[0], max(1, int(round(fraction * c))), replace=False)
                    for k, c in zip(*np.unique(key, return_counts=True))]
            positions = positions[np.sort(np.concatenate(keep))]
        self.groups = input_groups(name)
        self.x = [_load_group(kind, ch, positions).to(device) for kind, ch in self.groups]
        self.y = torch.from_numpy(split["labels"][positions].astype(np.int64)).to(device)
        self.snr = torch.from_numpy(split["snrs"][positions].astype(np.int64)).to(device)
        self.device = device

    def __len__(self):
        return len(self.y)

    def batch(self, idx, dev):
        """Пакет по индексам (индексы на устройстве данных) -> тензоры на dev."""
        xs = [x[idx].to(dev, non_blocking=True) for x in self.x]
        return xs, self.y[idx].to(dev), self.snr[idx].to(dev)


def data_bytes(name, n):
    per = sum((2 * config.SIGNAL_LEN * 2) if kind == "iq" else len(ch) * config.rep_size(ch[0]) ** 2
              for kind, ch in input_groups(name))
    return per * n


# ---------------------------------------------------------------- нормировка
def channel_stats(x, kind):
    """Среднее и отклонение по каналам (по train). Для I/Q — общий масштаб, без сдвига,
    чтобы нормировка не мешала повороту фазы."""
    if kind == "iq":
        s = x[:200_000].float().pow(2).mean().sqrt().item()
        return [0.0, 0.0], [s, s]
    c = x.shape[1]
    total = torch.zeros(c, dtype=torch.float64)
    total2 = torch.zeros(c, dtype=torch.float64)
    n = 0
    for s in range(0, len(x), 50_000):
        b = x[s:s + 50_000].float() / 255.0
        total += b.sum(dim=(0, 2, 3)).double().cpu()
        total2 += b.pow(2).sum(dim=(0, 2, 3)).double().cpu()
        n += b.shape[0] * b.shape[2] * b.shape[3]
    mean = total / n
    std = (total2 / n - mean ** 2).clamp_min(1e-12).sqrt()
    return mean.tolist(), std.tolist()


def normalize(x, kind, mean, std):
    m = torch.tensor(mean, device=x.device).view(1, -1, *([1] * (x.dim() - 2)))
    s = torch.tensor(std, device=x.device).view(1, -1, *([1] * (x.dim() - 2)))
    x = x.float()
    if kind == "image":
        x = x / 255.0
    return (x - m) / s


# ---------------------------------------------------------------- аугментации (на GPU)
def augment(x, channels):
    """Аугментация пакета одной группы (до нормировки). Только преобразования,
    не меняющие вид модуляции (docs/models.md, раздел 5)."""
    n = x.shape[0]
    dev = x.device
    if channels == ("iq_raw",):
        x = x.float()
        # обращение времени с сопряжением: z(t) -> z*(-t)
        rev = torch.rand(n, device=dev) < 0.5
        xr = x.flip(2)
        xr[:, 1] = -xr[:, 1]
        x = torch.where(rev.view(-1, 1, 1), xr, x)
        # поворот фазы на случайный угол: z -> z * e^{j phi}
        phi = torch.rand(n, 1, device=dev) * (2 * math.pi)
        c, s = torch.cos(phi), torch.sin(phi)
        i, q = x[:, 0], x[:, 1]
        return torch.stack([i * c - q * s, i * s + q * c], dim=1)
    if config.rep_base(channels[0]) in ("constellation", "iq_density"):
        # поворот на k * 90 градусов (сетка гистограммы симметрична — поворот точный)
        k = torch.randint(0, 4, (n,), device=dev)
        out = x.clone()
        for r in (1, 2, 3):
            sel = k == r
            if sel.any():
                out[sel] = torch.rot90(x[sel], r, dims=(2, 3))
        return out
    # спектрограмма, скалограмма: циклический сдвиг и отражение по времени (столбцы)
    w = x.shape[3]
    shift = torch.randint(0, w, (n, 1), device=dev)
    cols = (torch.arange(w, device=dev).view(1, -1) + shift) % w
    flip = torch.rand(n, 1, device=dev) < 0.5
    cols = torch.where(flip, w - 1 - cols, cols)
    return x.gather(3, cols.view(n, 1, 1, w).expand(-1, x.shape[1], x.shape[2], -1))


# ---------------------------------------------------------------- обучение
def _param_groups(params_named, wd):
    decay, no_decay = [], []
    for n, p in params_named:
        if not p.requires_grad:
            continue
        (decay if p.ndim > 1 else no_decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def _lr_lambda(total, warmup):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    return f


@torch.no_grad()
def predict(model, data, norms, dev, bs=2048, tta=False):
    """Логиты для всей части (без аугментаций; с tta — усреднение по допустимым преобразованиям)."""
    model.eval()
    out = []
    n = len(data)
    for s in range(0, n, bs):
        idx = torch.arange(s, min(s + bs, n), device=data.device)
        xs, _, _ = data.batch(idx, dev)
        views = _tta_views(xs, data.groups) if tta else [xs]
        acc = 0
        for v in views:
            inp = [normalize(x, kind, *norms[i]) for i, (x, (kind, _)) in enumerate(zip(v, data.groups))]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits = model(inp if len(inp) > 1 else inp[0])
            acc = acc + logits.float().softmax(1)
        out.append((acc / len(views)).log())
    return torch.cat(out)


def _tta_views(xs, groups):
    """Варианты входа для усреднения при проверке: исходный + точные преобразования."""
    views = [xs]
    for r in (1, 2, 3, 4):
        v = []
        changed = False
        for x, (kind, ch) in zip(xs, groups):
            if kind == "iq":
                if r <= 3:   # поворот фазы на r * 90 градусов
                    i, q = x[:, 0].float(), x[:, 1].float()
                    c, s = [(0, 1), (-1, 0), (0, -1)][r - 1]
                    x = torch.stack([i * c - q * s, i * s + q * c], 1)
                    changed = True
            elif config.rep_base(ch[0]) in ("constellation", "iq_density"):
                if r <= 3:
                    x = torch.rot90(x, r, dims=(2, 3))
                    changed = True
            elif r == 4:     # отражение по времени
                x = x.flip(3)
                changed = True
            v.append(x)
        if changed:
            views.append(v)
    return views


def evaluate_logits(logits, data):
    y, snr = data.y.to(logits.device), data.snr.to(logits.device)
    correct = (logits.argmax(1) == y).float()
    by_snr = {int(s): correct[snr == s].mean().item() for s in config.SNRS}
    loss = F.nll_loss(logits, y).item()
    return correct.mean().item(), loss, by_snr


@torch.no_grad()
def ema_update(ema, model, step, decay):
    """Скользящее среднее весов и буферов BatchNorm; в начале обучения горизонт короче."""
    d = min(decay, (1 + step) / (10 + step))
    e_p = [p for p in ema.parameters()]
    m_p = [p.detach() for p in model.parameters()]
    torch._foreach_lerp_(e_p, m_p, 1 - d)
    for eb, mb in zip(ema.buffers(), model.buffers()):
        if eb.dtype.is_floating_point:
            eb.lerp_(mb, 1 - d)
        else:
            eb.copy_(mb)


@torch.no_grad()
def recalibrate_bn(model, data, norms, dev, n_batches, bs, channels_last, seed=0):
    """Копия модели с точными статистиками BatchNorm по n_batches пакетам train (без аугментаций)."""
    m = copy.deepcopy(model)
    bns = [x for x in m.modules() if isinstance(x, nn.modules.batchnorm._BatchNorm)]
    for b in bns:
        b.reset_running_stats()
        b.momentum = None                      # накопительное среднее, а не скользящее
    m.train()
    g = torch.Generator(device=data.device).manual_seed(seed)
    perm = torch.randperm(len(data), device=data.device, generator=g)
    for k in range(n_batches):
        xs, _, _ = data.batch(perm[k * bs:(k + 1) * bs], dev)
        inp = [normalize(x, kind, *norms[i]) for i, (x, (kind, _)) in enumerate(zip(xs, data.groups))]
        if channels_last:
            inp = [x.contiguous(memory_format=torch.channels_last) for x in inp]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            m(inp if len(inp) > 1 else inp[0])
    m.eval()
    return m


def run_name(name, seed, fraction=1.0, epochs=None):
    """Имя запуска: <модель>_s<seed>[_f<доля‰>][_e<эпох>][_d4096].

    _e — только если число эпох задано и отличается от обычного (контрольный запуск),
    _d4096 — вариант данных «4096» (config.use_data)."""
    tag = f"{name}_s{seed}"
    if fraction < 1.0:
        tag += f"_f{int(round(fraction * 1000)):04d}"
    if epochs is not None and epochs != config.EPOCHS:
        tag += f"_e{epochs}"
    return tag + config.RUN_SUFFIX


def train(name, seed=0, epochs=None, fraction=1.0, log=print):
    """Обучает модель name с seed; возвращает путь к чекпойнту."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    tag = run_name(name, seed, fraction, epochs)
    ckpt_path = config.CHECKPOINT_DIR / f"{tag}.pt"
    hist_dir = config.RESULTS_DIR / "training" / tag
    hist_dir.mkdir(parents=True, exist_ok=True)

    split = load_split()
    n_train = len(split["train"]) * fraction
    on_gpu = dev.type == "cuda" and data_bytes(name, n_train + len(split["val"])) < GPU_DATA_BUDGET
    data_dev = dev if on_gpu else torch.device("cpu")
    t0 = time.time()
    tr = PartData(name, "train", split, data_dev, fraction, seed)
    va = PartData(name, "val", split, data_dev)
    norms = [channel_stats(x, kind) for x, (kind, _) in zip(tr.x, tr.groups)]
    # малая доля: «эпоха» не короче SMALL_FRACTION_EPOCH полного train (выборка повторяется)
    epoch_len = len(tr)
    if fraction < 1.0:
        epoch_len = max(epoch_len, int(round(config.SMALL_FRACTION_EPOCH * len(split["train"]))))
    log(f"[{tag}] данные: train {len(tr)}, val {len(va)}, в {'GPU' if on_gpu else 'RAM'}, "
        f"{time.time() - t0:.0f} с" + (f"; эпоха — {epoch_len} примеров" if epoch_len != len(tr) else ""))

    model = build_model(name).to(dev)
    if name == "fusion":
        phases = _init_fusion(model, seed, norms, log)
        if epochs is not None:                  # пробный запуск: 1 эпоха головы + epochs всей сети
            phases = [(1, phases[0][1], True), (epochs, phases[1][1], False)]
    else:
        phases = [(config.EPOCHS if epochs is None else epochs, config.LR, False)]
    cl = dev.type == "cuda" and name != config.IQ_MODEL
    if cl:
        model = model.to(memory_format=torch.channels_last)
    ema = None
    if name in config.EMA_MODELS:
        ema = copy.deepcopy(model).eval()
        for p in ema.parameters():
            p.requires_grad_(False)
    step = 0

    lossf = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    bs = config.BATCH_SIZE
    steps_per_epoch = math.ceil(epoch_len / bs)
    history = {"model": name, "seed": seed, "fraction": fraction, "data": config.DATA,
               "train_size": len(tr), "epoch_len": epoch_len, "epochs": [], "finished": False}
    best = -1.0
    epoch_total = 0
    for n_ep, lr, freeze in phases:
        if name == "fusion":
            for p in model.backbones.parameters():
                p.requires_grad = not freeze
        opt = torch.optim.AdamW(_param_groups(model.named_parameters(), config.WEIGHT_DECAY), lr=lr)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, _lr_lambda(n_ep * steps_per_epoch, config.WARMUP_EPOCHS * steps_per_epoch))
        for ep in range(n_ep):
            model.train()
            if name == "fusion" and freeze:
                model.backbones.eval()          # замороженные ветви: статистики BatchNorm не трогаем
            te = time.time()
            perm = torch.cat([torch.randperm(len(tr), device=data_dev)
                              for _ in range(math.ceil(epoch_len / len(tr)))])[:epoch_len]
            tot_loss = torch.zeros((), device=dev)
            tot_ok = torch.zeros((), device=dev)
            for s in range(0, epoch_len, bs):
                xs, y, _ = tr.batch(perm[s:s + bs], dev)
                inp = [normalize(augment(x, ch), kind, *norms[i])
                       for i, (x, (kind, ch)) in enumerate(zip(xs, tr.groups))]
                if dev.type == "cuda" and name != config.IQ_MODEL:
                    inp = [x.contiguous(memory_format=torch.channels_last) for x in inp]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    logits = model(inp if len(inp) > 1 else inp[0])
                    loss = lossf(logits.float(), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                if ema is not None:
                    ema_update(ema, model, step, config.EMA_DECAY)
                step += 1
                tot_loss += loss.detach() * len(y)
                tot_ok += (logits.argmax(1) == y).sum()
            train_loss, train_acc = tot_loss.item() / epoch_len, tot_ok.item() / epoch_len
            val_acc, val_loss, by_snr = evaluate_logits(predict(model, va, norms, dev), va)
            extra = {}
            if ema is not None:
                # в журнал: исходные веса как есть и с пересчитанным BatchNorm; сохраняется EMA
                recal = recalibrate_bn(model, tr, norms, dev, config.BN_RECAL_BATCHES, bs, cl, seed)
                r_acc, r_loss, _ = evaluate_logits(predict(recal, va, norms, dev), va)
                del recal
                extra = {"raw_val_acc": val_acc, "raw_val_loss": val_loss,
                         "recal_val_acc": r_acc, "recal_val_loss": r_loss}
                val_acc, val_loss, by_snr = evaluate_logits(predict(ema, va, norms, dev), va)
            if dev.type == "cuda":
                torch.cuda.empty_cache()        # иначе к 3-й эпохе занято ~16 ГБ из 16 (13 декабря)
            epoch_total += 1
            rec = {"epoch": epoch_total, "lr": lr, "frozen": freeze, "train_loss": train_loss,
                   "train_acc": train_acc, "val_loss": val_loss, "val_acc": val_acc,
                   "val_by_snr": by_snr, "seconds": time.time() - te, **extra}
            history["epochs"].append(rec)
            hi = np.mean([v for k, v in by_snr.items() if k >= 10])
            mark = ""
            if val_acc > best:
                best = val_acc
                mark = " *"
                torch.save({"model": name, "seed": seed, "fraction": fraction, "data": config.DATA,
                            "epoch": epoch_total,
                            "val_acc": val_acc, "norms": norms, "groups": tr.groups,
                            "ema": ema is not None,
                            "state_dict": (ema if ema is not None else model).state_dict()}, ckpt_path)
            log(f"[{tag}] эпоха {epoch_total:2d}: train {train_loss:.3f}/{train_acc * 100:5.1f}%  "
                f"val {val_loss:.3f}/{val_acc * 100:5.1f}%  val SNR≥10 {hi * 100:5.1f}%  "
                f"{rec['seconds']:.0f} с{mark}")
            if extra:
                log(f"[{tag}]     исходные веса {extra['raw_val_acc'] * 100:5.1f}%  "
                    f"с пересчётом BN {extra['recal_val_acc'] * 100:5.1f}%  (выше — EMA)")
            json.dump(history, open(hist_dir / "history.json", "w", encoding="utf-8"), ensure_ascii=False)
    history["finished"] = True
    history["best_val_acc"] = best
    json.dump(history, open(hist_dir / "history.json", "w", encoding="utf-8"), ensure_ascii=False)
    log(f"[{tag}] готово: лучшая val {best * 100:.2f}% -> {ckpt_path.name}, {(time.time() - t0) / 60:.1f} мин")
    return ckpt_path


def _init_fusion(model, seed, norms, log):
    """Ветви объединённой модели — из чекпойнтов одиночных моделей того же seed."""
    for i, b in enumerate(config.FUSION_BRANCHES):
        path = config.CHECKPOINT_DIR / f"{run_name(b, seed)}.pt"   # с тем же вариантом данных
        if not path.exists():
            raise FileNotFoundError(f"нет {path}: сначала обучите {b} с seed {seed}")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = {k[len("backbone."):]: v for k, v in ck["state_dict"].items() if k.startswith("backbone.")}
        model.backbones[b].load_state_dict(sd)
        norms[i] = ck["norms"][0]              # нормировка ветви — как при её обучении
        log(f"  ветвь {b}: из {path.name} (val {ck['val_acc'] * 100:.1f}%)")
    return [(config.FUSION_HEAD_EPOCHS, config.LR, True),
            (config.FUSION_FULL_EPOCHS, config.FUSION_LR, False)]


def is_finished(name, seed, fraction=1.0, epochs=None):
    p = config.RESULTS_DIR / "training" / run_name(name, seed, fraction, epochs) / "history.json"
    if not p.exists():
        return False
    return json.load(open(p, encoding="utf-8")).get("finished", False)
