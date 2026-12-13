"""Преобразования комплексного радиосигнала в изображения 64x64 (uint8).

Каждая функция-представление принимает один комплексный сигнал длиной SIGNAL_LEN,
нормирует его мощность к единице и возвращает массив uint8 формы (IMG_SIZE, IMG_SIZE),
растянутый по яркости на диапазон 0..255. Постоянное изображение превращается в нули.

Ориентация всех изображений: строка 0 — верх картинки.
"""

import numpy as np
import pywt
import scipy.linalg
import scipy.signal

from source import config

_EPS = 1e-12


# ---------------------------------------------------------------- вспомогательные
def to_complex(iq):
    """Массив (..., N, 2) с каналами I/Q -> комплексный массив (..., N) complex64."""
    iq = np.asarray(iq)
    if iq.shape[-1] != 2:
        raise ValueError(f"последняя ось должна иметь длину 2 (I, Q), получено {iq.shape}")
    return (iq[..., 0] + 1j * iq[..., 1]).astype(np.complex64)


def normalize_power(z):
    """Нормирует среднюю мощность сигнала к единице (нулевой сигнал не меняется)."""
    z = np.asarray(z, dtype=np.complex128)
    p = np.mean(np.abs(z) ** 2)
    return z / np.sqrt(p) if p > 0 else z


def to_uint8(img):
    """Min-max растяжение на 0..255; постоянное изображение -> нули."""
    img = np.asarray(img, dtype=np.float64)
    lo, hi = img.min(), img.max()
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo <= 0:
        return np.zeros(img.shape, dtype=np.uint8)
    return np.round((img - lo) * (255.0 / (hi - lo))).astype(np.uint8)


def _check_signal(z):
    z = np.asarray(z)
    if z.ndim != 1 or not np.iscomplexobj(z):
        raise ValueError(f"ожидается один комплексный сигнал формы (N,), получено {z.shape}, {z.dtype}")
    return z


# ---------------------------------------------------------------- спектрограмма
def _hann(win):
    return np.hanning(win + 1)[:-1]             # периодическое окно Ханна


_HANN = _hann(config.STFT_WINDOW)


def _frame_starts(n, n_frames=None, win=None):
    """Начала n_frames окон STFT длины win, равномерно от 0 до n - win (по умолчанию 64 и 64)."""
    n_frames = config.IMG_SIZE if n_frames is None else n_frames
    win = config.STFT_WINDOW if win is None else win
    return np.round(np.linspace(0, n - win, n_frames)).astype(np.int64)


def spectrogram_db(z, size=None):
    """Спектрограмма в дБ (float, до перевода в uint8): STFT, окно Ханна 64.

    IMG_SIZE окон по STFT_WINDOW отсчётов расставлены равномерно внутри сигнала:
    первое начинается с отсчёта 0, последнее кончается последним отсчётом
    (для 1024 отсчётов шаг ≈ 15.2). Дополнения по краям нет, поэтому крайние
    столбцы считаются по настоящим данным, как и остальные.
    Строки — частота (положительные частоты сверху), столбцы — время.

    size — сторона изображения: окно STFT и число окон равны size (по умолчанию 64;
    128 — для опыта с разрешением: вдвое тоньше по частоте и вдвое больше окон).
    """
    z = normalize_power(_check_signal(z))
    win = n_frames = config.STFT_WINDOW if size is None else size
    if len(z) < win:
        raise ValueError(f"сигнал короче окна STFT ({len(z)} < {win})")
    starts = _frame_starts(len(z), n_frames, win)
    frames = np.lib.stride_tricks.sliding_window_view(z, win)[starts]  # (n_frames, win)
    hann = _HANN if win == config.STFT_WINDOW else _hann(win)
    spec = np.fft.fftshift(np.fft.fft(frames * hann, axis=1), axes=1)  # частоты по возрастанию
    power_db = 10.0 * np.log10(np.abs(spec) ** 2 + _EPS)
    img = power_db.T[::-1]                      # частота по строкам, положительные сверху
    if size is None and img.shape[0] != config.IMG_SIZE:
        raise ValueError("STFT_WINDOW должен совпадать с IMG_SIZE")
    return img


def spectrogram(z, size=None):
    """Спектрограмма uint8 64x64 (или size x size; см. spectrogram_db)."""
    return to_uint8(spectrogram_db(z, size))


# ---------------------------------------------------------------- скалограмма
_SCALES = np.geomspace(config.CWT_SCALE_MIN, config.CWT_SCALE_MAX, config.IMG_SIZE)


def _ar_forward(x, pad, order):
    """Продолжить x вперёд на pad отсчётов: AR(order) по Юлу–Уокеру, возбуждённая остатками.

    Возбуждение нужно, чтобы продолжение имело ту же мощность и спектр, что и сигнал
    (чистое предсказание шума затухает к нулю, и края темнеют). Берутся собственные
    остатки предсказания сигнала в обратном порядке: они почти белые и, в отличие от
    внешнего шума, поворачиваются, сопрягаются и масштабируются вместе с сигналом —
    скалограмма остаётся инвариантной к фазе и симметричной по знаку частоты.
    """
    n = len(x)
    r = np.array([np.vdot(x[:n - k], x[k:]) for k in range(order + 1)]) / n  # r[k] = E[x*(t) x(t+k)]
    if r[0].real <= _EPS:
        return np.zeros(pad, complex)
    r[0] *= 1.0 + 1e-6                          # регуляризация: тон даёт почти вырожденную систему
    a = scipy.linalg.solve_toeplitz((r[:order], r[:order].conj()), r[1:])  # x(t) ≈ Σ a_k x(t-k)
    den = np.concatenate([[1.0], -a])
    err = scipy.signal.lfilter(den, [1.0], x)[order:][::-1]   # остатки, с конца к началу
    drive = np.resize(err, pad)                 # если pad длиннее — повторяются
    zi = scipy.signal.lfiltic([1.0], den, x[::-1][:order])  # начальное состояние — хвост сигнала
    return scipy.signal.lfilter([1.0], den, drive, zi=zi)[0]


def ar_extend(z, pad, order=None):
    """Сигнал длиной N + 2*pad: z, продолженный авторегрессией влево и вправо (детерминированно)."""
    order = config.CWT_AR_ORDER if order is None else order
    x = np.asarray(z, complex)
    if len(x) <= 2 * order:
        raise ValueError(f"сигнал слишком короткий для AR({order}): {len(x)} отсчётов")
    left = _ar_forward(x[::-1], pad, order)[::-1]
    right = _ar_forward(x, pad, order)
    return np.concatenate([left, x, right])


def scalogram_db(z):
    """Скалограмма в дБ (float, до перевода в uint8): CWT (комплексный Морле) отдельно для I и Q, мощности складываются.

    64 масштаба в геометрической прогрессии (малые масштабы = высокие частоты — сверху),
    усреднение по времени блоками до ширины 64, мощность в дБ.

    Перед CWT сигнал продолжается в обе стороны на CWT_PAD отсчётов (см. ar_extend),
    после — продолжение отрезается. Без этого обрыв сигнала на краях давал широкополосный
    всплеск: при SNR 30 дБ крайние столбцы были ярче середины на 11–14 дБ.
    """
    z = normalize_power(_check_signal(z))
    n, pad = len(z), config.CWT_PAD
    zz = ar_extend(z, pad)
    iq = np.stack([zz.real, zz.imag])           # (2, N + 2*pad)
    coefs, _ = pywt.cwt(iq, _SCALES, config.CWT_WAVELET, method="fft", axis=-1)  # (S, 2, N + 2*pad)
    power = (np.abs(coefs[..., pad:pad + n]) ** 2).sum(axis=1)  # (S, N): I и Q вместе, без продолжения
    n = power.shape[1]
    block = n // config.IMG_SIZE
    if block * config.IMG_SIZE != n:
        raise ValueError(f"длина сигнала {n} не делится на {config.IMG_SIZE}")
    power = power.reshape(power.shape[0], config.IMG_SIZE, block).mean(axis=2)
    return 10.0 * np.log10(power + _EPS)


def scalogram(z):
    """Скалограмма uint8 64x64 (см. scalogram_db)."""
    return to_uint8(scalogram_db(z))


# ---------------------------------------------------------------- созвездие
def _iq_histogram(points, size=None):
    """2D-гистограмма точек I/Q в квадрате [-R, R], log1p, uint8, size x size (по умолчанию 64).

    Столбцы — I (слева направо), строки — Q (ось Q направлена вверх).
    """
    r = config.CONST_RANGE
    hist, _, _ = np.histogram2d(points.real, points.imag, bins=config.IMG_SIZE if size is None else size,
                                range=[[-r, r], [-r, r]])
    img = hist.T[::-1]                          # hist[i_bin, q_bin] -> строки Q сверху вниз
    return to_uint8(np.log1p(img))


def symbol_phase(z, sps=None):
    """Сдвиг k (0..sps-1), при котором отсчёты z[k::sps] имеют максимальную среднюю мощность.

    В максимуме мощности формирующего импульса отсчёт ближе всего к точке созвездия.
    """
    sps = config.SAMPLES_PER_SYMBOL if sps is None else sps
    n = len(z) // sps * sps
    power = (np.abs(z[:n]) ** 2).reshape(-1, sps).mean(axis=0)
    return int(np.argmax(power))


def constellation(z, size=None):
    """Диаграмма созвездия: по одному отсчёту на символ.

    После нормировки мощности берутся отсчёты z[k::SAMPLES_PER_SYMBOL] со сдвигом k
    максимальной средней мощности (1024 / 8 = 128 точек), строится гистограмма 64x64
    (или size x size).
    """
    z = normalize_power(_check_signal(z))
    k = symbol_phase(z)
    return _iq_histogram(z[k::config.SAMPLES_PER_SYMBOL], size)


def iq_density(z, size=None):
    """Плотность I/Q: гистограмма по всем отсчётам сигнала (вместе с переходами между символами)."""
    return _iq_histogram(normalize_power(_check_signal(z)), size)


# ---------------------------------------------------------------- реестр
TRANSFORMS = {
    "spectrogram": spectrogram,
    "scalogram": scalogram,
    "constellation": constellation,
    "iq_density": iq_density,
}
assert tuple(TRANSFORMS) == config.ALL_REPRESENTATIONS


def _hires(fn):
    def f(z):
        return fn(z, config.HIRES_SIZE)
    f.__name__ = f"{fn.__name__}{config.HIRES_SUFFIX}"
    f.__doc__ = f"{fn.__name__} на сетке {config.HIRES_SIZE}x{config.HIRES_SIZE} (опыт с разрешением)."
    return f


# Опыт с разрешением 128x128 — отдельно от TRANSFORMS, чтобы не менять основной набор
HIRES_TRANSFORMS = {name: _hires(TRANSFORMS[config.rep_base(name)]) for name in config.HIRES_REPRESENTATIONS}


def get_transform(name):
    """Функция-представление по имени, включая варианты 128x128."""
    return TRANSFORMS[name] if name in TRANSFORMS else HIRES_TRANSFORMS[name]


def all_representations(z, names=None):
    """Представления одного сигнала: словарь {имя: uint8 (64, 64)}.

    По умолчанию — все, включая вспомогательные (config.ALL_REPRESENTATIONS).
    """
    names = config.ALL_REPRESENTATIONS if names is None else names
    return {name: TRANSFORMS[name](z) for name in names}
