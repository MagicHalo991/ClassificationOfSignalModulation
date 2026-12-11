"""Генератор сигналов 24 классов RadioML 2018.01A.

Параметры подобраны по самому датасету (измерения — docs/generator.md), чтобы модели,
обученные на RadioML, видели похожие сигналы:

- цифровые модуляции: 8 отсчётов на символ; формирующий импульс — приподнятый косинус
  с β = 0,40, рассчитанный на период 8,56 отсчёта (символы при этом идут через 8, отсюда
  межсимвольная интерференция и размытое созвездие, как в датасете); случайный дробный
  тактовый сдвиг; ASK и OOK униполярные (уровни 0 … M−1); кольца 16/32/64APSK — DVB-S2/S2X,
  128APSK — подобраны по обученным моделям;
- GMSK: символ 8,56 отсчёта, индекс модуляции 0,7, BT = 0,3, затем тот же фильтр, что и
  импульс цифровых модуляций (в датасете у GMSK непостоянная огибающая);
- OQPSK: стандартный (квадратура сдвинута на полсимвола). OQPSK датасета устроен иначе
  (траектория проходит через ноль, фаза между символами меняется на кратное π/4), его
  структуру определить не удалось, и модели сгенерированный OQPSK не узнают;
- аналоговые классы в датасете устроены не по учебнику, и генератор по умолчанию
  повторяет датасет (style="dataset"):
    AM-DSB-WC, AM-DSB-SC — тон частоты 1/32 без несущей, огибающая слабо и медленно модулирована;
    AM-SSB-WC, AM-SSB-SC — несущая со слабой медленной модуляцией огибающей;
    WC и SC различаются только глубиной этой модуляции (у SC примерно вдвое больше);
    FM                   — несущая со сдвигом +1/32 и малой девиацией;
  style="textbook" даёт учебные AM и FM на случайном сообщении — модели такие сигналы
  не видели при обучении;
- заметного сдвига частоты в датасете нет, только остаточный (СКО ~3·10⁻⁵ fs, за окно
  фаза уходит на ~10°), он добавляется в стиле "dataset". Свой сдвиг задаётся freq_offset
  (в долях частоты дискретизации); большой сдвиг размывает созвездие в кольцо;
- SNR по умолчанию задаётся в шкале разметки датасета, где измеренное отношение мощностей
  примерно вдвое больше в децибелах (docs/testing.md): snr_scale="dataset" добавляет шум
  мощностью 10^(−(2·SNR + 1)/10) — смещение +1 дБ подобрано по точности эталонной модели
  на test. snr_scale="true" — обычное отношение мощностей на отсчёт.

Все функции возвращают комплексный сигнал длиной n с единичной средней мощностью.
"""

import numpy as np

from source import config

SPS = config.SAMPLES_PER_SYMBOL          # 8 отсчётов на символ
PULSE_BETA = 0.40                        # скругление приподнятого косинуса
PULSE_PERIOD = 8.56                      # период, на который рассчитан импульс, отсчётов
PULSE_SPAN = 6 * SPS                     # импульс обрезан до ±6 символов
GMSK_BT = 0.3
GMSK_H = 0.7                             # индекс модуляции GMSK в датасете
GMSK_PERIOD = 8.56                       # длительность символа GMSK, отсчётов
SNR_SCALE, SNR_OFFSET_DB = 2.0, 1.0      # настоящий SNR = 2 · SNR разметки + 1 дБ
RESIDUAL_CFO = 3e-5                      # СКО остаточного сдвига частоты в датасете, доли fs
ANALOG_TONE = 1 / 32                     # тон AM-DSB и несущая FM в датасете, доли fs

DIGITAL = ("OOK", "4ASK", "8ASK", "BPSK", "QPSK", "8PSK", "16PSK", "32PSK",
           "16APSK", "32APSK", "64APSK", "128APSK",
           "16QAM", "32QAM", "64QAM", "128QAM", "256QAM")
ANALOG = ("AM-SSB-WC", "AM-SSB-SC", "AM-DSB-WC", "AM-DSB-SC", "FM")


# ---------------------------------------------------------------- созвездия
def _psk(m):
    return np.exp(2j * np.pi * np.arange(m) / m)


def _ask(m):
    return np.arange(m, dtype=np.complex128)          # униполярная, как в датасете


def _qam(m):
    """Квадратная QAM; для 32 и 128 — крестообразная (квадрат без угловых блоков)."""
    # 32 -> 6x6 без угловых точек, 128 -> 12x12 без угловых блоков 2x2
    side, corner = {32: (6, 1), 128: (12, 2)}.get(m, (int(round(np.sqrt(m))), 0))
    ax = np.arange(side) - (side - 1) / 2
    pts = (ax[:, None] + 1j * ax[None, :]).ravel()
    if corner:
        lim = (side - 1) / 2 - corner + 0.5
        pts = pts[~((np.abs(pts.real) > lim) & (np.abs(pts.imag) > lim))]
    assert len(pts) == m, (m, len(pts))
    return pts


def _apsk(rings):
    """rings: [(число точек, радиус)]; точки колец смещены на пол-шага."""
    pts = [r * np.exp(1j * (2 * np.pi * (np.arange(k) + 0.5) / k)) for k, r in rings]
    return np.concatenate(pts)


CONSTELLATIONS = {
    "OOK": _ask(2), "4ASK": _ask(4), "8ASK": _ask(8),
    "BPSK": _psk(2), "QPSK": _psk(4) * np.exp(1j * np.pi / 4), "8PSK": _psk(8),
    "16PSK": _psk(16), "32PSK": _psk(32),
    # DVB-S2: 16APSK 4+12, 32APSK 4+12+16; DVB-S2X: 64APSK 4+12+20+28.
    "16APSK": _apsk([(4, 1.0), (12, 2.57)]),
    "32APSK": _apsk([(4, 1.0), (12, 2.84), (16, 5.27)]),
    "64APSK": _apsk([(4, 1.0), (12, 2.2), (20, 3.6), (28, 5.2)]),
    # 128APSK: вариант, который обученные модели узнают лучше других проверенных
    "128APSK": _apsk([(16, 1.0), (32, 2.0), (32, 3.0), (48, 4.0)]),
    "16QAM": _qam(16), "32QAM": _qam(32), "64QAM": _qam(64), "128QAM": _qam(128), "256QAM": _qam(256),
}


# ---------------------------------------------------------------- импульсы
def raised_cosine(t, beta=PULSE_BETA, period=PULSE_PERIOD):
    """Приподнятый косинус от времени t в отсчётах (значение 1 в нуле)."""
    x = np.asarray(t, dtype=np.float64) / period
    den = 1 - (2 * beta * x) ** 2
    sing = np.abs(den) < 1e-8
    h = np.sinc(x) * np.cos(np.pi * beta * x) / np.where(sing, 1.0, den)
    return np.where(sing, np.pi / 4 * np.sinc(1 / (2 * beta)), h)


def _shape(symbols, n, timing, offset=0.0):
    """Сумма symbols[k] * p(t − SPS·k − timing − offset) в отсчётах t = 0 … n−1.

    Первый символ стоит на PULSE_SPAN отсчётов левее начала, чтобы края были заполнены."""
    t = np.arange(n)
    k0 = -int(np.ceil(PULSE_SPAN / SPS))
    out = np.zeros(n, dtype=np.complex128)
    tau = np.arange(-PULSE_SPAN, PULSE_SPAN + 1)
    frac = (timing + offset) % 1.0
    shift = int(np.floor(timing + offset))
    taps = raised_cosine(tau - frac)
    up = np.zeros(n + 2 * PULSE_SPAN + SPS * len(symbols), dtype=np.complex128)
    pos = SPS * (np.arange(len(symbols)) + k0) + shift + PULSE_SPAN
    keep = (pos >= 0) & (pos < len(up))
    up[pos[keep]] = symbols[keep]
    full = np.convolve(up, taps, mode="full")          # отсчёт t соответствует индексу t + 2·PULSE_SPAN
    return full[t + 2 * PULSE_SPAN]


def _n_symbols(n):
    return n // SPS + 2 * int(np.ceil(PULSE_SPAN / SPS)) + 2


def _gaussian_taps(bt=GMSK_BT, sps=GMSK_PERIOD, span=4):
    half = int(np.ceil(span * sps))
    t = np.arange(-half, half + 1) / sps
    a = np.sqrt(np.log(2) / 2) / bt
    g = np.exp(-(np.pi * t / a) ** 2)
    return g / g.sum()


# ---------------------------------------------------------------- модуляторы
def _digital(name, n, rng, timing):
    m = len(CONSTELLATIONS[name])
    pts = CONSTELLATIONS[name]
    pts = pts / np.sqrt(np.mean(np.abs(pts) ** 2))
    sym = pts[rng.integers(0, m, _n_symbols(n))]
    return _shape(sym, n, timing)


def _oqpsk(n, rng, timing):
    k = _n_symbols(n)
    i = _shape(rng.choice([-1.0, 1.0], k).astype(np.complex128), n, timing)
    q = _shape(rng.choice([-1.0, 1.0], k).astype(np.complex128), n, timing, offset=SPS / 2)
    return i + 1j * q


def _gmsk(n, rng, timing):
    pad = 2 * PULSE_SPAN
    total = n + 2 * pad
    k = int(np.ceil(total / GMSK_PERIOD)) + 2
    bits = rng.choice([-1.0, 1.0], k)
    t = np.arange(total) + timing * GMSK_PERIOD / SPS
    nrz = bits[np.minimum((t / GMSK_PERIOD).astype(int), k - 1)]
    freq = np.convolve(nrz, _gaussian_taps(), mode="same")
    z = np.exp(1j * np.pi * GMSK_H * np.cumsum(freq) / GMSK_PERIOD)
    taps = raised_cosine(np.arange(-PULSE_SPAN, PULSE_SPAN + 1))
    z = np.convolve(z, taps / taps.sum(), mode="same")
    return z[pad:pad + n]


def message(n, rng, bandwidth=0.004):
    """Медленное случайное сообщение: гауссов шум, отфильтрованный по гауссовой АЧХ
    со среднеквадратичной шириной bandwidth (доли fs); нулевое среднее, единичное СКО."""
    m = 4 * n
    spec = np.fft.rfft(rng.standard_normal(m))
    f = np.fft.rfftfreq(m)
    x = np.fft.irfft(spec * np.exp(-0.5 * (f / bandwidth) ** 2), m)[:n]
    x = x - x.mean()
    return x / (x.std() + 1e-12)


def _analog_dataset(name, n, rng):
    t = np.arange(n)
    # WC и SC в датасете различаются только глубиной медленной модуляции огибающей
    depth = rng.uniform(0.015, 0.06) if name.endswith("WC") else rng.uniform(0.035, 0.12)
    if name.startswith("AM-DSB"):
        tone = np.cos(2 * np.pi * ANALOG_TONE * t + rng.uniform(0, 2 * np.pi))
        return tone * (1 + depth * message(n, rng))
    if name.startswith("AM-SSB"):
        return 1 + depth * message(n, rng)
    # FM: несущая +1/32 и девиация ~0,0015 fs; сообщение со своей постоянной составляющей в окне
    dev = rng.uniform(0.0007, 0.0023)
    inst = ANALOG_TONE + dev * (message(n, rng) + rng.normal(0, 0.8))
    return np.exp(2j * np.pi * np.cumsum(inst))


def _analog_textbook(name, n, rng):
    from scipy.signal import hilbert
    msg = message(n, rng, bandwidth=0.02)
    msg = msg / np.max(np.abs(msg))
    if name == "FM":
        return np.exp(2j * np.pi * np.cumsum(0.03 * msg))
    analytic = hilbert(msg) if "SSB" in name else msg            # SSB: верхняя боковая полоса
    carrier = 1.0 if name.endswith("WC") else 0.0
    return carrier + 0.7 * analytic


def modulate(name, n=config.SIGNAL_LEN, rng=None, timing=None, style="dataset"):
    """Сигнал без шума и без сдвигов фазы и частоты, единичной мощности."""
    rng = np.random.default_rng(rng)
    if timing is None:
        timing = rng.uniform(0, SPS)
    if name in CONSTELLATIONS:
        z = _digital(name, n, rng, timing)
    elif name == "OQPSK":
        z = _oqpsk(n, rng, timing)
    elif name == "GMSK":
        z = _gmsk(n, rng, timing)
    elif name in ANALOG:
        z = _analog_dataset(name, n, rng) if style == "dataset" else _analog_textbook(name, n, rng)
    else:
        raise ValueError(f"неизвестная модуляция {name!r}; есть {config.CLASSES}")
    z = np.asarray(z, dtype=np.complex128)
    return z / np.sqrt(np.mean(np.abs(z) ** 2))


def dataset_to_true_snr(snr_db):
    """SNR разметки RadioML -> отношение мощностей сигнала и шума на отсчёт, дБ."""
    return SNR_SCALE * snr_db + SNR_OFFSET_DB


def add_noise(z, snr_db, rng=None, snr_scale="dataset"):
    """Комплексный белый гауссов шум. snr_scale="dataset" — шкала разметки RadioML
    (настоящий SNR = 2·SNR + 1 дБ), "true" — отношение мощностей на отсчёт."""
    rng = np.random.default_rng(rng)
    true_db = dataset_to_true_snr(snr_db) if snr_scale == "dataset" else snr_db
    p = np.mean(np.abs(z) ** 2) * 10 ** (-true_db / 10)
    noise = rng.standard_normal(len(z)) + 1j * rng.standard_normal(len(z))
    return z + np.sqrt(p / 2) * noise


def generate(name, snr_db=None, *, freq_offset=0.0, phase=None, timing=None,
             n=config.SIGNAL_LEN, snr_scale="dataset", style="dataset", rng=None):
    """Один сигнал класса name.

    snr_db      — SNR (None — без шума), в шкале snr_scale;
    freq_offset — сдвиг частоты в долях частоты дискретизации (в стиле "dataset" к нему
                  добавляется малый случайный остаточный сдвиг, как в датасете);
    phase       — начальная фаза в радианах (None — случайная);
    timing      — тактовый сдвиг в отсчётах, 0 … 8 (None — случайный);
    style       — "dataset" (как в RadioML) или "textbook" (учебные AM/FM).
    Возвращает complex64 длины n с единичной средней мощностью.
    """
    rng = np.random.default_rng(rng)
    z = modulate(name, n, rng, timing, style)
    if phase is None:
        phase = rng.uniform(0, 2 * np.pi)
    if style == "dataset":
        freq_offset = freq_offset + rng.normal(0, RESIDUAL_CFO)
    z = z * np.exp(1j * (phase + 2 * np.pi * freq_offset * np.arange(n)))
    if snr_db is not None:
        z = add_noise(z, snr_db, rng, snr_scale)
    z = z / np.sqrt(np.mean(np.abs(z) ** 2))
    return z.astype(np.complex64)


def generate_batch(name, snr_db, count, seed=0, **kwargs):
    """count сигналов одного класса: массив (count, n) complex64."""
    rng = np.random.default_rng(seed)
    return np.stack([generate(name, snr_db, rng=rng, **kwargs) for _ in range(count)])
