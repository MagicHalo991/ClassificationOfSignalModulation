"""Единственное место с настройками проекта: пути, классы, параметры разбиения и преобразований."""

from pathlib import Path

# ---------------------------------------------------------------- пути
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_FILE = RAW_DIR / "GOLD_XYZ_OSC.0001_1024.hdf5"
CACHE_DIR = DATA_DIR / "cache"
SPLIT_FILE = DATA_DIR / "splits" / "split.npz"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

# ---------------------------------------------------------------- датасет
# Исправленный порядок классов (classes-fixed.json), а не classes.txt.
CLASSES = (
    "OOK", "4ASK", "8ASK", "BPSK", "QPSK", "8PSK", "16PSK", "32PSK",
    "16APSK", "32APSK", "64APSK", "128APSK",
    "16QAM", "32QAM", "64QAM", "128QAM", "256QAM",
    "AM-SSB-WC", "AM-SSB-SC", "AM-DSB-WC", "AM-DSB-SC",
    "FM", "GMSK", "OQPSK",
)
NUM_CLASSES = len(CLASSES)

SNRS = tuple(range(-20, 31, 2))  # 26 уровней, дБ
SIGNAL_LEN = 1024

# ---------------------------------------------------------------- разбиение
SAMPLES_PER_CELL = 1024             # сигналов на пару (класс, SNR)
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)  # train / val / test
SEED = 42

# Опыт с объёмом данных (14 декабря): вариант «4096» — все сигналы датасета (4096 на пару);
# val и test — те же сигналы, что в основном разбиении, остальные (~3789 на пару) — train.
# Своё разбиение и кэш; запуски получают суффикс _d4096. Включается use_data("4096").
DATA_VARIANTS = ("1024", "4096")
DATA_4096_SPLIT = DATA_DIR / "splits" / "split_4096.npz"
DATA_4096_CACHE = DATA_DIR / "cache_4096"
DATA = "1024"           # текущий вариант; менять только через use_data
RUN_SUFFIX = ""         # добавляется к имени запуска (чекпойнт, история)

# Малые доли train: «эпоха» — не меньше этой доли полного train (выборка повторяется),
# чтобы при 1 % и 5 % шагов было не в 20–100 раз меньше, а проверок на val — не больше.
SMALL_FRACTION_EPOCH = 0.2

# ---------------------------------------------------------------- изображения
IMG_SIZE = 64
REPRESENTATIONS = ("spectrogram", "scalogram", "constellation")  # основные
EXTRA_REPRESENTATIONS = ("iq_density",)                          # вспомогательные, для сравнения
ALL_REPRESENTATIONS = REPRESENTATIONS + EXTRA_REPRESENTATIONS

# Опыт с разрешением: те же представления на сетке 128x128 (имя с суффиксом _128).
# Спектрограмма — окно STFT 128 и 128 окон; созвездие и плотность I/Q — гистограмма 128x128.
HIRES_SIZE = 128
HIRES_SUFFIX = "_128"
HIRES_REPRESENTATIONS = ("spectrogram_128", "constellation_128", "iq_density_128")
CACHE_REPRESENTATIONS = ALL_REPRESENTATIONS + HIRES_REPRESENTATIONS   # всё, что бывает в кэше


def rep_base(name):
    """Имя представления без суффикса разрешения: constellation_128 -> constellation."""
    return name[:-len(HIRES_SUFFIX)] if name.endswith(HIRES_SUFFIX) else name


def rep_size(name):
    """Сторона изображения представления в пикселях."""
    return HIRES_SIZE if name.endswith(HIRES_SUFFIX) else IMG_SIZE

# Спектрограмма
# 64 окна по STFT_WINDOW отсчётов, расставленные равномерно внутри сигнала, без дополнения
STFT_WINDOW = 64

# Скалограмма
CWT_WAVELET = "cmor1.5-1.0"
CWT_SCALE_MIN = 2.0
CWT_SCALE_MAX = 64.0
# Против краевого эффекта сигнал перед CWT продолжается в обе стороны на CWT_PAD отсчётов
# авторегрессией порядка CWT_AR_ORDER (после CWT продолжение отрезается).
# Огибающая cmor1.5 на масштабе 64 имеет σ ≈ 40 отсчётов, 256 — с большим запасом.
CWT_PAD = 256
CWT_AR_ORDER = 32

# Диаграмма созвездия и плотность I/Q: квадрат [-CONST_RANGE, CONST_RANGE]
CONST_RANGE = 2.5
# Отсчётов на символ в RadioML 2018.01A: созвездие строится по каждому 8-му отсчёту
SAMPLES_PER_SYMBOL = 8

# ---------------------------------------------------------------- модели и обучение (см. docs/models.md)
IQ_CACHE = CACHE_DIR / "iq_raw.npy"   # исходные I/Q, float16 (N, 2, 1024), мощность нормирована

# Входы моделей на изображениях: имя модели -> каналы (представления из кэша)
MODEL_INPUTS = {
    "spectrogram": ("spectrogram",),
    "scalogram": ("scalogram",),
    "constellation": ("constellation", "iq_density"),   # общие оси I/Q -> два канала одной картинки
    "constellation_1ch": ("constellation",),            # абляция: без канала плотности I/Q
    "constellation_128": ("constellation_128", "iq_density_128"),   # опыт с разрешением 128x128
    "spectrogram_128": ("spectrogram_128",),
}
HIRES_MODELS = ("constellation_128", "spectrogram_128")
IQ_MODEL = "iq_raw"                                     # эталон: 1D CNN на исходных I/Q
FUSION_BRANCHES = ("spectrogram", "scalogram", "constellation")
ALL_MODELS = tuple(MODEL_INPUTS) + (IQ_MODEL, "fusion")

WIDTHS = (32, 64, 128, 256)     # каналы четырёх стадий ResNet
IQ_KERNEL = 7                   # длина свёрток 1D-сети (символ = 8 отсчётов)
DROPOUT = 0.3

BATCH_SIZE = 512
EPOCHS = 30
LR = 2e-3                       # пиковый шаг обучения (после разогрева)
WARMUP_EPOCHS = 1
WEIGHT_DECAY = 5e-4             # кроме BatchNorm и смещений
LABEL_SMOOTHING = 0.05
SEEDS = (0, 1, 2)

# Только для моделей 128x128 (опыт 13 декабря: точность на val скакала между эпохами).
# На val проверяется и сохраняется скользящее среднее весов (EMA); в журнал дополнительно
# пишется val исходных весов и исходных весов с пересчитанными статистиками BatchNorm.
# Модели 64x64 обучены без этого — при сравнении оговорить.
EMA_MODELS = HIRES_MODELS
EMA_DECAY = 0.999               # горизонт ~1000 шагов ≈ 1 эпоха
BN_RECAL_BATCHES = 50           # пакетов train для пересчёта статистик BatchNorm (только журнал)

FUSION_HEAD_EPOCHS = 3          # сначала учится только голова, ветви заморожены
FUSION_FULL_EPOCHS = 10         # затем вся сеть
FUSION_LR = 3e-4


# ---------------------------------------------------------------- выбор варианта данных
_DEFAULT_PATHS = {"SPLIT_FILE": SPLIT_FILE, "CACHE_DIR": CACHE_DIR, "IQ_CACHE": IQ_CACHE}


def use_data(variant):
    """Переключает разбиение, кэш и суффикс запусков: '1024' (основной) или '4096'."""
    global SPLIT_FILE, CACHE_DIR, IQ_CACHE, DATA, RUN_SUFFIX
    if variant not in DATA_VARIANTS:
        raise ValueError(f"вариант данных {variant!r}, допустимы {DATA_VARIANTS}")
    if variant == "1024":
        SPLIT_FILE, CACHE_DIR, IQ_CACHE = (_DEFAULT_PATHS[k] for k in ("SPLIT_FILE", "CACHE_DIR", "IQ_CACHE"))
        RUN_SUFFIX = ""
    else:
        SPLIT_FILE, CACHE_DIR = DATA_4096_SPLIT, DATA_4096_CACHE
        IQ_CACHE = DATA_4096_CACHE / "iq_raw.npy"
        RUN_SUFFIX = "_d4096"
    DATA = variant
