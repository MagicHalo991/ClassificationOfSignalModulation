"""Тесты генератора сигналов (source/generator.py): свойства с известным правильным ответом.

Запуск из корня проекта:  py -m tests.test_generator
Сходство с датасетом проверяет отдельный скрипт:  py -m scripts.validate_generator
"""

import sys
import traceback

import numpy as np

from source import config
from source import generator as G

N = config.SIGNAL_LEN
SPS = config.SAMPLES_PER_SYMBOL


def test_all_classes_shape_and_power():
    for name in config.CLASSES:
        for style in ("dataset", "textbook"):
            z = G.generate(name, 10, rng=1, style=style)
            assert z.shape == (N,) and z.dtype == np.complex64, (name, z.shape, z.dtype)
            assert np.all(np.isfinite(z)), name
            assert abs(np.mean(np.abs(z) ** 2) - 1) < 1e-4, name
    return f"{len(config.CLASSES)} классов × 2 стиля: длина {N}, complex64, мощность 1"


def test_reproducible():
    a = G.generate("16QAM", 5, rng=7)
    b = G.generate("16QAM", 5, rng=7)
    c = G.generate("16QAM", 5, rng=8)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    return "одинаковый seed — одинаковый сигнал, разный — разный"


def test_constellation_sizes():
    sizes = {"OOK": 2, "4ASK": 4, "8ASK": 8, "BPSK": 2, "QPSK": 4, "8PSK": 8, "16PSK": 16, "32PSK": 32,
             "16APSK": 16, "32APSK": 32, "64APSK": 64, "128APSK": 128,
             "16QAM": 16, "32QAM": 32, "64QAM": 64, "128QAM": 128, "256QAM": 256}
    for name, m in sizes.items():
        pts = G.CONSTELLATIONS[name]
        assert len(pts) == m and len(np.unique(np.round(pts, 9))) == m, name
    # крестообразные QAM: углы квадрата выброшены
    q32 = G.CONSTELLATIONS["32QAM"]
    assert np.max(np.abs(q32.real)) == 2.5 and not np.any((np.abs(q32.real) == 2.5) & (np.abs(q32.imag) == 2.5))
    return "число и различимость точек созвездий; у 32QAM нет угловых точек"


def test_pulse():
    # приподнятый косинус: 1 в нуле, нули в кратных периоду (кроме особых точек), симметричен
    t = np.arange(-40, 41) * G.PULSE_PERIOD / 8
    h = G.raised_cosine(t)
    assert abs(h[40] - 1) < 1e-12 and np.allclose(h, h[::-1])
    k = np.array([2, 3, 4]) * G.PULSE_PERIOD
    assert np.all(np.abs(G.raised_cosine(k)) < 1e-12)
    # особая точка t = ±period / (2β) конечна
    assert np.isfinite(G.raised_cosine(G.PULSE_PERIOD / (2 * G.PULSE_BETA)))
    return "импульс: 1 в нуле, симметричен, нули в кратных периоду, особые точки конечны"


def test_digital_symbols_at_8_sps():
    # без шума и при тактовом сдвиге 0 отсчёты 8k ближе всего к точкам созвездия BPSK
    z = G.modulate("BPSK", rng=3, timing=0.0)
    y = z[::SPS]
    evm = np.mean((np.abs(y.real) - np.mean(np.abs(y.real))) ** 2 + y.imag ** 2) / np.mean(np.abs(y) ** 2)
    evm_db = 10 * np.log10(evm)
    other = [np.mean(np.abs(z[k::SPS]) ** 2) for k in range(SPS)]
    assert int(np.argmax(other)) == 0, other
    assert np.allclose(z.imag, 0) and -24 < evm_db < -14, evm_db   # МСИ как в датасете (~ −17 дБ)
    return f"BPSK: максимум мощности на отсчётах 8k, EVM из-за МСИ импульса {evm_db:.1f} дБ"


def test_ask_unipolar_dc():
    # униполярная ASK: доля мощности постоянной составляющей = mean² / E[s²] ≈ 50 % для OOK
    z = G.generate_batch("OOK", None, 50, seed=1)
    dc = np.mean(np.abs(z.mean(1)) ** 2)
    assert 0.45 < dc < 0.6, dc
    return f"OOK: доля мощности на нулевой частоте {dc * 100:.0f} % (теория ≈ 50 %)"


def test_snr_scale():
    rng = np.random.default_rng(0)
    z = G.modulate("QPSK", rng=rng)
    for snr, scale, want in ((10, "true", 10.0), (5, "dataset", 11.0), (-4, "dataset", -7.0)):
        noisy = G.add_noise(z, snr, rng=rng, snr_scale=scale)
        noise = noisy - z
        got = 10 * np.log10(np.mean(np.abs(z) ** 2) / np.mean(np.abs(noise) ** 2))
        assert abs(got - want) < 0.5, (snr, scale, got)
    return "SNR: «true» — как задано, «dataset» — 2·SNR + 1 дБ (погрешность < 0,5 дБ)"


def test_freq_offset():
    f0 = 0.01
    z = G.generate("FM", None, freq_offset=f0, rng=2, style="textbook")
    zr = G.generate("FM", None, freq_offset=0.0, rng=2, style="textbook")
    # тот же seed: сигналы отличаются ровно множителем exp(j·2π·f0·n) и постоянной фазой
    ratio = z / zr
    inst = np.angle(ratio[1:] * np.conj(ratio[:-1])) / (2 * np.pi)
    assert np.allclose(inst, f0, atol=1e-6), inst[:5]
    return f"сдвиг частоты {f0} fs вносится точно"


def test_analog_dataset_style():
    # AM-DSB: тон 1/32 без несущей
    z = G.generate("AM-DSB-SC", None, rng=4)
    spec = np.abs(np.fft.fft(z)) ** 2
    f = np.fft.fftfreq(N)
    top = sorted(np.abs(f[np.argsort(spec)[-2:]]))
    assert np.allclose(top, 1 / 32) and spec[0] / spec.sum() < 1e-3, top
    # FM: средняя мгновенная частота около +1/32
    z = G.generate("FM", None, rng=5)
    fi = np.angle(z[1:] * np.conj(z[:-1])) / (2 * np.pi)
    assert abs(fi.mean() - 1 / 32) < 0.004, fi.mean()
    # AM-SSB: почти вся мощность — несущая
    z = G.generate("AM-SSB-WC", None, rng=6)
    assert np.abs(z.mean()) ** 2 > 0.98
    return "AM-DSB — тон 1/32 без несущей, FM — несущая +1/32, AM-SSB — несущая"


def test_gmsk_envelope():
    z = G.modulate("GMSK", rng=9)
    a = np.abs(z)
    assert 0.6 < a.min() and a.max() < 1.4, (a.min(), a.max())
    return f"GMSK после фильтра: огибающая {a.min():.2f}…{a.max():.2f} (в датасете ≈ 0,8…1,2)"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            print(f"PASS  {name}\n      {fn()}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\nИтого: {len(tests) - failed} из {len(tests)} прошли")
    return failed


if __name__ == "__main__":
    sys.exit(main())
