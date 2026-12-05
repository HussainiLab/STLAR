"""Stockwell transform (TF plots): frequency axis and band-limit arguments (2026-12 fixes:
`minfreq < 0 | minfreq > nyquist` never fired and raised TypeError for float limits; the
frequency axis divided by n-1 instead of n for odd lengths)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hfoGUI"))
from core.TFA_Functions import stran_psd


@pytest.mark.parametrize("n", [4800, 4801, 2399])
def test_stockwell_peaks_at_true_frequencies(n):
    fs = 4800
    t = np.arange(n) / fs
    x = 50 * np.sin(2 * np.pi * 150 * t) + 20 * np.sin(2 * np.pi * 400 * t)
    power, _, f = stran_psd(x, fs, minfreq=0, maxfreq=600)
    m = power.mean(axis=1)
    for lo, hi, f0, amp in ((100, 200, 150, 25), (350, 450, 400, 10)):     # |S| = A/2 for a sinusoid
        sel = (f > lo) & (f < hi)
        k = np.argmax(np.where(sel, m, 0))
        assert abs(f[k] - f0) <= fs / n
        assert m[k] == pytest.approx(amp, rel=0.05)
    assert np.allclose(np.diff(f), fs / n)


def test_float_and_out_of_range_limits():
    x = np.random.default_rng(0).standard_normal(960)
    _, _, f = stran_psd(x, 4800, minfreq=10.5, maxfreq=500.0)
    assert f.min() >= 10.5 and f.max() <= 500.0
    _, _, f = stran_psd(x, 4800, minfreq=-5, maxfreq=5000)
    assert f.min() == 0 and f.max() <= 2400
