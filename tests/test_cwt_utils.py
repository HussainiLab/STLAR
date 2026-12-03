"""Correctness of the vendored Morlet CWT.

SciPy 1.15 removed ``signal.cwt`` and ``signal.morlet2``; cwt_utils reimplements
both. These tests pin the MATH, not just the absence of a crash — without them a
silently wrong reimplementation would still "pass" by returning an array.
"""
import numpy as np
import pytest

from hfoGUI.dl_training.cwt_utils import (
    _cwt_morlet2,
    _morlet2,
    compute_cwt_scalogram,
)

FS = 4800


# --- the wavelet itself ----------------------------------------------------
def test_morlet2_matches_its_closed_form():
    M, s, w = 200.0, 8.0, 6.0
    got = _morlet2(M, s, w)
    x = (np.arange(0, M) - (M - 1.0) / 2) / s
    want = np.sqrt(1.0 / s) * (
        np.exp(1j * w * x) * np.exp(-0.5 * x ** 2) * np.pi ** (-0.25)
    )
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_morlet2_length_follows_float_M():
    """SciPy passed a FLOAT M; arange(0, M) then yields ceil(M) samples.

    Casting M to int would shift the wavelet centre by a fraction of a sample
    and quietly change every scalogram, so the float behaviour is pinned here.
    """
    assert len(_morlet2(123.45, 8.0, 6.0)) == 124
    assert len(_morlet2(124.0, 8.0, 6.0)) == 124
    assert len(_morlet2(123.0, 8.0, 6.0)) == 123
    # same length, different centre -> float and int M are NOT interchangeable
    frac = _morlet2(123.45, 8.0, 6.0)
    whole = _morlet2(124.0, 8.0, 6.0)
    assert frac.shape == whole.shape
    assert not np.allclose(frac, whole)


def test_morlet2_is_centred_and_decays():
    m = np.abs(_morlet2(201.0, 10.0, 6.0))
    assert int(np.argmax(m)) == pytest.approx(100, abs=1)
    assert m[0] < m.max() * 1e-3 and m[-1] < m.max() * 1e-3


# --- the transform ---------------------------------------------------------
def test_cwt_output_shape_and_dtype():
    data = np.random.default_rng(0).standard_normal(512)
    widths = np.array([4.0, 8.0, 16.0])
    out = _cwt_morlet2(data, widths, w=6.0)
    assert out.shape == (3, 512)
    assert np.iscomplexobj(out)
    assert np.isfinite(out).all()


@pytest.mark.parametrize("f_true", [120.0, 200.0, 350.0])
def test_scalogram_peaks_at_the_true_frequency(f_true):
    """A pure tone must light up the row for its own frequency."""
    t = np.arange(0, 0.25, 1 / FS)
    sig = np.sin(2 * np.pi * f_true * t)
    sig = (sig - sig.mean()) / sig.std()

    n_freqs, f_min, f_max = 64, 80, 500
    scal = compute_cwt_scalogram(sig, fs=FS, freq_min=f_min,
                                 freq_max=f_max, num_freqs=n_freqs)
    assert scal.shape[0] == n_freqs

    freqs = np.linspace(f_min, f_max, n_freqs)
    # ignore edges, where the convolution is contaminated
    core = scal[:, scal.shape[1] // 4: -scal.shape[1] // 4]
    peak_hz = freqs[int(np.argmax(core.mean(axis=1)))]
    bin_w = freqs[1] - freqs[0]
    assert abs(peak_hz - f_true) <= 2 * bin_w, (
        f"peak at {peak_hz:.0f} Hz, expected {f_true:.0f} Hz"
    )


def test_scalogram_is_log_scaled_and_finite():
    sig = np.random.default_rng(1).standard_normal(2048)
    scal = compute_cwt_scalogram(sig, fs=FS)
    assert np.isfinite(scal).all()
    assert (scal >= 0).all(), "log1p of power must be non-negative"
