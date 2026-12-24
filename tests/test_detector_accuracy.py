"""Detector accuracy on a realistic background (1/f LFP + theta), with known ground truth.

Pins two 2026-12 fixes:
- STE and MNI validated their "4 peaks above 5 SD" rule on the RAW broadband signal, where theta
  and 1/f power set the SD; nearly every ripple and every fast ripple was rejected (2/10 ripples
  and 0/8 fast ripples found at 8x the band RMS). Validation now uses the band-filtered signal.
- Hilbert: an event split by an epoch boundary was merged with its end set to the START of the
  second part.
"""
import numpy as np
import pytest

from hfoGUI.core.Score import hilbert_detect_events
from stlar.core.Detector import ste_detect_events, mni_detect_events

FS = 4800


def _background(dur, seed):
    rng = np.random.default_rng(seed)
    n = int(FS * dur); t = np.arange(n) / FS
    F = np.fft.rfft(rng.standard_normal(n)); f = np.fft.rfftfreq(n, 1 / FS)
    F[1:] /= np.sqrt(f[1:]); F[0] = 0
    x = np.fft.irfft(F, n); x *= 60 / x.std()
    return x + 80 * np.sin(2 * np.pi * 8 * t) + 3 * rng.standard_normal(n), t


def _band_rms(x, lo, hi):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, [lo, hi], 'band', fs=FS, output='sos'), x).std()


def _plant(x, t, starts, freq, dur, amp):
    for s in starts:
        m = (t >= s) & (t < s + dur)
        x[m] += amp * np.sin(2 * np.pi * freq * (t[m] - s)) * np.hanning(m.sum())
    return x


DET = {
    "hilbert": lambda x, lo, hi: hilbert_detect_events(x, FS, epoch=300, sd_num=4, min_duration=10, min_freq=lo,
                                                       max_freq=hi, required_peak_number=4, required_peak_sd=5.0),
    "ste": lambda x, lo, hi: ste_detect_events(x, FS, threshold=5.0, min_freq=lo, max_freq=hi),
    # published MNI detector (default since 2026-12) and STLAR's RMS-percentile detector (the pre-2026-12 "MNI")
    "mni": lambda x, lo, hi: mni_detect_events(x, FS, min_freq=lo, max_freq=hi),
    "rms_percentile": lambda x, lo, hi: mni_detect_events(x, FS, method="percentile", threshold_percentile=95.0,
                                                          min_freq=lo, max_freq=hi),
}
CASES = [("ripple", 150, 0.05, (80, 250)), ("fast_ripple", 350, 0.02, (250, 500))]


@pytest.fixture(scope="module")
def recording():
    x, t = _background(60, seed=11)
    r_amp = 8 * np.sqrt(2) * _band_rms(x, 80, 250)
    fr_amp = 8 * np.sqrt(2) * _band_rms(x, 250, 500)
    r_starts = np.arange(3, 60, 9.0)            # 7 ripples
    fr_starts = r_starts + 4.0                  # 7 fast ripples, far from the ripples
    x = _plant(x, t, r_starts, 150, 0.05, r_amp)
    x = _plant(x, t, fr_starts, 350, 0.02, fr_amp)
    return x, {"ripple": r_starts, "fast_ripple": fr_starts}


def _matches(det_ms, starts, dur):
    det = np.asarray(det_ms, dtype=float).reshape(-1, 2) / 1000
    hits = [det[(det[:, 0] < s + dur) & (det[:, 1] > s)] for s in starts]
    return det, hits


@pytest.mark.parametrize("name", list(DET))
@pytest.mark.parametrize("kind,freq,dur,band", CASES, ids=[c[0] for c in CASES])
def test_finds_large_events_in_their_band(recording, name, kind, freq, dur, band):
    x, truth = recording
    det, hits = _matches(DET[name](x, *band), truth[kind], dur)
    found = sum(len(h) > 0 for h in hits)
    assert found >= len(truth[kind]) - 1, f"{name} found {found}/{len(truth[kind])} {kind}s"
    other = "fast_ripple" if kind == "ripple" else "ripple"
    stray = [d for d in det if not any((d[0] < s + dur) and (d[1] > s) for s in truth[kind])]
    assert len(stray) == 0, f"{name}: {len(stray)} detections outside the planted {kind}s ({other}s at other times)"
    for s, h in zip(truth[kind], hits):
        if len(h):
            assert abs(h[0, 0] - s) < 0.02 and abs(h[-1, 1] - (s + dur)) < 0.02


@pytest.mark.parametrize("name", list(DET))
@pytest.mark.parametrize("band", [(80, 250), (250, 500)])
def test_no_detections_on_lfp_background(name, band):
    x, _ = _background(120, seed=5)
    assert len(DET[name](x, *band)) == 0


def test_hilbert_merges_an_event_split_by_the_epoch_boundary():
    x, t = _background(20, seed=2)
    amp = 10 * np.sqrt(2) * _band_rms(x, 80, 250)
    x = _plant(x, t, [9.97], 150, 0.08, amp)      # 80-ms ripple across the 10-s epoch boundary
    ev = np.asarray(hilbert_detect_events(x, FS, epoch=10, sd_num=4, min_duration=10, min_freq=80, max_freq=250,
                                          required_peak_number=4, required_peak_sd=5.0)).reshape(-1, 2) / 1000
    near = ev[(ev[:, 0] < 10.05) & (ev[:, 1] > 9.97)]
    assert len(near) == 1
    assert near[0, 1] > 10.02                      # the merged event ends after the boundary
