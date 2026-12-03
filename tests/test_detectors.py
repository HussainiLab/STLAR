"""Numerical behaviour of the HFO detectors (Hilbert, STE, MNI).

These are the heart of STLAR and had no numerical coverage: `test_consensus.py`
exercises the voting logic that COMBINES detectors, not whether any detector
finds the right events. Every test here plants a burst of known frequency,
amplitude and timing in reproducible noise and asserts what comes back.

Verified deterministic across seeds before being written: noise-only input
yields zero detections from all three detectors, and a 150 Hz burst yields
exactly one.
"""
import numpy as np
import pytest

from hfoGUI.core.Score import hilbert_detect_events
from stlar.core.Detector import mni_detect_events, ste_detect_events

FS = 4800
DUR = 4.0
BURST_START, BURST_STOP = 2.0, 2.06          # seconds
RIPPLE_BAND = (100.0, 160.0)
FAST_RIPPLE_BAND = (250.0, 500.0)


def _signal(seed=0, freq=None, amp=12.0):
    """Reproducible unit-variance noise, optionally with a planted burst."""
    t = np.arange(0, DUR, 1 / FS)
    sig = np.random.default_rng(seed).standard_normal(len(t))
    if freq is not None:
        m = (t >= BURST_START) & (t < BURST_STOP)
        sig[m] += amp * np.sin(2 * np.pi * freq * t[m]) * np.hanning(m.sum())
    return sig


def _hilbert(sig, lo, hi):
    return np.asarray(hilbert_detect_events(
        sig, FS, epoch=2.0, sd_num=4, min_duration=10,
        min_freq=lo, max_freq=hi, required_peak_number=4))


def _ste(sig, lo, hi):
    return np.asarray(ste_detect_events(sig, FS, min_freq=lo, max_freq=hi))


def _mni(sig, lo, hi):
    # max_freq is accepted via **kwargs (see test_mni_without_max_freq_is_highpass)
    return np.asarray(mni_detect_events(sig, FS, min_freq=lo, max_freq=hi))


DETECTORS = [("hilbert", _hilbert), ("ste", _ste), ("mni", _mni)]
IDS = [n for n, _ in DETECTORS]


# --- true positives -------------------------------------------------------
@pytest.mark.parametrize("name,detect", DETECTORS, ids=IDS)
def test_detector_finds_a_planted_ripple(name, detect):
    events = detect(_signal(freq=150.0), *RIPPLE_BAND)
    assert len(events) >= 1, f"{name} missed a 150 Hz burst at 12 SD"

    # at least one event must overlap the planted window
    lo_ms, hi_ms = BURST_START * 1000, BURST_STOP * 1000
    assert any(e[1] >= lo_ms - 50 and e[0] <= hi_ms + 50 for e in events), (
        f"{name} detected {events[:3]} but nothing near {lo_ms:.0f}-{hi_ms:.0f} ms"
    )


@pytest.mark.parametrize("name,detect", DETECTORS, ids=IDS)
def test_detected_events_are_well_formed(name, detect):
    for start, stop in detect(_signal(freq=150.0), *RIPPLE_BAND):
        assert stop > start, f"{name} returned a non-positive duration"
        assert 0 <= start <= DUR * 1000
        assert 0 <= stop <= DUR * 1000


# --- true negatives -------------------------------------------------------
@pytest.mark.parametrize("name,detect", DETECTORS, ids=IDS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pure_noise_produces_no_detections(name, detect, seed):
    """A detector that fires on plain noise is useless; this is the false-positive floor."""
    events = detect(_signal(seed=seed), *RIPPLE_BAND)
    assert len(events) == 0, f"{name} found {len(events)} event(s) in pure noise"


@pytest.mark.parametrize("name,detect", DETECTORS, ids=IDS)
def test_a_fast_ripple_is_not_reported_in_the_ripple_band(name, detect):
    """Band selectivity: a 300 Hz burst must not surface in a 100-160 Hz search."""
    events = detect(_signal(freq=300.0), *RIPPLE_BAND)
    assert len(events) == 0, f"{name} leaked a 300 Hz burst into {RIPPLE_BAND} Hz"


@pytest.mark.parametrize("name,detect", DETECTORS, ids=IDS)
def test_the_same_burst_is_found_in_the_fast_ripple_band(name, detect):
    """Converse of the above - the 300 Hz burst is real, just out of band."""
    assert len(detect(_signal(freq=300.0), *FAST_RIPPLE_BAND)) >= 1, (
        f"{name} failed to find a 300 Hz burst in {FAST_RIPPLE_BAND} Hz"
    )


# --- documented API asymmetry --------------------------------------------
def test_mni_without_max_freq_is_highpass_not_bandpass():
    """mni_detect_events has NO max_freq in its signature - it is high-pass only.

    Passing only min_freq=100 therefore reports a 300 Hz burst, which is correct
    behaviour, not a bug. max_freq IS honoured, but via **kwargs
    (`kwargs.get('max_freq')`), so it is invisible in the signature and easy to
    omit. Pinned here so the asymmetry is noticed rather than rediscovered.
    """
    sig = _signal(freq=300.0)
    highpass_only = mni_detect_events(sig, FS, min_freq=100.0)
    band_limited = mni_detect_events(sig, FS, min_freq=100.0, max_freq=160.0)

    assert len(highpass_only) >= 1, "high-pass MNI should see the 300 Hz burst"
    assert len(band_limited) == 0, "max_freq passed via kwargs must exclude it"


# --- amplitude sensitivity ------------------------------------------------
@pytest.mark.parametrize("name,detect", DETECTORS, ids=IDS)
def test_a_negligible_burst_is_not_detected(name, detect):
    """A burst buried at noise level must not be reported."""
    assert len(detect(_signal(freq=150.0, amp=0.05), *RIPPLE_BAND)) == 0, (
        f"{name} reported an event for a 0.05 SD burst"
    )
