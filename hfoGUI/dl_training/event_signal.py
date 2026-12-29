"""Signal steps of the event network (train-events / events-batch / scoring-page). NumPy and SciPy only, no PyTorch.

The network sees two channels, each divided by the spread (median absolute deviation) of the WHOLE recording, so the
size of an event is kept: the 1.1.0 models z-score every 100-ms window, which removes it.

Ripples and fast ripples use the same network at two sampling rates. A fast ripple sampled 2.5 times faster has the same
shape, in samples, as a ripple, so a model trained on ripples can be the starting point for fast ripples.
"""
from fractions import Fraction

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt

# name: (sampling rate of the network, band of its second channel, default band of the other detectors)
BANDS = {
    'ripple': {'fs': 1250, 'channel_hz': (80.0, 300.0), 'detector_hz': (100.0, 250.0), 'min_ms': 10.0},
    'fast_ripple': {'fs': 3125, 'channel_hz': (200.0, 750.0), 'detector_hz': (250.0, 500.0), 'min_ms': 4.0},
}


def runs(mask):
    """[start, stop) index pairs of the True stretches."""
    d = np.diff(np.r_[0, np.asarray(mask).astype(np.int8), 0])
    return np.c_[np.flatnonzero(d == 1), np.flatnonzero(d == -1)]


def valid_samples(x, fs, flat_s=0.05):
    """False where the signal does not change for flat_s or longer (e.g. the zeros that end most .egf files)."""
    ok = np.ones(len(x), bool)
    for a, b in runs(np.r_[np.diff(x) == 0, False]):
        if (b - a) / fs >= flat_s:
            ok[a:b + 1] = False
    return ok


def spread(v):
    s = 1.4826 * np.median(np.abs(v - np.median(v)))
    return s if s > 0 else (np.std(v) or 1.0)


def _band(x, fs, lo, hi):
    return sosfiltfilt(butter(4, [lo, hi], 'band', fs=fs, output='sos'), x)


def network_input(x, fs, band):
    """(2, n) float32 input at the network's rate and a mask of the samples that hold signal."""
    spec = BANDS[band]
    fn, (lo, hi) = spec['fs'], spec['channel_hz']
    if fs < fn * 0.999:
        raise ValueError(f'{band} events need a recording sampled at {fn} Hz or more; this one has {fs:g} Hz')
    x = np.asarray(x, float)
    ok = valid_samples(x, fs)
    if ok.sum() < fs:
        raise ValueError('the recording holds less than 1 s of signal')
    r = Fraction(int(round(fn)), int(round(fs)))
    y = resample_poly(x - np.median(x[ok]), r.numerator, r.denominator)
    k = ok[np.minimum((np.arange(len(y)) * fs / fn).astype(int), len(ok) - 1)]
    a = sosfiltfilt(butter(2, 2.0 * fn / 1250.0, 'high', fs=fn, output='sos'), y)
    b = _band(y, fn, lo, hi)
    return np.stack([np.clip(a / spread(a[k]) / 5, -10, 10), np.clip(b / spread(b[k]) / 5, -20, 20)]).astype('f4'), k


def size_z(x, fs, lo, hi):
    """Smoothed (4 ms) band envelope in spreads above its median; -9 where there is no signal."""
    x = np.asarray(x, float)
    ok = valid_samples(x, fs)
    e = gaussian_filter1d(np.abs(hilbert(_band(x - np.median(x[ok]), fs, lo, hi))), .004 * fs)
    return np.where(ok, (e - np.median(e[ok])) / spread(e[ok]), -9.0)


def events_from_threshold(p, fs, threshold, min_ms=0.0, max_ms=np.inf, merge_ms=0.0):
    """Events (s): stretches above threshold/2 that reach the threshold."""
    u, h = runs(p >= threshold / 2), runs(p >= threshold)
    if not len(h):
        return np.zeros((0, 2))
    u = u[np.unique(np.searchsorted(u[:, 0], h[:, 0], side='right') - 1)] / float(fs)
    d = (u[:, 1] - u[:, 0]) * 1000
    u = u[(d >= min_ms) & (d < max_ms)]
    out = []
    for a, b in u:
        if out and (a - out[-1][1]) * 1000 < merge_ms:
            out[-1][1] = b
        else:
            out.append([a, b])
    return np.array(out).reshape(-1, 2)


def overlaps(a, b):
    """For each interval of a: does any interval of b touch it?"""
    a, b = np.asarray(a, float).reshape(-1, 2), np.asarray(b, float).reshape(-1, 2)
    if not len(a) or not len(b):
        return np.zeros(len(a), bool)
    b = b[np.argsort(b[:, 0])]
    m = np.maximum.accumulate(b[:, 1])
    j = np.searchsorted(b[:, 0], a[:, 1], side='right') - 1
    return (j >= 0) & (m[np.maximum(j, 0)] >= a[:, 0])


def match_one_to_one(detected, scored):
    """Number of detected-scored pairs that overlap, each event used once.

    Counting plain overlap instead would give a perfect score to one 'event' that covers the whole recording.
    """
    d = np.asarray(detected, float).reshape(-1, 2)
    s = np.asarray(scored, float).reshape(-1, 2)
    # earliest stop first is optimal for pairing intervals
    d, s = d[np.argsort(d[:, 1], kind='stable')], s[np.argsort(s[:, 0], kind='stable')]
    free, n = np.ones(len(s), bool), 0
    for a, b in d:
        k = np.flatnonzero(free & (s[:, 0] <= b) & (s[:, 1] >= a))
        if len(k):
            free[k[np.argmin(s[k, 1])]] = False
            n += 1
    return n


def f1_score(tp, n_detected, n_scored):
    return 2.0 * tp / (n_detected + n_scored) if n_detected + n_scored else np.nan


def auc(real, value):
    """Chance that a real event has a higher value than one that is not real (0.5 = guessing)."""
    real, value = np.asarray(real, bool), np.asarray(value, float)
    if real.all() or not real.any():
        return np.nan
    from scipy.stats import rankdata
    n = real.sum()
    return (rankdata(value)[real].sum() - n * (n + 1) / 2) / (n * (len(real) - n))
