"""Stand-out detector (command: standout-batch): events that rise above their own surroundings and are narrow in frequency.

1. Smoothed band envelope; its peak must be `standout` times the median envelope around it. Detectors that compare with the
   whole recording (Hilbert, STE, MNI) also pick up background that is merely louder for a while.
2. Shape check: the power gain over background ABOVE the band is compared with the gain IN the band. An oscillation raises its
   own band; muscle noise, spikes and movement raise everything. Broadband events are dropped (or kept and marked).
3. The same rule is run on noise that is loud and quiet when the recording is; the share of events it finds there is reported.

The limits hold for the presets below only: they were set with loudness-following noise and with spikes, spike bursts, muscle
noise and oscillations injected into recordings (docs/STANDOUT_DETECTOR.md).
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, hilbert, sosfiltfilt, welch

from ..batch_status import UsageError

PRESETS = {
    'lec-ripple': {'band_hz': (100., 160.), 'near_s': .060, 'far_s': .250, 'standout': 3.7, 'above_hz': (250., 500.),
                   'max_broadness': -.4, 'window_s': .1},
    'ca1-ripple': {'band_hz': (100., 250.), 'near_s': .060, 'far_s': .250, 'standout': 4.5, 'above_hz': (300., 550.),
                   'max_broadness': 0., 'window_s': .1},
    'fast-ripple': {'band_hz': (250., 500.), 'near_s': .030, 'far_s': .150, 'standout': 2.2, 'above_hz': (560., 800.),
                    'max_broadness': -1.55, 'window_s': .05},
}
MIN_Z, MIN_MS, MAX_MS = 3.5, 4., 250.


def _runs(mask):
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.c_[np.flatnonzero(d == 1), np.flatnonzero(d == -1)]


def _find(x, ok, fs, p):
    """Peak sample, edges (half of the peak) and stand-out of every burst that passes step 1; also the band envelope."""
    b = sosfiltfilt(butter(4, p['band_hz'], 'band', fs=fs, output='sos'), x)
    e = gaussian_filter1d(np.abs(hilbert(b)), .004 * fs)
    med = np.median(e[ok])
    z = np.where(ok, (e - med) / max(1.4826 * np.median(np.abs(e[ok] - med)), 1e-12), -9)
    near, far, out = int(p['near_s'] * fs), int(p['far_s'] * fs), []
    for i, j in _runs(z >= MIN_Z / 2):
        c = i + int(np.argmax(z[i:j]))
        if not MIN_MS <= (j - i) / fs * 1000 < MAX_MS or z[c] < MIN_Z or c < far or c >= len(x) - far:
            continue
        k = np.r_[c - far:c - near, c + near:c + far]
        k = k[ok[k]]
        if len(k) <= far - near:                                     # signal on one side only: at a cut, or an edge of a gap
            continue
        s = e[c] / np.median(e[k])
        if s < p['standout']:
            continue
        a = d = c
        while a > c - far and e[a - 1] > e[c] / 2:
            a -= 1
        while d < c + far - 1 and e[d + 1] > e[c] / 2:
            d += 1
        out.append((c, a, d + 1, s, z[c]))
    return np.array(out).reshape(-1, 5)


def _broadness(x, ok, fs, p, peaks, rng, n=1500):
    """log2 of (power gain above the band / power gain in the band) for the window around each peak. 0 = equally broad."""
    w = int(p['window_s'] * fs)
    size = max(w, int(fs / 2))
    win, f = np.hanning(w), np.fft.rfftfreq(size, 1 / fs)

    def power(i):
        s = x[i:i + w]
        return np.abs(np.fft.rfft((s - s.mean()) * win, size)) ** 2
    start = rng.integers(0, len(x) - w, 4 * n)
    start = [i for i in start if ok[i] and ok[i + w - 1] and ok[i + w // 2]][:n]
    usual = gaussian_filter1d(np.median([power(i) for i in start], 0), 16 * size / fs)
    inside = (f >= p['band_hz'][0]) & (f <= p['band_hz'][1])
    above = (f >= p['above_hz'][0]) & (f <= p['above_hz'][1])
    out = []
    for c in peaks.astype(int):
        g = power(int(np.clip(c - w // 2, 0, len(x) - w))) / usual
        out.append(np.log2(g[above].mean() / g[inside].mean()))
    return np.array(out)


def mains_hum(x, fs, band_hz):
    """50 or 60 if harmonics of the mains stick out in the band (4 times the power beside them), else None."""
    f, p = welch(x, fs, nperseg=int(2 * fs))
    n = {}
    for h in (50, 60):
        k = np.arange(np.ceil(band_hz[0] / h), band_hz[1] // h + 1) * h
        r = [p[np.abs(f - q) <= .6].max() / np.median(p[(np.abs(f - q) > 3) & (np.abs(f - q) < 12)]) for q in k]
        n[h] = np.mean(np.array(r) > 4) if len(r) else 0            # 300 Hz belongs to both: take the better fit
    h = max(n, key=n.get)
    return h if n[h] > 0 else None


def standout_detect_events(data, fs, preset=None, standout=None, shape_check=True, noise_check=True, seed=0, params=None, ok=None):
    """Events [start_ms, stop_ms] (all bursts that stand out), a table of their measures and a summary.

    table: peak_s, stand_out, peak_z, broadness, broadband (True = fails the shape check).
    params: limits in place of a preset (same keys); ok: samples to use (default: all but flat stretches). Both serve Study.py.
    """
    from ..dl_training.event_signal import valid_samples
    from ..dl_training.scoring_page import noise_like
    if params is None and preset not in PRESETS:
        raise UsageError(f'unknown preset {preset}; choose from {", ".join(PRESETS)}')
    p = dict(params or PRESETS[preset])
    p['standout'] = float(standout or p['standout'])
    need = 2.05 * (p['above_hz'][1] if shape_check else p['band_hz'][1])
    if fs < need:
        raise UsageError(f'{preset} needs a recording sampled at {need:.0f} Hz or more; this one has {fs:g} Hz'
                         + (' (--no-shape-check needs less)' if shape_check else ''))
    x = np.asarray(data, float)
    prepared = ok is not None                                        # gaps are already zero, as in the LEC analysis
    ok = np.asarray(ok, bool) if prepared else valid_samples(x, fs)
    if ok.sum() < 10 * fs:
        raise ValueError('the recording holds less than 10 s of signal')
    if not prepared:
        x = np.where(ok, x - np.median(x[ok]), 0.)
    rng = np.random.default_rng(seed)
    ev = _find(x, ok, fs, p)
    broad = _broadness(x, ok, fs, p, ev[:, 0], rng) if shape_check and len(ev) else np.full(len(ev), np.nan)
    table = {'peak_s': ev[:, 0] / fs, 'stand_out': ev[:, 3], 'peak_z': ev[:, 4], 'broadness': broad, 'broadband': broad > p['max_broadness']}
    info = dict(p, preset=preset, shape_check=bool(shape_check), n_standing_out=len(ev), n_broadband=int(table['broadband'].sum()),
                mains_hum_hz=mains_hum(x, fs, p['band_hz']))
    if noise_check:
        y = noise_like(x, fs, p['band_hz'], rng)
        minutes = [ok.sum() / fs / 60, len(y) / fs / 60]
        n = len(_find(y, np.ones(len(y), bool), fs, p))
        info['standing_out_per_min'], info['noise_per_min'] = len(ev) / minutes[0], n / minutes[1]
    return ev[:, 1:3] / fs * 1000, table, info
