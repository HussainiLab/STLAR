"""Labels for detected events (command: label-events): ripple, fast ripple, both, or broadband.

Two separate questions are asked of every event: does it hold a ripple, and does it hold a fast ripple? So one event can be
both. An oscillation raises the spectrum in one place; spikes, muscle noise and movement raise it everywhere above some
frequency. A ripple that comes with spikes is still a ripple.

No scores and no stored model are needed. Known events (oscillations alone and together, spikes, muscle noise) are added to
quiet moments of the same recording, at the size of the events to be labelled, and the two questions are learned from their
spectra. The limits let FALSE_SHARE of the added spikes and muscle noise pass. A fast ripple must also have a peak of its own.
How well the known events are recognised is measured on known events that were not used for learning, and reported with the
labels.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.signal.windows import dpss

LOW_HZ, HIGH_HZ, WINDOW_S, N_BINS, FALSE_SHARE = 30., 480., .1, 24, .05
RIPPLE_HZ, FAST_HZ, GAMMA_HZ = (100., 200.), (250., 480.), (30., 90.)
# kind of known event: (holds a ripple, holds a fast ripple)
KINDS = {'ripple': (1, 0), 'fast ripple': (0, 1), 'ripple + fast ripple': (1, 1), 'ripple on gamma': (1, 0),
         'fast ripple on gamma': (0, 1), 'ripple + spikes': (1, 0), 'spikes': (0, 0), 'muscle noise': (0, 0)}
LABELS = np.array([['broadband', 'fast ripple'], ['ripple', 'both']])
MIN_FS = 1200.


def _bandpass(x, fs, band):
    return sosfiltfilt(butter(4, band, 'band', fs=fs, output='sos'), x)


def _envelope(x, fs, band):
    return np.abs(hilbert(_bandpass(x, fs, band)))


class _Spectrum:
    """Multitaper spectrum around a sample, as log power in N_BINS bins spaced evenly on a log scale."""

    def __init__(self, fs):
        self.half = int(round(WINDOW_S * fs / 2))
        self.tapers = dpss(2 * self.half, 2.5, 4)
        self.n = int(round(3 * WINDOW_S * fs))
        f = np.fft.rfftfreq(self.n, 1 / fs)
        edge = np.geomspace(LOW_HZ, HIGH_HZ + .1, N_BINS + 1)
        bins = [np.flatnonzero((f >= a) & (f < b)) for a, b in zip(edge[:-1], edge[1:])]
        self.bins = [b for b in bins if len(b)]
        self.hz = np.array([f[b].mean() for b in self.bins])

    def power(self, pieces):
        s = pieces - pieces.mean(1, keepdims=True)
        p = (np.abs(np.fft.rfft(s[:, None] * self.tapers[None], self.n)) ** 2).mean(1)
        return np.stack([p[:, b].mean(1) for b in self.bins], 1) + 1e-30

    def cut(self, x, centres):
        return x[np.asarray(centres)[:, None] + np.arange(-self.half, self.half)]


def _known_event(kind, fs, rng):
    """(parts, band of each part) of one known event, 0.25 s long, each part with a peak envelope of 1 in its band."""
    n = int(round(.25 * fs))
    t = (np.arange(n) - n // 2) / fs
    low = butter(4, min(HIGH_HZ, .45 * fs), 'low', fs=fs, output='sos')

    def wave(lo, hi, sd_lo, sd_hi, shift=0.):
        c, sd, f = rng.uniform(-shift, shift), rng.uniform(sd_lo, sd_hi), rng.uniform(lo, hi)
        wander = np.cumsum(rng.normal(0, 1, n)) * rng.uniform(0, .06) * np.sqrt(4800 / fs)
        return np.exp(-(t - c) ** 2 / 2 / sd ** 2) * np.cos(2 * np.pi * f * (t - c) + wander)

    def spikes(k, sd):
        fine = 8                                                     # spikes are shorter than a sample at low rates
        u = (np.arange(n * fine) - n * fine // 2) / fs / fine
        v = np.zeros(n * fine)
        for c in rng.normal(0, sd, k):
            w = (u - c) / .00025
            v += rng.uniform(.4, 1) * (np.exp(-w ** 2 / 2) - .45 * np.exp(-(w - 2.2) ** 2 / 4.4))
        return v.reshape(n, fine).mean(1)

    ripple, fast = (lambda: wave(100, 200, .010, .022, .008)), (lambda: wave(260, 440, .005, .012))
    gamma = lambda: wave(40, 85, .015, .035)
    parts = {'ripple': lambda: [(wave(100, 200, .010, .022), RIPPLE_HZ)],
             'fast ripple': lambda: [(fast(), FAST_HZ)],
             'ripple + fast ripple': lambda: [(fast(), FAST_HZ), (ripple(), RIPPLE_HZ)],
             'ripple on gamma': lambda: [(ripple(), RIPPLE_HZ), (gamma(), GAMMA_HZ)],
             'fast ripple on gamma': lambda: [(fast(), FAST_HZ), (gamma(), GAMMA_HZ)],
             'ripple + spikes': lambda: [(ripple(), RIPPLE_HZ), (spikes(rng.integers(4, 16), .008), FAST_HZ)],
             'spikes': lambda: [(spikes(rng.integers(3, 20), rng.uniform(.003, .015)), None)],
             'muscle noise': lambda: [(sosfiltfilt(butter(2, rng.uniform(20, 80), 'high', fs=fs, output='sos'), rng.normal(size=n))
                                       * np.exp(-t ** 2 / 2 / rng.uniform(.008, .03) ** 2), None)]}[kind]()
    return [(sosfiltfilt(low, y), band) for y, band in parts]


def _own_peak(v, hz):
    """How far the highest bin of the fast-ripple range rises above the lowest bin between 180 Hz and that peak."""
    fast, low = np.flatnonzero(hz >= FAST_HZ[0]), int(np.argmax(hz >= 180))
    top = fast[0] + np.argmax(v[:, fast], 1)
    return np.array([row[k] - row[low:k + 1].min() for row, k in zip(v, top)])


def _learn(X, kind, answers, weight=3.):
    """Softmax regression over the kinds, on the standardized bins and their squares.

    Learning the kinds, not the two answers, lets events with the same answer look different (a ripple alone, with spikes, with
    gamma). Returns a function giving, for each question, the log odds of all kinds that answer it with yes.
    """
    mu, sd, n = X.mean(0), X.std(0) + 1e-9, len(answers)
    Y = np.eye(n)[kind]

    def design(v):
        z = (v - mu) / sd
        return np.c_[z, z ** 2, np.ones(len(z))]
    Z = design(X)

    def total(s, axis=1):
        m = s.max(axis, keepdims=True)
        return (m + np.log(np.exp(s - m).sum(axis, keepdims=True)))[:, 0]

    def loss(b):
        b = b.reshape(-1, n)
        s = Z @ b
        t = total(s)
        r = b.copy()
        r[-1] = 0
        return (t - (s * Y).sum(1)).sum() + weight * (r ** 2).sum() / 2, (Z.T @ (np.exp(s - t[:, None]) - Y) + weight * r).ravel()
    b = minimize(loss, np.zeros(Z.shape[1] * n), jac=True, method='L-BFGS-B', options={'maxiter': 200}).x.reshape(-1, n)
    answers = np.asarray(answers, bool)

    def odds(v):
        s = design(v) @ b
        return np.stack([total(s[:, answers[:, q]]) - total(s[:, ~answers[:, q]]) for q in range(answers.shape[1])], 1)
    return odds


def label_events(data, fs, events_ms, band_hz, ok=None, per_kind=200, folds=5, seed=0):
    """Label events ([start_ms, stop_ms]) that were detected in band_hz.

    Returns a table (dict of columns: label, ripple_score, fast_ripple_score; a score above 0 means yes; '' = not judged, too
    close to a gap or an end) and a summary with the share of each kind of known event that was given each label.
    """
    from ..dl_training.event_signal import valid_samples
    if fs < MIN_FS:
        raise ValueError(f'label-events needs a recording sampled at {MIN_FS:g} Hz or more; this one has {fs:g} Hz')
    band_hz = (float(band_hz[0]), min(float(band_hz[1]), HIGH_HZ))
    if not 0 < band_hz[0] < band_hz[1]:
        raise ValueError(f'the band of the detector must start below {HIGH_HZ:g} Hz')
    x = np.asarray(data, float)
    prepared = ok is not None
    ok = np.asarray(ok, bool) if prepared else valid_samples(x, fs)
    if ok.sum() < 10 * fs:
        raise ValueError('the recording holds less than 10 s of signal')
    if not prepared:
        x = np.where(ok, x - np.median(x[ok]), 0.)
    rng, S, events = np.random.default_rng(seed), _Spectrum(fs), np.asarray(events_ms, float).reshape(-1, 2) / 1000
    env, usual, unit = {}, {}, {}
    for b in {RIPPLE_HZ, FAST_HZ, GAMMA_HZ, band_hz}:
        env[b] = _envelope(x, fs, b)
        usual[b] = np.median(env[b][ok])
        unit[b] = 1.4826 * np.median(np.abs(env[b][ok] - usual[b]))

    # where each event is strongest, and how strong
    n, pad = len(x), int(round(.125 * fs)) + 1
    bad = np.r_[0, np.cumsum(~ok)]
    whole = lambda c: c >= pad and c < n - pad and bad[c + pad] == bad[c - pad]
    centre = np.array([a + int(np.argmax(env[band_hz][a:max(b, a + 1)])) if 0 <= a < n else -1
                       for a, b in (events * fs).astype(int)], int)
    use = np.array([whole(c) for c in centre], bool)
    if not use.any():
        raise ValueError('no event lies fully inside the signal')
    size = (env[band_hz][centre[use]] - usual[band_hz]) / unit[band_hz]

    # quiet moments: nothing large in either band within a tenth of a second
    draw = rng.integers(pad, n - pad, 8000)
    m = int(.1 * fs)
    quiet = np.array([c for c in draw if whole(c) and all(env[b][c - m:c + m].max() < usual[b] + 4 * unit[b]
                                                         for b in (RIPPLE_HZ, FAST_HZ))], int)
    if len(quiet) < 50:
        raise ValueError(f'only {len(quiet)} quiet moments found (50 are needed): this recording is loud nearly all the time')
    background = np.median(np.log(S.power(S.cut(x, quiet[:400]))), 0)

    def shape(pieces):
        v = np.log(S.power(pieces)) - background
        return v - v.mean(1, keepdims=True)

    kinds, pieces = [], []
    for kind in KINDS:
        for _ in range(per_kind):
            z = max(float(rng.choice(size)), 3.)
            y = 0.
            for j, (part, band) in enumerate(_known_event(kind, fs, rng)):
                band = band or band_hz                               # broadband: as large as a real event where it was detected
                # real ripples come with anything from hardly any spikes to many
                scale = z if j == 0 else z * rng.uniform(.05 if kind == 'ripple + spikes' else .5, 1.2)
                y = y + part / _envelope(part, fs, band).max() * (usual[band] + scale * unit[band])
            c, h = int(rng.choice(quiet)), len(y) // 2
            pieces.append(x[c - S.half:c + S.half] + y[h - S.half:h + S.half])
            kinds.append(kind)
    K, kinds = shape(np.array(pieces)), np.array(kinds)
    E = shape(S.cut(x, centre[use]))
    fold = np.arange(len(kinds)) % folds                             # the kinds stand in blocks: every fold holds all of them
    broad = np.isin(kinds, ['spikes', 'muscle noise'])
    number, answers = np.array([list(KINDS).index(k) for k in kinds]), list(KINDS.values())
    score, known = np.full((len(events), 2), np.nan), np.zeros((len(kinds), 2))
    for f in range(folds):
        known[fold == f] = _learn(K[fold != f], number[fold != f], answers)(K[fold == f])
    limit = np.quantile(known[broad], 1 - FALSE_SHARE, axis=0)
    known -= limit
    score[use] = _learn(K, number, answers)(E) - limit
    # a fast ripple must also have a peak of its own: real ripples come with uneven power above them that looks like one
    peak, own = _own_peak(K, S.hz), _own_peak(E, S.hz)
    least = np.quantile(peak[~np.array(answers, bool)[number, 1]], 1 - FALSE_SHARE)
    known[:, 1] = np.minimum(known[:, 1], peak - least)
    score[use, 1] = np.minimum(score[use, 1], own - least)
    yes = lambda v: LABELS[(v[:, 0] > 0).astype(int), (v[:, 1] > 0).astype(int)]
    label = np.full(len(events), '', dtype='U12')
    label[use] = yes(score[use])
    names = ['ripple', 'fast ripple', 'both', 'broadband']
    got = yes(known)
    info = {'band_hz': list(band_hz), 'n_events': len(events), 'n_not_judged': int((~use).sum()),
            'labels': {k: int((label == k).sum()) for k in names},
            'known_events': {k: {v: round(float((got[kinds == k] == v).mean()), 3) for v in names} for k in KINDS},
            'per_kind': per_kind, 'false_share': FALSE_SHARE, 'seed': seed}
    right = [np.mean((known[kinds == k] > 0) == np.array(KINDS[k], bool)) for k in KINDS]
    info['known_answers_right'] = round(float(np.mean(right)), 3)
    return {'label': label, 'ripple_score': score[:, 0], 'fast_ripple_score': score[:, 1]}, info
