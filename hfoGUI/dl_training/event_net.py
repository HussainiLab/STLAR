"""Event network: a small 1-D CNN that gives the probability of an event at EVERY sample (needs PyTorch).

The 1.1.0 models give one answer per 100-ms window, so events are 150-200 ms long and neighbours are joined. This network
marks the event itself. About 29,000 parameters; trains and runs on a CPU.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d

from .event_signal import BANDS, network_input, events_from_threshold

FORMAT = 'stlar-event-network'
FORMAT_VERSION = 1


class _Block(nn.Module):
    def __init__(self, c, dilation):
        super().__init__()
        self.a = nn.Conv1d(c, c, 5, padding=2 * dilation, dilation=dilation)
        self.n = nn.GroupNorm(4, c)
        self.b = nn.Conv1d(c, c, 1)
        self.d = nn.Dropout(.1)

    def forward(self, x):
        return x + self.d(self.b(F.gelu(self.n(self.a(x)))))


class EventNet(nn.Module):
    def __init__(self, channels=2, width=24):
        super().__init__()
        self.i = nn.Conv1d(channels, width, 8, stride=2, padding=3)
        self.m = nn.Sequential(*[_Block(width, d) for d in (1, 2, 4, 8, 16, 1, 2, 4)])
        self.o = nn.ConvTranspose1d(width, 1, 4, stride=2, padding=1)

    def forward(self, x):
        return self.o(F.gelu(self.m(self.i(x)))).squeeze(1)


def fit(records, steps, seed=0, start=None, lr=None, length=512, batch=24, progress=None):
    """Train on records [{'animal', 'X': (2, n), 'L': labels (1 event, 0 background, -1 not scored)}].

    Every animal is drawn equally often, whatever its number of recordings or events. Records with 'noise': True hold noise
    that follows the loudness of a recording (all background); they are a third of the draws of their animal. Without them the
    network can pass for good by learning loudness alone.
    """
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    net = EventNet()
    if start is not None:
        net.load_state_dict(start)
    lr = lr or (3e-3 if start is None else 1e-3)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    by_animal = {}
    for r in records:
        known = np.flatnonzero(r['L'] >= 0)
        if len(known):
            on = np.flatnonzero(np.diff(np.r_[0, (r['L'] == 1).astype(np.int8)]) == 1)
            off = np.asarray(r.get('not_real_at', ()), int)           # events the scorer rejected
            by_animal.setdefault(r['animal'], []).append((r, on, off, known))
    if not any(len(q[1]) for v in by_animal.values() for q in v):
        raise ValueError('no events to learn from')
    animals = list(by_animal)
    net.train()
    for step in range(steps):
        X, Y = [], []
        for _ in range(batch):
            recs = by_animal[animals[g.integers(len(animals))]]
            fake = [q for q in recs if q[0].get('noise')]
            recs = fake if fake and g.random() < 1 / 3 else [q for q in recs if not q[0].get('noise')] or recs
            r, on, off, known = recs[g.integers(len(recs))]
            n, u = r['X'].shape[1], g.random()
            if len(on) and u < .5:
                c = int(g.choice(on)) + int(g.integers(-200, 200))
            elif len(off) and u < .75:
                c = int(g.choice(off)) + int(g.integers(-200, 200))
            else:
                c = int(known[g.integers(len(known))])
            a = int(np.clip(c - length // 2, 0, max(0, n - length)))
            x, y = r['X'][:, a:a + length], r['L'][a:a + length]
            if x.shape[1] < length:
                x = np.pad(x, ((0, 0), (0, length - x.shape[1])))
                y = np.pad(y, (0, length - len(y)), constant_values=-1)
            X.append(x * np.float32(np.exp(g.normal(0, .15))) * np.float32(g.choice([-1, 1])))
            Y.append(y)
        y = torch.from_numpy(np.stack(Y)).float()
        w = (y >= 0).float()
        loss = (F.binary_cross_entropy_with_logits(net(torch.from_numpy(np.stack(X))), y.clamp(0), reduction='none')
                * w).sum() / w.sum().clamp(1)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        sched.step()
        if progress and (step + 1) % 100 == 0:
            progress(f'step {step + 1}/{steps}, loss {loss.item():.3f}')
    return net.eval()


def probability(net, X, chunk=50000, margin=600):
    """Smoothed probability per sample. Computed in overlapping pieces; the result does not depend on the cuts."""
    n = X.shape[1]
    X = torch.from_numpy(np.pad(X, ((0, 0), (0, n % 2)))).unsqueeze(0)
    out = []
    net.eval()
    with torch.no_grad():
        for i in range(0, X.shape[2], chunk):
            s = max(0, i - margin)
            p = torch.sigmoid(net(X[:, :, s:i + chunk + margin]))[0].numpy()
            out.append(p[i - s:i - s + chunk])
    return gaussian_filter1d(np.concatenate(out)[:n], 3)


def events_from_probability(p, band, threshold, ok=None):
    spec = BANDS[band]
    if ok is not None:
        p = np.where(ok, p, 0)
    return events_from_threshold(p, spec['fs'], threshold, min_ms=spec['min_ms'], merge_ms=spec['min_ms'])


def save_model(path, net, band, threshold, info):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'Output already exists: {path}')
    torch.save({'format': FORMAT, 'format_version': FORMAT_VERSION, 'band': band, 'threshold': float(threshold),
                'info': info, 'state': net.state_dict()}, str(path))


def load_model(path):
    """(network, dict with band, threshold, info). Only weights and plain values are read, never code."""
    if not Path(path).is_file():
        raise FileNotFoundError(f'Model not found: {path}')
    try:
        d = torch.load(str(path), map_location='cpu', weights_only=True)
        if d.get('format') != FORMAT:
            raise ValueError
    except Exception:
        raise ValueError(f'{path} is not an event network made by train-events (models made by train-dl / export-dl '
                         'run with dl-batch)') from None
    if d['format_version'] > FORMAT_VERSION:
        raise ValueError(f'{path} was made by a newer STLAR; update STLAR to use it')
    net = EventNet()
    net.load_state_dict(d.pop('state'))
    return net.eval(), d


def detect_events(x, fs, model_path, threshold=None):
    """Events ([start_ms, stop_ms]), the highest probability in each, and the settings used."""
    net, m = load_model(model_path)
    t = m['threshold'] if threshold is None else float(threshold)
    X, ok = network_input(x, fs, m['band'])
    p = probability(net, X)
    ev, fn = events_from_probability(p, m['band'], t, ok), BANDS[m['band']]['fs']
    top = np.array([p[int(a * fn):max(int(b * fn), int(a * fn) + 1)].max() for a, b in ev])
    return ev * 1000, top, {'band': m['band'], 'threshold': t, 'threshold_from_model': threshold is None}
