"""Independent wavelet peak-shape baseline. Not the original Delphos plugin."""

import numpy as np
import torch
from torch import nn

dev = "cuda" if torch.cuda.is_available() else "cpu"


# 24 voices/octave, 6-ish cycles, complex analytic Gabor, 2 kHz-scale time resolution.
hz = 125 * 2 ** (np.arange(65) / 24)
t = np.arange(-80, 81) / 2048
wave = np.exp(2j * np.pi * hz[:, None] * t) * np.exp(
    -0.5 * (hz[:, None] * t / 0.92) ** 2
)
wave -= wave.mean(1, keepdims=True)
bank = torch.tensor(
    np.vstack([wave.real, wave.imag])[:, None], dtype=torch.float32, device=dev
)


def widths(u):
    mid = u.shape[1] // 2
    mask = u < u[:, mid, None] * 0.5
    a = np.column_stack([mask[:, mid::-1], np.ones(len(u), bool)]).argmax(1)
    b = np.column_stack([mask[:, mid:], np.ones(len(u), bool)]).argmax(1)
    return a + b - 1


@torch.no_grad()
def scan(x):
    y = torch.tensor(x.copy(), device=dev)[None, None]
    z = nn.functional.conv1d(y - y.mean(), bank, padding=80)[0]
    a, b = z.chunk(2, 0)
    # Robust sigma of real wavelet coefficients from a deterministic subsample.
    v = a[:, ::16]
    sig = (v - v.median(1, keepdim=True).values).abs().median(
        1, keepdim=True
    ).values / 0.67448975
    p = (a.square() + b.square()) / sig.square().clamp_min(1e-12)
    mx = nn.functional.max_pool2d(p[None], (3, 5), stride=1, padding=(1, 2))[0]
    i, j = torch.where((p == mx) & (p >= 30))
    keep = (i >= 24) & (i <= 48) & (j >= 100) & (j < len(x) - 100)
    i, j = i[keep], j[keep]
    if not len(j):
        return []
    dt = widths(
        p[i[:, None], j[:, None] + torch.arange(-64, 65, device=dev)].cpu().numpy()
    )
    df = widths(
        p[i[:, None] + torch.arange(-16, 17, device=dev), j[:, None]].cpu().numpy()
    )
    power = p[i, j].cpu().numpy()
    freq = hz[i.cpu().numpy()]
    times = j.cpu().numpy()
    ratio = dt * freq / (2048 * 2 * np.sqrt(np.log(2)) * 0.92)
    # FWHM at least 1.4x impulse response, at most 0.65 octave spread.
    sel = (ratio >= 1.4) & (df <= 15)
    events = []
    for k in np.argsort(-power):
        if sel[k] and all(abs(times[k] - e[0]) > 2048 * 0.020 for e in events):
            events.append(
                [
                    int(times[k]),
                    float(freq[k]),
                    float(power[k]),
                    float(ratio[k]),
                    int(df[k]),
                ]
            )
    return sorted(events)
