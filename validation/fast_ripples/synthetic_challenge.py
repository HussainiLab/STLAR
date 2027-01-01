"""Matched FR-band energy challenge. Each trace contains seven paired sets."""

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt


def trial(tr, r):
    # Synthesize at 8192 Hz, then polyphase anti-alias and decimate.
    hi = 8192
    sec = 60
    n = hi * sec
    f = np.fft.rfftfreq(n, 1 / hi)
    b = np.fft.irfft(
        np.fft.rfft(r.normal(size=n))
        * (1 + (f / r.uniform(20, 85)) ** 2) ** (-r.uniform(0.45, 0.95) / 2)
    )
    b /= b.std()
    sos = butter(4, [250, 500], fs=hi, btype="bandpass", output="sos")
    ref = np.std(sosfiltfilt(sos, b))
    y = b.copy()
    t = np.arange(-1024, 1024) / hi
    rows = []
    for j in range(7):
        hz = r.uniform(280, 455)
        w = r.uniform(0.008, 0.018)
        pol = r.choice([-1, 1])
        db = [6, 12, 18][tr % 3]
        env = np.exp(-0.5 * (t / w) ** 2)
        osc = env * np.sin(2 * np.pi * (hz * t + 470 * t * t) + r.uniform(0, 2 * np.pi))

        def sp(u):
            return np.exp(-(abs(u / 0.00038) ** 1.7)) - 0.5 * np.exp(
                -(abs((u - 0.00072) / 0.00057) ** 1.8)
            )

        train = sum(
            sp(t - k / hz - r.normal(0, 0.00012)) * np.exp(-0.5 * (k / hz / w) ** 2)
            for k in range(-8, 9)
        )
        signals = {
            "osc": osc,
            "spike": sp(t),
            "train": train,
            "EMG": env
            * sosfilt(
                butter(3, [90, 750], fs=hi, btype="bandpass", output="sos"),
                r.normal(size=len(t)),
            ),
            "line": env * np.sin(2 * np.pi * 360 * t),
            "mixed": osc + sp(t) * 4,
            "ringing": sosfilt(
                butter(6, [hz - 45, hz + 45], fs=hi, btype="bandpass", output="sos"),
                sp(t),
            ),
            "step": (abs(t) < 0.003).astype(float),
        }
        for i, k in enumerate(r.permutation(list(signals))):
            x = signals[k]
            norm = np.sqrt(np.mean(sosfiltfilt(sos, x)[abs(t) <= 0.025] ** 2))
            center = 2 + 8 * j + i
            y[center * hi - 1024 : center * hi + 1024] += (
                pol * x * ref * 10 ** (db / 20) / norm
            )
            rows.append([tr, j, center, k, hz, db])
    return resample_poly(y, 1, 4).astype("float32"), rows


def main():
    import argparse
    from pathlib import Path

    import pandas as pd

    from .evaluate_detectors import evaluate

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--wavelet", action="store_true")
    p.add_argument("--traces", type=int, default=60)
    args = p.parse_args()
    if not 1 <= args.traces <= 60:
        p.error("traces must be in 1..60")
    args.output.mkdir(parents=True, exist_ok=False)
    r = np.random.default_rng(84923)
    out = []
    for tr in range(args.traces):
        x, meta = trial(tr, r)
        calls = evaluate(x, args.wavelet, args.checkpoint)
        for trace, pair, sec, kind, hz, db in meta:
            out.append(
                {
                    "trace": trace,
                    "pair": pair,
                    "sec": sec,
                    "kind": kind,
                    "frequency": hz,
                    "band_db": db,
                    **{
                        name: bool(np.any(abs(times - sec) <= 0.05))
                        for name, times in calls.items()
                    },
                }
            )
    df = pd.DataFrame(out)
    df.to_csv(args.output / "events.csv", index=False)
    df.groupby("kind")[list(calls)].mean().to_csv(args.output / "rates.csv")


if __name__ == "__main__":
    main()
