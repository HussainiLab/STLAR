"""Seconds throughout. Extra predictions count against event precision."""

import json
from functools import lru_cache

import numpy as np
import pandas as pd


def match(ref, positive, predictions, tolerance=0.05):
    ref = np.asarray(ref, float)
    positive = np.asarray(positive, bool)
    predictions = np.asarray(predictions, float)
    if (
        ref.shape != positive.shape
        or tolerance <= 0
        or not np.isfinite(ref).all()
        or not np.isfinite(predictions).all()
    ):
        raise ValueError("Bad event input")
    if np.any(np.diff(np.sort(ref)) <= 2 * tolerance):
        raise ValueError("Reference windows overlap")
    hit = (abs(ref[:, None] - predictions[None, :]) <= tolerance + 1e-12).any(1)
    tp = int((hit & positive).sum())
    return hit, {"tp": tp, "fp": len(predictions) - tp, "fn": int(positive.sum()) - tp}


@lru_cache(maxsize=1)
def load_net(path):
    from .experimental import multilabel_cnn as cnn

    ck = cnn.torch.load(path, map_location=cnn.dev, weights_only=True)
    if ck["labels"] != ["ripple", "fr", "spike"]:
        raise ValueError("Unexpected output order")
    net = cnn.model()
    net.load_state_dict(ck["weights"])
    return net.eval(), ck["cut"]


def evaluate(x, wavelet=False, checkpoint=None):
    from .production import detect

    e, labels = detect(x)
    centers = e.mean(axis=1) / 1000
    calls = {
        "STLAR": centers,
        "STLAR labeled": centers[np.isin(labels, ["fast ripple", "both"])],
    }
    if wavelet:
        from .experimental.wavelet_detector import scan

        calls["Wavelet"] = np.array([row[0] / 2048 for row in scan(x)])
    if checkpoint:
        from scipy.signal import find_peaks

        from .experimental import multilabel_cnn as cnn

        net, cut = load_net(checkpoint)

        @cnn.torch.no_grad()
        def predict(k):
            windows = x[k[:, None] + np.arange(-512, 512)]
            return np.concatenate(
                [
                    net(cnn.features(w)).sigmoid().cpu().numpy()[:, 1]
                    for w in np.array_split(windows, (len(k) + 255) // 256)
                ]
            )

        for name in ["STLAR", "Wavelet"]:
            if name not in calls:
                continue
            t = calls[name]
            k = np.rint(2048 * t).astype(int)
            valid = (k >= 512) & (k <= len(x) - 512)
            calls[name + " + CNN"] = (
                t[valid][predict(k[valid]) > cut] if valid.any() else np.array([])
            )
        k = np.arange(512, len(x) - 511, 80)
        peaks = find_peaks(np.r_[0, predict(k), 0], height=cut, distance=3)[0] - 1
        calls["CNN scan"] = k[peaks] / 2048
    return calls


def summarize(ref, output):
    rows = []
    with (output / "detections.jsonl").open() as f:
        for line in f:
            j, methods = json.loads(line)
            r = ref[ref.col == j]
            for name, p in methods.items():
                for tol in [0.025, 0.05]:
                    hit, counts = match(r.time, r.fr, p, tol)
                    spikes = r.label.to_numpy() == "Spike"
                    rows.append(
                        dict(
                            method=name,
                            tol=tol,
                            col=j,
                            snr=r.snr.iloc[0],
                            source=r.source.iloc[0],
                            spikes=int(spikes.sum()),
                            spike_hits=int(hit[spikes].sum()),
                            **counts,
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(output / "channels.csv", index=False)
    for group in [None, "snr", "source"]:
        keys = ["method", "tol"] + ([group] if group else [])
        t = df.groupby(keys)[["tp", "fp", "fn", "spikes", "spike_hits"]].sum()
        t["precision"] = t.tp / (t.tp + t.fp)
        t["recall"] = t.tp / (t.tp + t.fn)
        t["f1"] = 2 * t.tp / (2 * t.tp + t.fp + t.fn)
        t["spike_rate"] = t.spike_hits / t.spikes
        t.to_csv(output / ((group or "summary") + ".csv"))
