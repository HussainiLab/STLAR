"""Call STLAR with the published-MNI majority FR profile on a 2048 Hz trace."""

import numpy as np

from hfoGUI.core.Detector import consensus_detect_events
from hfoGUI.core.EventLabels import label_events

band = {"min_freq": 250.0, "max_freq": 500.0}


def detect(trace):
    y = trace.astype(float)
    e, info = consensus_detect_events(
        y,
        2048,
        dict(
            epoch=300.0,
            sd_num=4.0,
            min_duration=10.0,
            required_peak_number=6,
            required_peak_sd=3.0,
            boundary_fraction=0.3,
            **band,
        ),
        dict(threshold=5.0, window_size=0.01, overlap=0.5, **band),
        dict(method="published", **band),
        "majority",
        20.0,
        True,
    )
    if info.get("failed_detectors"):
        raise ValueError(info)
    labels = label_events(y, 2048, e, (250.0, 500.0))[0]["label"] if len(e) else []
    if len(e) != len(labels):
        raise RuntimeError("Missing labels")
    return np.asarray(e).reshape(-1, 2), np.asarray(labels, dtype=str)
