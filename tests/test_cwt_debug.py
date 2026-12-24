"""CWT scalogram debugging: SegmentDataset(use_cwt=True, debug_cwt_dir=...) writes PNG scalograms.

Needs PyTorch (hfoGUI.dl_training.data); skipped without it. This used to be a demo script named test_*.py that
imported torch at module level, so collecting it aborted the whole suite in a core-only (torch-less) install.
"""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch", reason="DL extras (PyTorch) not installed")


def _manifest(directory, num_samples=6, fs=4800):
    rng = np.random.default_rng(0)
    t = np.arange(fs // 10) / fs              # 100 ms segments
    rows = []
    for i in range(num_samples):
        sig = 0.5 * rng.standard_normal(len(t))
        if i % 2 == 0:
            sig += np.sin(2 * np.pi * 150 * t)     # "HFO": 150 Hz oscillation
        p = directory / f"seg_{i:04d}.npy"
        np.save(p, sig.astype(np.float32))
        rows.append({"segment_path": str(p), "label": int(i % 2 == 0)})
    path = directory / "manifest.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_cwt_debug_writes_scalogram_images(tmp_path):
    from hfoGUI.dl_training.data import SegmentDataset
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    debug_dir = tmp_path / "cwt_scalograms"
    ds = SegmentDataset(str(_manifest(data_dir)), use_cwt=True, fs=4800, debug_cwt_dir=str(debug_dir))
    assert len(ds) == 6
    for i in range(3):
        x, y = ds[i]
        assert x.ndim == 3 and x.shape[0] == 1 and x.shape[1] == 64, x.shape    # (1, freq, time)
        assert float(y) in (0.0, 1.0)
    assert list(debug_dir.glob("*.png")), "no CWT scalogram images were generated"
