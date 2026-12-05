"""Deep-learning pipeline end to end on a tiny synthetic dataset:
prepare-dl -> train-dl -> export-dl -> dl_classify_segments / dl-batch loader.

Pins 2026-12 fixes:
- dl_classify_segments zero-padded every segment to the longest one in the call and z-scored
  INCLUDING the padding (training z-scores each segment on its own samples), so a segment's
  probability depended on the other segments.
- A train-dl checkpoint (best.pt) could not be loaded by dl_classify_segments or dl-batch; both
  then fell back SILENTLY to an energy / RMS heuristic whose output was reported as DL results.
- prepare-dl called bits2uV with the .set path only, which always failed, so segments stayed in bits.
"""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from hfoGUI.core.Detector import dl_classify_segments, load_dl_model
from test_axona_io import _write_lfp, _write_set, ADC_MV, GAIN

FS = 4800
SCALE = ADC_MV * 1000 / (GAIN * 32768)        # uV per bit in the synthetic .set


def _cli(*args):
    r = subprocess.run([sys.executable, "-m", "stlar", *args], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    d = tmp_path_factory.mktemp("dl")
    rng = np.random.default_rng(0)
    n = FS * 120
    t = np.arange(n) / FS
    x = rng.standard_normal(n) * 20.0                       # uV
    pos_t = np.arange(1.0, 119.0, 1.0)
    rng.shuffle(pos_t)
    pos, neg = np.sort(pos_t[:59]), np.sort(pos_t[59:])
    for s in pos:                                           # 150 Hz, 40 ms ripples
        m = (t >= s) & (t < s + 0.04)
        x[m] += 150 * np.sin(2 * np.pi * 150 * (t[m] - s)) * np.hanning(m.sum())
    _write_lfp(d / "s.egf", np.round(x / SCALE).astype("<i2"), FS, "<i2")
    _write_set(d / "s.set")
    eoi = pd.DataFrame({"start_ms": np.r_[pos, neg] * 1000, "stop_ms": np.r_[pos, neg] * 1000 + 40,
                        "label": [1] * len(pos) + [0] * len(neg)})
    eoi.to_csv(d / "eoi.csv", index=False)
    prep = d / "prep"
    _cli("prepare-dl", "--eoi-file", str(d / "eoi.csv"), "--egf-file", str(d / "s.egf"),
         "--set-file", str(d / "s.set"), "-o", str(prep), "--split-train-val")
    models = d / "models"
    _cli("train-dl", "--train", str(prep / "manifest_train.csv"), "--val", str(prep / "manifest_val.csv"),
         "--epochs", "8", "--model-type", "1", "--num-workers", "0", "--no-plot", "--out-dir", str(models))
    _cli("export-dl", "--ckpt", str(models / "best.pt"), "--ts", str(d / "model_ts.pt"),
         "--onnx", str(d / "model.onnx"), "--model-type", "1", "--example-len", "192")
    sig = np.round(x / SCALE) * SCALE
    return dict(d=d, prep=prep, ckpt=models / "best.pt", ts=d / "model_ts.pt", onnx=d / "model.onnx",
                sig=sig, eoi=eoi)


def test_prepare_dl_segments_are_in_microvolts(pipeline):
    man = pd.read_csv(pipeline["prep"] / "manifest.csv")
    seg = np.load(man.segment_path.iloc[0])
    assert 5 < seg.std() < 200                     # uV scale (raw bits would be ~1000x larger)


def test_checkpoint_and_torchscript_agree_and_separate_classes(pipeline):
    ev = pipeline["eoi"][["start_ms", "stop_ms"]].to_numpy()
    p_ck, _ = dl_classify_segments(pipeline["sig"], FS, ev, str(pipeline["ckpt"]))
    p_ts, _ = dl_classify_segments(pipeline["sig"], FS, ev, str(pipeline["ts"]))
    assert np.allclose(p_ck, p_ts, atol=1e-5)
    lab = pipeline["eoi"].label.to_numpy()
    assert p_ck[lab == 1].min() > p_ck[lab == 0].max()          # every ripple outranks every noise segment


def test_onnx_agrees_with_torchscript(pipeline):
    pytest.importorskip("onnxruntime")
    if not pipeline["onnx"].exists():
        pytest.skip("ONNX export not produced")
    ev = pipeline["eoi"][["start_ms", "stop_ms"]].to_numpy()[:20]
    p_ts, _ = dl_classify_segments(pipeline["sig"], FS, ev, str(pipeline["ts"]))
    p_ox, _ = dl_classify_segments(pipeline["sig"], FS, ev, str(pipeline["onnx"]))
    assert np.allclose(p_ts, p_ox, atol=1e-4)


def test_probability_does_not_depend_on_other_segments(pipeline):
    ev = pipeline["eoi"][["start_ms", "stop_ms"]].to_numpy()[:10]
    alone, _ = dl_classify_segments(pipeline["sig"], FS, ev, str(pipeline["ckpt"]))
    with_long = np.vstack([ev, [[50_000, 50_400]]])            # a 400-ms segment in the same call
    mixed, _ = dl_classify_segments(pipeline["sig"], FS, with_long, str(pipeline["ckpt"]))
    assert np.allclose(alone, mixed[:10], atol=1e-6)


def test_missing_or_bad_model_raises(pipeline, tmp_path):
    ev = np.array([[1000.0, 1040.0]])
    with pytest.raises(RuntimeError):
        dl_classify_segments(pipeline["sig"], FS, ev, str(tmp_path / "nope.pt"))
    bad = tmp_path / "bad.pt"
    torch.save({"something": 1}, bad)
    with pytest.raises(RuntimeError):
        load_dl_model(bad)


def test_dl_batch_detector_loads_checkpoint(pipeline):
    from hfoGUI.core.Detector import ParamDL, _LocalDLDetector
    det = _LocalDLDetector(ParamDL(sample_freq=FS, model_path=str(pipeline["ckpt"]), threshold=0.5,
                                   batch_size=32, window_size=0.04, overlap=0.5))
    assert det.model is not None and not isinstance(det.model, dict)
