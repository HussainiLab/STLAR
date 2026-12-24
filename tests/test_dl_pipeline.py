"""Deep-learning pipeline end to end on a tiny synthetic dataset:
prepare-dl -> train-dl -> export-dl -> dl_classify_segments / dl-batch loader.

Pins 2026-12 fixes:
- dl_classify_segments zero-padded every segment to the longest one in the call and z-scored
  INCLUDING the padding (training z-scores each segment on its own samples), so a segment's
  probability depended on the other segments.
- A train-dl checkpoint (best.pt) could not be loaded by dl_classify_segments or dl-batch; both
  then fell back SILENTLY to an energy / RMS heuristic whose output was reported as DL results.
- prepare-dl called bits2uV with the .set path only, which always failed, so segments stayed in bits.
Clean-install test (2026-12): export-dl required --onnx (TorchScript-only export failed); a requested ONNX that could
not be written was a warning with exit 0; the ONNX graph had a fixed batch of 1 (onnxruntime failed at batch > 1);
the dl-batch scan could not load .onnx at all; `train-dl --use-cwt` without --model-type crashed.
"""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from hfoGUI.core.Detector import dl_classify_segments, load_dl_model
from test_axona_io import _write_lfp, _write_set, ADC_MV, GAIN

FS = 4800
SCALE = ADC_MV * 1000 / (GAIN * 32768)        # uV per bit in the synthetic .set


ONNX_EXPORT = all(importlib.util.find_spec(m) for m in ("onnx", "onnxscript"))
ROOT = Path(__file__).resolve().parents[1]


def _run(*args, pre=""):
    if pre:
        code = pre + "\nimport sys\nfrom stlar.__main__ import main_cli\nsys.argv = ['stlar'] + sys.argv[1:]\nsys.exit(main_cli())"
        cmd = [sys.executable, "-c", code, *map(str, args)]
    else:
        cmd = [sys.executable, "-m", "stlar", *map(str, args)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=900, cwd=str(ROOT))


def _cli(*args):
    r = _run(*args)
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
         "--set-file", str(d / "s.set"), "-o", str(prep), "--split-train-val", "--allow-event-split")
    models = d / "models"
    _cli("train-dl", "--train", str(prep / "manifest_train.csv"), "--val", str(prep / "manifest_val.csv"),
         "--epochs", "8", "--model-type", "1", "--num-workers", "0", "--no-plot", "--out-dir", str(models))
    onnx_args = ["--onnx", str(d / "model.onnx")] if ONNX_EXPORT else []     # ONNX export is optional
    _cli("export-dl", "--ckpt", str(models / "best.pt"), "--ts", str(d / "model_ts.pt"), *onnx_args,
         "--model-type", "1", "--example-len", "192")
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


def _need_onnx():
    if not ONNX_EXPORT:
        pytest.skip("onnx/onnxscript not installed (optional: requirements-onnx.txt)")
    pytest.importorskip("onnxruntime")


def test_onnx_agrees_with_torchscript_at_batch_above_one(pipeline):
    _need_onnx()
    assert pipeline["onnx"].exists()                 # requested and the packages are installed: must be written
    ev = pipeline["eoi"][["start_ms", "stop_ms"]].to_numpy()[:20]   # 20 equal-length segments -> one batch of 20
    p_ts, _ = dl_classify_segments(pipeline["sig"], FS, ev, str(pipeline["ts"]))
    p_ox, _ = dl_classify_segments(pipeline["sig"], FS, ev, str(pipeline["onnx"]), batch_size=32)
    assert np.allclose(p_ts, p_ox, atol=1e-4)


def test_onnx_scan_matches_torchscript_scan(pipeline):
    _need_onnx()
    from hfoGUI.core.Detector import dl_detect_events
    kw = dict(threshold=0.5, batch_size=16, window_size=0.04, overlap=0.5, dump_probs=True)
    ev_ts, pr_ts = dl_detect_events(pipeline["sig"][:FS * 20], FS, str(pipeline["ts"]), **kw)
    ev_ox, pr_ox = dl_detect_events(pipeline["sig"][:FS * 20], FS, str(pipeline["onnx"]), **kw)
    assert len(pr_ts) == len(pr_ox) > 16
    assert np.allclose(pr_ts, pr_ox, atol=1e-4)
    assert np.array_equal(np.asarray(ev_ts), np.asarray(ev_ox))


def test_exported_files_record_the_model_type(pipeline):
    assert load_dl_model(pipeline["ts"])[1] == 1
    if ONNX_EXPORT and importlib.util.find_spec("onnxruntime"):
        assert load_dl_model(pipeline["onnx"])[1] == 1


def test_torchscript_only_export_single_and_batch(pipeline, tmp_path):
    ts = tmp_path / "only_ts.pt"
    _cli("export-dl", "--ckpt", pipeline["ckpt"], "--ts", ts, "--example-len", "192")
    assert ts.exists() and not list(tmp_path.glob("*.onnx"))
    batch = tmp_path / "batch" / "sessionA" / "models"
    batch.mkdir(parents=True)
    (batch / "best.pt").write_bytes(Path(pipeline["ckpt"]).read_bytes())
    _cli("export-dl", "--batch-dir", tmp_path / "batch", "--example-len", "192")
    assert (batch / "sessionA_model.pt").exists() and not list(batch.glob("*.onnx"))


def test_onnx_requested_without_export_packages_is_an_error(pipeline, tmp_path):
    block = ("import importlib.abc, sys\n"
             "class _B(importlib.abc.MetaPathFinder):\n"
             "    def find_spec(self, name, path=None, target=None):\n"
             "        if name.split('.')[0] in ('onnx', 'onnxscript'):\n"
             "            raise ModuleNotFoundError(name)\n"
             "sys.meta_path.insert(0, _B())\n"
             "import importlib.util as u\n_orig = u.find_spec\n"
             "u.find_spec = lambda n, *a, **k: None if n.split('.')[0] in ('onnx', 'onnxscript') else _orig(n, *a, **k)\n")
    r = _run("export-dl", "--ckpt", pipeline["ckpt"], "--ts", tmp_path / "m.pt", "--onnx", tmp_path / "m.onnx",
             pre=block)
    out = r.stdout + r.stderr
    assert r.returncode == 5, out
    assert "onnx and onnxscript" in out and "Traceback" not in out
    assert not (tmp_path / "m.pt").exists() and not (tmp_path / "m.onnx").exists()


def test_export_model_type_must_match_checkpoint(pipeline, tmp_path):
    r = _run("export-dl", "--ckpt", pipeline["ckpt"], "--ts", tmp_path / "m.pt", "--model-type", "2")
    assert r.returncode == 2 and "does not match" in r.stderr, r.stdout + r.stderr
    r = _run("export-dl", "--ckpt", pipeline["ckpt"], "--ts", tmp_path / "m.pt", "--use-cwt")
    assert r.returncode == 2 and "model type 6" in r.stderr, r.stdout + r.stderr


def test_dl_batch_use_cwt_with_1d_model_is_a_usage_error(pipeline, tmp_path):
    r = _run("dl-batch", "-f", pipeline["d"] / "s.egf", "--model-path", pipeline["ts"], "--use-cwt",
             "-o", tmp_path / "out")
    out = r.stdout + r.stderr
    assert r.returncode == 2, out
    assert "Traceback" not in out and "drop --use-cwt" in out


def test_train_dl_use_cwt_selects_model_type_6(pipeline, tmp_path):
    prep = pipeline["prep"]
    _cli("train-dl", "--train", prep / "manifest_train.csv", "--val", prep / "manifest_val.csv", "--use-cwt",
         "--fs", str(FS), "--epochs", "1", "--num-workers", "0", "--no-plot", "--out-dir", tmp_path / "cwt")
    ck = torch.load(tmp_path / "cwt" / "best.pt", map_location="cpu", weights_only=False)
    assert ck["model_type"] == 6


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
