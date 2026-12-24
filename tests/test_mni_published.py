"""Known-answer tests for the published MNI detector (Zelmann et al. 2012 Clin Neurophysiol 123:106; 2010 EMBC)
and for the renamed STLAR RMS-percentile detector that `mni_detect_events` used before 2026-12.

Spec, sources and deviations: docs/MNI_DETECTOR.md.
"""
import inspect
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from hfoGUI.core import Detector as D
from hfoGUI.core import detection_defaults as dd

FS = 4800.0
REPO = Path(__file__).resolve().parents[1]


def _noise(seconds, seed=0, fs=FS):
    return np.random.default_rng(seed).standard_normal(int(fs * seconds))


def _plant(x, centres_s, freq, dur_s, amp, fs=FS):
    t = np.arange(x.size) / fs
    for c in centres_s:
        m = (t >= c - dur_s / 2) & (t < c + dur_s / 2)
        x[m] += amp * np.sin(2 * np.pi * freq * t[m]) * np.hanning(m.sum())
    return x


def _hits(events, centres_s):
    """Index of the planted burst each event contains (or -1)."""
    out = []
    for s, e in np.asarray(events, dtype=float).reshape(-1, 2) / 1000.0:
        inside = [k for k, c in enumerate(centres_s) if s <= c <= e]
        out.append(inside[0] if inside else -1)
    return out


# ---------------------------------------------------------------- known-answer detection
@pytest.mark.parametrize("band,freq,dur_s,amp", [((100.0, 160.0), 130.0, 0.06, 3.0),
                                                 ((250.0, 500.0), 350.0, 0.03, 3.0)])
def test_planted_bursts_are_detected_at_the_right_times(band, freq, dur_s, amp):
    centres = list(np.arange(2.0, 60.0, 4.0) + 0.37)
    x = _plant(_noise(62.0, seed=1), centres, freq, dur_s, amp)
    ev, info = D.mni_detect_events(x, FS, min_freq=band[0], max_freq=band[1], return_info=True)
    assert info["method"] == "published" and info["mode"] == "baseline"
    hits = _hits(ev, centres)
    assert sorted(set(hits) - {-1}) == list(range(len(centres))), "every planted burst detected"
    assert hits.count(-1) == 0, "no detections outside planted bursts"
    for s, e in np.asarray(ev).reshape(-1, 2) / 1000.0:          # boundaries hug the burst
        c = centres[_hits([[s * 1000, e * 1000]], centres)[0]]
        assert c - dur_s / 2 - 0.01 <= s and e <= c + dur_s / 2 + 0.01


@pytest.mark.parametrize("band", [(100.0, 160.0), (250.0, 500.0), (80.0, 500.0)])
def test_pure_noise_gives_few_or_no_events(band):
    x = _noise(120.0, seed=2)
    ev, info = D.mni_detect_events(x, FS, min_freq=band[0], max_freq=band[1], return_info=True)
    assert info["mode"] == "baseline"
    assert len(ev) <= 2, f"{len(ev)} events in 2 min of white noise"


def test_published_has_no_oscillation_count_criterion_by_default():
    """Zelmann 2012 has no peak-count rule; STLAR's peak check is an explicit opt-in."""
    sig = inspect.signature(D.mni_published_detect_events).parameters
    assert sig["required_peaks"].default is None
    centres = [5.0, 15.0]
    x = _plant(_noise(30.0, seed=3), centres, 130.0, 0.06, 3.0)
    base = D.mni_detect_events(x, FS, min_freq=100.0, max_freq=160.0)
    strict = D.mni_detect_events(x, FS, min_freq=100.0, max_freq=160.0, required_peaks=50, peak_threshold_sd=5.0)
    assert len(base) == 2 and len(strict) == 0


# ---------------------------------------------------------------- baseline detection (wavelet entropy)
def test_wavelet_entropy_high_for_noise_low_for_sinusoid():
    L = int(0.125 * FS)
    t = np.arange(L) / FS
    noise = D._mni_filter(_noise(1.0, seed=4), FS, 80.0, 500.0)[2000:2000 + L]
    sine = D._mni_filter(np.sin(2 * np.pi * 200.0 * np.arange(int(FS)) / FS), FS, 80.0, 500.0)[2000:2000 + L]
    we_noise = D.mni_segment_wavelet_entropy(noise, FS, 80.0, 500.0)
    we_sine = D.mni_segment_wavelet_entropy(sine, FS, 80.0, 500.0)
    assert 0.0 <= we_sine < dd.MNI["wavelet_entropy_threshold"] < we_noise <= 1.0
    assert t.size == L


def test_baseline_mask_marks_noise_not_oscillation():
    fs = FS
    x = _noise(20.0, seed=5)
    t = np.arange(x.size) / fs
    x[t >= 10.0] = 3.0 * np.sin(2 * np.pi * 130.0 * t[t >= 10.0]) + 0.1 * x[t >= 10.0]
    filt = D._mni_filter(x, fs, 100.0, 160.0)
    base = D.mni_detect_baseline(filt, fs, 100.0, 160.0)
    assert base.dtype == bool and base.shape == x.shape
    assert base[(t > 1) & (t < 9)].mean() > 0.5           # noise: mostly baseline
    assert base[(t > 11) & (t < 19)].mean() == 0.0          # continuous oscillation: never baseline


# ---------------------------------------------------------------- fallback (continuous HF activity)
def test_continuous_oscillation_triggers_and_reports_fallback():
    t = np.arange(int(FS * 70.0)) / FS
    rng = np.random.default_rng(6)
    x = 0.5 * np.sin(2 * np.pi * 125.0 * t + 0.3 * np.cumsum(rng.standard_normal(t.size)) / np.sqrt(FS))
    x += 0.05 * rng.standard_normal(t.size)
    centres = [10.3, 30.3, 50.3]
    x = _plant(x, centres, 140.0, 0.06, 4.0)
    ev, info = D.mni_detect_events(x, FS, min_freq=100.0, max_freq=160.0, return_info=True)
    assert info["mode"] == "continuous_hf"
    assert info["baseline_s_per_min"] < dd.MNI["min_baseline_s_per_min"]
    assert info["epochs"] and all(e["iterations"] >= 1 for e in info["epochs"])
    hits = _hits(ev, centres)
    assert set(range(len(centres))) <= set(hits)


def test_noise_recording_reports_baseline_mode_and_epoch_thresholds():
    x = _noise(65.0, seed=7)
    _, info = D.mni_detect_events(x, FS, min_freq=100.0, max_freq=160.0, return_info=True)
    assert info["mode"] == "baseline" and info["baseline_s_per_min"] >= 5.0
    assert len(info["epochs"]) >= 2
    assert all(np.isfinite(e["threshold"]) and e["threshold"] > 0 for e in info["epochs"])
    assert info["band_hz"] == [100.0, 160.0]


# ---------------------------------------------------------------- bands / Nyquist
@pytest.mark.parametrize("fs,lo,hi", [(1000.0, 80.0, 600.0), (1000.0, 80.0, 500.0), (1000.0, 600.0, None),
                                      (4800.0, 200.0, 100.0)])
def test_invalid_explicit_band_raises(fs, lo, hi):
    with pytest.raises(ValueError):
        D.mni_detect_events(_noise(5.0, fs=fs), fs, min_freq=lo, max_freq=hi)


@pytest.mark.parametrize("fs,expected", [(4800.0, 500.0), (1000.0, 495.0), (250.0, 123.75)])
def test_automatic_upper_edge_is_nyquist_safe_like_ste(fs, expected):
    lo = 80.0 if fs > 250 else 60.0
    _, info = D.mni_detect_events(_noise(12.0, seed=8, fs=fs), fs, min_freq=lo, return_info=True)
    assert info["band_hz"] == [lo, pytest.approx(expected)]
    assert expected == pytest.approx(D.ste_default_max_freq(fs))


# ---------------------------------------------------------------- old algorithm kept, honestly named
def _legacy_signal(seed=7, seconds=20.0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(FS * seconds)) / FS
    x = rng.standard_normal(t.size)
    for k, c in enumerate(np.arange(1.0, seconds - 1, 2.0)):
        f = 130.0 if k % 2 == 0 else 350.0
        m = (t >= c) & (t < c + 0.05)
        x[m] += 4.0 * np.sin(2 * np.pi * f * t[m]) * np.hanning(m.sum())
    return x


# Outputs of the pre-2026-12 `mni_detect_events` (git 3a4e944) on _legacy_signal(); the renamed detector must
# reproduce them exactly so earlier STLAR-paper MNI / consensus results stay reproducible.
LEGACY = [
    (dict(threshold_percentile=95.0, min_freq=100.0, max_freq=160.0),
     [[990.0, 1060.0], [4980.0, 5060.0], [8990.0, 9060.0], [12990.0, 13060.0], [16990.0, 17060.0]]),
    (dict(threshold_percentile=95.0, min_freq=250.0, max_freq=500.0),
     [[2990.0, 3050.0], [7000.0, 7060.0], [10990.0, 11050.0], [14980.0, 15050.0]]),
    (dict(threshold_percentile=99.0, min_freq=80.0),
     [[1010.0, 1040.0], [3010.0, 3040.0], [5010.0, 5040.0], [7000.0, 7040.0], [9010.0, 9040.0],
      [11010.0, 11040.0], [13010.0, 13040.0], [15010.0, 15050.0], [17010.0, 17040.0]]),
]


@pytest.mark.parametrize("kw,expected", LEGACY)
def test_rms_percentile_detector_reproduces_pre_change_mni(kw, expected):
    x = _legacy_signal()
    np.testing.assert_allclose(D.rms_percentile_detect_events(x, FS, **kw), expected)
    np.testing.assert_allclose(D.mni_detect_events(x, FS, method="percentile", **kw), expected)


def test_rms_percentile_defaults_match_the_old_mni_defaults():
    sig = inspect.signature(D.rms_percentile_detect_events).parameters
    assert sig["threshold_percentile"].default == dd.RMS_PERCENTILE["threshold_percentile"] == 95.0
    assert "baseline_window" not in sig


def test_default_mni_method_is_published_everywhere():
    assert dd.MNI["method"] == "published"
    assert inspect.signature(D.mni_detect_events).parameters["method"].default == "published"
    from hfoGUI.cli import build_parser
    p = build_parser()
    assert p.parse_args(["mni-batch", "-f", "x.egf"]).mni_method == "published"
    assert p.parse_args(["consensus-batch", "-f", "x.egf"]).mni_method == "published"


def test_published_rejects_percentile_only_setting():
    with pytest.raises(TypeError, match="percentile"):
        D.mni_detect_events(_noise(5.0), FS, min_freq=100.0, max_freq=160.0, threshold_percentile=95.0)
    with pytest.raises(ValueError):
        D.mni_detect_events(_noise(5.0), FS, method="bogus")


def test_unused_baseline_window_is_gone():
    assert "baseline_window_s" not in dd.MNI and "baseline_window" not in \
        inspect.signature(D.mni_detect_events).parameters
    from hfoGUI.cli import build_parser
    for cmd in ("mni-batch", "consensus-batch"):
        assert "--baseline-window" not in build_parser()._subparsers._group_actions[0].choices[cmd].format_help()


def test_consensus_default_uses_published_mni(monkeypatch):
    seen = {}
    monkeypatch.setitem(D.consensus_detect_events.__globals__, "mni_detect_events",
                        lambda x, fs, **k: (seen.__setitem__("mni", k), np.empty((0, 2)))[1])
    D.consensus_detect_events(_noise(2.0), FS)
    assert seen["mni"].get("method", "published") == "published"
    assert "threshold_percentile" not in seen["mni"] and "baseline_window" not in seen["mni"]


# ---------------------------------------------------------------- GUI
@pytest.fixture(scope="module")
def qapp():
    from pyqtgraph.Qt import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _score(tmp_path):
    main = types.SimpleNamespace(SETTINGS_DIR=str(tmp_path))
    return main, types.SimpleNamespace(mainWindow=main)


def test_gui_mni_window_has_method_choice_and_no_baseline_window(qapp, tmp_path):
    from hfoGUI.core import Score as S
    main, score = _score(tmp_path)
    w = S.MNIParametersWindow(main, score)
    assert not hasattr(w, "baseline_edit")
    assert w.method_combo.currentData() == "published"
    assert float(w.baseline_percentile_edit.text()) == 99.9 and float(w.chf_percentile_edit.text()) == 90.0
    w.close()


def test_gui_old_saved_mni_settings_load_without_crash(qapp, tmp_path):
    from hfoGUI.core import Score as S
    main, score = _score(tmp_path)
    (tmp_path / "mni_params.json").write_text(json.dumps(
        {"baseline_window": 2.0, "threshold_percentile": 97.0, "min_freq": 100.0, "max_freq": 160.0}))
    w = S.MNIParametersWindow(main, score)
    assert w.method_combo.currentData() == "published"
    assert float(w.percentile_edit.text()) == 97.0 and float(w.min_freq_edit.text()) == 100.0
    w.close()
    (tmp_path / "consensus_params.json").write_text(json.dumps(
        {"mni_baseline_window": 2.0, "mni_threshold_percentile": 97.0, "mni_min_freq": 100.0}))
    w = S.ConsensusParametersWindow(main, score)
    assert not hasattr(w, "mni_baseline") and w.mni_method_combo.currentData() == "published"
    w.close()


def test_gui_mni_detection_passes_method_specific_params(monkeypatch):
    from hfoGUI.core import Score as S
    for method, want, unwanted in (("published", "baseline_percentile", "threshold_percentile"),
                                   ("percentile", "threshold_percentile", "baseline_percentile")):
        seen = {}
        fake = types.SimpleNamespace(
            source_filename=__file__,
            settingsWindow=types.SimpleNamespace(loaded_sources={__file__: (np.zeros(10), 4800.0)}),
            progressSignal=types.SimpleNamespace(progress=types.SimpleNamespace(emit=lambda *a: None)),
            mni_method=method, mni_threshold_percentile=95.0, mni_baseline_percentile=99.9999,
            mni_chf_percentile=95.0, mni_min_freq=100.0, mni_max_freq=160.0)
        monkeypatch.setitem(S.MNIDetection.__globals__, "mni_detect_events",
                            lambda *a, **k: (seen.update(k), (np.empty((0, 2)), {"mode": "baseline"}))[1])
        monkeypatch.setitem(S.MNIDetection.__globals__, "_process_detection_results", lambda *a, **k: None)
        S.MNIDetection(fake)
        assert seen["method"] == method and want in seen and unwanted not in seen
        assert "baseline_window" not in seen


def test_gui_mni_settings_persist_for_next_session(qapp, tmp_path, monkeypatch):
    from hfoGUI.core import Score as S
    main, score = _score(tmp_path)
    score.source_filename = __file__      # a run needs a loaded source
    score.settingsWindow = types.SimpleNamespace(loaded_sources={__file__: (np.zeros(10), 4800.0)})
    monkeypatch.setattr(S, "_save_generic_settings", lambda *a, **k: None)
    score.mni_thread = types.SimpleNamespace(isRunning=lambda: False, start=lambda: None)
    monkeypatch.setattr(S, "Worker", lambda *a, **k: types.SimpleNamespace(
        moveToThread=lambda *a: None, start=types.SimpleNamespace(emit=lambda *a: None)))
    w = S.MNIParametersWindow(main, score)
    w.chf_percentile_edit.setText("90")
    w.analyze()
    saved = json.loads((tmp_path / "mni_params.json").read_text())
    assert saved["method"] == "published" and saved["chf_percentile"] == 90.0 and "baseline_window" not in saved


# ---------------------------------------------------------------- end to end
def _write_egf(path, x, fs=4800):
    hdr = b"trial_date Wednesday, 31 Aug 2016\r\nsample_rate %d hz\r\nbytes_per_sample 2\r\ndata_start" % fs
    Path(path).write_bytes(hdr + np.clip(x, -32000, 32000).astype("<i2").tobytes() + b"\r\ndata_end\r\n")


@pytest.mark.parametrize("method", ["published", "percentile"])
def test_mni_batch_end_to_end(tmp_path, method):
    centres = [3.3, 9.3, 15.3, 21.3, 27.3]
    x = _plant(_noise(31.0, seed=9), centres, 130.0, 0.06, 4.0) * 1000.0
    egf = tmp_path / "rec.egf"
    _write_egf(egf, x)
    out = tmp_path / "out"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    proc = subprocess.run([sys.executable, "-m", "stlar", "mni-batch", "-f", str(egf), "-o", str(out),
                           "--min-freq", "100", "--max-freq", "160", "--skip-bits2uv", "--mni-method", method],
                          cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
    scores = list(out.rglob("*_MNI.txt"))
    settings = list(out.rglob("*MNI*settings*.json")) or list(out.rglob("*MNI*.json"))
    assert len(scores) == 1 and settings
    import pandas as pd
    df = pd.read_csv(scores[0], sep="\t")
    ev = df[["Start Time(ms):", "Stop Time(ms):"]].to_numpy(float)
    assert sorted(set(_hits(ev, centres)) - {-1}) == list(range(len(centres)))
    saved = json.loads(settings[0].read_text())
    assert saved["method"] == method
    if method == "published":
        assert saved["mni_info"]["mode"] == "baseline" and "baseline_percentile" in saved
        assert -1 not in _hits(ev, centres)
    else:
        assert "threshold_percentile" in saved and "mni_info" not in saved