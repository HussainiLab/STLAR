"""Deep-learning detection: GUI and `stlar dl-batch` must behave the same (2026-12).

- GUI peak check ran on the RAW broadband signal (theta / 1/f set the SD, so real HFOs failed); it now runs on
  the band-passed signal via Detector.dl_peak_validate, shared with the CLI.
- dl-batch had no peak check at all and no way to classify candidate events (the GUI's main DL use); it now has
  both (--no-peak-validation / --required-peaks / --peak-threshold-sd / --peak-min-freq / --peak-max-freq,
  --eoi-file).
- GUI defaults (threshold 0.75) differed from the CLI (0.5); both read detection_defaults.DL.
- The GUI's CWT path was a separate copy (short events stretched to 50 ms); it now calls dl_detect_events.
"""
import inspect
import os
import types
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from test_detector_accuracy import FS, _background, _band_rms, _plant  # noqa: E402


@pytest.fixture(scope="module")
def rec():
    """60 s of 1/f + theta with 6 ripples (150 Hz, 50 ms) at 8x the 80-250 Hz RMS."""
    x, t = _background(60, seed=11)
    starts = np.arange(5, 60, 10.0)
    x = _plant(x, t, starts, 150, 0.05, 8 * np.sqrt(2) * _band_rms(x, 80, 250))
    ripples = np.c_[starts * 1000, (starts + 0.05) * 1000]
    background = np.c_[(starts + 3) * 1000, (starts + 3.05) * 1000]   # same length, no event
    return x, ripples, background


# ---------------------------------------------------------------- shared band-passed peak check
def test_peak_check_is_band_passed_and_separates_events_from_background(rec):
    from hfoGUI.core.Detector import _validate_peaks, dl_peak_validate
    x, ripples, background = rec
    cand = np.vstack([ripples, background])
    kept = dl_peak_validate(x, FS, cand)                       # defaults: 4 peaks > 5 SD, 80-500 Hz
    assert len(kept) == len(ripples) and np.allclose(kept, ripples)
    assert len(_validate_peaks(x, FS, ripples)) <= len(ripples) // 3   # old raw-broadband check: rejected 4 of 6


def test_peak_check_band_is_capped_at_nyquist_for_eeg():
    from hfoGUI.core.Detector import dl_peak_validate
    rng = np.random.default_rng(0)
    out = dl_peak_validate(rng.standard_normal(250 * 20), 250.0, [[1000, 1100]], min_freq=80, max_freq=500)
    assert out.shape[1] == 2                                    # no error at fs = 250 Hz


def test_gui_dl_peak_check_uses_shared_band_passed_check(rec, monkeypatch):
    from hfoGUI.core import Score as S
    from hfoGUI.core.Detector import dl_peak_validate
    x, ripples, background = rec
    cand = np.vstack([ripples, background])
    fake = types.SimpleNamespace(progressSignal=types.SimpleNamespace(progress=types.SimpleNamespace(emit=lambda *a: None)))
    got = S._dl_peak_check(fake, x, FS, cand)
    assert np.allclose(got, dl_peak_validate(x, FS, cand)) and len(got) == len(ripples)
    fake.dl_enable_peak_validation = False
    assert len(S._dl_peak_check(fake, x, FS, cand)) == len(cand)


def test_gui_cwt_path_is_the_cli_path():
    from hfoGUI.core import Score as S
    src = inspect.getsource(S.DLDetection)
    assert "use_cwt=True" in src and "dl_detect_events" in src
    assert "min_duration_ms = 50.0" not in src and "_validate_peaks(" not in src


# ---------------------------------------------------------------- defaults
@pytest.fixture(scope="module")
def qapp():
    from pyqtgraph.Qt import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])   # keep a reference alive


def test_dl_defaults_cli_gui_detector_agree(qapp, tmp_path):
    from hfoGUI.cli import build_parser
    from hfoGUI.core import Score as S
    from hfoGUI.core.Detector import dl_detect_events
    from hfoGUI.core.detection_defaults import DL, PEAK_VALIDATION
    a = build_parser().parse_args(["dl-batch", "-f", "x.egf", "--model-path", "m.pt"])
    assert (a.threshold, a.batch_size, a.window_size, a.overlap, a.gap_threshold) == \
        (DL["threshold"], DL["batch_size"], DL["window_size_s"], DL["overlap"], DL["gap_threshold_s"])
    assert (a.required_peaks, a.peak_threshold_sd) == (PEAK_VALIDATION["required_peaks"], PEAK_VALIDATION["peak_threshold_sd"])
    assert (a.peak_min_freq, a.peak_max_freq) == DL["peak_band_hz"] and not a.no_peak_validation
    sig = inspect.signature(dl_detect_events).parameters
    assert sig["threshold"].default == DL["threshold"] and sig["window_size"].default == DL["window_size_s"]
    main = types.SimpleNamespace(SETTINGS_DIR=str(tmp_path))
    w = S.DLParametersWindow(main, types.SimpleNamespace(mainWindow=main))
    assert float(w.threshold_edit.text()) == DL["threshold"]
    assert float(w.window_size_edit.text()) == DL["window_size_s"]
    assert (float(w.peak_min_freq_edit.text()), float(w.peak_max_freq_edit.text())) == DL["peak_band_hz"]


# ---------------------------------------------------------------- CLI behaviour
def _run_cli_dl(monkeypatch, tmp_path, x, extra, detect=None, classify=None):
    import hfoGUI.cli as cli
    saved = {}
    monkeypatch.setattr(cli, "_load_and_scale_data", lambda *a, **k: (x, float(FS)))
    if detect is not None:
        monkeypatch.setattr(cli, "dl_detect_events", lambda *a, **k: detect)
    if classify is not None:
        monkeypatch.setattr(cli, "dl_classify_segments", classify)
    real_save = cli._save_results

    def save(events, params, *a, **k):
        saved.update(events=np.asarray(events).reshape(-1, 2), params=params)
        return real_save(events, params, *a, **k)

    monkeypatch.setattr(cli, "_save_results", save)
    args = cli.build_parser().parse_args(["dl-batch", "-f", str(tmp_path / "rec.egf"), "--model-path", "m.pt",
                                          "-o", str(tmp_path / "out"), "--skip-bits2uv"] + extra)
    cli._process_dl_file(tmp_path / "rec.egf", None, args)
    return saved


def test_dl_gui_blocks_an_active_run_before_changing_settings(qapp, monkeypatch, tmp_path):
    from hfoGUI.core import Score as S
    messages, quit_calls = [], []
    monkeypatch.setattr(S.QtWidgets.QMessageBox, 'warning', lambda *args: messages.append(args))
    monkeypatch.setattr(S, '_save_generic_settings', lambda *args: None)
    thread = types.SimpleNamespace(isRunning=lambda: True, quit=lambda: quit_calls.append(True), wait=lambda: None,
                                   start=lambda: None)
    main = types.SimpleNamespace(SETTINGS_DIR=str(tmp_path))
    score = types.SimpleNamespace(mainWindow=main, dl_thread=thread)
    window = S.DLParametersWindow(main, score)
    model = tmp_path / 'model.pt'
    model.touch()
    window.model_path_edit.setText(str(model))
    monkeypatch.setattr(S, 'Worker', lambda *args: types.SimpleNamespace(moveToThread=lambda *a: None,
                        start=types.SimpleNamespace(emit=lambda *a: None)))
    window.analyze()
    assert not quit_calls
    assert messages and 'running' in messages[0][2].lower()


def _pretend_torch_is_installed(monkeypatch, S):
    """These GUI tests check prompt/thread logic with the worker stubbed out, so PyTorch is never used. Without it,
    the DL window's 'PyTorch not installed' guard opens a modal dialog (an offscreen crash in a torch-less env)."""
    if getattr(S, 'torch', None) is None:
        monkeypatch.setattr(S, 'torch', types.SimpleNamespace(), raising=False)


@pytest.mark.parametrize('answer,expected', [('No', 0), ('Yes', 1)])
def test_dl_gui_confirms_repeated_run(qapp, monkeypatch, tmp_path, answer, expected):
    from hfoGUI.core import Score as S
    _pretend_torch_is_installed(monkeypatch, S)
    starts, prompts = [], []
    monkeypatch.setattr(S, '_save_generic_settings', lambda *args: None)
    monkeypatch.setattr(S.QtWidgets.QMessageBox, 'question',
                        lambda *args: prompts.append(args) or getattr(S.QtWidgets.QMessageBox, answer))
    monkeypatch.setattr(S, 'Worker', lambda *args: types.SimpleNamespace(
        moveToThread=lambda *a: None, start=types.SimpleNamespace(emit=lambda *a: None)))
    thread = types.SimpleNamespace(isRunning=lambda: False, start=lambda: starts.append(True))
    main = types.SimpleNamespace(SETTINGS_DIR=str(tmp_path))
    score = types.SimpleNamespace(mainWindow=main, dl_thread=thread,
                                  source_filename='recording.egf', _dl_started_sources={'recording.egf'})
    window = S.DLParametersWindow(main, score)
    model = tmp_path / 'model.pt'
    model.touch()
    window.model_path_edit.setText(str(model))
    window.analyze()
    assert len(prompts) == 1
    assert len(starts) == expected


def test_dl_gui_worker_thread_stops_after_detection(qapp, monkeypatch, tmp_path):
    import time
    from hfoGUI.core import Score as S
    _pretend_torch_is_installed(monkeypatch, S)
    calls = []
    monkeypatch.setattr(S, '_save_generic_settings', lambda *args: None)
    monkeypatch.setattr(S, 'DLDetection', lambda score: calls.append('ran'))
    main = types.SimpleNamespace(SETTINGS_DIR=str(tmp_path))
    score = types.SimpleNamespace(mainWindow=main, dl_thread=S.QtCore.QThread())
    window = S.DLParametersWindow(main, score)
    model = tmp_path / 'model.pt'
    model.touch()
    window.model_path_edit.setText(str(model))
    try:
        window.analyze()
        deadline = time.monotonic() + 2
        while score.dl_thread.isRunning() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert calls == ['ran']
        assert not score.dl_thread.isRunning()
    finally:
        score.dl_thread.quit()
        score.dl_thread.wait(2000)


def test_consensus_save_preserves_unsupported_gap_and_default(tmp_path):
    import pandas as pd
    from hfoGUI import cli
    args = cli.build_parser().parse_args(['consensus-batch', '-f', 'rec.egf', '-o', str(tmp_path)])
    assert args.overlap_threshold_ms == 20
    events = np.array([[0., 100.], [110., 200.]])
    assert cli._save_results(events, {}, Path('rec.egf'), None, args, 'CON') == 2
    saved = pd.read_csv(tmp_path / 'rec_CON.txt', sep='\t')
    assert np.allclose(saved[['Start Time(ms):', 'Stop Time(ms):']], events)


def test_consensus_gui_default_and_saved_override(qapp, monkeypatch, tmp_path):
    from hfoGUI.core import Score as S
    main = types.SimpleNamespace(SETTINGS_DIR=str(tmp_path))
    score = types.SimpleNamespace(mainWindow=main)
    monkeypatch.setattr(S.ConsensusParametersWindow, '_load_consensus_params', lambda self: {})
    window = S.ConsensusParametersWindow(main, score)
    assert float(window.overlap_edit.text()) == 20
    assert 'half' in window.overlap_edit.toolTip().lower()
    monkeypatch.setattr(S.ConsensusParametersWindow, '_load_consensus_params', lambda self: {'overlap_ms': 31})
    window2 = S.ConsensusParametersWindow(main, score)
    assert float(window2.overlap_edit.text()) == 31


@pytest.mark.parametrize('enabled', [True, False])
def test_cli_dl_peak_validation_option(rec, monkeypatch, tmp_path, enabled):
    x, ripples, background = rec
    cand = np.vstack([ripples, background])
    result = _run_cli_dl(monkeypatch, tmp_path, x, [] if enabled else ['--no-peak-validation'], detect=cand)
    if enabled:
        assert np.allclose(result['events'], ripples)
        assert result['params']['peak_band_hz'] == [80.0, 500.0]
    else:
        assert len(result['events']) == len(cand)


@pytest.mark.parametrize("as_dir", [False, True])
def test_cli_dl_classifies_candidate_file(rec, monkeypatch, tmp_path, as_dir):
    x, ripples, _ = rec
    hil = tmp_path / "hil" / "rec_HIL.txt"; hil.parent.mkdir()
    hil.write_text("ID#:\tStart Time(ms):\tStop Time(ms):\tSettings File:\n" +
                   "".join(f"HIL{i + 1}\t{s}\t{e}\tx.json\n" for i, (s, e) in enumerate(ripples)))
    probs = np.linspace(0.1, 0.9, len(ripples))

    def classify(data, fs, segs, **k):
        assert np.allclose(segs, ripples)
        return probs, ["positive" if p >= k["threshold"] else "negative" for p in probs]

    out = _run_cli_dl(monkeypatch, tmp_path, x, ["--eoi-file", str(hil.parent if as_dir else hil)],
                      classify=classify)
    assert np.allclose(out["events"], ripples[probs >= 0.5])
    import pandas as pd
    p = pd.read_csv(tmp_path / "out" / "rec_DL_probs.csv")
    assert len(p) == len(ripples) and np.allclose(p.dl_prob, probs) and p.accepted.sum() == (probs >= 0.5).sum()
