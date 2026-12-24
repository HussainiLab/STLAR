"""Regression tests for the second round of 2026-12 consistency fixes (found while retaking GUI figures).

1. STE threshold / MNI percentile defaults differed by entry point: CLI 5.0 / 95, GUI STE and MNI windows 3.0 / 99,
   consensus dialog, region presets and consensus_detect_events 2.5 / 98. All now read detection_defaults.STE/MNI.
2. The GUI MNI window had no Max Frequency field and MNIDetection never passed max_freq, so GUI MNI runs were
   high-pass only (fast ripples counted in 'ripple' runs).
3. Deep-learning classification in the GUI gave every score the ID 'DL1' (createID stripped 3 characters from the
   2-letter 'DL' prefix) and labelled every accepted event 'Ripple', even with a fast-ripple model. Accepted events
   now get the spectral band label; that annotation compared SUMMED band power, which favours the wider band, and
   now compares mean power density.
4. The Score window's 'How to Score' help table listed stale defaults (Hilbert 3.5 SD, STE 2.5, MNI 98th).
"""
import inspect
import json
import os
import types

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

STE = {"threshold": 5.0, "window_size_s": 0.01, "overlap": 0.5}
RMS_PERCENTILE = {"threshold_percentile": 95.0}   # STLAR's pre-2026-12 "MNI" (now --mni-method percentile)


@pytest.fixture(scope="module")
def qapp():
    from pyqtgraph.Qt import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _score(tmp_path):
    main = types.SimpleNamespace(SETTINGS_DIR=str(tmp_path))
    return main, types.SimpleNamespace(mainWindow=main)


# ---------------------------------------------------------------- 1. one STE / MNI default
def test_shared_ste_mni_defaults():
    from hfoGUI.core import detection_defaults as dd
    assert dd.STE == STE and dd.RMS_PERCENTILE == RMS_PERCENTILE
    assert dd.MNI["method"] == "published" and dd.MNI["baseline_percentile"] == 99.9 and dd.MNI["chf_percentile"] == 90.0   # Zelmann et al. 2012, Table 3 ROC optimum


def test_cli_ste_mni_consensus_defaults():
    from hfoGUI.cli import build_parser
    p = build_parser()
    s = p.parse_args(["ste-batch", "-f", "x.egf"])
    assert (s.threshold, s.window_size, s.overlap) == (5.0, 0.01, 0.5)
    m = p.parse_args(["mni-batch", "-f", "x.egf"])
    assert (m.mni_method, m.baseline_percentile, m.chf_percentile) == ("published", 99.9, 90.0)
    assert m.threshold_percentile is None             # percentile method only; it then defaults to 95
    c = p.parse_args(["consensus-batch", "-f", "x.egf"])
    assert (c.ste_threshold, c.mni_method, c.mni_percentile) == (5.0, "published", None)


def test_detector_function_defaults():
    from hfoGUI.core import Detector as D
    ste = inspect.signature(D.ste_detect_events).parameters
    mni = inspect.signature(D.mni_detect_events).parameters
    pct = inspect.signature(D.rms_percentile_detect_events).parameters
    assert (ste["threshold"].default, ste["window_size"].default, ste["overlap"].default) == (5.0, 0.01, 0.5)
    assert mni["method"].default == "published" and pct["threshold_percentile"].default == 95.0


def test_consensus_function_defaults(monkeypatch):
    from hfoGUI.core import Detector as D
    seen = {}
    monkeypatch.setattr(D, "ste_detect_events", lambda x, fs, **k: seen.setdefault("ste", k) and np.empty((0, 2)))
    monkeypatch.setattr(D, "mni_detect_events", lambda x, fs, **k: seen.setdefault("mni", k) and np.empty((0, 2)))
    monkeypatch.setitem(D.consensus_detect_events.__globals__, "ste_detect_events",
                        lambda x, fs, **k: (seen.__setitem__("ste", k), np.empty((0, 2)))[1])
    monkeypatch.setitem(D.consensus_detect_events.__globals__, "mni_detect_events",
                        lambda x, fs, **k: (seen.__setitem__("mni", k), np.empty((0, 2)))[1])
    D.consensus_detect_events(np.random.default_rng(0).standard_normal(4800 * 2), 4800)
    assert (seen["ste"]["threshold"], seen["ste"]["window_size"], seen["ste"]["overlap"]) == (5.0, 0.01, 0.5)
    assert seen["mni"]["method"] == "published" and "threshold_percentile" not in seen["mni"]


def test_gui_ste_mni_windows_defaults(qapp, tmp_path):
    from hfoGUI.core import Score as S
    main, score = _score(tmp_path)
    w = S.STEParametersWindow(main, score)
    assert (float(w.threshold_edit.text()), float(w.window_size_edit.text()), float(w.overlap_edit.text())) == \
        (5.0, 0.01, 0.5)
    w.close()
    w = S.MNIParametersWindow(main, score)
    assert (float(w.percentile_edit.text()), float(w.baseline_percentile_edit.text())) == (95.0, 99.9)
    assert float(w.max_freq_edit.text()) == 500.0           # new field
    w.close()


def test_gui_consensus_window_defaults(qapp, tmp_path):
    from hfoGUI.core import Score as S
    main, score = _score(tmp_path)
    w = S.ConsensusParametersWindow(main, score)
    assert float(w.ste_threshold.text()) == 5.0 and float(w.mni_percentile.text()) == 95.0
    assert float(w.ste_window.text()) == 0.01 and float(w.ste_overlap.text()) == 0.5
    assert float(w.mni_baseline_percentile.text()) == 99.9 and w.mni_method_combo.currentData() == "published"
    w.close()


def test_region_preset_writes_shared_ste_mni(tmp_path):
    from hfoGUI.core import Score as S
    main, fake = _score(tmp_path)
    prof = S.ScoreWindow._build_region_presets(fake)["LEC"]
    S.ScoreWindow._update_ste_params_from_profile(fake, prof)
    S.ScoreWindow._update_mni_params_from_profile(fake, prof)
    S.ScoreWindow._update_consensus_params_from_profile(fake, prof)
    ste = json.load(open(tmp_path / "ste_params.json"))
    mni = json.load(open(tmp_path / "mni_params.json"))
    con = json.load(open(tmp_path / "consensus_params.json"))
    assert ste["threshold"] == 5.0 and mni["threshold_percentile"] == 95.0
    assert con["ste_threshold"] == 5.0 and con["mni_threshold_percentile"] == 95.0


# ---------------------------------------------------------------- 2. GUI MNI band
def test_gui_mni_detection_passes_max_freq(monkeypatch):
    from hfoGUI.core import Score as S
    seen = {}
    fake = types.SimpleNamespace(
        source_filename=__file__, settingsWindow=types.SimpleNamespace(loaded_sources={__file__: (np.zeros(10), 4800.0)}),
        progressSignal=types.SimpleNamespace(progress=types.SimpleNamespace(emit=lambda *a: None)),
        mni_threshold_percentile=95.0, mni_min_freq=100.0, mni_max_freq=160.0)
    monkeypatch.setitem(S.MNIDetection.__globals__, "mni_detect_events",
                        lambda *a, **k: (seen.update(k), (np.empty((0, 2)), {}))[1])
    monkeypatch.setitem(S.MNIDetection.__globals__, "_process_detection_results", lambda *a, **k: None)
    S.MNIDetection(fake)
    assert seen["min_freq"] == 100.0 and seen["max_freq"] == 160.0


# ---------------------------------------------------------------- 3. DL scores: IDs and band labels
def test_create_id_increments_for_two_letter_prefix():
    from hfoGUI.core import Score as S
    fake = types.SimpleNamespace(IDs=[], id_abbreviations={"deep learning": "DL", "hilbert": "HIL", "manual": "MAN"})
    fake.existingID = lambda src: S.ScoreWindow.existingID(fake, src)
    got = []
    for _ in range(4):
        i = S.ScoreWindow.createID(fake, "Deep Learning"); fake.IDs.append(i); got.append(i)
    assert got == ["DL1", "DL2", "DL3", "DL4"]
    fake.IDs += ["HIL1", "HIL2"]
    assert S.ScoreWindow.createID(fake, "Hilbert") == "HIL3"
    fake.IDs.remove("DL2")                                   # a deleted score's number is reused
    assert S.ScoreWindow.createID(fake, "Deep Learning") == "DL2"


@pytest.mark.parametrize("freq,dur_ms,expected", [(130, 60, "Ripple"), (350, 25, "Fast Ripple")])
def test_psd_band_label(freq, dur_ms, expected):
    from hfoGUI.core import Score as S
    fs = 4800.0
    t = np.arange(int(fs)) / fs
    x = 0.05 * np.random.default_rng(1).standard_normal(t.size)
    m = (t >= 0.5) & (t < 0.5 + dur_ms / 1000)
    x[m] += np.sin(2 * np.pi * freq * t[m]) * np.hanning(m.sum())
    fake = types.SimpleNamespace(region_profile=S.ScoreWindow._build_region_presets(types.SimpleNamespace())["LEC"])
    assert S.ScoreWindow._psd_band_label(fake, x, fs, 500.0, 500.0 + dur_ms) == expected


def test_psd_band_label_is_band_width_neutral():
    """A flat (white) spectrum has no fast-ripple dominance. Summing Welch power per band called it 'Fast Ripple'
    (250-500 Hz has 4x the bins of the LEC 100-160 Hz band); mean density leaves it to the duration rule."""
    from hfoGUI.core import Score as S
    fs = 4800.0
    x = np.random.default_rng(4).standard_normal(int(fs))
    fake = types.SimpleNamespace(region_profile=S.ScoreWindow._build_region_presets(types.SimpleNamespace())["LEC"])
    assert S.ScoreWindow._psd_band_label(fake, x, fs, 500.0, 560.0) == "Ripple"     # 60 ms -> ripple range


def test_export_and_relabel_annotation_use_mean_density():
    from hfoGUI.core import Score as S
    src = inspect.getsource(S.ScoreWindow)
    assert "np.nansum(Pxx[rp_mask])" not in src and "np.nansum(Pxx[fr_mask])" not in src
    assert src.count("np.nanmean(Pxx[rp_mask])") == 2


def test_dl_classification_scores_have_unique_ids_and_band_labels(qapp, monkeypatch):
    """Drive DLDetection's classify-existing-EOIs branch with a stub classifier."""
    from pyqtgraph.Qt import QtWidgets
    from hfoGUI.core import Score as S
    import hfoGUI.core.Detector as D
    fs = 4800.0
    t = np.arange(int(3 * fs)) / fs
    x = 0.05 * np.random.default_rng(2).standard_normal(t.size)
    eois = [(500.0, 560.0, 130), (1500.0, 1525.0, 350), (2500.0, 2560.0, 130)]
    for s, e, f in eois:
        m = (t >= s / 1000) & (t < e / 1000)
        x[m] += np.sin(2 * np.pi * f * t[m]) * np.hanning(m.sum())
    eoi_tree = QtWidgets.QTreeWidget(); eoi_tree.setColumnCount(3)
    for k, (s, e, _) in enumerate(eois):
        it = QtWidgets.QTreeWidgetItem(); it.setText(0, f"HIL{k + 1}"); it.setText(1, str(s)); it.setText(2, str(e))
        eoi_tree.addTopLevelItem(it)
    scores = QtWidgets.QTreeWidget(); scores.setColumnCount(8)
    fake = types.SimpleNamespace(
        source_filename=__file__, settingsWindow=types.SimpleNamespace(loaded_sources={__file__: (x, fs)}),
        progressSignal=types.SimpleNamespace(progress=types.SimpleNamespace(emit=lambda *a: None)),
        EOI=eoi_tree, EOI_headers={"ID#:": 0, "Start Time(ms):": 1, "Stop Time(ms):": 2}, scores=scores,
        score_headers={"ID#:": 0, "Score:": 1, "Start Time(ms):": 2, "Stop Time(ms):": 3, "Duration(ms):": 4,
                       "Settings File:": 5, "Scorer:": 6},
        IDs=[], id_abbreviations={"deep learning": "DL"}, dl_model_path=__file__, dl_threshold=0.5,
        dl_batch_size=8, dl_use_cwt=False, region_profile=S.ScoreWindow._build_region_presets(types.SimpleNamespace())["LEC"])
    fake.existingID = lambda src: S.ScoreWindow.existingID(fake, src)
    fake.createID = lambda src: S.ScoreWindow.createID(fake, src)
    fake._psd_band_label = lambda *a, **k: S.ScoreWindow._psd_band_label(fake, *a, **k)
    import sys
    stub = lambda data, fs_, segs, **k: (np.array([0.9, 0.8, 0.2]), ["positive", "positive", "negative"])
    for mod in {D, sys.modules.get("core.Detector")} - {None}:    # Score.py imports it as `core.Detector`
        monkeypatch.setattr(mod, "dl_classify_segments", stub)
    S.DLDetection(fake)
    rows = [(scores.topLevelItem(i).text(0), scores.topLevelItem(i).text(1)) for i in range(scores.topLevelItemCount())]
    assert rows == [("DL1", "Ripple"), ("DL2", "Fast Ripple"), ("DL3", "Artifact")]


# ---------------------------------------------------------------- 4. help text
def test_help_table_lists_current_defaults():
    from hfoGUI.core import Score as S
    src = inspect.getsource(S.ScoreWindow.__init__)
    i = src.index('id="parameters"'); table = src[i:src.index("</table>", i)]
    assert "<td>4 SD</td>" in table and "&ge; 6 peaks &gt; 3 SD" in table
    assert "<td>5 SD</td>" in table and "<td>99.9th</td>" in table and "<td>90th</td>" in table
    assert "3.5" not in table and "98th" not in table and "<td>2.5</td>" not in table


def test_hilbert_window_fast_ripple_hint_gives_a_valid_band():
    from hfoGUI.core import Score as S
    src = inspect.getsource(S.HilbertParametersWindow.__init__)
    assert "minimum frequency to 500Hz" not in src and "250-500 Hz" in src