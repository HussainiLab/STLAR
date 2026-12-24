"""Regression tests for the 2026-12 consistency fixes found while scripting the GUI for figures.

1. Hilbert defaults must be identical in the CLI, the GUI parameter windows, the region presets and consensus
   (they were 4 SD / 4 peaks > 5 SD in the CLI, 3 SD / 6 peaks > 2 SD in the GUI, 3.5 SD in the presets);
   the STE/MNI/DL candidate check has one shared definition too.
2. The GUI Hilbert window must keep the user's Max Frequency (it overwrote it with 500/125 Hz).
3. GUI detection must merge events < 25 ms apart exactly like the CLI.
4. The spatial mapper must read STLAR's own score files (it skipped every 'HIL<n>' row).
5. The spatial mapper GUI chunk size defaults to 30 s, like batch-ssm.
"""
import inspect
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
LAB = {"epoch_s": 300.0, "threshold_sd": 4.0, "min_duration_ms": 10.0, "required_peaks": 6,
       "required_peak_sd": 3.0, "boundary_percent": 30.0}


# ---------------------------------------------------------------- 1. defaults
def test_shared_defaults_are_lab_setting():
    from hfoGUI.core import detection_defaults as dd
    assert dd.HILBERT == LAB
    assert dd.PEAK_VALIDATION == {"required_peaks": 4, "peak_threshold_sd": 5.0}
    assert dd.MERGE_GAP_MS == 25.0


@pytest.mark.parametrize("band,freq,dur", [((80, 250), 150, 0.05), ((250, 500), 350, 0.02)])
def test_hilbert_shared_defaults_find_planted_events_without_strays(band, freq, dur):
    """The new default (6 peaks > 3 SD) on the 1/f + theta background used by test_detector_accuracy."""
    from test_detector_accuracy import FS, _background, _band_rms, _plant
    from hfoGUI.core.Score import hilbert_detect_events
    from hfoGUI.core.detection_defaults import HILBERT as H
    x, t = _background(60, seed=11)
    starts = np.arange(3, 60, 9.0)
    x = _plant(x, t, starts, freq, dur, 8 * np.sqrt(2) * _band_rms(x, *band))
    ev = np.asarray(hilbert_detect_events(x, FS, epoch=H["epoch_s"], sd_num=H["threshold_sd"],
                                          min_duration=H["min_duration_ms"], min_freq=band[0], max_freq=band[1],
                                          required_peak_number=H["required_peaks"], required_peak_sd=H["required_peak_sd"],
                                          boundary_fraction=H["boundary_percent"] / 100)).reshape(-1, 2) / 1000
    hit = [((ev[:, 0] < s + dur) & (ev[:, 1] > s)).any() for s in starts]
    assert sum(hit) >= len(starts) - 1
    stray = [e for e in ev if not any(e[0] < s + dur and e[1] > s for s in starts)]
    assert len(stray) <= 1


def test_cli_parser_defaults_match_shared():
    from hfoGUI.cli import build_parser
    p = build_parser()
    h = p.parse_args(["hilbert-batch", "-f", "x.egf"])
    assert (h.epoch_sec, h.threshold_sd, h.min_duration_ms, h.required_peaks, h.required_peak_threshold_sd,
            h.boundary_percent) == (300.0, 4.0, 10.0, 6, 3.0, 30.0)
    c = p.parse_args(["consensus-batch", "-f", "x.egf"])
    assert (c.epoch_sec, c.hilbert_threshold_sd, c.min_duration_ms, c.required_peaks, c.required_peak_sd) == \
        (300.0, 4.0, 10.0, 6, 3.0)


def test_detector_function_defaults_match_shared():
    from hfoGUI.core import Detector as D
    from hfoGUI.core import detection_defaults as dd
    # the published MNI detector has no peak check by default (Zelmann 2012 has none); its STLAR legacy
    # replacement, the RMS-percentile detector, keeps PEAK_VALIDATION
    for fn in (D.ste_detect_events, D.rms_percentile_detect_events, D._validate_peaks):
        sig = inspect.signature(fn).parameters
        assert sig["required_peaks"].default == dd.PEAK_VALIDATION["required_peaks"], fn.__name__
        assert sig["peak_threshold_sd"].default == dd.PEAK_VALIDATION["peak_threshold_sd"], fn.__name__


def test_consensus_defaults_match_shared():
    from hfoGUI.core import Detector as D
    src = inspect.getsource(D.consensus_detect_events)
    assert "_HIL_DEF['threshold_sd']" in src and "_HIL_DEF['required_peaks']" in src


def test_region_presets_single_definition():
    import hfoGUI.cli as cli
    from hfoGUI.core.detection_defaults import region_presets
    a, b, ref = cli._get_region_presets(), cli._build_default_region_presets(), region_presets()
    assert a == ref and b == ref
    assert ref["LEC"]["bands"]["ripple"] == [100, 160]
    for region in ref.values():
        assert region["threshold_sd"] == 4.0
        assert region["required_peaks"] == 6 and region["required_peak_sd"] == 3.0
    a["LEC"]["bands"]["ripple"][0] = 1          # callers get a copy
    assert region_presets()["LEC"]["bands"]["ripple"] == [100, 160]


@pytest.fixture(scope="module")
def qapp():
    from pyqtgraph.Qt import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _fake_main(tmp_path):
    return types.SimpleNamespace(SETTINGS_DIR=str(tmp_path))


def test_gui_hilbert_window_defaults_match_shared(qapp, tmp_path):
    from hfoGUI.core import Score as S
    score = types.SimpleNamespace(mainWindow=_fake_main(tmp_path))   # empty settings dir: no saved params
    w = S.HilbertParametersWindow(_fake_main(tmp_path), score)
    got = {k: w.hilbert_fields[i, j + 1].text() for k, (i, j) in w.Hilbert_field_positions.items()}
    assert float(got["Epoch(s):"]) == 300
    assert float(got["Threshold(SD):"]) == 4
    assert float(got["Minimum Time(ms):"]) == 10
    assert float(got["Required Peaks:"]) == 6
    assert float(got["Required Peak Threshold(SD):"]) == 3
    assert float(got["Boundary Threshold(Percent)"]) == 30


def test_gui_dl_window_peak_defaults_match_shared(qapp, tmp_path):
    from hfoGUI.core import Score as S
    w = S.DLParametersWindow(_fake_main(tmp_path), types.SimpleNamespace(mainWindow=_fake_main(tmp_path)))
    assert w.required_peaks_spin.value() == 4
    assert w.peak_threshold_sd_spin.value() == 5.0


def test_gui_region_preset_writes_shared_hilbert_params(tmp_path):
    import json
    from hfoGUI.core import Score as S
    fake = types.SimpleNamespace(mainWindow=_fake_main(tmp_path))
    S.ScoreWindow._update_hilbert_params_from_profile(fake, S.ScoreWindow._build_region_presets(fake)["LEC"])
    params = json.load(open(tmp_path / "hilbert_params.json"))
    assert params["Min Frequency(Hz):"] == "100" and params["Max Frequency(Hz):"] == "160"
    assert float(params["Threshold(SD):"]) == 4.0
    assert float(params["Required Peaks:"]) == 6 and float(params["Required Peak Threshold(SD):"]) == 3.0


# ---------------------------------------------------------------- 2. Max Frequency
@pytest.mark.parametrize("text,src,expected", [
    ("160", "rec.egf", 160.0),        # user's band kept (was forced to 500)
    ("250", "rec.egf4", 250.0),
    ("", "rec.egf", 500.0),           # blank -> file-type default
    ("abc", "rec.egf", 500.0),
    ("0", "rec.egf", 500.0),
    ("100", "rec.eeg", 100.0),
    ("500", "rec.eeg", 125.0),        # .eeg (250 Hz) capped at Nyquist
    ("", "rec.eeg", 125.0),
])
def test_resolve_hilbert_max_freq(text, src, expected):
    from hfoGUI.core.Score import resolve_hilbert_max_freq
    assert resolve_hilbert_max_freq(text, src) == expected


# ---------------------------------------------------------------- 3. merge in the GUI
class _Sig:
    def __init__(self):
        self.items = []

    def emit(self, item):
        self.items.append(item)


def _fake_score(qapp):
    from hfoGUI.core import Score as S
    from pyqtgraph.Qt import QtWidgets
    fake = types.SimpleNamespace(
        EOI_headers={"ID#:": 0, "Start Time(ms):": 1, "Stop Time(ms):": 2, "Duration(ms):": 3, "Settings File:": 4},
        events_detected=QtWidgets.QLineEdit(), IDs=[], settings_fname="x", AddItemSignal=types.SimpleNamespace(),
        eoi_method=types.SimpleNamespace(currentText=lambda: "STE"))
    fake.AddItemSignal.childAdded = _Sig()
    fake.createID = lambda method: f"STE{len(fake.IDs) + 1}"
    return S, fake


def test_gui_detection_results_are_merged_like_cli(qapp):
    from hfoGUI.cli import _merge_events_25ms
    S, fake = _fake_score(qapp)
    events = np.array([[100.0, 150.0], [170.0, 200.0], [300.0, 340.0], [400.0, 420.0], [444.0, 460.0]])
    S._process_detection_results(fake, events)
    got = [(float(it.text(1)), float(it.text(2))) for it in fake.AddItemSignal.childAdded.items]
    assert got == [tuple(r) for r in _merge_events_25ms(events)]
    assert got == [(100.0, 200.0), (300.0, 340.0), (400.0, 460.0)]
    assert fake.events_detected.text() == "3"


def test_gui_consensus_does_not_merge_unsupported_gaps(qapp):
    S, fake = _fake_score(qapp)
    events = np.array([[100.0, 120.0], [130.0, 150.0]])
    S._process_detection_results(fake, events, merge=False)
    got = [(float(it.text(1)), float(it.text(2))) for it in fake.AddItemSignal.childAdded.items]
    assert got == [(100.0, 120.0), (130.0, 150.0)]


def test_gui_hilbert_detection_merges_like_cli(qapp, monkeypatch):
    S, fake = _fake_score(qapp)
    fake.source_filename = __file__
    fake.settingsWindow = types.SimpleNamespace(loaded_sources={__file__: (np.zeros(10), 4800.0)})
    fake.progressSignal = types.SimpleNamespace(progress=types.SimpleNamespace(emit=lambda *a: None))
    for k, v in dict(epoch=300, sd_num=4, min_duration=10, min_freq=100, max_freq=160, required_peak_number=6,
                     required_peak_sd=3, boundary_fraction=0.3).items():
        setattr(fake, k, v)
    monkeypatch.setitem(S.HilbertDetection.__globals__, "hilbert_detect_events",
                        lambda *a, **k: np.array([[0.0, 20.0], [30.0, 50.0], [200.0, 230.0]]))
    S.HilbertDetection(fake)
    assert len(fake.AddItemSignal.childAdded.items) == 2


# ---------------------------------------------------------------- 4. spatial mapper EOI reader
def _parse(path):
    sys.path.insert(0, str(ROOT / "spatial_mapper" / "src"))
    try:
        import eoi_parsing
    finally:
        sys.path.remove(str(ROOT / "spatial_mapper" / "src"))
    return eoi_parsing.parse_eoi_file(path)


def test_eoi_reader_reads_stlar_cli_score_file(tmp_path):
    f = tmp_path / "rec_HIL.txt"
    f.write_text("ID#:\tStart Time(ms):\tStop Time(ms):\tSettings File:\n"
                 "HIL1\t3770.4\t3868.9\tout/rec_HIL_settings.json\n"
                 "HIL2\t4142.7\t4178.5\tout/rec_HIL_settings.json\n")
    assert _parse(f) == [(3770.4, 3868.9), (4142.7, 4178.5)]


def test_eoi_reader_reads_gui_score_file_with_duration(tmp_path):
    f = tmp_path / "rec_GUI.txt"
    f.write_text("ID#:\tStart Time(ms):\tStop Time(ms):\tDuration(ms):\tSettings File:\n"
                 "HIL6\t18767.9\t18881.0\t113.1\tC:\\data\\HFOScores\\rec\\rec_HIL_settings.txt\n")
    assert _parse(f) == [(18767.9, 18881.0)]


def test_eoi_reader_reads_plain_and_headed_tables(tmp_path):
    a = tmp_path / "a.csv"; a.write_text("3770.4,3868.9\n4142.7,4178.5\n")
    b = tmp_path / "b.csv"; b.write_text("# comment\nstart_ms,stop_ms\n10,20\n30,40\n")
    c = tmp_path / "c.txt"; c.write_text("1\t10\t20\n2\t30\t40\n")            # numeric ID, start, stop
    d = tmp_path / "d.txt"; d.write_text("10\t20\t10\n30\t45\t15\n")            # start, stop, duration
    assert _parse(a) == [(3770.4, 3868.9), (4142.7, 4178.5)]
    assert _parse(b) == [(10.0, 20.0), (30.0, 40.0)]
    assert _parse(c) == [(10.0, 20.0), (30.0, 40.0)]
    assert _parse(d) == [(10.0, 20.0), (30.0, 45.0)]


# ---------------------------------------------------------------- 5. spatial mapper chunk default
def test_spatial_mapper_gui_chunk_default_is_30s():
    src = (ROOT / "spatial_mapper" / "src" / "main.py").read_text(encoding="utf-8")
    assert "self.chunk_size = 30 " in src
    assert 'chunkSizeTextBox.setText("60")' not in src
