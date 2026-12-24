"""DL full-recording scan: merged positive stretches > 2 s are reported as bursts, not silently dropped (PI, 2026-12).

The scan classifies short windows, joins positive windows less than --gap-threshold apart and used to discard any
merged interval longer than 2 s as artefact without telling anyone. Each such stretch is now ONE burst record
(start, end, duration, n_positive_windows, mean/max probability, is_burst=True); ordinary events carry
is_burst=False. Bursts are written to the DL score file, listed in the GUI as 'DL burst', skip the peak check and
are excluded from metrics-batch rates and EOI readers unless the user opts in (--include-dl-bursts).
"""
import os
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

torch = pytest.importorskip("torch")

FS = 1000.0
WIN_S, OVERLAP = 0.06, 0.5          # 60-sample windows, hop 30
N = int(10 * FS)                    # 10 s
BURST = (2010, 5010)                # window starts in [2010, 5010) positive -> 2.010-5.040 s (3.03 s)
EVENT_START = 7020                  # one positive window -> 7.020-7.080 s (60 ms)


def _window_starts():
    return list(range(0, N, int(WIN_S * FS * (1 - OVERLAP))))


def _logits():
    lg = []
    for s in _window_starts():
        if BURST[0] <= s < BURST[1]:
            lg.append(5.0 if s == 3000 else 3.0)
        elif s == EVENT_START:
            lg.append(2.0)
        else:
            lg.append(-6.0)
    return np.asarray(lg, dtype=np.float32)


class _Stub(torch.nn.Module):
    """Returns pre-set logits for consecutive windows (the scan feeds windows in time order)."""

    def __init__(self):
        super().__init__()
        self.logits = torch.from_numpy(_logits())
        self.i = 0

    def forward(self, x):
        out = self.logits[self.i:self.i + len(x)].reshape(-1, 1)
        self.i += len(x)
        return out


@pytest.fixture
def stub_model(monkeypatch):
    import hfoGUI.core.Detector as D
    monkeypatch.setattr(D, "load_dl_model", lambda *a, **k: (_Stub(), None))
    import sys
    if "core.Detector" in sys.modules:                  # the GUI imports the module as `core.Detector`
        monkeypatch.setattr(sys.modules["core.Detector"], "load_dl_model", lambda *a, **k: (_Stub(), None))
    return D


def _sig():
    return np.random.default_rng(0).standard_normal(N).astype(np.float32)


def _sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


# ------------------------------------------------------------------------- detector
def test_detector_reports_long_stretch_as_one_burst(stub_model):
    D = stub_model
    det = D._LocalDLDetector(D.ParamDL(FS, "stub", window_size=WIN_S, overlap=OVERLAP, batch_size=64))
    recs = det.detect(_sig())
    bursts = [r for r in recs if r["is_burst"]]
    events = [r for r in recs if not r["is_burst"]]
    assert len(bursts) == 1 and len(events) == 1
    b = bursts[0]
    assert b["start"] == pytest.approx(2.010) and b["end"] == pytest.approx(5.040)
    assert b["n_positive_windows"] == 100
    assert b["max_prob"] == pytest.approx(_sigmoid(5.0), abs=1e-6)
    assert b["mean_prob"] == pytest.approx((99 * _sigmoid(3.0) + _sigmoid(5.0)) / 100, abs=1e-6)
    e = events[0]
    assert (e["start"], e["end"]) == (pytest.approx(7.020), pytest.approx(7.080))
    assert e["n_positive_windows"] == 1 and e["max_prob"] == pytest.approx(_sigmoid(2.0), abs=1e-6)


def test_dl_detect_events_returns_bursts_in_info_and_events_unchanged(stub_model):
    D = stub_model
    kw = dict(window_size=WIN_S, overlap=OVERLAP, batch_size=64)
    eois = D.dl_detect_events(_sig(), FS, "stub", **kw)                       # legacy return: events only
    assert np.allclose(eois, [[7020.0, 7080.0]])
    eois, info = D.dl_detect_events(_sig(), FS, "stub", return_info=True, **kw)
    assert np.allclose(eois, [[7020.0, 7080.0]])
    assert info["n_bursts"] == 1 and info["max_event_duration_s"] == 2.0
    b = info["bursts"][0]
    assert b["is_burst"] is True
    assert (b["start_ms"], b["stop_ms"], b["duration_ms"]) == (
        pytest.approx(2010.0), pytest.approx(5040.0), pytest.approx(3030.0))
    assert info["events"][0]["is_burst"] is False and info["events"][0]["n_positive_windows"] == 1
    eois, probs, info = D.dl_detect_events(_sig(), FS, "stub", return_info=True, dump_probs=True, **kw)
    assert len(probs) == len(_window_starts()) and info["n_bursts"] == 1


# ------------------------------------------------------------------------- CLI
def _run_cli(monkeypatch, tmp_path, *extra):
    import hfoGUI.cli as cli
    monkeypatch.setattr(cli, "_load_and_scale_data", lambda *a, **k: (np.zeros(N), FS))
    args = cli.build_parser().parse_args(
        ["dl-batch", "-f", str(tmp_path / "rec.egf"), "--model-path", "stub", "-o", str(tmp_path / "out"),
         "--skip-bits2uv", "--window-size", str(WIN_S), "--overlap", str(OVERLAP), *extra])
    n = cli._process_dl_file(tmp_path / "rec.egf", None, args)
    df = pd.read_csv(tmp_path / "out" / "rec_DL.txt", sep="\t")
    return n, df


def test_cli_writes_burst_record_and_counts_only_events(stub_model, monkeypatch, tmp_path, capsys):
    n, df = _run_cli(monkeypatch, tmp_path, "--no-peak-validation")
    assert n == 1                                             # bursts are not counted as events
    assert list(df["ID#:"]) == ["DLB1", "DL1"]
    assert list(df["Is Burst:"]) == [True, False]
    assert df["Duration(ms):"].tolist() == pytest.approx([3030.0, 60.0])
    assert df["N Positive Windows:"].tolist() == [100, 1]
    assert df["Max Prob:"].iloc[0] == pytest.approx(_sigmoid(5.0), abs=1e-4)
    assert "1 DL burst" in capsys.readouterr().out
    import json
    settings = json.loads((tmp_path / "out" / "rec_DL_settings.json").read_text())
    assert settings["n_bursts"] == 1 and settings["max_event_duration_s"] == 2.0


def test_cli_bursts_bypass_peak_check(stub_model, monkeypatch, tmp_path):
    n, df = _run_cli(monkeypatch, tmp_path)                   # flat signal: the 60-ms event fails the peak check
    assert n == 0
    assert list(df["Is Burst:"]) == [True]


# ------------------------------------------------------------------------- downstream readers
def _dl_scores(path):
    pd.DataFrame({"ID#:": ["DL1", "DLB1", "DL2"], "Start Time(ms):": [1000.0, 2000.0, 9000.0],
                  "Stop Time(ms):": [1060.0, 5000.0, 9050.0], "Settings File:": ["s", "s", "s"],
                  "Duration(ms):": [60.0, 3000.0, 50.0], "Is Burst:": [False, True, False],
                  "N Positive Windows:": [1, 99, 1], "Mean Prob:": [.9, .95, .8], "Max Prob:": [.9, .99, .8]}
                 ).to_csv(path, sep="\t", index=False)


def _metrics(path):
    return dict(pd.read_csv(path).values)


@pytest.mark.parametrize("include", [False, True])
def test_metrics_exclude_bursts_unless_opted_in(tmp_path, include):
    from hfoGUI import cli
    src = tmp_path / "rec_DL.txt"
    _dl_scores(src)
    out = tmp_path / "m"
    extra = ["--include-dl-bursts"] if include else []
    cli.main(cli.build_parser().parse_args(["metrics-batch", "-f", str(src), "-o", str(out),
                                             "--duration-min", "1", *extra]))
    m = _metrics(out / "rec_DL_hfo_metrics.csv")
    assert float(m["total_events"]) == (3 if include else 2)
    assert float(m["event_rate_per_min"]) == (3.0 if include else 2.0)
    assert float(m["dl_bursts_excluded"]) == (0 if include else 1)


def test_eoi_reader_skips_bursts(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "eoi_parsing_t", Path(__file__).resolve().parents[1] / "spatial_mapper" / "src" / "eoi_parsing.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = tmp_path / "rec_DL.txt"
    _dl_scores(src)
    assert mod.parse_eoi_file(str(src)) == [(1000.0, 1060.0), (9000.0, 9050.0)]


# ------------------------------------------------------------------------- GUI
@pytest.fixture(scope="module")
def qapp():
    from pyqtgraph.Qt import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_gui_scan_lists_burst_as_dl_burst(qapp, stub_model, tmp_path, monkeypatch):
    import sys
    from pyqtgraph.Qt import QtWidgets
    from hfoGUI.core import Score as S
    # DLDetection imports the detector as `core.Detector` (a separate module object from hfoGUI.core.Detector)
    monkeypatch.setattr(sys.modules["core.Detector"], "load_dl_model", lambda *a, **k: (_Stub(), None))
    src = tmp_path / "rec.egf"
    src.write_bytes(b"x")
    msgs, eois = [], []
    score_headers = {"ID#:": 0, "Score:": 1, "Start Time(ms):": 2, "Stop Time(ms):": 3, "Duration(ms):": 4,
                     "Behavioral State:": 5, "Scorer:": 6, "Settings File:": 7}
    eoi_headers = {"ID#:": 0, "Start Time(ms):": 1, "Stop Time(ms):": 2, "Duration(ms):": 3, "Settings File:": 4}
    w = types.SimpleNamespace(
        source_filename=str(src), dl_use_cwt=False, dl_model_path="stub", dl_threshold=0.5, dl_batch_size=64,
        dl_window_size=WIN_S, dl_overlap=OVERLAP, dl_gap_threshold=0.05, dl_enable_peak_validation=False,
        settingsWindow=types.SimpleNamespace(loaded_sources={str(src): (_sig(), FS)}),
        progressSignal=types.SimpleNamespace(progress=types.SimpleNamespace(emit=msgs.append)),
        EOI=QtWidgets.QTreeWidget(), scores=QtWidgets.QTreeWidget(), EOI_headers=eoi_headers,
        score_headers=score_headers, IDs=[], id_abbreviations={"deep learning": "DL"},
        events_detected=QtWidgets.QLabel(), eoi_method=types.SimpleNamespace(currentText=lambda: "Deep Learning"),
        AddItemSignal=types.SimpleNamespace(childAdded=types.SimpleNamespace(emit=eois.append)),
        settings_fname="settings.json")
    w.createID = lambda source: S.ScoreWindow.createID(w, source)
    w.existingID = lambda source: S.ScoreWindow.existingID(w, source)
    S.DLDetection(w)
    assert not [m for m in msgs if "Error" in m], msgs
    assert len(eois) == 1 and float(eois[0].text(1)) == pytest.approx(7020.0)
    assert w.scores.topLevelItemCount() == 1
    item = w.scores.topLevelItem(0)
    assert item.text(1) == "DL burst"
    assert float(item.text(2)) == pytest.approx(2010.0) and float(item.text(3)) == pytest.approx(5040.0)
    assert "n=100" in item.text(6)
    assert any("burst" in m.lower() for m in msgs)
