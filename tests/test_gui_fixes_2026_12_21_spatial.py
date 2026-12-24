"""Regression tests for the Spatial-GUI fixes of 2026-12-21 (code-reading bug list, items 3, 14 and 15)."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openpyxl
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from test_spatial_mapper import _import_spatial   # noqa: E402

GUI = _import_spatial('main')
ROOT = Path(__file__).resolve().parents[1]
BANDS = ['Delta', 'Theta', 'Beta', 'Low Gamma', 'High Gamma', 'Ripple', 'Fast Ripple']


@pytest.fixture(scope='module')
def app():
    return GUI.QApplication.instance() or GUI.QApplication([])


@pytest.fixture
def window(app, monkeypatch):
    for name in ('information', 'warning', 'critical'):
        monkeypatch.setattr(GUI.QMessageBox, name, staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(GUI, '_OUTPUT_DIRS', {})
    monkeypatch.setattr(GUI, '_remember_output_dir', lambda kind, path: GUI._OUTPUT_DIRS.__setitem__(kind, path))
    monkeypatch.setattr(GUI, '_remembered_output_dir', lambda kind: GUI._OUTPUT_DIRS.get(kind))
    w = GUI.frequencyPlotWindow()
    yield w
    w.close()


# ------------------------------------------------------------------ 3. PPM: blank = header, numbers with decimals
@pytest.mark.parametrize('text,expected,error', [('', None, False), ('  ', None, False), ('485', 485.0, False),
                                                 ('485.1', 485.1, False), ('abc', None, True), ('-3', None, True),
                                                 ('0', None, True)])
def test_parse_ppm_text(text, expected, error):
    value, msg = GUI.parse_ppm_text(text)
    assert value == expected and bool(msg) == error


def test_ppm_field_defaults_blank_and_accepts_decimals(window):
    assert window.ppm is None and window.ppmTextBox.text() == ''          # was 511
    assert 'header' in window.ppmTextBox.placeholderText() and 'header' in window.ppm_status_label.text()
    window.ppmTextBox.setText('485.1')                                   # isnumeric() rejected this
    assert window.ppm == 485.1 and window._input_error() is None
    assert '485.1 (user)' in window.ppm_status_label.text()
    window.ppmTextBox.setText('48x')
    assert window.ppm is None and 'not a number' in window._input_error()
    assert 'not a number' in window.ppm_status_label.text()              # visible next to the field
    window.ppmTextBox.setText('')
    assert window.ppm is None and window._input_error() is None


def test_chunk_and_speed_accept_decimals_and_reject_garbage(window):
    boxes = window.findChildren(GUI.QLineEdit)
    chunk = next(b for b in boxes if b.text() == '30')
    chunk.setText('2.5')
    assert window.chunk_size == 2.5 and window._input_error() is None
    chunk.setText('x')
    assert window.chunk_size is None and 'Chunk size' in window._input_error()
    chunk.setText('30')
    speed = next(b for b in boxes if 'range filter' in b.placeholderText())
    speed.setText('0.5,5.5')
    assert (window.speed_lowerbound, window.speed_upperbound) == (0.5, 5.5)
    speed.setText('fast')
    assert 'Speed filter' in window._input_error()


def test_ppm_handoff_argument(window):
    window.applyPPMArgument('None')                    # what older HFO GUIs passed for "no PPM"
    assert window.ppm is None and window.ppmTextBox.text() == ''
    window.applyPPMArgument('485.1')
    assert window.ppm == 485.1 and window.ppmTextBox.text() == '485.1'  # was truncated to 485
    window.applyPPMArgument('')
    assert window.ppm is None


def test_render_reports_ppm_used_from_header(window):
    window.updatePPMStatus({'ppm': 300.0, 'ppm_source': 'pos header pixels_per_metre'})
    assert window.ppm_status_label.text() == 'PPM used: 300 (pos header pixels_per_metre)'


def test_run_with_blank_ppm_passes_none(window, monkeypatch, tmp_path):
    """Blank PPM is no longer an input error; the worker receives None (= .pos header)."""
    seen = {}

    class FakeWorker:
        def __init__(self, fn, files, ppm, *a, **k):
            seen['ppm'] = ppm
            self.signals = SimpleNamespace(image_data=SimpleNamespace(connect=lambda *a: None),
                                           progress=SimpleNamespace(connect=lambda *a: None),
                                           text_progress=SimpleNamespace(connect=lambda *a: None))

        def start(self):
            pass

    monkeypatch.setattr(GUI, 'Worker', FakeWorker)
    window.files = [str(tmp_path / 'r.pos'), str(tmp_path / 'r.egf')]
    window.render_button.click()                       # Re-Render path
    assert 'ppm' in seen and seen['ppm'] is None


# ------------------------------------------------------------------ 15. exports ask for an output folder
def _powers():
    return {b: np.array([1., 2.]) for b in BANDS}


def test_save_data_asks_for_folder_and_records_ppm(window, tmp_path, monkeypatch):
    data = tmp_path / 'data'
    data.mkdir()
    window.active_folder = str(data)
    window.files = [None, str(data / 'rec.eeg')]
    window.chunk_powers_data, window.pos_t, window.tracking_data = _powers(), np.array([0., 30.]), None
    window.arena_geometry = {'ppm': 300.0, 'ppm_source': 'pos header pixels_per_metre'}
    asked = []
    monkeypatch.setattr(GUI, 'choose_output_folder', lambda *a: asked.append(a) or None)
    window.saveDataClicked()                           # cancelled: nothing written
    assert asked and asked[0][2:4] == ('ssm_save', 'ssm_output') and not list(data.iterdir())
    out = tmp_path / 'chosen'
    out.mkdir()
    monkeypatch.setattr(GUI, 'choose_output_folder', lambda *a: str(out))
    window.saveDataClicked()
    assert (out / 'rec_SSM.xlsx').exists() and not list(data.iterdir())   # never into the data folder
    settings = dict(openpyxl.load_workbook(out / 'rec_SSM.xlsx')['Settings'].values)
    assert settings['ppm'] == 300 and settings['ppm_source'] == 'pos header pixels_per_metre'


def test_output_folder_default_is_subfolder_and_remembered(window, tmp_path, monkeypatch):
    data = tmp_path / 'data'
    data.mkdir()
    assert GUI.default_output_dir(str(data), 'ssm_output', 'k') == str(data / 'ssm_output')
    monkeypatch.setattr(GUI.OutputFolderDialog, 'exec_', lambda self: GUI.QDialog.Accepted)
    got = GUI.choose_output_folder(window, str(data), 'k', 'ssm_output', 't')
    assert got == str(data / 'ssm_output') and os.path.isdir(got)
    assert GUI.default_output_dir(str(tmp_path / 'other'), 'ssm_output', 'k') == got      # remembered
    monkeypatch.setattr(GUI.OutputFolderDialog, 'exec_', lambda self: GUI.QDialog.Rejected)
    assert GUI.choose_output_folder(window, str(data), 'k2', 'x', 't') is None
    assert not (data / 'x').exists()


def test_binned_studio_export_cancel_writes_nothing(window, tmp_path, monkeypatch):
    studio = GUI.BinnedAnalysisWindow(parent=None, binned_data=None, files=[None, 'r.eeg'],
                                      active_folder=str(tmp_path))
    studio.binned_data = {'type': 'polar'}
    asked = []
    monkeypatch.setattr(GUI, 'choose_output_folder', lambda *a: asked.append(a) or None)
    studio.exportData()
    studio.exportAllPngs()
    assert len(asked) == 2 and asked[0][2:4] == ('binned_studio', 'binned_analysis_output')
    assert not (tmp_path / 'binned_analysis_output').exists()
    studio.close()


def test_batch_asks_for_output_folder(window, tmp_path, monkeypatch):
    data = tmp_path / 'data'
    data.mkdir()
    out = tmp_path / 'batch_out'
    seen = {}

    class FakeBatch:
        def __init__(self, folder, ppm, *a, output_dir=None, **k):
            seen.update(folder=folder, ppm=ppm, output_dir=output_dir)
            self.progress_update = self.progress_value = self.finished_signal = self.error_signal = \
                SimpleNamespace(connect=lambda *a: None)

        def start(self):
            seen['started'] = True

    monkeypatch.setattr(GUI, 'BatchWorkerThread', FakeBatch)
    monkeypatch.setattr(GUI.QFileDialog, 'getExistingDirectory', lambda *a, **k: str(data))
    monkeypatch.setattr(GUI, 'choose_output_folder', lambda *a: None)
    window.browseFolderClicked()
    assert 'started' not in seen                       # cancelled at the output-folder step
    monkeypatch.setattr(GUI, 'choose_output_folder', lambda *a: str(out))
    window.browseFolderClicked()
    assert seen == {'folder': str(data), 'ppm': None, 'output_dir': str(out), 'started': True}


# ------------------------------------------------------------------ 14. batch binned export (end to end)
_BATCH_SCRIPT = r'''
import os, sys, json
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, os.getcwd())
from PyQt5.QtWidgets import QApplication
app = QApplication.instance() or QApplication(sys.argv)
import main as M
folder, out, arena = sys.argv[1], sys.argv[2], sys.argv[3]
w = M.BatchWorkerThread(folder, None, 10, "hann", 0, 100, output_dir=out, arena=arena)
msgs, done = [], {}
w.progress_update.connect(msgs.append)
w.error_signal.connect(lambda m: msgs.append("ERROR " + m))
w.finished_signal.connect(done.update)
w.run()
print("JSON" + json.dumps({"msgs": msgs, "done": done, "files": sorted(os.listdir(out)),
                           "data_files": sorted(os.listdir(folder))}, default=str), flush=True)
os._exit(0)
'''


@pytest.mark.parametrize('arena', ['circle', 'square'])
def test_batch_binned_export_runs_end_to_end(tmp_path, arena):
    import test_arena_geometry as AG
    data = AG._recording(tmp_path / 'data', *AG._lissajous(seconds=40))
    out = tmp_path / 'out'
    out.mkdir()
    script = tmp_path / 'batch.py'
    script.write_text(_BATCH_SCRIPT)
    env = dict(os.environ, QT_QPA_PLATFORM='offscreen', MPLBACKEND='Agg')
    r = subprocess.run([sys.executable, str(script), str(data), str(out), arena], cwd=str(ROOT / 'spatial_mapper' / 'src'),
                       capture_output=True, text=True, timeout=300, env=env)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith('JSON')]
    assert line, r.stdout[-2000:] + r.stderr[-2000:]
    res = json.loads(line[0][4:])
    assert not any('Binned export failed' in m for m in res['msgs']), res['msgs']    # always failed before
    assert res['done']['successful'] == ['r.egf'] and not res['done']['failed']
    assert any(f.startswith('r_binned') for f in res['files']) and 'r_SSM.csv' in res['files']
    assert ('r_binned_heatmap.jpg' in res['files']) == (arena == 'square')          # 4x4 heatmap JPG
    assert any('PPM 300' in m and 'header' in m for m in res['msgs'])                # PPM used is reported
    assert res['data_files'] == ['r.egf', 'r.pos', 'r.set']                          # data folder untouched
    with open(out / 'r_arena_geometry.csv', newline='') as f:
        meta = {row[0]: row[1] for row in csv.reader(f)}
    assert float(meta['ppm']) == 300 and 'header' in meta['ppm_source']
