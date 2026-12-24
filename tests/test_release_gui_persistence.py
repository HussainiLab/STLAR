import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'hfoGUI'))

import pytest
from pyqtgraph.Qt import QtWidgets
from core.Score import ScoreWindow, HilbertParametersWindow
from core.detection_defaults import HILBERT


@pytest.fixture(scope='module')
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app, tmp_path):
    main = QtWidgets.QWidget()
    main.set_lr = lambda *args: None
    main.SETTINGS_DIR = str(tmp_path)
    win = ScoreWindow(main, SimpleNamespace(loaded_sources={}))
    yield win
    win.close()
    main.close()


def choose(monkeypatch, path):
    result = (str(path), 'Text Files (*.txt)')
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getSaveFileName', lambda *a, **k: result)
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getOpenFileName', lambda *a, **k: result)


def add(tree, values):
    item = QtWidgets.QTreeWidgetItem(values)
    tree.addTopLevelItem(item)
    return item


def row(tree, n):
    return [tree.topLevelItem(0).text(i) for i in range(n)]


def test_score_roundtrip_preserves_all_displayed_fields(window, tmp_path, monkeypatch):
    path = tmp_path / 'folder with spaces' / 'scores.txt'
    choose(monkeypatch, path)
    window.score_filename.setText(str(path))
    expected = ['HIL1', 'None', '12.25', '40.5', '28.250', 'rest', 'Dr X', str(tmp_path / 'detector settings.json')]
    add(window.scores, expected)
    window.IDs.append('HIL1')
    window.saveScores()
    window.loadScores()
    assert row(window.scores, 8) == expected


def test_eoi_roundtrip_preserves_settings(window, tmp_path, monkeypatch):
    path = tmp_path / 'EOIs.txt'
    choose(monkeypatch, path)
    window.eoi_filename.setText(str(path))
    expected = ['HIL2', '12.25', '40.5', '28.250', str(tmp_path / 'settings path.json')]
    add(window.EOI, expected)
    window.IDs.append('HIL2')
    window.saveAutomaticEOIs()
    window.loadAutomaticEOIs()
    assert row(window.EOI, 5) == expected
    assert window.events_detected.text() == '1'


def test_legacy_files_without_metadata(window, tmp_path, monkeypatch):
    score = tmp_path / 'old-score.txt'
    score.write_text('\tScore:\tStart Time(ms):\tStop Time(ms):\tScorer:\n0\tNone\t10\t25\tJane\n')
    choose(monkeypatch, score)
    window.score_filename.setText(str(score))
    window.loadScores()
    assert row(window.scores, 8) == ['UNK1', 'None', '10', '25', '15.000', 'unknown', 'Jane', 'N/A']
    eoi = tmp_path / 'old-eoi.txt'
    eoi.write_text('\tID#:\tStart Time(ms):\tStop Time(ms):\n0\tHIL3\t20\t50\n')
    choose(monkeypatch, eoi)
    window.eoi_filename.setText(str(eoi))
    window.loadAutomaticEOIs()
    assert row(window.EOI, 5) == ['HIL3', '20', '50', '30.000', 'Unknown']


def test_hilbert_reset_uses_central_defaults_and_persists(window, tmp_path):
    dialog = HilbertParametersWindow(window.mainWindow, window)
    for i, j in dialog.Hilbert_field_positions.values():
        dialog.hilbert_fields[i, j + 1].setText('1')
    dialog.reset_btn.click()
    mapping = {'Epoch(s):': 'epoch_s', 'Threshold(SD):': 'threshold_sd',
               'Minimum Time(ms):': 'min_duration_ms', 'Required Peaks:': 'required_peaks',
               'Required Peak Threshold(SD):': 'required_peak_sd',
               'Boundary Threshold(Percent)': 'boundary_percent'}
    saved = json.loads((tmp_path / 'hilbert_params.json').read_text())
    for label, key in mapping.items():
        i, j = dialog.Hilbert_field_positions[label]
        assert float(dialog.hilbert_fields[i, j + 1].text()) == HILBERT[key]
        assert float(saved[label]) == HILBERT[key]
    assert float(saved['Min Frequency(Hz):']) == 80
    assert float(saved['Max Frequency(Hz):']) == 500
    dialog.close()
