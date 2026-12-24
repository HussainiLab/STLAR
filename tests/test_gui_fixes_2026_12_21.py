"""Regression tests for the HFO-GUI fixes of 2026-12-21 (code-reading bug list, items 1, 2 and 4-13, 16).

Spatial-GUI items (3, 14, 15) are in test_gui_fixes_2026_12_21_spatial.py: the two GUIs import different top-level
`core` packages, so they are kept in separate modules.
"""
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'hfoGUI'))

from pyqtgraph.Qt import QtCore, QtWidgets   # noqa: E402
import core.Score as S                        # noqa: E402
import core.GUI_Utils as GU                   # noqa: E402
from core import detection_defaults as DD     # noqa: E402

# The September 2026 files that were committed in <repo>/settings and loaded when the GUI was started from the
# repository root (verbatim copies of c0cc737:settings/*.json).
STALE = {
    'consensus_params.json': {"voting_strategy": "majority", "overlap_ms": 25.0, "hilbert_epoch": 300.0,
                              "hilbert_sd_num": 3.5, "hilbert_min_duration": 15.0, "hilbert_min_freq": 80.0,
                              "hilbert_max_freq": 500.0, "hilbert_required_peaks": 4, "hilbert_peak_sd": 2.0,
                              "ste_threshold": 2.5, "ste_window_size": 0.01, "ste_overlap": 0.5,
                              "ste_min_freq": 80.0, "ste_max_freq": 500.0, "mni_baseline_window": 10.0,
                              "mni_threshold_percentile": 98.0, "mni_min_freq": 80.0, "mni_max_freq": 500.0},
    'hilbert_params.json': {"Epoch(s):": "300.0", "Threshold(SD):": "3.5", "Minimum Time(ms):": "15.0",
                            "Min Frequency(Hz):": "80.0", "Max Frequency(Hz):": "250.0", "Required Peaks:": "4",
                            "Required Peak Threshold(SD):": "5", "Boundary Threshold(Percent)": "30"},
    'mni_params.json': {"baseline_window": 10.0, "threshold_percentile": 98.0, "min_freq": 80.0, "max_freq": 500.0},
    'ste_params.json': {"threshold": 2.5, "window_size": 0.01, "overlap": 0.5, "min_freq": 80.0, "max_freq": 500.0},
}


@pytest.fixture(scope='module')
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def boxes(monkeypatch):
    """Record (instead of showing) modal message boxes."""
    seen = []
    for name in ('warning', 'information', 'critical'):
        monkeypatch.setattr(QtWidgets.QMessageBox, name,
                            staticmethod(lambda *a, _n=name, **k: seen.append((_n,) + a[1:3])))
    return seen


@pytest.fixture
def win(app, tmp_path, monkeypatch, boxes):
    monkeypatch.setenv('STLAR_SETTINGS_DIR', str(tmp_path / 'user_settings'))
    main = QtWidgets.QWidget()
    main.set_lr = lambda *a: None
    main.SETTINGS_DIR = str(tmp_path)
    main.current_set_filename = str(tmp_path / 'rec.set')
    w = S.ScoreWindow(main, types.SimpleNamespace(loaded_sources={}))
    yield w
    for t in (w.hilbert_thread, w.ste_thread, w.mni_thread, w.dl_thread, w.consensus_thread):
        t.quit()
        t.wait(2000)
    w.close()
    main.close()


def _add_eoi(w, eoi_id, s, e, settings=''):
    it = S.TreeWidgetItem()
    for key, col in w.EOI_headers.items():
        it.setText(col, {'ID#:': eoi_id, 'Start Time(ms):': str(s), 'Stop Time(ms):': str(e),
                         'Duration(ms):': f'{e - s:.3f}', 'Settings File:': settings}[key])
    w.EOI.addTopLevelItem(it)
    w.IDs.append(eoi_id)
    return it


def _load_source(w, tmp_path):
    """A loaded 4800-Hz source: the STE/MNI/Consensus windows refuse to run (and keep the EOI list) without one."""
    src = tmp_path / 'rec.egf'
    src.write_bytes(b'x')
    w.source_filename = str(src)
    w.settingsWindow.loaded_sources = {str(src): (np.zeros(4800), 4800.0)}


def _wait(app, cond, timeout=5.0):
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    return cond()


# ------------------------------------------------------------------ 1. settings folder independent of the cwd
def test_settings_dir_is_per_user_not_cwd(app, tmp_path, monkeypatch):
    monkeypatch.delenv('STLAR_SETTINGS_DIR', raising=False)
    monkeypatch.setenv('APPDATA', str(tmp_path / 'appdata'))
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'xdg'))
    cwd = tmp_path / 'STLAR'                          # the old code used <cwd>/settings for a folder named STLAR
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    w = QtWidgets.QWidget()
    GU.background(w)
    assert Path(w.SETTINGS_DIR).parent.name == 'STLAR' and Path(w.SETTINGS_DIR).name == 'settings'
    assert str(tmp_path / 'appdata') in w.SETTINGS_DIR or str(tmp_path / 'xdg') in w.SETTINGS_DIR \
        or sys.platform == 'darwin'
    assert not (cwd / 'settings').exists()
    monkeypatch.chdir(tmp_path)
    w2 = QtWidgets.QWidget()
    GU.background(w2)
    assert w2.SETTINGS_DIR == w.SETTINGS_DIR          # same folder from any working directory
    monkeypatch.setenv('STLAR_SETTINGS_DIR', str(tmp_path / 'override'))
    assert GU.user_settings_dir() == str(tmp_path / 'override') and (tmp_path / 'override').is_dir()


def test_new_settings_dir_gets_profiles_but_not_stale_params(tmp_path, monkeypatch):
    """Graph Settings profiles (user files) are carried over / seeded; old detection *_params.json are not."""
    legacy = tmp_path / 'launch' / 'settings'
    legacy.mkdir(parents=True)
    (legacy / 'profiles.json').write_text(json.dumps({'mine': []}))
    (legacy / 'hilbert_params.json').write_text(json.dumps(STALE['hilbert_params.json']))
    monkeypatch.chdir(tmp_path / 'launch')
    monkeypatch.setenv('STLAR_SETTINGS_DIR', str(tmp_path / 'new'))
    path = Path(GU.user_settings_dir())
    assert json.loads((path / 'profiles.json').read_text()) == {'mine': []}
    assert not (path / 'hilbert_params.json').exists()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('STLAR_SETTINGS_DIR', str(tmp_path / 'fresh'))
    fresh = Path(GU.user_settings_dir())
    assert set(json.loads((fresh / 'profiles.json').read_text())) == {'hfo+speed', 'hfo'}   # shipped profiles


def test_repo_has_no_stale_settings_folder():
    """The committed September defaults (Hilbert 3.5 SD, STE 2.5, consensus 25 ms) are gone from the repo."""
    folder = ROOT / 'settings'
    stale = [p.name for p in folder.glob('*.json')] if folder.is_dir() else []
    assert stale == []


def test_stale_settings_files_still_load_without_crash(win, tmp_path):
    for name, data in STALE.items():
        (tmp_path / name).write_text(json.dumps(data))
    h = S.HilbertParametersWindow(win.mainWindow, win)
    got = {k: h.hilbert_fields[i, j + 1].text() for k, (i, j) in h.Hilbert_field_positions.items()}
    assert got['Threshold(SD):'] == '3.5'          # a user's saved value is still honoured...
    h.close()
    m = S.MNIParametersWindow(win.mainWindow, win)  # ...and removed keys (baseline_window) are ignored
    assert m.method_combo.currentData() == 'published' and float(m.percentile_edit.text()) == 98.0
    m.close()
    s = S.STEParametersWindow(win.mainWindow, win)
    assert float(s.threshold_edit.text()) == 2.5
    s.close()
    c = S.ConsensusParametersWindow(win.mainWindow, win)
    assert c.voting_combo.currentText().startswith('Majority') and float(c.overlap_edit.text()) == 25
    c.close()
    (tmp_path / 'hilbert_params.json').write_text(json.dumps({'Epoch(s):': 300, 'Threshold(SD):': None}))
    h = S.HilbertParametersWindow(win.mainWindow, win)   # non-string values (hand-edited file): no crash
    i, j = h.Hilbert_field_positions['Epoch(s):']
    assert h.hilbert_fields[i, j + 1].text() == '300'
    h.close()


# ------------------------------------------------------------------ 2. region presets use detection_defaults
@pytest.mark.parametrize('band', ['ripple', 'fast_ripple'])
def test_region_preset_values_come_from_detection_defaults(tmp_path, band):
    fake = types.SimpleNamespace(mainWindow=types.SimpleNamespace(SETTINGS_DIR=str(tmp_path)))
    prof = DD.region_presets()['LEC']
    prof['detection_band'] = band
    for fn in ('_update_hilbert_params_from_profile', '_update_ste_params_from_profile',
               '_update_mni_params_from_profile', '_update_consensus_params_from_profile'):
        getattr(S.ScoreWindow, fn)(fake, prof)
    lo, hi = prof['bands'][band]
    hil = json.loads((tmp_path / 'hilbert_params.json').read_text())
    ste = json.loads((tmp_path / 'ste_params.json').read_text())
    mni = json.loads((tmp_path / 'mni_params.json').read_text())
    con = json.loads((tmp_path / 'consensus_params.json').read_text())
    assert float(hil['Minimum Time(ms):']) == DD.HILBERT['min_duration_ms']          # was 15 (ripple_min_ms)
    assert float(hil['Epoch(s):']) == DD.HILBERT['epoch_s']
    assert float(hil['Boundary Threshold(Percent)']) == DD.HILBERT['boundary_percent']
    assert con['overlap_ms'] == 20.0                                                   # was 25
    assert con['hilbert_min_duration'] == DD.HILBERT['min_duration_ms']
    bands = [(float(hil['Min Frequency(Hz):']), float(hil['Max Frequency(Hz):'])),
             (ste['min_freq'], ste['max_freq']), (mni['min_freq'], mni['max_freq'])] + \
            [(con[f'{d}_min_freq'], con[f'{d}_max_freq']) for d in ('hilbert', 'ste', 'mni')]
    assert set(bands) == {(lo, hi)}                     # every detector on the SAME band (was 100-500 Hz for STE)
    assert ste['threshold'] == DD.STE['threshold'] and mni['baseline_percentile'] == DD.MNI['baseline_percentile']


def test_preset_dialog_offers_detection_band(app):
    prof = DD.region_presets()['LEC']
    d = S.RegionPresetDialog(None, 'LEC', prof)
    assert [d.detection_band_combo.itemData(i) for i in range(d.detection_band_combo.count())] == \
        ['ripple', 'fast_ripple']
    assert d.get_modified_preset()['detection_band'] == 'ripple'
    d.detection_band_combo.setCurrentIndex(1)
    assert d.get_modified_preset()['detection_band'] == 'fast_ripple'
    d.close()


# ------------------------------------------------------------------ 4. STE / consensus persistence
def test_ste_and_consensus_windows_save_params(win, tmp_path, monkeypatch):
    _load_source(win, tmp_path)
    starts, records = [], {}
    monkeypatch.setattr(S, '_start_detection', lambda score, th, fn, m: starts.append(m))
    monkeypatch.setattr(S, '_save_generic_settings', lambda score, tag, d: records.__setitem__(tag, d))
    s = S.STEParametersWindow(win.mainWindow, win)
    s.threshold_edit.setText('4.5')
    s.max_freq_edit.setText('160')
    s.analyze()
    assert json.loads((tmp_path / 'ste_params.json').read_text())['threshold'] == 4.5
    assert S.STEParametersWindow(win.mainWindow, win).max_freq_edit.text() == '160.0'
    c = S.ConsensusParametersWindow(win.mainWindow, win)
    c.voting_combo.setCurrentIndex(1)                  # Strict
    c.hilbert_peak_sd.setText('3.5')
    c.analyze()
    saved = json.loads((tmp_path / 'consensus_params.json').read_text())
    assert saved['voting_strategy'] == 'strict' and saved['hilbert_peak_sd'] == 3.5
    assert records['Consensus']['hilbert_peak_sd'] == 3.5                  # in the per-run settings record too
    c2 = S.ConsensusParametersWindow(win.mainWindow, win)
    assert c2.voting_combo.currentText().startswith('Strict')            # restored (always reset to Majority)
    assert starts == ['STE', 'Consensus']


# ------------------------------------------------------------------ 5. Find EOIs does not clear before Analyze
def test_find_eois_keeps_list_until_analyze(win, tmp_path, monkeypatch, boxes):
    _load_source(win, tmp_path)
    _add_eoi(win, 'HIL1', 10, 40)
    _add_eoi(win, 'HIL2', 100, 140)
    win.eoi_method.setCurrentText('STE')
    win.findEOIs()                                     # open...
    win.ste_window.close()                             # ...and cancel
    assert win.EOI.topLevelItemCount() == 2 and 'HIL1' in win.IDs
    win.eoi_method.setCurrentText('Deep Learning')
    win.findEOIs()
    dl = win.dl_window
    assert dl.mode_combo.currentData() == 'classify' and dl.mode_combo.model().item(0).isEnabled()
    dl.close()
    monkeypatch.setattr(S, '_start_detection', lambda *a: None)
    monkeypatch.setattr(S, '_save_generic_settings', lambda *a: None)
    s = S.STEParametersWindow(win.mainWindow, win)
    s.analyze()                                        # accepted: now the list is replaced
    assert win.EOI.topLevelItemCount() == 0 and 'HIL1' not in win.IDs


def test_running_detection_blocks_find_and_load(win, boxes):
    _add_eoi(win, 'HIL1', 10, 40)
    win._active_detection = 'Hilbert'
    win.findEOIs()
    win.eoi_filename.setText('x.txt')
    win.loadAutomaticEOIs()
    assert win.EOI.topLevelItemCount() == 1
    assert sum('still running' in str(b) for b in boxes) == 2
    win._active_detection = None


def test_dl_classify_branch_uses_snapshot_and_signal(app, monkeypatch):
    """Classifying existing EOIs: the window's snapshot is used (no widget access from the worker) and scores are
    handed over through AddItemSignal.scoreAdded (no direct addTopLevelItem from the worker thread)."""
    import core.Detector as CD
    fs = 4800.0
    x = 0.05 * np.random.default_rng(3).standard_normal(int(3 * fs))
    emitted = []
    scores = QtWidgets.QTreeWidget()
    speed = (np.r_[np.zeros(50), np.full(100, 20.0)], 50.0)        # rest for 1 s, then running
    fake = types.SimpleNamespace(
        source_filename=__file__, settingsWindow=types.SimpleNamespace(loaded_sources={__file__: (x, fs)}),
        progressSignal=types.SimpleNamespace(progress=types.SimpleNamespace(emit=lambda *a: None)),
        EOI=None, scores=scores,
        score_headers={'ID#:': 0, 'Score:': 1, 'Start Time(ms):': 2, 'Stop Time(ms):': 3, 'Duration(ms):': 4,
                       'Behavioral State:': 5, 'Scorer:': 6, 'Settings File:': 7},
        IDs=[], id_abbreviations={'deep learning': 'DL'}, dl_model_path=__file__, dl_threshold=0.5,
        dl_batch_size=8, dl_use_cwt=False, _dl_existing_eois=[[500.0, 560.0], [2000.0, 2060.0]],
        AddItemSignal=types.SimpleNamespace(scoreAdded=types.SimpleNamespace(emit=emitted.append)),
        region_profile=DD.region_presets()['LEC'])
    fake.existingID = lambda src: S.ScoreWindow.existingID(fake, src)
    fake.createID = lambda src: S.ScoreWindow.createID(fake, src)
    fake._psd_band_label = lambda *a, **k: 'Ripple'
    fake._get_speed_signal = lambda: speed
    fake._speed_range = lambda: (0.0, 5.0)
    monkeypatch.setattr(CD, 'dl_classify_segments', lambda d, f, segs, **k: (np.array([0.9, 0.2]),
                                                                              ['positive', 'negative']))
    S.DLDetection(fake)
    assert scores.topLevelItemCount() == 0
    assert [(it.text(0), it.text(1), it.text(5)) for it in emitted] == [('DL1', 'Ripple', 'rest'),
                                                                       ('DL2', 'Artifact', 'active')]


# ------------------------------------------------------------------ 6. settings-file match with list values
def test_settings_record_with_list_values_is_reused(tmp_path):
    fake = types.SimpleNamespace(mainWindow=types.SimpleNamespace(current_set_filename=str(tmp_path / 'rec.set')))
    a = {'threshold': 0.5, 'peak_band_hz': [80.0, 500.0]}
    S._save_generic_settings(fake, 'DL', a)
    first = fake.settings_fname
    S._save_generic_settings(fake, 'DL', dict(a))              # raised TypeError (unhashable list) before
    assert fake.settings_fname == first and first.endswith('rec_DL_settings.txt')
    S._save_generic_settings(fake, 'DL', {'threshold': 0.6, 'peak_band_hz': [80.0, 500.0]})
    assert fake.settings_fname.endswith('rec_DL_settings_2.txt')
    S._save_generic_settings(fake, 'DL', {'threshold': 0.7, 'peak_band_hz': [80.0, 500.0]})
    assert fake.settings_fname.endswith('rec_DL_settings_3.txt')


# ------------------------------------------------------------------ 7. behavioral state and state-time rates
def test_state_rates_divide_by_time_in_state():
    speed = (np.r_[np.zeros(45 * 50), np.full(15 * 50, 10.0)], 50.0)   # 45 s rest + 15 s active (1 min)
    assert S.state_minutes(speed) == (0.75, 0.25)
    rows = dict(S.behavior_rate_rows(['rest'] * 3 + ['active'] * 3, [True] * 6, [False] * 6, [False] * 6, speed))
    assert rows['ripple_rate_rest_per_min'] == pytest.approx(3 / 0.75)      # 4/min (was 3/min: whole recording)
    assert rows['ripple_rate_active_per_min'] == pytest.approx(3 / 0.25)    # 12/min (was 3/min)
    assert 'behavioral_state_note' not in rows
    rows = dict(S.behavior_rate_rows(['unknown'] * 2, [True] * 2, [False] * 2, [], None))
    assert 'unavailable' in rows['behavioral_state_note'] and rows['ripple_rate_rest_per_min'] == ''
    assert rows['unknown_state_events_count'] == 2


def test_loaded_and_exported_scores_get_state_from_speed(win, tmp_path, monkeypatch, boxes):
    speed = np.r_[np.zeros(100), np.full(100, 20.0)]                    # 2 s rest, 2 s running @ 50 Hz
    pos = str(tmp_path / 'rec.pos')
    src = tmp_path / 'rec.egf'
    src.write_bytes(b'x')
    win.settingsWindow.loaded_sources = {pos: [speed, 50.0], str(src): [np.zeros(4 * 4800), 4800.0]}
    win.source_filename = str(src)
    score = tmp_path / 'old.txt'
    score.write_text('\tScore:\tStart Time(ms):\tStop Time(ms):\n0\tRipple\t500\t560\n1\tRipple\t3000\t3050\n')
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getOpenFileName', lambda *a, **k: (str(score), ''))
    win.score_filename.setText(str(score))
    win.loadScores()
    col = win.score_headers['Behavioral State:']
    assert sorted(win.scores.topLevelItem(i).text(col) for i in range(2)) == ['active', 'rest']
    out = tmp_path / 'out'
    out.mkdir()
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getExistingDirectory', lambda *a, **k: str(out))
    win.exportHFOMetrics()
    import csv
    rows = dict(csv.reader(open(out / 'hfo_metrics.csv')))
    assert float(rows['rest_minutes']) == pytest.approx(2 / 60) and float(rows['active_minutes']) == pytest.approx(2 / 60)
    assert float(rows['ripple_rate_rest_per_min']) == pytest.approx(1 / (2 / 60))


# ------------------------------------------------------------------ 8. Add EOIs to Score
def test_add_eoi_keeps_detector_id_settings_row_and_filtered_eois(win, tmp_path, boxes):
    fs = 4800.0
    src = tmp_path / 'rec.egf'
    src.write_bytes(b'x')
    win.source_filename = str(src)
    win.settingsWindow.loaded_sources = {str(src): [np.zeros(int(4 * fs)), fs]}
    _add_eoi(win, 'HIL7', 100.0, 101.0, 'settings_A.txt')     # 1 ms: dropped by the duration filter
    _add_eoi(win, 'HIL8', 500.0, 560.0, 'settings_B.txt')
    win.region_profile = DD.region_presets()['LEC']
    win.region_profile['dl_export'] = dict(win.region_profile['dl_export'], filter_by_duration=True)
    for i in range(win.EOI.topLevelItemCount()):
        win.EOI.topLevelItem(i).setSelected(True)
    win.addEOI()
    assert win.scores.topLevelItemCount() == 1
    item = win.scores.topLevelItem(0)
    assert item.text(win.score_headers['ID#:']) == 'HIL8'                       # was MAN1
    assert item.text(win.score_headers['Settings File:']) == 'settings_B.txt'   # was the first selected row's
    assert [win.EOI.topLevelItem(i).text(0) for i in range(win.EOI.topLevelItemCount())] == ['HIL7']  # kept


def test_add_eoi_new_id_with_same_prefix_when_taken(win, boxes):
    _add_eoi(win, 'STE3', 500.0, 560.0)
    taken = S.TreeWidgetItem()
    taken.setText(0, 'STE3')
    taken.setText(2, '9000')
    taken.setText(3, '9050')
    win.scores.addTopLevelItem(taken)
    win.IDs.append('STE3')
    win.region_profile = {}
    win.EOI.topLevelItem(0).setSelected(True)
    win.addEOI()
    ids = sorted(win.scores.topLevelItem(i).text(0) for i in range(win.scores.topLevelItemCount()))
    assert ids == ['STE1', 'STE3']


# ------------------------------------------------------------------ 9 / 11. worker thread and captured method
def test_detection_runs_in_thread_and_touches_widgets_only_on_main_thread(win, app, tmp_path, monkeypatch):
    main_thread = app.thread()
    calls = []
    orig_add, orig_set = QtWidgets.QTreeWidget.addTopLevelItem, QtWidgets.QLineEdit.setText

    def add(self, item):
        calls.append(QtCore.QThread.currentThread() is main_thread)
        orig_add(self, item)

    def set_text(self, text):
        calls.append(QtCore.QThread.currentThread() is main_thread)
        orig_set(self, text)

    monkeypatch.setattr(QtWidgets.QTreeWidget, 'addTopLevelItem', add)
    monkeypatch.setattr(QtWidgets.QLineEdit, 'setText', set_text)
    src = tmp_path / 'rec.egf'
    src.write_bytes(b'x')
    win.source_filename = str(src)
    win.settingsWindow.loaded_sources = {str(src): (np.zeros(4800), 4800.0)}
    for k, v in dict(epoch=300, sd_num=4, min_duration=10, min_freq=100, max_freq=160, required_peak_number=6,
                     required_peak_sd=3, boundary_fraction=0.3).items():
        setattr(win, k, v)
    win.settings_fname = 'run_settings.txt'
    monkeypatch.setattr(S, 'hilbert_detect_events', lambda *a, **k: np.array([[0.0, 20.0], [200.0, 230.0]]))
    win.eoi_method.setCurrentText('Hilbert')
    S._start_detection(win, 'hilbert_thread', S.HilbertDetection, 'Hilbert')
    win.eoi_method.setCurrentText('MNI')            # user changes the method while it runs
    win.settings_fname = 'other.txt'
    assert _wait(app, lambda: win._active_detection is None and win.EOI.topLevelItemCount() == 2)
    assert calls and all(calls)
    ids = sorted(win.EOI.topLevelItem(i).text(0) for i in range(2))
    assert ids == ['HIL1', 'HIL2'] and win.events_detected.text() == '2'


def test_ids_use_method_captured_at_start(app):
    from test_defaults_consistency import _fake_score
    _, fake = _fake_score(app)
    fake._active_detection = 'Hilbert'
    seen = []
    fake.createID = lambda method: seen.append(method) or f'X{len(seen)}'
    S._process_detection_results(fake, np.array([[0.0, 30.0]]))
    assert seen == ['Hilbert']                         # combo box says 'STE'


# ------------------------------------------------------------------ 10. Source 'None'
def test_source_none_gives_message_not_typeerror(win, boxes, monkeypatch):
    win.source_filename = None
    _add_eoi(win, 'HIL1', 10, 40)
    item = S.TreeWidgetItem()
    item.setText(1, 'Ripple')
    win.scores.addTopLevelItem(item)
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getExistingDirectory', lambda *a, **k: pytest.fail('no dialog'))
    win.exportHFOMetrics()
    win.exportForDLTraining()
    win.exportEOIsForTraining()
    win.exportScoresForTraining()
    h = S.HilbertParametersWindow(win.mainWindow, win)
    h.analyze()
    h.close()
    assert len(boxes) == 5 and all('No data source' in b[2] for b in boxes)


# ------------------------------------------------------------------ 12. detection errors in a message box
def test_detection_error_shows_message_box(win, monkeypatch):
    shown = []
    # (QMessageBox.show() crashes the offscreen platform plugin on Windows; record the call instead)
    monkeypatch.setattr(QtWidgets.QMessageBox, 'show', lambda self: shown.append(self))
    win._on_detection_progress('STE: 30% - Running detection')
    assert not shown
    win._on_detection_progress('STE: Error - Invalid frequency band [80.0, 600.0]')
    assert len(shown) == 1
    box = shown[0]
    assert not box.isModal() and 'Invalid frequency band' in box.text() and 'STE' in box.windowTitle()


def test_dl_without_pytorch_says_so(win, tmp_path, monkeypatch, boxes):
    monkeypatch.setattr(S, 'torch', None)
    d = S.DLParametersWindow(win.mainWindow, win)
    model = tmp_path / 'm.pt'
    model.touch()
    d.model_path_edit.setText(str(model))
    d.analyze()
    assert boxes and boxes[-1][0] == 'critical' and 'PyTorch' in boxes[-1][2]
    d.close()


# ------------------------------------------------------------------ 13. speed cache follows the PPM
def test_speed_trace_recomputed_when_ppm_changes(monkeypatch):
    import core.GraphSettings as GS
    calls = []

    def fake_getpos(path, arena, custom_ppm=None):
        calls.append(custom_ppm)
        t = np.arange(500) / 50.0
        scale = 100.0 / (custom_ppm or 300.0)
        x = (np.arange(500) * 2.0) * scale                    # constant pixel velocity -> speed ~ 1/ppm
        return x.reshape(-1, 1), np.zeros((500, 1)), t.reshape(-1, 1), 50.0

    monkeypatch.setattr(GS, 'getpos', fake_getpos)
    g = types.SimpleNamespace(loaded_sources={}, _speed_cache_params={})
    sp485 = GS.GraphSettingsWindows._load_speed_trace(g, 'r.pos', 'DarkRoom', 485.0)[0].copy()
    GS.GraphSettingsWindows._load_speed_trace(g, 'r.pos', 'DarkRoom', 485.0)
    sp300 = GS.GraphSettingsWindows._load_speed_trace(g, 'r.pos', 'DarkRoom', None)[0]
    assert calls == [485.0, None]                              # cached once, recomputed after the PPM change
    assert np.median(sp300) / np.median(sp485) == pytest.approx(485 / 300, rel=1e-3)


# ------------------------------------------------------------------ 16. MNI auto max / Hilbert band check
def test_mni_blank_max_is_auto(win, tmp_path, monkeypatch):
    _load_source(win, tmp_path)
    m = S.MNIParametersWindow(win.mainWindow, win)
    assert m.max_freq_edit.placeholderText().startswith('Auto')
    m.max_freq_edit.setText('')
    monkeypatch.setattr(S, '_start_detection', lambda *a: None)
    monkeypatch.setattr(S, '_save_generic_settings', lambda *a: None)
    m.analyze()
    assert win.mni_max_freq is None
    seen = {}
    fake = types.SimpleNamespace(
        source_filename=__file__, settingsWindow=types.SimpleNamespace(loaded_sources={__file__: (np.zeros(10), 250.0)}),
        progressSignal=types.SimpleNamespace(progress=types.SimpleNamespace(emit=lambda *a: None)),
        mni_method='published', mni_min_freq=80.0, mni_max_freq=None)
    monkeypatch.setitem(S.MNIDetection.__globals__, 'mni_detect_events',
                        lambda *a, **k: (seen.update(k), (np.empty((0, 2)), {}))[1])
    monkeypatch.setitem(S.MNIDetection.__globals__, '_process_detection_results', lambda *a, **k: None)
    S.MNIDetection(fake)
    assert seen['max_freq'] == 123.75                          # min(500, 0.99 * Nyquist) at 250 Hz


def test_hilbert_explicit_band_above_nyquist_is_rejected(win, tmp_path, monkeypatch, boxes):
    src = tmp_path / 'rec.eeg'
    src.write_bytes(b'x')
    win.source_filename = str(src)
    win.settingsWindow.loaded_sources = {str(src): (np.zeros(2500), 250.0)}
    started = []
    monkeypatch.setattr(S, '_start_detection', lambda *a: started.append(a))
    h = S.HilbertParametersWindow(win.mainWindow, win)
    i, j = h.Hilbert_field_positions['Max Frequency(Hz):']
    h.hilbert_fields[i, j + 1].setText('500')
    h.analyze()
    assert not started and 'Invalid Frequency Band' == boxes[-1][1] and 'Nyquist' in boxes[-1][2]
    h.hilbert_fields[i, j + 1].setText('')                    # blank -> automatic 123.75 Hz
    h.analyze()
    assert started and win.max_freq == 123.75
    with pytest.raises(ValueError, match='Nyquist'):
        S.hilbert_detect_events(np.zeros(2500), 250.0, epoch=10, sd_num=4, min_duration=10, min_freq=80,
                                max_freq=600, required_peak_number=6)


# ------------------------------------------------------------------ 3 (HFO side). PPM hand-over to the Spatial GUI
def test_spatial_handoff_passes_value_or_blank():
    import importlib
    main_mod = importlib.import_module('hfoGUI.main')
    assert main_mod.spatial_ppm_argument(485.1) == '485.1'
    assert main_mod.spatial_ppm_argument(None) == '' and main_mod.spatial_ppm_argument('abc') == ''
