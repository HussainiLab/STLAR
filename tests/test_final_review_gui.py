"""Regression tests for the GUI bugs of the final review (2026-12-22): HFO GUI and Spatial GUI.

The HFO windows are built by the real hfoGUI.main.run() (so the real signal wiring is used) on synthetic Axona
recordings. Position speed is always computed by the real getpos on a synthetic .pos file: a mocked getpos is what
let the room-constant PPM bug through.
"""
import functools
import json
import os
import struct
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'hfoGUI'))

from pyqtgraph.Qt import QtCore, QtWidgets       # noqa: E402
import core.Score as S                            # noqa: E402
import core.GraphSettings as GS                   # noqa: E402
import core.Tint_Matlab as TM                     # noqa: E402
from core.animal_tracking import load_speed       # noqa: E402
import hfoGUI.main as M                           # noqa: E402
from test_spatial_mapper import _import_spatial   # noqa: E402

SP = _import_spatial('main')
HEADER_PPM = 300
_KEEP = []


# ------------------------------------------------------------------ synthetic recording (.egf + .set + .pos)
def write_pos(path, seconds, ppm=HEADER_PPM):
    k = np.arange(int(seconds * 50)) / 50.0
    x = np.round(98 + 90 * np.sin(2 * np.pi * .05 * k)).astype(int)
    y = np.round(107 + 90 * np.sin(2 * np.pi * .0731 * k + .7)).astype(int)
    ppm_line = '' if ppm is None else f'pixels_per_metre {ppm}\r\n'
    head = ('trial_date Wednesday, 31 Aug 2016\r\nmin_x 0\r\nmax_x 768\r\nmin_y 0\r\nmax_y 574\r\n'
            'window_min_x 197\r\nwindow_max_x 399\r\nwindow_min_y 214\r\nwindow_max_y 427\r\n'
            'timebase 50 hz\r\nbytes_per_timestamp 4\r\nsample_rate 50.0 hz\r\n'
            'pos_format t,x1,y1,x2,y2,numpix1,numpix2\r\nbytes_per_coord 2\r\n'
            f'{ppm_line}num_pos_samples {len(k)}\r\ndata_start')
    body = b''.join(struct.pack('>i8h', i, a, b, 1023, 1023, 20, 0, 20, 0) for i, (a, b) in enumerate(zip(x, y)))
    Path(path).write_bytes(head.encode() + body + b'\r\ndata_end\r\n')
    return str(path)


def write_recording(folder, name, seconds=30, first_event=2.0, seed=0, **pos):
    fs = 4800
    t = np.arange(int(fs * seconds)) / fs
    x = 300 * np.random.default_rng(seed).standard_normal(t.size)
    for c in np.arange(first_event, seconds - 1, 3.0):
        x += 6000 * np.exp(-.5 * ((t - c) / .015) ** 2) * np.sin(2 * np.pi * 140 * (t - c))
    base = Path(folder) / name
    head = b'trial_date Wednesday, 31 Aug 2016\r\nsample_rate 4800 hz\r\nbytes_per_sample 2\r\ndata_start'
    base.with_suffix('.egf').write_bytes(head + np.clip(x, -32000, 32000).astype('<i2').tobytes() + b'\r\ndata_end\r\n')
    base.with_suffix('.set').write_text(
        f'duration {seconds}\nADC_fullscale_mv 1500\ngain_ch_16 4000\nEEG_ch_1 17\nsaveEEG_ch_1 1\n')
    write_pos(base.with_suffix('.pos'), seconds, **pos)
    return str(base)


def wait(app, cond, timeout=60.0):
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    return cond()


@pytest.fixture(scope='module')
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def boxes(monkeypatch):
    """Record message boxes instead of showing them (QMessageBox.show() segfaults offscreen on Windows)."""
    seen = []
    for name in ('warning', 'information', 'critical'):
        monkeypatch.setattr(QtWidgets.QMessageBox, name,
                            staticmethod(lambda *a, _n=name, **k: seen.append((_n,) + a[1:3])))
    monkeypatch.setattr(QtWidgets.QMessageBox, 'question', staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Ok))
    monkeypatch.setattr(QtWidgets.QMessageBox, 'show', lambda self: seen.append(('show', self.windowTitle(),
                                                                                self.text())))
    return seen


class Gui:
    """The HFO GUI windows built by run(), plus the few user actions the tests need."""

    def __init__(self, app, boxes):
        self.app, self.boxes = app, boxes

    def set_field(self):
        i, j = next(v for k, v in self.mw.main_window_field_positions.items() if 'Set Filename' in k)
        return self.mw.main_window_fields[i, j + 1]

    def graph_field(self, name):
        i, j = next(v for k, v in self.gs.graph_header_option_positions.items() if name in k)
        return self.gs.graph_header_option_fields[i, j + 1]

    def import_set(self, base):
        self.set_field().setText(base + '.set')
        rows = 2 if os.path.exists(base + '.pos') else 1
        assert wait(self.app, lambda: self.gs.graphs.topLevelItemCount() >= rows and any(
            k.replace('\\', '/') == base.replace('\\', '/') + '.egf' for k in self.gs.loaded_sources), 20)
        wait(self.app, lambda: not self.gs.plotting, 10)

    def row(self, source):
        g = self.gs.graphs
        return next(g.topLevelItem(i) for i in range(g.topLevelItemCount()) if g.topLevelItem(i).text(0) == source)

    def click_row(self, source):
        self.gs.graphs.clearSelection()
        self.row(source).setSelected(True)

    def apply_ppm(self, text):
        """What the user does: click the Speed row, type the PPM, click Update Selected Graph Source."""
        self.click_row('Speed')
        self.graph_field('PPM').setText(text)
        self.gs.update_btn.click()

    def events(self):
        e = self.sw.EOI
        return [[e.topLevelItem(i).text(c) for c in range(5)] for i in range(e.topLevelItemCount())]

    def hilbert(self, wait_done=True):
        self.sw.eoi_method.setCurrentText('Hilbert')
        self.sw.findEOIs()
        self.sw.hilbert_window.analyze()
        if wait_done:
            assert wait(self.app, lambda: self.sw._active_detection is None)

    def handoff(self, monkeypatch):
        """Arguments the Spatial GUI would be started with."""
        import subprocess
        seen = []
        with monkeypatch.context() as m:
            m.setattr(subprocess, 'Popen', lambda cmd, *a, **k: seen.append(cmd))
            self.mw.open_spatial_mapper()
        return seen[0][2:]


@pytest.fixture
def gui(app, boxes, tmp_path, monkeypatch):
    monkeypatch.setenv('STLAR_SETTINGS_DIR', str(tmp_path / 'settings'))
    g = Gui(app, boxes)
    for cls, name in ((M.Window, 'mw'), (M.GraphSettingsWindows, 'gs'), (M.ScoreWindow, 'sw'), (M.TFPlotWindow, 'tf'),
                      (M.ChooseFile, 'cf')):
        def init(self, *a, _orig=cls.__init__, _name=name, **k):
            setattr(g, _name, self)
            _orig(self, *a, **k)
        monkeypatch.setattr(cls, '__init__', init)
    proxy = types.SimpleNamespace(**{k: getattr(QtWidgets, k) for k in dir(QtWidgets) if not k.startswith('__')})
    proxy.QApplication = lambda *a: types.SimpleNamespace(exec=lambda: 0)
    with monkeypatch.context() as m:
        m.setattr(M, 'QtWidgets', proxy)
        with pytest.raises(SystemExit):
            M.run()
    yield g
    for name in ('hilbert', 'ste', 'mni', 'dl', 'consensus'):
        th = getattr(g.sw, name + '_thread')
        th.quit()
        th.wait(5000)
    timer = getattr(g.mw, '_auto_add_timer', None)
    if timer is not None:
        timer.stop()
    for w in (g.cf, g.tf, g.sw, g.gs, g.mw):
        w.hide()
    _KEEP.append(g)          # never garbage-collect Qt windows that still have queued events


# ------------------------------------------------------------------ 1. PPM: typed value, else .pos header
def _gui_trace(pos, arena, ppm):
    fake = types.SimpleNamespace(loaded_sources={}, _speed_cache_params={})
    speed, fs = GS.GraphSettingsWindows._load_speed_trace(fake, pos, arena, ppm)
    return np.asarray(speed).ravel(), fs, fake


@pytest.mark.parametrize('arena', ['DarkRoom', 'BehaviorRoom', 'Room4'])
@pytest.mark.parametrize('typed', [485.0, None])
def test_gui_speed_equals_cli_speed_at_the_same_ppm(tmp_path, arena, typed):
    pos = write_pos(tmp_path / 'r.pos', 60)
    speed, fs, fake = _gui_trace(pos, arena, typed)
    t, cli = load_speed(pos, typed)
    assert len(speed) == len(cli) and fs == 50
    # the CLI trace has one extra 12-sample moving average; with it applied the GUI trace is the same numbers
    smooth = np.convolve(speed, np.ones(12) / 12, mode='same')
    assert np.allclose(smooth, cli, rtol=1e-6, atol=1e-6)
    assert fake.speed_ppm_used == (typed or HEADER_PPM)
    assert ('typed' if typed else 'header') in fake.speed_ppm_source


def test_room_choice_still_sets_the_centre_but_never_the_ppm():
    for arena, (cx, cy) in (('DarkRoom', (346.5, 273.5)), ('BehaviorRoom', (314.75, 390.5)), ('room4', (418, 186))):
        x, y = TM.arena_config(np.array([cx, cx + 485.]), np.array([cy, cy]), arena, conversion=485.,
                               center=np.array([0., 0.]))
        assert np.allclose(x, [0, 100]) and np.allclose(y, 0)
    with pytest.raises(ValueError, match='[Pp]ixels per met'):
        TM.arena_config(np.zeros(2), np.zeros(2), 'DarkRoom')           # used 711.37 silently


@pytest.mark.parametrize('header', [None, 0, ''])
def test_no_header_ppm(tmp_path, header):
    pos = write_pos(tmp_path / 'r.pos', 30, ppm=header)
    with pytest.raises(ValueError, match='PPM'):
        TM.getpos(pos, 'DarkRoom')
    x, *_ = TM.getpos(pos, 'DarkRoom', custom_ppm=485.)
    assert np.ptp(x) == pytest.approx(180 * 100 / 485, rel=0.05)


def test_ppm_in_the_real_window(gui, tmp_path):
    gui.import_set(write_recording(tmp_path, 'S1'))
    header = gui.sw._get_speed_signal()
    assert '300' in gui.gs.ppm_status_label.text() and 'header' in gui.gs.ppm_status_label.text()
    gui.click_row('Speed')
    gui.graph_field('PPM').setText('485')
    assert 'not applied' in gui.gs.ppm_status_label.text()              # typing alone changes nothing yet
    gui.apply_ppm('485')
    typed = gui.sw._get_speed_signal()
    label = gui.gs.ppm_status_label.text()
    assert '485' in label and 'typed' in label and 'not applied' not in label
    assert np.median(header[0]) / np.median(typed[0]) == pytest.approx(485 / 300, rel=0.01)
    assert S.state_minutes(typed)[0] > S.state_minutes(header)[0]       # rest time follows the PPM


def test_invalid_ppm_is_refused_not_ignored(gui, tmp_path):
    gui.import_set(write_recording(tmp_path, 'S1'))
    gui.apply_ppm('485')
    before = gui.sw._get_speed_signal()[0]
    for bad in ('48x', '0', '-5'):
        gui.boxes.clear()
        gui.apply_ppm(bad)
        assert gui.boxes and 'PPM' in gui.boxes[-1][1]
        assert np.array_equal(gui.sw._get_speed_signal()[0], before)


def test_missing_header_ppm_says_so_and_keeps_the_lfp(gui, tmp_path):
    base = write_recording(tmp_path, 'S1', ppm=0)
    gui.import_set(base)
    assert any('PPM' in b[1] for b in gui.boxes) and gui.sw._get_speed_signal() is None and not gui.gs.plotting
    gui.apply_ppm('485')
    assert gui.sw._get_speed_signal() is not None


def test_loading_a_profile_keeps_the_typed_ppm(gui, tmp_path):
    gui.import_set(write_recording(tmp_path, 'S1'))
    gui.apply_ppm('485')
    gui.graph_field('Load Data').setCurrentText('hfo+speed')             # its Speed row has a blank PPM
    gui.gs.changeProfile()
    assert gui.gs.speed_ppm_used == 485


# ------------------------------------------------------------------ 2. import while a detection runs
def _slow_hilbert(monkeypatch):
    started, release = threading.Event(), threading.Event()
    orig = S.hilbert_detect_events

    @functools.wraps(orig)
    def slow(*a, **k):
        started.set()
        release.wait(30)
        return orig(*a, **k)

    monkeypatch.setattr(S, 'hilbert_detect_events', slow)
    return started, release


def test_import_is_blocked_while_a_detection_runs(gui, tmp_path, monkeypatch):
    b1, b2 = write_recording(tmp_path, 'S1'), write_recording(tmp_path, 'S2', first_event=2.7, seed=1)
    gui.import_set(b1)
    started, release = _slow_hilbert(monkeypatch)
    gui.hilbert(wait_done=False)
    try:
        assert wait(gui.app, started.is_set)
        gui.boxes.clear()
        gui.set_field().setText(b2 + '.set')
        assert gui.boxes == [('warning', 'Detection Running',
                              'Hilbert detection is still running. Please wait for it to finish.')]
        assert gui.mw.current_set_filename == b1 + '.set' == gui.set_field().text()
    finally:
        release.set()
    assert wait(gui.app, lambda: gui.sw._active_detection is None)
    n = len(gui.events())
    assert n > 5 and gui.sw.events_detected.text() == str(n)            # S1's own results still arrive
    gui.import_set(b2)                                                   # and importing works again
    assert gui.events() == []


def test_results_of_another_session_are_dropped(gui, tmp_path, monkeypatch):
    """The worker clears the 'running' flag before its queued results are delivered: an import in that gap."""
    b1, b2 = write_recording(tmp_path, 'S1'), write_recording(tmp_path, 'S2', first_event=2.7, seed=1)
    gui.import_set(b1)
    gui.hilbert(wait_done=False)
    end = time.monotonic() + 60
    while gui.sw._active_detection is not None and time.monotonic() < end:
        time.sleep(0.01)                                                 # no event processing: results stay queued
    assert gui.sw._active_detection is None and gui.events() == []
    gui.import_set(b2)
    assert gui.events() == [] and gui.sw.events_detected.text() == '0' and gui.sw.IDs == []
    gui.hilbert()
    ids = [e[0] for e in gui.events()]
    assert len(ids) > 5 and ids[0] == 'HIL1' and len(set(ids)) == len(ids)
    assert abs(float(gui.events()[0][1]) - 2700) < 100                   # S2's first event, not S1's


# ------------------------------------------------------------------ 3. consensus overlap 0 ms
def _bare_window(tmp_path):
    main = QtWidgets.QWidget()
    main.set_lr = lambda *a: None
    main.SETTINGS_DIR = str(tmp_path)
    main.current_set_filename = str(tmp_path / 'rec.set')
    w = S.ScoreWindow(main, types.SimpleNamespace(loaded_sources={}))
    src = tmp_path / 'rec.egf'
    src.write_bytes(b'x')
    w.source_filename = str(src)
    w.settingsWindow.loaded_sources = {str(src): (np.zeros(4800), 4800.0)}
    return w


@pytest.fixture
def win(app, boxes, tmp_path, monkeypatch):
    monkeypatch.setenv('STLAR_SETTINGS_DIR', str(tmp_path / 'user'))
    w = _bare_window(tmp_path)
    yield w
    w.close()
    w.mainWindow.close()


@pytest.mark.parametrize('typed,used', [('0', 0.0), ('5', 5.0)])
def test_consensus_overlap_zero_is_honoured(win, monkeypatch, typed, used):
    import core.Detector as D
    seen = []
    monkeypatch.setattr(D, 'consensus_detect_events', lambda *a, **k: seen.append(k['overlap_threshold_ms']))
    monkeypatch.setattr(S, '_consensus_default_overlap_ms', lambda: 20.0)
    monkeypatch.setattr(S, '_start_detection', lambda score, th, fn, m: fn(score))
    c = S.ConsensusParametersWindow(win.mainWindow, win)
    c.overlap_edit.setText(typed)
    c.analyze()
    assert seen == [used]
    assert float(S.ConsensusParametersWindow(win.mainWindow, win).overlap_edit.text()) == used


# ------------------------------------------------------------------ 4. second session: source and event count
def test_second_import_refreshes_source_and_count(gui, tmp_path):
    b1, b2 = write_recording(tmp_path, 'S1'), write_recording(tmp_path, 'S2', seed=1)
    gui.import_set(b1)
    gui.hilbert()
    assert gui.sw.events_detected.text() == str(len(gui.events())) != '0'
    gui.set_field().setText(b2 + '.set')
    assert Path(gui.sw.source_filename) == Path(b2 + '.egf')             # at once, not after re-picking the source
    assert gui.sw.events_detected.text() == '0'
    gui.import_set(b2)
    assert gui.sw.source.currentText() == '.egf' and Path(gui.sw.source_filename) == Path(b2 + '.egf')


# ------------------------------------------------------------------ 5. relabelling while the list is sorted
def _add_scores(win, n, label='None', state='unknown'):
    for i in range(n):
        it = S.TreeWidgetItem()
        for col, text in enumerate([f'HIL{i + 1}', label, str(100 + 50 * i), str(130 + 50 * i), '30', state, 'Auto',
                                    'N/A']):
            it.setText(col, text)
        win.scores.addTopLevelItem(it)


def test_preset_relabels_every_row_when_sorted_by_score(win):
    fs = 4800.0
    t = np.arange(int(2 * fs)) / fs
    x = np.sin(2 * np.pi * 130 * t)
    x[t > 0.6] = np.sin(2 * np.pi * 350 * t[t > 0.6])                    # Ripple rows, then Fast Ripple rows
    win.settingsWindow.loaded_sources = {win.source_filename: (x, fs)}
    _add_scores(win, 20)                                                 # 'None' sorts before both new labels
    win.scores.setSortingEnabled(True)
    win.scores.sortItems(1, QtCore.Qt.AscendingOrder)
    win._update_score_labels_from_profile(win.region_presets['LEC'])
    labels = {win.scores.topLevelItem(i).text(0): win.scores.topLevelItem(i).text(1) for i in range(20)}
    assert labels == {f'HIL{i + 1}': 'Ripple' if i < 10 else 'Fast Ripple' for i in range(20)}


def test_behaviour_state_is_filled_for_every_row_when_sorted_by_state(win):
    win.settingsWindow.loaded_sources['r.pos'] = [np.r_[np.zeros(30), np.full(100, 20.)], 50.0]
    _add_scores(win, 20)
    win.scores.setSortingEnabled(True)
    win.scores.sortItems(5, QtCore.Qt.DescendingOrder)
    win._refresh_behavior_states()
    assert all(win.scores.topLevelItem(i).text(5) in ('rest', 'active') for i in range(20))


# ------------------------------------------------------------------ 7 / 10. PPM handed to the Spatial GUI
def test_handoff_uses_the_ppm_of_the_speed_trace(gui, tmp_path, monkeypatch):
    gui.import_set(write_recording(tmp_path, 'S1'))
    assert gui.handoff(monkeypatch)[1] == ''                             # header value: the Spatial GUI reads it too
    gui.apply_ppm('485.1185')
    assert gui.row('.egf').text(10 if gui.gs.graphs.headerItem().text(10).startswith('PPM') else 9) == ''
    gui.click_row('.egf')                                                # this row's own PPM is blank
    assert gui.handoff(monkeypatch)[1] == '485.1185'
    assert gui.gs.speed_ppm_used == 485.1185
    gui.click_row('Speed')
    gui.apply_ppm('')                                                    # blank again = header
    assert gui.handoff(monkeypatch)[1] == ''


def test_clicking_the_lfp_row_keeps_the_typed_ppm_for_the_next_session(gui, tmp_path):
    gui.import_set(write_recording(tmp_path, 'S1'))
    gui.apply_ppm('485')
    gui.click_row('.egf')
    gui.import_set(write_recording(tmp_path, 'S2', seed=1))
    assert gui.gs.speed_ppm_used == 485


def test_handoff_keeps_full_precision(app, boxes):
    assert M.spatial_ppm_argument(485.1185) == '485.1185'
    assert M.spatial_ppm_argument(1234567.0) == '1234567' and M.spatial_ppm_argument(485.0) == '485'
    assert M.spatial_ppm_argument(float('nan')) == M.spatial_ppm_argument(float('inf')) == ''
    w = SP.frequencyPlotWindow(None, '485.1185', None)
    assert w.ppm == 485.1185 and w.ppmTextBox.text() == '485.1185' and '485.1185' in w.ppm_status_label.text()
    w.close()


# ------------------------------------------------------------------ 8. validate before clearing the EOI list
WINDOWS = {'STE': S.STEParametersWindow, 'MNI': S.MNIParametersWindow, 'Consensus': S.ConsensusParametersWindow}


def _set_band(w, lo, hi):
    if isinstance(w, S.ConsensusParametersWindow):
        w.ste_min_freq.setText(lo)
        w.ste_max_freq.setText(hi)
    else:
        w.min_freq_edit.setText(lo)
        w.max_freq_edit.setText(hi)


@pytest.mark.parametrize('method', list(WINDOWS))
@pytest.mark.parametrize('case,title', [('no source', 'No Source'), ('not loaded', 'No Source'),
                                        ('2400', 'Invalid Frequency Band'), ('90', 'Invalid Frequency Band'),
                                        ('ok', None)])
def test_list_is_cleared_only_for_a_valid_run(win, boxes, monkeypatch, method, case, title):
    started = []
    monkeypatch.setattr(S, '_start_detection', lambda score, th, fn, m: started.append(m))
    it = S.TreeWidgetItem()
    it.setText(0, 'HIL1')
    win.EOI.addTopLevelItem(it)
    win.IDs.append('HIL1')
    if case == 'no source':
        win.source_filename = None
    elif case == 'not loaded':
        win.settingsWindow.loaded_sources = {}
    w = WINDOWS[method](win.mainWindow, win)
    _set_band(w, '100', case if case.isdigit() else '160')
    w.analyze()
    if title is None:
        assert started == [method] and win.EOI.topLevelItemCount() == 0 and boxes == []
    else:
        assert started == [] and win.EOI.topLevelItemCount() == 1 and win.IDs == ['HIL1']
        assert len(boxes) == 1 and boxes[0][1] == title
    w.close()


def test_negative_consensus_overlap_keeps_the_list(win, boxes, monkeypatch):
    monkeypatch.setattr(S, '_start_detection', lambda *a: pytest.fail('must not start'))
    _add = S.TreeWidgetItem()
    win.EOI.addTopLevelItem(_add)
    c = S.ConsensusParametersWindow(win.mainWindow, win)
    c.overlap_edit.setText('-1')
    c.analyze()
    assert win.EOI.topLevelItemCount() == 1 and boxes[0][1] == 'Invalid Input'
    c.close()


@pytest.mark.parametrize('method', ['Hilbert', 'Deep Learning'])
def test_hilbert_and_dl_scan_keep_the_list_without_data(win, boxes, monkeypatch, tmp_path, method):
    monkeypatch.setattr(S, '_start_detection', lambda *a: pytest.fail('must not start'))
    monkeypatch.setattr(S, 'torch', types.SimpleNamespace())
    win.EOI.addTopLevelItem(S.TreeWidgetItem())
    if method == 'Hilbert':
        win.settingsWindow.loaded_sources = {}
        w = S.HilbertParametersWindow(win.mainWindow, win)
    else:
        win.source_filename = None
        w = S.DLParametersWindow(win.mainWindow, win)
        (tmp_path / 'm.pt').touch()
        w.model_path_edit.setText(str(tmp_path / 'm.pt'))
        w.mode_combo.setCurrentIndex(1)
    w.analyze()
    assert win.EOI.topLevelItemCount() == 1 and boxes[0][1] == 'No Source'
    w.close()


# ------------------------------------------------------------------ 10. Configure Preset reopens as applied
def test_configure_preset_reopens_with_the_applied_values(win, monkeypatch):
    win._on_region_changed('LEC')
    opened = []

    def accept(dialog):
        w = dialog.field_widgets
        opened.append((dialog.detection_band_combo.currentData(), w['threshold_sd'].value(),
                       w['bands_ripple_max'].value()))
        dialog.detection_band_combo.setCurrentIndex(1)
        w['threshold_sd'].setValue(3.5)
        w['bands_ripple_max'].setValue(180)
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(S.RegionPresetDialog, 'exec_', accept)
    win.openRegionPresetDialog()
    win.openRegionPresetDialog()
    win._on_region_changed('MEC')
    win._on_region_changed('LEC')
    win.openRegionPresetDialog()
    assert opened == [('ripple', 4.0, 160.0)] + 2 * [('fast_ripple', 3.5, 180.0)]
    assert win.region_profile['threshold_sd'] == 3.5
    assert S._region_presets()['LEC']['threshold_sd'] == 4.0            # shipped preset untouched


# ------------------------------------------------------------------ 6 / 9. Spatial GUI
@pytest.fixture
def spatial(app, boxes, tmp_path, monkeypatch):
    monkeypatch.setattr(SP.QErrorMessage, 'showMessage', lambda self, m, *a: boxes.append(('error', '', m)))
    w = SP.frequencyPlotWindow()

    def render(click=None):
        w.chunk_powers_data = None
        (click or w.render_button.click)()
        assert wait(app, lambda: w.chunk_powers_data is not None, 120), boxes
        w.worker.wait(5000)

    w.render_and_wait = render
    yield w
    w.close()


def _browse(monkeypatch, w, base):
    monkeypatch.setattr(SP.QFileDialog, 'getOpenFileNames', staticmethod(lambda *a, **k: ([base + '.egf'], '')))
    w.render_and_wait(w.browse_button.click)


def _saved(w, out):
    import openpyxl
    out.mkdir()
    w.saveClicked(out_dir=str(out))
    book = openpyxl.load_workbook(next(out.glob('*_SSM.xlsx')))
    return [r[0] for r in list(book['SSM Data'].values)[1:]], dict(book['Settings'].values), \
        next(out.glob('*_SSM.xlsx')).name


def test_save_uses_the_settings_of_the_rendered_result(spatial, tmp_path, monkeypatch):
    base = write_recording(tmp_path, 'S1', seconds=65)
    w = spatial
    edits = w.findChildren(SP.QLineEdit)
    chunk = next(b for b in edits if b.text() == '30')
    speed = next(b for b in edits if 'range filter' in b.placeholderText())
    w.ppmTextBox.setText('485')
    speed.setText('0,50')
    _browse(monkeypatch, w, base)
    before = _saved(w, tmp_path / 'a')
    assert before[0] == ['0-30', '30-60', '60-65']
    assert before[1]['chunk_size_s'] == 30 and before[1]['speed_filter_cm_s'] == '0.0-50.0'
    chunk.setText('5')
    speed.setText('0,3')
    w.ppmTextBox.setText('600')
    w.files = [None, str(tmp_path / 'other.egf')]                        # e.g. another session just browsed
    assert _saved(w, tmp_path / 'b') == before                           # nothing re-rendered: same export
    w.arena_geometry = None                                              # no geometry record: PPM of the render
    assert _saved(w, tmp_path / 'c')[1]['ppm'] == 485
    w.sliderChanged(1)
    assert '(30-60s)' in w.timeInterval_Label.text()


def test_eoi_file_is_not_applied_to_another_session(spatial, tmp_path, monkeypatch, boxes):
    w = spatial
    b1, b2 = write_recording(tmp_path, 'S1', seconds=40), write_recording(tmp_path, 'S2', seconds=40, seed=1)
    eoi = tmp_path / 'S1_eois.csv'
    eoi.write_text('Start(s),Stop(s)\n2,2.1\n5,5.1\n')
    _browse(monkeypatch, w, b1)
    monkeypatch.setattr(SP.QFileDialog, 'getOpenFileName', staticmethod(lambda *a, **k: (str(eoi), '')))
    w.load_eoi_btn.click()
    assert sum(map(len, w.eoi_segments.values())) == 2
    boxes.clear()
    _browse(monkeypatch, w, b1)                                          # same session again: kept
    assert sum(map(len, w.eoi_segments.values())) == 2 and boxes == []
    _browse(monkeypatch, w, b2)
    assert not w.eoi_segments and w.eoi_file_arg is None
    assert len(boxes) == 1 and 'S1_eois.csv' in boxes[0][2]


def test_handed_over_eois_belong_to_the_handed_over_session(app, boxes, tmp_path, monkeypatch):
    b1, b2 = write_recording(tmp_path, 'S1', seconds=10), write_recording(tmp_path, 'S2', seconds=10)
    eoi = tmp_path / 'e.csv'
    eoi.write_text('Start(s),Stop(s)\n2,2.1\n')
    w = SP.frequencyPlotWindow(b1 + '.egf', '485', str(eoi))
    for base, kept in ((b1, True), (b2, False)):
        monkeypatch.setattr(SP.QFileDialog, 'getOpenFileNames', staticmethod(lambda *a, **k: ([base + '.egf'], '')))
        assert w.openFileNamesDialog()
        assert (w.eoi_file_arg == str(eoi)) == kept
    w.close()
