"""Regression tests for the GUI changes of version 1.0 (found by driving both GUIs on real recordings, 2026-12-24)."""
import csv
import os
import subprocess
import sys
import time
import tomllib
import types
from pathlib import Path

import numpy as np
import pytest

from test_final_review_gui import (ROOT, M, S, SP, QtCore, QtWidgets, app, boxes, gui, wait,  # noqa: F401
                                   write_recording)


def field(g, name):
    i, j = next(v for k, v in g.mw.graph_parameter_field_positions.items() if name in k)
    return g.mw.graph_parameter_fields[i, j + 1]


def shown(g):
    return tuple(g.mw.Graph_axis.vb.viewRange()[0])


def answer(monkeypatch, *replies):
    """Answers for QMessageBox.question, in order; returns the texts asked."""
    asked, replies = [], list(replies)

    def question(parent, title, text, *a, **k):
        asked.append(text)
        return replies.pop(0)
    monkeypatch.setattr(QtWidgets.QMessageBox, 'question', staticmethod(question))
    return asked


YES, NO = QtWidgets.QMessageBox.Yes, QtWidgets.QMessageBox.No


# ------------------------------------------------------------------ version, importing
def test_one_version_number():
    import stlar
    from hfoGUI.core.version import version
    pyproject = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    assert version == stlar.version == M.version == pyproject['project']['version'] == '1.2.0.dev0'
    assert f'version: "{version}"' in (ROOT / 'CITATION.cff').read_text(encoding='utf-8')


def test_old_intan_converter_is_gone(gui):
    """Replaced by hfoGUI/core/importer.py (Import Other Format)."""
    assert not any('Intan' in b.text() for b in gui.mw.findChildren(QtWidgets.QPushButton))
    assert not list((ROOT / 'hfoGUI').rglob('*ntan*.py'))
    gui.mw.import_other_btn.click()
    assert gui.mw.import_window.isVisible()
    gui.mw.import_window.back_btn.click()


# ------------------------------------------------------------------ main window: scrolling, labels, import
def test_signal_plot_fills_the_window(gui):
    """The plot was 69 pixels tall, with empty space between the rows of buttons."""
    window, plot = gui.mw, gui.mw.graphics_window
    for width, height in ((960, 720), (1147, 680), (1800, 1000)):
        window.show()
        window.resize(width, height)
        QtWidgets.QApplication.processEvents()
        assert plot.height() > .6 * height
        assert window.graph_settings_btn.y() > plot.geometry().bottom()


def test_scrollbar_covers_the_whole_recording(gui, tmp_path):
    gui.import_set(write_recording(tmp_path, 'S1', seconds=60))
    bar = gui.mw.scrollbar
    assert bar.maximum() / gui.mw.SourceFs == pytest.approx(59.5, abs=.01)
    bar.triggerAction(QtWidgets.QAbstractSlider.SliderToMaximum)
    assert shown(gui) == pytest.approx((59.5, 60), abs=.01)
    gui.mw.current_time_object.setText('30000')
    bar.triggerAction(QtWidgets.QAbstractSlider.SliderSingleStepAdd)
    assert 30 < shown(gui)[0] < 30.5                       # jumped back to ~0.6 s


def test_times_have_at_most_4_decimals(gui, tmp_path):
    assert [M.ms_text(v) for v in (790.2083333333334, 500, 0.0, 1200000, .1)] == ['790.2083', '500', '0', '1200000', '0.1']
    gui.import_set(write_recording(tmp_path, 'S1', seconds=60))
    bar, steps = gui.mw.scrollbar, 0
    while steps < 200:                                     # the rounded time must not move the bar off its sample
        bar.triggerAction(QtWidgets.QAbstractSlider.SliderSingleStepAdd)
        steps += 1
        assert bar.value() == bar.sliderPosition() == steps * bar.singleStep()
        assert len(gui.mw.current_time_object.text().partition('.')[2]) <= 4
    gui.mw.show_event(790.2083333333334, 852.2916666666667)
    assert (field(gui, 'Start Time').text(), field(gui, 'Stop Time').text()) == ('790.2083', '852.2917')
    assert gui.mw.start_line.value() == pytest.approx(.7902083333333334, abs=1e-12)      # the mark stays exact


def test_trace_labels_stay_in_view(gui, tmp_path):
    gui.import_set(write_recording(tmp_path, 'S1', seconds=60))
    assert [i.toPlainText() for i, _ in gui.mw.trace_labels] == ['4-12', 'Speed']
    for start in (0, 20000, 59000, 3000):
        gui.mw.current_time_object.setText(str(start))
        x0, x1 = shown(gui)
        assert x0 == pytest.approx(start / 1000)
        for item, y in gui.mw.trace_labels:
            assert x0 < item.pos().x() < x0 + .05 * (x1 - x0) and item.pos().y() == y
            assert item.scene() is not None
    gui.gs.Plot()
    assert len(gui.mw.trace_labels) == 2                   # not doubled by a re-plot


def test_repeated_imports_without_a_polling_thread(gui, tmp_path):
    a, b = write_recording(tmp_path, 'S1', seconds=20), write_recording(tmp_path, 'S2', seconds=30)
    for base, seconds in ((a, 20), (b, 30)) * 3:
        gui.import_set(base)
        assert gui.mw.source_duration == pytest.approx(seconds) and shown(gui)[0] == 0
    assert not hasattr(gui.mw, 'scrollbar_thread')


def test_import_after_typing_a_ppm_draws_the_traces(gui, tmp_path):
    """Selecting the Speed row left 'N/A' as filter order for the next session's .egf row: empty graph, no message."""
    gui.import_set(write_recording(tmp_path, 'S1'))
    gui.apply_ppm('485')
    gui.import_set(write_recording(tmp_path, 'S2', seconds=20))
    assert gui.mw.GraphLoaded and not gui.gs.plotting and len(gui.mw.trace_labels) == 2


def test_failed_plot_is_reported(gui, tmp_path):
    gui.import_set(write_recording(tmp_path, 'S1'))
    gui.click_row('.egf')
    gui.graph_field('Gain').setText('abc')
    gui.gs.update_btn.click()
    assert gui.boxes[-1][1] == 'Plot Failed' and not gui.gs.plotting and not gui.gs.progdialog.isVisible()


# ------------------------------------------------------------------ window size, start / stop time
def test_long_window_is_shown_only_after_a_warning(gui, tmp_path, monkeypatch):
    gui.import_set(write_recording(tmp_path, 'S1', seconds=60))
    size = field(gui, 'Window Size')
    asked = answer(monkeypatch, NO, YES)
    size.setText('10000')                                  # exactly 10 s: no question
    size.editingFinished.emit()
    assert asked == [] and shown(gui) == pytest.approx((0, 10))
    size.setText('20000')
    assert shown(gui) == pytest.approx((0, 10)) and gui.mw.windowsize == 10000     # nothing before the answer
    gui.gs.Plot()
    assert gui.mw.windowsize == 10000
    size.editingFinished.emit()                            # Enter -> No
    assert len(asked) == 1 and 'memory' in asked[0] and size.text() == '10000' and shown(gui)[1] == pytest.approx(10)
    size.setText('20000')
    size.editingFinished.emit()                            # Yes
    assert shown(gui) == pytest.approx((0, 20))
    size.editingFinished.emit()                            # not asked again for the same value
    assert len(asked) == 2


def test_blank_window_size_keeps_the_last_one(gui, tmp_path):
    gui.import_set(write_recording(tmp_path, 'S1'))
    field(gui, 'Window Size').setText('')
    gui.mw.show_event(10000, 10100)                        # raised TypeError
    assert shown(gui) == pytest.approx((9.8, 10.3))


def test_selecting_an_event_marks_it_and_never_changes_the_window(gui, tmp_path):
    gui.import_set(write_recording(tmp_path, 'S1'))
    gui.hilbert()
    item = gui.sw.EOI.topLevelItem(2)
    item.setSelected(True)
    start, stop = float(item.text(1)), float(item.text(2))
    assert field(gui, 'Start Time').text() == M.ms_text(start) and field(gui, 'Stop Time').text() == M.ms_text(stop)
    x0, x1 = shown(gui)
    assert x1 - x0 == pytest.approx(.5) and (x0 + x1) / 2 == pytest.approx((start + stop) / 2000, abs=.001)
    assert gui.mw.start_line.value() == pytest.approx(start / 1000)
    assert gui.mw.stop_line.value() == pytest.approx(stop / 1000)
    assert field(gui, 'Stop Time').isReadOnly()
    gui.mw.startTimeEdited('5000')                         # typed by the user: go there, forget the event's end
    assert shown(gui) == pytest.approx((5, 5.5)) and field(gui, 'Stop Time').text() == ''
    gui.import_set(write_recording(tmp_path, 'S2'))
    assert field(gui, 'Start Time').text() == '' == field(gui, 'Stop Time').text()


def drag(g, *times):
    """Drag over the signal with the left button through `times` (s)."""
    for n, t in enumerate(times):
        pos = g.mw.vb.mapFromView(QtCore.QPointF(t, 0))
        g.mw.vb.mouseDragEvent(types.SimpleNamespace(
            button=lambda: QtCore.Qt.LeftButton, accept=lambda: None, ignore=lambda: None, pos=lambda: pos,
            isStart=lambda: n == 0, isFinish=lambda: n == len(times) - 1))
        yield field(g, 'Start Time').text(), field(g, 'Stop Time').text()


@pytest.mark.parametrize('times', [(.1, .2, .3), (.3, .2, .1)], ids=['left to right', 'right to left'])
def test_hand_scoring_by_dragging(gui, tmp_path, times):
    gui.import_set(write_recording(tmp_path, 'S1'))
    shows = [tuple(float(v) if v else None for v in texts) for texts in drag(gui, *times)]
    assert shows[1] == pytest.approx(sorted((1000 * times[0], 200)), abs=.001)          # while dragging
    assert shows[2] == pytest.approx((100, 300), abs=.001)
    gui.sw.addScore()
    item, col = gui.sw.scores.topLevelItem(0), gui.sw.score_headers
    values = [float(item.text(col[name])) for name in ('Start Time(ms):', 'Stop Time(ms):', 'Duration(ms):')]
    assert values == pytest.approx([100, 300, 200], abs=.001)     # right to left: 300, 100 and no duration
    assert not field(gui, 'Stop Time').styleSheet()               # was grey, which looked disabled


def test_lists_show_4_decimals_but_keep_the_full_times(gui, tmp_path):
    gui.import_set(write_recording(tmp_path, 'S1'))
    gui.hilbert()
    gui.sw.EOI.topLevelItem(2).setSelected(True)
    gui.sw.add_eoi_btn.click()
    assert wait(gui.app, lambda: gui.sw.scores.topLevelItemCount() == 1)
    for tree, headers in ((gui.sw.EOI, gui.sw.EOI_headers), (gui.sw.scores, gui.sw.score_headers)):
        full = []
        for name in ('Start Time(ms):', 'Stop Time(ms):', 'Duration(ms):'):
            for row in range(tree.topLevelItemCount()):
                text = tree.topLevelItem(row).text(headers[name])
                drawn = tree.itemDelegateForColumn(headers[name]).displayText(text, QtCore.QLocale())
                assert len(drawn.partition('.')[2]) <= 4 and float(drawn) == pytest.approx(float(text), abs=5.1e-5)
                full.append(text)
        assert any(len(text.partition('.')[2]) > 4 for text in full)
    assert gui.sw.EOI.itemDelegateForColumn(1).displayText('unknown', QtCore.QLocale()) == 'unknown'


# ------------------------------------------------------------------ time-frequency window
def raw(g):
    curves = g.tf.RawGraphAxis.listDataItems()
    return curves[0].getData() if curves else None


def test_replot_without_a_click_uses_the_window_shown(gui, tmp_path):
    gui.import_set(write_recording(tmp_path, 'S1'))
    gui.mw.current_time_object.setText('12000')
    assert gui.gs.selected_time is None
    gui.tf.replot_btn.click()
    x, first = raw(gui)
    assert x.mean() == pytest.approx(12.25, abs=.001)
    for _ in range(3):
        gui.tf.replot_btn.click()
    assert np.array_equal(raw(gui)[1], first)              # the notch filter was applied again on every click
    gui.mw.show_event(20000, 20100)
    gui.tf.replot_btn.click()
    assert raw(gui)[0].mean() == pytest.approx(20.05, abs=.001)
    gui.mw.current_time_object.setText('3000')             # scrolled away from the event
    gui.tf.replot_btn.click()
    assert raw(gui)[0].mean() == pytest.approx(3.25, abs=.001)


@pytest.mark.parametrize('start', [0, 29500])
def test_replot_at_the_ends_of_the_recording(gui, tmp_path, start):
    gui.import_set(write_recording(tmp_path, 'S1'))
    gui.mw.current_time_object.setText(str(start))
    gui.gs.selected_time = start / 1000 + (.01 if start == 0 else .49)
    gui.tf.replot_btn.click()
    assert len(raw(gui)[0]) == pytest.approx(1201, abs=1)


def test_replot_without_data_says_so(gui):
    gui.tf.replot_btn.click()
    assert gui.boxes[-1][1] == 'Nothing to Plot'


def test_long_stockwell_window_warns(gui, tmp_path, monkeypatch):
    gui.import_set(write_recording(tmp_path, 'S1'))
    asked = answer(monkeypatch, NO)
    gui.tf.stockwell_window_size.setText('11000')
    gui.tf.replot_btn.click()
    assert len(asked) == 1 and 'GB' in asked[0] and raw(gui) is None and gui.tf.stockwell_window_size.text() == '250'


@pytest.mark.parametrize('window', ['main', 'time-frequency'])
def test_save_figure(gui, tmp_path, monkeypatch, window):
    """Right-click > Save Figure wrote nothing for the main window (it looked for a class pyqtgraph has renamed)."""
    gui.import_set(write_recording(tmp_path, 'S1'))
    gui.tf.replot_btn.click()
    out = tmp_path / 'figure.png'
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(out), '')))
    (gui.mw.Graph_axis if window == 'main' else gui.tf.RawGraphAxis.getPlotItem()).vb.export()
    from PyQt5.QtGui import QImage
    image = QImage(str(out))
    assert not image.isNull() and image.width() > 100


# ------------------------------------------------------------------ Score window
def test_update_eoi_region_updates_the_duration(gui, tmp_path):
    gui.import_set(write_recording(tmp_path, 'S1'))
    gui.hilbert()
    gui.sw.EOI.topLevelItem(1).setSelected(True)
    gui.mw.lr.setRegion([20.0, 20.1])
    gui.sw.updateEOIRegion()
    row = next(e for e in gui.events() if e[1] == '20000')
    assert row[2] == '20100' and float(row[3]) == pytest.approx(100)


def test_cooccurrence_by_state_does_not_depend_on_the_order():
    events = [(1000, 1050, 'ripple', 'rest'), (1010, 1040, 'fast ripple', 'rest'), (2000, 2040, 'ripple', 'active'),
              (3000, 3040, 'fast ripple', 'active'), (4000, 4050, 'ripple', 'active'),
              (4020, 4050, 'fast ripple', 'active'), (5000, 5030, 'ripple', 'rest')]
    fake = types.SimpleNamespace(_speed_range=lambda: (0., 5.))
    rng = np.random.default_rng(0)
    for _ in range(20):
        ev = [events[i] for i in rng.permutation(len(events))]
        rows = dict(S.ScoreWindow._hfo_summary_rows(fake, [e[:2] for e in ev], [e[2] for e in ev], [e[3] for e in ev],
                                                    1.0, 4800, (np.zeros(3000), 50), 'total'))
        assert (rows['ripple_fast_ripple_cooccurrence_count'], rows['cooccurrence_rest_count'],
                rows['cooccurrence_active_count']) == (2, 1, 1)


@pytest.mark.parametrize('content', ['', 'a,b\n1,2\n', '\tStart Time(ms):\tStop Time(ms):\n0\tx\t5\n'])
@pytest.mark.parametrize('load', ['loadScores', 'loadAutomaticEOIs'])
def test_wrong_file_is_refused_and_the_list_kept(gui, tmp_path, monkeypatch, content, load):
    gui.import_set(write_recording(tmp_path, 'S1'))
    gui.hilbert()
    before = gui.events()
    (tmp_path / 'bad.txt').write_text(content)
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getOpenFileName',
                        staticmethod(lambda *a, **k: (str(tmp_path / 'bad.txt'), '')))
    getattr(gui.sw, load)()
    assert gui.boxes[-1][1] == 'Cannot Load File' and gui.events() == before


def test_messages_instead_of_console_errors(gui, tmp_path):
    gui.sw.addScore()
    assert gui.boxes[-1][1] == 'No Selection'
    gui.sw.openSettings([], 'score')
    assert gui.boxes[-1][1] == 'No Settings File'
    gui.import_set(write_recording(tmp_path, 'S1'))
    gui.sw.eoi_method.setCurrentIndex(gui.sw.eoi_method.findText('Hilbert'))
    gui.sw.findEOIs()
    w = gui.sw.hilbert_window
    i, j = w.Hilbert_field_positions['Epoch(s):']
    w.hilbert_fields[i, j + 1].setText('0')
    w.analyze()
    assert 'greater than 0' in gui.boxes[-1][2] and gui.sw._active_detection is None
    w.close()


def test_cancelled_profile_is_not_saved(gui, tmp_path, monkeypatch):
    gui.import_set(write_recording(tmp_path, 'S1'))
    before = Path(gui.gs.profile_filename).read_text()
    for name in (None, '  '):
        monkeypatch.setattr(sys.modules[type(gui.gs).__module__].ProfileNameDialog, 'returnFilename',
                            staticmethod(lambda *a: name))
        gui.gs.saveProfile()
    assert Path(gui.gs.profile_filename).read_text() == before


# ------------------------------------------------------------------ training workflow
def _export(g, folder, monkeypatch, subject):
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getExistingDirectory', staticmethod(lambda *a, **k: str(folder)))
    monkeypatch.setattr(QtWidgets.QInputDialog, 'getText', staticmethod(lambda *a, **k: (subject, True)))
    folder.mkdir()
    g.sw.exportForDLTraining()
    return folder / 'manifest.csv'


def test_exported_manifests_can_be_split(gui, tmp_path, monkeypatch):
    gui.import_set(write_recording(tmp_path, 'S1'))
    gui.hilbert()
    gui.sw.EOI_score.setCurrentIndex(gui.sw.EOI_score.findText('Ripple'))
    gui.sw.EOI.selectAll()
    gui.sw.addEOI()
    assert gui.sw._default_subject() == tmp_path.name
    m1 = _export(gui, tmp_path / 'e1', monkeypatch, 'A10')
    m2 = _export(gui, tmp_path / 'e2', monkeypatch, 'A8')
    with open(m1) as f:
        assert {r['subject_id'] for r in csv.DictReader(f)} == {'A10'}
    gui.sw.output_dir_edit.setText(str(tmp_path / 'split'))
    gui.sw.manifest_list.addItem(str(m1))
    out = sys.stdout
    gui.sw.convertManifests()                              # one subject: explained, not split silently
    assert gui.boxes[-1][0] == 'critical' and 'one subject' in gui.boxes[-1][2] and sys.stdout is out
    gui.sw.event_split_check.setChecked(True)
    gui.sw.convertManifests()
    assert gui.boxes[-1][1] == 'Split Complete' and sys.stdout is out
    gui.sw.event_split_check.setChecked(False)
    old = m2.read_text().replace('subject_id', 'x')        # a manifest exported before 1.0: the ID is asked
    m2.write_text(old)
    gui.sw.manifest_list.addItem(str(m2))
    monkeypatch.setattr(QtWidgets.QInputDialog, 'getText', staticmethod(lambda *a, **k: ('A8', True)))
    gui.sw.convertManifests()
    assert gui.boxes[-1][1] == 'Split Complete'


def test_training_can_be_stopped_and_started_again(gui, tmp_path, monkeypatch):
    pytest.importorskip('torch')
    rng = np.random.default_rng(0)
    rows = ['segment_path,label']
    for n in range(8):
        np.save(tmp_path / f'{n}.npy', rng.standard_normal(480).astype(np.float32))
        rows.append(f"{tmp_path / f'{n}.npy'},{n % 2}")
    (tmp_path / 'm.csv').write_text('\n'.join(rows))
    sw = gui.sw
    sw.train_manifest_edit.setText(str(tmp_path / 'm.csv'))
    sw.val_manifest_edit.setText(str(tmp_path / 'm.csv'))
    sw.train_out_dir_edit.setText(str(tmp_path / 'out'))
    sw.epochs_spin.setValue(1000)
    sw.lr_spin.setValue(1e-6)
    sw.stopTraining()                                      # nothing runs: nothing asked
    log = sw.train_log.toPlainText
    for stop in (sw.stop_training_shortcut.activated.emit, sw.train_btn.click):
        sw.train_btn.click()
        assert wait(gui.app, lambda: 'NEW BEST' in log(), 120), log()
        assert sw.train_btn.text() == 'Stop Training (Esc)' and sw.stop_training_shortcut.isEnabled()
        sw.initialize_attributes()                         # an import meanwhile
        asked = answer(monkeypatch, NO, YES)
        stop()
        assert sw._training_runs()
        stop()
        assert wait(gui.app, lambda: 'Training stopped' in log(), 20) and len(asked) == 2
        assert 'best.pt' in log().split('Training stopped')[1] and (tmp_path / 'out' / 'best.pt').exists()
        assert sw.train_btn.text() == 'Start Training' and not sw.stop_training_shortcut.isEnabled()
    assert not [b for b in gui.boxes if b[0] == 'critical']   # stopping is not a failure


@pytest.mark.parametrize('package', ['hfoGUI', 'stlar'])
@pytest.mark.parametrize('module', ['train', 'export'])
def test_training_modules_start(package, module):
    pytest.importorskip('torch')
    r = subprocess.run([sys.executable, '-m', f'{package}.dl_training.{module}', '--help'], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ------------------------------------------------------------------ Spatial GUI
@pytest.fixture
def spatial(app, boxes):
    w = SP.frequencyPlotWindow()
    w.speed_lowerbound, w.speed_upperbound = 0, 100        # what a blank field means (runSession)
    w.show()
    app.processEvents()
    yield w
    assert wait(app, lambda: getattr(w, 'worker', None) is None or not w.worker.isRunning())
    w.hide()


def render(app, w, base):
    w.files = [base + '.pos', base + '.egf']
    before = w.rendered
    w._start_render()
    assert wait(app, lambda: w.rendered is not before, 120)


def fill_result(w, monkeypatch, speeds):
    """Speed of the animal in each 1-s frame block, so that a filter can empty a whole chunk."""
    import initialize_fMap as FM
    monkeypatch.setattr(FM, 'speed2D', lambda x, y, t: np.interp(np.asarray(t).ravel(), *speeds))


def test_chunk_without_data_says_why(app, spatial, tmp_path, monkeypatch):
    # 10 cm/s, but never for a full second in 9-20 s, and not at all in 20-31 s
    t = np.arange(0, 60, .02)
    v = np.where(t < 9, 10, np.where(t < 20, np.where(t % 1 < .5, 10, 0), np.where(t < 31, 0, 10)))
    fill_result(spatial, monkeypatch, (t, v))
    spatial.ppm, spatial.chunk_size, spatial.arena = 485., 10, 'circle'
    spatial.speed_lowerbound, spatial.speed_upperbound = 5, 100
    render(app, spatial, write_recording(tmp_path, 'S1', seconds=60))
    texts, maps = [], []
    for button in [None] + [spatial.next_chunk_btn] * 2:
        if button:
            button.click()
        texts.append(spatial.power_Label.toPlainText())
        maps.append(spatial.imageMapper.pixmap().toImage())
    assert spatial.slider.value() == 2
    assert 'Theta' in texts[0] and '5-100 cm/s for only 5 s' in texts[1] and 'no tracking in this chunk' in texts[2]
    assert all('Theta' in text for text in texts)           # the bands can be chosen all the same
    middle = maps[0].width() // 2
    assert maps[0].pixelColor(middle, middle).name() != SP.UNVISITED_COLOR == maps[1].pixelColor(middle, middle).name()
    spatial.full_duration_btn.click()                      # was 'No data available' as soon as one chunk had none
    assert 'Theta' in spatial.power_Label.toPlainText() and not spatial.next_chunk_btn.isEnabled()
    studio = SP.BinnedAnalysisWindow(spatial, spatial.binned_data, spatial.files, str(tmp_path), {}, spatial.tracking_data)
    for chunk, reason in ((1, 'only 5 s'), (2, 'no tracking'), (3, '')):
        studio.current_chunk = chunk
        studio.renderChunkViews()
        assert reason in studio.no_data_label.text() and bool(studio.no_data_label.text()) == bool(reason)
    studio.render_timer.stop()


@pytest.mark.parametrize('arena', ['circle', 'square'])
def test_frequency_map_has_the_shape_of_the_arena(app, spatial, tmp_path, arena):
    spatial.ppm, spatial.arena = 485., arena
    render(app, spatial, write_recording(tmp_path, 'S1', seconds=60))
    assert 'Delta' in spatial.frequencyViewer_Label.text()
    for full in (False, True):
        spatial.full_duration_btn.setChecked(full)
        spatial.toggleFullDuration()
        image = spatial.imageMapper.pixmap().toImage()
        w, h = image.width(), image.height()
        corners = [image.pixelColor(x, y).alpha() for x in (0, w - 1) for y in (0, h - 1)]
        assert corners == [0 if arena == 'circle' else 255] * 4
        assert [image.pixelColor(x, y).alpha() for x, y in ((w // 2, h // 2), (w // 2, 2), (2, h // 2))] == [255] * 3


def test_round_map_holds_the_path():
    from initialize_fMap import round_map_extent
    angle = np.linspace(0, 2 * np.pi, 720)
    x, y = 25 * np.cos(angle), 25 * np.sin(angle)
    assert round_map_extent((-25, 25, -25, 25), x, y) == pytest.approx((-25, 25, -25, 25), abs=.01)
    x, y = np.append(x, np.full(50, 20)), np.append(y, np.full(50, 20))      # beyond the circle, inside its box
    assert round_map_extent((-25, 25, -25, 25), x, y)[1] == pytest.approx(np.hypot(20, 20), abs=.01)


def test_full_duration_map_shows_power_not_visits(app, spatial, tmp_path):
    """Two halves with power 1 and 3, the second one visited in one chunk of six only."""
    from initialize_fMap import full_duration_map
    t = np.arange(0, 60, .02)
    right = t >= 50
    x = np.where(right, 30, 10) + 8 * np.sin(t * 7)
    y = 20 * np.sin(t * 1.3)
    seg_t = np.arange(.5, 59.6, .5)
    full = full_duration_map('Theta', x, y, t, seg_t, {'Theta': np.where(seg_t >= 50, 3., 1.)},
                             np.ones(len(seg_t), bool), (0, 40, -20, 20))
    power = full['power']
    assert np.nanmedian(power[:, 10:40]) == pytest.approx(1, abs=.05)
    assert np.nanmedian(power[:, 60:90]) == pytest.approx(3, abs=.05) and full['red'] == pytest.approx(3, abs=.05)
    none = full_duration_map('Theta', x, y, t, seg_t, {'Theta': seg_t}, np.zeros(len(seg_t), bool), (0, 40, -20, 20))
    assert np.isnan(none['power']).all()
    spatial.full_maps = {'Delta': none}                    # nothing passed the speed filter: all grey, no error
    image = spatial._full_map_pixmap().toImage()
    assert image.pixelColor(50, 50).name() == SP.UNVISITED_COLOR
    spatial.full_maps = {'Delta': full}
    for name in ('full.png', 'none.png'):
        spatial._save_full_map(str(tmp_path / name))
        spatial.full_maps = {'Delta': none}
        assert (tmp_path / name).stat().st_size > 10000
    spatial.full_maps = {'Delta': full}
    spatial._updateMapLabel(True)
    assert 'dark red 3 µV² or more' in spatial.frequencyViewer_Label.text()


def test_graph_mode(app, spatial, tmp_path):
    spatial.ppm, spatial.chunk_size = 485., 25              # chunks of 25, 25 and 10 s
    render(app, spatial, write_recording(tmp_path, 'S1', seconds=60))
    spatial.graph_mode_button.click()
    axes = spatial.graph_canvas.axes
    for full in (False, True, False):                      # full duration raised with a shorter last chunk
        spatial.full_duration_btn.setChecked(full)
        spatial.toggleFullDuration()
        spatial.graph_canvas.draw()
        size = spatial.graph_canvas.figure.bbox
        for label in (axes.xaxis.label, axes.yaxis.label):  # were cut off
            box = label.get_window_extent()
            assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= size.x1 and box.y1 <= size.y1
        assert len(axes.lines) == 1
    first = spatial.imageMapper.pixmap().toImage()
    spatial.next_chunk_btn.click()
    spatial.graph_mode_button.click()                      # back to the map: of the chunk shown now
    assert spatial.imageMapper.pixmap().toImage() == spatial.images[1].toImage() != first


def test_click_on_a_band_shows_its_map(app, spatial, tmp_path, monkeypatch):
    from PyQt5 import QtTest
    monkeypatch.setattr(QtWidgets.QMessageBox, 'information', staticmethod(lambda *a, **k: None))
    spatial.ppm, spatial.chunk_size = 485., 30
    render(app, spatial, write_recording(tmp_path, 'S1', seconds=60))
    panel = spatial.power_Label
    app.processEvents()

    def click(band, x=60):
        bar = panel.verticalScrollBar()                    # without system fonts the rows are taller than the panel
        for top in range(0, bar.maximum() + 1, 50):
            bar.setValue(top)
            y = next((y for y in range(0, panel.viewport().height(), 2)
                      if panel.anchorAt(QtCore.QPoint(x, y)) == band), None)
            if y is not None:
                break
        assert y is not None, band + ' is not in the power panel'
        QtTest.QTest.mouseClick(panel.viewport(), QtCore.Qt.LeftButton, pos=QtCore.QPoint(x, y))

    def drawn():
        return spatial.imageMapper.pixmap().toImage()
    for band in ('Ripple', 'Fast Ripple', 'Low Gamma', 'Delta', 'Theta'):
        click(band)
        assert spatial.frequencyBand == band and band in spatial.frequencyViewer_Label.text()
        assert drawn() == spatial.freq_dict[band][0].toImage()
        assert [line for line in panel.toPlainText().splitlines() if '►' in line] and panel.toPlainText().count('►') == 1
    spatial.next_chunk_btn.click()                         # the choice stays: next chunk, full duration, next session
    assert drawn() == spatial.freq_dict['Theta'][1].toImage()
    spatial.full_duration_btn.click()
    assert drawn() == spatial._full_map_pixmap().toImage() and 'Theta' in spatial.frequencyViewer_Label.text()
    spatial.graph_mode_button.click()
    click('Beta')                                          # from Graph mode: back to the maps
    assert not spatial.plot_flag and spatial.frequencyBand == 'Beta' and drawn() == spatial._full_map_pixmap().toImage()
    spatial.saveClicked(str(tmp_path))
    click('Low Gamma')
    spatial.saveClicked(str(tmp_path))                     # one picture per band, not overwritten
    assert sorted(p.name for p in tmp_path.glob('*FrequencyMap*')) == [
        'S1_FrequencyMap_Beta_FullDuration.png', 'S1_FrequencyMap_LowGamma_FullDuration.png']
    render(app, spatial, write_recording(tmp_path, 'S2', seconds=30, seed=1))
    assert spatial.frequencyBand == 'Low Gamma' and spatial.images is spatial.freq_dict['Low Gamma']


def test_power_of_an_eeg_file(app, spatial):
    """No ripple bands at 250 Hz: the panel said 'No data available'."""
    spatial.chunk_powers_data = {b: np.array([[p]], dtype=object)
                                 for b, p in (('Delta', 1.), ('Theta', 3.), ('Ripple', np.nan))}
    spatial.updatePowerDisplay(0)
    assert '75.00%' in spatial.power_Label.toPlainText() and 'Ripple' not in spatial.power_Label.toPlainText()
    spatial.updatePowerDisplayFull()
    assert '75.00%' in spatial.power_Label.toPlainText()


def test_changing_the_chunk_size_updates_label_and_keeps_the_width(app, spatial, tmp_path):
    base = write_recording(tmp_path, 'S1', seconds=60)
    spatial.ppm = 485.
    spatial.chunk_size = 30
    width = spatial.width()
    render(app, spatial, base)
    assert spatial.timeInterval_Label.text() == 'Chunk 1/2 (0-30s)'
    spatial.slider.setValue(1)
    assert spatial.timeInterval_Label.text() == 'Chunk 2/2 (30-60s)'
    spatial.chunk_size = 10
    render(app, spatial, base)
    assert spatial.slider.value() == 0 and spatial.timeInterval_Label.text() == 'Chunk 1/6 (0-10s)'
    spatial.updateLabel('x' * 400 + ' word' * 80)
    app.processEvents()
    spatial.session_Text.setText('E:/' + 'a long folder/' * 30 + 'S1.egf')
    app.processEvents()
    assert spatial.width() == width and spatial.minimumSizeHint().width() <= width


def test_only_one_render_at_a_time(app, spatial, tmp_path):
    a, b = write_recording(tmp_path, 'S1', seconds=60), write_recording(tmp_path, 'S2', seconds=30, seed=1)
    spatial.ppm = 485.
    spatial.files = [a + '.pos', a + '.egf']
    spatial._start_render()
    first = spatial.worker
    names = {x.text(): x.isEnabled() for x in spatial.findChildren(QtWidgets.QPushButton)}
    assert not any(names[n] for n in ('Browse file', 'Browse folder', 'Re-Render', 'Save data')) and names['Quit']
    spatial.files = [b + '.pos', b + '.egf']               # started in code all the same: the older result is dropped
    spatial._start_render()
    assert wait(app, lambda: spatial.rendered is not None and not first.isRunning(), 120)
    wait(app, lambda: False, .5)
    assert spatial.rendered['files'][1] == b + '.egf' and len(spatial.pos_t) == 1
    assert spatial.render_button.isEnabled()


def test_render_error_is_reported(app, spatial, tmp_path, boxes):
    spatial.ppm = None
    base = write_recording(tmp_path, 'S1', ppm=0)
    spatial.files = [base + '.pos', base + '.egf']
    spatial._start_render()
    assert wait(app, lambda: any(x[1] == 'Rendering Failed' for x in boxes), 60)
    assert 'pixels_per_metre' in boxes[-1][2] and spatial.render_button.isEnabled() and spatial.rendered is None


@pytest.mark.parametrize('polar', [True, False])
def test_unvisited_bins_are_not_drawn_as_delta(polar):
    shape = (2, 8) if polar else (4, 4)
    labels = np.full(shape, 'None', dtype=object)
    labels[0, 0], labels[1, 1] = 'Delta', 'Theta'
    fake = types.SimpleNamespace(eoi_segments={}, binned_data={'time_chunks': 1, 'bands': ['Delta', 'Theta', 'Beta'],
                                                               'bin_dominant_band': [labels]})
    draw = (SP.BinnedAnalysisWindow._create_polar_dominant_eoi_heatmap if polar
            else SP.BinnedAnalysisWindow._create_dominant_eoi_heatmap)
    fig, axes = draw(fake, 0)
    drawn = (axes[0].collections[0] if polar else axes[0].images[0]).get_array()
    drawn = np.ma.filled(np.ma.masked_invalid(drawn).astype(float), np.nan).reshape(shape)
    assert drawn[0, 0] == 0 and drawn[1, 1] == 1 and np.isnan(drawn).sum() == drawn.size - 2
    SP.plt.close(fig)


def test_batch_message_does_not_enable_the_buttons_while_running(app, spatial):
    spatial.batch_worker = types.SimpleNamespace(isRunning=lambda: True)
    spatial.setButtonsEnabled(False)
    spatial.batchProcessingError('Missing .pos files')
    assert not spatial.render_button.isEnabled()
    spatial.batch_worker = types.SimpleNamespace(isRunning=lambda: False)
    spatial.batchProcessingError('x')
    assert spatial.render_button.isEnabled()
    spatial.error_dialog.close()


# ------------------------------------------------------------------ imported recordings without the upper bands
def imported_from_slow_source(tmp_path, limit):
    base = write_recording(tmp_path, f'L{limit}', seconds=60)
    Path(base + '_import.json').write_text('{"max_frequency_hz": %d}' % limit)
    return base


@pytest.mark.parametrize('limit, bands', [(250, 'Fast Ripple'), (200, 'Ripple, Fast Ripple'), (500, None)])
def test_spatial_programs_warn_about_bands_the_source_did_not_hold(app, spatial, tmp_path, limit, bands):
    base = imported_from_slow_source(tmp_path, limit)
    spatial.ppm, spatial.chunk_size = 485., 30
    render(app, spatial, base)
    run = subprocess.run([sys.executable, '-m', 'stlar', 'batch-ssm', base + '.egf', '--ppm', '485', '-o', str(tmp_path / 'o')],
                         capture_output=True, text=True, encoding='utf-8', errors='replace', cwd=str(ROOT), timeout=300)
    assert run.returncode == 0, run.stderr[-1500:]
    spatial.updatePowerDisplay(0)
    chunk = spatial.power_Label.toPlainText()
    spatial.updatePowerDisplayFull()
    for text in (chunk, spatial.power_Label.toPlainText(), run.stderr):
        if bands is None:
            assert 'without content above' not in text
        else:
            assert f'without content above {limit} Hz' in text and f'Do not use the power shown for: {bands}.' in text


def test_warning_goes_away_with_the_next_recording(app, spatial, tmp_path):
    spatial.ppm, spatial.chunk_size = 485., 30
    render(app, spatial, imported_from_slow_source(tmp_path, 250))
    render(app, spatial, write_recording(tmp_path, 'axona', seconds=60))
    assert 'without content above' not in spatial.power_Label.toPlainText()


def test_folder_mode_names_the_recordings_with_missing_bands(app, spatial, tmp_path, monkeypatch):
    imported_from_slow_source(tmp_path, 250)
    write_recording(tmp_path, 'axona', seconds=60)
    done, shown = {}, []
    (tmp_path / 'o').mkdir()                         # as choose_output_folder does
    job = SP.BatchWorkerThread(str(tmp_path), 485., 30, 'hann', 0, 100, output_dir=str(tmp_path / 'o'))
    job.finished_signal.connect(done.update)
    job.run()
    assert done['failed'] == [] and len(done['successful']) == 2
    assert len(done['warnings']) == 1
    monkeypatch.setattr(SP.QMessageBox, 'exec_', lambda box: shown.append(box.text()))
    spatial.active_folder = str(tmp_path)
    spatial.batchProcessingFinished(done)
    assert 'L250.egf: Imported from a recording without content above 250 Hz' in shown[0]
