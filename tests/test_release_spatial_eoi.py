import pytest
import numpy as np
from types import SimpleNamespace
from test_spatial_mapper import _import_spatial


@pytest.mark.parametrize('row', ['5,,200,100', '5,foo,200,100', '5,100', '5,100,200', '5,100,200,100,extra', '5,nan,200,100', '5,300,200,100', '5,inf,200,100'])
def test_declared_columns_reject_bad_rows(tmp_path, row):
    parser = _import_spatial('eoi_parsing')
    path = tmp_path / 'events.csv'
    path.write_text('ID,Start Time(ms),Stop Time(ms),Duration(ms)\n' + row + '\n')
    with pytest.raises(ValueError, match=r'line 2'):
        parser.parse_eoi_seconds(path)


def test_numeric_first_header_field_uses_declared_order(tmp_path):
    parser = _import_spatial('eoi_parsing')
    path = tmp_path / 'events.csv'
    path.write_text('123,Stop Time(ms),Start Time(ms)\n5,200,100\n')
    assert parser.parse_eoi_seconds(path) == [(.1, .2)]


@pytest.mark.parametrize('row', ['1,,2', '1,bad,2', '1', 'nan,2', '3,2', '1,inf'])
def test_headerless_bad_rows_fail_closed(tmp_path, row):
    parser = _import_spatial('eoi_parsing')
    path = tmp_path / 'events.csv'
    path.write_text('1,2\n' + row + '\n')
    with pytest.raises(ValueError, match=r'line 2'):
        parser.parse_eoi_seconds(path, 's')


@pytest.mark.parametrize('event_id', ['42', 'HIL42'])
def test_indexed_tsv_keeps_header_alignment(tmp_path, event_id):
    parser = _import_spatial('eoi_parsing')
    path = tmp_path / 'indexed.tsv'
    path.write_text('\tstart_ms\tstop_ms\n' + event_id + '\t1000\t1200\n')
    assert parser.parse_eoi_seconds(path) == [(1., 1.2)]


def test_explicit_units_apply_to_early_and_late_events(tmp_path):
    parser = _import_spatial('eoi_parsing')
    path = tmp_path / 'events.csv'
    path.write_text('start_ms,stop_ms\n1000,1100\n900000,900100\n')
    assert parser.parse_eoi_seconds(path) == [(1.0, 1.1), (900.0, 900.1)]


def test_gui_maps_early_ms_event_and_chunk_boundary(tmp_path):
    main = _import_spatial('main')
    path = tmp_path / 'events.csv'
    path.write_text('start_ms,stop_ms\n1000,1200\n')
    obj = SimpleNamespace(eoi_file_arg=str(path), pos_t=np.array([0., 1000.]),
        tracking_data=([np.array([1., 2.]), np.array([3., 4.])],
                       [np.zeros(2), np.zeros(2)],
                       [np.array([1., 1.05]), np.array([1.1, 1.2])]))
    main.frequencyPlotWindow.processEOIs(obj)
    assert [list(obj.eoi_segments[i][0][0]) for i in (0, 1)] == [[1., 2.], [3.]]


def test_event_counts_are_per_event_per_bin_not_per_sample():
    main = _import_spatial('main')
    segments = [(np.array([0.1, 0.1, 0.25, 1.0]), np.array([0.1]*4)),
                (np.array([0.1]), np.array([0.1]))]
    counts = main.count_eoi_bins(segments, (0, 1, 0, 1), False)
    assert counts[0, 0] == 2
    assert counts[1, 0] == 1
    assert counts[3, 0] == 1
    assert counts.sum() == 4


def test_polar_gui_export_counts_events_not_samples(tmp_path, monkeypatch):
    main = _import_spatial('main')
    import openpyxl
    monkeypatch.setattr(main.QMessageBox, 'information', lambda *a: None)
    monkeypatch.setattr(main.QMessageBox, 'warning', lambda *a: pytest.fail(str(a)))
    monkeypatch.setattr(main.QApplication, 'processEvents', lambda: None)
    segments = {0: [(np.array([0.6, 0.6, 0.6]), np.array([0.5]*3))]}
    obj = SimpleNamespace(binned_data={'type': 'polar', 'bands': ['x'], 'time_chunks': 1,
          'bin_power_timeseries': {'x': np.ones((2, 8, 1))},
          'bin_dominant_band': [np.full((2, 8), 'x')]},
          files=[None, 'example.eeg'], eoi_segments=segments,
          tracking_data=([np.array([0., 1.])], [np.array([0., 1.])]),
          status_label=SimpleNamespace(setText=lambda s: None), getOutputFolder=lambda: str(tmp_path),
          _get_bounds=lambda: (0., 1., 0., 1.))
    main.BinnedAnalysisWindow.exportData(obj)
    workbook = openpyxl.load_workbook(tmp_path / 'example_binned_eois_per_chunk.xlsx', data_only=True)
    rows = list(workbook.active.values)
    values = [v for v in rows[-1][1:] if isinstance(v, (int, float))]
    assert sum(values) == 1


def test_polar_display_counts_events_once():
    main = _import_spatial('main')
    obj = SimpleNamespace(binned_data={'time_chunks': 1, 'bands': ['x'],
          'bin_dominant_band': [np.full((2, 8), 'x')]},
          eoi_segments={0: [(np.array([0.6]*3), np.array([0.5]*3))]},
          _get_bounds=lambda: (0., 1., 0., 1.))
    fig, axes = main.BinnedAnalysisWindow._create_polar_dominant_eoi_heatmap(obj, 0)
    try:
        assert np.asarray(axes[1].collections[0].get_array()).sum() == 1
    finally:
        main.plt.close(fig)


@pytest.mark.parametrize('unit,expected', [('s', [1.]), ('ms', [1.])])
def test_gui_unit_choice_loads_headerless_file(tmp_path, monkeypatch, unit, expected):
    main = _import_spatial('main')
    app = main.QApplication.instance() or main.QApplication([])
    window = main.frequencyPlotWindow()
    path = tmp_path / 'events.csv'
    path.write_text('1,2\n' if unit == 's' else '1000,2000\n')
    window.tracking_data = ([np.array([1., 2.])], [np.zeros(2)], [np.array([1., 1000.])])
    window.eoi_unit_combo.setCurrentText(unit)
    monkeypatch.setattr(main.QFileDialog, 'getOpenFileName', lambda *a, **k: (str(path), ''))
    monkeypatch.setattr(main.QMessageBox, 'information', lambda *a: None)
    monkeypatch.setattr(main.QMessageBox, 'warning', lambda *a: pytest.fail(str(a)))
    window.loadEOIFile()
    assert list(window.eoi_segments[0][0][0]) == expected
    window.close()


def test_gui_failed_load_preserves_existing_state(tmp_path, monkeypatch):
    main = _import_spatial('main')
    app = main.QApplication.instance() or main.QApplication([])
    window = main.frequencyPlotWindow()
    path = tmp_path / 'bad.csv'
    path.write_text('start_ms,stop_ms\n1000,2000\n')
    window.eoi_unit_combo.setCurrentText('s')
    window.tracking_data = ([np.array([1.])], [np.array([1.])], [np.array([1.])])
    window.eoi_file_arg = 'old.csv'
    segments, ids = {0: [('old', 'segment')]}, {0: [7]}
    window.eoi_segments, window.eoi_segment_ids = segments, ids
    window.chunk_index = 0
    refreshes = []
    monkeypatch.setattr(window, 'sliderChanged', lambda *a: refreshes.append(a))
    monkeypatch.setattr(main.QFileDialog, 'getOpenFileName', lambda *a, **k: (str(path), ''))
    warnings = []
    monkeypatch.setattr(main.QMessageBox, 'warning', lambda *a: warnings.append(a))
    monkeypatch.setattr(main.QMessageBox, 'information', lambda *a: pytest.fail('unexpected success'))
    window.loadEOIFile()
    assert warnings and 'conflict' in str(warnings[0]).lower()
    assert not refreshes
    assert window.eoi_file_arg == 'old.csv'
    assert window.eoi_segments is segments and window.eoi_segment_ids is ids
    window.close()


def test_ambiguous_gui_load_reports_failure(tmp_path, capsys):
    main = _import_spatial('main')
    path = tmp_path / 'events.csv'
    path.write_text('1,2\n')
    obj = SimpleNamespace(eoi_file_arg=str(path), tracking_data=None)
    assert main.frequencyPlotWindow.processEOIs(obj) is False
    assert 'ambiguous' in capsys.readouterr().out.lower()


def test_cartesian_export_receives_one_point_per_event_bin(monkeypatch):
    main = _import_spatial('main')
    captured = {}
    monkeypatch.setattr(main, '_export_binned_analysis_to_csv',
                        lambda data, path, **kw: captured.update(kw))
    edges = np.linspace(0, 1, 5)
    data = {'x_bin_edges': edges, 'y_bin_edges': edges}
    segs = {0: [(np.array([.1, .1, .3]), np.array([.1, .1, .1]))]}
    main.export_binned_analysis_to_csv(data, 'unused', eoi_segments=segs)
    assert len(captured['eoi_segments'][0][0][0]) == 2


def test_full_tracking_counts_cross_chunk_event_once(tmp_path):
    main = _import_spatial('main')
    path = tmp_path / 'events.csv'
    path.write_text('start_s,stop_s\n1,3\n')
    obj = SimpleNamespace(eoi_file_arg=str(path), data_bounds=(0., 1., 0., 1.),
        binned_data={'type': 'cartesian'},
        tracking_data=([np.array([.1]), np.array([.1])],
                       [np.array([.1]), np.array([.1])],
                       [np.array([1.]), np.array([2.])]))
    main.frequencyPlotWindow.processEOIs(obj)
    result = main.frequencyPlotWindow._compute_tracking_eoi_counts(obj, True, 0)
    assert result['values'].sum() == 1


@pytest.mark.parametrize('header,unit,expected', [
    ('start_s,stop_s', None, [(1., 2.)]),
    ('start,stop', 'ms', [(.001, .002)]),
])
def test_seconds_and_explicit_headerless_units(tmp_path, header, unit, expected):
    parser = _import_spatial('eoi_parsing')
    path = tmp_path / 'events.csv'
    path.write_text(header + '\n1,2\n')
    assert parser.parse_eoi_seconds(path, unit) == expected


def test_conflicting_units_rejected(tmp_path):
    parser = _import_spatial('eoi_parsing')
    path = tmp_path / 'events.csv'
    path.write_text('start_ms,stop_s\n1,2\n')
    with pytest.raises(ValueError, match='units'):
        parser.parse_eoi_seconds(path)


def test_cartesian_display_counts_events_once():
    main = _import_spatial('main')
    obj = SimpleNamespace(binned_data={'time_chunks': 1, 'bands': ['x'],
          'bin_dominant_band': [np.full((4, 4), 'x')]},
          eoi_segments={0: [(np.array([0.1]*3), np.array([0.1]*3))]},
          _get_bounds=lambda: (0., 1., 0., 1.))
    fig, axes = main.BinnedAnalysisWindow._create_dominant_eoi_heatmap(obj, 0)
    try:
        assert np.asarray(axes[1].images[0].get_array()).sum() == 1
    finally:
        main.plt.close(fig)
