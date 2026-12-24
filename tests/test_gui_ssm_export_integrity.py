"""GUI exports retain unsupported bands and actual partial LFP duration."""
import csv
from types import SimpleNamespace
import numpy as np
import openpyxl
from test_spatial_mapper import _import_spatial

GUI = _import_spatial('main')
BANDS = ['Delta', 'Theta', 'Beta', 'Low Gamma', 'High Gamma', 'Ripple', 'Fast Ripple']


def test_summary_workbook_finite_bands_and_partial_end(tmp_path, monkeypatch):
    powers = {b: np.array([1., 2.]) for b in BANDS}
    powers['Fast Ripple'][:] = np.nan
    recording = tmp_path / 'recording.eeg'
    recording.touch()
    monkeypatch.setattr(GUI, 'grab_lfp', lambda *a, **k: (np.zeros(3500), 100))
    dummy = SimpleNamespace(chunk_powers_data=powers, active_folder=str(tmp_path),
                            files=[None, str(recording)], tracking_data=None,
                            eoi_segments={}, chunk_size=30, pos_t=np.array([0., 30.]),
                            images=None)
    monkeypatch.setattr(GUI.QMessageBox, 'information', lambda *args: None)
    GUI.frequencyPlotWindow.saveClicked(dummy)
    rows = list(openpyxl.load_workbook(tmp_path / 'recording_SSM.xlsx', data_only=True).active.values)
    header, row = rows[0], rows[-1]
    assert row[0] == '30-35'
    assert row[header.index('Percent Delta')] == 16.667
    assert row[header.index('Percent Fast Ripple')] is None
    assert row[header.index('Available Band Count')] == 6


def test_unknown_duration_and_zero_power_are_not_fabricated(tmp_path, monkeypatch):
    powers = {b: np.array([0.]) for b in BANDS}
    dummy = SimpleNamespace(chunk_powers_data=powers, active_folder=str(tmp_path),
                            files=[None, 'missing.eeg'], tracking_data=None,
                            eoi_segments={}, chunk_size=30, pos_t=[0.], images=None)
    monkeypatch.setattr(GUI.QMessageBox, 'information', lambda *args: None)
    GUI.frequencyPlotWindow.saveClicked(dummy)
    header, row = list(openpyxl.load_workbook(tmp_path / 'missing_SSM.xlsx', data_only=True).active.values)
    assert row[0] == '0-unknown'
    assert row[header.index('Percent Delta')] is None


def test_duration_is_derived_from_sample_count_and_fs(tmp_path, monkeypatch):
    path = tmp_path / 'synthetic.eeg'
    path.touch()
    monkeypatch.setattr(GUI, 'grab_lfp', lambda *a, **k: (np.zeros(3500), 100))
    assert GUI._lfp_duration(str(path)) == 35.


def test_polar_workbook_finite_bands(tmp_path, monkeypatch):
    arrays = {b: np.ones((2, 8, 2)) for b in BANDS}
    arrays['Fast Ripple'][:] = np.nan
    data = {'type': 'polar', 'bands': BANDS, 'time_chunks': 2,
            'bin_power_timeseries': arrays,
            'bin_dominant_band': np.full((2, 2, 8), 'Delta')}
    dummy = SimpleNamespace(binned_data=data, status_label=SimpleNamespace(setText=lambda x: None),
                            getOutputFolder=lambda: str(tmp_path), files=[None, 'recording.eeg'],
                            eoi_segments={}, tracking_data=None)
    monkeypatch.setattr(GUI.QApplication, 'processEvents', lambda: None)
    monkeypatch.setattr(GUI.QMessageBox, 'information', lambda *args: None)
    monkeypatch.setattr(GUI.QMessageBox, 'warning', lambda *args: None)
    GUI.BinnedAnalysisWindow.exportData(dummy)
    wb = openpyxl.load_workbook(tmp_path / 'recording_binned_percent_power_per_chunk.xlsx', data_only=True)
    assert abs(wb['Delta']['B2'].value - 100 / 6) < 1e-8
    assert wb['Fast Ripple']['B2'].value is None
    assert wb['Coverage']['B2'].value == 6


def test_batch_csv_finite_bands(tmp_path):
    powers = {b: np.array([1.]) for b in BANDS}
    powers['Fast Ripple'][:] = np.nan
    result = (None, None, [0.], None, powers, None)
    GUI.BatchWorkerThread._export_to_csv(SimpleNamespace(output_dir=str(tmp_path), chunk_size=30), result, 'recording.eeg')
    with (tmp_path / 'recording_SSM.csv').open(newline='') as f:
        header, row = list(csv.reader(f))
    assert float(row[header.index('Percent Delta')]) == 16.667
    assert not row[header.index('Percent Fast Ripple')]
    assert row[header.index('Available Band Count')] == '6'
