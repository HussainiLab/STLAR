"""Regression tests for GUI and GUI-batch time-bin exports."""
import csv
from types import SimpleNamespace

import numpy as np
import openpyxl
import pytest

from test_spatial_mapper import _import_spatial

GUI = _import_spatial('main')
BANDS = ['Delta', 'Theta', 'Beta', 'Low Gamma', 'High Gamma', 'Ripple', 'Fast Ripple']


def _input(n):
    times = np.arange(n, dtype=float) * 10
    powers = {band: np.arange(1, n + 1, dtype=float)[:, None] for band in BANDS}
    return times, powers


@pytest.mark.parametrize('n', [1, 6])
def test_save_clicked_workbook_keeps_last_chunk(tmp_path, monkeypatch, n):
    times, powers = _input(n)
    dummy = SimpleNamespace(chunk_powers_data=powers, active_folder=str(tmp_path),
                            files=[None, 'recording.eeg'], tracking_data=None,
                            eoi_segments={}, chunk_size=10, pos_t=times, images=None)
    monkeypatch.setattr(GUI.QMessageBox, 'information', lambda *args: None)
    GUI.frequencyPlotWindow.saveClicked(dummy)
    rows = list(openpyxl.load_workbook(tmp_path / 'recording_SSM.xlsx', data_only=True).active.values)
    assert len(rows) == n + 1
    assert rows[-1][0] == f'{(n-1)*10}-unknown'  # synthetic input has no readable LFP
    assert rows[-1][3] == n


def test_workbook_eoi_counts_are_per_chunk_not_unique_session_total(tmp_path, monkeypatch):
    times, powers = _input(2)
    segment = (np.array([1., 1.]), np.array([2., 2.]))
    dummy = SimpleNamespace(chunk_powers_data=powers, active_folder=str(tmp_path),
                            files=[None, 'recording.eeg'], tracking_data=None,
                            eoi_segments={0: [segment], 1: [segment]},
                            eoi_segment_ids={0: [7], 1: [7]}, chunk_size=10,
                            pos_t=times, images=None)
    monkeypatch.setattr(GUI.QMessageBox, 'information', lambda *args: None)
    GUI.frequencyPlotWindow.saveClicked(dummy)
    rows = list(openpyxl.load_workbook(tmp_path / 'recording_SSM.xlsx', data_only=True).active.values)
    assert rows[0][-1] == 'EOI Count'
    assert [row[-1] for row in rows[1:]] == [1, 1]


@pytest.mark.parametrize('n', [1, 6])
def test_gui_batch_csv_keeps_last_chunk(tmp_path, n):
    times, powers = _input(n)
    worker = SimpleNamespace(output_dir=str(tmp_path), chunk_size=10)
    result = (None, None, times, None, powers, None)
    GUI.BatchWorkerThread._export_to_csv(worker, result, 'recording.eeg')
    with (tmp_path / 'recording_SSM.csv').open(newline='') as f:
        rows = list(csv.reader(f))
    assert len(rows) == n + 1
    assert rows[-1][0] == f'{(n-1)*10}-unknown'  # synthetic input has no readable LFP
    assert float(rows[-1][3]) == n
