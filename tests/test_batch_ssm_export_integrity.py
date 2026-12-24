"""Batch exports preserve actual LFP boundaries and available-band coverage."""
import numpy as np
import openpyxl

from test_spatial_mapper import _import_spatial

batch = _import_spatial('batch_ssm')
BANDS = ['Delta', 'Theta', 'Beta', 'Low Gamma', 'High Gamma', 'Ripple', 'Fast Ripple']


def test_summary_partial_chunk_and_missing_band(tmp_path):
    powers = {b: np.array([1., 1.]) for b in BANDS}
    powers['Fast Ripple'][:] = np.nan
    batch.export_to_csv(str(tmp_path / 'out.csv'), [0, 30], powers, 30, None, None, None,
                        recording_end=35.)
    rows = list(openpyxl.load_workbook(tmp_path / 'out.xlsx', data_only=True).active.values)
    header, row = rows[0], rows[-1]
    assert row[0] == '30-35'
    assert row[header.index('Percent Delta')] == 16.667
    assert row[header.index('Percent Fast Ripple')] is None
    assert 'Fast Ripple' not in row[header.index('Available Bands')]
    assert row[header.index('Available Band Count')] == 6


def test_summary_zero_denominator_and_unknown_end(tmp_path):
    powers = {b: np.array([0.]) for b in BANDS}
    batch.export_to_csv(str(tmp_path / 'zero.csv'), [7], powers, 30, None, None, None)
    rows = list(openpyxl.load_workbook(tmp_path / 'zero.xlsx', data_only=True).active.values)
    assert rows[1][0] == '7-unknown'
    assert rows[1][rows[0].index('Percent Delta')] is None


def test_processing_exports_lfp_end_and_polar_percent(tmp_path, monkeypatch):
    powers = {b: np.array([1., 1.]) for b in BANDS}
    powers['Fast Ripple'][:] = np.nan
    cubes = {b: np.ones((2, 8, 2)) for b in BANDS}
    cubes['Fast Ripple'][:] = np.nan
    polar = {'type': 'polar', 'bands': BANDS, 'time_chunks': 2,
             'bin_power_timeseries': cubes,
             'bin_dominant_band': np.full((2, 2, 8), 'Delta')}
    result = (None, None, np.array([0., 30.]), {}, powers, None, polar, 'Circle')
    monkeypatch.setattr(batch, 'initialize_fMap', lambda *a, **k: result)
    monkeypatch.setattr(batch, 'grab_lfp', lambda *a, **k: (np.zeros(8750), 250), raising=False)
    batch.process_single_file('sample.eeg', 'sample.pos', str(tmp_path), None, 30, 0, 100,
                              'hann', export_binned_csvs=True, export_binned_jpgs=True)
    rows = list(openpyxl.load_workbook(tmp_path / 'sample_SSM.xlsx', data_only=True).active.values)
    assert rows[-1][0] == '30-35'
    folder = tmp_path / 'sample_binned_analysis'
    wb = openpyxl.load_workbook(folder / 'sample_binned_percent_power_per_chunk.xlsx', data_only=True)
    assert np.isclose(wb['Delta'].cell(2, 2).value, 100 / 6)
    assert wb['Fast Ripple'].cell(2, 2).value is None
    coverage = openpyxl.load_workbook(folder / 'sample_binned_available_band_count_per_chunk.xlsx', data_only=True)
    assert coverage.active.cell(2, 2).value == 6
    assert (folder / 'sample_chunk01_polar_percent.jpg').is_file()
    assert (folder / 'sample_chunk01_polar_band_coverage.jpg').is_file()
