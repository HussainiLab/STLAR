"""Known-answer regressions for SSM time and missing-data boundaries."""
import numpy as np
import openpyxl
import pytest
from test_spatial_mapper import _import_spatial

FM = _import_spatial('initialize_fMap')
BATCH = _import_spatial('batch_ssm')


def test_export_retains_six_chunk_rows(tmp_path):
    powers = {k: np.arange(1, 7)[:, None] for k in FM.FREQ_RANGES}
    BATCH.export_to_csv(str(tmp_path / 'out.csv'), np.arange(6) * 10, powers, 10, 485,
                        [np.array([0., 1.])] * 6, [np.array([0., 0.])] * 6)
    rows = list(openpyxl.load_workbook(tmp_path / 'out.xlsx', data_only=True).active.values)
    assert len(rows) == 7
    assert rows[-1][0] == '50-unknown'  # no LFP endpoint supplied; do not invent it
    assert rows[-1][3] == 6


def test_unresolvable_bands_are_nan_at_250hz():
    fs = 250
    t = np.arange(2 * fs) / fs
    x = np.sin(2 * np.pi * 8 * t)
    _, segment = FM.segment_band_powers(x, fs)
    chunk, _ = FM.tPowers_Fband_chunked([x], fs, 'hann', 250, 500)
    assert np.isnan(segment['Fast Ripple']).all()
    assert np.isnan(float(chunk[0, 0]))
    # Ripple is also incomplete at Nyquist, not a measurement of 80-250 Hz.
    assert np.isnan(segment['Ripple']).all()


def test_single_chunk_scaling_works():
    class Emitter:
        def emit(self, *_): pass
    class Worker:
        class signals:
            text_progress = Emitter()
    x = np.sin(2 * np.pi * 8 * np.arange(1200) / 1200)
    _, _, powers, _ = FM.compute_scaling_and_tPowers(Worker(), 'hann', np.zeros(50),
                                                      np.zeros(50), np.arange(50) / 50,
                                                      [x], 1200)
    assert float(powers['Theta'][0, 0]) == pytest.approx(.5, rel=.05)


def test_initialize_empty_speed_gate_and_partial_last_chunk(monkeypatch):
    class Emitter:
        def emit(self, *_): pass
    class Worker:
        class signals:
            text_progress = Emitter()
            progress = Emitter()
    t = np.arange(0, 6, .02)
    x = np.sin(t); y = np.cos(t)
    fs = 250
    lfp = np.sin(2 * np.pi * 8 * np.arange(6 * fs) / fs)
    monkeypatch.setattr(FM, 'grab_position_data', lambda *args: (x, y, t, None))
    monkeypatch.setattr(FM, 'speed2D', lambda x, y, t: np.zeros(len(t)))
    monkeypatch.setattr(FM, 'grab_lfp', lambda *args, **kw: (lfp, fs))
    seen = []
    def capture(self, band, px, py, pt, fs, chunks, chunk_size, **kwargs):
        seen.extend(chunks) if not seen else None
        return [None] * len(chunks)
    monkeypatch.setattr(FM, 'compute_freq_map', capture)
    result = FM.initialize_fMap(Worker(), ['test.pos', 'test.eeg'], 485, 4, 'hann', 5, 100)
    assert len(result[2]) == 2
    assert [len(c) for c in seen] == [1000, 500]
    assert seen[-1][-1] == lfp[-1]
    assert np.isnan(np.asarray(result[4]['Theta'], dtype=float)).all()


def test_gated_250hz_unavailable_band_summary_is_nan(monkeypatch):
    class Emitter:
        def emit(self, *_): pass
    class Worker:
        class signals:
            text_progress = Emitter()
            progress = Emitter()
    t = np.arange(0, 5, .02)
    monkeypatch.setattr(FM, 'grab_position_data', lambda *args: (np.sin(t), np.cos(t), t, None))
    monkeypatch.setattr(FM, 'speed2D', lambda x, y, t: np.ones(len(t)))
    x = np.sin(2 * np.pi * 8 * np.arange(1250) / 250)
    monkeypatch.setattr(FM, 'grab_lfp', lambda *args, **kw: (x, 250))
    monkeypatch.setattr(FM, 'compute_freq_map', lambda self, band, px, py, pt, fs, chunks, size, **kw: [None]*len(chunks))
    result = FM.initialize_fMap(Worker(), ['test.pos', 'test.eeg'], 485, 4, 'hann', 0, 5)
    assert np.isnan(result[3]['Fast Ripple'])
    assert np.isfinite(result[3]['Theta'])


def test_silent_signal_has_undefined_crossband_fractions():
    class Emitter:
        def emit(self, *_): pass
    class Worker:
        class signals:
            text_progress = Emitter()
    _, fractions, _, _ = FM.compute_scaling_and_tPowers(
        Worker(), 'hann', np.zeros(100), np.zeros(100), np.arange(100)/50,
        [np.zeros(1200)], 1200)
    assert all(np.isnan(v) for v in fractions.values())


def test_final_single_sample_is_not_lost(monkeypatch):
    class Emitter:
        def emit(self, *_): pass
    class Worker:
        class signals:
            text_progress = Emitter()
            progress = Emitter()
    t = np.arange(0, 3, .02)
    monkeypatch.setattr(FM, 'grab_position_data', lambda *args: (np.sin(t), np.cos(t), t, None))
    monkeypatch.setattr(FM, 'speed2D', lambda x, y, t: np.zeros(len(t)))
    x = np.sin(2 * np.pi * 8 * np.arange(501) / 250)
    monkeypatch.setattr(FM, 'grab_lfp', lambda *args, **kw: (x, 250))
    seen = []
    def capture(self, band, px, py, pt, fs, chunks, chunk_size, **kwargs):
        if not seen: seen.extend(chunks)
        return [None] * len(chunks)
    monkeypatch.setattr(FM, 'compute_freq_map', capture)
    result = FM.initialize_fMap(Worker(), ['test.pos', 'test.eeg'], 485, 2, 'hann', 0, 100)
    assert [len(c) for c in seen] == [500, 1]
    assert np.isnan(float(result[4]['Theta'][1, 0]))


def test_scaling_ignores_unavailable_bands_and_short_final_chunk():
    class Emitter:
        def emit(self, *_): pass
    class Worker:
        class signals:
            text_progress = Emitter()
    fs = 250
    x = np.sin(2 * np.pi * 8 * np.arange(500) / fs)
    totals, fractions, powers, _ = FM.compute_scaling_and_tPowers(
        Worker(), 'hann', np.zeros(2), np.zeros(2), np.array([0., 1.]),
        [x, np.array([0.])], fs)
    assert np.isfinite(totals['Theta']) and totals['Theta'] > 0
    assert np.isfinite(fractions['Theta']) and fractions['Theta'] > 0
    assert np.isnan(fractions['Ripple'])
    assert np.isnan(float(powers['Theta'][1, 0]))


def test_tracking_stops_at_exclusive_signal_end(monkeypatch):
    class Emitter:
        def emit(self, *_): pass
    class Worker:
        class signals:
            text_progress = Emitter()
            progress = Emitter()
    t = np.arange(2., 21., .1)  # first surviving frame is not the recording origin
    monkeypatch.setattr(FM, 'grab_position_data', lambda *a: (t, t, t, None))
    monkeypatch.setattr(FM, 'speed2D', lambda x, y, t: np.ones(len(t)))
    monkeypatch.setattr(FM, 'grab_lfp', lambda *a, **k: (np.sin(np.arange(3000)), 250))
    monkeypatch.setattr(FM, 'compute_freq_map', lambda self, band, px, py, pt, fs, chunks, size, **kw: [None]*len(chunks))
    result = FM.initialize_fMap(Worker(), ['test.pos', 'test.eeg'], 485, 10, 'hann', 0, 100)
    assert np.all(result[5][2][-1] < 12.)
    assert result[5][2][-1][-1] == pytest.approx(11.9)
    assert result[6]['bin_occupancy_timeseries'][..., -1].sum() == 20


def test_percent_export_skips_missing_bands_and_reports_coverage(tmp_path):
    values = {b: np.full((4, 4, 1), v) for b, v in [('A', 1.), ('B', 3.), ('C', np.nan)]}
    data = {'bands': list(values), 'bin_power_timeseries': values, 'time_chunks': 1,
            'bin_dominant_band': [np.full((4, 4), 'B')]}
    FM.export_binned_analysis_to_csv(data, str(tmp_path / 'test'))
    wb = openpyxl.load_workbook(tmp_path / 'test_percent_power_per_chunk.xlsx', data_only=True)
    assert wb['A'].cell(2, 2).value == pytest.approx(25.)
    assert wb['B'].cell(2, 2).value == pytest.approx(75.)
    assert wb['C'].cell(2, 2).value is None
    assert wb['Coverage'].cell(2, 2).value == 2


def test_sparse_tracking_does_not_qualify_whole_segment():
    t = np.r_[.1, .5, np.arange(1., 3., .02)]
    result = FM.gate_segments(np.array([.5, 1.5]), 1., t, np.ones(t.size, bool))
    assert result.tolist() == [False, True]
