import numpy as np
import pandas as pd
import pytest

from hfoGUI.core import animal_tracking as tracking
from hfoGUI.cli import _compute_speed_at_events, _apply_preset_and_gating, _gated_minutes


def test_long_gap_masks_all_interior_points_but_keeps_samples():
    result = tracking.speed_at_times([0, 0.8], [2, 8], [0, 0.02, 0.4, 0.78, 0.8])
    np.testing.assert_allclose(result, [2, np.nan, np.nan, np.nan, 8], equal_nan=True)


def test_uniform_speed_handles_unsorted_and_missing_times(monkeypatch):
    monkeypatch.setattr(tracking, 'load_speed', lambda *_: (np.array([0.9, np.nan, 0]), np.array([2, 4, 2])))
    trace, fs = tracking.uniform_speed('unused', fs=50)
    assert fs == 50
    assert len(trace) == 46
    assert trace[0] == 2 and trace[-1] == 2
    assert np.isnan(trace[1:-1]).all()


def test_short_and_threshold_intervals_interpolate():
    np.testing.assert_allclose(
        tracking.speed_at_times([0, 0.02, 0.52], [2, 4, 8], [0.01, 0.27, 0.52]),
        [3, 6, 8],
    )


def test_unsorted_missing_samples_queries_and_no_extrapolation():
    result = tracking.speed_at_times(
        [0.9, np.nan, 0, 0.02, 0.5], [8, 7, 2, 4, np.nan],
        [-1, 0, 0.01, 0.02, 0.03, 0.5, 0.9, 1, np.nan],
    )
    np.testing.assert_allclose(result, [np.nan, 2, 3, 4, np.nan, np.nan, 8, np.nan, np.nan], equal_nan=True)


def test_empty_single_and_mismatched_samples():
    assert np.isnan(tracking.speed_at_times([], [], [0])).all()
    np.testing.assert_allclose(tracking.speed_at_times([1], [3], [0, 1, 2]), [np.nan, 3, np.nan], equal_nan=True)
    with pytest.raises(ValueError):
        tracking.speed_at_times([0, 1], [2], [0])


def test_event_and_duration_speed_gating_excludes_long_gap(monkeypatch, tmp_path):
    pos = tmp_path / 'recording.pos'
    pos.touch()
    monkeypatch.setattr(tracking, 'load_speed', lambda *_: (np.array([0, 0.8, 0.82]), np.array([2, 2, 8])))
    events = np.array([[0, 0], [20, 20], [780, 780], [800, 800], [820, 820]])
    speeds = _compute_speed_at_events(events, pos, 485)
    np.testing.assert_allclose(speeds, [2, np.nan, np.nan, 2, 8], equal_nan=True)
    frame = pd.DataFrame({'speed': speeds})
    mask = _apply_preset_and_gating(frame, events[:, 0], events[:, 1], {}, behavior_gating=True, speed_min=0, speed_max=5)
    assert mask.tolist() == [True, False, False, True, False]
    assert _gated_minutes(pos, 485, 0, 5) == pytest.approx(2 / 50 / 60)
