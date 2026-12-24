import warnings

import numpy as np
import pytest

from hfoGUI.core import Detector, Score


def test_explicit_automatic_hilbert_cutoff_keeps_detector_vote(monkeypatch):
    params = dict(epoch=1, sd_num=3, min_duration=10, min_freq=80,
                  max_freq=None, required_peak_number=1, required_peak_sd=1,
                  boundary_fraction=0.5)
    seen = []

    def hilbert(data, fs, **kwargs):
        seen.append(kwargs['max_freq'])
        if kwargs['max_freq'] is None:
            raise TypeError('automatic cutoff was not resolved')
        return np.array([[100, 120]])

    monkeypatch.setattr(Score, 'hilbert_detect_events', hilbert)
    monkeypatch.setitem(Detector.consensus_detect_events.__globals__, 'ste_detect_events',
                        lambda *a, **k: np.array([[100, 120]]))
    monkeypatch.setitem(Detector.consensus_detect_events.__globals__, 'mni_detect_events',
                        lambda *a, **k: np.empty((0, 2)))
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        result = Detector.consensus_detect_events(np.zeros(2500), 250,
                                                   hilbert_params=params, overlap_threshold_ms=0)
    np.testing.assert_allclose(result, [[100, 120]])
    assert seen == [Detector.ste_default_max_freq(250)]
    assert params['max_freq'] is None


def test_expanded_events_clip_to_recording_without_bridging_gaps(monkeypatch):
    events = np.array([[0, 5], [100, 105], [9995, 10000]])
    monkeypatch.setattr(Score, 'hilbert_detect_events', lambda *a, **k: events)
    for name in ('ste_detect_events', 'mni_detect_events'):
        monkeypatch.setitem(Detector.consensus_detect_events.__globals__, name,
                            lambda *a, **k: np.empty((0, 2)))
    result = Detector.consensus_detect_events(np.zeros(2500), 250,
                                               voting_strategy='any', overlap_threshold_ms=20)
    np.testing.assert_allclose(result, [[0, 15], [90, 115], [9985, 10000]])


def test_events_outside_recording_are_discarded_after_clipping(monkeypatch):
    monkeypatch.setattr(Score, 'hilbert_detect_events',
                        lambda *a, **k: np.array([[-50, -10], [10010, 10050]]))
    for name in ('ste_detect_events', 'mni_detect_events'):
        monkeypatch.setitem(Detector.consensus_detect_events.__globals__, name,
                            lambda *a, **k: np.empty((0, 2)))
    result = Detector.consensus_detect_events(np.zeros(2500), 250,
                                               voting_strategy='any', overlap_threshold_ms=0)
    assert result.shape == (0, 2)


@pytest.mark.parametrize('max_freq', [125, 200, 0, -1, float('nan')])
def test_explicit_invalid_hilbert_cutoff_raises(max_freq):
    with pytest.raises(ValueError):
        Detector.consensus_detect_events(np.zeros(2500), 250,
                                           hilbert_params={'min_freq': 80, 'max_freq': max_freq})


def test_real_hilbert_accepts_explicit_automatic_cutoff(monkeypatch):
    params = dict(epoch=1, sd_num=3, min_duration=10, min_freq=80,
                  max_freq=None, required_peak_number=1, required_peak_sd=1,
                  boundary_fraction=0.5)
    for name in ('ste_detect_events', 'mni_detect_events'):
        monkeypatch.setitem(Detector.consensus_detect_events.__globals__, name,
                            lambda *a, **k: np.empty((0, 2)))
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        result = Detector.consensus_detect_events(np.random.default_rng(1).normal(size=2500), 250,
                                                   hilbert_params=params, voting_strategy='any')
    assert result.shape[1] == 2
