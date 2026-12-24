"""Consensus requires simultaneous support from distinct detectors.

A detector failure must also warn rather than silently casting no votes.
"""
import warnings

import numpy as np
import pytest

from hfoGUI.core.Detector import _vote_consensus, consensus_detect_events


def test_long_event_does_not_create_a_transitive_strict_vote():
    hil = np.array([[100.0, 300.0]])
    ste = np.array([[120.0, 140.0]])
    mni = np.array([[250.0, 290.0]])
    out = _vote_consensus([hil, ste, mni], 'strict', overlap_threshold_ms=20.0)
    assert out.shape == (0, 2)


@pytest.mark.parametrize("strategy,expected", [("strict", 0), ("majority", 1), ("any", 2)])
def test_vote_counts_distinct_detectors(strategy, expected):
    hil = np.array([[100.0, 150.0], [1000.0, 1040.0]])
    ste = np.array([[110.0, 140.0], [120.0, 145.0]])        # two hits from ONE detector = one vote
    out = _vote_consensus([hil, ste, np.asarray([])], strategy, 25.0)
    assert len(out) == expected


def test_failing_detector_warns(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("bad parameters")
    # patch the namespace consensus_detect_events actually uses: `stlar.core.Detector` imports load a
    # second copy of the module and rebind hfoGUI.core.Detector to it, so setattr on the package
    # attribute can hit the wrong copy depending on test order
    monkeypatch.setitem(consensus_detect_events.__globals__, "ste_detect_events", boom)
    x = np.random.default_rng(0).standard_normal(4800 * 5)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        consensus_detect_events(x, 4800)
    assert any("ste detector failed" in str(m.message) for m in w)
