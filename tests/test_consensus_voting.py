"""Consensus voting edge cases (2026-12 fixes).

- Grouping compared each event with the stop of the LAST-ADDED event, so an event nested inside a
  longer one split the group and dropped votes.
- A detector that raised an exception silently cast no votes.
"""
import warnings

import numpy as np
import pytest

from hfoGUI.core.Detector import _vote_consensus, consensus_detect_events


def test_nested_event_does_not_split_the_group():
    hil = np.array([[100.0, 300.0]])       # long event
    ste = np.array([[120.0, 140.0]])       # nested, ends early
    mni = np.array([[250.0, 290.0]])       # overlaps the long event but starts after ste ends + 25 ms
    out = _vote_consensus([hil, ste, mni], 'strict', overlap_threshold_ms=25.0)
    assert out.shape == (1, 2) and tuple(out[0]) == (100.0, 300.0)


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
