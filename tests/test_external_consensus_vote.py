import numpy as np

from hfoGUI.core.Detector import _vote_consensus


def test_strict_rejects_transitive_chain_without_shared_coincidence():
    events = [np.array([[0, 10]]), np.array([[30, 40]]), np.array([[60, 70]])]
    assert len(_vote_consensus(events, 'strict', 25)) == 0


def test_majority_chain_has_two_separate_supported_regions():
    events = [np.array([[0, 10]]), np.array([[30, 40]]), np.array([[60, 70]])]
    np.testing.assert_allclose(_vote_consensus(events, 'majority', 25),
                               [[17.5, 22.5], [47.5, 52.5]])


def test_tolerance_boundary_never_returns_zero_duration():
    events = [np.array([[0, 10]]), np.array([[30, 40]]), np.empty((0, 2))]
    assert len(_vote_consensus(events, 'majority', 20)) == 0
    out = _vote_consensus(events, 'majority', 20.1)
    assert len(out) == 1 and out[0, 1] > out[0, 0]


def test_strict_fuzzy_coincidence_requires_all_three_and_positive_duration():
    events = [np.array([[100, 110]]), np.array([[125, 135]]), np.array([[127, 137]])]
    out = _vote_consensus(events, 'strict', 20)
    assert len(out) == 1 and out[0, 1] > out[0, 0]
    assert len(_vote_consensus(events[:2] + [np.empty((0, 2))], 'strict', 20)) == 0
    assert len(_vote_consensus(events[:2] + [np.empty((0, 2))], 'majority', 20)) == 1


def test_true_overlap_reports_coincident_region():
    events = [np.array([[0, 20]]), np.array([[5, 15]]), np.array([[10, 30]])]
    np.testing.assert_allclose(_vote_consensus(events, 'strict', 0), [[10, 15]])


def test_overlapping_duplicates_cannot_supply_extra_votes():
    events = [np.array([[0, 20], [5, 25]]), np.array([[10, 15]]), np.empty((0, 2))]
    assert len(_vote_consensus(events, 'strict', 0)) == 0
    np.testing.assert_allclose(_vote_consensus(events, 'majority', 0), [[10, 15]])
    np.testing.assert_allclose(_vote_consensus(events, 'any', 0), [[0, 25]])


def test_no_shared_time_despite_common_long_event():
    events = [np.array([[100, 300]]), np.array([[120, 140]]), np.array([[250, 290]])]
    assert len(_vote_consensus(events, 'strict', 25)) == 0
