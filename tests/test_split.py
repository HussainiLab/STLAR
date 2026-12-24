"""Subject-wise manifest splitting.

Self-contained: builds synthetic manifests in a temp dir, so it runs on any
machine. (The previous version was module-level code pointing at a hardcoded
`E:/DATA/...` path, which aborted collection of the whole suite anywhere that
drive was absent.)
"""
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from hfoGUI.dl_training.manifest_splitter import load_manifests, subject_wise_split

N_SUBJECTS = 5
N_EVENTS = 20


@pytest.fixture
def manifests():
    """Five single-subject manifests, each with a balanced set of events."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        paths = []
        for s in range(N_SUBJECTS):
            p = tmp / f"subject_{s}" / "manifest.csv"
            p.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({
                "segment_path": [f"seg_{s}_{i}.npy" for i in range(N_EVENTS)],
                "label": [i % 2 for i in range(N_EVENTS)],
                "subject_id": [f"subject_{s}"] * N_EVENTS,
            }).to_csv(p, index=False)
            paths.append(str(p))
        yield paths


def test_load_manifests_combines_and_tags_subjects(manifests):
    df = load_manifests(manifests)
    assert len(df) == N_SUBJECTS * N_EVENTS
    for col in ("segment_path", "label", "subject_id"):
        assert col in df.columns
    assert df["subject_id"].nunique() == N_SUBJECTS


def test_split_never_leaks_a_subject_across_train_and_val(manifests):
    """The whole point of a subject-wise split: no subject in both halves."""
    df = load_manifests(manifests)
    train, val = subject_wise_split(df, 0.2, 42)

    overlap = set(train["subject_id"]) & set(val["subject_id"])
    assert not overlap, f"subject leaked across the split: {overlap}"
    assert len(train) + len(val) == len(df), "split lost or duplicated events"
    assert len(train) > 0 and len(val) > 0


def test_split_is_deterministic_for_a_fixed_seed(manifests):
    df = load_manifests(manifests)
    a_train, a_val = subject_wise_split(df, 0.2, 42)
    b_train, b_val = subject_wise_split(df, 0.2, 42)
    assert list(a_val["segment_path"]) == list(b_val["segment_path"])
    assert list(a_train["segment_path"]) == list(b_train["segment_path"])
