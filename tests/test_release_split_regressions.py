"""Regression coverage for subject identity and stratified splitting."""
import subprocess
import sys

import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from hfoGUI.dl_training.manifest_splitter import (
    load_manifests, subject_wise_split, stratified_subject_split, save_splits,
)


def manifest(tmp_path, name, subjects=None):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {'segment_path': [f'{name}-{i}' for i in range(4)], 'label': [0, 1, 0, 1]}
    if subjects is not None:
        data['subject_id'] = subjects
    pd.DataFrame(data).to_csv(path, index=False)
    return str(path)


def test_preserves_row_ids_across_manifests(tmp_path):
    paths = [manifest(tmp_path, 'a.csv', ['mouse1', 'mouse2', 'mouse1', 'mouse2']),
             manifest(tmp_path, 'b.csv', ['mouse1', 'mouse3', 'mouse1', 'mouse3'])]
    df = load_manifests(paths)
    assert df.subject_id.tolist() == ['mouse1', 'mouse2', 'mouse1', 'mouse2',
                                      'mouse1', 'mouse3', 'mouse1', 'mouse3']
    train, val = subject_wise_split(df, .34, 42)
    assert not set(train.subject_id) & set(val.subject_id)
    assert len(train) + len(val) == len(df)


def test_multiple_unidentified_manifests_require_ids(tmp_path):
    paths = [manifest(tmp_path, 'a.csv'), manifest(tmp_path, 'b.csv')]
    with pytest.raises(ValueError, match='subject'):
        load_manifests(paths)


@pytest.mark.parametrize('subjects', [['a', '', 'a', 'a'], ['a', ' ', 'a', 'a']])
def test_blank_row_subjects_rejected(tmp_path, subjects):
    with pytest.raises(ValueError, match='subject'):
        load_manifests([manifest(tmp_path, 'a.csv', subjects)])


def test_subject_ids_with_surrounding_whitespace_are_rejected(tmp_path):
    path = manifest(tmp_path, 'a.csv', ['a', ' a', 'a', 'a '])
    with pytest.raises(ValueError, match='subject'):
        load_manifests([path])


def test_explicit_manifest_id_cannot_override_conflicting_row_ids(tmp_path):
    path = manifest(tmp_path, 'a.csv', ['a', 'b', 'a', 'b'])
    with pytest.raises(ValueError, match='subject'):
        load_manifests([path], ['a'])


def test_incomplete_manifest_id_list_rejected(tmp_path):
    paths = [manifest(tmp_path, 'a.csv'), manifest(tmp_path, 'b.csv')]
    with pytest.raises(ValueError, match='subject'):
        load_manifests(paths, ['a'])


@pytest.mark.parametrize('splitter', [subject_wise_split, stratified_subject_split])
def test_direct_split_rejects_missing_subjects(splitter):
    df = pd.DataFrame({'subject_id': ['a', None, 'b'], 'label': [0, 1, 0]})
    with pytest.raises(ValueError, match='subject'):
        splitter(df, .5, 42)


def test_stratification_aligns_subject_order_and_labels():
    # First-appearance order intentionally differs from sorted group order.
    ids = ['a', 'e', 'b', 'f', 'c', 'g', 'd', 'h']
    labels = {s: int(s >= 'e') for s in ids}
    df = pd.DataFrame({'subject_id': ids, 'label': [labels[s] for s in ids],
                       'segment_path': ids})
    _, expected = train_test_split(ids, test_size=.5, random_state=42,
                                   stratify=[labels[s] for s in ids])
    train, val = stratified_subject_split(df, .5, 42)
    assert set(val.subject_id) == set(expected)
    assert val.label.value_counts().to_dict() == {0: 2, 1: 2}
    assert not set(train.subject_id) & set(val.subject_id)


def test_literal_ids_and_single_manifest_opt_in(tmp_path, capsys):
    path = manifest(tmp_path, 'literal.csv', ['001', 'NA', '001', 'NA'])
    assert load_manifests([path]).subject_id.tolist() == ['001', 'NA', '001', 'NA']
    legacy_path = manifest(tmp_path, 'legacy.csv')
    with pytest.raises(ValueError, match='subject'):
        load_manifests([legacy_path])
    legacy = load_manifests([legacy_path], allow_event_split=True)
    with pytest.raises(ValueError, match='subject'):
        subject_wise_split(legacy, .5, 42)
    train, val = subject_wise_split(legacy, .5, 42, allow_event_split=True)
    assert len(train) == len(val) == 2
    assert 'leakage' in capsys.readouterr().out.lower()


@pytest.mark.parametrize('splitter', [subject_wise_split, stratified_subject_split])
def test_conflicting_segment_subjects_rejected(splitter, tmp_path):
    segment = tmp_path / 'same.npy'
    df = pd.DataFrame({'segment_path': [str(segment), str(tmp_path / '.' / 'same.npy')],
                       'subject_id': ['a', 'b'], 'label': [0, 1]})
    with pytest.raises(ValueError, match='segment'):
        splitter(df, .5, 42)


def test_save_rejects_overlapping_segments_before_creating_output(tmp_path):
    df = pd.DataFrame({'segment_path': [str(tmp_path / 'same.npy')],
                       'subject_id': ['a'], 'label': [0]})
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='segment'):
        save_splits(df, df.assign(subject_id='b'), str(out))
    assert not out.exists()


def test_event_split_rejects_duplicate_segment_across_halves(tmp_path):
    df = pd.DataFrame({'segment_path': [str(tmp_path / 'same.npy')] * 4,
                       'subject_id': ['a'] * 4, 'label': [0, 1, 0, 1]})
    with pytest.raises(ValueError, match='segment'):
        subject_wise_split(df, .5, 42, allow_event_split=True)


@pytest.mark.parametrize('stratified', [False, True])
@pytest.mark.parametrize('identified', [False, True])
def test_cli_event_split_requires_opt_in(tmp_path, stratified, identified):
    path = manifest(tmp_path, 'legacy.csv', ['a'] * 4 if identified else None)
    out = tmp_path / 'out'
    cmd = [sys.executable, '-m', 'hfoGUI.dl_training.manifest_splitter', path,
           '--output', str(out)] + (['--stratified'] if stratified else [])
    failed = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8')
    assert failed.returncode != 0
    assert not out.exists()
    ok = subprocess.run(cmd + ['--allow-event-split'], capture_output=True,
                        text=True, encoding='utf-8')
    assert ok.returncode == 0, ok.stderr
    assert 'leakage' in ok.stdout.lower()
    assert (out / 'train.csv').exists() and (out / 'val.csv').exists()


def test_cli_rejects_unidentified_multiple_manifests(tmp_path):
    paths = [manifest(tmp_path, 'a.csv'), manifest(tmp_path, 'b.csv')]
    out = tmp_path / 'out'
    result = subprocess.run([sys.executable, '-m', 'hfoGUI.dl_training.manifest_splitter',
                             *paths, '--output', str(out)], capture_output=True,
                            text=True, encoding='utf-8')
    assert result.returncode != 0
    assert 'subject' in result.stderr
    assert not out.exists()


def test_cli_accepts_explicit_ids_and_preserves_subjects(tmp_path):
    paths = [manifest(tmp_path, 'a.csv'), manifest(tmp_path, 'b.csv'),
             manifest(tmp_path, 'c.csv')]
    out = tmp_path / 'out'
    result = subprocess.run([sys.executable, '-m', 'hfoGUI.dl_training.manifest_splitter',
                             *paths, '--subjects', 'a', 'a', 'b', '--output', str(out)],
                            capture_output=True, text=True, encoding='utf-8')
    assert result.returncode == 0, result.stderr
    train = pd.read_csv(out / 'train_full.csv')
    val = pd.read_csv(out / 'val_full.csv')
    assert not set(train.subject_id) & set(val.subject_id)
    assert len(train) + len(val) == 12
