import numpy as np
import pandas as pd
import pytest

from hfoGUI import cli


def run(*args):
    cli.main(cli.build_parser().parse_args([str(a) for a in args]))


def test_detection_batch_collision_fails_before_writing(tmp_path, monkeypatch):
    root = tmp_path / 'inputs'
    for name in ('a', 'b'):
        p = root / name / 'x.egf'
        p.parent.mkdir(parents=True)
        p.touch()
    out = tmp_path / 'out'
    monkeypatch.setattr(cli, '_load_and_scale_data', lambda *a: (np.zeros(100), 1000))
    monkeypatch.setattr(cli, 'hilbert_detect_events', lambda *a, **kw: np.empty((0, 2)))
    with pytest.raises((ValueError, FileExistsError)):
        run('hilbert-batch', '-f', root, '-o', out, '--skip-bits2uv')
    assert not list(out.rglob('*'))


def test_numbered_channels_not_overwritten_in_default_output(tmp_path, monkeypatch):
    for suffix in ('.egf', '.egf2'):
        (tmp_path / ('x' + suffix)).touch()
    monkeypatch.setattr(cli, '_load_and_scale_data', lambda *a: (np.zeros(100), 1000))
    monkeypatch.setattr(cli, 'hilbert_detect_events', lambda *a, **kw: np.empty((0, 2)))
    run('hilbert-batch', '-f', tmp_path, '--skip-bits2uv')
    assert len(list(tmp_path.rglob('*_HIL.txt'))) == 2


def test_detection_refuses_to_overwrite_existing_result(tmp_path, monkeypatch):
    source = tmp_path / 'x.egf'
    source.touch()
    out = tmp_path / 'out'
    out.mkdir()
    existing = out / 'x_HIL.txt'
    existing.write_text('original')
    monkeypatch.setattr(cli, '_load_and_scale_data', lambda *a: (np.zeros(100), 1000))
    monkeypatch.setattr(cli, 'hilbert_detect_events', lambda *a, **kw: np.empty((0, 2)))
    with pytest.raises(FileExistsError):
        run('hilbert-batch', '-f', source, '-o', out, '--skip-bits2uv')
    assert existing.read_text() == 'original'
    assert not (out / 'x_HIL_settings.json').exists()


def test_dl_candidate_probability_output_does_not_overwrite(tmp_path, monkeypatch):
    pytest.importorskip('torch', reason='DL extras (PyTorch) not installed')   # dl-batch exits 5 without torch
    source = tmp_path / 'x.egf'
    source.touch()
    out = tmp_path / 'out'
    out.mkdir()
    probs = out / 'x_DL_probs.csv'
    probs.write_text('original')
    monkeypatch.setattr(cli, '_load_and_scale_data', lambda *a: (np.zeros(100), 1000))
    monkeypatch.setattr(cli, '_read_candidate_eois', lambda *a: (np.array([[1., 2.]]), source))
    monkeypatch.setattr(cli, 'dl_classify_segments', lambda *a, **kw: (np.array([0.8]), [1]))
    with pytest.raises(FileExistsError):
        run('dl-batch', '-f', source, '-o', out, '--skip-bits2uv', '--model-path', 'model', '--eoi-file', 'eoi')
    assert probs.read_text() == 'original'
    assert not (out / 'x_DL.txt').exists()


def test_numbered_channels_discovered_and_eeg_preference_is_per_channel(tmp_path):
    for name in ('x.egf', 'x.egf2', 'x.eeg', 'x.eeg2', 'x.eeg3', 'x.egf_notes'):
        (tmp_path / name).touch()
    assert {p.name for p in cli._find_data_files(tmp_path)} == {'x.egf', 'x.egf2', 'x.eeg3'}


@pytest.mark.parametrize('command', ['filter-scores', 'metrics-batch'])
def test_gui_score_column_used_for_band(tmp_path, command):
    src = tmp_path / 'x_HIL.txt'
    pd.DataFrame({'Start Time(ms):': [0, 100], 'Stop Time(ms):': [20, 120],
                  'Score:': ['Ripple', 'Fast Ripple']}).to_csv(src, sep='\t', index=False)
    out = tmp_path / 'out'
    extra = ['--save-filtered', '--duration-min', '1'] if command == 'metrics-batch' else []
    run(command, '-f', src, '-o', out, '--band', 'ripple', *extra)
    result = out / ('filtered_scores/x_HIL_band.txt' if extra else 'x_HIL_band.txt')
    assert pd.read_csv(result, sep='\t')['Score:'].tolist() == ['Ripple']


def test_prepare_dl_preserves_numeric_gui_score_labels(tmp_path, monkeypatch):
    src = tmp_path / 'events.txt'
    pd.DataFrame({'Start Time(ms):': [0, 100], 'Stop Time(ms):': [20, 120],
                  'Score:': [1, 0]}).to_csv(src, sep='\t', index=False)
    egf = tmp_path / 'x.egf'
    egf.touch()
    monkeypatch.setattr(cli, 'ReadEEG', lambda _: (np.zeros(1000), 1000))
    out = tmp_path / 'out'
    run('prepare-dl', '--eoi-file', src, '--egf-file', egf, '-o', out)
    assert pd.read_csv(out / 'manifest.csv')['label'].tolist() == [1, 0]


def test_prepare_dl_rejects_text_scores_before_writing(tmp_path, monkeypatch):
    src = tmp_path / 'events.txt'
    pd.DataFrame({'Start Time(ms):': [0], 'Stop Time(ms):': [20],
                  'Score:': ['Ripple']}).to_csv(src, sep='\t', index=False)
    egf = tmp_path / 'x.egf'
    egf.touch()
    monkeypatch.setattr(cli, 'ReadEEG', lambda _: (np.zeros(1000), 1000))
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='label'):
        run('prepare-dl', '--eoi-file', src, '--egf-file', egf, '-o', out)
    assert not list(out.rglob('*'))


def test_missing_recording_duration_has_unknown_rate():
    metrics = cli._compute_hfo_metrics(np.array([0.]), np.array([20.]), 0)
    assert pd.isna(metrics['recording_duration_minutes'])
    assert pd.isna(metrics['event_rate_per_min'])
