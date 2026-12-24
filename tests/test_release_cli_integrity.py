import subprocess
import sys

import pandas as pd
import pytest

from hfoGUI import cli


def scores(path, labels=('ripple', 'fast_ripple')):
    pd.DataFrame({'start_ms': [0, 100][:len(labels)], 'stop_ms': [20, 120][:len(labels)],
                  'label': labels}).to_csv(path, sep='\t', index=False)


def run(*args):
    cli.main(cli.build_parser().parse_args(list(map(str, args))))


@pytest.mark.parametrize('command', ['filter-scores', 'metrics-batch'])
def test_band_column_takes_priority_over_label(tmp_path, command):
    source = tmp_path / 'record_HIL.txt'
    pd.DataFrame({'start_ms': [0, 100], 'stop_ms': [20, 120],
                  'label': ['accepted', 'accepted'], 'band': ['ripple', 'fast_ripple']}).to_csv(source, sep='\t', index=False)
    out = tmp_path / 'out'
    extra = ['--save-filtered'] if command == 'metrics-batch' else []
    run(command, '-f', source, '-o', out, '--band', 'fast_ripple', *extra)
    filtered = out / ('filtered_scores/record_HIL_band.txt' if extra else 'record_HIL_band.txt')
    assert pd.read_csv(filtered, sep='\t')['band'].tolist() == ['fast_ripple']


@pytest.mark.parametrize('batch', [False, True])
def test_prepare_split_requires_explicit_event_opt_in(tmp_path, batch):
    out = tmp_path / 'out'
    args = ['--batch-dir', tmp_path] if batch else ['--eoi-file', 'missing', '--egf-file', 'missing', '-o', out]
    with pytest.raises(ValueError, match='allow-event-split'):
        run('prepare-dl', *args, '--split-train-val')
    assert not out.exists()
    assert not list(tmp_path.rglob('manifest*.csv'))


@pytest.mark.parametrize('fraction', [0, 1, -0.1, float('nan')])
def test_prepare_split_invalid_fraction_fails_before_output(tmp_path, fraction):
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='fraction'):
        run('prepare-dl', '--eoi-file', 'missing', '--egf-file', 'missing', '-o', out,
            '--split-train-val', '--allow-event-split', '--val-fraction', fraction)
    assert not out.exists()


def test_event_split_rejects_duplicate_segments():
    manifest = pd.DataFrame({'segment_path': ['a.npy', 'a.npy']})
    with pytest.raises(ValueError, match='duplicate'):
        cli._split_train_val(manifest, 0.5)


@pytest.mark.parametrize('batch', [False, True])
def test_prepare_split_failure_leaves_no_session_output(tmp_path, monkeypatch, batch):
    session = tmp_path / 'session'
    session.mkdir()
    (session / 'data.egf').touch()
    (session / 'events.csv').touch()
    out = session / 'prepared_dl' if batch else tmp_path / 'out'
    def fake_process(eoi, egf, output, args, preset):
        output.mkdir(parents=True, exist_ok=True)
        (output / 'seg.npy').write_bytes(b'data')
        manifest = pd.DataFrame({'segment_path': [str(output / 'seg.npy')]})
        manifest.to_csv(output / 'manifest.csv', index=False)
        return manifest, 1, output / 'manifest.csv'
    monkeypatch.setattr(cli, '_process_single_session', fake_process)
    args = ['--batch-dir', tmp_path] if batch else ['--eoi-file', session / 'events.csv', '--egf-file', session / 'data.egf', '-o', out]
    with pytest.raises((ValueError, RuntimeError)):
        run('prepare-dl', *args, '--split-train-val', '--allow-event-split')
    assert not out.exists() or not list(out.iterdir())


@pytest.mark.parametrize('batch', [False, True])
def test_prepare_event_split_publishes_valid_manifests(tmp_path, monkeypatch, capsys, batch):
    session = tmp_path / 'session'
    session.mkdir()
    (session / 'data.egf').touch()
    (session / 'events.csv').touch()
    out = session / 'prepared_dl' if batch else tmp_path / 'out'
    def fake_process(eoi, egf, output, args, preset):
        output.mkdir(parents=True)
        paths = [output / f'{i}.npy' for i in range(4)]
        for path in paths:
            path.write_bytes(b'data')
        manifest = pd.DataFrame({'segment_path': list(map(str, paths))})
        manifest.to_csv(output / 'manifest.csv', index=False)
        return manifest, 4, output / 'manifest.csv'
    monkeypatch.setattr(cli, '_process_single_session', fake_process)
    args = ['--batch-dir', tmp_path] if batch else ['--eoi-file', session / 'events.csv', '--egf-file', session / 'data.egf', '-o', out]
    run('prepare-dl', *args, '--split-train-val', '--allow-event-split', '--val-fraction', '.5')
    train = pd.read_csv(out / 'manifest_train.csv')['segment_path']
    val = pd.read_csv(out / 'manifest_val.csv')['segment_path']
    assert len(train) == len(val) == 2
    assert set(train).isdisjoint(val)
    from pathlib import Path
    assert all(Path(p).is_file() and Path(p).parent == out for p in [*train, *val])
    assert 'leakage' in capsys.readouterr().out


def test_filter_band_without_preset(tmp_path):
    source = tmp_path / 'record_HIL.txt'
    scores(source)
    run('filter-scores', '-f', source, '--band', 'fast_ripple')
    result = pd.read_csv(tmp_path / 'record_HIL_band.txt', sep='\t')
    assert result['label'].tolist() == ['fast_ripple']


@pytest.mark.parametrize('command', ['filter-scores', 'metrics-batch'])
def test_gating_without_speed_fails_without_output(tmp_path, command):
    source = tmp_path / 'record_HIL.txt'
    scores(source)
    out = tmp_path / 'out'
    with pytest.raises((ValueError, RuntimeError)):
        run(command, '-f', source, '--behavior-gating', '-o', out)
    assert not list(out.rglob('*.txt'))
    assert not list(out.rglob('*.csv'))


def test_metrics_discovers_all_detectors_without_collisions(tmp_path):
    source = tmp_path / 'scores'
    source.mkdir()
    for method in ('HIL', 'CON', 'DL', 'STE', 'MNI'):
        scores(source / f'record_{method}.txt')
    out = tmp_path / 'out'
    run('metrics-batch', '-f', source, '-o', out, '--band', 'fast_ripple', '--save-filtered')
    for method in ('HIL', 'CON', 'DL', 'STE', 'MNI'):
        assert (out / f'record_{method}_hfo_metrics_band.csv').is_file()
        filtered = out / 'filtered_scores' / f'record_{method}_band.txt'
        assert pd.read_csv(filtered, sep='\t')['label'].tolist() == ['fast_ripple']


@pytest.mark.parametrize('command', ['filter-scores', 'metrics-batch'])
def test_existing_filtered_file_is_not_overwritten(tmp_path, command):
    source = tmp_path / 'record_HIL.txt'
    scores(source)
    out = tmp_path / 'out'
    out.mkdir()
    filtered = (out / 'record_HIL_band.txt' if command == 'filter-scores'
                else out / 'filtered_scores' / 'record_HIL_band.txt')
    filtered.parent.mkdir(exist_ok=True)
    filtered.write_text('original')
    extra = ['--save-filtered'] if command == 'metrics-batch' else []
    with pytest.raises((FileExistsError, RuntimeError)):
        run(command, '-f', source, '-o', out, '--band', 'fast_ripple', *extra)
    assert filtered.read_text() == 'original'
    assert not list(out.glob('*_hfo_metrics*.csv'))


@pytest.mark.parametrize('command', ['filter-scores', 'metrics-batch'])
def test_ripple_band_matches_only_canonical_ripple(tmp_path, command):
    source = tmp_path / 'record_HIL.txt'
    scores(source, labels=(' Ripple ', 'fast_ripple'))
    out = tmp_path / 'out'
    extra = ['--save-filtered'] if command == 'metrics-batch' else []
    run(command, '-f', source, '-o', out, '--band', 'RIPPLE', *extra)
    filtered = out / ('filtered_scores/record_HIL_band.txt' if extra else 'record_HIL_band.txt')
    assert pd.read_csv(filtered, sep='\t')['label'].tolist() == [' Ripple ']


@pytest.mark.parametrize('command', ['filter-scores', 'metrics-batch'])
@pytest.mark.parametrize('band', ['ripple,', ',ripple', ' ', 'ripple,,fast_ripple'])
def test_empty_band_components_rejected_for_labelled_scores(tmp_path, command, band):
    source = tmp_path / 'record_HIL.txt'
    scores(source)
    out = tmp_path / 'out'
    with pytest.raises((ValueError, RuntimeError)):
        run(command, '-f', source, '-o', out, '--band', band)
    assert not list(out.rglob('*.txt'))
    assert not list(out.rglob('*.csv'))


@pytest.mark.parametrize('command', ['filter-scores', 'metrics-batch'])
def test_band_normalization_matches_fast_ripple(tmp_path, command):
    source = tmp_path / 'record_HIL.txt'
    scores(source, labels=('ripple', 'Fast Ripple'))
    out = tmp_path / 'out'
    extra = ['--save-filtered'] if command == 'metrics-batch' else []
    run(command, '-f', source, '-o', out, '--band', ' FAST-RIPPLE ', *extra)
    filtered = out / ('filtered_scores/record_HIL_band.txt' if extra else 'record_HIL_band.txt')
    assert pd.read_csv(filtered, sep='\t')['label'].tolist() == ['Fast Ripple']


@pytest.mark.parametrize('command', ['filter-scores', 'metrics-batch'])
@pytest.mark.parametrize('band', ['ripple,', '', 'nonsense'])
def test_invalid_band_rejected_for_unlabelled_scores(tmp_path, command, band):
    source = tmp_path / 'record_HIL.txt'
    pd.DataFrame({'start_ms': [0], 'stop_ms': [20], 'speed': [1]}).to_csv(source, sep='\t', index=False)
    out = tmp_path / 'out'
    with pytest.raises((ValueError, RuntimeError)):
        run(command, '-f', source, '-o', out, '--preset', 'LEC', '--band', band)
    assert not list(out.rglob('*.txt'))
    assert not list(out.rglob('*.csv'))


def test_metrics_duplicate_recordings_do_not_overwrite(tmp_path):
    source = tmp_path / 'scores'
    for subdir in ('a', 'b'):
        folder = source / subdir
        folder.mkdir(parents=True)
        scores(folder / 'record_HIL.txt')
    out = tmp_path / 'out'
    with pytest.raises(RuntimeError):
        run('metrics-batch', '-f', source, '-o', out)
    # batch_errors.csv (2026-12) lists the recording that was not written; it is not a metrics output
    assert len([p for p in out.glob('*.csv') if p.name != 'batch_errors.csv']) == 1
    assert (out / 'batch_errors.csv').exists()


@pytest.mark.parametrize('command', ['filter-scores', 'metrics-batch'])
def test_missing_scores_is_error(tmp_path, command):
    with pytest.raises((FileNotFoundError, ValueError, RuntimeError)):
        run(command, '-f', tmp_path / 'missing.txt', '-o', tmp_path / 'out')


@pytest.mark.parametrize('command', ['filter-scores', 'metrics-batch'])
def test_missing_columns_is_error(tmp_path, command):
    source = tmp_path / 'record_HIL.txt'
    source.write_text('label\nripple\n')
    with pytest.raises((ValueError, RuntimeError)):
        run(command, '-f', source, '-o', tmp_path / 'out')
    assert not list((tmp_path / 'out').rglob('*.txt'))
    assert not list((tmp_path / 'out').rglob('*.csv'))


@pytest.mark.parametrize('command', ['filter-scores', 'metrics-batch'])
def test_standalone_band_needs_labels(tmp_path, command):
    source = tmp_path / 'record_HIL.txt'
    pd.DataFrame({'start_ms': [0], 'stop_ms': [20]}).to_csv(source, sep='\t', index=False)
    with pytest.raises((ValueError, RuntimeError)):
        run(command, '-f', source, '--band', 'fast_ripple', '-o', tmp_path / 'out')
    assert not list((tmp_path / 'out').rglob('*.txt'))
    assert not list((tmp_path / 'out').rglob('*.csv'))


def test_speed_gating_excludes_unknown_and_out_of_range(tmp_path):
    source = tmp_path / 'record_HIL.txt'
    pd.DataFrame({'start_ms': [0, 100, 200], 'stop_ms': [20, 120, 220],
                  'speed': [2, 10, None]}).to_csv(source, sep='\t', index=False)
    run('filter-scores', '-f', source, '--behavior-gating', '-o', tmp_path / 'out')
    result = pd.read_csv(tmp_path / 'out' / 'record_HIL_gated.txt', sep='\t')
    assert result['start_ms'].tolist() == [0]


@pytest.mark.parametrize('command', ['filter-scores', 'metrics-batch'])
def test_zero_byte_input_returns_nonzero_process_status(tmp_path, command):
    source = tmp_path / 'record_HIL.txt'
    source.touch()
    out = tmp_path / 'out'
    result = subprocess.run([sys.executable, '-m', 'stlar', command, '-f', str(source), '-o', str(out)],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode != 0
    assert not list(out.rglob('*.txt'))
    assert not list(out.rglob('*.csv'))


@pytest.mark.parametrize('command', ['filter-scores', 'metrics-batch'])
def test_unknown_preset_is_error(tmp_path, command):
    source = tmp_path / 'record_HIL.txt'
    scores(source)
    with pytest.raises((ValueError, RuntimeError)):
        run(command, '-f', source, '--preset', 'does-not-exist', '-o', tmp_path / 'out')
    assert not list((tmp_path / 'out').rglob('*.csv'))
    assert not list((tmp_path / 'out').rglob('*.txt'))


def test_metrics_empty_directory_is_error(tmp_path):
    source = tmp_path / 'scores'
    source.mkdir()
    with pytest.raises((ValueError, RuntimeError)):
        run('metrics-batch', '-f', source, '-o', tmp_path / 'out')


@pytest.mark.parametrize('command', ['filter-scores', 'metrics-batch'])
def test_requested_missing_preset_file_is_error(tmp_path, command):
    source = tmp_path / 'record_HIL.txt'
    scores(source)
    with pytest.raises((ValueError, FileNotFoundError, RuntimeError)):
        run(command, '-f', source, '--preset-file', tmp_path / 'absent.json', '-o', tmp_path / 'out')
    assert not list((tmp_path / 'out').rglob('*.txt'))
    assert not list((tmp_path / 'out').rglob('*.csv'))
