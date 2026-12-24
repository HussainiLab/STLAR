import numpy as np
import pytest
import json
import subprocess
import sys
import os
import types

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from hfoGUI.core.Detector import ste_detect_events


def test_ste_default_works_at_250_hz():
    signal = np.random.default_rng(12).normal(size=2500)
    result = ste_detect_events(signal, 250)
    assert isinstance(result, np.ndarray)


@pytest.mark.parametrize('lo,hi', [(250, 500), (80, 125)])
def test_ste_explicit_invalid_band_rejected(lo, hi):
    with pytest.raises(ValueError):
        ste_detect_events(np.ones(2500), 250, min_freq=lo, max_freq=hi)


def test_cli_ste_default_on_synthetic_eeg_records_cutoff(tmp_path):
    path = tmp_path / 'synthetic.eeg'
    samples = np.random.default_rng(42).integers(-80, 80, size=2500, dtype=np.int8)
    path.write_bytes(b'sample_rate 250 Hz\r\nnum_EEG_samples 2500\r\ndata_start' + samples.tobytes() + b'\r\ndata_end\r\n')
    out = tmp_path / 'out'
    result = subprocess.run([sys.executable, '-m', 'stlar', 'ste-batch', '-f', str(path), '-o', str(out), '--skip-bits2uv'], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    settings = list(out.rglob('*.json'))
    assert len(settings) == 1
    assert json.loads(settings[0].read_text())['max_freq'] == 123.75
    assert list(out.rglob('*_STE.txt'))


@pytest.mark.parametrize('band', [['--min-freq', '250', '--max-freq', '500'], ['--max-freq', '125']])
def test_cli_explicit_invalid_band_fails(tmp_path, band):
    path = tmp_path / 'synthetic.eeg'
    path.write_bytes(b'sample_rate 250 Hz\r\nnum_EEG_samples 2500\r\ndata_start' + bytes(2500) + b'\r\ndata_end\r\n')
    result = subprocess.run([sys.executable, '-m', 'stlar', 'ste-batch', '-f', str(path), '-o', str(tmp_path / 'out'), '--skip-bits2uv'] + band, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'Invalid frequency band' in result.stdout + result.stderr


def test_gui_ste_unset_upper_edge_is_auto_and_saved_explicit_is_preserved(tmp_path):
    from pyqtgraph.Qt import QtWidgets
    from hfoGUI.core.Score import STEParametersWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    main = types.SimpleNamespace(SETTINGS_DIR=str(tmp_path))
    score = types.SimpleNamespace(mainWindow=main)
    window = STEParametersWindow(main, score)
    assert window.max_freq_edit.text() == ''
    window.close()
    (tmp_path / 'ste_params.json').write_text(json.dumps({'max_freq': 500}))
    window = STEParametersWindow(main, score)
    assert float(window.max_freq_edit.text()) == 500
    window.close()
    assert app is not None


def test_default_upper_cutoffs_are_sampling_rate_specific():
    from hfoGUI.core.Detector import ste_default_max_freq
    assert ste_default_max_freq(250) == 123.75
    assert ste_default_max_freq(4800) == 500.0


def test_consensus_cli_default_uses_safe_band_for_all_detectors(tmp_path, monkeypatch):
    from hfoGUI import cli
    args = cli.build_parser().parse_args(['consensus-batch', '-f', 'x.eeg'])
    seen = {}
    monkeypatch.setattr(cli, '_load_and_scale_data', lambda *a: (np.zeros(2500), 250))
    monkeypatch.setattr(cli, 'consensus_detect_events', lambda *a, **kw: seen.update(kw) or np.empty((0, 2)))
    monkeypatch.setattr(cli, '_save_results', lambda events, params, *a, **kw: params)
    from pathlib import Path
    saved = cli._process_consensus_file(Path('x.eeg'), None, args)
    for key in ('hilbert', 'ste', 'mni'):
        assert seen[key + '_params']['max_freq'] == 123.75
        assert saved[key]['max_freq'] == 123.75


def test_gui_consensus_unset_bands_are_auto(tmp_path):
    from pyqtgraph.Qt import QtWidgets
    from hfoGUI.core.Score import ConsensusParametersWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    main = types.SimpleNamespace(SETTINGS_DIR=str(tmp_path))
    window = ConsensusParametersWindow(main, types.SimpleNamespace(mainWindow=main))
    assert [window.hilbert_max_freq.text(), window.ste_max_freq.text(), window.mni_max_freq.text()] == ['', '', '']
    window.close()
    assert app is not None


def test_default_consensus_runs_at_250_without_detector_failure_warning():
    import warnings
    from hfoGUI.core.Detector import consensus_detect_events
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = consensus_detect_events(np.random.default_rng(7).normal(size=2500), 250)
    assert isinstance(result, np.ndarray)
    assert not [w for w in caught if 'detector failed' in str(w.message)]


def test_consensus_rejects_explicit_invalid_ste_band():
    from hfoGUI.core.Detector import consensus_detect_events
    with pytest.raises(ValueError, match='Invalid frequency band'):
        consensus_detect_events(np.ones(2500), 250, ste_params={'min_freq': 80, 'max_freq': 125})
