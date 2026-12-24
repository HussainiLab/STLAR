"""Import hygiene: no deprecation warnings from STLAR's own import machinery.

- Importing `stlar.core.X` must not replace `hfoGUI.core.X.__spec__`; otherwise relative imports inside
  hfoGUI modules warn `__package__ != __spec__.parent` (and future Python versions may fail).
- The spatial Axona reader must not import the deprecated `numpy.matlib`.
"""
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _run(code, *flags):
    return subprocess.run([sys.executable, *flags, '-c', textwrap.dedent(code)], cwd=ROOT,
                          capture_output=True, text=True)


def test_stlar_alias_keeps_real_module_spec_and_relative_imports_quiet():
    result = _run("""
        import warnings
        import numpy as np
        import stlar.core.Detector as alias
        import hfoGUI.core.Detector as real
        assert alias is real
        assert real.__spec__.name == 'hfoGUI.core.Detector', real.__spec__.name
        assert real.__spec__.parent == real.__package__ == 'hfoGUI.core'
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            real.consensus_detect_events(np.random.default_rng(0).standard_normal(4800 * 2), 4800)
        bad = [str(w.message) for w in caught if '__spec__.parent' in str(w.message)]
        assert not bad, bad
    """)
    assert result.returncode == 0, result.stdout + result.stderr


_SAME_MODULE = """
    import importlib
    import stlar
    for name in {names!r}:
        assert importlib.import_module('stlar.' + name) is importlib.import_module('hfoGUI.' + name), name
"""


def test_alias_still_shares_one_module_object():
    result = _run(_SAME_MODULE.format(names=('core.Detector', 'core.Score', 'core.Tint_Matlab')))
    assert result.returncode == 0, result.stdout + result.stderr


def test_alias_shares_the_dl_module_object():
    pytest.importorskip('torch', reason='DL extras (PyTorch) not installed')   # dl_training.model imports torch
    result = _run(_SAME_MODULE.format(names=('dl_training.model',)))
    assert result.returncode == 0, result.stdout + result.stderr


def test_spatial_tint_reader_imports_without_numpy_matlib_warning():
    path = ROOT / 'spatial_mapper' / 'src' / 'core' / 'processors' / 'Tint_Matlab.py'
    result = _run(f"""
        import importlib.util
        spec = importlib.util.spec_from_file_location('spatial_tint', r'{path}')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    """, '-W', 'error::PendingDeprecationWarning')
    assert result.returncode == 0, result.stdout + result.stderr


def _write_tetrode(path, waveforms, timestamps, timebase=96000):
    num_spikes, _, samples = waveforms.shape
    header = (f'num_spikes {num_spikes}\r\nbytes_per_timestamp 4\r\nsamples_per_spike {samples}\r\n'
              f'bytes_per_sample 1\r\ntimebase {timebase} hz\r\nduration 10\r\nsample_rate 48000 hz\r\n')
    body = b''
    for spike, stamp in zip(waveforms, timestamps):
        for channel in spike:
            body += int(stamp).to_bytes(4, 'big') + channel.astype(np.int8).tobytes()
    path.write_bytes(header.encode() + b'data_start' + body + b'\r\ndata_end\r\n')


def test_spatial_importspikes_decodes_waveforms_and_timestamps(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'spatial_tint_spikes', ROOT / 'spatial_mapper' / 'src' / 'core' / 'processors' / 'Tint_Matlab.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(3)
    waveforms = rng.integers(-128, 128, size=(3, 4, 50))
    stamps = np.array([96000, 192000, 480000])
    path = tmp_path / 'synthetic.2'
    _write_tetrode(path, waveforms, stamps)
    spikes, params = module.importspikes(str(path))
    np.testing.assert_allclose(spikes['t'].ravel(), stamps / 96000)
    for channel in range(4):
        np.testing.assert_array_equal(spikes[f'ch{channel + 1}'], waveforms[:, channel, :])
    assert params['num_spikes'] == 3 and params['samples_per_spike'] == 50
