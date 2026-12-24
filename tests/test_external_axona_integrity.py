import numpy as np
import pytest

from test_axona_io import H_ReadEEG, S_ReadEEG


@pytest.mark.parametrize('read', [H_ReadEEG, S_ReadEEG], ids=['hfoGUI', 'spatial'])
@pytest.mark.parametrize('ext,dtype', [('egf', '<i2'), ('egf3', '<i2'), ('eeg', 'i1'), ('eeg2', 'i1')])
def test_declared_count_rejects_truncation(tmp_path, read, ext, dtype):
    p = tmp_path / ('sample.' + ext)
    kind = ext[:3].upper()
    p.write_bytes((f'sample_rate 4800 Hz\r\nnum_{kind}_samples 100\r\ndata_start').encode()
                  + np.arange(20, dtype=dtype).tobytes() + b'\r\ndata_end\r\n')
    with pytest.raises(ValueError, match='sample'):
        read(p)


@pytest.mark.parametrize('read', [H_ReadEEG, S_ReadEEG], ids=['hfoGUI', 'spatial'])
def test_odd_egf_payload_rejected(tmp_path, read):
    p = tmp_path / 'sample.egf'
    p.write_bytes(b'sample_rate 4800 Hz\r\ndata_start\x01\x02\x03\r\ndata_end\r\n')
    with pytest.raises(ValueError, match='byte'):
        read(p)


@pytest.mark.parametrize('read', [H_ReadEEG, S_ReadEEG], ids=['hfoGUI', 'spatial'])
@pytest.mark.parametrize('ext,dtype', [('egf3', '<i2'), ('eeg2', 'i1')])
@pytest.mark.parametrize('declared', [True, False])
def test_valid_samples_and_embedded_sentinel(tmp_path, read, ext, dtype, declared):
    p = tmp_path / ('sample.' + ext)
    # Marker-like bytes are legitimate waveform data, not a footer.
    body = b'\x01\x02\r\ndata_end\x03\x04'
    if np.dtype(dtype).itemsize == 2 and len(body) % 2:
        body += b'\x05'
    count = len(body) // np.dtype(dtype).itemsize
    header = b'sample_rate 4800 Hz\r\n'
    if declared:
        header += f'num_{ext[:3].upper()}_samples {count}\r\n'.encode()
    p.write_bytes(header + b'data_start' + body + b'\r\ndata_end\r\n')
    x, fs = read(p)
    assert fs == 4800
    np.testing.assert_array_equal(x, np.frombuffer(body, dtype=dtype))


@pytest.mark.parametrize('read', [H_ReadEEG, S_ReadEEG], ids=['hfoGUI', 'spatial'])
def test_missing_start_rejected(tmp_path, read):
    p = tmp_path / 'sample.egf'
    p.write_bytes(b'sample_rate 4800 Hz\r\n' + b'\x01\x02' * 10)
    with pytest.raises(ValueError, match='data_start'):
        read(p)
