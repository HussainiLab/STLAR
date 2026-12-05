"""Axona .eeg/.egf reading and bits->uV scaling (hfoGUI and spatial_mapper copies).

Pins: the file format is decided by the EXTENSION (a folder name containing 'eeg' used to make .egf
files load as 8-bit .eeg data, doubling the sample count), values match the raw bytes, a missing
data_end marker or odd byte count does not crash, and the .set gain/ADC scaling is exact.
"""
import numpy as np
import pytest

from hfoGUI.core.Tint_Matlab import ReadEEG as H_ReadEEG, bits2uV as H_bits2uV
from test_spatial_mapper import _import_spatial

_FM = _import_spatial("initialize_fMap")
_DL = _FM.grab_position_data.__globals__                 # spatial core.data_loaders
_SPATIAL_TM = _DL["bits2uV"].__globals__                  # spatial core.processors.Tint_Matlab
grab_lfp = _DL.get("grab_lfp")
S_ReadEEG, S_bits2uV = _SPATIAL_TM["ReadEEG"], _SPATIAL_TM["bits2uV"]

ADC_MV, GAIN = 1500, 4000


def _write_lfp(path, samples, fs, dtype, end_marker=True):
    hdr = (f"trial_date Thursday, 1 Sep 2016\r\nsample_rate {fs} hz\r\n"
           f"bytes_per_sample {np.dtype(dtype).itemsize}\r\ndata_start").encode()
    body = np.asarray(samples, dtype=dtype).tobytes()
    path.write_bytes(hdr + body + (b"\r\ndata_end\r\n" if end_marker else b""))


def _write_set(path, eeg_map={1: 17, 2: 5}, gains={16: GAIN, 4: 2000}):
    lines = [f"ADC_fullscale_mv {ADC_MV}"]
    lines += [f"gain_ch_{c} {g}" for c, g in gains.items()]
    lines += [f"EEG_ch_{k} {v}" for k, v in eeg_map.items()]
    lines += [f"saveEEG_ch_{k} 1" for k in eeg_map]
    path.write_text("\r\n".join(lines) + "\r\n", encoding="cp1252")


@pytest.fixture
def session(tmp_path):
    d = tmp_path / "my_eeg_data"          # folder name contains 'eeg' on purpose
    d.mkdir()
    rng = np.random.default_rng(1)
    egf = rng.integers(-30000, 30000, 4800 * 5).astype("<i2")
    eeg = rng.integers(-120, 120, 250 * 5).astype(">i1")
    _write_lfp(d / "s.egf", egf, 4800, "<i2")
    _write_lfp(d / "s.eeg", eeg, 250, ">i1")
    _write_lfp(d / "s.eeg2", eeg, 250, ">i1")
    _write_set(d / "s.set")
    return d, egf, eeg


@pytest.mark.parametrize("read", [H_ReadEEG, S_ReadEEG], ids=["hfoGUI", "spatial"])
def test_read_uses_extension_not_path(session, read):
    d, egf, eeg = session
    x, fs = read(str(d / "s.egf"))
    assert fs == 4800 and x.dtype == np.int16 and np.array_equal(x, egf)
    y, fs = read(str(d / "s.eeg"))
    assert fs == 250 and y.dtype == np.int8 and np.array_equal(y, eeg)


@pytest.mark.parametrize("read", [H_ReadEEG, S_ReadEEG], ids=["hfoGUI", "spatial"])
def test_read_without_data_end_marker(tmp_path, read):
    vals = np.arange(-50, 51, dtype="<i2")
    _write_lfp(tmp_path / "x.egf", vals, 4800, "<i2", end_marker=False)
    x, _ = read(str(tmp_path / "x.egf"))
    assert np.array_equal(x, vals)


@pytest.mark.parametrize("read", [H_ReadEEG, S_ReadEEG], ids=["hfoGUI", "spatial"])
def test_read_rejects_non_lfp_extension(tmp_path, read):
    p = tmp_path / "x.pos"
    p.write_bytes(b"data_start\x00\x00\r\ndata_end")
    with pytest.raises(ValueError):
        read(str(p))


@pytest.mark.parametrize("b2u", [H_bits2uV, S_bits2uV], ids=["hfoGUI", "spatial"])
def test_bits2uv_scaling(session, b2u):
    d, egf, eeg = session
    u, sc = b2u(egf, str(d / "s.egf"))                 # EEG_ch_1 -> channel 17 -> gain_ch_16
    assert sc == pytest.approx(ADC_MV * 1000 / (GAIN * 32768))
    assert np.allclose(u, egf * sc)
    _, sc = b2u(eeg, str(d / "s.eeg"))
    assert sc == pytest.approx(ADC_MV * 1000 / (GAIN * 128))
    _, sc = b2u(eeg, str(d / "s.eeg2"))                # EEG_ch_2 -> channel 5 -> gain_ch_4
    assert sc == pytest.approx(ADC_MV * 1000 / (2000 * 128))


def test_spatial_grab_lfp_egf_in_eeg_folder(session):
    d, egf, _ = session
    x, fs = grab_lfp(str(d / "s.egf"))
    assert fs == 1200 and len(x) == len(egf) // 4
