"""Intan -> Tint .egf/.eeg conversion (hfoGUI.core.Intan_to_Tint and the GUI converter script).

Before 2026-12: the GUI converter's files read back at ~0.23x the true amplitude (uV written as raw
int16 while the faux .set declared gain 192), the .eeg was decimated without anti-aliasing and
quantised at ~256 uV/bit, and create_eeg_and_egf_files downsampled twice (files held ~1/6 of the
recording, almost no signal). Output files of different ports (A-000, B-000) also collided.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hfoGUI.core.Intan_to_Tint import write_tint_session, create_eeg_and_egf_files
from hfoGUI.core.Tint_Matlab import ReadEEG, bits2uV

FS_IN = 30000.0
COMP = {8: 200.0, 150: 50.0, 400: 20.0}
ROOT = Path(__file__).resolve().parents[1]


def _amp(sig, f0, fs):
    n = len(sig); w = np.hanning(n)
    F = np.abs(np.fft.rfft(sig * w)); fr = np.fft.rfftfreq(n, 1 / fs)
    i = np.argmin(np.abs(fr - f0))
    return 2 * F[i - 2:i + 3].max() / w.sum()


def _intan(dur=20.0, extra=None):
    t = np.arange(0, dur, 1 / FS_IN)
    a = sum(A * np.sin(2 * np.pi * f * t) for f, A in COMP.items())
    b = 300.0 * np.sin(2 * np.pi * 6 * t) + (extra(t) if extra else 0)
    return {'frequency_parameters': {'amplifier_sample_rate': FS_IN},
            'amplifier_channels': [{'native_channel_name': 'A-000'}, {'native_channel_name': 'B-000'}],
            'amplifier_data': np.vstack([a, b]), 't_amplifier': t}


def _read_uV(path):
    x, fs = ReadEEG(str(path))
    u, _ = bits2uV(x, str(path))
    return np.asarray(u, dtype=float), fs


@pytest.mark.parametrize("convert", ["write_tint_session", "create_eeg_and_egf_files"])
def test_amplitudes_and_duration_survive_conversion(tmp_path, convert):
    D = _intan()
    if convert == "write_tint_session":
        write_tint_session(D, "s", str(tmp_path))
    else:
        create_eeg_and_egf_files(D, "s", str(tmp_path))
    egf, fs = _read_uV(tmp_path / "s.egf")
    assert fs == 4800 and len(egf) == pytest.approx(20 * 4800, abs=2)
    mid = egf[4800:-4800]                                    # skip filter edges
    for f, A in COMP.items():
        assert _amp(mid, f, fs) == pytest.approx(A, rel=0.05), f
    eeg, fs = _read_uV(tmp_path / "s.eeg")
    assert fs == 250 and len(eeg) == pytest.approx(20 * 250, abs=1)
    assert _amp(eeg[250:-250], 8, fs) == pytest.approx(200, rel=0.05)


def test_ports_do_not_collide(tmp_path):
    write_tint_session(_intan(), "s", str(tmp_path))
    a, _ = _read_uV(tmp_path / "s.egf")
    b, _ = _read_uV(tmp_path / "s.egf2")
    assert _amp(a[4800:-4800], 8, 4800) == pytest.approx(200, rel=0.05)
    assert _amp(b[4800:-4800], 6, 4800) == pytest.approx(300, rel=0.05)


def test_eeg_is_anti_aliased(tmp_path):
    # 200 Hz on channel B would alias to 50 Hz in a 250 Hz .eeg without anti-aliasing
    D = _intan(extra=lambda t: 200.0 * np.sin(2 * np.pi * 200 * t))
    write_tint_session(D, "s", str(tmp_path))
    eeg, fs = _read_uV(tmp_path / "s.eeg2")
    assert _amp(eeg[250:-250], 50, fs) < 2.0                 # < 1% of the 200 uV tone


def test_gui_converter_script_on_bundled_rhd(tmp_path):
    src = ROOT / "hfoGUI" / "core" / "load_intan_rhd_format" / "sampledata.rhd"
    if not src.exists():
        pytest.skip("bundled sampledata.rhd not present")
    rhd = tmp_path / src.name
    shutil.copy(src, rhd)
    r = subprocess.run([sys.executable, str(ROOT / "hfoGUI" / "intan_rhd_format.py"), str(rhd)],
                       cwd=str(ROOT / "hfoGUI"), capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    out = tmp_path / rhd.stem
    egf, fs = _read_uV(out / f"{rhd.stem}.egf")
    from hfoGUI.core.load_intan_rhd_format.load_intan_rhd_format import read_rhd_data
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        D = read_rhd_data(str(rhd))
    names = [c['native_channel_name'] for c in D['amplifier_channels']]
    raw = D['amplifier_data'][names.index('A-000')]
    fs_in = D['frequency_parameters']['amplifier_sample_rate']
    from hfoGUI.core.Intan_to_Tint import intan_channel_to_lfp
    ref, _ = intan_channel_to_lfp(raw, fs_in)
    n = min(len(ref), len(egf))
    assert np.std(egf[:n]) == pytest.approx(np.std(ref[:n]), rel=0.02)
    assert np.corrcoef(egf[:n], ref[:n])[0, 1] > 0.999
