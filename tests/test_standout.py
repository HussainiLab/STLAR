"""Stand-out detector: finds oscillations, drops spikes and muscle noise, ignores loud stretches."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hfoGUI.batch_status import UsageError
from hfoGUI.core.Standout import standout_detect_events

ROOT, FS = Path(__file__).resolve().parents[1], 4800


def background(seed, seconds=40):
    g = np.random.default_rng(seed)
    n = seconds * FS
    f = np.fft.rfft(g.standard_normal(n)) / np.maximum(np.fft.rfftfreq(n, 1 / FS), 1) ** .5
    x = np.fft.irfft(f, n)
    return x / x.std(), np.arange(1.5, seconds - 1.5, 1.5) + g.uniform(-.2, .2, len(np.arange(1.5, seconds - 1.5, 1.5))), g


def add(x, times, make):
    x = x.copy()
    for t in times:
        y = make()
        i = int(t * FS) - len(y) // 2
        x[i:i + len(y)] += y
    return x


def wave(f, sd, a):
    t = np.arange(-int(4 * sd * FS), int(4 * sd * FS)) / FS
    return a * np.exp(-(t / sd) ** 2 / 2) * np.sin(2 * np.pi * f * t)


CASES = [('fast-ripple', 350, .008, 1.2), ('lec-ripple', 130, .022, 2.5), ('ca1-ripple', 160, .018, 2.5)]


def share(ev, times):
    return np.mean([((ev[:, 0] / 1000 <= t + .01) & (ev[:, 1] / 1000 >= t - .01)).any() for t in times])


@pytest.mark.parametrize('preset,f,sd,a', CASES)
def test_oscillations_are_found_and_kept(preset, f, sd, a):
    x, times, _ = background(1)
    ev, t, info = standout_detect_events(add(x, times, lambda: wave(f, sd, a)), FS, preset)
    assert share(ev[~t['broadband']], times) > .9
    assert info['noise_per_min'] < .2 * info['standing_out_per_min']
    d = np.median((ev[:, 1] - ev[:, 0])[~t['broadband']]) / 1000
    assert sd < d < 5 * sd


@pytest.mark.parametrize('preset,f,sd,a', CASES)
def test_muscle_noise_and_spikes_are_marked(preset, f, sd, a):
    x, times, g = background(2)
    n = int(.12 * FS)
    env = np.exp(-((np.arange(n) - n // 2) / FS / .016) ** 2 / 2)
    muscle = lambda: 8 * g.standard_normal(n) * env
    spike = lambda: np.r_[np.zeros(20), -80 * np.hanning(6), 25 * np.hanning(10), np.zeros(20)]
    for make in (muscle, spike):
        ev, t, _ = standout_detect_events(add(x, times, make), FS, preset, noise_check=False)
        assert share(ev, times) > .6                                 # they do stand out ...
        assert share(ev[~t['broadband']], times) < .15               # ... but are recognized


def test_loud_stretches_do_not_count():
    x, _, _ = background(3)
    loud = x.copy()
    loud[10 * FS:20 * FS] *= 4
    a, b = (len(standout_detect_events(v, FS, 'fast-ripple', noise_check=False)[0]) for v in (x, loud))
    assert b < a + 15                                                # only the two edges may add events


def test_gain_and_final_zeros_change_nothing():
    x, times, _ = background(4)
    x = add(x, times, lambda: wave(350, .008, 1.2))
    a = standout_detect_events(x, FS, 'fast-ripple', noise_check=False)[0]
    b = standout_detect_events(np.r_[x * 50, np.zeros(2 * FS)], FS, 'fast-ripple', noise_check=False)[0]
    assert abs(len(a) - len(b)) <= 2


def test_mains_hum_is_reported():
    x, _, _ = background(6)
    t = np.arange(len(x)) / FS
    assert standout_detect_events(x, FS, 'fast-ripple', noise_check=False)[2]['mains_hum_hz'] is None
    assert standout_detect_events(x + .1 * np.sin(2 * np.pi * 300.02 * t) + .1 * np.sin(2 * np.pi * 420 * t), FS, 'fast-ripple',
                                  noise_check=False)[2]['mains_hum_hz'] == 60


def test_sampling_rate_and_preset_errors():
    with pytest.raises(UsageError, match='1640'):
        standout_detect_events(np.random.default_rng(0).standard_normal(50000), 1250, 'fast-ripple')
    with pytest.raises(UsageError, match='preset'):
        standout_detect_events(np.zeros(50000), 4800, 'theta')


def test_command_line(tmp_path):
    x, times, g = background(5)
    n = int(.12 * FS)
    env = np.exp(-((np.arange(n) - n // 2) / FS / .016) ** 2 / 2)
    x = add(add(x, times[::2], lambda: wave(350, .008, 1.2)), times[1::2], lambda: 8 * g.standard_normal(n) * env)
    hdr = b"trial_date Wednesday, 31 Aug 2016\r\nsample_rate 4800 hz\r\nbytes_per_sample 2\r\ndata_start"
    (tmp_path / 'r.egf').write_bytes(hdr + np.clip(x * 2000, -32000, 32000).astype('<i2').tobytes() + b"\r\ndata_end\r\n")
    run = lambda out, *more: subprocess.run([sys.executable, '-m', 'stlar', 'standout-batch', '-f', str(tmp_path / 'r.egf'), '--preset',
                                             'fast-ripple', '-o', str(tmp_path / out), '--skip-bits2uv', *more], cwd=ROOT,
                                            capture_output=True, text=True, timeout=300)
    p, q = run('a'), run('b', '--keep-broadband')
    assert p.returncode == 0 and q.returncode == 0, p.stderr + q.stderr
    a, b = (pd.read_csv(tmp_path / k / 'r_SO.txt', sep='\t') for k in 'ab')
    assert not a['Broadband:'].any() and b['Broadband:'].any() and len(a) == (~b['Broadband:']).sum()
    e = a[['Start Time(ms):', 'Stop Time(ms):']].to_numpy()
    assert share(e, times[::2]) > .9 and share(e, times[1::2]) < .2
    s = json.loads((tmp_path / 'a' / 'r_SO_settings.json').read_text())
    assert s['preset'] == 'fast-ripple' and s['n_broadband'] > 5 and s['noise_per_min'] >= 0


def test_no_events_at_cuts():
    """A gap (clipped signal set to zero) must not make events at its edges."""
    x, _, _ = background(8)
    x, ok = x + 30, np.ones(len(x), bool)
    for t in np.arange(2, 38, 1.):
        ok[int(t * FS):int((t + .3) * FS)] = False
    ev, t, _ = standout_detect_events(np.where(ok, x, 0.), FS, 'fast-ripple', ok=ok, noise_check=False)
    edge = np.flatnonzero(np.diff(ok.astype(int))) / FS
    assert not any(np.abs(edge - p).min() < .025 for p in t['peak_s'])
