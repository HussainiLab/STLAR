"""The study command: both bands in one run, settings from a file, the same result when repeated."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hfoGUI.batch_status import UsageError
from hfoGUI.core import Study
from test_standout import FS, background, add, wave

ROOT = Path(__file__).resolve().parents[1]


def write_egf(path, x):
    head = f'trial_date 1\r\nduration {len(x) // FS}\r\nsample_rate {FS} hz\r\nnum_EGF_samples {len(x)}\r\ndata_start'
    path.write_bytes(head.encode() + np.round(x).astype('<i2').tobytes() + b'\r\ndata_end\r\n')


@pytest.fixture
def study(tmp_path):
    x, t, g = background(3)
    t = t[::2]
    x = add(add(x, t, lambda: wave(130, .022, 5)), t + .7, lambda: wave(350, .012, 2.5)) * 1000
    x += 1500 * np.sin(2 * np.pi * 60 * np.arange(len(x)) / FS)
    x[20 * FS:20 * FS + 50] = 32766                                  # a clipped stretch
    x = np.r_[x, np.zeros(FS)]                                       # Axona's padding
    (tmp_path / 'd').mkdir()
    for a in 'AB':
        write_egf(tmp_path / 'd' / f'{a}.egf', x)
        (tmp_path / 'd' / f'{a}.set').write_text('ADC_fullscale_mv 1500\r\n' + '\r\n'.join(
            f'gain_ch_{i} 5000\r\nEEG_ch_{i + 1} {i + 1}' for i in range(4)) + '\r\n')
    pd.DataFrame({'recording': ['A.egf', 'B.egf'], 'animal': ['m 1', 'm2'], 'group': ['x', 'y']}).to_csv(
        tmp_path / 'list.csv', index=False)
    return tmp_path, t


def run(tmp_path, out, *more):
    return subprocess.run([sys.executable, '-m', 'stlar', 'study', '--settings', 'lec-paper', '--list', str(tmp_path / 'list.csv'),
                           '--root', str(tmp_path / 'd'), '-o', str(tmp_path / out), *more], cwd=ROOT, capture_output=True, text=True)


def test_both_bands_repeatable_and_inputs_untouched(study):
    tmp_path, t = study
    before = {p.name: p.read_bytes() for p in (tmp_path / 'd').iterdir()}
    for out, more in (('one', []), ('two', ['--jobs', '2'])):
        r = run(tmp_path, out, *more)
        assert r.returncode == 0, r.stdout + r.stderr
    assert {p.name: p.read_bytes() for p in (tmp_path / 'd').iterdir()} == before
    a, b = (json.loads((tmp_path / o / 'run.json').read_text()) for o in ('one', 'two'))
    assert a['result_sha256'] == b['result_sha256'] and len(a['sha256']) == 2
    e = pd.read_csv(tmp_path / 'one' / 'events.csv')
    e = e[e.animal == 'm2']
    for band, at in (('ripple', t), ('fast_ripple', t + .7)):
        at = at[np.abs(at - 20) > .6]
        for det in ('hilbert', 'standout'):
            p = e[(e.band == band) & (e.detector == det)].peak_s.to_numpy()
            assert np.mean([np.abs(p - q).min() < .03 for q in at]) > .8, (band, det)
    assert not ((e.start_s < 20.01) & (e.stop_s > 20)).any()


def test_continues_and_refuses_other_settings(study):
    tmp_path, _ = study
    assert run(tmp_path, 'o').returncode == 0
    assert '2 already done' in run(tmp_path, 'o').stdout
    s = Study.load_settings('lec-paper')
    s['hilbert']['sd_num'] = 5.
    (tmp_path / 's.json').write_text(json.dumps(s))
    r = subprocess.run([sys.executable, '-m', 'stlar', 'study', '--settings', str(tmp_path / 's.json'), '--list',
                        str(tmp_path / 'list.csv'), '--root', str(tmp_path / 'd'), '-o', str(tmp_path / 'o')], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode != 0 and 'choose a new folder' in r.stderr


def test_unknown_settings():
    with pytest.raises(UsageError, match='lec-paper'):
        Study.load_settings('nope')


def test_rates_use_only_enough_clean_time():
    s = Study.load_settings('lec-paper')
    rec = pd.DataFrame({'animal': ['a', 'a', 'b'], 'group': '', 'recording': ['1', '2', '3'], 'rest_s': [600., 30., 500.],
                        'wake_s': [0., 0., 0.]})
    ev = pd.DataFrame({'animal': ['a'] * 12, 'recording': ['1'] * 10 + ['2'] * 2, 'band': 'ripple', 'detector': 'hilbert',
                       'broadband': [True] * 4 + [False] * 8, 'speed_cm_s': [1.] * 9 + [5.] + [1.] * 2})
    r = Study.summarise(ev, rec, s)
    r = r[(r.band == 'ripple') & (r.detector == 'hilbert')].set_index('events_counted')
    assert set(r.animal) == {'a'} and r.events['all'] == 9 and r.events['not broadband'] == 5
    assert r.events_per_min['all'] == pytest.approx(.9)
