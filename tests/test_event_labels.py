"""Labels: an event with both rhythms gets both; spikes and muscle noise get neither."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hfoGUI.core.EventLabels import LABELS, _learn, label_events

ROOT = Path(__file__).resolve().parents[1]


def signal(fs, seed=0, seconds=60):
    """1/f background with 14 events of each kind, made without the code under test."""
    g = np.random.default_rng(seed)
    n = seconds * fs
    x = np.fft.irfft(np.fft.rfft(g.standard_normal(n)) / np.maximum(np.fft.rfftfreq(n, 1 / fs), 1) ** .5, n)
    x /= x.std()
    t = np.arange(-int(.1 * fs), int(.1 * fs)) / fs
    wave = lambda f, sd, a: a * np.exp(-(t / sd) ** 2 / 2) * np.sin(2 * np.pi * f * t + g.uniform(0, 6))
    make = {'ripple': lambda: wave(145, .018, 4), 'fast ripple': lambda: wave(340, .009, 3),
            'both': lambda: wave(145, .018, 4) + wave(340, .009, 3),
            'broadband': lambda: 9 * g.standard_normal(len(t)) * np.exp(-(t / .012) ** 2 / 2)}
    kind = np.array(list(make) * 14)
    at = np.linspace(1, seconds - 1, len(kind))
    for a, k in zip(at, kind):
        i = int(a * fs) - len(t) // 2
        x[i:i + len(t)] += make[k]()
    return x, np.c_[at - .02, at + .02] * 1000, kind


@pytest.mark.parametrize('fs', [1250, 4800])
def test_each_rhythm_gets_its_own_answer(fs):
    x, ev, kind = signal(fs)
    for band in ((100, 200), (250, 500)):
        own = np.isin(kind, ['broadband', 'both', 'ripple' if band[0] < 200 else 'fast ripple'])   # what such a detector finds
        t, info = label_events(x, fs, ev[own], band)
        for k in set(kind[own]):                                    # 14 of each; some 10% of broadband events pass by design
            assert (t['label'][kind[own] == k] == k).mean() > (.6 if k == 'broadband' else .85), (fs, band, k, info)
        assert info['n_not_judged'] == 0 and sum(info['labels'].values()) == own.sum()
        assert info['known_events']['ripple + fast ripple']['both'] > .8


def test_same_answer_twice_and_blind_to_scale():
    x, ev, _ = signal(1250)
    a, b, c = label_events(x, 1250, ev, (100, 200)), label_events(x, 1250, ev, (100, 200)), label_events(-50 * x, 1250, ev, (100, 200))
    assert (a[0]['ripple_score'] == b[0]['ripple_score']).all() and a[1] == b[1]
    assert (a[0]['label'] == c[0]['label']).mean() > .9


def test_gaps_and_limits():
    x, ev, _ = signal(1250)
    ok = np.ones(len(x), bool)
    c = int(ev[3].mean() / 1000 * 1250)
    ok[c + 40:c + 200] = False
    t, info = label_events(np.where(ok, x, 0.), 1250, ev, (100, 200), ok=ok)
    assert t['label'][3] == '' and np.isnan(t['ripple_score'][3]) and info['n_not_judged'] == 1
    with pytest.raises(ValueError, match='sampled'):
        label_events(x, 1000, ev, (100, 200))
    with pytest.raises(ValueError, match='less than 10 s'):
        label_events(x[:5000], 1250, ev, (100, 200))
    with pytest.raises(ValueError, match='no event'):
        label_events(x, 1250, [[0, 10]], (100, 200))


def test_learns_a_ring_and_adds_up_kinds():
    g = np.random.default_rng(0)
    v = g.standard_normal((900, 2))
    ring = (v ** 2).sum(1) < 1.4
    kind = np.where(ring, 0, np.where(v[:, 0] > 0, 1, 2))             # kinds 0 and 1 answer yes to the second question
    odds = _learn(v[:600], kind[:600], [(1, 1), (0, 1), (0, 0)])(v[600:])
    assert ((odds[:, 0] > 0) == ring[600:]).mean() > .92 and ((odds[:, 1] > 0) == (kind[600:] < 2)).mean() > .92
    assert LABELS[1][1] == 'both' and LABELS[0][0] == 'broadband'


def test_command_line(tmp_path):
    x, ev, kind = signal(4800, seconds=40)
    hdr = b"trial_date Wednesday, 31 Aug 2016\r\nsample_rate 4800 hz\r\nbytes_per_sample 2\r\ndata_start"
    (tmp_path / 'r.egf').write_bytes(hdr + np.clip(x * 1500, -32000, 32000).astype('<i2').tobytes() + b"\r\ndata_end\r\n")
    own = np.isin(kind, ['ripple', 'both', 'broadband'])
    pd.DataFrame(ev[own], columns=['start_ms', 'stop_ms']).to_csv(tmp_path / 'e.csv', index=False)
    pd.DataFrame({'recording': ['r.egf', 'gone.egf'], 'events': 'e.csv', 'animal': ['m1', 'm2']}).to_csv(tmp_path / 'l.csv', index=False)
    run = lambda *a: subprocess.run([sys.executable, '-m', 'stlar', 'label-events', '--band', 'ripple', '--skip-bits2uv', *map(str, a)],
                                    cwd=ROOT, capture_output=True, text=True, timeout=300)
    p = run('-f', tmp_path / 'r.egf', '--events', tmp_path / 'e.csv', '-o', tmp_path / 'a')
    assert p.returncode == 0, p.stderr
    d = pd.read_csv(tmp_path / 'a' / 'labelled_events.csv')
    assert (d.label.to_numpy() == kind[own]).mean() > .75 and (d.start_ms.diff().dropna() > 0).all()
    s = json.loads((tmp_path / 'a' / 'label_settings.json').read_text())
    assert s['recordings'][0]['band_hz'] == [100.0, 250.0]
    p = run('-f', tmp_path / 'r.egf', '--events', tmp_path / 'e.csv', '-o', tmp_path / 'a')
    assert p.returncode == 1 and 'already exists' in p.stderr
    p = run('--list', tmp_path / 'l.csv', '-o', tmp_path / 'b')
    assert p.returncode == 3 and 'gone.egf: not labelled' in p.stderr
    assert list(pd.read_csv(tmp_path / 'b' / 'label_summary.csv').animal) == ['m1']
    assert run('-f', tmp_path / 'r.egf', '-o', tmp_path / 'c').returncode != 0
