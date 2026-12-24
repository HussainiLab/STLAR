"""mni-batch must honour an upper band edge (2026-12: --max-freq was missing, so a 100-160 Hz MNI run was a
100 Hz high-pass that also counted 250-500 Hz events)."""
import argparse
import numpy as np
import hfoGUI.cli as cli
from hfoGUI.core.Detector import mni_detect_events


def _signal(fs=4800, dur=20.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * dur)) / fs
    x = rng.normal(0, 1.0, t.size)
    for c in (3.0, 7.0, 11.0, 15.0):                      # 350 Hz bursts only (fast-ripple band)
        m = (t >= c) & (t < c + 0.06)
        x[m] += 4 * np.sin(2 * np.pi * 350 * t[m])        # (very large bursts, e.g. 12x noise, leak through the filter skirt)
    return x, fs


def test_parser_exposes_max_freq():
    args = cli.build_parser().parse_args(['mni-batch', '-f', 'x.egf', '--min-freq', '100', '--max-freq', '160'])
    assert args.max_freq == 160.0


import pytest


@pytest.mark.parametrize('kw', [dict(method='percentile', threshold_percentile=99.0), dict(method='published')])
def test_band_limited_mni_ignores_out_of_band_bursts(kw):
    x, fs = _signal()
    hp = mni_detect_events(x, fs, min_freq=100.0, **kw)    # percentile: high-pass; published: 100-500 Hz (auto)
    bp = mni_detect_events(x, fs, min_freq=100.0, max_freq=160.0, **kw)
    centres = lambda ev: [((a + b) / 2000.0) for a, b in np.asarray(ev).reshape(-1, 2)]
    near = lambda ev: sum(any(abs(c - b - 0.03) < 0.1 for b in (3.0, 7.0, 11.0, 15.0)) for c in centres(ev))
    assert near(hp) >= 3                                  # high-pass only: the 350 Hz bursts are detected
    assert near(bp) == 0                                  # 100-160 Hz: they are not


def test_process_mni_file_passes_max_freq(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(cli, '_load_and_scale_data', lambda *a, **k: (np.zeros(4800), 4800.0))
    monkeypatch.setattr(cli, 'mni_detect_events',
                        lambda d, fs, **p: (seen.update(p), (np.zeros((0, 2)), {'band_hz': [100.0, 160.0],
                                                                              'mode': 'baseline'}))[1])
    monkeypatch.setattr(cli, '_save_results', lambda *a, **k: None)
    for method in ('published', 'percentile'):
        args = cli.build_parser().parse_args(['mni-batch', '-f', 'x.egf', '--min-freq', '100', '--max-freq', '160',
                                              '--mni-method', method])
        cli._process_mni_file(tmp_path / 'x.egf', None, args)
        assert seen['min_freq'] == 100.0 and seen['max_freq'] == 160.0 and seen['method'] == method
