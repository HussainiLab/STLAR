"""Event network (train-events, events-batch) and scoring-page: signal steps, labels, scoring rules and full runs."""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hfoGUI.batch_status import InputError, UsageError
from hfoGUI.dl_training import event_signal as es
from hfoGUI.dl_training import event_training as et

ROOT = Path(__file__).resolve().parents[1]
FS = 4800


def make(seed, seconds=40, n=25, f=140., gain=1.0, tail=0):
    """1/f-like noise with n bursts; returns the signal and the burst intervals in s."""
    g = np.random.default_rng(seed)
    m = int(seconds * FS)
    F = np.fft.rfft(g.standard_normal(m))
    F /= np.maximum(np.fft.rfftfreq(m, 1 / FS), 1) ** .5
    x = np.fft.irfft(F, m)
    x /= x.std()
    ev = []
    for c in np.linspace(1, seconds - 1, n) + g.uniform(-.2, .2, n):
        w = .02 * 140 / f
        t = np.arange(int((c - 3 * w) * FS), int((c + 3 * w) * FS))
        x[t] += 1.6 * np.exp(-((t / FS - c) / w) ** 2 / 2) * np.sin(2 * np.pi * f * t / FS)
        ev.append((c - 1.5 * w, c + 1.5 * w))
    return np.r_[x * gain, np.zeros(int(tail * FS))], np.array(ev)


def write_egf(path, x):
    hdr = b"trial_date Wednesday, 31 Aug 2016\r\nsample_rate 4800 hz\r\nbytes_per_sample 2\r\ndata_start"
    path.write_bytes(hdr + np.clip(x * 2000, -32000, 32000).astype("<i2").tobytes() + b"\r\ndata_end\r\n")


def run(*args):
    p = subprocess.run([sys.executable, "-m", "stlar", *map(str, args)], cwd=ROOT, capture_output=True, text=True, timeout=900)
    return p.returncode, p.stdout + p.stderr


# --- signal steps -----------------------------------------------------------------------------------------------------

def test_input_ignores_gain_and_final_zeros():
    x, _ = make(1)
    a, _ = es.network_input(x, FS, 'ripple')
    b, ok = es.network_input(np.r_[x * 37.5, np.zeros(FS * 10)], FS, 'ripple')
    n = a.shape[1] - 200                                             # the filter reaches into the last samples
    assert np.allclose(a[:, :n], b[:, :n], atol=.02)
    assert ok[:n].all() and not ok[-1250 * 9:].any()


def test_input_keeps_event_size():
    x, ev = make(2, n=1)
    big = x.copy()
    i = slice(int(ev[0, 0] * FS), int(ev[0, 1] * FS))
    big[i] *= 3
    a, b = (es.network_input(q, FS, 'ripple')[0][1] for q in (x, big))
    k = slice(int(ev[0, 0] * 1250), int(ev[0, 1] * 1250))
    assert np.abs(b[k]).max() > 2 * np.abs(a[k]).max()


def test_too_low_sampling_rate_is_refused():
    with pytest.raises(ValueError, match='3125'):
        es.network_input(np.random.default_rng(0).standard_normal(20000), 1250, 'fast_ripple')


def test_fast_ripple_looks_like_a_slower_ripple():
    """The same burst, 2.5 times faster, gives the same picture in samples: the reason one network can serve both."""
    t = np.arange(-2 * FS, 2 * FS) / FS
    r = es.network_input(np.exp(-(t / .02) ** 2 / 2) * np.sin(2 * np.pi * 140 * t) + 1e-3 * np.sin(2 * np.pi * 10 * t), FS, 'ripple')[0][1]
    q = t * 2.5
    f = es.network_input(np.exp(-(q / .02) ** 2 / 2) * np.sin(2 * np.pi * 140 * q) + 1e-3 * np.sin(2 * np.pi * 10 * q), FS, 'fast_ripple')[0][1]
    c, d = len(r) // 2, len(f) // 2
    assert np.corrcoef(np.sign(r[c - 40:c + 40]) * np.abs(r[c - 40:c + 40]) ** .5, np.sign(f[d - 40:d + 40]) * np.abs(f[d - 40:d + 40]) ** .5)[0, 1] > .95


def test_threshold_events_edges_and_limits():
    p = np.zeros(1000)
    p[100:140] = .3
    p[110:120] = .9                                                  # reaches the threshold; edges at half of it
    p[300:340] = .3                                                  # never reaches it
    p[500:502] = .9                                                  # too short
    e = es.events_from_threshold(p, 1000, .6, min_ms=10)
    assert np.allclose(e, [[.1, .14]])


def test_one_long_event_is_not_a_perfect_detector():
    scored = np.c_[np.arange(100), np.arange(100) + .05]
    assert es.match_one_to_one([[0, 100]], scored) == 1
    assert es.f1_score(1, 1, 100) < .03
    assert es.match_one_to_one(scored, scored) == 100


def test_matching_finds_the_most_pairs():
    """Against brute force on small random cases."""
    from scipy.optimize import linear_sum_assignment
    g = np.random.default_rng(0)
    for _ in range(300):
        a, b = (np.sort(g.uniform(0, 10, (g.integers(1, 7), 2)), axis=1) for _ in range(2))
        m = (a[:, None, 0] <= b[None, :, 1]) & (a[:, None, 1] >= b[None, :, 0])
        r, c = linear_sum_assignment(-m.astype(int))
        assert es.match_one_to_one(a, b) == m[r, c].sum()


def test_auc():
    assert es.auc([1, 1, 0, 0], [4, 3, 2, 1]) == 1
    assert es.auc([1, 0, 1, 0], [1, 1, 1, 1]) == .5
    assert np.isnan(es.auc([1, 1], [1, 2]))


# --- scores -> labels -------------------------------------------------------------------------------------------------

def test_complete_scoring_labels_only_the_scored_stretch():
    x, ev = make(3, tail=2)
    r = et.complete_record('a', 'r', x, FS, ev, 'ripple', (100, 250), 5, 20)
    assert (r['L'][:5 * 1250] == -1).all() and (r['L'][20 * 1250 + 1:] == -1).all()
    k = ev[(ev[:, 0] > 5) & (ev[:, 1] < 20)]
    assert all(r['L'][int(e.mean() * 1250)] == 1 for e in k)
    assert set(np.unique(r['L'])) == {-1, 0, 1}


def test_unsure_and_unjudged_events_are_not_background():
    x, ev = make(4)
    rows = pd.DataFrame({'start_ms': ev[:3, 0] * 1000, 'stop_ms': ev[:3, 1] * 1000, 'answer': [1, 0, 2]})
    r = et.candidate_record('a', 'r', x, FS, rows, 'ripple', (100, 250))
    at = lambda e: r['L'][int(e.mean() * 1250)]
    assert [at(e) for e in ev[:3]] == [1, 0, -1]
    assert all(at(e) == -1 for e in ev[3:])                          # real bursts nobody judged
    assert (r['L'] == 0).mean() > .1


def test_events_of_another_recording_are_refused():
    x, _ = make(5, seconds=10)
    with pytest.raises(InputError, match='beyond the end'):
        et.complete_record('a', 'r', x, FS, np.array([[1., 1.1], [500., 500.1]]), 'ripple', (100, 250))


def test_answers_and_repeats(tmp_path):
    pd.DataFrame({'id': list('abcd'), 'recording': 'r.egf', 'animal': 'm', 'start_ms': 1, 'stop_ms': 2,
                  'repeat_of': ['', '', 'a', 'b']}).to_csv(tmp_path / 'k.csv', index=False)
    pd.DataFrame({'id': list('abcd'), 'answer': ['Real', 'Not real', 'Real', 'Unsure']}).to_csv(tmp_path / 'a.csv', index=False)
    df, note = et.read_candidates(tmp_path / 'k.csv', tmp_path / 'a.csv')
    assert list(df.answer) == [1, 0] and note.startswith('1 of 2')
    pd.DataFrame({'id': ['zz'], 'answer': ['Real']}).to_csv(tmp_path / 'b.csv', index=False)
    with pytest.raises(InputError, match='same scoring page'):
        et.read_candidates(tmp_path / 'k.csv', tmp_path / 'b.csv')
    pd.DataFrame({'id': ['a'], 'answer': ['maybe']}).to_csv(tmp_path / 'c.csv', index=False)
    with pytest.raises(InputError, match='maybe'):
        et.read_candidates(tmp_path / 'k.csv', tmp_path / 'c.csv')


def test_hidden_noise_is_reported_and_not_trained_on(tmp_path):
    pd.DataFrame({'id': list('abcd'), 'recording': 'r.egf', 'animal': 'm', 'start_ms': 1, 'stop_ms': 2, 'noise': [0, 0, 1, 1],
                  'answer': ['Real', 'Not real', 'Real', 'Not real']}).to_csv(tmp_path / 'k.csv', index=False)
    df, note = et.read_candidates(tmp_path / 'k.csv')
    assert list(df.id) == ['a', 'b'] and note.startswith('called 1 of 2 hidden noise bursts real (MANY')


def test_noise_has_the_spectrum_but_not_the_events():
    from hfoGUI.dl_training.scoring_page import noise_like
    x, _ = make(7, n=30)
    n = noise_like(x, FS, (100, 250), np.random.default_rng(0))
    a, b = (np.abs(np.fft.rfft(v))[4000:6000].mean() for v in (x, n))
    assert abs(a / b - 1) < .1
    top = lambda v: (es.size_z(v, FS, 100, 250) > 9).sum()
    assert top(x) > 100 and top(n) < .1 * top(x)


def test_noise_is_loud_when_the_recording_is():
    from hfoGUI.dl_training.scoring_page import noise_like
    x, _ = make(9, n=1)
    x[10 * FS:20 * FS] *= 3
    n = noise_like(x, FS, (100, 250), np.random.default_rng(0))
    z = es.size_z(n, FS, 100, 250)
    assert z[11 * FS:19 * FS].mean() > z[25 * FS:].mean() + 1


def test_map_colours_mean_the_same_in_every_picture():
    """A real burst is red; noise is not, although each picture has a strongest spot."""
    import base64
    from hfoGUI.dl_training.scoring_page import candidates, noise_like
    top = lambda c: np.frombuffer(base64.b64decode(c['picture']['w']), 'u1').max()
    g = np.random.default_rng(0)
    x, _ = make(8, n=30)
    real = [top(c) for c in candidates(x, FS, (100, 250), 'ripple', 4, g) if c['size'] > 7]
    fake = [top(c) for c in candidates(noise_like(x, FS, (100, 250), g), FS, (100, 250), 'ripple', 4, g)]
    assert len(real) > 3 and len(fake) > 3
    assert np.median(real) > np.median(fake) + 40


def test_reads_stlar_score_file(tmp_path):
    p = tmp_path / 's_HIL.txt'
    p.write_text('ID#:\tStart Time(ms):\tStop Time(ms):\tIs Burst:\nA\t1000\t1050\tFalse\nB\t10\t20\tFalse\nC\t5000\t9000\tTrue\n')
    assert np.allclose(et.read_events(p), [[.01, .02], [1, 1.05]])


# --- scoring page -----------------------------------------------------------------------------------------------------

@pytest.fixture(scope='module')
def recs(tmp_path_factory):
    d = tmp_path_factory.mktemp('recs')
    rows = []
    for i in range(4):
        x, ev = make(10 + i, tail=1)
        write_egf(d / f'secretname{i}.egf', x)
        pd.DataFrame({'start_ms': ev[:, 0] * 1000, 'stop_ms': ev[:, 1] * 1000}).to_csv(d / f'ev{i}.csv', index=False)
        rows.append({'recording': f'secretname{i}.egf', 'animal': f'hiddenmouse{i}', 'events': f'ev{i}.csv'})
    pd.DataFrame(rows).to_csv(d / 'list.csv', index=False)
    return d


def test_scoring_page_is_blind_and_balanced(recs, tmp_path):
    out = tmp_path / 'page'
    code, log = run('scoring-page', '--list', recs / 'list.csv', '--band', 'ripple', '-n', 40, '--repeats', 5, '--noise', 7, '-o', out, '--skip-bits2uv')
    assert code == 0, log
    key = pd.read_csv(out / 'scoring_key.csv')
    html = (out / 'scoring_page.html').read_text(encoding='utf-8')
    assert len(key) == 52 and key.repeat_of.notna().sum() == 5 and key.noise.sum() == 7
    assert 'noise' not in html
    first = key[key.repeat_of.isna() & (key.noise == 0)]
    n = first.groupby('animal').size()
    assert len(n) == 4 and n.max() - n.min() <= 2
    items = json.loads(re.search(r'ITEMS=(\[.*?\]),KEY', html).group(1))
    assert [i['i'] for i in items] == list(key.id)
    assert set(items[0]) == {'i', 'r', 'm', 'f', 'w', 'g'}
    assert 'secretname' not in html and 'hiddenmouse' not in html and 'http' not in html
    pos = {i: k for k, i in enumerate(key.id)}
    rep = key[key.repeat_of.notna()]
    assert all(pos[a] - pos[b] >= 8 for a, b in zip(rep.id, rep.repeat_of))
    code, log = run('scoring-page', '--list', recs / 'list.csv', '--band', 'ripple', '-o', out, '--skip-bits2uv')
    assert code == 1 and 'already exists' in log


# --- network (needs PyTorch) ------------------------------------------------------------------------------------------

def test_learns_and_detects_from_the_command_line(recs, tmp_path):
    pytest.importorskip('torch')
    out = tmp_path / 'net'
    code, log = run('train-events', '--list', recs / 'list.csv', '--band', 'ripple', '-o', out, '--skip-bits2uv', '--steps', 300, '--folds', 2)
    assert code == 0, log
    t = pd.read_csv(out / 'comparison.csv').set_index('method')
    assert {'Event network', 'Size threshold (tuned)', 'Hilbert', 'STE', 'MNI', 'Consensus'} <= set(t.index)
    assert t.score['Event network'] > .8, log
    text = (out / 'comparison.txt').read_text(encoding='utf-8')
    assert re.search('BETTER|NOT SHOWN', text)

    x, ev = make(99, tail=1)                                         # an animal it has not seen
    new = tmp_path / 'new'
    new.mkdir()
    write_egf(new / 'n.egf', x)
    code, log = run('events-batch', '-f', new / 'n.egf', '--model', out / 'event_network.pt', '-o', tmp_path / 'res', '--skip-bits2uv')
    assert code == 0, log
    d = pd.read_csv(tmp_path / 'res' / 'n_NET.txt', sep='\t')
    e = d[['Start Time(ms):', 'Stop Time(ms):']].to_numpy() / 1000
    assert es.f1_score(es.match_one_to_one(e, ev), len(e), len(ev)) > .75
    assert (e[:, 1] - e[:, 0]).mean() < .1 and e.max() < 40.1
    assert json.loads((tmp_path / 'res' / 'n_NET_settings.json').read_text())['band'] == 'ripple'


def test_judged_candidates_full_circle(recs, tmp_path):
    """Page -> answers -> training, with a scorer who knows where the bursts are."""
    pytest.importorskip('torch')
    out = tmp_path / 'page'
    assert run('scoring-page', '--list', recs / 'list.csv', '--band', 'ripple', '-n', 60, '--repeats', 6, '-o', out, '--skip-bits2uv')[0] == 0
    key, ans = pd.read_csv(out / 'scoring_key.csv'), []
    for _, r in key.iterrows():
        ev = pd.read_csv(recs / f"ev{r.animal[-1]}.csv").to_numpy() / 1000
        ans.append('Real' if not r.noise and es.overlaps([[r.start_ms / 1000, r.stop_ms / 1000]], ev)[0] else 'Not real')
    pd.DataFrame({'id': key.id, 'answer': ans}).to_csv(tmp_path / 'answers.csv', index=False)
    code, log = run('train-events', '--scored', out / 'scoring_key.csv', '--answers', tmp_path / 'answers.csv', '--band', 'ripple',
                    '-o', tmp_path / 'net', '--skip-bits2uv', '--steps', 300, '--folds', 2)
    assert code == 0, log
    assert '6 of 6 repeated events' in log and 'called 0 of 20 hidden noise bursts real' in log and 'Telling real from not real' in log
    assert pd.read_csv(tmp_path / 'net' / 'comparison.csv').set_index('method').score['Event network'] > .8, log


def test_probability_does_not_depend_on_the_cuts():
    pytest.importorskip('torch')
    import torch
    from hfoGUI.dl_training.event_net import EventNet, probability
    torch.manual_seed(0)
    X = np.random.default_rng(0).standard_normal((2, 20001)).astype('f4')
    net = EventNet()
    a, b = probability(net, X), probability(net, X, chunk=3000)
    assert len(a) == 20001
    assert np.abs(a - b).max() < .02                                 # GroupNorm sees the whole piece: tiny differences remain


def test_noise_gives_a_warning_not_a_claim():
    """Scores that mean nothing must not end in BETTER."""
    pytest.importorskip('torch')
    recs, g = [], np.random.default_rng(1)
    for i in range(4):
        x, _ = make(200 + i, seconds=20, n=1)
        c = np.sort(g.uniform(1, 19, 12))
        recs.append(et.complete_record(f'm{i}', f'r{i}', x, FS, np.c_[c, c + .05], 'ripple', (100, 250)))
    _, _, res = et.train_and_compare(recs, 'ripple', (100, 250), steps=60, folds=2, say=lambda *_: None)
    assert res['verdict'].startswith('NO BETTER THAN CHANCE'), res['verdict']


def test_one_animal_is_reported_as_not_tested():
    pytest.importorskip('torch')
    x, ev = make(6, seconds=20, n=12)
    r = et.complete_record('m', 'r', x, FS, ev, 'ripple', (100, 250))
    _, t, res = et.train_and_compare([r], 'ripple', (100, 250), steps=20, say=lambda *_: None)
    assert res['verdict'].startswith('NOT TESTED') and res['table'] is None and 0 < t < 1


def test_wrong_model_file_and_options(recs, tmp_path):
    pytest.importorskip('torch')
    import torch
    torch.save({'a': 1}, tmp_path / 'x.pt')
    code, log = run('events-batch', '-f', recs / 'secretname0.egf', '--model', tmp_path / 'x.pt', '--skip-bits2uv', '-o', tmp_path / 'o')
    assert code == 1 and 'not an event network' in log
    code, log = run('train-events', '--band', 'ripple', '-o', tmp_path / 'p')
    assert code != 0 and '--list' in log
    code, log = run('train-events', '--list', tmp_path / 'none.csv', '--band', 'ripple', '-o', tmp_path / 'p')
    assert code == 1 and 'not found' in log and 'Traceback' not in log


def test_network_that_comes_with_stlar(tmp_path):
    """ca1-ripple loads by name, carries its credit and finds clear ripples."""
    from hfoGUI.cli import _trained_network
    from hfoGUI.dl_training.event_net import detect_events, load_model
    path = _trained_network('ca1-ripple')
    _, m = load_model(path)
    assert 'CC BY 4.0' in m['info']['credit'] and m['info']['tested_on_unseen_animals'] and m['band'] == 'ripple'
    fs, g = 1250, np.random.default_rng(0)
    x = np.cumsum(g.standard_normal(60 * fs))
    x = (x - np.convolve(x, np.ones(fs) / fs, 'same')) / 10 + g.standard_normal(60 * fs) * .3
    at, t = np.arange(2, 58, 2.), np.arange(-60, 60) / fs
    for a in at:
        i = int(a * fs)
        x[i - 60:i + 60] += 4 * np.exp(-(t / .02) ** 2 / 2) * np.sin(2 * np.pi * 160 * t)
    ev, _, _ = detect_events(x, fs, path)
    assert sum(((ev[:, 0] < a * 1000) & (ev[:, 1] > a * 1000)).any() for a in at) > .8 * len(at) and len(ev) < 1.5 * len(at)
    assert _trained_network('my/event_network.pt') == 'my/event_network.pt'


def test_scoring_page_highlights_the_event():
    """The highlighted part holds the event and lies in the middle of the picture."""
    from hfoGUI.dl_training.scoring_page import candidates
    fs, g = 1250, np.random.default_rng(1)
    x = g.standard_normal(60 * fs)
    at, t = np.arange(2, 58, 2.), np.arange(-60, 60) / fs
    for a in at:
        i = int(a * fs)
        x[i - 60:i + 60] += 6 * np.exp(-(t / .015) ** 2 / 2) * np.sin(2 * np.pi * 140 * t)
    c = [q for q in candidates(x, fs, (100, 160), 'ripple', 9, g) if q['size'] > 8]
    assert len(c) > 5
    for q in c:
        a, b = q['picture']['g']
        assert 0 <= a < .5 < b <= 1 and abs(a + b - 1) < .01 and .03 <= (b - a) * .2 <= .17
