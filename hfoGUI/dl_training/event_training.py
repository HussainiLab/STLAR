"""Train the event network on scored events and test it on animals it has not seen (command: train-events).

Two kinds of scored events:
- complete: everything in a recording (or in the stretch start_s-stop_s) was scored, so what is not marked is background.
  Compared by F1, detected and scored events paired one to one.
- candidates: single events were judged Real / Not real / Unsure (scoring-page). Nothing is known about the rest of the
  recording: only the judged events and the quietest signal are used. Compared by balanced accuracy on the judged events.

Every number in the comparison is for animals that were in neither the training nor the choice of the threshold.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ..batch_status import InputError
from ..core.detection_defaults import HILBERT, STE, MNI
from .event_signal import (BANDS, auc, events_from_threshold, f1_score, match_one_to_one, network_input, overlaps,
                           size_z)

THRESHOLDS = np.round(np.arange(.05, .96, .05), 2)
SIZES = np.round(np.arange(2., 12.1, .5), 1)
ANSWERS = {'real': 1, 'yes': 1, '1': 1, '1.0': 1, 'not real': 0, 'no': 0, '0': 0, '0.0': 0, 'artifact': 0,
           'unsure': 2, '2': 2, '2.0': 2}
NET, SIZE = 'Event network', 'Size threshold (tuned)'
MIN_ANIMALS = 5                                                      # fewer cannot carry a claim of 'better'


def _column(df, *names):
    for c in df.columns:
        if str(c).strip().rstrip(':').lower() in names:
            return c
    return None


def read_events(path):
    """[start, stop] in seconds from a STLAR score file (.txt) or a CSV with start_ms and stop_ms."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Event file not found: {path}')
    df = pd.read_csv(path, sep='\t' if path.suffix.lower() in ('.txt', '.tsv') else ',')
    a, b = _column(df, 'start_ms', 'start time(ms)'), _column(df, 'stop_ms', 'stop time(ms)', 'end_ms')
    if a is None or b is None:
        raise InputError(f'{path}: needs the columns start_ms and stop_ms (or a STLAR score file)')
    burst = _column(df, 'is burst')
    if burst is not None:
        df = df[~df[burst].astype(str).str.lower().eq('true')]
    e = df[[a, b]].apply(pd.to_numeric, errors='coerce').to_numpy(float) / 1000
    if np.isnan(e).any() or (e[:, 1] < e[:, 0]).any():
        raise InputError(f'{path}: every event needs a start and a later stop')
    return e[np.argsort(e[:, 0])]


def _table(path, needed, what):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'{what} not found: {path}')
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    miss = [c for c in needed if c not in df]
    if miss:
        raise InputError(f'{path}: missing column(s) {", ".join(miss)}')
    if df.empty:
        raise InputError(f'{path} is empty')
    if 'recording' in df:
        df['recording'] = [str(p if Path(p).is_absolute() else path.parent / p) for p in df['recording'].astype(str)]
    if 'animal' in df:
        if df['animal'].isna().any():
            raise InputError(f'{path}: every row needs an animal')
        df['animal'] = df['animal'].astype(str).str.strip()
    return df


def read_candidates(scored, answers=None):
    """Judged events; repeats of the same event are used once (first answer) and give the scorer's consistency."""
    df = _table(scored, ['id', 'recording', 'animal', 'start_ms', 'stop_ms'], 'Candidate file')
    df['id'] = df['id'].astype(str)
    if df['id'].duplicated().any():
        raise InputError(f'{scored}: ids are not unique')
    if answers is not None:
        a = _table(answers, ['id', 'answer'], 'Answer file')
        a['id'] = a['id'].astype(str)
        unknown = set(a['id']) - set(df['id'])
        if unknown:
            raise InputError(f'{answers}: {len(unknown)} answers belong to no event in {scored}; are these the two files '
                             'of the same scoring page?')
        df = df.drop(columns='answer', errors='ignore').merge(a.drop_duplicates('id', keep='last')[['id', 'answer']], on='id',
                                                              how='left')
    if 'answer' not in df:
        raise InputError('candidate events need answers: give --answers, or an answer column')
    key = df['answer'].where(df['answer'].isna(), df['answer'].astype(str).str.strip().str.lower())
    df['answer'] = key.map(ANSWERS)
    bad = key.notna() & df['answer'].isna()
    if bad.any():
        raise InputError(f'unknown answer "{key[bad].iloc[0]}"; use Real, Not real or Unsure')
    df = df.dropna(subset=['answer'])
    note = None
    hidden = None
    if 'noise' in df:                                                # hidden noise: tests the scorer, is not in the recording
        fake = df[df['noise'].astype(float) == 1]
        if len(fake):
            k = int((fake['answer'] == 1).sum())
            hidden = f'called {k} of {len(fake)} hidden noise bursts real'
            if k > .2 * len(fake):
                hidden += ' (MANY: small events cannot be told from noise with these scores)'
        df = df[df['noise'].astype(float) != 1]
    if 'repeat_of' in df:
        rep = df[df['repeat_of'].notna()]
        first = df.set_index('id')['answer']
        both = rep[rep['repeat_of'].astype(str).isin(first.index)]
        if len(both):
            same = (both['answer'].to_numpy() == first.loc[both['repeat_of'].astype(str)].to_numpy()).sum()
            note = f'{same} of {len(both)} repeated events got the same answer twice'
        df = df[df['repeat_of'].isna()]
    return df.reset_index(drop=True), '; '.join(q for q in (note, hidden) if q) or None


def _record(animal, name, x, fs, band, det_hz):
    X, ok = network_input(x, fs, band)
    return {'animal': animal, 'name': name, 'x': np.asarray(x, float), 'fs': float(fs), 'X': X, 'ok': ok,
            'z': size_z(x, fs, *det_hz), 'L': np.full(X.shape[1], -1, np.int8)}


def complete_record(animal, name, x, fs, events, band, det_hz, start=None, stop=None):
    r = _record(animal, name, x, fs, band, det_hz)
    fn, total = BANDS[band]['fs'], len(x) / fs
    a = 0. if start is None or np.isnan(start) else float(start)
    b = total if stop is None or np.isnan(stop) else min(float(stop), total)
    if not 0 <= a < b:
        raise InputError(f'{name}: scored stretch {a:g}-{b:g} s is not inside the recording ({total:.0f} s)')
    if len(events) and events[:, 1].max() > total + 1:
        raise InputError(f'{name}: events go beyond the end of the recording ({total:.0f} s); is this its event file?')
    ev = events[(events[:, 1] > a) & (events[:, 0] < b)]
    i, j = int(a * fn), min(int(b * fn), r['X'].shape[1])
    r['L'][i:j] = np.where(r['ok'][i:j], 0, -1)
    for s, e in ev:
        r['L'][max(i, int(s * fn)):min(j, int(e * fn) + 1)] = 1
    r.update(kind='complete', span=(a, b), events=ev)
    return r


def candidate_record(animal, name, x, fs, rows, band, det_hz, quiet_z=1.0):
    r = _record(animal, name, x, fs, band, det_hz)
    fn, n = BANDS[band]['fs'], r['X'].shape[1]
    z = r['z'][np.minimum((np.arange(n) * fs / fn).astype(int), len(r['z']) - 1)]
    r['L'][(z < quiet_z) & (z > -9) & r['ok']] = 0
    iv = rows[['start_ms', 'stop_ms']].to_numpy(float) / 1000
    if (iv[:, 1] <= iv[:, 0]).any() or iv.min() < 0 or iv.max() > len(x) / fs:
        raise InputError(f'{name}: a judged event has no duration or lies outside the recording')
    ans = rows['answer'].to_numpy(int)
    for v in (2, 0, 1):                                              # a real event wins where two overlap
        for s, e in iv[ans == v]:
            r['L'][int(s * fn):int(e * fn) + 1] = -1 if v == 2 else v
    r.update(kind='candidates', cand=iv, answer=ans, not_real_at=(iv[ans == 0, 0] * fn).astype(int))
    return r


def _detector_events(r, det_hz):
    """Events (s) of STLAR's other detectors at their default settings, same band."""
    from ..core.Detector import consensus_detect_events, mni_detect_events, ste_detect_events
    from ..core.Score import hilbert_detect_events
    lo, hi = det_hz
    hil = dict(epoch=HILBERT['epoch_s'], sd_num=HILBERT['threshold_sd'], min_duration=HILBERT['min_duration_ms'],
               min_freq=lo, max_freq=hi, required_peak_number=HILBERT['required_peaks'],
               required_peak_sd=HILBERT['required_peak_sd'], boundary_fraction=HILBERT['boundary_percent'] / 100.)
    calls = {'Hilbert': lambda: hilbert_detect_events(r['x'].copy(), r['fs'], **hil),
             'STE': lambda: ste_detect_events(r['x'], r['fs'], threshold=STE['threshold'], min_freq=lo, max_freq=hi),
             'MNI': lambda: mni_detect_events(r['x'], r['fs'], min_freq=lo, max_freq=hi, method=MNI['method']),
             'Consensus': lambda: consensus_detect_events(r['x'], r['fs'], hilbert_params=hil,
                                                          ste_params={'threshold': STE['threshold'], 'min_freq': lo, 'max_freq': hi},
                                                          mni_params={'min_freq': lo, 'max_freq': hi})}
    out = {}
    for k, f in calls.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                out[k] = np.asarray(f(), float).reshape(-1, 2) / 1000
        except Exception as exc:                                     # one failing detector must not stop the training
            out[k] = None
            r.setdefault('failed', {})[k] = str(exc)
    return out


def _counts(r, ev):
    """Per recording: (hits, detected, scored) for complete scoring; (real called, real, not real called, not real)."""
    if r['kind'] == 'complete':
        a, b = r['span']
        ev = ev[(ev[:, 1] > a) & (ev[:, 0] < b)] if len(ev) else ev
        return np.array([match_one_to_one(ev, r['events']), len(ev), len(r['events'])], float)
    c, y = overlaps(r['cand'], ev), r['answer']
    return np.array([c[y == 1].sum(), (y == 1).sum(), c[y == 0].sum(), (y == 0).sum()], float)


def _score(c, kind):
    if kind == 'complete':
        return f1_score(*c)
    parts = ([c[0] / c[1]] if c[1] else []) + ([1 - c[2] / c[3]] if c[3] else [])
    return np.mean(parts) if len(parts) == 2 else np.nan


def _pooled(table, animals, kind):
    """Score over a set of animals. Complete: mean over animals. Candidates: pooled, since one animal has few."""
    if kind == 'complete':
        return np.nanmean([_score(table[a], kind) for a in animals])
    return _score(sum(table[a] for a in animals), kind)


def _best(tables, animals, kind):
    """The setting with the best score on these animals; ties go to the middle of the best settings."""
    s = np.array([_pooled(tables[t], animals, kind) for t in tables])
    if np.isnan(s).all():
        return list(tables)[len(s) // 2]
    k = np.flatnonzero(s >= np.nanmax(s) - 1e-9)
    return list(tables)[k[len(k) // 2]]


def _interval(tables_a, tables_b, animals, kind, n=2000, seed=0):
    """95% interval of the difference in score a - b, drawing animals."""
    g, d = np.random.default_rng(seed), []
    for _ in range(n):
        q = list(g.choice(animals, len(animals)))
        d.append(_pooled(tables_a, q, kind) - _pooled(tables_b, q, kind))
    return np.nanpercentile(d, [2.5, 97.5]) if not np.isnan(d).all() else (np.nan, np.nan)


def _chance(records, held, band, thresholds, n=20, seed=0):
    """Complete scoring: what the same detections score when the scored events are moved around in time."""
    from .event_net import events_from_probability
    g = np.random.default_rng(seed)
    out = {}
    for i, r in enumerate(records):
        a, b = r['span']
        ev = events_from_probability(held[i], band, thresholds[r['animal']], r['ok'])
        ev = ev[(ev[:, 1] > a) & (ev[:, 0] < b)] if len(ev) else ev
        c = np.zeros(3)
        for _ in range(n):
            s = a + (r['events'][:, 0] - a + g.uniform(.05, .95) * (b - a)) % (b - a)
            c += [match_one_to_one(ev, np.c_[s, s + r['events'][:, 1] - r['events'][:, 0]]), len(ev), len(r['events'])]
        out[r['animal']] = out.get(r['animal'], 0) + c / n
    return out


def noise_record(r, band, det_hz, seed=0):
    """Training record without events: noise that is loud and quiet when recording r is."""
    from .scoring_page import noise_like
    x = noise_like(r['x'], r['fs'], det_hz, np.random.default_rng(seed))
    X, _ = network_input(x, r['fs'], band)
    bursts = events_from_threshold(size_z(x, r['fs'], *det_hz), r['fs'], 3.5)
    return {'animal': r['animal'], 'noise': True, 'X': X, 'L': np.zeros(X.shape[1], np.int8),
            'not_real_at': (bursts[:, 0] * BANDS[band]['fs']).astype(int)}


def default_steps(n_events):
    return int(np.clip(6 * n_events, 300, 1200))


def train_and_compare(records, band, det_hz, steps=None, folds=5, seed=0, start=None, compare=True, say=print):
    """Returns (network, threshold, dict with 'table', 'verdict', 'per_animal', ...)."""
    from .event_net import events_from_probability, fit, probability
    kinds = {r['kind'] for r in records}
    if len(kinds) != 1:
        raise InputError('use either completely scored recordings or judged candidates in one training, not both')
    kind = kinds.pop()
    animals = sorted({r['animal'] for r in records})
    if kind == 'complete':
        n_real, n_not = sum(len(r['events']) for r in records), None
    else:
        n_real, n_not = (int(sum((r['answer'] == v).sum() for r in records)) for v in (1, 0))
        if not n_not:
            raise InputError('no event was judged Not real: the network cannot learn what to leave out')
    if not n_real:
        raise InputError('no real events to learn from')
    steps = steps or default_steps(n_real)
    res = {'kind': kind, 'animals': animals, 'n_real': n_real, 'n_not_real': n_not, 'steps': steps, 'table': None,
           'checked': len(animals) >= 2}

    say('  Making noise that follows the loudness of each recording')
    noise = [noise_record(r, band, det_hz, seed + i) for i, r in enumerate(records)]
    held = {}
    if len(animals) >= 2:
        k = min(max(2, int(folds)), len(animals))
        order = list(np.random.default_rng(seed).permutation(animals))
        for f in range(k):
            out = set(order[f::k])
            say(f'  Test {f + 1} of {k}: training without {", ".join(sorted(out))}')
            net = fit([r for r in records + noise if r['animal'] not in out], steps, seed + f, start)
            for i, r in enumerate(records):
                if r['animal'] in out:
                    held[i] = probability(net, r['X'])
    say('  Training the final network on all animals')
    final = fit(records + noise, steps, seed, start)
    if not held:
        held = {i: probability(final, r['X']) for i, r in enumerate(records)}

    zero = 3 if kind == 'complete' else 4
    net_t = {t: {a: np.zeros(zero) for a in animals} for t in THRESHOLDS}
    size_t = {t: {a: np.zeros(zero) for a in animals} for t in SIZES}
    for i, r in enumerate(records):
        for t in THRESHOLDS:
            net_t[t][r['animal']] += _counts(r, events_from_probability(held[i], band, t, r['ok']))
        for t in SIZES:
            size_t[t][r['animal']] += _counts(r, events_from_threshold(r['z'], r['fs'], t, BANDS[band]['min_ms'], 250))
    threshold = float(_best(net_t, animals, kind))
    if len(animals) < 2:
        res['verdict'] = ('NOT TESTED: all events come from one animal, so nothing is known about how the network works on '
                          'others. Score at least one more animal.')
        return final, threshold, res

    # each animal: threshold chosen on the others
    others = {a: [b for b in animals if b != a] for a in animals}
    chosen = {a: _best(net_t, others[a], kind) for a in animals}
    tabs = {NET: {a: net_t[chosen[a]][a] for a in animals},
            SIZE: {a: size_t[_best(size_t, others[a], kind)][a] for a in animals}}
    if compare:
        say('  Running Hilbert, STE, MNI and consensus on the same recordings')
        per = {}
        for r in records:
            for m, ev in _detector_events(r, det_hz).items():
                per.setdefault(m, {a: np.zeros(zero) for a in animals})
                if per[m] is not None:
                    if ev is None:
                        per[m] = None
                        say(f'  {m} is left out of the comparison ({r["failed"][m]})')
                    else:
                        per[m][r['animal']] += _counts(r, ev)
        tabs.update({m: v for m, v in per.items() if v is not None})

    rows, per_animal = [], []
    for m, t in tabs.items():
        c = sum(t.values())
        lo, hi = (np.nan, np.nan) if m == NET else _interval(tabs[NET], t, animals, kind)
        row = {'method': m, 'score': _pooled(t, animals, kind)}
        if kind == 'complete':
            row.update(found=c[0] / c[2] if c[2] else np.nan, correct=c[0] / c[1] if c[1] else np.nan)
        else:
            row.update(real_found=c[0] / c[1], not_real_accepted=c[2] / c[3])
        rows.append({**row, 'network_gain_low': lo, 'network_gain_high': hi})
        per_animal += [{'animal': a, 'method': m, 'score': _score(t[a], kind),
                        **dict(zip(('hits', 'detected', 'scored') if kind == 'complete' else
                                   ('real_found', 'real', 'not_real_accepted', 'not_real'), t[a].astype(int)))} for a in animals]
    tab = pd.DataFrame(rows)
    if kind == 'candidates':
        y, p, s = [], [], []
        for i, r in enumerate(records):
            fn = BANDS[band]['fs']
            for (a, b), v in zip(r['cand'], r['answer']):
                if v != 2:
                    y.append(v == 1)
                    p.append(held[i][int(a * fn):int(b * fn) + 1].max())
                    s.append(r['z'][int(a * r['fs']):int(b * r['fs']) + 1].max())
        res['auc'] = {NET: auc(y, p), 'Event size': auc(y, s)}
    rivals = tab[tab.method != NET].sort_values('score', ascending=False)
    best, mine = rivals.iloc[0], tab[tab.method == NET].iloc[0]
    if kind == 'complete':
        ch = _chance(records, held, band, chosen, seed=seed)
        res['chance'], above = _pooled(ch, animals, kind), _interval(tabs[NET], ch, animals, kind)[0]
    else:                                                            # calling at random gives a balanced accuracy of 0.5
        g = np.random.default_rng(seed)
        s = [_pooled(tabs[NET], list(g.choice(animals, len(animals))), kind) for _ in range(2000)]
        res['chance'], above = .5, np.nanpercentile(s, 2.5) - .5
    if not (above > 0 and mine.score - res['chance'] > .1):
        res['verdict'] = (f'NO BETTER THAN CHANCE ({mine.score:.2f}; chance {res["chance"]:.2f}): the network did not learn '
                          'these scores. Score more events, or check that the event files belong to the recordings.')
    elif len(animals) >= MIN_ANIMALS and (rivals.network_gain_low > 0).all():
        res['verdict'] = f'BETTER than every other method on animals it had not seen (closest: {best.method}).'
    elif mine.score > best.score:
        res['verdict'] = (f'NOT SHOWN to be better than {best.method}: the difference is within what the choice of animals '
                          'can produce' + ('' if len(animals) >= MIN_ANIMALS else
                                           f' (at least {MIN_ANIMALS} animals are needed to tell)') +
                          '. Score more events or more animals before preferring the network.')
    else:
        res['verdict'] = f'NOT BETTER: {best.method} did as well or better on animals the network had not seen. Use {best.method}.'
    res.update(table=tab, per_animal=pd.DataFrame(per_animal))
    return final, threshold, res


def report_text(res, band, threshold, note=None):
    kind, L = res['kind'], []
    L += [f'Event network, {band.replace("_", " ")}s', '',
          f'Scored: {res["n_real"]} real events' + ('' if res['n_not_real'] is None else f', {res["n_not_real"]} not real') +
          f', {len(res["animals"])} animal(s): {", ".join(res["animals"])}']
    if note:
        L.append(f'Scorer: {note}')
    L += [f'Threshold stored in the model: {threshold:g}', '', res['verdict'], '']
    if res['table'] is not None:
        t = res['table']
        f = lambda v: '   -' if pd.isna(v) else f'{v:.2f}'
        a, b = ('found', 'correct') if kind == 'complete' else ('real_found', 'not_real_accepted')
        head = ('F1', 'Found', 'Correct') if kind == 'complete' else ('Balanced accuracy', 'Real found', 'Not real accepted')
        L.append(f'{"Tested on unseen animals":<26}{head[0]:>18}{head[1]:>12}{head[2]:>19}   Network minus this (95%)')
        for _, r in t.sort_values('score', ascending=False).iterrows():
            gain = '' if r.method == NET else f'   {r.network_gain_low:+.2f} to {r.network_gain_high:+.2f}'
            L.append(f'{r.method:<26}{f(r.score):>18}{f(r[a]):>12}{f(r[b]):>19}{gain}')
        if 'auc' in res:
            L += ['', 'Telling real from not real (0.5 = guessing, 1 = perfect): ' +
                  ', '.join(f'{k} {v:.2f}' for k, v in res['auc'].items())]
        L += ['', f'The network by chance: {res["chance"]:.2f}. Hilbert, STE, MNI and consensus ran at their default settings. Intervals come from resampling animals.']
        if kind == 'candidates':
            L.append('Judged candidates are a selected sample: these shares are not the shares in whole recordings.')
    return '\n'.join(L) + '\n'
