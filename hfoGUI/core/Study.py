"""One command for a whole study (command: study): the same cleaning and detection for every recording, in all bands at once.

All settings come from one JSON file (hfoGUI/studies/, or your own), so a run can be repeated exactly. For each recording:

1. End padding is removed; clipped samples are left out with a margin; steady mains hum is subtracted.
2. Hilbert detection on the clean stretches, joined with short cross-fades. Events that touch a join are dropped.
3. Stand-out detection on the same clean signal (docs/STANDOUT_DETECTOR.md).
4. Every event is marked as broadband or not, and gets the animal's speed if there is a position file.

Written: events.csv, recordings.csv, animals.csv, and run.json with the settings, the versions and a checksum of every input file.
Nothing is written beside the recordings.
"""
import hashlib
import json
import multiprocessing
import platform
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, hilbert, sosfiltfilt

from ..batch_status import EXIT_NOTHING_PROCESSED, EXIT_OK, EXIT_PARTIAL, InputError, UsageError

STUDIES = Path(__file__).resolve().parents[1] / 'studies'
EVENT_COLUMNS = ['animal', 'recording', 'band', 'detector', 'start_s', 'stop_s', 'peak_s', 'broadness', 'broadband', 'speed_cm_s']
STATES = ('rest', 'wake')


def load_settings(name):
    """Settings of a built-in study (its name) or of a JSON file."""
    path = Path(name).expanduser()
    if path.suffix.lower() != '.json':
        path = STUDIES / f'{name}.json'
    if not path.is_file():
        raise UsageError(f'study: no settings {name}; built in: {", ".join(sorted(p.stem for p in STUDIES.glob("*.json")))}, '
                         'or give a .json file')
    s = json.loads(path.read_text(encoding='utf-8'))
    missing = {'signal', 'bands', 'hilbert', 'speed', 'seed'} - set(s)
    if missing:
        raise InputError(f'{path}: missing {", ".join(sorted(missing))}')
    return s


def _checksum(data):
    return hashlib.sha256(data).hexdigest()


def settings_id(settings):
    """Checksum of what changes results (not of the name or the description)."""
    s = {k: v for k, v in settings.items() if k not in ('name', 'about')}
    return _checksum(json.dumps(s, sort_keys=True).encode())[:16]


# --- signal -----------------------------------------------------------------------------------------------------------
def read_recording(path):
    """Raw samples and sampling rate. A recording that was not closed has no sample count in its header; it is read to its end."""
    from .Tint_Matlab import ReadEEG
    try:
        x, fs = ReadEEG(str(path))
        return np.asarray(x), float(fs), False
    except ValueError as e:
        if 'sample count' not in str(e) or not str(path).lower().rstrip('0123456789').endswith('.egf'):
            raise
    b = Path(path).read_bytes()
    i, j = b.find(b'data_start') + 10, b.rfind(b'\r\ndata_end')
    head = dict(q.split(None, 1) for q in b[:i].decode('latin-1').splitlines() if len(q.split(None, 1)) == 2)
    b = b[i:j if j > 0 else len(b)]
    return np.frombuffer(b[:len(b) // 2 * 2], '<i2').copy(), float(head['sample_rate'].split()[0]), True


def trim_padding(x, fs):
    """Drop the zeros at the end of the file (Axona adds about 1 s)."""
    nz = np.flatnonzero(x)
    n = nz[-1] + 1 if nz.size else 0
    return x[:n] if len(x) - n >= fs // 10 else x


def clean_stretches(x, fs, limit, margin_s, min_s):
    """[start, stop) of stretches that keep margin_s from every clipped sample and last min_s or more."""
    c, g = np.flatnonzero(np.abs(x.astype(np.int32)) >= limit), int(round(margin_s * fs))
    bad = np.zeros(len(x) + 1, np.int32)
    np.add.at(bad, np.maximum(c - g, 0), 1)
    np.add.at(bad, np.minimum(c + g + 1, len(x)), -1)
    ok = np.r_[False, np.cumsum(bad[:-1]) == 0, False]
    d = np.flatnonzero(ok[1:] != ok[:-1]).reshape(-1, 2)
    return d[d[:, 1] - d[:, 0] >= min_s * fs]


def join_stretches(x, stretches, n):
    """Stretches in a row with cross-fades of n samples, and rows (start in the result, start in x, length)."""
    w = np.sin(np.linspace(0, np.pi / 2, n)) ** 2
    out, rows, pos = [], [], 0
    for k, (s, e) in enumerate(stretches):
        y = x[s:e].astype(float)
        if k:
            out[-1][-n:] = out[-1][-n:] * (1 - w) + y[:n] * w
            y, s = y[n:], s + n
        rows.append((pos, s, len(y)))
        out.append(y)
        pos += len(y)
    return np.concatenate(out), np.array(rows)


def remove_mains(x, fs, limit, mains_hz=60, harmonics=8, window_s=5.0):
    """Subtract steady hum: sinusoids at the mains frequency and its harmonics, fitted in overlapping windows to unclipped samples.

    Only about 0.2 Hz around each harmonic is removed, so short events are left alone.
    """
    x = np.asarray(x, float)
    ok, n, size = np.abs(x) < limit, len(x), int(window_s * fs)
    m = int(min(n, 60 * fs))
    t = np.arange(m) / fs
    d = x[:m] * ok[:m]
    d = (d - d.mean()) * np.hanning(m)
    near = np.arange(mains_hz - .1, mains_hz + .1001, .01)
    f0 = near[np.argmax([sum(abs(np.dot(d, np.exp(-2j * np.pi * f * k * t))) ** 2 for k in (1, 3, 5)) for f in near])]
    t = np.arange(size) / fs
    waves = np.concatenate([np.ones((size, 1))] + [np.c_[np.cos(2 * np.pi * f0 * k * t), np.sin(2 * np.pi * f0 * k * t)]
                                                   for k in range(1, harmonics + 1)], 1)
    h = np.hanning(size + 1)[:-1]
    est, weight = np.zeros(n + 2 * size), np.zeros(n + 2 * size)
    xp, okp = np.r_[np.zeros(size), x, np.zeros(size)], np.r_[np.zeros(size, bool), ok, np.zeros(size, bool)]
    for s in range(0, n + size, size // 2):
        w = h * okp[s:s + size]
        if (w > 0).sum() < fs:
            continue
        a = waves * w[:, None]
        c = np.linalg.lstsq(a.T @ waves, a.T @ xp[s:s + size], rcond=None)[0]
        est[s:s + size] += h * (waves[:, 1:] @ c[1:])
        weight[s:s + size] += h
    return x - np.where(weight > 1e-6, est / np.maximum(weight, 1e-6), 0)[size:size + n], float(f0)


# --- one recording ----------------------------------------------------------------------------------------------------
def _hilbert_events(y, rows, data_path, set_path, band_hz, s, fs, fade):
    """Start and stop (s, in the recording) of Hilbert events in the joined clean signal."""
    from ..cli import _merge_events_25ms
    from .Score import hilbert_detect_events
    from .Tint_Matlab import bits2uV
    y, _ = bits2uV(np.clip(np.round(y), -32768, 32767), str(data_path), str(set_path))
    ev = np.asarray(hilbert_detect_events(np.asarray(y, float), fs, min_freq=float(band_hz[0]), max_freq=float(band_hz[1]),
                                          verbose=False, **s['hilbert']), float).reshape(-1, 2)
    ev = np.asarray(_merge_events_25ms(ev), float).reshape(-1, 2) if len(ev) else ev
    if len(ev) and len(rows) > 1:                                     # drop events that touch a cross-fade
        j = rows[1:, 0] / fs * 1000
        ev = ev[~((ev[:, :1] < j) & (ev[:, 1:] > j - fade / fs * 1000)).any(1)]
    q = ev / 1000 * fs
    k = np.clip(np.searchsorted(rows[:, 0], q, side='right') - 1, 0, len(rows) - 1)
    return (rows[k, 1] + q - rows[k, 0]) / fs


def analyse(job):
    """Events and clean minutes of one recording. job: animal, recording, data, set, pos (or None), settings."""
    from .Standout import _broadness, standout_detect_events
    from .animal_tracking import load_speed, speed_at_times
    s, sig, sp = job['settings'], job['settings']['signal'], job['settings']['speed']
    raw, fs, unclosed = read_recording(job['data'])
    if fs != sig['sampling_hz']:
        raise InputError(f'sampled at {fs:g} Hz, the study needs {sig["sampling_hz"]} Hz')
    x = trim_padding(raw, fs)
    st = clean_stretches(x, fs, sig['clip_limit'], sig['clip_margin_s'], sig['min_clean_stretch_s'])
    info = {'duration_s': len(x) / fs, 'clean_s': 0., 'not_closed': unclosed}
    files = {k: _checksum(Path(job[k]).read_bytes()) for k in ('data', 'set', 'pos') if job[k]}
    fade, events = int(sig['crossfade_s'] * fs), []
    if len(st):
        y, _ = remove_mains(x, fs, sig['clip_limit'], sig['mains_hz'], sig['mains_harmonics'], sig['mains_window_s'])
        joined, rows = join_stretches(y, st, fade)
        info['clean_s'] = (len(joined) - fade * (len(rows) - 1)) / fs
        ok, in_time = np.zeros(len(x), bool), np.zeros(len(x), bool)
        for a, b in st:
            ok[a:b] = True
        for _, a, n in rows:
            in_time[a:a + n] = True
        v = None
        if job['pos']:
            grid = (np.arange(int(len(x) / fs * 50)) + .5) / 50
            v = speed_at_times(*load_speed(str(job['pos']), sp['pixels_per_metre']), grid)
            clean = in_time[np.minimum((grid * fs).astype(int), len(x) - 1)]
            info['rest_s'] = (clean & (v < sp['rest_below_cm_s'])).sum() / 50
            info['wake_s'] = (clean & (v >= sp['rest_below_cm_s'])).sum() / 50
        if len(joined) >= sig['min_clean_s'] * fs:
            y = np.where(ok, y, 0.)
            for band, b in s['bands'].items():
                p = dict(b['standout'], band_hz=tuple(b['hz']))
                ev, t, _ = standout_detect_events(y, fs, params=p, ok=ok, noise_check=False, seed=s['seed'])
                found = [('standout', ev / 1000, t['peak_s'], t['broadness'])]
                h = _hilbert_events(joined, rows, job['data'], job['set'], b['hz'], s, fs, fade)
                e = gaussian_filter1d(np.abs(hilbert(sosfiltfilt(butter(4, b['hz'], 'band', fs=fs, output='sos'), y))), .004 * fs)
                r, mid = int(.015 * fs), (h.mean(1) * fs).astype(int)
                pk = np.array([max(c - r, 0) + int(np.argmax(e[max(c - r, 0):c + r])) for c in mid], int)
                found.append(('hilbert', h, pk / fs, _broadness(y, ok, fs, p, pk, np.random.default_rng(s['seed']))))
                for det, w, peak, broad in found:
                    d = pd.DataFrame({'band': band, 'detector': det, 'start_s': w[:, 0], 'stop_s': w[:, 1], 'peak_s': peak,
                                      'broadness': broad, 'broadband': broad > p['max_broadness']})
                    c = d.peak_s if det == 'standout' else d[['start_s', 'stop_s']].mean(axis=1)
                    d['speed_cm_s'] = np.nan if v is None else v[np.minimum((c * 50).astype(int), len(v) - 1)]
                    events.append(d)
    ev = pd.concat(events, ignore_index=True) if events else pd.DataFrame(columns=EVENT_COLUMNS[2:])
    ev.insert(0, 'recording', job['recording'])
    ev.insert(0, 'animal', job['animal'])
    return ev[EVENT_COLUMNS].round({'start_s': 5, 'stop_s': 5, 'peak_s': 5, 'broadness': 4, 'speed_cm_s': 3}), info, files


def _run(job):
    """Analyse and save one recording; the info file is written last, so its presence means the recording is complete."""
    try:
        ev, info, files = analyse(job)
    except Exception as e:                                            # one bad recording must not stop the study
        return f'{type(e).__name__}: {e}'
    stem = Path(job['out'])
    ev.to_csv(f'{stem}.events.csv', index=False)
    text = json.dumps(dict(info, settings_id=job['settings_id'], version=job['version'], sha256=files))
    part = Path(f'{stem}.info.part')
    part.write_text(text, encoding='utf-8')
    part.replace(f'{stem}.info.json')
    return None


def _run_apart(job):
    """_run in a process of its own: SciPy keeps large tables for every signal length, and clean signals differ in length."""
    try:
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn')) as p:
            return p.submit(_run, job).result()
    except BrokenProcessPool:
        return 'the process was stopped, most likely because memory ran out; repeat the command with fewer --jobs'


# --- the study --------------------------------------------------------------------------------------------------------
def read_list(path, root):
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f'List not found: {path}')
    d = pd.read_csv(path, encoding='utf-8-sig', dtype=str)
    d.columns = [c.strip().lower() for c in d.columns]
    d = d.rename(columns={'lfp_file': 'data_file'} if 'lfp_file' in d else {'recording': 'data_file'})
    for c in ('data_file', 'animal'):
        if c not in d or d[c].isna().any():
            raise InputError(f'{path}: every row needs {"recording (or lfp_file)" if c == "data_file" else c}')
    if d.data_file.duplicated().any():
        raise InputError(f'{path}: listed twice: {d.data_file[d.data_file.duplicated()].iloc[0]}')
    root = Path(root).expanduser() if root else path.resolve().parent
    d['data'] = [root / f for f in d.data_file]
    for c in ('set', 'pos'):
        given = d[f'{c}_file'] if f'{c}_file' in d else pd.Series(np.nan, d.index)
        d[c] = [root / g if isinstance(g, str) else p.with_suffix('.' + c) for g, p in zip(given, d.data)]
    d['pos'] = [p if p.is_file() else None for p in d.pos]
    lost = [str(p) for p in [*d.data, *d.set] if not p.is_file()]
    if lost:
        raise FileNotFoundError(f'{len(lost)} listed files not found, the first: {lost[0]}. Paths are relative to {root} (--root)')
    return d


def summarise(events, recordings, settings):
    """Events per minute of rest and of wake, one row per animal, band, detector and state."""
    sp, out = settings['speed'], []
    kinds = [('hilbert', 'all', None), ('hilbert', 'not broadband', False), ('standout', 'not broadband', False),
             ('standout', 'broadband', True)]
    e = events.assign(state=np.where(events.speed_cm_s < sp['rest_below_cm_s'], 'rest', 'wake'))[events.speed_cm_s.notna()]
    for state in STATES:
        r = recordings[recordings[f'{state}_s'] >= sp['min_state_s_per_recording']]
        for animal, q in r.groupby('animal', sort=False):
            total = q[f'{state}_s'].sum()
            if total < sp['min_state_s_per_animal']:
                continue
            w = e[(e.animal == animal) & (e.state == state) & e.recording.isin(q.recording)]
            for band in settings['bands']:
                for det, what, broad in kinds:
                    n = ((w.band == band) & (w.detector == det) & (True if broad is None else w.broadband == broad)).sum()
                    out.append({'animal': animal, 'group': q.group.iloc[0], 'state': state, 'band': band, 'detector': det,
                                'events_counted': what, 'recordings': len(q), 'minutes': total / 60, 'events': int(n),
                                'events_per_min': n / total * 60})
    return pd.DataFrame(out)


def run_study(args):
    from .version import version
    settings = load_settings(args.settings)
    d, out, sid = read_list(args.list, args.root), Path(args.output).expanduser(), settings_id(settings)
    parts = out / 'recordings'
    parts.mkdir(parents=True, exist_ok=True)
    names, jobs = [], []
    for r in d.itertuples():
        safe = ''.join(c if c.isalnum() or c in '-_.' else '_' for c in r.animal)
        stem = parts / f'{safe}__{Path(r.data).name}'
        names.append(stem)
        done = Path(f'{stem}.info.json')
        if done.exists():
            old = json.loads(done.read_text(encoding='utf-8'))
            if (old['settings_id'], old['version']) != (sid, version):
                raise UsageError(f'study: {out} holds results of other settings or another STLAR version; choose a new folder')
            continue
        jobs.append(dict(animal=r.animal, recording=r.data_file, data=r.data, set=r.set, pos=r.pos, settings=settings,
                         settings_id=sid, version=version, out=str(stem)))
    if len({str(n).casefold() for n in names}) != len(names):
        raise InputError('study: two recordings of one animal have the same file name')
    print(f'Study {settings.get("name", "")}: {len(d)} recordings, {len(d) - len(jobs)} already done')
    failed = {}
    with ThreadPoolExecutor(max(args.jobs, 1)) as pool:
        for i, (j, err) in enumerate(zip(jobs, pool.map(_run_apart, jobs)), 1):
            if err:
                failed[j['recording']] = err
            print(f'  {i}/{len(jobs)} {j["animal"]} {Path(j["data"]).name}: {err or "done"}', flush=True)
    rows, ev = [], []
    for r, stem in zip(d.itertuples(), names):
        if r.data_file in failed:
            continue
        info = json.loads(Path(f'{stem}.info.json').read_text(encoding='utf-8'))
        rows.append({'animal': r.animal, 'group': getattr(r, 'group', ''), 'recording': r.data_file,
                     **{k: info.get(k) for k in ('duration_s', 'clean_s', 'rest_s', 'wake_s', 'not_closed')},
                     'sha256': info['sha256']})
        ev.append(pd.read_csv(f'{stem}.events.csv', dtype={'animal': str}))
    if not rows:
        print('Nothing could be analysed')
        return EXIT_NOTHING_PROCESSED
    rec = pd.DataFrame(rows)
    rec[['rest_s', 'wake_s']] = rec[['rest_s', 'wake_s']].astype(float)
    ev = pd.concat([e for e in ev if len(e)] or ev[:1], ignore_index=True)
    ani = summarise(ev, rec, settings)
    ev.to_csv(out / 'events.csv', index=False)
    rec.drop(columns='sha256').to_csv(out / 'recordings.csv', index=False)
    ani.to_csv(out / 'animals.csv', index=False)
    import scipy
    (out / 'run.json').write_text(json.dumps({
        'stlar_version': version, 'settings_id': sid, 'settings': settings, 'python': platform.python_version(),
        'numpy': np.__version__, 'scipy': scipy.__version__, 'pandas': pd.__version__,
        'list': str(args.list), 'failed': failed,
        'sha256': {r['recording']: r['sha256'] for r in rows},
        'result_sha256': {f: _checksum((out / f).read_bytes()) for f in ('events.csv', 'recordings.csv', 'animals.csv')},
    }, indent=1), encoding='utf-8')
    print(f'{len(ev)} events from {len(rec)} recordings, {len(failed)} failed. Rates per animal: {out / "animals.csv"}')
    return EXIT_PARTIAL if failed else EXIT_OK

