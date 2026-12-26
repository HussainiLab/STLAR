"""Importing recordings of other systems (hfoGUI/core/importer.py). The Intan and NWB files are written here, sample by
sample from the format descriptions, so the expected content is known."""
import json
import struct
import sys
import time

import numpy as np
import pytest

from hfoGUI import cli
from hfoGUI.batch_status import EXIT_PARTIAL, InputError
from hfoGUI.core import importer as im
from hfoGUI.core.Tint_Matlab import ReadEEG, bits2uV, getpos

FS = 20000


def write_rhd(path, uV, start=0, ports=('A',), fs=FS, cut=0):
    """A classic .rhd file (version 3.0) of shape (channels, samples); start = sample number of the first one; cut = bytes
    missing at the end, as after a crash."""
    def text(s):
        raw = s.encode('utf-16-le')
        return struct.pack('<I', len(raw)) + raw
    per_port = len(uV) // len(ports)
    head = struct.pack('<Ihhf', 0xc6912702, 3, 0, fs) + bytes(2 + 6 * 4 + 2 + 2 * 4) + text('') * 3
    head += struct.pack('<hh', 0, 0) + text('') + struct.pack('<h', len(ports))
    for p in ports:
        head += text(f'Port {p}') + text(p) + struct.pack('<hhh', 1, per_port + 1, per_port)
        for i in range(per_port):
            head += text(f'{p}-{i:03d}') * 2 + struct.pack('<hhhh', i, i, 0, 1) + bytes(2 * 2 + 4 * 2 + 2 * 4)
        head += text(f'{p}-AUX1') * 2 + struct.pack('<hhhh', 0, 0, 1, 1) + bytes(2 * 2 + 4 * 2 + 2 * 4)
    n = uV.shape[1] // 128
    block = np.dtype([('t', '<i4', 128), ('amp', '<u2', (len(uV), 128)), ('aux', '<u2', (len(ports), 32))])
    data = np.zeros(n, block)
    data['t'] = start + np.arange(n * 128).reshape(n, 128)
    data['amp'] = np.rint(uV[:, :n * 128] / 0.195 + 32768).reshape(len(uV), n, 128).transpose(1, 0, 2)
    raw = head + data.tobytes()
    path.write_bytes(raw[:len(raw) - cut])
    return n * 128


def lfp(seconds, channels, fs=FS, bursts=(), burst_hz=160):
    """A different sine on each channel (channel i: 7 + i Hz, 100 + 50 i uV), noise, and bursts on all of them."""
    t = np.arange(int(seconds * fs)) / fs
    noise = np.random.default_rng(0).normal(0, 5, len(t))
    for b in bursts:
        noise += 150 * np.exp(-0.5 * ((t - b) / 0.02) ** 2) * np.sin(2 * np.pi * burst_hz * (t - b))
    return np.array([(100 + 50 * i) * np.sin(2 * np.pi * (7 + i) * t) + noise for i in range(channels)])


def read_uV(path):
    raw, fs = ReadEEG(str(path))
    return bits2uV(raw, str(path))[0], fs


def content(path, start_s=0.0):
    """(frequency, amplitude) of the strongest slow rhythm in an imported file."""
    x, fs = read_uV(path)
    x = x[:int(len(x) // fs * fs)]
    power = 2 * np.abs(np.fft.rfft(x)) / len(x)
    k = int(np.argmax(power))
    return k * fs / len(x), power[k]


def run(*words):
    return cli.main(cli.build_parser().parse_args([str(w) for w in words]))


# ------------------------------------------------------------------------------------------------------ Intan
def test_split_session_with_two_animals(tmp_path):
    """Two files, two ports, last block cut short, an empty last file: one session per animal, every channel in place."""
    src = tmp_path / 'day1'
    src.mkdir()
    x = lfp(24, 4)
    half = 12 * FS // 128 * 128
    write_rhd(src / 'day1_1.rhd', x[:, :half], 0, 'AB')
    write_rhd(src / 'day1_2.rhd', x[:, half:], half, 'AB', cut=100)
    (src / 'day1_3.rhd').write_bytes(b'')
    rec = im.open_recording(src)
    assert rec.channels == ['A-000', 'A-001', 'B-000', 'B-001'] and rec.groups == ['Port A', 'Port A', 'Port B', 'Port B']
    assert len(rec.parts) == 1 and rec.duration_s == pytest.approx(24, abs=0.02)
    results = im.convert(rec, tmp_path / 'out', split_groups=True)
    assert [r['set'].endswith(e) for r, e in zip(results, ('day1_PortA.set', 'day1_PortB.set'))] == [True, True]
    for port, first in (('A', 0), ('B', 2)):
        for i, ext in enumerate(('', '2')):
            for kind, rate in (('egf', 4800), ('eeg', 250)):
                path = tmp_path / 'out' / f'day1_Port{port}.{kind}{ext}'
                assert read_uV(path)[1] == rate
                hz, uV = content(path)
                assert hz == pytest.approx(7 + first + i, abs=0.1) and uV == pytest.approx(100 + 50 * (first + i), rel=0.05)
    assert sorted(p.name for p in src.iterdir()) == ['day1_1.rhd', 'day1_2.rhd', 'day1_3.rhd']


def test_interrupted_session_gives_separate_parts(tmp_path):
    src = tmp_path / 's'
    src.mkdir()
    write_rhd(src / 'a.rhd', lfp(12, 1), 0)
    write_rhd(src / 'b.rhd', lfp(15, 1), 100 * FS)
    write_rhd(src / 'c.rhd', lfp(2, 1), 200 * FS)
    results = im.convert(im.open_recording(src), tmp_path / 'out')
    assert [round(r['duration_s']) for r in results] == [12, 15]
    assert results[1]['set'].endswith('s_part2.set')
    assert any('left out' in n for n in results[0]['notes'])


def test_samples_missing_inside_a_file_are_refused(tmp_path):
    n = write_rhd(tmp_path / 'a.rhd', lfp(2, 1))
    raw = bytearray((tmp_path / 'a.rhd').read_bytes())
    size = 128 * 4 + 128 * 2 + 32 * 2
    raw[-size:-size + 512] = (np.arange(128, dtype='<i4') + n + 5000).tobytes()
    (tmp_path / 'a.rhd').write_bytes(raw)
    with pytest.raises(im.ImportFailed, match='samples are missing'):
        im.open_recording(tmp_path / 'a.rhd')


def test_events_are_found_at_their_time(tmp_path):
    """Through the command line: 160-Hz bursts at known times in an Intan file, import, Hilbert detection."""
    bursts = np.arange(5, 58, 7.3)
    write_rhd(tmp_path / 'rec.rhd', lfp(60, 1, bursts=bursts))
    assert not run('import', tmp_path / 'rec.rhd', '-o', tmp_path / 'out')
    assert not run('hilbert-batch', '-f', tmp_path / 'out' / 'rec.egf', '-o', tmp_path / 'scores')
    rows = [line.split('\t') for line in next((tmp_path / 'scores').rglob('*.txt')).read_text().splitlines()]
    a, b = (next(i for i, c in enumerate(rows[0]) if c.startswith(w)) for w in ('Start', 'Stop'))
    middles = np.array([(float(r[a]) + float(r[b])) / 2000 for r in rows[1:]])
    assert len(middles) == len(bursts) and np.abs(middles - bursts).max() < 0.01


# ------------------------------------------------------------------------------------------------- filter, rates
@pytest.mark.parametrize('fs', [1000, 1250, 2500.032, 20000, 30000.389])
def test_time_and_amplitude_are_kept(tmp_path, fs):
    """Any source rate: a 40-Hz sine comes out with the same phase and size after a minute."""
    n = int(60 * fs)
    y = (200 * np.sin(2 * np.pi * 40 * np.arange(n) / fs)).astype(np.float32)[:, None]
    rec = im.Recording('nwb', 'x', fs, ['c'], ['g'], [im.Part(0.0, n, 0)], lambda part, a, b, ch: y[a:b])
    out, rate = read_uV(im.convert(rec, tmp_path, 'x')[0]['set'].replace('.set', '.egf'))
    expected = 200 * np.sin(2 * np.pi * 40 * np.arange(len(out)) / rate)
    assert np.abs(out - expected)[2400:-4800].max() < 1


def test_slow_recordings_are_flagged(tmp_path, capsys):
    y = np.random.default_rng(0).normal(0, 50, (625 * 20, 1)).astype(np.float32)
    rec = im.Recording('nwb', 'x', 625.0, ['c'], ['g'], [im.Part(0.0, len(y), 0)], lambda part, a, b, ch: y[a:b])
    result = im.convert(rec, tmp_path, 'x')[0]
    assert any('nothing above 250 Hz' in n for n in result['notes'])
    run('hilbert-batch', '-f', tmp_path / 'x.egf', '-o', tmp_path / 's')
    assert 'without content above 250 Hz' in capsys.readouterr().err
    run('hilbert-batch', '-f', tmp_path / 'x.egf', '-o', tmp_path / 's2', '--max-freq', '200')
    assert 'without content' not in capsys.readouterr().err


def test_nothing_is_overwritten_and_cancel_leaves_nothing(tmp_path):
    write_rhd(tmp_path / 'a.rhd', lfp(12, 1))
    rec, out = im.open_recording(tmp_path / 'a.rhd'), tmp_path / 'out'
    im.convert(rec, out)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(FileExistsError):
        im.convert(rec, out)
    with pytest.raises(im.ImportCancelled):
        im.convert(rec, out, 'b', cancelled=lambda: True)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_cancel_in_the_second_part_removes_the_first(tmp_path):
    src, out = tmp_path / 's', tmp_path / 'out'
    src.mkdir()
    write_rhd(src / 'a.rhd', lfp(12, 1), 0)
    write_rhd(src / 'b.rhd', lfp(12, 1), 100 * FS)
    seen = []
    with pytest.raises(im.ImportCancelled):
        im.convert(im.open_recording(src), out, progress=lambda done, text: seen.append(text),
                   cancelled=lambda: any('part2' in text for text in seen))
    assert not list(out.iterdir())


def test_port_without_signal_does_not_stop_the_other(tmp_path):
    x = lfp(12, 2)
    x[0] = 0
    write_rhd(tmp_path / 'a.rhd', x, 0, 'AB')
    results = im.convert(im.open_recording(tmp_path / 'a.rhd'), tmp_path / 'out', split_groups=True)
    assert len(results) == 1 and results[0]['set'].endswith('a_PortB.set')
    assert any('a_PortA: the chosen channels hold no signal' in n for n in results[0]['notes'])


# ------------------------------------------------------------------------------------------------------ position
def track(n=1500):
    t = np.arange(n) / 25
    return t, 30 + 25 * np.cos(t / 3), 60 + 15 * np.sin(t / 2)


@pytest.mark.parametrize('header, scale, sep, options', [
    ('timestamp,x,y', (1, 1, 1), ',', {}),
    (None, (1, 1, 1), ' ', {}),
    ('time_ms;x_mm;y_mm', (1000, 10, 10), ';', {}),
    ('t\tx (m)\ty (m)', (1, .01, .01), '\t', {}),
    ('timestamp,x,y', (1, 4, -4), ',', dict(unit='px', ppm=400)),
])
def test_position_file(tmp_path, header, scale, sep, options):
    t, x, y = track()
    rows = [sep.join(f'{v * s:.4f}' for v, s in zip(r, scale)) for r in zip(t, x, y)]
    (tmp_path / 'p.txt').write_text('\n'.join(([header] if header else []) + rows))
    p = im.read_position(tmp_path / 'p.txt', **options)
    assert np.allclose([p.t, p.x, p.y], [t, x, y], atol=0.02)
    write_rhd(tmp_path / 'a.rhd', lfp(60, 1))
    im.convert(im.open_recording(tmp_path / 'a.rhd'), tmp_path / 'out', position=p)
    px, py, pt, _ = getpos(str(tmp_path / 'out' / 'a.pos'), 'Linear Track')
    px, py, pt = (np.ravel(v) for v in (px, py, pt))
    ok = np.isfinite(px)
    assert ok.mean() > 0.99
    for got, true in ((px, x), (py, y)):                      # STLAR centres the map; the shape, size and side must fit
        error = got[ok] - np.interp(pt[ok], t, true)
        assert np.ptp(error) < 0.5


def test_lost_tracking_stays_lost(tmp_path):
    t, x, y = track()
    rows = [f'{a},{b},{c}' if not 20 <= a < 30 else f'{a},,' for a, b, c in zip(t, x, y)]
    (tmp_path / 'a_position.csv').write_text('timestamp,x,y\n' + '\n'.join(rows))
    write_rhd(tmp_path / 'a.rhd', lfp(60, 1))
    assert not run('import', tmp_path / 'a.rhd', '-o', tmp_path / 'out')       # found beside the recording
    raw = (tmp_path / 'out' / 'a.pos').read_bytes()
    start = raw.index(b'data_start') + 10
    rows = np.frombuffer(raw[start:start + 3000 * 20], dtype=[('t', '>i4'), ('v', '>i2', 8)])
    lost = rows['v'][:, 0] == 1023
    assert lost[1010:1490].all() and not lost[:990].any() and not lost[1510:2990].any()


@pytest.mark.parametrize('text, message', [
    ('frame,x,y\n1,2,3\n2,3,4', 'video frames'),
    ('timestamp,x,y\n0,1,1\n40,2,2\n80,3,3', 'milliseconds'),
    ('0,1,2,3\n1,2,3,4', 'expected three'),
    ('timestamp,x,y\n0,1,1\n0.2,1,1\n0.1,2,2', 'back in time'),
    ('time,x_px,y_px\n0,1,1\n0.1,2,2', 'pixels per metre'),
    ('timestamp,x,y\n0,1,1\nhello,1,2', 'not a number'),
])
def test_unusable_position_files_say_why(tmp_path, text, message):
    (tmp_path / 'p.csv').write_text(text)
    with pytest.raises(im.ImportFailed, match=message):
        im.read_position(tmp_path / 'p.csv')


# ---------------------------------------------------------------------------------------------------------- NWB
def test_nwb_with_position(tmp_path):
    h5py = pytest.importorskip('h5py')
    fs, t0 = 1250.0, 100.0
    x = lfp(30, 2, fs=fs)
    t, px, py = track(700)
    with h5py.File(tmp_path / 'a.nwb', 'w') as f:
        s = f.create_group('acquisition/LFP')
        s.attrs['neurodata_type'] = 'ElectricalSeries'
        s['data'] = np.rint(x.T / 0.5).astype('i2')
        s['data'].attrs['conversion'] = 0.5e-6
        s['starting_time'] = t0
        s['starting_time'].attrs['rate'] = fs
        p = f.create_group('processing/behavior/Position/SpatialSeries')
        p.attrs['neurodata_type'] = 'SpatialSeries'
        p['data'] = np.c_[px, py] / 100
        p['data'].attrs['unit'] = 'meters'
        p['timestamps'] = t + t0
    rec = im.open_recording(tmp_path / 'a.nwb')
    assert np.allclose([rec.position.t, rec.position.x], [t, px])
    im.convert(rec, tmp_path / 'out')
    hz, uV = content(tmp_path / 'out' / 'a.egf2')
    assert hz == pytest.approx(8, abs=0.1) and uV == pytest.approx(150, rel=0.05)
    assert (tmp_path / 'out' / 'a.pos').is_file()
    assert json.loads((tmp_path / 'out' / 'a_import.json').read_text())['source_sampling_rate_hz'] == fs


# ----------------------------------------------------------------------------------------------- commands, packages
def test_missing_package_is_explained(tmp_path, monkeypatch):
    (tmp_path / 'a.nwb').write_bytes(b'\x89HDF\r\n\x1a\n')
    monkeypatch.setitem(sys.modules, 'h5py', None)
    with pytest.raises(im.MissingPackage, match='requirements-import.txt'):
        im.open_recording(tmp_path / 'a.nwb')


def test_several_recordings_with_one_failure(tmp_path):
    write_rhd(tmp_path / 'a.rhd', lfp(12, 2))
    assert run('import', tmp_path / 'a.rhd', tmp_path / 'none.rhd', '-o', tmp_path / 'out', '--channels', 1) == EXIT_PARTIAL
    assert content(tmp_path / 'out' / 'a.egf')[0] == pytest.approx(8, abs=0.1)
    with pytest.raises(InputError, match='does not exist'):
        run('import', tmp_path / 'none.rhd', '-o', tmp_path / 'out')


# ------------------------------------------------------------------------------------------------------- window
def test_import_window(tmp_path, monkeypatch):
    from test_final_review_gui import QtWidgets, app, wait  # noqa: F401
    from core.ImportWindow import CHOOSE_FILE, NO_POSITION, ImportWindow
    write_rhd(tmp_path / 'a.rhd', lfp(15, 4), 0, 'AB')
    write_rhd(tmp_path / 'b.rhd', lfp(15, 2))
    (tmp_path / 'a_position.csv').write_text('timestamp,x,y\n' + '\n'.join(f'{i / 25},{i / 10},5' for i in range(375)))
    warnings, opened = [], []
    monkeypatch.setattr(QtWidgets.QMessageBox, 'warning', staticmethod(lambda *a, **k: warnings.append(a[2])))
    qt = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def finish(w):
        end = time.monotonic() + 60
        while w._busy() and time.monotonic() < end:
            qt.processEvents()
            time.sleep(0.005)
        qt.processEvents()
    w = ImportWindow(opened.append)
    w.show()
    assert not w.import_btn.isEnabled()
    w.load(str(tmp_path / 'a.rhd'))
    finish(w)
    assert w.selected_channels() == [0, 1, 2, 3] and w.position_box.currentText() == CHOOSE_FILE
    w.out_edit.setText(str(tmp_path / 'out'))
    w.split.setChecked(True)
    w.import_btn.click()
    finish(w)
    assert not warnings and len(w.results) == 2
    w.open_btn.click()
    assert opened == [w.results[0]['set']] and (tmp_path / 'out' / 'a_PortB.pos').is_file()
    w.load(str(tmp_path / 'b.rhd'))                            # another recording: the old track must not stay selected
    finish(w)
    assert w.position_box.currentText() == NO_POSITION and not w.position_edit.text()
    w._check_all(False)
    w.import_btn.click()
    assert warnings == ['Choose at least one channel.']
    w.load(str(tmp_path / 'a_position.csv'))
    finish(w)
    assert len(warnings) == 2 and not w.import_btn.isEnabled()
    w.close()
