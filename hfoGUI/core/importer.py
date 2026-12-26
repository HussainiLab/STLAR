"""Import recordings of other systems (Intan, SpikeGLX / Neuropixels, Open Ephys, NWB) as Axona (Tint) sessions.

One reader per recording system, then filter, resample to the two Axona rates and write .egf / .eeg / .set files that the
rest of STLAR opens like any other session. Handles sessions split over many files, recordings with interruptions, a
choice of channels, and position from a text file or the NWB file. It replaces the lab's earlier Intan-to-Tint converter
by Oliver Shetler and Andrew Aoun (2022).

    rec = open_recording(path)                 # file or folder; see `streams` for systems with several streams
    convert(rec, out_dir, name, channels=['A-003'], position=read_position('pos.csv'))

The source files are only read. Nothing here needs Qt. Extra packages: h5py for NWB, spikeinterface for SpikeGLX, Open
Ephys and Intan's newer layouts (requirements-import.txt); classic Intan .rhd files need none.
"""
import csv
import datetime
import glob
import json
import os
import re
import shutil
import struct
from collections import namedtuple
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.ndimage import map_coordinates

EGF_FS, EEG_FS, POS_FS = 4800, 250, 50
ADC_FULLSCALE_MV = 1500             # written to the .set; bits2uV uses it with the gain of each channel
BAND_EDGE_HZ = 500                  # kept unchanged up to here, removed from 750 Hz (Axona's .egf does about the same)
MIN_PART_S = 10                     # shorter pieces of an interrupted recording are left out
CHUNK_S = 20                        # seconds read at a time
LOST = 1023                         # Axona's 'no position' value
INSTALL_HINT = 'Install the import packages first:  pip install -r requirements-import.txt'

SYSTEM_NAMES = {'intan': 'Intan', 'spikeglx': 'SpikeGLX (Neuropixels)', 'openephys': 'Open Ephys', 'nwb': 'NWB'}
UNIT_CM = {'cm': 1.0, 'm': 100.0, 'mm': 0.1}


class ImportFailed(ValueError):
    """A problem the user can act on; the message says what to do."""


class NoSignal(ImportFailed):
    """Nothing but zeros on the chosen channels."""


class ImportCancelled(Exception):
    pass


class MissingPackage(ImportFailed):
    exit_code = 5                   # hfoGUI/batch_status.py: EXIT_MISSING_DEPENDENCY


Part = namedtuple('Part', 'start_s n_samples key')      # start on the recording's own clock; key: used by the reader
Position = namedtuple('Position', 't x y source notes')  # s, cm, cm (y up); NaN = lost


class Recording:
    """What every reader returns. read(part, start, stop, channels) gives uV as float32 (samples, channels)."""

    def __init__(self, system, path, fs, channels, groups, parts, read, date=None, position=None, notes=(), stream=None):
        self.system, self.path, self.fs = system, path, float(fs)
        self.channels = [str(c) for c in channels]
        self.groups = [str(g) for g in groups]           # port, shank ... of each channel
        self.parts, self.read, self.date, self.position = list(parts), read, date, position
        self.notes, self.stream = list(notes), stream
        self.limit_uV = 6380 if system == 'intan' else None                   # the Intan amplifiers stop at +-6.4 mV

    @property
    def duration_s(self):
        return sum(p.n_samples for p in self.parts) / self.fs

    @property
    def max_frequency(self):
        """Highest frequency (Hz) that survives the import."""
        return band_edges(self.fs)[0]


# ------------------------------------------------------------------------------------------------ Intan .rhd
def _rhd_header(path):
    """Header of a classic .rhd file (Intan 'RHD data file formats'): what is needed to read the amplifier channels."""
    with open(path, 'rb') as f:
        def read(fmt):
            return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))

        def text():
            length, = read('I')
            return '' if length == 0xffffffff else f.read(length).decode('utf-16-le', 'replace')
        try:
            if read('I')[0] != 0xc6912702:
                raise ImportFailed(f'{path} is not an Intan .rhd file.')
            version, (fs,) = read('hh'), read('f')
            f.seek(2 + 6 * 4 + 2 + 2 * 4, 1)               # filter, notch and impedance test settings
            for _ in range(3):
                text()                                    # notes
            temperature = read('h')[0] if version >= (1, 1) else 0
            if version >= (1, 3):
                read('h')
            if version >= (2, 0):
                text()                                    # reference channel
            counts, names = [0] * 6, []
            for _ in range(read('h')[0]):
                port, _prefix = text(), text()
                enabled, n_channels, _amplifiers = read('hhh')
                for _ in range(n_channels if enabled else 0):
                    native, custom = text(), text()
                    _order, _custom_order, kind, on = read('hhhh')
                    f.seek(2 * 2 + 4 * 2 + 2 * 4, 1)       # chip channel, board stream, spike trigger, impedance
                    if on:
                        counts[kind] += 1
                        if kind == 0:
                            names.append((native, custom, port))
            header = f.tell()
        except struct.error:
            raise ImportFailed(f'{path} ends inside its header: it holds no data.') from None
    n = 128 if version >= (2, 0) else 60
    amplifiers, aux, supply, adc, digital_in, digital_out = counts
    block = np.dtype([('t', '<i4', n), ('amp', '<u2', (amplifiers, n)), ('aux', '<u2', (aux, n // 4)),
                      ('supply', '<u2', supply), ('temperature', '<i2', temperature), ('adc', '<u2', (adc, n)),
                      ('din', '<u2', n if digital_in else 0), ('dout', '<u2', n if digital_out else 0)])
    return fs, names, block, header, n


def _open_rhd(paths, source):
    """One session of classic .rhd files. Intan starts a new file every few minutes; each has the time since the start
    of the recording. A recording that broke off leaves empty files and a last block cut short."""
    first, files, notes, empty = None, [], [], []
    for path in paths:
        if os.path.getsize(path) == 0:
            empty.append(path)
            continue
        fs, names, block, header, n = _rhd_header(path)
        if not names:
            raise ImportFailed(f'{path} has no amplifier channels.')
        blocks = (os.path.getsize(path) - header) // block.itemsize
        if not blocks:
            empty.append(path)
            continue
        if first is None:
            first = (fs, names)
        elif first != (fs, names):
            raise ImportFailed(f'{os.path.basename(path)} has other channels or another sampling rate than '
                               f'{os.path.basename(files[0][0])}: import these recordings one at a time.')
        data = np.memmap(path, block, 'r', header, (blocks,))
        t0, t1 = int(data['t'][0, 0]), int(data['t'][-1, -1]) + 1
        if t1 - t0 != blocks * n:
            raise ImportFailed(f'{os.path.basename(path)}: samples are missing inside this file (its clock runs '
                               f'{(t1 - t0) / fs:.3f} s for {blocks * n / fs:.3f} s of data). STLAR cannot place them.')
        files.append((path, t0, blocks * n, data))
    if not files:
        raise ImportFailed(f'No data in {source}: ' + ('every .rhd file is empty.' if empty else 'no .rhd files.'))
    if empty:
        notes.append(f'{len(empty)} empty file(s) skipped')
    files.sort(key=lambda f: f[1])
    fs, names = first
    n = files[0][3].dtype['t'].shape[0]
    parts, current = [], []
    for f in files:
        if current and f[1] < current[-1][1] + current[-1][2]:
            raise ImportFailed(f'{source} holds more than one recording ({os.path.basename(f[0])} and '
                               f'{os.path.basename(current[-1][0])} cover the same time). Choose the files of one.')
        if current and f[1] > current[-1][1] + current[-1][2]:
            parts.append(current)
            current = []
        current.append(f)
    parts.append(current)
    origin = files[0][1]

    def read(part, start, stop, channels):
        out = np.empty((stop - start, len(channels)), dtype=np.float32)
        offset = 0
        for _path, _t0, length, data in part.key:
            a, b = max(start - offset, 0), min(stop - offset, length)
            if a < b:
                first_block, last_block = a // n, (b - 1) // n + 1
                raw = np.asarray(data['amp'][first_block:last_block])[:, channels, :]
                raw = raw.transpose(0, 2, 1).reshape(-1, len(channels))[a - first_block * n:b - first_block * n]
                out[a + offset - start:b + offset - start] = (raw.astype(np.float32) - 32768) * np.float32(0.195)
            offset += length
        return out

    match = re.search(r'_(\d{6})_(\d{6})$', os.path.splitext(os.path.basename(files[0][0]))[0])
    date = None
    if match:
        try:
            date = datetime.datetime.strptime(''.join(match.groups()), '%y%m%d%H%M%S')
        except ValueError:
            pass
    return Recording('intan', source, fs, [x[0] for x in names], [x[2] or x[0].split('-')[0] for x in names],
                     [Part((p[0][1] - origin) / fs, sum(f[2] for f in p), p) for p in parts], read, date, notes=notes)


# ------------------------------------------------------------------------------ systems read by SpikeInterface
def _spikeinterface():
    try:
        import spikeinterface.extractors as extractors
        return extractors
    except ImportError as exc:
        raise MissingPackage(f'This recording needs the package spikeinterface. {INSTALL_HINT}') from exc


_NOT_LFP = re.compile(r'sync|nidq|ni-?daq|adc|aux|dc |stim|digital|supply|temp|event|memory|analog', re.I)
_NEO = {'spikeglx': 'spikeglx', 'openephys': 'openephysbinary', 'intan': 'intan'}


def _neo_streams(kind, path):
    extractors = _spikeinterface()
    try:
        names, ids = extractors.get_neo_streams(_NEO[kind], path)
    except ImportFailed:
        raise
    except Exception as exc:
        raise ImportFailed(f'{path} could not be read as {SYSTEM_NAMES[kind]}: {exc}') from exc
    found = [(name, i) for name, i in zip(names, ids) if not _NOT_LFP.search(name.split('#')[-1])]
    if not found:
        raise ImportFailed(f'No neural channels found in {path}.')
    # the LFP stream first: that is what STLAR analyses
    return sorted(found, key=lambda s: not re.search(r'(\.lf|lfp|\.1)$', s[0], re.I))


def _open_neo(kind, path, stream, date=None):
    extractors = _spikeinterface()
    found = _neo_streams(kind, path)
    if stream is None:
        name, stream_id = found[0]
    else:
        match = [s for s in found if s[0] == stream]
        if not match:
            raise ImportFailed(f"No stream '{stream}'. Available: {', '.join(s[0] for s in found)}")
        name, stream_id = match[0]
    reader = {'spikeglx': extractors.read_spikeglx, 'openephys': extractors.read_openephys,
              'intan': extractors.read_intan}[kind]
    notes = []
    try:
        blocks = extractors.get_neo_num_blocks(_NEO[kind], path) if kind == 'openephys' else 1
        rec = reader(path, stream_id=stream_id)
    except Exception as exc:
        raise ImportFailed(f'{path} could not be read as {SYSTEM_NAMES[kind]}: {exc}') from exc
    if blocks > 1:
        notes.append(f'{blocks} experiments in this folder: the first is imported')
    if rec.get_property('gain_to_uV') is None:
        raise ImportFailed(f'{path} does not say how many microvolts a step is; STLAR needs that.')
    ids, fs = list(rec.channel_ids), rec.get_sampling_frequency()
    group = rec.get_property('group')
    try:
        depth = rec.get_channel_locations()[:, 1]
    except Exception:
        depth = None
    labels = [str(i).split('#')[-1] for i in ids]
    if kind == 'intan':
        groups = ['Port ' + label.split('-')[0] for label in labels]
    else:
        groups = [f'Shank {g}' for g in group] if group is not None else ['Probe'] * len(ids)
    starts = [rec.get_start_time(s) or 0.0 for s in range(rec.get_num_segments())]
    parts = [Part(t - starts[0], rec.get_num_samples(s), s) for s, t in enumerate(starts)]

    def read(part, start, stop, channels):
        return np.asarray(rec.get_traces(segment_index=part.key, start_frame=start, end_frame=stop,
                                         channel_ids=[ids[c] for c in channels], return_in_uV=True), dtype=np.float32)
    out = Recording(kind, path, fs, labels, groups, parts, read, date, notes=notes, stream=name)
    out.depths = None if depth is None else [float(d) for d in depth]
    return out


# ------------------------------------------------------------------------------------------------------ NWB
def _h5py():
    try:
        import h5py
        return h5py
    except ImportError as exc:
        raise MissingPackage(f'NWB files need the package h5py. {INSTALL_HINT}') from exc


def _nwb_objects(path, kind):
    h5py = _h5py()
    try:
        h5 = h5py.File(path, 'r')
    except OSError as exc:
        raise ImportFailed(f'{path} is not a readable NWB (HDF5) file: {exc}') from exc
    found = []

    def visit(name, obj):
        if isinstance(obj, h5py.Group) and obj.attrs.get('neurodata_type') == kind and 'data' in obj:
            found.append(name)
    h5.visititems(visit)
    return h5, found


def _nwb_clock(series, n):
    """(rate, start, gaps): rate and start of a series; gaps = [(first sample after a gap, its time)]."""
    if 'starting_time' in series:
        return float(series['starting_time'].attrs['rate']), float(series['starting_time'][()]), []
    t = series['timestamps']
    step = float(np.median(np.diff(t[:min(n, 10001)])))
    gaps = []
    for a in range(0, n - 1, 1_000_000):
        block = t[a:a + 1_000_001]
        for i in np.flatnonzero(np.abs(np.diff(block) - step) > 0.5 * step):
            gaps.append((a + int(i) + 1, float(block[i + 1])))
    # the clock of the longest piece without a gap: the median step is rounded in many files
    edges = [0] + [g[0] for g in gaps] + [n]
    k = int(np.argmax(np.diff(edges)))
    a, b = edges[k], edges[k + 1] - 1
    return ((b - a) / float(t[b] - t[a]) if b > a else 1 / step), float(t[0]), gaps


def _nwb_position(h5, names):
    """The SpatialSeries that holds x and y of the animal, in cm."""
    best = [n for n in names if len(h5[n]['data'].shape) == 2 and h5[n]['data'].shape[1] >= 2]
    best.sort(key=lambda n: ('position' not in n.lower(), n))
    if not best:
        return None
    s = h5[best[0]]
    data, unit = s['data'], s['data'].attrs.get('unit', 'meters')
    unit = unit.decode() if isinstance(unit, bytes) else str(unit)
    factor = {'m': 100.0, 'meter': 100.0, 'meters': 100.0, 'metre': 100.0, 'metres': 100.0, 'cm': 1.0,
              'centimeter': 1.0, 'centimeters': 1.0, 'mm': 0.1, 'millimeters': 0.1}.get(unit.strip().lower())
    if factor is None:
        return None
    xy = np.asarray(data[:, :2], dtype=float) * float(data.attrs.get('conversion', 1.0)) * factor
    if 'timestamps' in s:
        t = np.asarray(s['timestamps'], dtype=float)
    else:
        t = float(s['starting_time'][()]) + np.arange(len(xy)) / float(s['starting_time'].attrs['rate'])
    others = f' (also in the file: {", ".join(best[1:])})' if best[1:] else ''
    return Position(t, xy[:, 0], xy[:, 1], f'{best[0]}{others}', [])


def _open_nwb(path, stream):
    h5, names = _nwb_objects(path, 'ElectricalSeries')
    if not names:
        raise ImportFailed(f'{path} has no electrical recording (ElectricalSeries).')
    names = _nwb_order(names)
    if stream is not None and stream not in names:
        raise ImportFailed(f"No series '{stream}'. Available: {', '.join(names)}")
    name = stream or names[0]
    series = h5[name]
    data = series['data']
    n, k = data.shape[0], (data.shape[1] if len(data.shape) > 1 else 1)
    fs, t0, gaps = _nwb_clock(series, n)
    scale = float(data.attrs.get('conversion', 1.0)) * np.ones(k)
    if 'channel_conversion' in series:
        scale = scale * np.asarray(series['channel_conversion'], dtype=float).reshape(-1)
    offset = float(data.attrs.get('offset', 0.0))
    electrodes = np.asarray(series['electrodes']).reshape(-1) if 'electrodes' in series else np.arange(k)
    groups = ['Electrodes'] * k
    table = h5.get('general/extracellular_ephys/electrodes')
    if table is not None and 'group_name' in table and len(electrodes) == k:
        try:
            groups = [g.decode() if isinstance(g, bytes) else str(g) for g in table['group_name'][()][electrodes]]
        except (IndexError, TypeError):
            pass
    edges = [(0, t0)] + gaps
    parts = [Part(t - t0, (edges[i + 1][0] if i + 1 < len(edges) else n) - a, a) for i, (a, t) in enumerate(edges)]

    def read(part, start, stop, channels):
        block = data[part.key + start:part.key + stop]
        block = np.asarray(block, dtype=float).reshape(stop - start, -1)[:, channels]
        return ((block * scale[channels] + offset) * 1e6).astype(np.float32)

    _h5, spatial = _nwb_objects(path, 'SpatialSeries')
    position = _nwb_position(_h5, spatial)
    if position is not None:
        position = position._replace(t=position.t - t0)
    date = None
    if 'session_start_time' in h5:
        text = np.asarray(h5['session_start_time'][()]).reshape(-1)[0]
        try:
            date = datetime.datetime.fromisoformat((text.decode() if isinstance(text, bytes) else str(text)))
        except ValueError:
            pass
    return Recording('nwb', path, fs, [f'electrode {e}' for e in electrodes] if len(electrodes) == k else
                     [f'channel {i}' for i in range(k)], groups, parts, read, date, position, stream=name)


def _nwb_order(names):
    """Recorded traces first; an LFP copy at a low rate last (it may lack the ripple bands)."""
    return sorted(names, key=lambda n: (not n.startswith('acquisition'), n))


# ------------------------------------------------------------------------------------------- choose a reader
def detect_format(path):
    """'intan', 'spikeglx', 'openephys' or 'nwb' for a file or folder, else ImportFailed."""
    if not os.path.exists(path):
        raise ImportFailed(f'{path} does not exist.')
    if os.path.isfile(path):
        name = os.path.basename(path).lower()
        if name.endswith(('.rhd', '.rhs')):
            return 'intan'
        if name.endswith('.nwb'):
            return 'nwb'
        if re.search(r'\.(ap|lf)\.(bin|meta)$', name):
            return 'spikeglx'
        if name == 'structure.oebin':
            return 'openephys'
        raise ImportFailed(f'{os.path.basename(path)}: STLAR imports Intan (.rhd, .rhs), SpikeGLX, Open Ephys (binary) '
                           'and NWB recordings.')
    names = [n.lower() for n in os.listdir(path)]
    if any(n.endswith(('.rhd', '.rhs')) for n in names):
        return 'intan'
    deep = glob.iglob(os.path.join(glob.escape(path), '**', '*'), recursive=True)
    for name in deep:
        low = os.path.basename(name).lower()
        if low == 'structure.oebin':
            return 'openephys'
        if re.search(r'\.(ap|lf)\.meta$', low):
            return 'spikeglx'
    nwb = [n for n in names if n.endswith('.nwb')]
    if nwb:
        raise ImportFailed(f'{path} is a folder with NWB files: choose one of the files.')
    raise ImportFailed(f'No Intan, SpikeGLX, Open Ephys (binary) or NWB recording found in {path}.')


def _folder_of(kind, path):
    """The folder SpikeInterface wants for a file chosen inside a recording."""
    if os.path.isdir(path):
        return path
    folder = os.path.dirname(os.path.abspath(path))
    if kind == 'openephys':                               # .../Record Node/experiment1/recording1/structure.oebin
        for _ in range(4):
            if re.match(r'record.?node', os.path.basename(folder), re.I):
                return folder
            folder = os.path.dirname(folder)
        return os.path.dirname(os.path.abspath(path))
    return folder


def streams(path):
    """Names of the recordings in `path` to choose from (e.g. the LFP and spike bands of a probe); best first."""
    kind = detect_format(path)
    if kind == 'nwb':
        h5, names = _nwb_objects(path, 'ElectricalSeries')
        h5.close()
        return _nwb_order(names)
    if kind in ('spikeglx', 'openephys'):
        return [name for name, _ in _neo_streams(kind, _folder_of(kind, path))]
    return []


def open_recording(path, stream=None):
    """Recording for a file or a folder. A folder of Intan .rhd files is one session split over files."""
    path = os.path.abspath(os.path.expanduser(str(path)))
    kind = detect_format(path)
    if kind == 'nwb':
        return _open_nwb(path, stream)
    if kind != 'intan':
        return _open_neo(kind, _folder_of(kind, path), stream)
    if os.path.isfile(path):
        files = [path]
    else:
        files = sorted(os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(('.rhd', '.rhs')))
    info = [f for f in files if os.path.basename(f).lower() in ('info.rhd', 'info.rhs')]
    if info:                                              # Intan's 'one file per signal type / channel'
        return _open_neo('intan', info[0], stream)
    if any(f.lower().endswith('.rhs') for f in files):
        if len(files) > 1:
            raise ImportFailed('Several .rhs files: STLAR joins split .rhd sessions only. Import the files one at a time.')
        return _open_neo('intan', files[0], stream)
    return _open_rhd(files, path)


def default_name(path):
    """Session name: that of the file or folder, without characters that break other programs."""
    base = os.path.basename(os.path.abspath(path))
    if os.path.isfile(path):
        base = os.path.basename(os.path.dirname(os.path.abspath(path))) if base.lower() in (
            'info.rhd', 'info.rhs', 'structure.oebin') else re.sub(r'(\.(ap|lf))?\.[^.]+$', '', base, flags=re.I)
    return re.sub(r'[^\w-]+', '_', base).strip('_') or 'recording'


# ------------------------------------------------------------------------------------------------- position
def position_beside(path):
    """<recording>_position.csv / .txt next to a recording (or inside its folder), or None."""
    path = Path(path)
    base = path.with_suffix('') if path.is_file() else path
    for candidate in (base.parent / (base.name + '_position'), *([path / 'position'] if path.is_dir() else [])):
        for ext in ('.csv', '.txt'):
            if Path(str(candidate) + ext).is_file():
                return Path(str(candidate) + ext)
    return None


def read_position(path, unit=None, ppm=None, y_down=None, time_unit=None):
    """Position from a text file with three columns: timestamp, x, y.

    timestamp: seconds from the start of the recording (0 = first LFP sample)
    x, y:      cm; y increases upwards (0,0 is a bottom-left corner). Empty or NaN = the animal was not found.
    One header line is optional; its names may carry the units: time_ms, x_mm, y_px ... Commas, semicolons, tabs or
    spaces separate the columns; lines that start with # are ignored.

    These follow NWB (SpatialSeries: seconds on the recording's clock, NaN for lost tracking); cm because STLAR shows cm.
    unit ('cm', 'm', 'mm', 'px'), ppm (pixels per metre, needed for px), y_down (camera images count y downwards;
    default for px) and time_unit ('s', 'ms') override the header.
    """
    with open(path, encoding='utf-8-sig', errors='replace', newline='') as f:
        lines = [line.strip() for line in f if line.strip() and not line.lstrip().startswith('#')]
    if not lines:
        raise ImportFailed(f'{path} is empty.')
    delimiter = next((d for d in ('\t', ';', ',') if d in lines[0]), None)
    rows = list(csv.reader(lines, delimiter=delimiter, skipinitialspace=True)) if delimiter else [r.split() for r in lines]

    def number(text):
        text = text.strip()
        return np.nan if text.lower() in ('', 'nan', 'na', 'none', 'null') else float(text)
    columns, header = (0, 1, 2), None
    try:
        [number(v) for v in rows[0]]
    except ValueError:
        header, rows = [c.strip().lower() for c in rows[0]], rows[1:]
    if header is not None:
        def find(pattern, what):
            hits = [i for i, c in enumerate(header) if re.fullmatch(pattern, c)]
            if len(hits) != 1:
                raise ImportFailed(f'{os.path.basename(path)}: expected one column for {what} in the header '
                                   f'({", ".join(header)}). Use: timestamp,x,y')
            return hits[0]
        units = r'(?:[ _]*[\(\[]?(s|sec|seconds|ms|cm|mm|m|px|pixels?)[\)\]]?)?'
        if any(re.fullmatch(r'frames?|frame[ _]?(no|number|idx|index)', c) for c in header) and not any(
                re.fullmatch(r'(t|time|times?tamps?)' + units, c) for c in header):
            raise ImportFailed(f'{os.path.basename(path)} counts video frames. Replace them by seconds from the start of '
                               'the recording (frame number / frame rate).')
        columns = (find(r'(?:t|time|times?tamps?)' + units, 'the time'), find('x' + units, 'x'), find('y' + units, 'y'))

        def unit_of(column):
            found = re.search(r'[ _\(\[](s|sec|seconds|ms|cm|mm|m|px|pixels?)[\)\]]?$', header[column])
            return found and {'sec': 's', 'seconds': 's', 'pixel': 'px', 'pixels': 'px'}.get(found.group(1), found.group(1))
        time_unit = time_unit or unit_of(columns[0])
        unit = unit or unit_of(columns[1])
    elif len(rows[0]) != 3:
        raise ImportFailed(f'{os.path.basename(path)} has {len(rows[0])} columns; expected three: timestamp, x, y.')
    try:
        values = np.array([[number(r[c]) if c < len(r) else np.nan for c in columns] for r in rows], dtype=float)
    except ValueError as exc:
        raise ImportFailed(f'{os.path.basename(path)}: not a number ({exc}).') from None
    unit, time_unit = unit or 'cm', time_unit or 's'
    values = values.reshape(-1, 3)
    values = values[np.isfinite(values[:, 0])]
    t, x, y = values.T
    if time_unit == 'ms':
        t = t / 1000
    if len(t) < 2 or not np.isfinite(x).any():
        raise ImportFailed(f'{os.path.basename(path)} has no positions.')
    if (np.diff(t) < 0).any():
        raise ImportFailed(f'{os.path.basename(path)}: the timestamps go back in time (line '
                           f'{int(np.flatnonzero(np.diff(t) < 0)[0]) + 2 + (header is not None)}).')
    step = float(np.median(np.diff(t)))
    if step > 0.5:
        raise ImportFailed(f'{os.path.basename(path)}: {step:g} s between two positions. The timestamps must be in '
                           'seconds; are these milliseconds or frame numbers?')
    if unit == 'px':
        if not ppm or ppm <= 0:
            raise ImportFailed('Positions in pixels need the pixels per metre (PPM) of the camera.')
        factor = 100.0 / ppm
    else:
        factor = UNIT_CM[unit]
    x, y = x * factor, y * factor
    if y_down if y_down is not None else unit == 'px':
        y = -y
    notes, size = [], max(np.nanmax(x) - np.nanmin(x), np.nanmax(y) - np.nanmin(y))
    if size < 5 or size > 1000:
        notes.append(f'the animal covered {size:.3g} cm: check the unit of the position file ({unit})')
    return Position(t, x, y, os.path.basename(path), notes)


def _write_pos(path, position, start_s, duration_s, header):
    """Axona .pos file (50 Hz) for the LFP from start_s to start_s + duration_s. Returns (ppm, share tracked)."""
    n = int(round(duration_s * POS_FS))
    grid = start_s + np.arange(n) / POS_FS
    ok = np.isfinite(position.x) & np.isfinite(position.y)
    t, x, y = position.t[ok], position.x[ok], position.y[ok]
    t, first = np.unique(t, return_index=True)
    x, y = x[first], y[first]
    if len(t) < 2:
        return None, 0.0
    allowed = max(0.2, 3 * float(np.median(np.diff(position.t))))          # longer gaps stay gaps
    after = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    tracked = (grid >= t[0] - 1e-6) & (grid <= t[-1] + 1e-6) & (t[after] - t[after - 1] <= allowed)
    share = float(tracked.mean()) if n else 0.0
    if not tracked.any():
        return None, 0.0
    size_cm = max(np.ptp(x), np.ptp(y), 1.0)
    ppm = max(1, int(1000 / (size_cm / 100)))             # finest scale that keeps every value below Axona's 1023
    px = np.rint((np.interp(grid, t, x) - x.min()) * ppm / 100).astype(int) + 1
    py = np.rint((y.max() - np.interp(grid, t, y)) * ppm / 100).astype(int) + 1      # Axona counts y downwards
    px[~tracked] = py[~tracked] = LOST
    rows = np.zeros(n, dtype=[('t', '>i4'), ('v', '>i2', 8)])
    rows['t'] = np.arange(n)
    rows['v'] = np.column_stack([px, py, np.full((n, 2), LOST), np.full(n, 20), np.zeros(n), np.full(n, 20), np.zeros(n)])
    right, bottom = int(px[tracked].max()), int(py[tracked].max())
    lines = header + ['num_colours 4', 'min_x 0', 'max_x 1022', 'min_y 0', 'max_y 1022', 'window_min_x 1',
                      f'window_max_x {right}', 'window_min_y 1', f'window_max_y {bottom}', 'timebase 50 hz',
                      'bytes_per_timestamp 4', f'sample_rate {POS_FS}.0 hz', 'EEG_samples_per_position 5', 'bearing_colour_1 0',
                      'pos_format t,x1,y1,x2,y2,numpix1,numpix2', 'bytes_per_coord 2', f'pixels_per_metre {ppm}',
                      f'num_pos_samples {n}', 'data_start']
    with open(path, 'wb') as f:
        f.write('\r\n'.join(lines).encode('cp1252', 'replace') + rows.tobytes() + b'\r\ndata_end\r\n')
    return ppm, share


# ----------------------------------------------------------------------------------------- filter and resample
def band_edges(fs, edge=BAND_EDGE_HZ):
    """(kept unchanged up to, removed from) in Hz for a source sampled at fs."""
    stop = min(1.5 * edge, fs / 2)
    return min(edge, 0.8 * stop), stop


class Resampler:
    """Low-pass and resample a long signal piece by piece; the pieces join without a seam.

    get(start, stop) -> (samples, channels) of the source. The filter is a linear-phase FIR (80 dB), so nothing is
    shifted in time. Rates without a small whole-number ratio (a Neuropixels clock of 30000.4 Hz) get a last, tiny
    correction by cubic interpolation, which keeps hours of recording in step with the position.
    """

    def __init__(self, get, n_in, fs_in, fs_out, keep_hz, stop_hz):
        self.get, self.n_in = get, n_in
        ratio = Fraction(fs_out / fs_in).limit_denominator(1000)
        self.up, self.down = ratio.numerator, ratio.denominator
        self.fine = fs_out / fs_in / (self.up / self.down)                # 1 for exact ratios
        if abs(self.fine - 1) * n_in / fs_in < 1e-5:                       # less than 10 us at the end
            self.fine = 1.0
        rate = fs_in * self.up
        taps, beta = signal.kaiserord(80, (stop_hz - keep_hz) / (rate / 2))
        taps |= 1
        self.h = signal.firwin(taps, (keep_hz + stop_hz) / 2, window=('kaiser', beta), fs=rate) * self.up
        self.half = taps // 2
        self.n_out = int(np.floor((n_in - 1) / fs_in * fs_out + 1e-6)) + 1

    def _plain(self, m0, m1):
        """Output samples m0..m1 at the rate fs_in * up / down."""
        pad = self.half // self.up + 1
        n0, n1 = (m0 * self.down) // self.up - pad, ((m1 - 1) * self.down) // self.up + pad + 2
        a, b = max(n0, 0), min(n1, self.n_in)
        x = np.asarray(self.get(a, b), dtype=np.float64)
        x = np.concatenate([np.repeat(x[:1], a - n0, 0), x, np.repeat(x[-1:], n1 - b, 0)])
        # sample m0 sits at m0*down in units of 1/(fs_in*up); the block starts at n0*up; `lead` lines both up
        first = m0 * self.down - n0 * self.up + self.half
        lead = -first % self.down
        out = signal.upfirdn(np.concatenate([np.zeros(lead), self.h]), x, self.up, self.down, axis=0)
        k = (first + lead) // self.down
        return out[k:k + m1 - m0]

    def block(self, m0, m1):
        if self.fine == 1:
            return self._plain(m0, m1)
        where = np.arange(m0, m1) / self.fine
        a, b = int(where[0]) - 12, int(where[-1]) + 13
        y = self._plain(a, b)
        return np.column_stack([map_coordinates(y[:, c], [where - a], order=3, mode='nearest') for c in range(y.shape[1])])


# ------------------------------------------------------------------------------------------------ write Tint files
def tint_gain_for(peak_uV, headroom=1.1):
    """Largest whole Axona gain whose full scale still holds peak_uV * headroom, so samples use their range well."""
    return max(1, int(np.floor(ADC_FULLSCALE_MV * 1000.0 / max(float(peak_uV) * headroom, 1e-3))))


def _session_header(rec, duration_s):
    date = rec.date
    return [f"trial_date {date.strftime('%A, %d %b %Y') if date else 'unknown'}",
            f"trial_time {date.strftime('%H:%M:%S') if date else 'unknown'}", 'experimenter unknown',
            f'comments Imported by STLAR from {SYSTEM_NAMES[rec.system]}', f'duration {int(round(duration_s))}',
            'sw_version 1.2.2.16', 'num_chans 1']


def _lfp_header(header, egf, n):
    if egf:
        lines = [f'sample_rate {EGF_FS} hz', 'bytes_per_sample 2', f'num_EGF_samples {n}']
    else:
        lines = [f'sample_rate {EEG_FS}.0 hz', 'EEG_samples_per_position 5', 'bytes_per_sample 1', f'num_EEG_samples {n}']
    return '\r\n'.join(header + lines + ['data_start']).encode('cp1252', 'replace')


def _write_set(path, header, gains):
    lines = header + [f'ADC_fullscale_mv {ADC_FULLSCALE_MV}'] + [f'gain_ch_{i} {g}' for i, g in enumerate(gains)]
    lines += [f'EEG_ch_{i + 1} {i + 1}' for i in range(len(gains))]
    lines += [f'saveEEG_ch_{i + 1} 1' for i in range(len(gains))]
    lines += ['This .set file was written by the STLAR importer.']
    with open(path, 'w', encoding='cp1252', errors='replace', newline='') as f:
        f.write('\r\n'.join(lines) + '\r\n')


def pick_channels(rec, wanted=None):
    """Indices for names ('A-003'), numbers counted from 0 ('5') or ranges ('0-7'); None = all."""
    if wanted is None:
        return list(range(len(rec.channels)))
    if isinstance(wanted, str):
        wanted = [w for w in wanted.split(',')]
    out = []
    for w in (str(w).strip() for w in wanted):
        if w in rec.channels:
            picked = [rec.channels.index(w)]
        elif re.fullmatch(r'\d+', w):
            picked = [int(w)]
        elif re.fullmatch(r'\d+-\d+', w):
            a, b = map(int, w.split('-'))
            picked = list(range(a, b + 1))
        elif any(g.lower() == w.lower() for g in rec.groups):
            picked = [i for i, g in enumerate(rec.groups) if g.lower() == w.lower()]
        else:
            raise ImportFailed(f"No channel '{w}'. Channels: {', '.join(rec.channels[:6])} ... {rec.channels[-1]}; "
                               f"groups: {', '.join(dict.fromkeys(rec.groups))}")
        if picked and picked[-1] >= len(rec.channels):
            raise ImportFailed(f"No channel '{w}': the recording has {len(rec.channels)} channels (0-{len(rec.channels) - 1}).")
        out += [i for i in picked if i not in out]
    if not out:
        raise ImportFailed('Choose at least one channel.')
    return out


def output_files(base, n_channels=1):
    """The files one session is written to."""
    lfp = [f"{base}.{kind}{'' if i == 0 else i + 1}" for i in range(n_channels) for kind in ('egf', 'eeg')]
    return lfp + [base + ext for ext in ('.set', '.pos', '_import.json')]


def convert(rec, out_dir, name=None, channels=None, position=None, start_s=0.0, stop_s=None, split_groups=False,
            notch_hz=None, progress=None, cancelled=None):
    """Write the recording as Axona session(s) into out_dir; returns [dict(set=path of the .set, notes=[...]), ...].

    An interrupted recording gives one session per continuous part (<name>_part1 ...): joining them would put
    everything after the interruption at the wrong time. split_groups gives one session per port / shank, for two animals
    recorded together. start_s / stop_s: seconds of the recording to import. position: a Position (default: that of an
    NWB file; False: none). notch_hz: remove mains hum (50 / 60 Hz); STLAR's own windows already do this, so the default is not to.
    progress(done 0-1, text) and cancelled() -> bool are for the GUI.
    """
    chosen = pick_channels(rec, channels)
    name = name or default_name(rec.path)
    position = rec.position if position is None else (position or None)     # False: leave out the one in the file
    if rec.fs < 2 * EEG_FS:
        raise ImportFailed(f'{rec.fs:g} Hz is too slow: STLAR needs at least {2 * EEG_FS} Hz.')
    stop_s = np.inf if stop_s is None else stop_s
    if start_s < 0 or stop_s <= start_s:
        raise ImportFailed('The part to import must start at 0 or later and end after it starts.')
    pieces, left_out = [], []
    for part in rec.parts:
        a = max(0, int(np.ceil((start_s - part.start_s) * rec.fs - 1e-6)))
        b = part.n_samples if np.isinf(stop_s) else min(part.n_samples, int((stop_s - part.start_s) * rec.fs))
        if b <= a:
            continue
        # a short piece is worth keeping only if it is all there is
        (pieces if (b - a) / rec.fs >= MIN_PART_S else left_out).append((part, a, b))
    if not pieces and left_out:
        pieces = [max(left_out, key=lambda p: p[2] - p[1])]
        left_out.remove(pieces[0])
    if not pieces:
        raise ImportFailed(f'The recording has no data between {start_s:g} and {stop_s:g} s.')
    groups = [(None, chosen)]
    if split_groups and len({rec.groups[c] for c in chosen}) > 1:
        groups = [(g, [c for c in chosen if rec.groups[c] == g]) for g in dict.fromkeys(rec.groups[c] for c in chosen)]
    jobs = []
    for g, members in groups:
        for i, piece in enumerate(pieces):
            session = name + (f"_{re.sub(r'[^A-Za-z0-9]+', '', g)}" if g else '') + (f'_part{i + 1}' if len(pieces) > 1 else '')
            jobs.append((os.path.join(out_dir, session), members, piece))
    for base, members, _piece in jobs:
        taken = [p for p in output_files(base, len(members)) if os.path.exists(p)]
        if taken:
            raise FileExistsError(f'{taken[0]} exists. Choose another name or folder; STLAR does not overwrite recordings.')
    os.makedirs(out_dir, exist_ok=True)
    seconds = sum((b - a) / rec.fs * len(m) for _b, m, (_p, a, b) in jobs)
    needed = seconds * (EGF_FS * 2 + EEG_FS) + max((b - a) / rec.fs * len(m) for _b, m, (_p, a, b) in jobs) * EGF_FS * 4
    if shutil.disk_usage(out_dir).free < 1.05 * needed:
        raise ImportFailed(f'{out_dir} has too little space: about {needed / 1e9:.1f} GB are needed.')

    shared = list(rec.notes)
    if len(rec.parts) > 1:
        shared.append(f'the recording was interrupted: {len(rec.parts)} separate parts')
    if left_out:
        shared.append(f'{len(left_out)} part(s) shorter than {MIN_PART_S} s left out (at ' +
                      ', '.join(f'{(p.start_s + a / rec.fs) / 60:.1f} min' for p, a, _b in left_out) + ')')
    if rec.max_frequency < BAND_EDGE_HZ:
        shared.append(f'recorded at {rec.fs:g} Hz: it holds nothing above {rec.max_frequency:.0f} Hz. Do not look for '
                      'events above that' + (' (no fast ripples)' if rec.max_frequency > 160 else ' (no ripples)'))
    state = dict(done=0.0)

    def tick(share, text):
        if cancelled is not None and cancelled():
            raise ImportCancelled()
        if progress is not None:
            progress(min(state['done'] + share, 1.0), text)
    results, silent = [], []
    try:
        for base, members, (part, a, b) in jobs:
            share = (b - a) / rec.fs * len(members) / seconds
            try:
                results.append(_convert_one(rec, base, members, part, a, b, position, notch_hz, list(shared),
                                            lambda done, text, s=share: tick(done * s, text)))
            except NoSignal as exc:                       # e.g. a port without an animal
                silent.append(str(exc))
            state['done'] += share
    except ImportCancelled:
        for done in results:
            for path in output_files(done['set'][:-4], len(done['channels'])):
                if os.path.exists(path):
                    os.remove(path)
        raise
    if not results:
        raise NoSignal(' '.join(silent))
    results[0]['notes'] += [f'not imported: {s.rstrip(".")}' for s in silent]
    if progress is not None:
        progress(1.0, 'Done')
    return results


def _convert_one(rec, base, members, part, a, b, position, notch_hz, notes, tick):
    session = os.path.basename(base)
    k, start_s = len(members), part.start_s + a / rec.fs
    bad, clipped = np.zeros(k, dtype=int), np.zeros(k)

    def get(i, j):
        x = rec.read(part, a + i, a + j, members)
        nan = ~np.isfinite(x)
        if nan.any():
            bad[:] += nan.sum(0)
            x = np.where(nan, 0, x)
        if rec.limit_uV:
            clipped[:] += (np.abs(x) > rec.limit_uV).sum(0) / (b - a)
        return x
    keep, stop = band_edges(rec.fs)
    lfp = Resampler(get, b - a, rec.fs, EGF_FS, keep, stop)
    n = lfp.n_out
    temporary, written = base + '_import.tmp', [base + '_import.tmp']
    try:
        # 1. filtered and resampled, as float: the gain of each channel needs its largest value
        egf = np.memmap(temporary, np.float32, 'w+', shape=(n, k))
        step = CHUNK_S * EGF_FS
        total, peak_low, peak_high = np.zeros(k), np.full(k, np.inf), np.full(k, -np.inf)
        for m in range(0, n, step):
            y = lfp.block(m, min(m + step, n))
            egf[m:m + len(y)] = y
            total += y.sum(0)
            tick(0.8 * min(m + step, n) / n, f'{session}: reading')
        mean = total / n                                  # amplifiers leave an offset; Axona's is about 0
        notch = signal.tf2sos(*signal.iirnotch(notch_hz, 30, EGF_FS)) if notch_hz else None
        if notch is not None:
            for c in range(k):
                egf[:, c] = signal.sosfiltfilt(notch, np.asarray(egf[:, c], dtype=float) - mean[c])
            mean = np.zeros(k)
        for m in range(0, n, step):
            y = np.array(egf[m:m + step])                 # (a copy: Windows cannot delete a file still in use)
            peak_low, peak_high = np.minimum(peak_low, y.min(0)), np.maximum(peak_high, y.max(0))
        peak = np.maximum(peak_high - mean, mean - peak_low)
        flat = [rec.channels[c] for c, p in zip(members, peak) if p < 1e-3]
        if len(flat) == k:
            raise NoSignal(f'{session}: the chosen channels hold no signal.')
        if flat:
            notes.append('no signal on ' + ', '.join(flat))
        typical = np.array([np.median(np.abs(egf[::max(1, n // 100000), c] - mean[c])) for c in range(k)])
        if np.median(typical) > 20000 or np.median(typical) < 1:
            notes.append(f'typical amplitude {np.median(typical):.3g} uV is not that of an LFP: the voltage scale in the '
                         'file is probably wrong. Shapes and rates are usable, amplitudes are not')
        gains = [tint_gain_for(min(p, 1e6 * ADC_FULLSCALE_MV / 1000 / 1.1)) for p in np.maximum(peak, 1e-3)]
        # huge values (a wrong voltage scale) do not fit the smallest gain: scale them down instead of cutting them off
        shrink = np.maximum(1.0, peak * 1.1 / (ADC_FULLSCALE_MV * 1000.0))
        if (shrink > 1).any():
            notes.append('the signal was divided by ' + ', '.join(f'{s:.4g}' for s in shrink) + ' to fit the Axona format')
        header = _session_header(rec, n / EGF_FS)
        # 2. .egf and .eeg, scaled so that bits2uV returns microvolts
        low = Resampler(lambda i, j: egf[i:j] - mean, n, EGF_FS, EEG_FS, 100, 125)
        for data, n_out, is_egf in ((None, n, True), (low, low.n_out, False)):
            full, limit, kind = (32768, 32767, '<i2') if is_egf else (128, 127, 'i1')
            step_uV = ADC_FULLSCALE_MV * 1000.0 / (np.array(gains) * full) * shrink
            names = [f"{base}.{'egf' if is_egf else 'eeg'}{'' if c == 0 else c + 1}" for c in range(k)]
            written += names
            files = [open(p, 'wb') for p in names]
            try:
                for f in files:
                    f.write(_lfp_header(header, is_egf, n_out))
                size = CHUNK_S * (EGF_FS if is_egf else EEG_FS)
                for m in range(0, n_out, size):
                    y = egf[m:m + size] - mean if is_egf else data.block(m, min(m + size, n_out))
                    bits = np.clip(np.rint(y / step_uV), -limit - 1, limit).astype(kind)
                    for c, f in enumerate(files):
                        f.write(bits[:, c].tobytes())
                    tick((0.8 if is_egf else 0.9) + 0.1 * min(m + size, n_out) / n_out, f'{session}: writing')
                for f in files:
                    f.write(b'\r\ndata_end\r\n')
            finally:
                for f in files:
                    f.close()
        # 3. position
        ppm, tracked = None, None
        if position is not None:
            written.append(base + '.pos')
            ppm, tracked = _write_pos(base + '.pos', position, start_s, n / EGF_FS, header)
            notes += position.notes
            if ppm is None:
                notes.append(f'no position between {start_s:g} and {start_s + n / EGF_FS:g} s of the recording: no .pos file '
                             f'(the positions run from {position.t[0]:g} to {position.t[-1]:g} s)')
            elif tracked < 0.8:
                notes.append(f'the position covers {100 * tracked:.0f}% of this session')
        if (clipped > 1e-3).any():
            notes.append('clipped (the amplifier was at its limit): ' + ', '.join(
                f'{rec.channels[c]} {100 * s:.1f}%' for c, s in zip(members, clipped) if s > 1e-3) +
                ' of the time. Detectors can miss events or find false ones there')
        if bad.any():
            notes.append(f'{int(bad.max())} missing samples set to 0')
        # 4. what was done, for the record
        written += [base + '_import.json', base + '.set']
        info = dict(
            source=rec.path, system=SYSTEM_NAMES[rec.system], stream=rec.stream, source_sampling_rate_hz=rec.fs,
            start_in_recording_s=start_s, duration_s=n / EGF_FS,
            channels=[dict(file=f"{session}.egf{'' if i == 0 else i + 1}", channel=rec.channels[c], group=rec.groups[c],
                           gain=gains[i], offset_removed_uV=float(mean[i]), divided_by=float(shrink[i]))
                      for i, c in enumerate(members)],
            max_frequency_hz=keep, removed_above_hz=stop, notch_hz=notch_hz,
            position=None if position is None else dict(source=position.source, pixels_per_metre=ppm, tracked_share=tracked),
            notes=notes)
        try:
            from .version import version
            info['stlar_version'] = version
        except ImportError:
            pass
        with open(base + '_import.json', 'w', encoding='utf-8') as f:
            json.dump(info, f, indent=2)
        _write_set(base + '.set', header, gains)          # last: without it STLAR does not take the files for a session
    except BaseException:
        egf = low = None
        for p in written:
            if os.path.exists(p):
                os.remove(p)
        raise
    egf = low = None                                      # closes the temporary file (Windows)
    os.remove(temporary)
    return dict(set=base + '.set', notes=notes, channels=[rec.channels[c] for c in members], duration_s=n / EGF_FS)


def import_info(data_path):
    """The _import.json next to a session's file, or None."""
    path = os.path.splitext(str(data_path))[0] + '_import.json'
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None
