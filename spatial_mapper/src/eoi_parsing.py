"""Read event-of-interest (EOI) files for the Spatial Spectral Mapper.

Accepted formats (tab-, comma- or semicolon-separated; '#' lines are comments):
  * STLAR score files written by the CLI or GUI, e.g. ``<session>_HIL.txt``:
        ID#:  Start Time(ms):  Stop Time(ms):  [Duration(ms):]  Settings File:
        HIL1  3770.41          3868.95         ...
  * any table whose header names a start and a stop column (``start``/``stop``/``end``, case-insensitive);
  * header-less rows of ``start, stop``, ``ID, start, stop`` or ``start, stop, duration``.

Times are returned exactly as written (the caller decides ms vs s). Earlier versions skipped every line that
began with a letter, which dropped every row of STLAR's own score files (``HIL1 ...``) and read 0 events.

Rows flagged ``Is Burst: True`` (DL bursts written by ``dl-batch``: merged DL positive stretches longer than 2 s,
one record each) are not events and are skipped; pass ``include_bursts=True`` to keep them.
"""
import math
import re

_SPLIT = re.compile(r"[,;]|\s{2,}")


def _split_row(line):
    """Fields of one row. A row with tabs is split on tabs only, so a Settings File path may contain commas,
    semicolons or double spaces; other rows are split on commas, semicolons or runs of whitespace."""
    return line.split('\t') if '\t' in line else _SPLIT.split(line)


def _to_float(tok):
    try:
        return float(str(tok).strip())
    except ValueError:
        return None


def _header_columns(tokens):
    low = [t.strip().lower() for t in tokens]
    start = next((k for k, t in enumerate(low) if 'start' in t), None)
    stop = next((k for k, t in enumerate(low) if 'stop' in t or t.startswith('end')), None)
    if start is None or stop is None or start == stop:
        return None
    return start, stop


def _headerless_pair(tokens):
    if any(not t.strip() for t in tokens):
        return None
    if len(tokens) == 3 and _to_float(tokens[0]) is None:  # text ID
        tokens = tokens[1:]
    if len(tokens) not in (2, 3):
        return None
    nums = [_to_float(t) for t in tokens]
    if any(v is None or not math.isfinite(v) for v in nums):
        return None
    if len(nums) >= 3:
        a, b, c = nums[:3]
        if abs((b - a) - c) <= 1e-6 * max(1.0, abs(c)):   # start, stop, duration
            return a, b
        if float(a).is_integer() and b < c:                # numeric ID, start, stop
            return b, c
    return nums[0], nums[1]


def _burst_column(tokens):
    low = [t.strip().lower().rstrip(':').replace('_', ' ') for t in tokens]
    return next((k for k, t in enumerate(low) if t == 'is burst'), None)


def _is_true(tok):
    return str(tok).strip().lower() in ('true', '1', 'yes')


def parse_eoi_seconds(path, unit=None):
    """Read times in seconds; require units in both headers or an explicit unit.

    An explicit unit supplies missing metadata but cannot override a conflicting
    header. Raw parse_eoi_file remains available for legacy callers.
    """
    if unit not in (None, 's', 'ms'):
        raise ValueError("unit must be 's' or 'ms'")
    header_unit = None
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for raw in f:
            line = raw.strip(' \r\n')
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            tokens = _split_row(line)
            cols = _header_columns(tokens)
            if cols is None:
                continue
            units = []
            for col in cols:
                text = tokens[col].lower()
                match = re.search(r'(?:^|[^a-z])(milliseconds?|msec|ms|seconds?|sec|s)(?:$|[^a-z])', text)
                units.append(None if not match else ('ms' if match.group(1) in ('ms', 'msec', 'millisecond', 'milliseconds') else 's'))
            if any(units) and (None in units or units[0] != units[1]):
                raise ValueError('EOI start and stop units must both match')
            if units[0]:
                if header_unit and header_unit != units[0]:
                    raise ValueError('Conflicting EOI header units')
                header_unit = units[0]
    if header_unit and unit and header_unit != unit:
        raise ValueError('Explicit unit conflicts with EOI header')
    selected = header_unit or unit
    if selected is None:
        raise ValueError("EOI time units are ambiguous; specify 's' or 'ms'")
    scale = 0.001 if selected == 'ms' else 1.0
    return [(start * scale, stop * scale) for start, stop in parse_eoi_file(path)]


def parse_eoi_file(path, include_bursts=False):
    """Return a list of (start, stop) float pairs from an EOI file (see module docstring).

    DL burst rows ('Is Burst:' column true) are skipped unless include_bursts=True.
    """
    eois, cols, column_count, burst_col = [], None, None, None
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for line_number, raw in enumerate(f, 1):
            line = raw.strip(' \r\n')
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            tokens = _split_row(line)
            header = _header_columns(tokens)
            if header is not None:
                cols, column_count = header, len(tokens)
                burst_col = _burst_column(tokens)
                continue
            if cols is not None:
                if len(tokens) != column_count:
                    pair = None
                else:
                    if burst_col is not None and not include_bursts and _is_true(tokens[burst_col]):
                        continue
                    pair = (_to_float(tokens[cols[0]]), _to_float(tokens[cols[1]]))
            else:
                pair = _headerless_pair(tokens)
            if (pair is None or any(v is None or not math.isfinite(v) for v in pair)
                    or pair[0] > pair[1]):
                raise ValueError(f'Invalid EOI times or malformed row in {path} at line {line_number}')
            eois.append(pair)
    return eois
