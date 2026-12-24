# -*- coding: utf-8 -*-
"""
User-defined arena geometry for the spatial mapper (batch-ssm --arena-size-cm, spatial GUI).

Default (no size given): STLAR takes the arena centre and extent from the tracked trajectory
(range midpoint, min/max) - unchanged, and how the LEC/AD-LFP results were produced.

With a size given, bins are fixed to the PHYSICAL arena:
  * size: width x height cm (square/rectangle -> 4x4 bins) or diameter cm (circle -> 2 equal-area
    rings x 8 sectors); positions are already in cm (Tint_Matlab.arena_config applies 100 * px / ppm);
  * centre: the experimenter-drawn tracking window in the .pos header (window_min/max_x/y),
    transformed into the analysis frame (getpos range-midpoint centring, y flip, PPM scaling, then
    grab_position_data's second centring). Axona stores coordinates RELATIVE to the window, so its
    centre in data pixels is ((max_x - min_x) / 2, (max_y - min_y) / 2); absolute coordinates are
    detected and handled. Without a usable window the centre falls back to the trajectory-range
    midpoint, with a printed WARNING recorded in `centre_source`;
  * positions beyond the arena edge by <= tolerance_cm are kept in the outermost bin; positions
    further out are excluded (bin -1) and counted.
"""

import os
from dataclasses import dataclass, field

import numpy as np

DEFAULT_TOLERANCE_CM = 2.0
N_RINGS, N_SECTORS = 2, 8
EQUAL_AREA_RADIUS = 1.0 / np.sqrt(2.0)          # inner and outer ring have equal area

WINDOW_KEYS = ('window_min_x', 'window_max_x', 'window_min_y', 'window_max_y')
SIZE_SOURCE_USER = 'user (--arena-size-cm / GUI arena size)'
CENTRE_SOURCE_WINDOW = 'pos header tracking window'
CENTRE_SOURCE_TRAJECTORY = 'trajectory range midpoint'
PPM_SOURCE_USER = 'user (--ppm / GUI ppm)'
PPM_SOURCE_HEADER = 'pos header pixels_per_metre'


# --------------------------------------------------------------------------- .pos header
def read_pos_header(pos_path):
    """Header of an Axona .pos file as {key: value string} (everything before data_start)."""
    with open(pos_path, 'rb') as f:
        raw = f.read(64 * 1024)
    i = raw.find(b'data_start')
    if i >= 0:
        raw = raw[:i]
    header = {}
    for line in raw.decode('latin-1').splitlines():
        parts = line.strip().split(None, 1)
        if parts:
            header[parts[0]] = parts[1].strip() if len(parts) > 1 else ''
    return header


def tracking_window(header):
    """(min_x, max_x, min_y, max_y) tracking window in camera pixels, or None if absent/invalid."""
    try:
        w = tuple(float(header[k].split()[0]) for k in WINDOW_KEYS)
    except (KeyError, IndexError, ValueError):
        return None
    if not (w[1] > w[0] and w[3] > w[2]):
        return None
    return w


def header_ppm(header):
    try:
        return float(header['pixels_per_metre'].split()[0])
    except (KeyError, IndexError, ValueError):
        return None


def ppm_record(pos_path, ppm):
    """{'ppm', 'ppm_source'} for the metadata record: the caller's value, else the .pos header's."""
    if ppm is not None:
        return {'ppm': float(ppm), 'ppm_source': PPM_SOURCE_USER}
    try:
        return {'ppm': header_ppm(read_pos_header(pos_path)), 'ppm_source': PPM_SOURCE_HEADER}
    except OSError:
        return {'ppm': None, 'ppm_source': PPM_SOURCE_HEADER + ' (unreadable)'}


# --------------------------------------------------------------------------- coordinate frame
def px_to_cm(frame, px, py):
    """Raw .pos pixel coordinates -> the analysis frame grab_position_data returns (cm).

    getpos: x1 = 100 * (px - cx_px) / ppm ; y1 = 100 * (cy_px - py) / ppm  (flip_y)
    grab_position_data: x = x1 - off_x ; y = y1 - off_y
    """
    ppm = float(frame['ppm'])
    cx_px, cy_px = frame['px_centre']
    off_x, off_y = frame['cm_offset']
    px = np.asarray(px, dtype=float)
    py = np.asarray(py, dtype=float)
    x = 100 * (px - cx_px) / ppm - off_x
    if frame.get('flip_y', True):
        y = 100 * (-py + cy_px) / ppm - off_y
    else:
        y = 100 * (py - cy_px) / ppm - off_y
    return x, y


def window_centre_cm(pos_path, frame, header=None):
    """Tracking-window centre in the analysis frame, or None-valued result if no usable window.

    Returns dict: x_cm, y_cm, source, window_px, coord_convention, warning (str or None).
    """
    header = read_pos_header(pos_path) if header is None else header
    w = tracking_window(header)
    res = {'x_cm': None, 'y_cm': None, 'source': None, 'window_px': w, 'coord_convention': None,
           'warning': None}
    if w is None:
        res['warning'] = '.pos header has no tracking window (window_min/max_x/y)'
        return res
    width, height = w[1] - w[0], w[3] - w[2]
    raw_min_x, raw_max_x, raw_min_y, raw_max_y = frame.get('raw_range_px') or (None,) * 4
    if raw_max_x is None or (raw_max_x <= width + 1 and raw_max_y <= height + 1):
        # Axona DACQ convention: coordinates relative to the window's top-left corner
        cx, cy = width / 2.0, height / 2.0
        res['coord_convention'] = 'window-relative'
    elif raw_min_x >= w[0] - 1 and raw_max_x <= w[1] + 1 and raw_min_y >= w[2] - 1 and raw_max_y <= w[3] + 1:
        cx, cy = (w[0] + w[1]) / 2.0, (w[2] + w[3]) / 2.0
        res['coord_convention'] = 'absolute camera pixels'
    else:
        res['warning'] = ('tracked coordinates (x %g-%g, y %g-%g px) fit neither inside the tracking window '
                          '(%g-%g, %g-%g px) nor window-relative coordinates; tracking window unusable'
                          % (raw_min_x, raw_max_x, raw_min_y, raw_max_y, *w))
        return res
    x, y = px_to_cm(frame, np.array([cx]), np.array([cy]))
    res.update(x_cm=float(x[0]), y_cm=float(y[0]), source=CENTRE_SOURCE_WINDOW)
    return res


# --------------------------------------------------------------------------- validation
def parse_arena_size(shape, values):
    """Validate --arena-size-cm against --arena; return (width_cm, height_cm).

    circle: exactly one value (diameter) -> (d, d); square: one (side) or two (width height) values.
    """
    if shape not in ('circle', 'square'):
        raise ValueError("--arena-size-cm needs an explicit --arena circle or --arena square "
                         "(the shape cannot be auto-detected when the size is defined)")
    vals = [float(v) for v in (values or [])]
    if shape == 'circle' and len(vals) != 1:
        raise ValueError("--arena-size-cm for --arena circle takes ONE value: the diameter in cm")
    if shape == 'square' and len(vals) not in (1, 2):
        raise ValueError("--arena-size-cm for --arena square takes one (side) or two (width height) values in cm")
    if any(not np.isfinite(v) or v <= 0 for v in vals):
        raise ValueError("--arena-size-cm values must be positive")
    return (vals[0], vals[-1])


# --------------------------------------------------------------------------- geometry
@dataclass
class ArenaGeometry:
    shape: str                       # 'circle' (2x8 polar) or 'square' (4x4; W != H allowed)
    width_cm: float
    height_cm: float
    centre_x_cm: float
    centre_y_cm: float
    tolerance_cm: float = DEFAULT_TOLERANCE_CM
    ppm: float = None
    ppm_source: str = None
    centre_source: str = None
    size_source: str = SIZE_SOURCE_USER
    window_px: tuple = None
    coord_convention: str = None
    out_of_bounds: dict = field(default_factory=dict)

    @property
    def is_polar(self):
        return self.shape == 'circle'

    @property
    def x_edges(self):
        return self.centre_x_cm + np.linspace(-self.width_cm / 2.0, self.width_cm / 2.0, 5)

    @property
    def y_edges(self):
        return self.centre_y_cm + np.linspace(-self.height_cm / 2.0, self.height_cm / 2.0, 5)

    def extent(self):
        return (float(self.centre_x_cm - self.width_cm / 2.0), float(self.centre_x_cm + self.width_cm / 2.0),
                float(self.centre_y_cm - self.height_cm / 2.0), float(self.centre_y_cm + self.height_cm / 2.0))

    def classify(self, xs, ys):
        """0 inside the arena, 1 outside but within tolerance (clamped to the outer bin), 2 excluded."""
        dx = np.asarray(xs, dtype=float) - self.centre_x_cm
        dy = np.asarray(ys, dtype=float) - self.centre_y_cm
        if self.is_polar:
            over = np.hypot(dx, dy) - self.width_cm / 2.0
        else:
            over = np.maximum(np.abs(dx) - self.width_cm / 2.0, np.abs(dy) - self.height_cm / 2.0)
        status = np.where(over <= 0, 0, np.where(over <= self.tolerance_cm, 1, 2))
        return np.where(np.isfinite(over), status, 2)

    def assign_bins(self, xs, ys):
        """Flat bin index (polar: ring * 8 + sector; 4x4: xbin * 4 + ybin, as STLAR), -1 if excluded."""
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
        status = self.classify(xs, ys)
        dx, dy = xs - self.centre_x_cm, ys - self.centre_y_cm
        with np.errstate(invalid='ignore'):
            if self.is_polar:
                r = np.hypot(dx, dy) / (self.width_cm / 2.0)
                r_idx = np.clip(np.digitize(r, [0, EQUAL_AREA_RADIUS, np.inf]) - 1, 0, N_RINGS - 1)
                theta_edges = np.linspace(-np.pi, np.pi, N_SECTORS + 1)
                th_idx = np.clip(np.digitize(np.arctan2(dy, dx), theta_edges) - 1, 0, N_SECTORS - 1)
                flat = r_idx * N_SECTORS + th_idx
            else:
                xb = np.clip(np.digitize(xs, self.x_edges) - 1, 0, 3)
                yb = np.clip(np.digitize(ys, self.y_edges) - 1, 0, 3)
                flat = xb * 4 + yb
        return np.where(status == 2, -1, flat).astype(int)

    def to_metadata(self):
        """Flat, export-ready record of the geometry actually used."""
        md = {
            'shape': self.shape,
            'binning': '2 equal-area rings x 8 sectors' if self.is_polar else '4x4 grid',
            'width_cm': float(self.width_cm),
            'height_cm': float(self.height_cm),
            'diameter_cm': float(self.width_cm) if self.is_polar else '',
            'size_source': self.size_source,
            'ppm': '' if self.ppm is None else float(self.ppm),
            'ppm_source': self.ppm_source or '',
            'centre_x_cm': float(self.centre_x_cm),
            'centre_y_cm': float(self.centre_y_cm),
            'centre_source': self.centre_source or '',
            'tracking_window_px': '' if self.window_px is None else ' '.join('%g' % v for v in self.window_px),
            'pos_coordinate_convention': self.coord_convention or '',
            'out_of_arena_tolerance_cm': float(self.tolerance_cm),
        }
        oob = self.out_of_bounds or {}
        md['frames_total'] = oob.get('frames_total', '')
        md['frames_clamped_within_tolerance'] = oob.get('frames_clamped', '')
        md['frames_excluded_out_of_arena'] = oob.get('frames_excluded', '')
        md['segments_excluded_out_of_arena'] = oob.get('segments_excluded', '')
        return md


def build_arena_geometry(pos_path, frame, shape, size_cm, pos_x, pos_y,
                         tolerance_cm=DEFAULT_TOLERANCE_CM, log=print):
    """ArenaGeometry for a user-defined size, centred on the .pos tracking window (or a fallback)."""
    width, height = parse_arena_size(shape, size_cm if np.ndim(size_cm) else [size_cm])
    if shape == 'circle':
        height = width
    header = read_pos_header(pos_path)
    wc = window_centre_cm(pos_path, frame, header=header)
    if wc['source'] is not None:
        cx, cy, source = wc['x_cm'], wc['y_cm'], wc['source']
    else:
        x = np.asarray(pos_x, dtype=float)
        y = np.asarray(pos_y, dtype=float)
        cx = float((np.nanmin(x) + np.nanmax(x)) / 2.0)
        cy = float((np.nanmin(y) + np.nanmax(y)) / 2.0)
        source = '%s (FALLBACK: %s)' % (CENTRE_SOURCE_TRAJECTORY, wc['warning'])
        log('  ! WARNING: %s; arena centre falls back to the trajectory-range midpoint (%.2f, %.2f) cm, '
            'so bins can shift with coverage.' % (wc['warning'], cx, cy))
    return ArenaGeometry(shape=shape, width_cm=float(width), height_cm=float(height), centre_x_cm=float(cx),
                         centre_y_cm=float(cy), tolerance_cm=float(tolerance_cm), ppm=frame.get('ppm'),
                         ppm_source=frame.get('ppm_source'), centre_source=source,
                         window_px=wc['window_px'], coord_convention=wc['coord_convention'])


def trajectory_geometry_metadata(arena_shape, pos_x, pos_y, frame):
    """Metadata for the DEFAULT (trajectory-derived) geometry, for the record only."""
    x = np.asarray(pos_x, dtype=float)
    y = np.asarray(pos_y, dtype=float)
    w = float(np.nanmax(x) - np.nanmin(x)) if x.size else float('nan')
    h = float(np.nanmax(y) - np.nanmin(y)) if y.size else float('nan')
    polar = ('Circle' in str(arena_shape) or 'Ellipse' in str(arena_shape))
    return {
        'shape': str(arena_shape),
        'binning': '2 equal-area rings x 8 sectors' if polar else '4x4 grid',
        'width_cm': w,
        'height_cm': h,
        'diameter_cm': '',
        'size_source': 'trajectory range (min/max of tracked positions; default)',
        'ppm': '' if frame.get('ppm') is None else float(frame['ppm']),
        'ppm_source': frame.get('ppm_source', ''),
        'centre_x_cm': float((np.nanmin(x) + np.nanmax(x)) / 2.0) if x.size else float('nan'),
        'centre_y_cm': float((np.nanmin(y) + np.nanmax(y)) / 2.0) if y.size else float('nan'),
        'centre_source': CENTRE_SOURCE_TRAJECTORY,
        'tracking_window_px': '',
        'pos_coordinate_convention': '',
        'out_of_arena_tolerance_cm': '',
        'frames_total': int(x.size),
        'frames_clamped_within_tolerance': '',
        'frames_excluded_out_of_arena': 0,
        'segments_excluded_out_of_arena': '',
    }


def write_geometry_csv(path, metadata):
    """Two-column key,value CSV of the geometry actually used."""
    import csv
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['key', 'value'])
        for k, v in metadata.items():
            w.writerow([k, v])
    return path


def add_geometry_sheet(xlsx_path, metadata, title='Arena Geometry'):
    """Append an 'Arena Geometry' key/value sheet to an existing workbook (no-op without openpyxl)."""
    try:
        import openpyxl
    except ImportError:
        return False
    if not os.path.exists(xlsx_path):
        return False
    wb = openpyxl.load_workbook(xlsx_path)
    if title in wb.sheetnames:
        del wb[title]
    ws = wb.create_sheet(title)
    ws.append(['key', 'value'])
    for k, v in metadata.items():
        ws.append([k, v])
    wb.save(xlsx_path)
    return True
