"""User-defined arena geometry for the spatial mapper (batch-ssm --arena-size-cm, spatial GUI).

Without --arena-size-cm the arena centre and extent come from the tracked trajectory (min/max),
which is the behaviour the LEC/AD-LFP results were produced with; that default must stay
bit-identical (golden file captured from the code before this feature, see `_capture_golden`).

With --arena-size-cm the bins are fixed to the PHYSICAL arena: size in cm (via PPM), centre at the
.pos tracking-window centre (header window_min/max_x/y) transformed into the analysis frame, so a
trajectory that covers only part of the box no longer stretches the bins over the visited part.
Axona stores coordinates relative to the tracking window (verified on 40 AD-LFP .pos files: raw
x/y never exceed the window width/height), so the window centre in data pixels is
((max_x - min_x) / 2, (max_y - min_y) / 2).
"""
import json
import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from test_spatial_mapper import _import_spatial

ROOT = Path(__file__).resolve().parents[1]
BATCH_SSM = ROOT / "spatial_mapper" / "src" / "batch_ssm.py"
GOLDEN = Path(__file__).resolve().parent / "data" / "arena_default_golden.json"

FM = _import_spatial("initialize_fMap")
SF = FM.compute_binned_freq_analysis.__globals__          # spectral_functions namespace

FS_POS, PPM = 50, 485.0
WINDOW = (197, 399, 214, 427)                              # LEC A10 tracking window (px)
WIN_W, WIN_H = WINDOW[1] - WINDOW[0], WINDOW[3] - WINDOW[2]
WIN_HDR = (b"window_min_x %d\r\nwindow_max_x %d\r\nwindow_min_y %d\r\nwindow_max_y %d\r\n" % WINDOW)


# --------------------------------------------------------------------------- synthetic files
def _write_pos(path, x, y, window=True, ppm_hdr=300):
    n = len(x)
    hdr = (b"trial_date Wednesday, 31 Aug 2016\r\nmin_x 0\r\nmax_x 768\r\nmin_y 0\r\nmax_y 574\r\n"
           + (WIN_HDR if window else b"")
           + b"timebase 50 hz\r\nbytes_per_timestamp 4\r\nsample_rate 50.0 hz\r\n"
             b"pos_format t,x1,y1,x2,y2,numpix1,numpix2\r\nbytes_per_coord 2\r\n"
           + b"pixels_per_metre %d\r\nnum_pos_samples %d\r\ndata_start" % (ppm_hdr, n))
    body = b"".join(struct.pack(">i8h", i, int(x[i]), int(y[i]), 1023, 1023, 20, 0, 20, 0) for i in range(n))
    Path(path).write_bytes(hdr + body + b"\r\ndata_end\r\n")
    return path


def _write_egf(path, seconds, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(4800 * seconds)) / 4800.0
    sig = 2000 * rng.standard_normal(t.size) + 3000 * np.sin(2 * np.pi * 8 * t) + 800 * np.sin(2 * np.pi * 150 * t)
    hdr = b"trial_date Wednesday, 31 Aug 2016\r\nsample_rate 4800 hz\r\nbytes_per_sample 2\r\ndata_start"
    Path(path).write_bytes(hdr + np.clip(sig, -32000, 32000).astype("<i2").tobytes() + b"\r\ndata_end\r\n")


def _write_set(path):
    Path(path).write_text("ADC_fullscale_mv 1500\r\ngain_ch_16 4000\r\nEEG_ch_1 17\r\nsaveEEG_ch_1 1\r\n",
                          encoding="cp1252")


def _lissajous(seconds=60, cx=WIN_W / 2.0 - 3, cy=WIN_H / 2.0 + 1, ax=92.0, ay=96.0):
    """Smooth path (< 1 px/frame) that covers most of a 40x40 cm box (194 px at 485 PPM)."""
    k = np.arange(int(seconds * FS_POS)) / FS_POS
    x = cx + ax * np.sin(2 * np.pi * 0.05 * k)
    y = cy + ay * np.sin(2 * np.pi * 0.0731 * k + 0.7)
    return np.round(x), np.round(y)


def _recording(d, x, y, window=True, seconds=None):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    _write_pos(d / "r.pos", x, y, window=window)
    _write_egf(d / "r.egf", seconds or len(x) / FS_POS)
    _write_set(d / "r.set")
    return d


# --------------------------------------------------------------------------- batch-ssm runner
def _run_ssm(d, out, *extra, check=True):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", MPLBACKEND="Agg")
    r = subprocess.run([sys.executable, str(BATCH_SSM), str(Path(d) / "r.egf"), "--chunk-size", "10",
                        "--export-binned-csvs", "-o", str(out), *extra],
                       capture_output=True, text=True, timeout=600, env=env)
    if check:
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r


def _read_outputs(out):
    """Every tabular output (xlsx values, csv/txt text) keyed by path relative to `out`."""
    import openpyxl
    res = {}
    for f in sorted(Path(out).rglob("*")):
        if not f.is_file():
            continue
        key = f.relative_to(out).as_posix()
        if f.suffix == ".xlsx":
            wb = openpyxl.load_workbook(f, data_only=True)
            res[key] = {ws.title: [[_json_val(c) for c in row] for row in ws.iter_rows(values_only=True)]
                        for ws in wb.worksheets}
        elif f.suffix in (".csv", ".txt"):
            res[key] = f.read_text()
    return res


def _json_val(v):
    if isinstance(v, float) and not math.isfinite(v):
        return repr(v)
    return v


def _arr(a):
    a = np.asarray(a)
    if a.dtype.kind not in "biuf":
        return [str(v) for v in a.ravel()] + ["shape", list(a.shape)]
    return [repr(float(v)) for v in a.ravel()] + ["shape", list(a.shape)]


def _binned_summary(b):
    """Exact (repr) dump of every numeric/label field of a binned-analysis dict."""
    out = {}
    for k in sorted(b):
        v = b[k]
        if isinstance(v, dict):
            out[k] = {kk: (_arr(vv) if not isinstance(vv, dict) else {s: _arr(x) for s, x in vv.items()})
                      for kk, vv in v.items()}
        elif isinstance(v, (np.ndarray, list)):
            out[k] = _arr(v)
        else:
            out[k] = repr(v)
    return out


def _synthetic_binned_inputs():
    rng = np.random.default_rng(3)
    t = np.arange(0, 60, 0.02)
    x = 18 * np.sin(2 * np.pi * 0.05 * t) + 0.3 * rng.standard_normal(t.size) - 2
    y = 15 * np.sin(2 * np.pi * 0.0731 * t + 0.7) + 0.3 * rng.standard_normal(t.size) + 1
    seg_t = np.arange(0.5, 60, 0.5)
    seg_pows = {"Theta": rng.random(seg_t.size) + 1, "Ripple": rng.random(seg_t.size)}
    gate = np.abs(np.gradient(x)) > 0.01
    return x, y, t, seg_t, seg_pows, gate


def _collect_default_outputs(tmp):
    """Outputs of the DEFAULT path (no --arena-size-cm) on a fixed synthetic recording."""
    tmp = Path(tmp)
    d = _recording(tmp / "rec", *_lissajous())
    # events spread over the recording so the EOI-per-bin exports are exercised too
    (d / "r_EOI.csv").write_text("start,stop,label\n" + "".join(
        f"{s:.2f},{s + 0.08:.2f},{'Ripple' if i % 2 else 'Fast Ripple'}\n"
        for i, s in enumerate(np.arange(1.3, 58, 2.7))))
    res = {}
    for name, extra in [("auto_ppm", ("--ppm", "485")),
                        ("circle_ppm", ("--ppm", "485", "--arena", "circle")),
                        ("square_ppm", ("--ppm", "485", "--arena", "square")),
                        ("circle_hdr", ("--arena", "circle", "--speed-min", "2", "--speed-max", "50"))]:
        _run_ssm(d, tmp / name, *extra)
        res["cli/" + name] = _read_outputs(tmp / name)
    x, y, t, seg_t, seg_pows, gate = _synthetic_binned_inputs()
    res["inproc/polar"] = _binned_summary(FM.compute_polar_binned_analysis(
        x, y, t, 6, 10, seg_t, seg_pows, frame_gate=gate))
    res["inproc/grid"] = _binned_summary(FM.compute_binned_freq_analysis(
        x, y, t, 6, 10, seg_t, seg_pows, frame_gate=gate))
    return res


def _capture_golden(tmp):
    GOLDEN.parent.mkdir(exist_ok=True)
    GOLDEN.write_text(json.dumps(_collect_default_outputs(tmp), indent=0, sort_keys=True))


# =========================================================================== default path
_NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?|nan|inf")
RTOL, ATOL = 1e-9, 1e-12


def _num_close(a, b):
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL)


def _same(a, b):
    """Equal up to floating-point noise: numbers (also inside text and repr strings) to rtol 1e-9, all else exact.

    The golden was captured on the pinned stack; numpy 2.5 / scipy 1.18 change results by ~1e-13 relative
    (0.467360679438270 vs 0.467360679437844), which exact equality reported as a changed output.
    """
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return _num_close(a, b)
    if isinstance(a, str) and isinstance(b, str):
        if a == b:
            return True
        if _NUM.split(a) != _NUM.split(b):          # the non-numeric skeleton must match exactly
            return False
        na, nb = _NUM.findall(a), _NUM.findall(b)
        return len(na) == len(nb) and all(_num_close(x, y) for x, y in zip(na, nb))
    return a == b


def test_same_tolerates_only_floating_point_noise():
    assert _same({"a": [0.467360679438270, "x 1.5e-3"]}, {"a": [0.467360679437844, "x 1.5000000000001e-3"]})
    assert not _same([0.46736068], [0.46736069]) and not _same("x 0.46736068", "x 0.46736069")
    assert not _same("x 1.5", "y 1.5") and not _same([1, 2], [1, 2, 3])


def test_default_outputs_are_bit_identical_to_pre_feature_golden(tmp_path):
    """No --arena-size-cm: every pre-existing output file and binned field is unchanged.

    New files (the arena-geometry sidecar) may be added; nothing that existed may change. Floats are compared to
    rtol 1e-9 (see _same): exact on the pinned stack, floating-point noise on newer numpy/scipy.
    """
    golden = json.loads(GOLDEN.read_text())
    now = json.loads(json.dumps(_collect_default_outputs(tmp_path), sort_keys=True))
    for run, files in golden.items():
        if run.startswith("cli/"):
            for f, content in files.items():
                assert f in now[run], f"{run}: output {f} no longer written"
                assert _same(now[run][f], content), f"{run}: {f} changed"
        else:
            for k, v in files.items():
                assert _same(now[run].get(k), v), f"{run}: field {k} changed"


# =========================================================================== geometry helpers
def _geom(shape, size, centre=(0.0, 0.0), tol=2.0):
    return FM.ArenaGeometry(shape=shape, width_cm=size[0], height_cm=size[-1],
                            centre_x_cm=centre[0], centre_y_cm=centre[1], tolerance_cm=tol,
                            ppm=PPM, ppm_source="user (--ppm / GUI ppm)", centre_source="test")


def _probe_inputs(x, y):
    t = np.arange(len(x)) * 0.02
    seg_t = np.arange(0.5, t[-1], 1.0)
    seg_pows = {"Theta": np.ones(seg_t.size)}
    return t, seg_t, seg_pows


def test_parse_arena_size_validates_shape_and_counts():
    assert FM.parse_arena_size("square", [40]) == (40.0, 40.0)
    assert FM.parse_arena_size("square", [60, 30]) == (60.0, 30.0)
    assert FM.parse_arena_size("circle", [50]) == (50.0, 50.0)
    for shape, vals in [("circle", [40, 40]), ("auto", [40]), ("square", [40, 40, 40]),
                        ("square", [0]), ("square", [-5, 10]), ("circle", [])]:
        with pytest.raises(ValueError):
            FM.parse_arena_size(shape, vals)


def test_polar_bins_are_fixed_to_the_physical_circle_not_the_trajectory():
    """Two trajectories covering different parts of a 40-cm circle bin the same probe identically."""
    g = _geom("circle", (40.0,))
    probes_x = np.array([15.0, 5.0, -15.0, 0.3, 0.3])
    probes_y = np.array([0.5, 0.5, 0.5, 15.0, -5.0])
    # 20/sqrt(2) = 14.14 cm inner/outer border; sectors are 45 deg wide starting at -180 deg
    expected = [8 + 4, 4, 8 + 7, 8 + 5, 2]
    assert list(g.assign_bins(probes_x, probes_y)) == expected
    k = np.arange(1500)
    east = (np.r_[2 + 16 * np.sin(k / 300.0) ** 2, probes_x], np.r_[6 * np.cos(k / 200.0), probes_y])
    west = (np.r_[-2 - 16 * np.sin(k / 300.0) ** 2, probes_x], np.r_[6 * np.cos(k / 200.0), probes_y])
    occ, default_occ = [], []
    for x, y in (east, west):
        t, seg_t, seg_pows = _probe_inputs(x, y)
        b = FM.compute_polar_binned_analysis(x, y, t, 4, 10, seg_t, seg_pows, geometry=g)
        occ.append(b["bin_occupancy"])
        assert b["arena_geometry"]["shape"] == "circle" and b["arena_geometry"]["diameter_cm"] == 40.0
        # each probe frame sits in the same physical bin whatever the rest of the trajectory did
        assert list(g.assign_bins(x[-5:], y[-5:])) == expected
        default_occ.append(FM.compute_polar_binned_analysis(x, y, t, 4, 10, seg_t, seg_pows)["bin_occupancy"])
    # East-only trajectory: the outer west/south-west/south sectors hold nothing; west probe -> bin 15
    assert occ[0].ravel()[15] == 1 and occ[0].ravel()[[8 + 0, 8 + 1, 8 + 2]].sum() == 0
    # trajectory-derived (default) bins are stretched over the visited half instead
    assert not np.array_equal(default_occ[0], occ[0])
    assert default_occ[0].ravel()[[8 + 0, 8 + 1, 8 + 2]].sum() > 0


def test_circle_diameter_sets_equal_area_ring_border():
    g = _geom("circle", (50.0,))
    r_in = 25.0 / np.sqrt(2.0)
    b = g.assign_bins(np.array([r_in - 0.05, r_in + 0.05, 24.9]), np.zeros(3) + 1e-9)
    assert list(b // 8) == [0, 1, 1]


def test_square_4x4_edges_come_from_the_arena_size_and_centre():
    g = _geom("square", (40.0, 40.0), centre=(1.0, -2.0))
    rng = np.random.default_rng(0)
    x = rng.uniform(-18, 2, 3000)          # trajectory covers only the west half
    y = rng.uniform(-20, 15, 3000)
    t, seg_t, seg_pows = _probe_inputs(x, y)
    b = FM.compute_binned_freq_analysis(x, y, t, 6, 10, seg_t, seg_pows, geometry=g)
    np.testing.assert_allclose(b["x_bin_edges"], [-19, -9, 1, 11, 21])
    np.testing.assert_allclose(b["y_bin_edges"], [-22, -12, -2, 8, 18])
    assert b["bin_occupancy"][3, :].sum() == 0          # east-most column unvisited, not stretched
    default = FM.compute_binned_freq_analysis(x, y, t, 6, 10, seg_t, seg_pows)
    assert default["bin_occupancy"][3, :].sum() > 0      # trajectory-derived bins stretch over it


def test_rectangle_width_differs_from_height():
    g = _geom("square", (60.0, 30.0))
    np.testing.assert_allclose(g.x_edges, [-30, -15, 0, 15, 30])
    np.testing.assert_allclose(g.y_edges, [-15, -7.5, 0, 7.5, 15])
    assert list(g.assign_bins(np.array([-29.0, 29.0, 14.0]), np.array([-14.0, 14.0, -1.0]))) == [0, 15, 2 * 4 + 1]
    assert g.extent() == (-30.0, 30.0, -15.0, 15.0)


def test_out_of_arena_positions_clamped_within_tolerance_else_excluded_and_counted():
    g = _geom("circle", (40.0,), tol=2.0)
    x = np.array([0.0, 21.0, 21.9, 25.0, 30.0, -10.0])        # r=21, 21.9 within 20+2; 25, 30 outside
    y = np.zeros(6) + 1e-9
    bins = g.assign_bins(x, y)
    assert list(bins[[1, 2]]) == [12, 12] and list(bins[[3, 4]]) == [-1, -1]
    t, seg_t, seg_pows = _probe_inputs(np.repeat(x, 100), np.repeat(y, 100))
    b = FM.compute_polar_binned_analysis(np.repeat(x, 100), np.repeat(y, 100), t, 2, 10, seg_t, seg_pows,
                                         geometry=g)
    assert b["arena_out_of_bounds"]["frames_excluded"] == 200
    assert b["arena_out_of_bounds"]["frames_clamped"] == 200
    assert b["bin_occupancy"].sum() == 400
    sq = _geom("square", (40.0, 20.0), tol=1.0)
    assert list(sq.assign_bins(np.array([20.5, 21.5, 0.0]), np.array([0.0, 0.0, 10.9]))) == [3 * 4 + 2, -1, 2 * 4 + 3]
    t, seg_t, seg_pows = _probe_inputs(np.array([20.5, 21.5, 0.0] * 50), np.array([0.0, 0.0, 10.9] * 50))
    b = FM.compute_binned_freq_analysis(np.array([20.5, 21.5, 0.0] * 50), np.array([0.0, 0.0, 10.9] * 50), t, 1, 10,
                                        seg_t, seg_pows, geometry=sq)
    assert b["arena_out_of_bounds"]["frames_excluded"] == 50
    assert b["arena_out_of_bounds"]["frames_clamped"] == 100


# =========================================================================== centre from the .pos window
def _stationary_pos(tmp_path, window=True):
    """Asymmetric trajectory (so the trajectory midpoint != window centre) with 4-s rests at known pixels."""
    k = np.arange(3000)
    x = 40 + 60 * (1 - np.cos(2 * np.pi * k / 1500)) / 2        # 40..100 px (west part only)
    y = 60 + 120 * (1 - np.cos(2 * np.pi * k / 1000)) / 2       # 60..180 px
    rest = [(WIN_W // 2, WIN_H // 2), (WIN_W // 2 + 20, WIN_H // 2 + 10)]   # integer pixels (101, 106), (121, 116)
    xs, ys = [np.round(x)], [np.round(y)]
    for px, py in rest:
        # walk there slowly, then stay 4 s
        n = 400
        xs.append(np.round(np.linspace(xs[-1][-1], px, n))); ys.append(np.round(np.linspace(ys[-1][-1], py, n)))
        xs.append(np.full(200, px)); ys.append(np.full(200, py))
    x, y = np.concatenate(xs), np.concatenate(ys)
    p = _write_pos(tmp_path / "w.pos", x, y, window=window)
    return p, rest


def test_window_centre_is_transformed_into_the_analysis_frame(tmp_path):
    """The window-centre pixel, after getpos centering, y-flip, PPM scaling and grab_position_data's
    re-centering, must coincide with where an animal resting on that pixel is placed."""
    p, rest = _stationary_pos(tmp_path)
    px, py, pt, _, frame = FM.grab_position_data(str(p), PPM, return_frame=True)
    px, py, pt = np.ravel(px), np.ravel(py), np.ravel(pt)
    assert frame["ppm"] == PPM and frame["ppm_source"] == "user (--ppm / GUI ppm)"
    wc = FM.window_centre_cm(str(p), frame)
    assert wc["source"] == "pos header tracking window" and wc["coord_convention"] == "window-relative"
    # middle of each 4-s rest (the 0.4-s boxcar has settled, so the loader returns the exact pixel)
    ends = [3000 + 400 + 200, 3000 + 2 * (400 + 200)]
    at_centre = (px[ends[0] - 100], py[ends[0] - 100])     # pixel (101, 106)
    at_offset = (px[ends[1] - 100], py[ends[1] - 100])     # pixel (121, 116)
    # window centre is pixel (101, 106.5): same x; 0.5 px further down the image = 0.5*100/PPM cm lower
    assert wc["x_cm"] == pytest.approx(at_centre[0], abs=1e-9)
    assert wc["y_cm"] == pytest.approx(at_centre[1] - 0.5 * 100 / PPM, abs=1e-9)
    # +20 px east -> +20*100/PPM cm; +10 px down in the image -> -10*100/PPM cm (y flipped)
    assert at_offset[0] - at_centre[0] == pytest.approx(20 * 100 / PPM, abs=1e-9)
    assert at_offset[1] - at_centre[1] == pytest.approx(-10 * 100 / PPM, abs=1e-9)
    cx, cy = FM.px_to_cm(frame, np.array(rest, float)[:, 0], np.array(rest, float)[:, 1])
    np.testing.assert_allclose(cx, [at_centre[0], at_offset[0]], atol=1e-9)
    np.testing.assert_allclose(cy, [at_centre[1], at_offset[1]], atol=1e-9)
    # and the window centre is NOT the trajectory-range midpoint for this path
    assert abs(wc["x_cm"] - (px.min() + px.max()) / 2) > 1.0


def test_px_to_cm_matches_the_loader_for_header_ppm(tmp_path):
    p, rest = _stationary_pos(tmp_path)
    px, py, pt, _, frame = FM.grab_position_data(str(p), None, return_frame=True)
    assert frame["ppm"] == 300 and frame["ppm_source"] == "pos header pixels_per_metre"
    cx, cy = FM.px_to_cm(frame, np.array([rest[1][0]]), np.array([rest[1][1]]))
    i = 3000 + 2 * (400 + 200) - 100
    assert cx[0] == pytest.approx(np.ravel(px)[i], abs=1e-9) and cy[0] == pytest.approx(np.ravel(py)[i], abs=1e-9)


def test_missing_window_falls_back_to_trajectory_midpoint_with_warning(tmp_path, capsys):
    p, _ = _stationary_pos(tmp_path, window=False)
    px, py, pt, _, frame = FM.grab_position_data(str(p), PPM, return_frame=True)
    g = FM.build_arena_geometry(str(p), frame, "square", (40.0, 40.0), np.ravel(px), np.ravel(py))
    out = capsys.readouterr().out
    assert "WARNING" in out and "tracking window" in out
    assert g.centre_source.startswith("trajectory range midpoint (FALLBACK")
    assert g.centre_x_cm == pytest.approx((px.min() + px.max()) / 2)
    assert g.centre_y_cm == pytest.approx((py.min() + py.max()) / 2)
    assert g.to_metadata()["centre_source"] == g.centre_source


# =========================================================================== CLI
@pytest.fixture(scope="module")
def partial_recording(tmp_path_factory):
    """Animal explores only the west ~60% of a 40x40 cm box."""
    d = tmp_path_factory.mktemp("partial")
    x, y = _lissajous(cx=WIN_W / 2.0 - 30, ax=60.0)
    return _recording(d, x, y)


def test_cli_rejects_size_without_explicit_shape(partial_recording, tmp_path):
    for extra in (("--arena-size-cm", "40"), ("--arena", "circle", "--arena-size-cm", "40", "40"),
                  ("--arena", "square", "--arena-size-cm", "40", "40", "40")):
        r = _run_ssm(partial_recording, tmp_path / "bad", "--ppm", "485", *extra, check=False)
        assert r.returncode != 0
        assert "--arena-size-cm" in (r.stdout + r.stderr)


def test_cli_square_with_size_records_geometry_and_fixes_bins(partial_recording, tmp_path):
    import openpyxl
    out = tmp_path / "sq40"
    r = _run_ssm(partial_recording, out, "--ppm", "485", "--arena", "square", "--arena-size-cm", "40", "40")
    meta_f = next(out.rglob("*_arena_geometry.csv"))
    meta = dict(line.split(",", 1) for line in meta_f.read_text().splitlines()[1:])
    assert meta["shape"] == "square" and float(meta["width_cm"]) == 40 and float(meta["height_cm"]) == 40
    assert float(meta["ppm"]) == 485 and meta["ppm_source"] == "user (--ppm / GUI ppm)"
    assert meta["centre_source"] == "pos header tracking window"
    assert meta["size_source"] == "user (--arena-size-cm / GUI arena size)"
    assert int(meta["frames_excluded_out_of_arena"]) >= 0
    overall = next(out.rglob("*_mean_power_overall.xlsx"))
    wb = openpyxl.load_workbook(overall)
    assert "Arena Geometry" in wb.sheetnames
    # west-only exploration: east column of the 4x4 grid has no data (NaN/None), unlike the default
    seg_row = [row for row in wb["Mean Power (recording)"].iter_rows(values_only=True) if row[0] == "Segments"][0]
    seg = np.array(seg_row[1:], dtype=float).reshape(4, 4)
    assert seg[3, :].sum() == 0 and seg[0, :].sum() > 0
    assert "Arena geometry" in r.stdout


def test_cli_default_run_records_trajectory_geometry(partial_recording, tmp_path):
    out = tmp_path / "default"
    _run_ssm(partial_recording, out, "--arena", "circle")
    meta = dict(line.split(",", 1) for line in next(out.rglob("*_arena_geometry.csv")).read_text().splitlines()[1:])
    assert meta["size_source"].startswith("trajectory range")
    assert meta["centre_source"] == "trajectory range midpoint"
    assert float(meta["ppm"]) == 300 and meta["ppm_source"] == "pos header pixels_per_metre"


def test_cli_circle_diameter_polar_exports_with_eois(partial_recording, tmp_path):
    """Circle + diameter: polar exports (incl. EOI-per-bin and trajectory plot) use the fixed arena."""
    import openpyxl
    d = tmp_path / "rec"
    d.mkdir()
    for f in partial_recording.iterdir():
        (d / f.name).write_bytes(f.read_bytes())
    (d / "r_EOI.csv").write_text("start,stop,label\n" + "".join(f"{s:.1f},{s + 0.1:.1f},Ripple\n" for s in range(2, 58, 4)))
    out = tmp_path / "ci"
    r = _run_ssm(d, out, "--ppm", "485", "--arena", "circle", "--arena-size-cm", "45", "--plot-trajectory")
    meta = dict(line.split(",", 1) for line in next(out.rglob("*_arena_geometry.csv")).read_text().splitlines()[1:])
    assert meta["shape"] == "circle" and float(meta["diameter_cm"]) == 45
    assert meta["binning"] == "2 equal-area rings x 8 sectors"
    wb = openpyxl.load_workbook(next(out.rglob("*_mean_power_overall.xlsx")))
    assert "Arena Geometry" in wb.sheetnames and "Outer_S8" in [c.value for c in wb.active[1]]
    eoi = openpyxl.load_workbook(next(out.rglob("*_eois_per_chunk.xlsx"))).active
    assert sum(float(v) for row in eoi.iter_rows(min_row=2, values_only=True) for v in row[1:]) > 0
    assert next(out.glob("*_trajectory_eoi.jpg")).stat().st_size > 0
    assert "Out-of-arena positions" in r.stdout


_GUI_SCRIPT = r'''
import os, sys
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, os.getcwd())
from PyQt5.QtWidgets import QApplication
app = QApplication.instance() or QApplication(sys.argv)
import main as M
from core.worker_thread.Worker import Worker
for n in ("information", "warning", "critical"):
    setattr(M.QMessageBox, n, staticmethod(lambda *a, **k: None))
w = M.frequencyPlotWindow()
res = {"default": [w.arena, w.arena_size_cm, w._arena_settings_error()]}
w.arenaSizeTextBox.setText("40,40")
res["auto_with_size"] = w._arena_settings_error() is not None
w.arenaShapeChanged("square")
res["square_40_40"] = [w.arena_size_cm, w._arena_settings_error()]
files = sys.argv[1:3]
w.files = files
w.worker = Worker(M.initialize_fMap, files, 485, 10, "hann", 0, 100, arena=w.arena, arena_size_cm=w.arena_size_cm)
w.worker.run()
w.setData(w.worker.data)
res["bounds"] = [float(v) for v in w.data_bounds]
res["md"] = w.arena_geometry
print("JSON" + __import__("json").dumps(res, default=str), flush=True)
os._exit(0)
'''


def test_gui_arena_controls_pass_geometry_to_the_analysis(partial_recording, tmp_path):
    script = tmp_path / "gui_arena.py"
    script.write_text(_GUI_SCRIPT)
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", MPLBACKEND="Agg")
    r = subprocess.run([sys.executable, str(script), str(partial_recording / "r.pos"), str(partial_recording / "r.egf")],
                       cwd=str(ROOT / "spatial_mapper" / "src"), capture_output=True, text=True, timeout=300, env=env)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("JSON")]
    assert line, r.stdout[-2000:] + r.stderr[-2000:]
    res = json.loads(line[0][4:])
    assert res["default"] == ["auto", None, None]
    assert res["auto_with_size"] is True
    assert res["square_40_40"] == [[40.0, 40.0], None]
    x0, x1, y0, y1 = res["bounds"]
    assert x1 - x0 == pytest.approx(40.0) and y1 - y0 == pytest.approx(40.0)
    assert res["md"]["size_source"].startswith("user") and res["md"]["centre_source"] == "pos header tracking window"


if __name__ == "__main__" and "--capture-golden" in sys.argv:
    import tempfile
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        _capture_golden(tmp)
    print("golden written:", GOLDEN)
