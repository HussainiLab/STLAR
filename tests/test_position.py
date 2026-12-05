"""Axona .pos loading and speed (hfoGUI CLI/GUI paths and the spatial mapper copy).

Pins (each failed before 2026-12): the caller's ppm beats the header's pixels_per_metre
(animal_tracking used the header unconditionally); a lost-tracking frame (1023) does not crash
hfoGUI getpos (NaN-propagating centre); header bytes that do not decode do not misalign the samples;
flip_y=False keeps positions centred; CLI event speeds are in cm/s at the event TIME (previously raw
pixels per frame, ppm ignored, indexed as if no frames were dropped).
"""
import struct
import numpy as np
import pytest

from hfoGUI.core import animal_tracking as AT
from hfoGUI.core.Tint_Matlab import getpos as H_getpos
from hfoGUI.cli import _compute_speed_at_events
from test_spatial_mapper import _import_spatial

_FM = _import_spatial("initialize_fMap")
S_getpos = _FM.grab_position_data.__globals__["getpos"]

FS, R_PX, PERIOD, PPM_TRUE, PPM_HDR = 50, 150.0, 20.0, 485.0, 300
CX, CY = 320.0, 240.0
V_TRUE = 2 * np.pi * R_PX / PERIOD * 100 / PPM_TRUE          # cm/s while moving (~9.72)


def _trajectory(n_move=1000, n_rest=500, lost=(), jump=None):
    """moving on a circle for n_move frames, then resting at one point for n_rest frames"""
    k = np.arange(n_move)
    x = CX + R_PX * np.cos(2 * np.pi * k / (PERIOD * FS))
    y = CY + R_PX * np.sin(2 * np.pi * k / (PERIOD * FS))
    x = np.r_[x, np.full(n_rest, x[-1])]
    y = np.r_[y, np.full(n_rest, y[-1])]
    x, y = np.round(x), np.round(y)
    for i in lost:
        x[i] = y[i] = 1023
    if jump is not None:
        x[jump] += 200
    return x, y


def _write_pos(path, x, y, header_extra=b""):
    n = len(x)
    hdr = (b"trial_date Thursday, 1 Sep 2016\r\n" + header_extra +
           b"timebase 50 hz\r\nsample_rate 50.0 hz\r\nbytes_per_timestamp 4\r\nbytes_per_coord 2\r\n"
           b"pixels_per_metre %d\r\nmin_x 0\r\nmax_x 768\r\nmin_y 0\r\nmax_y 574\r\n"
           b"pos_format t,x1,y1,x2,y2,numpix1,numpix2\r\nnum_pos_samples %d\r\ndata_start" % (PPM_HDR, n))
    body = b"".join(struct.pack(">i8h", i, int(x[i]), int(y[i]), 1023, 1023, 20, 0, 20, 0) for i in range(n))
    path.write_bytes(hdr + body + b"\r\ndata_end\r\n")
    return path


@pytest.fixture
def pos(tmp_path):
    x, y = _trajectory(lost=(300,), jump=600)
    return _write_pos(tmp_path / "s.pos", x, y, header_extra=b"comments caf\xe9 box 1\r\n")


@pytest.mark.parametrize("getpos", [AT.getpos, S_getpos], ids=["animal_tracking", "spatial"])
def test_explicit_ppm_beats_header(pos, getpos):
    x, y, t, fs = getpos(str(pos), PPM_TRUE)
    width = np.nanmax(x) - np.nanmin(x)
    assert width == pytest.approx(2 * R_PX * 100 / PPM_TRUE, rel=0.02)
    assert fs == 50 and t[1, 0] - t[0, 0] == pytest.approx(0.02)


def test_header_ppm_used_only_when_none(pos):
    x, *_ = AT.getpos(str(pos), None)
    assert np.nanmax(x) - np.nanmin(x) == pytest.approx(2 * R_PX * 100 / PPM_HDR, rel=0.02)


@pytest.mark.parametrize("getpos", [AT.getpos, S_getpos], ids=["animal_tracking", "spatial"])
def test_undecodable_header_byte_does_not_misalign(pos, getpos):
    x, y, t, _ = getpos(str(pos), PPM_TRUE)
    assert len(x) == 1500
    assert np.isnan(x[300, 0])                         # the lost frame is exactly where we put it
    assert np.isfinite(x[299, 0]) and np.isfinite(x[301, 0])


def test_hfogui_getpos_survives_lost_tracking(pos):
    x, y, t, _ = H_getpos(str(pos), "Linear Track", custom_ppm=PPM_TRUE)
    assert len(x) == 1500 and np.nanmean(np.abs(x)) < 2 * R_PX * 100 / PPM_TRUE


@pytest.mark.parametrize("getpos", [AT.getpos, S_getpos], ids=["animal_tracking", "spatial"])
def test_flip_y_false_keeps_positions_centred(pos, getpos):
    _, y_flip, *_ = getpos(str(pos), PPM_TRUE, flip_y=True)
    _, y_raw, *_ = getpos(str(pos), PPM_TRUE, flip_y=False)
    assert np.nanmax(np.abs(y_raw)) < R_PX * 100 / PPM_TRUE * 1.05
    assert np.allclose(y_raw, -y_flip, equal_nan=True)


def test_load_speed_is_cm_per_s(pos):
    t, v = AT.load_speed(pos, PPM_TRUE)
    moving = (t > 2) & (t < 18)
    resting = t > 22
    assert np.median(v[moving]) == pytest.approx(V_TRUE, rel=0.05)
    assert np.median(v[resting]) < 0.1
    assert np.nanmax(v) < 3 * V_TRUE                   # the 1-frame 200-px jump was removed


def test_cli_event_speed_uses_cm_s_and_time(tmp_path):
    # 2 s of lost tracking BEFORE the events: index-based lookup would shift every event by 100 frames
    x, y = _trajectory(lost=range(100, 200))
    p = _write_pos(tmp_path / "g.pos", x, y)
    events_ms = np.array([[10_000, 10_040], [25_000, 25_040], [19_980, 20_020]])
    v = _compute_speed_at_events(events_ms, p, PPM_TRUE)
    assert v[0] == pytest.approx(V_TRUE, rel=0.05)    # moving
    assert v[1] < 0.1                                  # resting
    assert v[0] > 5 * np.nanmax([v[1], 1e-3])


def test_cli_event_speed_header_fallback(tmp_path):
    x, y = _trajectory()
    p = _write_pos(tmp_path / "h.pos", x, y)
    v = _compute_speed_at_events(np.array([[10_000, 10_040]]), p, None)
    assert v[0] == pytest.approx(V_TRUE * PPM_TRUE / PPM_HDR, rel=0.05)


def test_uniform_speed_index_is_time(tmp_path):
    x, y = _trajectory(lost=range(100, 200))
    trace, fs = AT.uniform_speed(_write_pos(tmp_path / "u.pos", x, y), PPM_TRUE)
    assert fs == 50
    assert trace[int(10.0 * fs)] == pytest.approx(V_TRUE, rel=0.05)
    assert trace[int(25.0 * fs)] < 0.1
    assert np.all(np.isnan(trace[int(2.6 * fs):int(3.4 * fs)]))   # inside the 2-s gap
