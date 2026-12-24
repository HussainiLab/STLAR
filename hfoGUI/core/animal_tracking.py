"""
Standalone animal tracking utilities: position loading and speed computation.

Copy this file into another project to reuse tracking from Axona `.pos` files.

Public functions:
- grab_position_data(pos_path: str, ppm: int) -> (pos_x, pos_y, pos_t, (width_x, width_y))
- speed2D(x, y, t) -> np.ndarray

Dependencies: numpy, scipy (ndimage), struct, os
"""

from __future__ import division, print_function
import os
import struct
import numpy as np
from scipy.ndimage import convolve


def grab_position_data(pos_path: str, ppm: int) -> tuple:
    """
    Extracts position data and corrects bad tracking from an Axona `.pos` file.

    Params:
        pos_path (str): Absolute path to the `.pos` file
        ppm (int|None): Pixels per metre. Used as given; None -> the .pos header value

    Returns:
        Tuple: (pos_x, pos_y, pos_t, (pos_x_width, pos_y_width))
        - pos_x, pos_y, pos_t: column arrays of x, y coordinates and time
        - pos_x_width: max(pos_x) - min(pos_x)
        - pos_y_width: max(pos_y) - min(pos_y)
    """

    print("    → Reading .pos file...")
    x, y, t, Fs_pos = getpos(pos_path, ppm)
    print("    → .pos file loaded, correcting timestamps...")

    # Correcting pos_t length mismatches
    new_pos_t = np.copy(t).flatten()
    if len(new_pos_t) < len(x):
        while len(new_pos_t) < len(x):
            new_pos_t = np.append(new_pos_t, float(new_pos_t[-1] + 0.02))
    elif len(new_pos_t) > len(x):
        new_pos_t = new_pos_t[:len(x)]

    print("    → Extracting and centering coordinates...")
    pos_x = x
    pos_y = y
    pos_t = new_pos_t.reshape((len(new_pos_t), 1))

    center = centerBox(pos_x, pos_y)
    pos_x = pos_x - center[0]
    pos_y = pos_y - center[1]

    print("    → Removing bad tracking...")
    pos_x, pos_y, pos_t = remBadTrack(pos_x, pos_y, pos_t, 2)

    non_nan = np.where(~np.isnan(pos_x))[0]
    pos_t = pos_t[non_nan]
    pos_x = pos_x[non_nan]
    pos_y = pos_y[non_nan]

    print("    → Smoothing position data...")
    # Boxcar smoothing via convolution (window ~0.4 seconds)
    win = int(np.ceil(0.4 * Fs_pos))
    if win < 1:
        win = 1
    B = np.ones((win, 1)) / float(win)
    pos_x = convolve(pos_x, B, mode="nearest")
    pos_y = convolve(pos_y, B, mode="nearest")

    print("    → Position data processing complete")
    pos_x_width = float(np.nanmax(pos_x) - np.nanmin(pos_x))
    pos_y_width = float(np.nanmax(pos_y) - np.nanmin(pos_y))

    return pos_x, pos_y, pos_t, (pos_x_width, pos_y_width)


def _pos_header_and_data(pos_fpath):
    """Return (header dict, raw sample bytes) of an Axona .pos file. The data block is located in the
    RAW bytes (between 'data_start' and '\\r\\ndata_end'); reconstructing it from decoded header lines
    misaligns the samples whenever a header line does not round-trip exactly."""
    with open(pos_fpath, "rb") as f:
        raw = f.read()
    i = raw.find(b"data_start")
    if i < 0:
        raise ValueError("No data_start in %s" % pos_fpath)
    j = raw.find(b"\r\ndata_end", i)
    data = raw[i + len("data_start"): (j if j >= 0 else len(raw))]
    hdr = {}
    for line in raw[:i].decode("latin-1").splitlines():
        parts = line.strip().split(None, 1)
        if parts:
            hdr[parts[0]] = parts[1].strip() if len(parts) > 1 else ""
    return hdr, data


def getpos(pos_fpath, ppm=None, method="", flip_y=True):
    """
    Read an Axona `.pos` file (pos_format t,x1,y1,x2,y2,numpix1,numpix2) and return positions.

    ppm: pixels per metre. The CALLER's value is used when given; the header's pixels_per_metre only
    when ppm is None. (The header value is wrong for some rigs/eras, e.g. 300 instead of 485 for the
    2016-2018 AD-LFP recordings, so it must never silently override an explicit value.)
    method='raw' returns pixel coordinates and timestamps in timebase units (frame counts).

    Returns:
        x, y (cm, centred on the tracked range, y flipped if flip_y), t (s) as column arrays,
        and the position sample rate (Hz).
    """
    hdr, data = _pos_header_and_data(pos_fpath)
    fmt = hdr.get("pos_format", "")
    if "t,x1,y1,x2,y2,numpix1,numpix2" not in fmt:
        raise ValueError("Unsupported pos_format %r in %s" % (fmt, pos_fpath))
    sample_rate = float(hdr.get("sample_rate", "50").split()[0])
    timebase = float(hdr.get("timebase", "50").split()[0])
    if ppm is None:
        ppm = float(hdr.get("pixels_per_metre", "nan").split()[0])
        if not np.isfinite(ppm) or ppm <= 0:
            raise ValueError("No ppm given and no valid pixels_per_metre in %s" % pos_fpath)

    rec = struct.calcsize(">i8h")
    n = len(data) // rec
    n_hdr = hdr.get("num_pos_samples", "").split()
    if n_hdr and n_hdr[0].isdigit():
        n = min(n, int(n_hdr[0]))
    pos_data = np.asarray(struct.unpack(">" + "i8h" * n, data[:n * rec]), dtype=float).reshape((n, 9))

    x = pos_data[:, 1].reshape(-1, 1)
    y = pos_data[:, 2].reshape(-1, 1)
    t = pos_data[:, 0].reshape(-1, 1)
    if method == "raw":
        return x, y, t, sample_rate

    t = t / timebase
    x[x == 1023] = np.nan            # Axona marks lost tracking with 1023
    y[y == 1023] = np.nan
    didFix, fixedPost = fixTimestamps(t, 1.0 / sample_rate)
    if didFix:
        t = fixedPost
    t = t - t[0]
    x, y = arena_config(x, y, ppm, center=centerBox(x, y), flip_y=flip_y)
    x, y, t = removeNan(x, y, t)
    return x.reshape((len(x), 1)), y.reshape((len(y), 1)), t.reshape((len(t), 1)), sample_rate


def arena_config(posx, posy, ppm, center, flip_y=True):
    center = center
    conversion = ppm
    posx = 100 * (posx - center[0]) / conversion
    if flip_y:
        posy = 100 * (-posy + center[1]) / conversion
    else:
        posy = 100 * (posy - center[1]) / conversion
    return posx, posy


def removeNan(posx, posy, post):
    removeNanFlag = True
    while removeNanFlag:
        if len(posx) and np.isnan(posx[-1]):
            posx = posx[:-1]
            posy = posy[:-1]
            post = post[:-1]
        else:
            removeNanFlag = False
    return posx, posy, post


def centerBox(posx, posy):
    posx = posx[~np.isnan(posx)]
    posy = posy[~np.isnan(posy)]
    NE = np.array([np.amax(posx), np.amax(posy)])
    NW = np.array([np.amin(posx), np.amax(posy)])
    SW = np.array([np.amin(posx), np.amin(posy)])
    SE = np.array([np.amax(posx), np.amin(posy)])
    return findCenter(NE, NW, SW, SE)


def findCenter(NE, NW, SW, SE):
    x = np.mean([np.amax([NE[0], SE[0]]), np.amin([NW[0], SW[0]])])
    y = np.mean([np.amax([NW[1], NE[1]]), np.amin([SW[1], SE[1]])])
    return np.array([x, y])


def fixTimestamps(post, dt=0.02):
    post = np.asarray(post, dtype=float).flatten()
    first = float(post[0])
    N = len(post)
    uniquePost = np.unique(post)
    if len(uniquePost) != N:
        didFix = True
        numZeros = 0
        while True:
            if post[-1 - numZeros] == 0:
                numZeros += 1
            else:
                break
        fixedPost = first + np.arange(N - numZeros) * dt
        fixedPost = fixedPost.reshape((len(fixedPost), 1))
    else:
        didFix = False
        fixedPost = []
    return didFix, fixedPost


def remBadTrack(x, y, t, threshold):
    remInd = []
    diffx = np.diff(x, axis=0)
    diffy = np.diff(y, axis=0)
    diffR = np.sqrt(diffx ** 2 + diffy ** 2)
    diffR[np.isnan(diffR)] = threshold
    ind = np.where((diffR > threshold))[0]
    if len(ind) == 0:
        return x, y, t
    if ind[-1] == len(x):
        offset = 2
    else:
        offset = 1
    for index in range(len(ind) - offset):
        if ind[index + 1] == ind[index] + 1:
            remInd.append(ind[index] + 1)
        else:
            idx = np.where(x[ind[index] + 1 : ind[index + 1] + 1 + 1] == x[ind[index] + 1])[0]
            if len(idx) == len(x[ind[index] + 1 : ind[index + 1] + 1 + 1]):
                remInd.extend(list(range(ind[index] + 1, ind[index + 1] + 1 + 1)))
    keep_ind = np.setdiff1d(np.arange(len(x)), remInd)
    x = x[keep_ind]
    y = y[keep_ind]
    t = t[keep_ind]
    return x.reshape((len(x), 1)), y.reshape((len(y), 1)), t.reshape((len(t), 1))


def speed2D(x, y, t):
    """Calculates an averaged/smoothed 2D speed from position.

    Inputs are column arrays (N×1). Output is 1D array length N.
    """
    N = len(x)
    v = np.zeros((N, 1))
    for index in range(1, N - 1):
        v[index] = np.sqrt((x[index + 1] - x[index - 1]) ** 2 + (y[index + 1] - y[index - 1]) ** 2) / (
            t[index + 1] - t[index - 1]
        )
    v[0] = v[1]
    v[-1] = v[-2]
    v = v.flatten()
    kernel_size = 12
    kernel = np.ones(kernel_size) / kernel_size
    v_convolved = np.convolve(v, kernel, mode="same")
    return v_convolved


def load_speed(pos_path, ppm=None):
    """
    Speed (cm/s) of the animal from an Axona .pos file, with the standard pipeline: positions in cm
    (ppm as given, header value only if None), bad-tracking jumps (> 2 cm/frame) and lost-tracking
    samples removed, 0.4-s boxcar smoothing of x/y, then speed2D.

    Returns (t, speed): times (s) of the retained frames and the speed there (1-D arrays). Frames
    are NOT evenly spaced after removal - look speeds up by time (speed_at_times / uniform_speed),
    never by index.
    """
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        x, y, t, _ = grab_position_data(str(pos_path), ppm)
    t = np.asarray(t, dtype=float).ravel()
    v = np.asarray(speed2D(np.asarray(x).reshape(-1, 1), np.asarray(y).reshape(-1, 1), t.reshape(-1, 1)),
                   dtype=float).ravel()
    return t, v


def speed_at_times(t, speed, times_s, max_gap_s=0.5):
    """Interpolate only within retained-frame intervals no longer than max_gap_s.

    Exact retained samples remain valid even beside a long gap; no extrapolation
    is performed. Non-finite time/speed pairs are treated as missing samples.
    """
    t = np.asarray(t, dtype=float).ravel()
    speed = np.asarray(speed, dtype=float).ravel()
    if t.size != speed.size:
        raise ValueError("t and speed must have the same length")
    q = np.atleast_1d(np.asarray(times_s, dtype=float))
    valid = np.isfinite(t) & np.isfinite(speed)
    t, speed = t[valid], speed[valid]
    out = np.full(q.shape, np.nan, dtype=float)
    if not t.size:
        return out
    order = np.argsort(t, kind="stable")
    t, speed = t[order], speed[order]
    # Retain the last value for duplicate timestamps, as np.interp does.
    keep = np.r_[t[1:] != t[:-1], True]
    t, speed = t[keep], speed[keep]
    idx = np.searchsorted(t, q, side="left")
    exact = (idx < t.size) & (t[np.minimum(idx, t.size - 1)] == q)
    out[exact] = speed[idx[exact]]
    inside = (idx > 0) & (idx < t.size) & ~exact & np.isfinite(q)
    right = idx[inside]
    left = right - 1
    allowed = (t[right] - t[left]) <= max_gap_s
    values = np.full(right.shape, np.nan)
    values[allowed] = np.interp(q[inside][allowed], t, speed)
    out[inside] = values
    return out


def uniform_speed(pos_path, ppm=None, fs=50.0, max_gap_s=0.5):
    """(speed_trace, fs): speed resampled onto t = k/fs from 0 s, so trace[int(time*fs)] is the speed
    at `time`. NaN across tracking gaps longer than max_gap_s."""
    t, v = load_speed(pos_path, ppm)
    t = np.asarray(t, dtype=float).ravel()
    finite_t = t[np.isfinite(t)]
    if not finite_t.size:
        return np.array([], dtype=float), float(fs)
    grid = np.arange(0.0, np.max(finite_t) + 0.5 / fs, 1.0 / fs)
    return speed_at_times(t, v, grid, max_gap_s), float(fs)


__all__ = ["grab_position_data", "getpos", "speed2D", "load_speed", "speed_at_times", "uniform_speed"]
