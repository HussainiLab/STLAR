"""Spatial mapper: position-resolved, speed-gated band power and .egf anti-aliasing.

Three defects fixed together (2026-12); each test below fails on the old code:

1. Binned (polar / 4x4) maps copied a chunk's WHOLE-CHUNK power onto every bin visited during
   that chunk and wrote 0 into unvisited bins. Every visited bin therefore got the same value
   (no spatial information within a chunk), and averaging the maps over chunks measured how often
   a bin was visited rather than the power recorded there.
2. The speed filter (--speed-min/--speed-max) removed POSITION samples only; the LFP power always
   came from the whole chunk, so "rest" and "active" runs analysed identical LFP. Bin geometry was
   also recomputed from the filtered positions, so a gate moved the arena centre.
3. .egf data were low-passed at 1200 Hz and then decimated to 1200 Hz (Nyquist 600 Hz), so
   600-1200 Hz content aliased into 0-600 Hz, e.g. 700-950 Hz into the 250-500 Hz Fast Ripple band.
"""
import numpy as np
import pytest
from scipy.signal import welch

from test_spatial_mapper import _import_spatial

FM = _import_spatial("initialize_fMap")
downsample_egf = FM.grab_lfp.__globals__["downsample_egf"]
FS = 1200
POS_DT = 0.02
THETA = {"Theta": np.array([4, 12])}


def _band_power(x, fs, lo, hi):
    f, p = welch(x, fs=fs, nperseg=fs)
    m = (f >= lo) & (f <= hi)
    return np.trapezoid(p[m], f[m])


# ── 3. anti-aliasing ──────────────────────────────────────────────────────────

def test_egf_downsampling_removes_content_above_new_nyquist():
    t = np.arange(0, 20, 1 / 4800)
    y = downsample_egf(np.sin(2 * np.pi * 900 * t))          # 900 Hz would alias to 300 Hz
    assert _band_power(y, FS, 250, 500) < 1e-3 * 0.5


def test_egf_downsampling_keeps_fast_ripple_band():
    t = np.arange(0, 20, 1 / 4800)
    y = downsample_egf(np.sin(2 * np.pi * 300 * t) + np.sin(2 * np.pi * 480 * t))
    for f0 in (300, 480):
        assert _band_power(y, FS, f0 - 5, f0 + 5) == pytest.approx(0.5, rel=0.05)


def test_egf_downsampling_rejects_non_integer_factor():
    with pytest.raises(ValueError):
        downsample_egf(np.zeros(100), recorded_fs=4800, target_fs=1000)


# ── segment power estimator ───────────────────────────────────────────────────

def test_segment_band_power_matches_sinusoid_power():
    t = np.arange(0, 20, 1 / FS)
    seg_t, pows = FM.segment_band_powers(2.0 * np.sin(2 * np.pi * 8 * t), FS, THETA)
    assert np.median(pows["Theta"]) == pytest.approx(2.0, rel=0.05)       # A^2 / 2
    assert np.all(np.diff(seg_t) == pytest.approx(0.5))                     # 1-s segments, 50% overlap


def test_speed_gate_requested_only_for_non_default_ranges():
    assert not FM.speed_gate_requested(0, 100)
    assert FM.speed_gate_requested(0, 5)
    assert FM.speed_gate_requested(5, 100)


# ── synthetic session helpers ─────────────────────────────────────────────────

def _session(blocks, block_s=10.0, radius=30.0, amp_centre=1.0, amp_edge=3.0, seed=0):
    """blocks: sequence of 'C' (centre) or edge angle in degrees. Returns pos and LFP."""
    rng = np.random.default_rng(seed)
    pos_t = np.arange(0, len(blocks) * block_s, POS_DT)
    x = np.zeros_like(pos_t); y = np.zeros_like(pos_t)
    lfp_t = np.arange(0, len(blocks) * block_s, 1 / FS)
    amp = np.zeros_like(lfp_t)
    for i, b in enumerate(blocks):
        m = (pos_t >= i * block_s) & (pos_t < (i + 1) * block_s)
        ml = (lfp_t >= i * block_s) & (lfp_t < (i + 1) * block_s)
        if b == "C":
            x[m] = rng.normal(0, 0.5, m.sum()); y[m] = rng.normal(0, 0.5, m.sum()); amp[ml] = amp_centre
        else:
            x[m] = radius * np.cos(np.deg2rad(b)); y[m] = radius * np.sin(np.deg2rad(b)); amp[ml] = amp_edge
    lfp = amp * np.sin(2 * np.pi * 8 * lfp_t) + rng.normal(0, 0.01, len(lfp_t))
    return pos_t, x, y, lfp


EDGES = [0, 90, 180, 270]          # visiting all four makes the tracked range span the arena


def test_polar_map_resolves_power_within_a_chunk():
    # one 40-s chunk: centre, edge, centre, edge -> old code gave both rings the same power
    pos_t, x, y, lfp = _session(["C", 0, "C", 180] + EDGES)
    seg_t, pows = FM.segment_band_powers(lfp, FS, THETA)
    out = FM.compute_polar_binned_analysis(x, y, pos_t, 2, 40.0, seg_t, pows)
    chunk0 = out["bin_power_timeseries"]["Theta"][:, :, 0]
    inner, outer = np.nanmean(chunk0[0]), np.nanmean(chunk0[1])
    assert outer / inner > 5            # true ratio (3/1)^2 = 9


def test_polar_mean_power_is_not_weighted_by_visit_frequency():
    # same LFP amplitude everywhere; edge sector at 0 deg visited in ONE of ten chunks only
    blocks = [0] + ["C"] * 9 + [90, 180, 270] + ["C"] * 7
    pos_t, x, y, lfp = _session(blocks, amp_centre=1.0, amp_edge=1.0)
    seg_t, pows = FM.segment_band_powers(lfp, FS, THETA)
    out = FM.compute_polar_binned_analysis(x, y, pos_t, 10, 20.0, seg_t, pows)
    mean = out["bin_mean_power"]["Theta"]
    sector_east = 4                     # arctan2 sector containing angle 0
    assert mean[1, sector_east] == pytest.approx(np.nanmean(mean[0]), rel=0.1)
    # chunks that never visited the bin hold NaN, not 0
    ts = out["bin_power_timeseries"]["Theta"][1, sector_east]
    assert np.isnan(ts[5]) and not np.any(ts == 0)


def test_speed_gate_gates_the_lfp_not_just_the_positions():
    # rest at centre (amp 1) alternating with moving along the edge (amp 3)
    blocks = ["C", 0, "C", 90, "C", 180, "C", 270]
    pos_t, x, y, lfp = _session(blocks)
    moving = np.array([blocks[int(t // 10)] != "C" for t in pos_t])
    seg_t, pows = FM.segment_band_powers(lfp, FS, THETA)
    n_chunks, cs = 1, 80.0
    for gate, expected in ((~moving, 0.5), (moving, 4.5)):
        valid = FM.gate_segments(seg_t, 1.0, pos_t, gate)
        chunk = FM.gated_chunk_powers(seg_t, pows, valid, n_chunks, cs)["Theta"][0, 0]
        assert chunk == pytest.approx(expected, rel=0.1)
    # a segment straddling a rest/moving boundary is excluded from both
    straddle = np.argmin(np.abs(seg_t - 10.0))
    assert not FM.gate_segments(seg_t, 1.0, pos_t, ~moving)[straddle]
    assert not FM.gate_segments(seg_t, 1.0, pos_t, moving)[straddle]


def test_gated_chunk_without_valid_segments_is_nan():
    pos_t, x, y, lfp = _session(["C", "C"])
    seg_t, pows = FM.segment_band_powers(lfp, FS, THETA)
    valid = FM.gate_segments(seg_t, 1.0, pos_t, np.zeros(len(pos_t), dtype=bool))
    assert np.isnan(FM.gated_chunk_powers(seg_t, pows, valid, 2, 10.0)["Theta"][0, 0])


def test_bin_geometry_does_not_move_with_the_speed_gate():
    # gating to the (jittered) centre frames must keep them in the INNER ring; the old code
    # re-normalised the gated positions to [-1, 1] and pushed the jitter into the outer ring
    blocks = ["C", 0, "C", 90, "C", 180, "C", 270]
    pos_t, x, y, lfp = _session(blocks)
    centre = np.array([blocks[int(t // 10)] == "C" for t in pos_t])
    seg_t, pows = FM.segment_band_powers(lfp, FS, THETA)
    out = FM.compute_polar_binned_analysis(x, y, pos_t, 1, 80.0, seg_t, pows, frame_gate=centre)
    assert out["bin_segment_count"][0].sum() > 0
    assert out["bin_segment_count"][1].sum() == 0
    assert out["bin_occupancy"][1].sum() == 0


def test_rectangular_bins_are_position_resolved_and_nan_when_unvisited():
    blocks = [45] + ["C"] * 9 + [135, 225, 315] + ["C"] * 7      # corners for the range
    pos_t, x, y, lfp = _session(blocks, amp_centre=1.0, amp_edge=3.0)
    seg_t, pows = FM.segment_band_powers(lfp, FS, THETA)
    out = FM.compute_binned_freq_analysis(x, y, pos_t, 10, 20.0, seg_t, pows)
    mean = out["bin_mean_power"]["Theta"]
    corner = mean[3, 3]                                          # 45 deg -> +x, +y corner
    centre = np.nanmean([mean[1, 1], mean[1, 2], mean[2, 1], mean[2, 2]])
    assert corner / centre == pytest.approx(9, rel=0.2)
    assert np.isnan(out["bin_power_timeseries"]["Theta"][3, 3, 5])
    assert out["bin_statistics"]["Theta"]["mean"] is out["bin_mean_power"]["Theta"]
