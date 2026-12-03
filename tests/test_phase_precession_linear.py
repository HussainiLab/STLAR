"""Synthetic check: known precession slope should be recovered; a no-precession control should not.

Runs standalone (`python tests/test_phase_precession_linear.py`) or under pytest.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phase_precession import phase_precession_linear as pp  # noqa: E402

FS_LFP, FS_POS, TRACK, SPEED, DUR = 250.0, 50.0, 200.0, 20.0, 600.0
F_THETA = 8.0


def _make_track(rng):
    t_pos = np.arange(0, DUR, 1 / FS_POS)
    period = 2 * TRACK / SPEED
    tri = (t_pos % period) / period
    pos = np.where(tri < 0.5, 2 * tri, 2 - 2 * tri) * TRACK   # back-and-forth, 0..200 cm
    direction = np.where(tri < 0.5, 1, -1)

    t_lfp = np.arange(0, DUR, 1 / FS_LFP)
    lfp = np.cos(2 * np.pi * F_THETA * t_lfp) + 0.3 * rng.standard_normal(len(t_lfp))
    return t_pos, pos, direction, lfp


def _simulate(slope_true, t_pos, pos, direction, rng):
    """Spikes by thinning a 1 kHz process; preferred phase = pi + 2*pi*slope*x_travel."""
    ts = np.arange(0, DUR, 0.001)
    p = np.interp(ts, t_pos, pos)
    d = np.interp(ts, t_pos, direction)
    c, w = 100.0, 40.0                                # field 80..120 cm
    lo, hi = c - w / 2, c + w / 2
    inside = (p >= lo) & (p <= hi)
    x = (p - lo) / (hi - lo)
    x = np.where(d > 0, x, 1 - x)
    th = 2 * np.pi * F_THETA * ts
    pref = np.pi + 2 * np.pi * slope_true * x
    rate = 15.0 * inside * np.exp(2.0 * (np.cos(th - pref) - 1))
    keep = rng.random(len(ts)) < rate * 0.001
    return ts[keep]


def test_recovers_planted_slope():
    rng = np.random.default_rng(1)
    t_pos, pos, direction, lfp = _make_track(rng)
    spk = _simulate(-0.7, t_pos, pos, direction, rng)
    res = pp.analyse_unit(spk, pos, t_pos, lfp, FS_LFP, n_shuffle=300)
    assert res, "no fields found"
    for r in res:
        assert abs(r.slope - (-0.7)) < 0.2, f"slope not recovered: {r.slope}"
        assert r.shuffle_p < 0.01, f"shuffle p not significant: {r.shuffle_p}"


def test_control_has_no_precession():
    rng = np.random.default_rng(1)
    t_pos, pos, direction, lfp = _make_track(rng)
    spk = _simulate(0.0, t_pos, pos, direction, rng)
    res = pp.analyse_unit(spk, pos, t_pos, lfp, FS_LFP, n_shuffle=300)
    assert res, "no fields found"
    # rho is high for ANY phase-locked unit; precession must be judged by slope
    # away from 0 PLUS a significant shuffle/Mardia p, not rho alone.
    for r in res:
        assert abs(r.slope) < 0.25, f"spurious slope: {r.slope}"
        assert r.shuffle_p > 0.05, f"spurious significance: {r.shuffle_p}"


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    t_pos, pos, direction, lfp = _make_track(rng)
    for slope_true in (-0.7, 0.0):
        spk = _simulate(slope_true, t_pos, pos, direction, rng)
        res = pp.analyse_unit(spk, pos, t_pos, lfp, FS_LFP, n_shuffle=300)
        print(f"\ntrue slope {slope_true:+.2f}  spikes {len(spk)}")
        for r in res:
            print(f"  dir {r.direction:+d} field {r.field_cm}  n={r.n_spikes} "
                  f"runs={r.n_runs} slope={r.slope:+.2f} rho={r.rho:.2f} "
                  f"mardia_r={r.mardia_r:.2f} p_mardia={r.mardia_p:.1e} "
                  f"p_shuf={r.shuffle_p:.3f}")
    print("\nOK")
