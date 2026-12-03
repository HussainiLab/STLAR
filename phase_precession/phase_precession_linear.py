"""Theta phase precession for linear-track data (numpy/scipy only).

Inputs are plain arrays, so it works with any loader (e.g. STLAR's ReadEEG /
getpos / getspikes, or NSK-isolated's readers).

Pipeline
    1. theta phase from LFP: Butterworth band-pass (zero-phase) + Hilbert
    2. 1D position along the track, speed, run segmentation by travel direction
    3. per-direction 1D rate map -> place field (contiguous bins >= frac * peak)
    4. spikes inside the field during runs of that direction
       -> normalised in-field position (0..1, measured along the travel direction)
       -> theta phase at each spike
    5. circular-linear regression (Kempter et al. 2012 maximum-likelihood slope),
       Mardia circular-linear correlation, and a shuffle p-value

Sign convention: phase is the Hilbert angle of the band-passed LFP wrapped to
[0, 2*pi) (0 = LFP peak). Slope is in cycles per field length, so precession
shows up as a NEGATIVE slope.
"""

from dataclasses import dataclass, field
import numpy as np
from scipy import signal, stats
from scipy.ndimage import gaussian_filter1d


# ----------------------------------------------------------------------------
# theta phase
# ----------------------------------------------------------------------------
def theta_phase(lfp, fs, band=(6.0, 12.0), order=4):
    """Instantaneous theta phase in [0, 2*pi) for every LFP sample."""
    lfp = np.asarray(lfp, dtype=float)
    sos = signal.butter(order, band, btype="bandpass", fs=fs, output="sos")
    filt = signal.sosfiltfilt(sos, lfp - np.nanmean(lfp))
    return np.mod(np.angle(signal.hilbert(filt)), 2 * np.pi)


def phase_at(times, phase, fs, t0=0.0):
    """Theta phase at arbitrary times (nearest LFP sample)."""
    idx = np.rint((np.asarray(times) - t0) * fs).astype(int)
    idx = np.clip(idx, 0, len(phase) - 1)
    return phase[idx]


# ----------------------------------------------------------------------------
# track geometry and runs
# ----------------------------------------------------------------------------
def linear_axis(x, y=None):
    """1D position along the track. Uses x if y is None, else the first PC of (x, y)."""
    x = np.asarray(x, dtype=float)
    if y is None:
        return x
    xy = np.column_stack([x, np.asarray(y, dtype=float)])
    xy = xy - np.nanmean(xy, axis=0)
    ok = np.all(np.isfinite(xy), axis=1)
    _, _, vt = np.linalg.svd(xy[ok], full_matrices=False)
    return xy @ vt[0]


@dataclass
class Run:
    start: float
    stop: float
    direction: int  # +1 or -1


def find_runs(pos, t, speed_min=5.0, min_run_cm=50.0, smooth_s=0.25):
    """Contiguous epochs of fast movement in one direction along the track.

    pos in cm, t in s. Returns a list of Run.
    """
    pos = np.asarray(pos, dtype=float)
    t = np.asarray(t, dtype=float)
    dt = np.median(np.diff(t))
    sigma = max(smooth_s / dt, 1.0)
    p = gaussian_filter1d(np.nan_to_num(pos, nan=np.nanmean(pos)), sigma)
    v = np.gradient(p, t)
    state = np.where(v > speed_min, 1, np.where(v < -speed_min, -1, 0))
    runs = []
    i, n = 0, len(state)
    while i < n:
        if state[i] == 0:
            i += 1
            continue
        j = i
        while j + 1 < n and state[j + 1] == state[i]:
            j += 1
        if abs(p[j] - p[i]) >= min_run_cm:
            runs.append(Run(t[i], t[j], int(state[i])))
        i = j + 1
    return runs


def _in_runs(times, runs):
    mask = np.zeros(len(times), dtype=bool)
    for r in runs:
        mask |= (times >= r.start) & (times <= r.stop)
    return mask


# ----------------------------------------------------------------------------
# place field
# ----------------------------------------------------------------------------
def direction_rate_map(spike_t, spike_pos, pos, t, runs, bin_cm=2.0, sigma_bins=2.0,
                       edges=None):
    """Smoothed 1D rate map (Hz) from the runs given."""
    if edges is None:
        edges = np.arange(np.nanmin(pos), np.nanmax(pos) + bin_cm, bin_cm)
    dt = np.median(np.diff(t))
    in_run = _in_runs(t, runs)
    occ, _ = np.histogram(pos[in_run], edges)
    occ = occ * dt
    sp_in = _in_runs(spike_t, runs)
    cnt, _ = np.histogram(spike_pos[sp_in], edges)
    occ_s = gaussian_filter1d(occ, sigma_bins)
    cnt_s = gaussian_filter1d(cnt.astype(float), sigma_bins)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(occ_s > 0.05, cnt_s / occ_s, 0.0)
    return rate, edges


def find_field(rate, edges, frac=0.2, min_peak_hz=1.0, min_width_cm=10.0):
    """Contiguous bins around the peak with rate >= frac * peak. None if rejected."""
    if rate.max() < min_peak_hz:
        return None
    k = int(np.argmax(rate))
    thr = frac * rate[k]
    lo = k
    while lo > 0 and rate[lo - 1] >= thr:
        lo -= 1
    hi = k
    while hi < len(rate) - 1 and rate[hi + 1] >= thr:
        hi += 1
    start, stop = edges[lo], edges[hi + 1]
    if stop - start < min_width_cm:
        return None
    return float(start), float(stop)


# ----------------------------------------------------------------------------
# circular-linear statistics
# ----------------------------------------------------------------------------
def _best_slope(x, phi, slopes):
    """Maximise mean resultant length of phi - 2*pi*a*x over the slope grid."""
    z = np.exp(1j * phi)[None, :] * np.exp(-2j * np.pi * slopes[:, None] * x[None, :])
    r = np.abs(z.mean(axis=1))
    k = int(np.argmax(r))
    return slopes[k], r[k]


def circ_lin_regression(x, phi, slope_range=(-1.5, 1.5), n_grid=601):
    """Kempter et al. (2012) circular-linear fit: phi = 2*pi*a*x + phi0.

    x in [0, 1]; returns slope a (cycles per field length), offset phi0 (rad),
    and rho = mean resultant length of the residuals.
    """
    x = np.asarray(x, float)
    phi = np.asarray(phi, float)
    grid = np.linspace(*slope_range, n_grid)
    a, _ = _best_slope(x, phi, grid)
    # local refinement
    step = grid[1] - grid[0]
    fine = np.linspace(a - step, a + step, 201)
    a, rho = _best_slope(x, phi, fine)
    resid = phi - 2 * np.pi * a * x
    phi0 = np.mod(np.angle(np.mean(np.exp(1j * resid))), 2 * np.pi)
    return a, phi0, rho


def mardia_circ_lin_corr(x, phi):
    """Mardia (1976) circular-linear correlation r and chi-square p-value."""
    x = np.asarray(x, float)
    c, s = np.cos(phi), np.sin(phi)
    rxc = np.corrcoef(x, c)[0, 1]
    rxs = np.corrcoef(x, s)[0, 1]
    rcs = np.corrcoef(c, s)[0, 1]
    r2 = (rxc**2 + rxs**2 - 2 * rxc * rxs * rcs) / (1 - rcs**2)
    r2 = float(np.clip(r2, 0, 1))
    p = float(stats.chi2.sf(len(x) * r2, 2))
    return np.sqrt(r2), p


def shuffle_pvalue(x, phi, observed_rho, n_shuffle=500, slope_range=(-1.5, 1.5),
                   n_grid=241, seed=0):
    """P-value for rho by shuffling phases across spikes (breaks phase-position link)."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(*slope_range, n_grid)
    basis = np.exp(-2j * np.pi * grid[:, None] * x[None, :])  # (grid, n)
    ge = 0
    for _ in range(n_shuffle):
        z = np.exp(1j * rng.permutation(phi))[None, :] * basis
        if np.abs(z.mean(axis=1)).max() >= observed_rho:
            ge += 1
    return (ge + 1) / (n_shuffle + 1)


# ----------------------------------------------------------------------------
# top level
# ----------------------------------------------------------------------------
@dataclass
class PrecessionResult:
    direction: int
    field_cm: tuple
    n_spikes: int
    n_runs: int
    slope: float          # cycles per field length (negative = precession)
    offset: float         # rad
    rho: float            # mean resultant length of residuals
    mardia_r: float
    mardia_p: float
    shuffle_p: float
    x_norm: np.ndarray = field(repr=False, default=None)
    phase: np.ndarray = field(repr=False, default=None)


def analyse_unit(spike_t, pos, pos_t, lfp, lfp_fs, lfp_t0=0.0,
                 theta_band=(6.0, 12.0), speed_min=5.0, min_run_cm=50.0,
                 field_frac=0.2, min_peak_hz=1.0, min_spikes=30, n_shuffle=500,
                 phase=None):
    """Phase precession for one unit on a linear track.

    spike_t : spike times (s); pos : 1D position (cm) at pos_t (s);
    lfp : theta-band LFP channel at lfp_fs Hz (t = lfp_t0 + n / lfp_fs).
    Pass `phase` to reuse a precomputed theta_phase() across units.
    Returns a list of PrecessionResult (one per direction with a valid field).
    """
    spike_t = np.asarray(spike_t, float)
    pos = np.asarray(pos, float)
    pos_t = np.asarray(pos_t, float)
    if phase is None:
        phase = theta_phase(lfp, lfp_fs, theta_band)

    spike_pos = np.interp(spike_t, pos_t, pos)
    spike_ph = phase_at(spike_t, phase, lfp_fs, lfp_t0)
    runs_all = find_runs(pos, pos_t, speed_min, min_run_cm)
    edges = np.arange(np.nanmin(pos), np.nanmax(pos) + 2.0, 2.0)

    results = []
    for d in (+1, -1):
        runs = [r for r in runs_all if r.direction == d]
        if not runs:
            continue
        rate, _ = direction_rate_map(spike_t, spike_pos, pos, pos_t, runs, edges=edges)
        fld = find_field(rate, edges, field_frac, min_peak_hz)
        if fld is None:
            continue
        lo, hi = fld
        sel = _in_runs(spike_t, runs) & (spike_pos >= lo) & (spike_pos <= hi)
        if sel.sum() < min_spikes:
            continue
        x = (spike_pos[sel] - lo) / (hi - lo)
        if d < 0:                     # measure position along the direction of travel
            x = 1.0 - x
        ph = spike_ph[sel]
        a, phi0, rho = circ_lin_regression(x, ph)
        mr, mp = mardia_circ_lin_corr(x, ph)
        sp = shuffle_pvalue(x, ph, rho, n_shuffle) if n_shuffle else np.nan
        results.append(PrecessionResult(d, fld, int(sel.sum()), len(runs), a, phi0,
                                        rho, mr, mp, sp, x, ph))
    return results


def plot_precession(res, ax=None):
    """Phase vs normalised position (two cycles), with the fitted line."""
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    x, p = res.x_norm, res.phase
    ax.scatter(np.r_[x, x], np.r_[p, p + 2 * np.pi], s=4, c="k", alpha=0.5)
    xs = np.array([0, 1.0])
    for k in (0, 1, 2):
        ax.plot(xs, 2 * np.pi * res.slope * xs + res.offset + 2 * np.pi * (k - 1),
                "r", lw=1.5)
    ax.set_ylim(0, 4 * np.pi)
    ax.set_xlabel("Position in field (travel direction)")
    ax.set_ylabel("Theta phase (rad)")
    ax.set_title(f"dir {res.direction:+d}  slope {res.slope:.2f} cyc/field  "
                 f"rho {res.rho:.2f}  n={res.n_spikes}")
    return ax
