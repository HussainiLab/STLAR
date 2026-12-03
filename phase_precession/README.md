# Theta phase precession (experimental)

> **Status: EXPERIMENTAL.** The plumbing and statistics are cross-validated
> against a reference implementation on real recordings (slopes reproduce to
> ~0.001 on two CCR2 linear-track units), but **sensitivity to genuine
> precession is unproven** — neither validation unit precesses, so a true
> positive has never been observed end to end.
> This lives on the `feature/spike-lfp-coupling` branch and is deliberately
> kept off `main` while the STLAR manuscript is under submission. Nothing here
> is imported by the STLAR CLI, GUI, or spatial_mapper, so `main` behaviour is
> unaffected. The branch is named for its eventual scope (phase precession,
> phase locking/PPC, replay) but currently contains phase precession only.

Theta phase precession for linear-track data. Pure `numpy`/`scipy` — no new
dependencies beyond what STLAR already pins.

## Why it lives in STLAR

STLAR already has the Axona loaders this analysis needs
(`hfoGUI/core/Tint_Matlab.py`):

| Need | STLAR function |
|---|---|
| LFP trace + sampling rate | `ReadEEG` |
| Position (cm) | `getpos` (`arena='Linear Track'`, `custom_ppm`) |
| Spike times | `getspikes` / `importspikes` |
| Cluster assignment | `read_cut` |
| Channel selection | `get_active_eeg`, `is_egf_active` |

NSK-isolated has position/tetrode/cut readers but **no `.eeg`/`.egf` reader**,
which is why STLAR is the better host.

## Pipeline

1. Theta phase from LFP: zero-phase Butterworth band-pass (default 6–12 Hz) + Hilbert.
2. 1D position along the track; runs segmented by travel direction and speed.
3. Per-direction smoothed 1D rate map → place field (contiguous bins ≥ `field_frac` × peak).
4. Spikes inside the field during runs of that direction → normalised in-field
   position (0–1, **measured along the direction of travel**) + theta phase per spike.
5. Circular-linear regression (Kempter et al. 2012 maximum-likelihood slope),
   Mardia (1976) circular-linear correlation, and a phase-shuffle p-value.

**Sign convention:** phase is the Hilbert angle of the band-passed LFP wrapped to
[0, 2π) (0 = LFP peak). Slope is in **cycles per field length**, so precession is a
**negative** slope.

## Usage

```python
from phase_precession import analyse_unit, plot_precession, theta_phase

results = analyse_unit(
    spike_t,        # spike times (s)
    pos_cm,         # 1D position along track (cm)
    pos_t,          # position timestamps (s)
    lfp,            # LFP trace
    lfp_fs,         # LFP sampling rate (Hz)
    lfp_t0=0.0,     # LFP start time (s)
)

for r in results:                      # one result per travel direction
    print(r.direction, r.slope, r.shuffle_p)
    plot_precession(r)
```

Reuse the phase across units in a session (it is the expensive step):

```python
phase = theta_phase(lfp, lfp_fs, band=(6.0, 12.0))
results = analyse_unit(spike_t, pos_cm, pos_t, lfp, lfp_fs, phase=phase)
```

## Interpreting the output

`PrecessionResult` fields: `direction`, `field_cm`, `n_spikes`, `n_runs`,
`slope`, `offset`, `rho`, `mardia_r`, `mardia_p`, `shuffle_p`.

**Do not judge precession by `rho` alone.** `rho` (mean resultant length of the
residuals) is high for *any* phase-locked unit, including one with zero slope.
Call precession only when the **slope is away from 0** *and* the
**shuffle/Mardia p is significant**. The synthetic control below demonstrates
this failure mode directly.

## Validation so far

### Synthetic (`tests/test_phase_precession_linear.py`)

| Planted slope | Recovered (dir +1 / −1) | shuffle p |
|---|---|---|
| −0.70 | −0.83 / −0.72 | 0.003 / 0.003 |
| 0.00 (control) | +0.05 / −0.01 | 0.163 / 0.784 |

```bash
python -m pytest tests/test_phase_precession_linear.py -v
```

### Real data — cross-validated against an independent implementation

Run on two CCR2 linear-track units (Axona; `.pos` + `.egf` + tetrode/`.cut`),
chosen as the best available: interior place fields (**not** touching the track
ends) with the highest spike counts, one WT and one KO. Compared against the
established `lt_speed_precession.py` Kempter implementation on **identical**
spike selections:

| Unit | n | established slope | this module | established ρ | this module ρ* |
|---|---|---|---|---|---|
| L242 M37 WT T4U4 B3 out | 271 | −0.4800 | **−0.4810** | −0.0873 | 0.0886 |
| L272 M43 KO T1U1 W2 in | 138 | −0.5825 | **−0.5829** | −0.0983 | 0.1043 |

Slopes agree to within the slope-grid resolution (~0.0025 cyc/field), i.e. the
regression here reproduces the reference implementation.

\* **ρ is not the same quantity in the two implementations** — the reference
reports Kempter's *signed* circular-linear correlation, while
`circ_lin_regression` returns the *mean resultant length of the residuals*
(always ≥ 0). Both are near zero here; the numerical closeness is coincidence.
Use `mardia_circ_lin_corr` for a signed correlation.

Swapping the phase-extraction method (FFT band-pass → Butterworth + Hilbert,
both 6–10 Hz) gives per-sample phase agreement R = 0.90 / 0.99 and shifts the
slopes only slightly (−0.481 → −0.423, −0.583 → −0.502), with the same sign and
the same (null) significance.

**Neither unit shows precession** (shuffle p 0.35–0.63), which *matches the
prior independent analysis of this dataset* — so this confirms the plumbing and
the statistics, **not** the module's sensitivity to genuine precession.

That dataset could not have demonstrated sensitivity either way. Across all 238
fitted fields the significant-hit rate is 17/238 = 7.1% against 5% expected
(binomial p = 0.090, i.e. **at chance**), because: median field length is 40 cm
on an 87 cm track (46% of the environment, vs 10–25% in classic precession
work); 202/238 fields abut a track end, clipping the in-field position axis; and
theta phase locking is far too weak to carry a phase shift (MRL median 0.037).
WT animals show no precession either, which is the tell — WT place cells on a
linear track reliably precess.

**Proving sensitivity needs a dataset known to contain precession**: CA1
pyramidal place cells with genuine complex-spike bursting, a ≥1 m track or
arena, and strong theta locking.

Scripts (both live with that project, not in STLAR):
`scripts/stlar_precession_validation.py` (the cross-check above) and
`scripts/lt_precession_viability.py` (the chance-rate / locking analysis).

## Caveats — read before using on real data

- **Sensitivity to real precession is still unproven** — see above: the only
  real units tested are from a dataset with no precession.
- **Clock alignment verified for the Axona/CCR2 layout**: spike times and
  position times share a clock in seconds from session start, and the LFP
  sample index is `round(spike_t * fs)`. Re-verify for any other rig.
- **`.eeg` is 250 Hz, `.egf` is ~4.8 kHz.** Pass the correct `lfp_fs`, and set
  `lfp_t0` if the LFP does not start at t=0.
- `ReadEEG` uses the deprecated `np.fromstring`.
- **Position must be in cm** — check `custom_ppm` in `getpos`. PPM depends on
  camera height and arena size and must be recalibrated when the setup changes.
- **Defaults are guesses** to tune per track: `speed_min=5.0` cm/s,
  `min_run_cm=50.0`, `field_frac=0.2`, `min_peak_hz=1.0`, `theta_band=(6, 12)`.
  The CCR2 pipeline uses 6–10 Hz and a 10–60 cm field-length cap instead.
- **Exclude fields touching the track ends.** On an ~85 cm track, 202/238 fitted
  fields abutted an end; `find_field` does not filter these, so screen them out
  downstream or the slope is dominated by edge effects.
- The shuffle permutes phases across spikes: it breaks the phase–position link
  while preserving overall phase locking.
- **Open-field precession is not implemented** (needs 2D field and run extraction).

## Next steps

1. Validate against one real linear-track session (`.pos`, `.eeg`/`.egf`, `.set`,
   tetrode + `.cut`), wiring the STLAR loaders in a scratch script.
2. Tune the defaults to the actual track geometry and theta band.
3. Compare against an established implementation (FMAToolbox `PhasePrecession`,
   ephysiopy `phasePrecessionND`) on the same session.
4. Decide whether this merges into `main` post-submission or moves to its own repo.

## References

- Kempter R, Leibold C, Buzsáki G, Diba K, Schmidt R (2012). Quantifying
  circular–linear associations: hippocampal phase precession. *J Neurosci Methods* 207:113–124.
- Mardia KV (1976). Linear–circular correlation coefficients and rhythmometry.
  *Biometrika* 63:403–405.
- O'Keefe J, Recce ML (1993). Phase relationship between hippocampal place units
  and the EEG theta rhythm. *Hippocampus* 3:317–330.
