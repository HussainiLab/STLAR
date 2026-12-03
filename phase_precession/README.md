# Theta phase precession (experimental)

> **Status: EXPERIMENTAL — not validated on real recordings.**
> This lives on the `feature/theta-phase-precession` branch and is deliberately
> kept off `main` while the STLAR manuscript is under submission. Nothing here
> is imported by the STLAR CLI, GUI, or spatial_mapper, so `main` behaviour is
> unaffected.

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

`tests/test_phase_precession_linear.py` — synthetic data only:

| Planted slope | Recovered (dir +1 / −1) | shuffle p |
|---|---|---|
| −0.70 | −0.83 / −0.72 | 0.003 / 0.003 |
| 0.00 (control) | +0.05 / −0.01 | 0.163 / 0.784 |

```bash
python -m pytest tests/test_phase_precession_linear.py -v
```

## Caveats — read before using on real data

- **Never run on a real recording yet.** Everything below is unverified.
- **Clock alignment** between `getspikes` timestamps, `.pos` times and the LFP
  start time is unverified — confirm all are in seconds on a common clock.
- **`.eeg` is 250 Hz, `.egf` is ~4.8 kHz.** Pass the correct `lfp_fs`, and set
  `lfp_t0` if the LFP does not start at t=0.
- `ReadEEG` uses the deprecated `np.fromstring`.
- **Position must be in cm** — check `custom_ppm` in `getpos`. PPM depends on
  camera height and arena size and must be recalibrated when the setup changes.
- **Defaults are guesses** to tune per track: `speed_min=5.0` cm/s,
  `min_run_cm=50.0`, `field_frac=0.2`, `min_peak_hz=1.0`, `theta_band=(6, 12)`.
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
