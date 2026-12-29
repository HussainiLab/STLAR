# Advanced CLI Guide

Back to quick guide: [README CLI Reference](../README.md#cli-reference)

This document contains advanced command usage, parameter details, and common workflows for STLAR CLI.

## Command Groups

- Detection: `hilbert-batch`, `ste-batch`, `mni-batch`, `consensus-batch`, `dl-batch`
- Recordings of other systems: `import` (see the [Import Guide](IMPORT_GUIDE.md))
- Analysis: `metrics-batch`, `filter-scores`, `batch-ssm`
- Deep Learning pipeline: `prepare-dl`, `train-dl`, `export-dl`
- Stand-out detector (experimental): `standout-batch` (see [Stand-out Detector](STANDOUT_DETECTOR.md))
- Labels for detected events (experimental): `label-events` (see [Event Labels](EVENT_LABELS.md))
- Event network (experimental): `scoring-page`, `train-events`, `events-batch` (see [Event Network](EVENT_NETWORK.md))

## Exit Codes and Batch Error Reports

Folder batches no longer report success when recordings fail or are skipped. Every folder run of `hilbert-batch`,
`ste-batch`, `mni-batch`, `consensus-batch`, `dl-batch`, `metrics-batch`, `batch-ssm` and of `prepare-dl`,
`train-dl`, `export-dl` with `--batch-dir` ends with a summary on **stderr** (always, not only with `-v`):

```
============================================================
hilbert-batch: batch result
============================================================
Processed: 2
Failed: 1
  - data/bad.egf: ValueError: ...
Skipped: 1
  - data/noset.egf: no .set file found (use --skip-bits2uv to process without bits->uV scaling)
Failed/skipped list -> out/batch_errors.csv
Exit code 3: completed with failures or skipped recordings; outputs of the processed files were kept
============================================================
```

`batch_errors.csv` (columns `file`, `status` = `failed`/`skipped`, `reason`) is written to the output folder
(`-o`; for `-o <file>` its folder; without `-o` the scanned folder) whenever a recording failed or was skipped. A
`batch_errors.csv` left there by an earlier run is removed when a later run has no problems. Skipped recordings:
no `.set` file (detection batches without `--skip-bits2uv`; previously silent unless `-v`), no `.pos` file
(`batch-ssm`), missing manifests/checkpoints (`--batch-dir` DL commands).

| Code | Meaning |
|------|---------|
| `0` | All inputs processed |
| `1` | Fatal error: invalid input or arguments, a single-file run that failed, or an unexpected error |
| `2` | Command-line usage error (argparse) |
| `3` | Partial failure: finished, but at least one recording failed or was skipped; outputs of processed recordings were kept |
| `4` | Nothing processed: no matching recordings found (empty folder), or every recording failed or was skipped |
| `5` | Missing optional dependency: PyTorch not installed (`dl-batch`, `train-dl`, `export-dl`), `onnxruntime` for an `.onnx` model, or `onnx`/`onnxscript` for `export-dl --onnx` |

`batch-ssm` counts a recording as failed when a requested binned export or its event file is missing; other outputs
are kept. In folder mode, `-o` is always a folder (dots in the name are allowed) and `-s <folder>` is where the `.set`
files are looked up, with no fallback to the recording's own folder.

The codes are defined once in `hfoGUI/batch_status.py`. Single-file runs are unchanged: they exit 0 on success and
1 on error. `metrics-batch` on a folder, and `prepare-dl`/`train-dl`/`export-dl --batch-dir`, still raise a
`RuntimeError` subclass when called in-process (`hfoGUI.cli.main`); `python -m stlar` converts it to code 3 or 4.

---

## Detection Methods

### Hilbert Detection

```bash
python -m stlar hilbert-batch -f <data_file_or_directory> [options]
```

Common tuning options:
- `--threshold-sd`
- `--min-freq`, `--max-freq`
- `--min-duration-ms`
- `--required-peaks`

Example:

```bash
python -m stlar hilbert-batch -f data/ --threshold-sd 3.0 --min-freq 80 --max-freq 250 -v
```

### STE Detection

```bash
python -m stlar ste-batch -f <data_file_or_directory> [options]
```

Example:

```bash
python -m stlar ste-batch -f data/ --threshold 3.0 --window-size 0.01 --overlap 0.5 -v
```

### MNI Detection

```bash
python -m stlar mni-batch -f <data_file_or_directory> [options]
```

Example:

```bash
# Published MNI detector (Zelmann et al. 2012); 99.9 is the default (the paper's ROC optimum); 99.9999 is its original, stricter value
python -m stlar mni-batch -f data/ --baseline-percentile 99.9 -v

# Legacy STLAR RMS-percentile detector (used by STLAR before the MNI rewrite)
python -m stlar mni-batch -f data/ --mni-method percentile --threshold-percentile 99.0 -v
```

Options that belong to the other `--mni-method`, or values out of range, are usage errors (exit 2) before any file is processed.

### Consensus Detection

```bash
python -m stlar consensus-batch -f <data_file_or_directory> [options]
```

Example:

```bash
python -m stlar consensus-batch -f data/ --voting-strategy majority --overlap-threshold-ms 10 -v
```

Further consensus details:
- [Consensus Quickstart](CONSENSUS_QUICKSTART.md)
- [Consensus Detection](CONSENSUS_DETECTION.md)

### Deep Learning Detection

```bash
python -m stlar dl-batch -f <data_file_or_directory> --model-path <model.pt|model.onnx> [options]
```

**Standard 1D models:**

```bash
python -m stlar dl-batch -f data/ --model-path models/hfo_detector.pt --threshold 0.5 --batch-size 32 -v
```

**CWT 2D models:**

If your model was trained with `--use-cwt`, you **must** include `--use-cwt` and `--fs` during inference:

```bash
python -m stlar dl-batch -f data/ --model-path models/cwt_model.pt --use-cwt --fs 4800 --threshold 0.5 --batch-size 32 -v
```

**Key flags:**
- `--use-cwt`: Enable CWT scalogram preprocessing (required for models trained with CWT)
- `--fs <Hz>`: Sampling frequency (must match training, default: 4800)
- `--gap-threshold <secs>`: Gap for merging nearby detections (default: 0.05 = 50ms for ripples; use 0.5 for longer epileptic events)
- `--eoi-file <file|dir>`: classify candidate events (a score/CSV file, or a directory searched for the file `hilbert-batch` wrote for that recording and channel; an ambiguous match is an error) instead of scanning; keeps events with p >= `--threshold` and writes every candidate's probability to `<scores>_probs.csv`
- Peak check on scan detections (on by default, as in the GUI): `--required-peaks` (default 4), `--peak-threshold-sd` (default 5), counted on the signal band-passed to `--peak-min-freq`..`--peak-max-freq` (default 80-500 Hz); `--no-peak-validation` to skip
- `--dump-probs`: Inspect probability spread and identify poorly calibrated models
- `--debug-cwt <dir>`: Save CWT scalogram images for debugging
- `--window-size <secs>`: Detection window size (default: 0.1)
- `--overlap <fraction>`: Window overlap fraction (default: 0.5)

**DL bursts (full-recording scan).** Positive windows less than `--gap-threshold` apart are merged; merged runs
shorter than 20 ms are dropped as noise. Runs longer than 2 s were discarded silently before 2026-12; each is now
reported as ONE burst record in the `_DL.txt` score file. Scan output has extra columns: `Duration(ms):`,
`Is Burst:` (`True`/`False`), `N Positive Windows:`, `Mean Prob:`, `Max Prob:`; bursts get IDs `DLB1`, `DLB2`, ...
(events `DL1`, ...). A per-file count is printed (`N DL burst(s) ... reported with Is Burst: True`) and stored as
`n_bursts` in the settings JSON. Bursts are chains of positive windows (often movement/chewing artefact, sometimes
a long oscillatory episode), not single HFOs, so they:
- are not peak-validated and are not included in the "Detected N events" count;
- are excluded from `metrics-batch` counts and rates unless `--include-dl-bursts` (the metrics CSV reports
  `dl_bursts_excluded`);
- are skipped when a score file is read as EOIs (`batch-ssm --eoi-file`, `dl-batch --eoi-file`, GUI "Load EOIs",
  which lists them in the Scores list as `DL burst` instead);
- appear in the GUI Scores list as `DL burst` after a GUI DL scan; the GUI rate summaries count only
  Ripple / Fast Ripple / Sharp Wave Ripple labels, so bursts are listed but never counted.
The same 2-s rule now applies to the `--use-cwt` scan, which previously kept runs of any length as events.
`--eoi-file` mode (classifying candidate events) produces no bursts. Consensus detection does not use DL.

---

## Metrics and Filtering

Back to quick guide: [README Metrics](../README.md#hfo-metrics--score-filtering)

### `metrics-batch`

```bash
python -m stlar metrics-batch -f <scores_file_or_directory> [options]
```

Examples:

```bash
python -m stlar metrics-batch -f HFOScores/ --data recordings/ -v
python -m stlar metrics-batch -f HFOScores/ --duration-min 30 -v
python -m stlar metrics-batch -f HFOScores/ --preset Hippocampus --band ripple --behavior-gating --speed-max 4.0 --save-filtered -v
```

Recording duration (the rate denominator), in this order: `--data` (folder holding `<session>.egf`/`.eeg`), the
recording named in the detector's `<scores>_settings.json` (`source_file`, written by the detection CLI since
2026-12), a recording next to the default `HFOScores/<session>/` folder, then `--duration-min`. If none applies, a
warning is printed and `recording_duration_minutes` / `event_rate_per_min` are `nan`. The metrics file records
which source was used in `duration_source` (`data`, `settings`, `nearby`, `duration-min` or `missing`).

DL bursts (`Is Burst: True` rows of `dl-batch` scan output) are excluded from `total_events` and the rates by
default and counted in `dl_bursts_excluded`; `--include-dl-bursts` counts each burst as one event.

### `filter-scores`

```bash
python -m stlar filter-scores -f <scores_file_or_directory> [options]
```

Examples:

```bash
python -m stlar filter-scores -f HFOScores/session_HIL.txt --min-duration-ms 15 --max-duration-ms 120 -v
python -m stlar filter-scores -f HFOScores/ --band ripple --behavior-gating --speed-min 0.5 --speed-max 3.0 -v
```

Advanced preset and gating references:
- [Preset Gating Guide](PRESET_GATING_GUIDE.md)
- [Detection Tuning](DETECTION_TUNING.md)

---

## Spatial Mapping (`batch-ssm`)

Back to quick guide: [README Spatial Mapping](../README.md#spatial-mapping-batch-ssm)

```bash
python -m stlar batch-ssm <input_path> --ppm <pixels_per_meter> [options]
```

Examples:

```bash
python -m stlar batch-ssm recordings/rat01_day1.egf --ppm 485
python -m stlar batch-ssm recordings/ --ppm 485 --chunk-size 60 --export-binned-csvs --plot-trajectory
```

Useful options:
- `--chunk-size`
- `--ppm` — pixels per metre. If omitted, each `.pos` header's `pixels_per_metre` is used (with a warning: it is wrong for some rigs/eras). Before 2026-12 the default was a fixed 600.
- `--arena auto|circle|square` — binned-map geometry (polar 2×8 or 4×4). `auto` guesses from the trajectory and can flip for the same box when coverage is sparse; set it explicitly when comparing recordings.
- `--arena-size-cm W [H]` — known arena size in cm (circle: diameter), used with `--arena circle` or `--arena square`. Bins are then fixed to the physical arena, centred on the `.pos` tracking window, instead of the tracked extent, e.g. `--arena circle --arena-size-cm 45 --ppm 485`. Without it, binning follows the tracked extent.
- `--arena-tolerance-cm` — with a size given, positions up to this far outside the arena go to the outermost bin; positions beyond it are excluded and counted (default 2). The geometry used is written to `<stem>_arena_geometry.csv`.
- `--speed-min`, `--speed-max` — gate the LFP, not just the positions: only 1-s segments in which every position sample lies inside the range contribute to the per-chunk power and to the binned maps. With the default 0–100 cm/s the per-chunk time series is the whole-chunk Welch estimate.
- `--export-binned-jpgs`, `--export-binned-csvs`
- `--plot-trajectory`
- `--eoi-file`

Binned outputs (`*_binned_analysis/`):
- `*_mean_power_per_chunk` — mean band power of the 1-s segments recorded in each bin during each chunk (empty where the bin had no data).
- `*_mean_power_overall` — the same over the whole recording, plus the number of segments per bin. Use this one for zone or sector comparisons; per-chunk bins are often sparse.
- `*_percent_occupancy_per_chunk`, `*_dominant_band_per_chunk`, `*_eois_per_chunk`.

---

## Common Advanced Workflows

### High-confidence consensus

```bash
python -m stlar consensus-batch -f data/ --voting-strategy strict --overlap-threshold-ms 5 --hilbert-threshold-sd 3.5 --ste-threshold 3.0 --mni-method percentile --mni-percentile 99.0 -v
```

### Detection + metrics pipeline

```bash
python -m stlar hilbert-batch -f data/ -o HFOScores/ -v
python -m stlar filter-scores -f HFOScores/ --min-duration-ms 15 --max-duration-ms 120 -v
python -m stlar metrics-batch -f HFOScores/ --duration-min 30 -v
```

### DL inference after training

```bash
python -m stlar dl-batch -f new_data/ --model-path models/model.pt --threshold 0.5 -o results/ -v
```

See advanced DL training details in [Advanced DL Training Guide](DL_TRAINING_ADVANCED.md).
