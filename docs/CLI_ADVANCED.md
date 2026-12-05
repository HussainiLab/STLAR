# Advanced CLI Guide

Back to quick guide: [README CLI Reference](../README.md#cli-reference)

This document contains advanced command usage, parameter details, and common workflows for STLAR CLI.

## Command Groups

- Detection: `hilbert-batch`, `ste-batch`, `mni-batch`, `consensus-batch`, `dl-batch`
- Analysis: `metrics-batch`, `filter-scores`, `batch-ssm`
- Deep Learning pipeline: `prepare-dl`, `train-dl`, `export-dl`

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
python -m stlar mni-batch -f data/ --threshold-percentile 99.0 --baseline-window 10.0 -v
```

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
- `--dump-probs`: Inspect probability spread and identify poorly calibrated models
- `--debug-cwt <dir>`: Save CWT scalogram images for debugging
- `--window-size <secs>`: Detection window size (default: 0.1)
- `--overlap <fraction>`: Window overlap fraction (default: 0.5)

---

## Metrics and Filtering

Back to quick guide: [README Metrics](../README.md#hfo-metrics--score-filtering)

### `metrics-batch`

```bash
python -m stlar metrics-batch -f <scores_file_or_directory> [options]
```

Examples:

```bash
python -m stlar metrics-batch -f HFOScores/ --duration-min 30 -v
python -m stlar metrics-batch -f HFOScores/ --preset Hippocampus --band ripple --behavior-gating --speed-max 4.0 --save-filtered -v
```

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
python -m stlar consensus-batch -f data/ --voting-strategy strict --overlap-threshold-ms 5 --hilbert-threshold-sd 3.5 --ste-threshold 3.0 --mni-percentile 99.0 -v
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
