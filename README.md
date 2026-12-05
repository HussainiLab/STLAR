# STLAR: Spatio-Temporal LFP Analyzer

![STLAR Overview Banner](docs/images/banner.png)

STLAR (or **Stellar**) combines temporal HFO detection, spatial spectral mapping, and optional deep learning workflows.

---

<a id="quickstart"></a>
## Quickstart

- Preferred Python: **3.12** (Conda recommended)

```bash
conda create -n stlar python=3.12
conda activate stlar
pip install -r requirements.txt
```

Run GUI:

```bash
python -m stlar gui
```

Run a simple CLI batch:

```bash
python -m stlar hilbert-batch -f path/to/data/
```

Windows reset tip (DLL / `_ctypes` issues after Python changes):

```bash
conda env remove -n stlar
conda create -n stlar python=3.12
conda activate stlar
pip install -r requirements.txt
```

---

## 📑 Table of Contents

### Getting Started
- [Quickstart](#quickstart)
- [Installation](#installation)
- [Running the Tests](#running-the-tests)
- [Performance](#performance)
- [Features](#features)
- [Choose Your Workflow](#choose-your-workflow)

### Usage
- [GUI Workflow](#gui-workflow)
- [CLI Reference](#cli-reference)
  - [Detection Methods](#detection-methods)
- [HFO Metrics & Score Filtering](#hfo-metrics--score-filtering)
- [Spatial Mapping (batch-ssm)](#spatial-mapping-batch-ssm)
- [Complete Deep Learning Training Workflow](#complete-deep-learning-training-workflow)

### Advanced Docs
- [Advanced CLI Guide](docs/CLI_ADVANCED.md)
- [Advanced DL Training Guide](docs/DL_TRAINING_ADVANCED.md)
- [Consensus Detection](docs/CONSENSUS_DETECTION.md)
- [Detection Tuning](docs/DETECTION_TUNING.md)
- [Technical Reference](docs/TECHNICAL_REFERENCE.md)

### Support
- [Troubleshooting Installation](#troubleshooting-installation)
- [Getting Help](#getting-help)
- [Citation](#citation)
- [Recent Changes](#recent-changes)

---

<a id="features"></a>
## Features

### Temporal Analysis
- HFO detection (Hilbert, STE, MNI, Consensus, Deep Learning)
- Scoring and event review workflow
- Time-frequency analysis (Stockwell transform)
- **Brain-region presets** — `--region LEC / Hippocampus / MEC` (`prepare-dl`) or `--preset LEC / Hippocampus / MEC` (`metrics-batch`, `filter-scores`) applies the preset's frequency bands, duration limits and speed threshold. Presets switch behaviour gating on; gated rates are divided by the time spent in the speed range

### Spatial Analysis
- Arena heatmaps and trajectory-aware mapping
- PSD across positions and chunks
- **Polar binning for circular arenas** — 2-ring × 8-sector equal-area bins; 4×4 bins for rectangular arenas (`--arena circle|square` overrides the automatic guess; recommended for comparable outputs)
- **Position-resolved bin power** — band power is estimated in 1-s segments (50% overlap) and attributed to the bin occupied at each segment's centre; a bin's value is the mean power recorded there (bins without data are empty, not 0). A whole-recording table (`*_mean_power_overall`) is exported alongside the per-chunk tables.
- **Chunk-size optimisation** — 30 s recommended for open-field; 1 s for near-continuous instantaneous frequency mapping
- **Speed gating** — `--speed-min` and `--speed-max` gate the LFP as well as the positions (e.g., rest <5 cm/s, active ≥5 cm/s): only 1-s segments in which every position sample is inside the range contribute, and bin geometry is always taken from the full trajectory
- Optional binned exports for downstream analysis

### Deep Learning
- Prepare training segments from EOIs
- Train and export custom models (6 architectures: Simple1DCNN, ResNet1D, InceptionTime, HFOTransformer, Spectrogram2DCNN, HFO_2D_CNN)
- Use trained models in `dl-batch`
- **Export to TorchScript and ONNX** for deployment outside Python

### Input Formats
- **Axona EGF / EEG** (Tint format, auto gain calibration from `.set`)
- **Intan RHD2000** — converted automatically to Axona format via `Intan_to_Tint`

> **EEG vs EGF:** EEG files (250 Hz) support frequencies up to 125 Hz (theta, gamma). HFO detection (ripple 80–250 Hz, fast ripple 250–500 Hz) requires EGF files (4800 Hz). STLAR shows a clear warning when an EEG-only session is loaded.

---

<a id="installation"></a>
## Installation

### Requirements
- **Python 3.11–3.13** (3.12 preferred). `requirements.txt` pins scipy 1.16.3, which itself requires Python ≥ 3.11.
- `pip`
- ~2-3 GB free disk

### Install

```bash
git clone https://github.com/HussainiLab/STLAR.git
cd STLAR

conda create -n stlar python=3.12
conda activate stlar
pip install -r requirements.txt
```

Optional editable install:

```bash
pip install -e .
```

> **If a machine has more than one STLAR checkout**, remember that an editable
> install binds to one specific folder — so `git pull` in the folder you edit may
> not change the code Python actually runs. Confirm which copy is live before
> debugging unexpected behaviour:
>
> ```bash
> cd ~   # anywhere outside the repo
> python -c "import hfoGUI.dl_training.cwt_utils as m; print(m.__file__)"
> ```

#### Deep Learning optional dependencies

CPU:

```bash
pip install torch onnxruntime
```

GPU (CUDA 11.8):

```bash
pip install --index-url https://download.pytorch.org/whl/cu118 torch torchvision torchaudio
pip install onnxruntime-gpu
```

<a id="troubleshooting-installation"></a>
### Troubleshooting Installation

- `python` not found: try `python3`
- Conda not activating: run `conda init`, restart terminal
- Import errors: verify env active, rerun `pip install -r requirements.txt --upgrade`

---

<a id="running-the-tests"></a>
## Running the Tests

```bash
pip install pytest
python -m pytest tests/ -q
```

All tests are self-contained: they generate synthetic signals and manifests in a
temporary directory, so they need no recordings, no external drives and no GPU.
A clean checkout should report every test passing.

Tests that depend on optional packages (e.g. `torch` for the model architectures)
skip automatically when those packages are absent, so the suite stays green on a
minimal install.

| Area | What is checked |
|---|---|
| Wavelet transform | vendored Morlet CWT against its closed form; correct peak-frequency recovery for 120 / 200 / 350 Hz tones |
| Model architectures | all 6 model types build and complete a forward pass |
| Manifest splitting | subject-wise train/val split never leaks a subject into both halves |
| Spatial mapper | pixel→cm conversion at load, speed in cm/s, distance export in true cm and independent of PPM, arena-shape detection |
| CLI | module imports and command dispatch |
| Consensus detection | multi-detector voting |
| Detectors | Hilbert / STE / MNI recover a planted ripple, reject pure noise, and respect the frequency band |

---

<a id="performance"></a>
## Performance

Measured on a **10.02 min single-channel Axona `.egf`** (2,884,800 samples @ 4800 Hz),
Windows 11, Intel 16-logical-core laptop CPU, Python 3.12. Detection and spatial
mapping are CPU-bound and single-threaded; no GPU is used unless you run `dl-batch`.

| Step | Time | Per minute of recording |
|---|---|---|
| Load `.egf` (`ReadEEG`) | 0.01 s | <0.01 s |
| Hilbert detection, 100–160 Hz | 1.35 s | 0.13 s |
| Hilbert detection, 250–500 Hz | 1.53 s | 0.15 s |
| STE detection, 100–160 Hz | 0.86 s | 0.09 s |
| MNI detection, 100–160 Hz | 0.46 s | 0.05 s |
| `hilbert-batch` (CLI, end to end) | 6.68 s | 0.67 s |
| `consensus-batch` (CLI, end to end) | 8.06 s | 0.80 s |
| `batch-ssm --chunk-size 30` (CLI) | 11.84 s | 1.18 s |
| `batch-ssm --chunk-size 10` (CLI) | 11.81 s | 1.18 s |

CLI figures include interpreter startup, file I/O and writing outputs, which is why
they exceed the in-process detection times. Chunk size has no meaningful effect on
`batch-ssm` runtime. As a planning figure, a single worker processes roughly **one
hour of recording per minute** for detection, or about **20 minutes of recording per
minute** for spatial mapping.

---

## Choose Your Workflow

1. **GUI-first (recommended):** `python -m stlar gui`
2. **CLI batch processing:** `python -m stlar <command> ...`
3. **DL workflow:** `prepare-dl` → `train-dl` → `export-dl` → `dl-batch`

Recommended order for new users:
- Start with [GUI Workflow](#gui-workflow)
- Then use [CLI Reference](#cli-reference)
- Use advanced docs only when needed:
  - [Advanced CLI Guide](docs/CLI_ADVANCED.md)
  - [Advanced DL Training Guide](docs/DL_TRAINING_ADVANCED.md)

---

<a id="gui-workflow"></a>
## GUI Workflow

Launch:

```bash
python -m stlar gui
```

Basic flow:
1. Import `.set` / session folder — STLAR auto-loads the EEG or EGF source and speed trace
2. A status bar shows the active source type and its frequency limit
3. Open **Graph Settings** to add more sources or change filter settings
4. Open **HFO Detection** → **Automatic Detection** tab
5. Run detection (Hilbert / STE / MNI / Consensus / DL)
6. Move selected EOIs to **Score** tab
7. Label and save scores

> **EEG-only sessions** load cleanly with a theta-band default (4–12 Hz). To analyse HFOs, use an EGF file.

Spatial GUI:

```bash
python -m stlar spatial-gui
```

---

<a id="cli-reference"></a>
## CLI Reference

STLAR CLI format:

```bash
python -m stlar <command> [options]
```

Quick command groups:
- Detection: `hilbert-batch`, `ste-batch`, `mni-batch`, `consensus-batch`, `dl-batch`
- Analysis: `metrics-batch`, `filter-scores`, `batch-ssm`
- DL pipeline: `prepare-dl`, `train-dl`, `export-dl`

Basic examples:

```bash
python -m stlar hilbert-batch -f data/
python -m stlar consensus-batch -f data/ -v
python -m stlar dl-batch -f data/ --model-path models/hfo_detector.pt
```

### Detection Methods

- **Hilbert:** fast baseline detector for common ripple workflows
- **STE:** RMS-window energy detector
- **MNI:** percentile/baseline-driven detector
- **Consensus:** combines Hilbert + STE + MNI voting
- **DL:** model-based detection from exported `.pt` / `.onnx` (supports both 1D and CWT 2D models)

> **Check the gain copy before trusting a detector's output.** Axona writes the same
> signal at several gains (`.egf`, `.egf2`, `.egf3`, `.egf4`); the highest-gain file
> often clips. STE and MNI are amplitude-based and degrade sharply when it does — on a
> test session with only **2.29 %** of samples railed, both returned **zero** events at
> every threshold tried, while Hilbert returned 65. On the unclipped `.egf4` copy of the
> same recording the detectors returned 71 (Hilbert), 3 (STE) and 2 (MNI). A detector
> reporting nothing is therefore a reason to check clipping first, not to lower the
> threshold. Note also that STE and MNI are far more conservative than Hilbert at default
> settings — they are not drop-in substitutes for one another.

For full parameter tables and advanced recipes, see [Advanced CLI Guide](docs/CLI_ADVANCED.md).

---

## HFO Metrics & Score Filtering

Basic examples:

```bash
python -m stlar metrics-batch -f HFOScores/ -v
python -m stlar filter-scores -f HFOScores/session_HIL.txt --min-duration-ms 15 --max-duration-ms 120
```

Use this after detection to summarize event rates/durations and clean score files.

Advanced options (presets, behavior gating, custom speed thresholds):
- [Advanced CLI Guide](docs/CLI_ADVANCED.md#metrics-and-filtering)

---

## Spatial Mapping (batch-ssm)

> **PPM (Pixels Per Meter):** Depends on camera height and arena dimensions. Must be recalibrated if setup changes. Calculate from a known distance in your video (e.g., arena diameter).

Basic examples:

```bash
python -m stlar batch-ssm data/session.egf --ppm 485
python -m stlar batch-ssm data/ --ppm 485 --chunk-size 30

# Speed-gated analysis (rest vs active)
python -m stlar batch-ssm data/ --ppm 485 --speed-min 0 --speed-max 5    # rest only (<5 cm/s)
python -m stlar batch-ssm data/ --ppm 485 --speed-min 5 --speed-max 100  # active only (≥5 cm/s)
```

Optional exports:

```bash
python -m stlar batch-ssm data/ --ppm 485 --export-binned-csvs --plot-trajectory --eoi-file detections/
```

Advanced spatial mapping usage and output details:
- [Advanced CLI Guide](docs/CLI_ADVANCED.md#spatial-mapping-batch-ssm)

---

## Complete Deep Learning Training Workflow

Minimal 4-step flow:

1. Prepare segments/manifests
2. Train model
3. Export model
4. Run `dl-batch` on new data

Basic commands:

```bash
python -m stlar prepare-dl --eoi-file detections.txt --egf-file recording.egf --output training_data --split-train-val
python -m stlar train-dl --train training_data/manifest_train.csv --val training_data/manifest_val.csv --epochs 15 --out-dir models
python -m stlar export-dl --ckpt models/best.pt --ts models/model.pt --onnx models/model.onnx
python -m stlar dl-batch -f new_recordings/ --model-path models/model.pt --threshold 0.5
```

**CWT models:** If you trained with `--use-cwt`, you must use `--use-cwt --fs <Hz>` during detection:

```bash
python -m stlar train-dl --train data/manifest_train.csv --val data/manifest_val.csv --use-cwt --fs 4800 --epochs 15 --out-dir models
python -m stlar export-dl --ckpt models/best.pt --ts models/cwt_model.pt
python -m stlar dl-batch -f new_recordings/ --model-path models/cwt_model.pt --use-cwt --fs 4800 --threshold 0.5
```

Advanced training topics (CWT, batch training, GUI monitoring, tuning, troubleshooting):
- [Advanced DL Training Guide](docs/DL_TRAINING_ADVANCED.md)

Cross-link: advanced guide points back to this quick workflow.

---

<a id="module-structure"></a>
## Module Structure

### Temporal Analysis (HFO Detection)
- Location: `hfoGUI/` and `stlar/`
- Entry: `python -m stlar`
- Docs: [Consensus Quickstart](docs/CONSENSUS_QUICKSTART.md), [Consensus Detection](docs/CONSENSUS_DETECTION.md)

### Spatial Analysis
- Location: `spatial_mapper/`
- Entry: `python -m stlar spatial-gui` or `python -m stlar batch-ssm`
- Docs: [Advanced CLI Guide (Spatial Mapping)](docs/CLI_ADVANCED.md#spatial-mapping-batch-ssm), [Technical Reference](docs/TECHNICAL_REFERENCE.md)

### Deep Learning
- Location: `hfoGUI/dl_training/`
- Entry: `prepare-dl`, `train-dl`, `export-dl`, `dl-batch`
- Docs: [Advanced DL Training Guide](docs/DL_TRAINING_ADVANCED.md), [Training Visualization](docs/TRAINING_VISUALIZATION.md)

## Original Tools

This project unifies:
- [hfoGUI](https://github.com/HussainiLab/hfoGUI)
- [Spatial_Spectral_Mapper](https://github.com/HussainiLab/Spatial_Spectral_Mapper)

## Documentation

### Core Guides
- [Advanced CLI Guide](docs/CLI_ADVANCED.md)
- [Advanced DL Training Guide](docs/DL_TRAINING_ADVANCED.md)
- [Technical Reference](docs/TECHNICAL_REFERENCE.md)
- [Consensus Detection](docs/CONSENSUS_DETECTION.md)
- [Consensus Quickstart](docs/CONSENSUS_QUICKSTART.md)
- [Detection Tuning](docs/DETECTION_TUNING.md)
- [Containerization Guide](docs/CONTAINERIZATION_GUIDE.md)

### GUI / DL / CWT
- [GUI Quickstart](docs/GUI_QUICKSTART.md)
- [Training Visualization](docs/TRAINING_VISUALIZATION.md)
- [CWT Debug Guide](docs/CWT_DEBUG_GUIDE.md)
- [Preset Gating Guide](docs/PRESET_GATING_GUIDE.md)

<a id="api-documentation"></a>
## API Documentation

For developer-oriented APIs and internals:
- [Technical Reference](docs/TECHNICAL_REFERENCE.md)
- `hfoGUI/core/`
- `hfoGUI/dl_training/`
- `spatial_mapper/src/`

<a id="getting-help"></a>
## Getting Help

- Check [Troubleshooting Installation](#troubleshooting-installation)
- Use [GUI Quickstart](docs/GUI_QUICKSTART.md) for first-run issues
- Use [Advanced CLI Guide](docs/CLI_ADVANCED.md) for command options
- Use [Advanced DL Training Guide](docs/DL_TRAINING_ADVANCED.md) for model pipeline issues

<a id="citation"></a>
## Citation

If you use STLAR in published work, please cite the accompanying manuscript and
this repository:

```
Barrett G.M., Vajram S., Hussaini S.A., et al.
STLAR: a unified toolkit for spatio-temporal analysis of local field potentials.
https://github.com/HussainiLab/STLAR
```

A preprint describing the underlying detection and spatial-mapping methods is
available at [bioRxiv 2024.03.14.584529](https://www.biorxiv.org/content/10.1101/2024.03.14.584529v1).

<a id="recent-changes"></a>
## Recent Changes

**GUI loading fixes**
- Fixed hang when importing a `.set` file (progress dialog deadlock)
- Fixed spurious "Invalid source filename" error on EEG-only sessions
- Status bar now shows whether an EEG or EGF file is loaded and the corresponding frequency limit
- EEG-only sessions load with safe theta-band defaults (4–12 Hz); a clear warning explains that HFO detection requires EGF

**New features**
- **Brain-region presets** — `--region` on `prepare-dl`, `--preset` on `metrics-batch` and `filter-scores` (frequency bands, duration filters, speed threshold). For score files without a band label (e.g. Hilbert `_HIL.txt`), pass `--band fast_ripple` to apply the fast-ripple duration limits. Pass `--pos-file <dir>` to give each session its own `.pos`
- **Intan RHD2000 support** — `.rhd` files are converted automatically to Axona EGF/EEG format
- **ONNX and TorchScript export** — `export-dl` produces portable models for use outside Python
- **Polar spatial mapping** — circular arenas now use 2-ring × 8-sector equal-area polar binning; chunk-size of 30 s recommended for open-field
- **Test suite** — `python -m pytest tests/` runs a self-contained suite covering the wavelet transform, all model architectures, manifest splitting, the CLI, and consensus detection

**Bug fixes**
- **Spatial mapper: binned power was not position-resolved (fixed 2026-12)** — each chunk's whole-chunk power was copied onto every bin visited during the chunk and 0 was written into unvisited bins, so visited bins within a chunk always had identical values and chunk-averaged maps reflected visit frequency. Bins are now filled from 1-s segments at the animal's position, and unvisited bins are empty.
- **Spatial mapper: the speed filter did not gate the LFP (fixed 2026-12)** — `--speed-min/--speed-max` removed position samples only, so rest and active runs analysed the same LFP, and the arena centre was recomputed from the filtered positions. Gated runs now use only LFP recorded inside the speed range; with the default 0–100 cm/s range the per-chunk time series is unchanged.
- **Spatial mapper: `.egf` aliasing (fixed 2026-12)** — the 4.8→1.2 kHz downsampling low-passed at 1200 Hz instead of below the new 600 Hz Nyquist, so 600–1200 Hz activity aliased into 0–600 Hz (700–950 Hz into the 250–500 Hz Fast Ripple band). Downsampling now uses `scipy.signal.resample_poly`. **`batch-ssm` power values for `.egf` input (mainly High Gamma, Ripple and Fast Ripple) differ from earlier versions; regenerate them.** HFO detection is unaffected (it reads the full-rate signal).
- **CWT restored under modern SciPy** — SciPy 1.15 removed `signal.cwt` and `signal.morlet2`, which broke scalogram generation on the pinned scipy 1.16.3. Both are now reimplemented in `hfoGUI/dl_training/cwt_utils.py` and produce numerically identical output to the originals.
- **Model type 6 (HFO_2D_CNN) is usable again** — a guard previously rejected `--model-type 6` on scipy ≥ 1.12 and advised using type 5 instead. That was incorrect: `signal.cwt` was *deprecated* in 1.12 but not *removed* until 1.15, so the guard also blocked versions where it still worked. With the CWT now vendored, type 6 has no SciPy dependency and the guard has been removed.
- **`requires-python` corrected to `>=3.11`** — it previously declared `>=3.8`, which permitted installs that could not satisfy the pinned scipy and numpy versions.
- `stlar` console script entry point now works after `pip install` (was broken by a missing alias)
- `dl-batch` supports CWT mode via `--use-cwt --fs <Hz>` flags (matches training pipeline)

---

GPL-3.0 License - see [LICENSE](LICENSE) for details.