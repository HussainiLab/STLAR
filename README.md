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
pip install -r requirements-dl.txt     # optional: deep-learning classification/training (PyTorch, onnxruntime)
pip install -r requirements-onnx.txt   # optional: only for exporting models to ONNX (export-dl --onnx)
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
- **Consensus:** strict requires simultaneous support from all three detectors; majority requires two. By default each detector's interval is expanded by 10 ms on each side (20 ms total tolerance) before voting. Returned boundaries describe the supported *expanded* interval, can include tolerance gaps or extend outside a detector's original event, and must have positive duration. The tolerance is configurable; saved GUI settings can override the default. Review consensus against manually scored data; it is not ground truth.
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
- **Export to TorchScript** (used by STLAR for inference) and, optionally, **ONNX** (`[onnx]` extra) for other tools

### Input Formats
- **Axona EGF / EEG** (Tint format, auto gain calibration from `.set`)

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

Optional editable install (adds the `stlar` console command):

```bash
pip install -e .                 # after requirements.txt: keeps the pinned versions
pip install -e '.[dl]'           # + PyTorch / onnxruntime (version ranges, not pins)
pip install -e '.[dl,onnx]'      # + onnx / onnxscript for ONNX export
```

`requirements*.txt` pin exact, tested versions (reproducible). `pyproject.toml` (what `pip install .` or
`pip install git+https://github.com/HussainiLab/STLAR` reads) declares version **ranges** whose lower bound is the
pinned version and whose upper bound stops below the next release line after the newest version tested (2026-12:
matplotlib 3.11, numpy 2.5, scipy 1.18, pandas 3.1, torch 2.15), because untested majors broke STLAR before
(matplotlib 3.11 removed `cm.get_cmap`; numpy 2.5 removed `np.trapz` and `np.in1d`; PyTorch 2.16 removed TorchScript,
so the `[dl]` extra stops at torch < 2.16).

**Platforms:** tested on Windows x64 (Python 3.11–3.13). `requirements.txt` selects `PyQt5-Qt5` 5.15.2 on Windows
(the last release with Windows wheels) and 5.15.18 elsewhere (macOS arm64/x86_64 and Linux x86_64 wheels); macOS and
Linux installs have not been run. PyQt5 has no Linux aarch64 wheels.

> **If a machine has more than one STLAR checkout**, remember that an editable
> install binds to one specific folder — so `git pull` in the folder you edit may
> not change the code Python actually runs. Confirm which copy is live before
> debugging unexpected behaviour:
>
> ```bash
> cd ~   # anywhere outside the repo
> python -c "import hfoGUI.dl_training.cwt_utils as m; print(m.__file__)"
> ```

#### Deep learning dependencies (optional)

PyTorch and ONNX Runtime are needed only for the deep-learning features (training, `dl-batch`, the GUI's Deep Learning detector and classifier, model export). Everything else — Hilbert/STE/MNI/consensus detection, scoring, metrics and spatial mapping — runs without them. To add them, either install the pinned versions with `pip install -r requirements-dl.txt`, or use the package's `dl` extra (`pip install '.[dl]'`, version ranges). PyPI's PyTorch wheel for Windows is the CPU build (`2.9.1+cpu`); for a GPU, install a CUDA build from [pytorch.org](https://pytorch.org) first (2.5.1+cu121, 2.9.1 and 2.15.0 are tested). **PyTorch 2.16 and later cannot be used:** they removed TorchScript (`torch.jit`), STLAR's model export and inference format. Without PyTorch, `dl-batch`, `train-dl` and `export-dl` print one line naming the missing package and exit with status 5.

Trained models export to TorchScript (`export-dl --ts`), the main format, which STLAR uses for inference. ONNX export (`--onnx`) is optional, for use in other tools: it needs `pip install -r requirements-onnx.txt` (`onnx` and `onnxscript`; or the `[onnx]` extra). Without them `export-dl --onnx` stops before writing anything (exit 5) and names the missing package(s); an ONNX file that cannot be produced is an error (exit 1), not a warning. Every exported ONNX graph is checked with onnxruntime against the PyTorch model at batch size 3 and several segment lengths. `dl-batch` runs `.onnx` models (full-recording scan and `--eoi-file`) through onnxruntime.

<a id="troubleshooting-installation"></a>
### Troubleshooting Installation

- `python` not found: try `python3`
- Conda not activating: run `conda init`, restart terminal
- Import errors: verify env active, rerun `pip install -r requirements.txt --upgrade`

---

<a id="running-the-tests"></a>
## Running the Tests

`tests/test_cli_debug.py` contains a hard-coded-path debug job. It is guarded
against execution during test collection; running that script directly will use
its configured paths, so inspect them first.

```bash
pip install pytest
python -m pytest tests/ -q
```

The main test suite includes synthetic signals and temporary fixtures. A passing suite does not
establish that every GUI workflow, CLI option, or optional export path works.

The suite runs in a core-only install: tests that need PyTorch skip without it, and the ONNX export tests skip
without `onnx`/`onnxscript`; check the skip report. Tests that check the "no PyTorch" behaviour hide torch with an
import blocker (`tests/_no_torch.py`); setting `sys.modules['torch'] = None` breaks `import scipy.signal` on
SciPy ≥ 1.18.

Clean-install checks (2026-12, Windows x64, fresh conda envs, Python 3.12): `requirements.txt` alone (no PyTorch),
then `+ requirements-dl.txt + requirements-onnx.txt` (torch 2.9.1+cpu), and `pip install -e '.[dl,onnx]'` resolved
to the newest releases inside the pyproject ranges. The suite passed in all three. Tests,
including synthetic fixtures, are not a substitute for validation on representative recordings and independent
event labels.

| Area | What is checked |
|---|---|
| Wavelet transform | vendored Morlet CWT against its closed form; correct peak-frequency recovery for 120 / 200 / 350 Hz tones |
| Model architectures | all 6 model types build and complete a forward pass |
| Manifest splitting | basic subject-wise split tests; see the known leakage limitation below for multiple manifests per animal |
| Spatial mapper | pixel→cm conversion at load, speed in cm/s, distance export in true cm and independent of PPM, arena-shape detection |
| CLI | module imports and command dispatch |
| Consensus detection | multi-detector voting |
| Detectors | Hilbert / STE / MNI recover a planted ripple, reject pure noise, and respect the frequency band |

---

## Known limitations — publication audit

The issues in [the release audit](docs/RELEASE_AUDIT.md) were identified at commit `c094727`. The first set of fixes now preserves subject IDs, fails closed on unavailable gating, avoids the reported output collisions, preserves GUI score metadata, and corrects spatial EOI time units and GUI counts. The audit is a historical record, not a list of current open bugs. Important remaining limitations include:

- **Validation splits:** The standalone manifest splitter requires reliable subject identities for subject-wise validation. Single-subject or unidentified event-level splitting requires `--allow-event-split` and does not measure generalization to new animals. `prepare-dl --split-train-val` also requires `--allow-event-split` because it splits events, not subjects; verify train/validation animal IDs independently.
- **Spatial counts:** Per-chunk EOI counts are counts of events touching each bin; do not sum them across chunks as a count of unique whole-session events. For files without time units in their headers, select seconds or milliseconds explicitly in the Spatial GUI.
- **Spatial interpretation:** Relative band powers divide by the sum of the configured, overlapping bands. They are not independent fractions of unique broadband power, even when the displayed values sum to 100%. Unsupported bands are unavailable rather than zero; available-band coverage is reported in the updated summary and polar exports. Band summaries can also cover different valid chunks; check coverage before comparing them. By default, arena shape and bin geometry are inferred from the recorded trajectory, not measured arena boundaries, so incomplete exploration biases them. When the arena is known, give its shape, size and scale, e.g. a 45 cm circular arena tracked at 485 pixels/m: `--arena circle --arena-size-cm 45 --ppm 485` (square or rectangle: `--arena square --arena-size-cm <width> <height>`). Bins are then fixed to the physical arena, centred on the `.pos` tracking window (falling back to the trajectory midpoint with a warning); positions more than `--arena-tolerance-cm` (default 2) outside are excluded and counted. Every run writes `<stem>_arena_geometry.csv` recording the shape, size, PPM, centre and their sources.
- **Behaviour and Axona input:** Missing tracking or tracking gaps can leave speed and behaviour unknown; unknown is not evidence of rest or activity. Check the fraction of usable tracking. Validate Axona recordings, sample counts, calibration and gain against the source acquisition before interpreting results; input checks and synthetic tests cannot establish recording integrity or scientific validity.
- **Existing outputs:** Detection batches refuse to overwrite existing score or settings files; choose a fresh output directory or deliberately archive previous results before rerunning. The GUI blocks a second DL launch while one is running; during the same application session it asks before repeating DL on a recording. This prompt does not persist after restarting the application. Other workflows can have different output policies: inspect their paths and logs.
- **DL scanning:** Merged positive intervals longer than two seconds are no longer discarded: each is reported as one **DL burst** record (`Is Burst: True` in the `dl-batch` score file, with duration, number of positive windows and mean/max probability; listed as `DL burst` in the GUI Scores list; a per-file count is printed). A burst is a chain of positive windows (often movement or chewing artefact, sometimes a long oscillatory episode), not one HFO: bursts skip the peak check, are excluded from `metrics-batch` counts and rates unless `--include-dl-bursts` is given, and are skipped by EOI readers (`batch-ssm --eoi-file`, `dl-batch --eoi-file`, GUI EOI loading). Inspect them rather than counting them as events.
- **Failure handling and export:** Folder batches now exit non-zero when any recording fails or is skipped (see [Exit codes](#exit-codes)); single-file runs still exit 1 on error. A requested ONNX export that fails is now an error (exit 1; 5 if `onnx`/`onnxscript` are missing), but the TorchScript file of that run has already been written. For HFO_2D_CNN (model type 6) the ONNX graph accepts any batch size but only the `--example-len` input length; `dl-batch` refuses other lengths with an error. Use TorchScript for type 6. ONNX was checked on CPU onnxruntime only. Inspect logs and verify every expected artifact.
- **DL training labels:** `prepare-dl` needs labelled events (1 = HFO, 0 = not HFO): detector output such as `_HIL.txt` has no labels and is refused unless `--allow-unlabelled` (inference-only manifests). Labels must come from scored or curated events, never from the detector being evaluated.
- **Recording duration in `metrics-batch`:** without `--data`, the duration is read from the recording named in the detector's `_settings.json` (`source_file`, written since 2026-12) or a recording next to the default `HFOScores/<session>/` folder; otherwise rates are recorded as missing (`duration_source = missing`) with a warning.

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
| MNI detection (published), 100–160 Hz * | 3.35 s | 0.34 s |
| MNI detection (published), 250–500 Hz * | 8.75 s | 0.89 s |
| MNI detection (`--mni-method percentile`), 100–160 Hz * | 0.52 s | 0.05 s |
| `hilbert-batch` (CLI, end to end) | 6.68 s | 0.67 s |
| `mni-batch` (CLI, end to end, 80–500 Hz) * | 19.65 s | 2.00 s |
| `consensus-batch` (CLI, end to end, 80–500 Hz) * | 21.13 s | 2.15 s |
| `batch-ssm --chunk-size 30` (CLI) | 11.84 s | 1.18 s |
| `batch-ssm --chunk-size 10` (CLI) | 11.81 s | 1.18 s |

\* Re-timed 2026-12-22 on another recording (9.83 min, 2,832,000 samples), after MNI changed to the published detector.

CLI figures include interpreter startup, file I/O and writing outputs, which is why
they exceed the in-process detection times. Chunk size has no meaningful effect on
`batch-ssm` runtime. As a planning figure, an hour of recording takes a single worker
roughly **40 s** with `hilbert-batch`, **2 min** with `mni-batch` or `consensus-batch`,
and **70 s** with `batch-ssm`.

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

GUI notes:
- **Settings** are saved per user in `%APPDATA%\STLAR\settings` (Windows; `~/.config/STLAR/settings` on Linux, `~/Library/Application Support/STLAR/settings` on macOS), independent of the launch folder. Set `STLAR_SETTINGS_DIR` to use another folder. Old saved settings load; unknown keys are ignored.
- **PPM and speed:** leave PPM blank to use the `.pos` header, or type a value to override it. To change it after import, select the Speed row in Graph Settings, type the PPM and click **Update Selected Graph Source**; a value that has not been applied is not used. Graph Settings shows the PPM used and its source. The arena choice sets only the centre, never the scale.
- **Importing** another session is refused while a detection is running.
- **Region presets** take their values from the shared detection defaults (consensus 20 ms, Hilbert minimum 10 ms) and ask which band to detect (ripple or fast ripple).
- A blank **Max Frequency** in the Hilbert, STE, MNI or consensus windows means automatic: min(500 Hz, 99% of Nyquist). Bands at or above Nyquist are rejected with a dialog.
- The **Deep Learning** window has a Mode choice: classify the current EOIs or scan the whole recording. Detection errors (invalid band, missing PyTorch) appear in a dialog as well as the console.
- **Rest/active rates** in metric exports divide by time spent in that state, using the speed trace; without speed data the export says so and leaves those rates blank.
- The HFO GUI still writes `HFOScores/<session>/` settings records next to the recording.

Spatial GUI:

```bash
python -m stlar spatial-gui
```

- Leave **PPM** blank to read `pixels_per_metre` from the `.pos` header (same as `batch-ssm` without `--ppm`); a typed value, decimals allowed, overrides it. The PPM used and its source are shown and saved with the exports. Check the header value for your era of data before relying on it.
- **Save data**, the Binned Analysis Studio exports and batch runs ask for an output folder (default: a subfolder of the data folder: `ssm_output`, `binned_analysis_output` or `ssm_batch_output`); Cancel writes nothing.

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
- **MNI:** the published MNI detector (Zelmann et al. 2012): wavelet-entropy baseline detection and a gamma-fit baseline threshold, with a percentile fallback when baseline is scarce. See `docs/MNI_DETECTOR.md`. The earlier STLAR "MNI" (a global RMS percentile) remains available as `--mni-method percentile`
- **Consensus:** combines Hilbert + STE + MNI voting
- **DL:** model-based detection from exported `.pt` / `.onnx` (supports both 1D and CWT 2D models)

> **Check the gain copy before trusting a detector's output.** Axona writes the same
> signal at several gains (`.egf`, `.egf2`, `.egf3`, `.egf4`); the highest-gain file
> often clips. STE and MNI are amplitude-based and degrade sharply when it does — on a
> test session with only **2.29 %** of samples railed, both returned **zero** events at
> every threshold tried, while Hilbert returned 65. On the unclipped `.egf4` copy of the
> same recording the detectors returned 71 (Hilbert), 3 (STE) and 2 (MNI). (The MNI counts are from the earlier
> RMS-percentile detector, now `--mni-method percentile`.) A detector
> reporting nothing is therefore a reason to check clipping first, not to lower the
> threshold. STE, MNI and Hilbert use different statistics (RMS energy, percentile,
> envelope SD), so they are not drop-in substitutes for one another.

<a id="exit-codes"></a>
### Exit codes

Every folder batch (`hilbert-batch`, `ste-batch`, `mni-batch`, `consensus-batch`, `dl-batch`, `metrics-batch`,
`batch-ssm`, and `prepare-dl` / `train-dl` / `export-dl --batch-dir`) prints a final summary to stderr - processed,
failed (file and reason) and skipped (file and reason, e.g. no `.set` or `.pos` file) - even without `-v`, and lists
failed and skipped files in `batch_errors.csv` in the output folder (`-o`, else the scanned folder). The process
exit status is (defined once in `hfoGUI/batch_status.py`):

| Code | Meaning |
|------|---------|
| `0` | All inputs processed |
| `1` | Fatal error: invalid input or arguments, a single-file run that failed, or an unexpected error |
| `2` | Command-line usage error (reported by argparse) |
| `3` | Partial failure: the batch finished but at least one recording failed or was skipped; outputs of the processed recordings were kept |
| `4` | Nothing processed: no matching recordings found, or every one failed or was skipped |
| `5` | Missing optional dependency: PyTorch is not installed (`dl-batch`, `train-dl`, `export-dl`), `onnxruntime` for an `.onnx` model, or `onnx`/`onnxscript` for `export-dl --onnx` |

Expected errors (a detection or score output that already exists, a missing input file, unlabelled
training EOIs, incompatible options such as `--use-cwt` with a 1-D model) print one `error: ...` line instead of a
traceback; add `-v` to see the traceback. In `batch-ssm`, a requested binned export that fails, or an event file that is missing,
counts the recording as failed; its other outputs are kept. Detection and `filter-scores` outputs are never overwritten, but `batch-ssm` and
`export-dl` replace files of the same name: use a new output folder to keep earlier results.

In scripts, treat any non-zero status as "check `batch_errors.csv`", e.g. `python -m stlar hilbert-batch -f data/ -o out/ || echo "check out/batch_errors.csv"`.

For full parameter tables and advanced recipes, see [Advanced CLI Guide](docs/CLI_ADVANCED.md).

---

## HFO Metrics & Score Filtering

Basic examples:

```bash
python -m stlar metrics-batch -f HFOScores/ --data data/ -v
python -m stlar filter-scores -f HFOScores/session_HIL.txt --min-duration-ms 15 --max-duration-ms 120
```

Use this after detection to summarize event rates/durations and clean score files. Rates need the recording duration: `--data` (folder with the `.egf`/`.eeg`) or `--duration-min`; without them it is taken from the recording named in the detector's `_settings.json` or found next to the default `HFOScores/<session>/` folder, and otherwise recorded as missing with a warning (the metrics file reports `duration_source`). DL bursts (`Is Burst: True` rows of `dl-batch` output) are left out of counts and rates by default and reported as `dl_bursts_excluded`; add `--include-dl-bursts` to count them.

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

# Known arena: fix the bins to the physical arena instead of the tracked extent
python -m stlar batch-ssm data/ --ppm 485 --arena circle --arena-size-cm 45
```

Without `--ppm`, the value comes from the `.pos` header, which can be wrong for some recordings.

Optional exports:

```bash
python -m stlar batch-ssm data/ --ppm 485 --export-binned-csvs --plot-trajectory --eoi-file detections/
```

Advanced spatial mapping usage and output details:
- [Advanced CLI Guide](docs/CLI_ADVANCED.md#spatial-mapping-batch-ssm)

---

## Complete Deep Learning Training Workflow

Minimal flow (needs `pip install -r requirements-dl.txt`):

0. **Label the training events.** `train-dl` learns from labelled examples: 1 = HFO, 0 = not HFO. Detector output
   (`_HIL.txt`, `_CON.txt`, ...) has no labels, so `prepare-dl` refuses it. Score or curate candidate events first:
   either in the GUI (Score tab: score events as Ripple / Fast Ripple / Sharp Wave Ripple = 1 or Artifact = 0, then
   **Export for DL Training**, which writes the segments and `manifest.csv` itself, replacing step 1), or as a CSV
   with `start_ms, stop_ms, label` columns for `prepare-dl`. Labels must come from human scoring or another
   independent source, not from the detector you evaluate. (`--allow-unlabelled` writes unlabelled manifests for
   inference only; they cannot be used for training.)
1. Prepare segments/manifests from the labelled events
2. Train model
3. Export model (TorchScript; ONNX optional)
4. Run `dl-batch` on new data

Basic commands:

**Split warning:** The example below splits events from the same recording and is for workflow testing only; it does not measure generalization to new animals or sessions. For evaluation, create subject-wise splits with verified animal IDs using the manifest splitter, and check the resulting train/validation identities.

```bash
# scored_events.csv: start_ms,stop_ms,label (1 = HFO, 0 = not HFO), e.g. curated hilbert-batch candidates
python -m stlar prepare-dl --eoi-file scored_events.csv --egf-file recording.egf --output training_data --split-train-val --allow-event-split
python -m stlar train-dl --train training_data/manifest_train.csv --val training_data/manifest_val.csv --epochs 15 --out-dir models
python -m stlar export-dl --ckpt models/best.pt --ts models/model.pt
# optional ONNX copy (pip install -r requirements-onnx.txt):
python -m stlar export-dl --ckpt models/best.pt --ts models/model.pt --onnx models/model.onnx
python -m stlar dl-batch -f new_recordings/ --model-path models/model.pt --threshold 0.5

# Classify candidate events (e.g. hilbert-batch output) instead of scanning the whole recording
python -m stlar dl-batch -f recording.egf --model-path models/model.pt --eoi-file HFOScores/recording/recording_HIL.txt
```

**CWT models:** CWT scalograms are 2-D and only model type 6 (HFO_2D_CNN) takes them. `--use-cwt` selects type 6
when `--model-type` is omitted; `--use-cwt` with a 1-D type (1-5), or type 6 without `--use-cwt`, is an error. If you
trained with `--use-cwt`, also use `--use-cwt --fs <Hz>` during detection (scan mode; `--eoi-file` classification
takes 1-D models only):

```bash
python -m stlar train-dl --train data/manifest_train.csv --val data/manifest_val.csv --model-type 6 --use-cwt --fs 4800 --epochs 15 --out-dir models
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

Proposals (not implemented): [containerization](docs/CONTAINERIZATION_GUIDE.md) (no Dockerfiles exist),
[optimization review](docs/OPTIMIZATION_REVIEW.md).

### GUI / DL / CWT
- [Training GUI Quickstart](docs/GUI_QUICKSTART.md)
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
- Use [GUI Workflow](#gui-workflow) for the main GUI and [Training GUI Quickstart](docs/GUI_QUICKSTART.md) for the `train-dl --gui` monitor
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

**Version 1.0 (2026-12)** — version numbering restarts here (the package was 1.0.8, the GUI showed 2.0)
- **Removed:** the Intan converter (`Intan Convert` button, `Intan_to_Tint`, RHD/RHS readers). STLAR reads Axona `.egf` / `.eeg` files.
- **Results to redo:** rest/active co-occurrence counts and percentages (`cooccurrence_rest_*`, `cooccurrence_active_*`) exported from the GUI depended on how the Scores table was sorted; Dominant Band maps drew bins the animal did not visit as Delta (the tables were right); a Spatial GUI result could be saved under another session's name if a second render was started before the first had finished.
- **Main window:** the scrollbar covers the whole recording; trace labels stay in view while scrolling; `Stop Time` only shows the end of the selected event; a `Window Size` above 10,000 ms asks first (memory). After typing a PPM, the next imported session is drawn again (the graph stayed empty), and a plot that fails says so. Right-click > `Save Figure` works again. Importing another session no longer kills a running thread, and detections run several times faster because the GUI no longer polls its fields continuously.
- **Time-frequency window:** `Re-Plot` works without a click on the trace: it uses the clicked point or selected event if it is in view, else the middle of the main window. The notch filter is no longer applied again on every `Re-Plot`.
- **Score window:** `Update EOI Region` updates the duration. `Export for DL Training` asks for the subject ID, which `CSV convert` needs. `Start Training` and `Export Model` work again. Files that are not EOI/score files are refused with a message.
- **Spatial GUI:** the window keeps its width and the chunk label is updated after a re-render; one render at a time; a failed render shows a message instead of closing the program.

**Clean-install fixes (2026-12)** — from a fresh-clone test in new environments
- The test suite runs in a core-only install (no PyTorch): torch tests skip instead of aborting collection (`tests/test_cwt_debug.py` was a demo script that imported torch at module level).
- `pip install .` no longer pulls untested major versions: `pyproject.toml` declares lower and upper bounds. The HFO GUI crashed at start with matplotlib 3.11 (`cm.get_cmap` removed); numpy 2.5 removed `np.trapz`/`np.in1d` (used by the Axona readers). All fixed.
- ONNX: optional `[onnx]` extra / `requirements-onnx.txt` (`onnx` + `onnxscript`, both needed by torch's exporter); `export-dl` exports TorchScript alone when `--onnx` is omitted (it used to require `--onnx`); a requested ONNX that is not produced is an error; the ONNX graph accepts batch > 1 (it had batch 1 baked in, so onnxruntime failed); `dl-batch` scan mode runs `.onnx` models (it could not load them).
- `prepare-dl` refuses EOIs without labels (it wrote empty labels and `train-dl` failed later); `train-dl --use-cwt` selects model type 6 (it trained the 1-D default on scalograms and crashed); incompatible `--use-cwt`/model-type combinations are errors in `train-dl`, `export-dl` and `dl-batch`.
- `train-dl`/`export-dl` without PyTorch: one line, exit 5 (was a traceback). Existing outputs and missing files: one `error:` line, exit 1 (was a traceback).
- `metrics-batch` finds the recording duration without `--data` when it can (settings JSON / default layout) and warns when it cannot (it wrote rate `nan` silently).
- Usage lines read `stlar <command>` / `python -m stlar <command>` (were `__main__.py <command>`); the `stlar --help` examples are valid.
- `requirements.txt`: `PyQt5-Qt5` pin per platform (5.15.2 has no macOS arm64 wheel); removed stale pins (torch/onnxruntime dependencies left from before the DL split, and unused dask/h5py/click).

**Final review fixes (2026-12-22)**
- **HFO GUI speed was wrong with the DarkRoom (default) or BehaviorRoom arena:** a built-in scale (711.37 or 495.52 pixels/m) replaced both the typed PPM and the `.pos` header value. **Redo rest/active labels and rates exported from the GUI with those arenas.** The CLI, `batch-ssm` and the Spatial GUI were not affected.
- Importing a session during a detection could put the old session's events in the new one; import is now refused while a detection runs.
- Published MNI: zeroed or constant stretches no longer count as baseline (they raised the threshold and hid events), and heavily clipped data no longer crash it. **MNI counts can change slightly for recordings that contain such stretches.**
- `dl-batch --eoi-file <folder>` matches candidates to the right recording and channel, and stops if the match is ambiguous (it could use another animal's or channel's file).
- `batch-ssm` skips DL bursts in event files, processes recordings such as `rat-1` and `rat-12` together (it dropped the second), and reports failed binned exports.
- Consensus fails a recording when too few detectors ran, and otherwise records `failed_detectors` in the settings file. A GUI tolerance of 0 ms is honoured.
- TorchScript models of type 5 exported earlier crash on NVIDIA GPUs; **re-export them**.
- Spatial GUI: Save data uses the rendered settings, and events from a previous session are cleared when another is opened.

**GUI fixes and arena geometry (2026-12)**
- GUI settings moved from the launch folder to a per-user folder; the repository's old `settings/*.json`, which could override current defaults, were removed.
- Region presets use the shared detection defaults and ask for the band to detect.
- Spatial GUI: PPM is no longer hard-coded to 511 (blank = `.pos` header), decimals are accepted, exports ask for an output folder, and the folder batch's binned export works.
- Cancelling Find EOIs keeps the EOI list; EOIs moved to Score keep their detector ID; detection errors open a dialog.
- Rest/active rates divide by time in that state. **Earlier GUI exports divided by the whole recording; do not compare the two.**
- `--arena-size-cm` (and the Spatial GUI's arena fields) fixes spatial bins to a known arena. Without it, binning is unchanged.

**Batch exit codes and DL bursts (2026-12)**
- Folder batches exit with distinct codes - 0 all processed, 3 some recordings failed or were skipped, 4 nothing processed, 5 PyTorch missing (1 fatal, 2 usage) - always print a processed/failed/skipped summary to stderr and write `batch_errors.csv`; recordings without a `.set` file are reported, not skipped silently. See [Exit codes](#exit-codes). **Scripts that relied on exit status 0 after partial failures will now see 3.**
- The DL full-recording scan reports merged positive stretches longer than 2 s as DL burst records instead of discarding them silently; they are excluded from event counts and `metrics-batch` rates unless `--include-dl-bursts`. Ordinary DL events are unchanged (the `--use-cwt` scan now also flags > 2 s runs as bursts instead of counting them as events).

**GUI loading fixes**
- Fixed hang when importing a `.set` file (progress dialog deadlock)
- Fixed spurious "Invalid source filename" error on EEG-only sessions
- Status bar now shows whether an EEG or EGF file is loaded and the corresponding frequency limit
- EEG-only sessions load with safe theta-band defaults (4–12 Hz); a clear warning explains that HFO detection requires EGF

**New features**
- **Brain-region presets** — `--region` on `prepare-dl`, `--preset` on `metrics-batch` and `filter-scores` (frequency bands, duration filters, speed threshold). For score files without a band label (e.g. Hilbert `_HIL.txt`), pass `--band fast_ripple` to apply the fast-ripple duration limits. Pass `--pos-file <dir>` to give each session its own `.pos`
- **TorchScript and (optional) ONNX export** — `export-dl` produces portable models for use outside Python
- **Polar spatial mapping** — circular arenas now use 2-ring × 8-sector equal-area polar binning; chunk-size of 30 s recommended for open-field
- **Test suite** — `python -m pytest tests/` exercises the wavelet transform, model architectures, manifest splitting, the CLI, and consensus detection; passing tests do not establish complete workflow or scientific validation.

**Bug fixes**
- **Detector defaults disagreed between the CLI, the GUI and the presets (fixed 2026-12)** — `hilbert-batch` used envelope 4 SD with >= 4 peaks > 5 SD, the GUI Hilbert window 3 SD with >= 6 peaks > 2 SD, and the region presets 3.5 SD (LEC ripple 80-250 Hz). All Hilbert paths (CLI, GUI, presets, consensus) now read one definition, `hfoGUI/core/detection_defaults.py`: envelope 4 SD, >= 6 peaks > 3 SD (the laboratory's scorer-tested setting; the Staba et al. 2002 peak criterion), LEC ripple band 100-160 Hz. The STE/MNI/DL candidate check stays at >= 4 peaks > 5 SD, now defined in the same file. **Event counts from earlier default runs are not comparable with new default runs** — pass the old values explicitly (`--required-peaks 4 --required-peak-threshold-sd 5`) to reproduce them.
- **GUI Hilbert ignored the user's Max Frequency (fixed 2026-12)** — the Hilbert window overwrote the field with 500 Hz (`.egf`) or 125 Hz (`.eeg`) before every run, so band-limited detection (e.g. 100-160 Hz) was impossible from the GUI. The value is now kept; a default is filled only when the field is blank, and `.eeg` is capped at 125 Hz.
- **"MNI" was not the published MNI detector (fixed 2026-12)** — STLAR's MNI thresholded at a global percentile (default 95th) of the RMS, and its baseline-window setting was unused. MNI now implements Zelmann et al. (2012) by default in `mni-batch`, `consensus-batch` and the GUI. **MNI and consensus outputs made before this change used the RMS-percentile detector**; reproduce them with `--mni-method percentile` (the GUI option "RMS percentile (STLAR legacy)"). Defaults are the paper's ROC-optimum thresholds (baseline 99.9th / no-baseline 90th percentile, Zelmann 2012 Table 3); the original, much stricter configuration is `--baseline-percentile 99.9999 --chf-percentile 95`. `--baseline-window` is ignored.
- **GUI and CLI returned different events at identical settings (fixed 2026-12)** — only the CLI merged events < 25 ms apart. The GUI now applies the same merge after Hilbert, STE, MNI, consensus and DL detection.
- **Spatial mapper could not read STLAR score files (fixed 2026-12)** — its EOI reader skipped every line starting with a letter, i.e. every `HIL1 ...` row, and silently overlaid 0 events; a Duration column was also misread as the stop time. The reader (`spatial_mapper/src/eoi_parsing.py`) now uses the header's Start/Stop columns.
- **Spatial mapper GUI chunk size now defaults to 30 s** (was 60 s), matching `batch-ssm`.
- **STE and MNI defaults differed by entry point (fixed 2026-12)** — STE threshold / MNI percentile were 5.0 / 95 in `ste-batch`, `mni-batch` and `consensus-batch`, 3.0 / 99 in the GUI STE and MNI windows, and 2.5 / 98 in the consensus dialog, region presets and `consensus_detect_events`. All were set to the CLI values (5.0 / 95) in `detection_defaults`. The MNI default has since changed to the published detector (see above); 95 now applies only to `--mni-method percentile`. GUI STE/MNI/consensus runs made with the old GUI defaults will differ. The GUI MNI window also had no Max Frequency field, so GUI MNI runs were high-pass only; it now has one.
- **GUI deep-learning scores (fixed 2026-12)** — classifying candidates gave every score the ID `DL1` and labelled every accepted event `Ripple`. IDs now increment, and accepted events get the spectral band label. That band annotation (also used by "Export for DL Training" and preset relabelling) compared summed band power, which favours the wider band (250-500 Hz vs 100-160 Hz); it now compares mean power density. Band labels in DL-training exports made before this fix are biased toward `Fast Ripple`.
- **Importing `batch_ssm` in-process broke later Qt widgets (fixed 2026-12)** — it created a bare `QGuiApplication` at import time; it now reuses or creates a `QApplication`.
- **Deep-learning peak check ran on the raw broadband signal in the GUI (fixed 2026-12)** — theta and 1/f power set the SD, so real HFOs failed it (on a 1/f + theta test signal it rejected 4 of 6 planted ripples). It now runs on the signal band-passed to a user-set band (default 80-500 Hz), the same rule as STE/MNI, via `Detector.dl_peak_validate`.
- **`dl-batch` now matches the GUI's Deep Learning window (2026-12)** — it had no peak check (now on by default; `--no-peak-validation`, `--required-peaks`, `--peak-threshold-sd`, `--peak-min-freq`, `--peak-max-freq`) and could not classify candidate events (new `--eoi-file`, which also writes `<scores>_probs.csv`). The GUI's probability threshold default was 0.75 vs 0.5 in the CLI; both are 0.5 now, and the GUI's CWT mode uses the CLI's code path instead of its own copy (which stretched short events to 50 ms).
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