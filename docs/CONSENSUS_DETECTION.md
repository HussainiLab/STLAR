# Consensus Detection Implementation

## Overview

A **consensus detection system** combines Hilbert, STE, and the published MNI detector (Zelmann et al. 2012; see [MNI_DETECTOR.md](MNI_DETECTOR.md)) via voting. Consensus outputs made before 2026-12 used STLAR's RMS-percentile detector in the MNI slot; reproduce them with `--mni-method percentile`. Consensus is not ground truth; validate performance against independently scored events.

## Architecture

### Core Components (Backend)

All consensus functions are in `hfoGUI/core/Detector.py`:

1. **`consensus_detect_events()`** - Main entry point
   - Runs Hilbert, STE, and MNI detectors sequentially
   - Merges overlapping events within each detector
   - Applies voting consensus
   - Returns merged Nx2 array of [start_ms, stop_ms]

2. **`_merge_overlaps()`** - Helper function
   - Merges overlapping or near-overlapping events
   - Configurable overlap threshold (default 10 ms)
   - Returns deduplicated event array

3. **`_vote_consensus()`** - Voting logic
   - Counts how many detectors agree on each event
   - Supports three voting strategies:
     - **Strict (3/3)**: All three detectors must agree (highest specificity)
     - **Majority (2/3)**: At least two detectors agree (balanced, recommended)
     - **Any (1/3)**: At least one detector agrees (highest sensitivity)

### GUI Integration

#### New Window: ConsensusParametersWindow (`hfoGUI/core/Score.py`)

Interactive parameter configuration window with three grouped parameter sections:

- **Voting Strategy Selector**: Choose strict/majority/any
- **Overlap Threshold**: Total temporal tolerance for detector agreement (default 20 ms)
- **Hilbert Parameters**: Epoch, SD threshold, min duration, frequency band, peaks, etc.
- **STE Parameters**: RMS threshold, window size, overlap, frequency band
- **MNI Parameters**: Method (published MNI or RMS percentile), baseline percentile (99.9), no-baseline percentile (90), RMS percentile (legacy method only), frequency band

#### GUI Flow

1. **HFO Detection window → Automatic Detection tab**
2. **EOI Detection Method dropdown**: Select "Consensus" (new option alongside Hilbert/STE/MNI/DL)
3. **Click "Find EOIs"**: Opens ConsensusParametersWindow
4. **Configure parameters** for each detector
5. **Click "Analyze (Run Consensus)"**: Spawns worker thread, runs consensus, populates EOI tree

#### ID Assignment

Consensus-detected events are assigned IDs with prefix **"CON"** (e.g., CON1, CON2, CON3...)

### CLI Support

Command: `consensus-batch` for headless processing (via `python -m stlar`)

```bash
python -m stlar consensus-batch \
  --file /path/to/data.egf \
  --voting-strategy majority \
  --epoch-sec 300 \
  --hilbert-threshold-sd 4 \
  --ste-threshold 5 \
  --min-freq 80 \
  --max-freq 500 \
  --overlap-threshold-ms 10.0 \
  --output /path/to/output
```

**Available arguments:**
- `--voting-strategy {strict, majority, any}` - Voting rule (default: majority)
- `--overlap-threshold-ms` - Total agreement tolerance in ms (default: 20)
- `--epoch-sec` - Hilbert epoch length (default: 300)
- `--hilbert-threshold-sd` - Hilbert SD threshold (default: 4)
- `--ste-threshold` - STE RMS threshold (default: 5.0)
- `--mni-method {published, percentile}` - MNI detector (default: published, Zelmann et al. 2012); `percentile` = STLAR's pre-2026-12 RMS-percentile detector
- `--baseline-percentile` / `--chf-percentile` / `--wavelet-entropy-threshold` / `--min-baseline-s-per-min` - published MNI parameters (defaults 99.9 / 90 / 0.67 / 5; original Zelmann 2012 Table 1: 99.9999 / 95)
- `--mni-percentile` - RMS percentile, `--mni-method percentile` only (default: 95)
- `--min-freq` / `--max-freq` - Bandpass range (defaults: 80 Hz / 125 Hz EEG, 500 Hz EGF)
- `--required-peaks` / `--required-peak-sd` - Hilbert peak settings (default: 6 peaks > 3 SD; STE and the RMS-percentile MNI keep 4 peaks > 5 SD; the published MNI has no peak check)

**Failed detectors:** a detector that raises an error casts no votes. If fewer detectors ran than the vote needs (strict 3, majority 2, any 1), the recording fails; otherwise a warning is printed and the settings JSON lists `failed_detectors`.

## Usage Examples

### GUI Usage

1. Load data file in Graph Settings
2. Open HFO Detection window
3. Go to "Automatic Detection" tab
4. Select "Consensus" from method dropdown
5. Click "Find EOIs"
6. Configure parameters (or use defaults)
7. Click "Analyze (Run Consensus)"
8. EOIs populate in tree; review and move to Score tab for labeling

### CLI Usage (Single File)

```bash
python -m stlar consensus-batch \
  --file ~/data/experiment.egf \
  --voting-strategy majority \
  --output ~/results
```

### CLI Usage (Batch Processing - Directory)

```bash
python -m stlar consensus-batch \
  --file ~/data/ \
  --voting-strategy majority \
  --verbose
```

Recursively processes all `.eeg` and `.egf` files; prioritizes `.egf` over `.eeg`.

## Implementation Details

### Data Flow

```
Raw Signal → Hilbert Detection → Merge Overlaps ──┐
                                                   ├─→ Vote Consensus ──→ Output EOIs
Raw Signal → STE Detection     → Merge Overlaps ──┤
                                                   │
Raw Signal → MNI Detection     → Merge Overlaps ──┘
```

### Voting Algorithm

1. Expand each event by half the configured tolerance on each side (10 ms per side by default).
2. Count distinct detectors covering each instant; duplicate events from one detector count once.
3. Return connected intervals with at least three, two, or one votes for strict, majority, or any respectively.
4. Reject point-only (zero-duration) coincidence. Do not merge intervals across unsupported gaps.

Output bounds describe the supported portions of the **expanded** intervals and can extend outside the original detector events or fall within a gap. A chain of nearby detections does not satisfy strict voting unless all three have simultaneous expanded support. Failed detectors emit a warning and cast no vote.

### Default Parameters

Balanced parameters chosen to avoid overly aggressive detection:

| Detector | Parameter | Default | Rationale |
|----------|-----------|---------|-----------|
| **Hilbert** | SD threshold | 4 | Laboratory scorer-tested setting |
| **Hilbert** | Min duration | 10 ms | Physiologically reasonable |
| **Hilbert** | Required peaks | 6 peaks > 3 SD | Laboratory setting; Staba et al. (2002) peak criterion |
| **STE** | RMS threshold | 5 SD | Same as `ste-batch` |
| **STE** | Window size | 10 ms | Matches HFO timescale |
| **MNI** | Method | published | Zelmann et al. (2012); same as `mni-batch` |
| **MNI** | Baseline / no-baseline percentile | 99.9 / 90 | Gamma fit to baseline energy; 95th iterative when baseline < 5 s/min |
| **STE** | Peak check | 4 peaks > 5 SD | On the band-passed signal (also the RMS-percentile MNI option) |
| **Consensus** | Voting | Majority (2/3) | Balanced sensitivity/specificity |
| **Consensus** | Overlap threshold | 20 ms | Total tolerance, split evenly around each event |

The GUI dialogs, region presets and CLI read these values from `hfoGUI/core/detection_defaults.py`.

## Interpretation and limitations

Agreement between detectors does not establish event truth or guarantee higher accuracy. Strict voting may miss events identified by fewer detectors, and the proportion missed or retained depends on the data and parameters. Assess sensitivity and precision against independently scored events. A failed detector warns and casts no votes; inspect logs. The percentile detector is an MNI-style approximation, not an implementation of the full MNI baseline method.

## Testing

Unit tests in `tests/test_consensus.py`:
- ✓ Merge overlaps function
- ✓ Vote consensus function (all strategies)
- ✓ Detector integration on synthetic HFO data

All tests pass successfully.

## Future Improvements

1. **Weighted Voting**: Give more weight to detectors with higher confidence
2. **Per-detector Sensitivity Tuning**: Calibrate each detector to target use case
3. **Machine Learning Ensemble**: Train a classifier to predict consensus from detector outputs
4. **Adaptive Voting**: Change voting strategy based on signal quality

## Files Modified

1. **hfoGUI/core/Detector.py**
   - `consensus_detect_events()`, `_merge_overlaps()`, `_vote_consensus()`

2. **hfoGUI/core/Score.py**
   - `ConsensusParametersWindow` UI
   - `ConsensusDetection()` worker integration

3. **hfoGUI/cli.py**
   - `_process_consensus_file()`
   - `consensus-batch` parser and runner

4. **stlar/__main__.py**
   - Delegates CLI to `hfoGUI.__main__`

## Version

- **Implementation Date**: December 25, 2025
- **Status**: Production-ready
- **Tested**: Unit tests + synthetic data validation
