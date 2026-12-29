# Changelog

What changed in STLAR, newest first. If you have results from an earlier version, check the entry **Results to redo** under 1.0 and the entries about wrong speeds, scales or defaults below it.

## 1.2.0 (draft, not released)

Results of all existing detectors and models are the same as in 1.1.0.

- **New, experimental: the event network.** `train-events` trains a small network that marks each event itself instead of 100-ms windows, and keeps the size of the event. It is tested on animals left out of the training and compared with Hilbert, STE, MNI, consensus and a tuned size threshold; the report says plainly if it is not better. `events-batch` detects events with it (`_NET.txt`). See [Event Network](docs/EVENT_NETWORK.md).
- **New, experimental: a trained network for CA1 ripples** (`events-batch --model ca1-ripple`), made from public recordings of the de la Prida laboratory (CC BY 4.0). See [its credits and limits](hfoGUI/pretrained/README.md).
- **New, experimental: `standout-batch`** finds events that rise above their own surroundings and drops broadband ones, which muscle, spikes and movement produce. It prints how many events noise alone would give. See [Stand-out Detector](docs/STANDOUT_DETECTOR.md).
- **New, experimental: `label-events`** labels the events of any detector as ripple, fast ripple, both or broadband. It learns this from known events that it adds to quiet moments of the same recording, so no scoring is needed. See [Event Labels](docs/EVENT_LABELS.md).
- **New: `study`** runs ripples and fast ripples in all recordings of a study with one command, with every setting in one file. `--settings lec-paper` holds settings for the lateral entorhinal cortex. It saves checksums of the input files, so a run can be repeated and checked. See [Study](docs/STUDY.md).
- **New: `scoring-page`** makes one HTML file to score events blind (Real / Unsure / Not real) on a computer or phone. Events are drawn by size only, so no detector chooses them. The part to judge is highlighted.
- Detected and scored events are paired one to one in the comparison: one long detection over many events counts once.

## 1.1.0 (December 2026)

Results on Axona recordings are the same as in 1.0.1.

- **New: import recordings of other systems.** `Import Other Format` in the main window and `python -m stlar import` write Intan, Neuropixels (SpikeGLX), Open Ephys and NWB recordings as Axona sessions, with the position from a three-column text file (timestamp, x, y) or from the NWB file. See the [Import Guide](docs/IMPORT_GUIDE.md). 
- The main window, the detection commands, `batch-ssm` and the Spatial GUI warn when an imported recording holds nothing in the upper frequency bands.

## 1.0.1 (December 2026)

Detected events and spatial maps are the same as in 1.0.

- **`batch-ssm` and the Spatial GUI stopped with an error if a folder or file name contained a dot** before the extension (`data_v1.0/`, `2018.07.02.egf`).
- **Results to redo:** averages over the rows of `<recording>_SSM.xlsx` (or `.csv`). Axona ends most `.egf` files with 1 s of zeros, and if that second was a chunk of its own, its row showed almost no power, so the average was too low (3-5% with 30-s chunks and 10-20 min of recording). Its power cells are now empty. The same holds for a last chunk with less than 1 s of signal. Maps and bin values were right.
- Settings files record the STLAR version (`stlar_version`).
- Removed an unused trajectory plot from the HFO GUI's code. It had no button, and its ring borders differed from the Spatial GUI's.
- The `--arena-size-cm` help gave a wrong example.

## 1.0 (December 2026)

Version numbering restarts here: the package was 1.0.8 before, and the program window showed 2.0.

- **Removed:** the Intan converter (`Intan Convert` button, `Intan_to_Tint`, RHD/RHS readers). STLAR reads Axona `.egf` / `.eeg` files.
- **Results to redo:** rest/active co-occurrence counts and percentages (`cooccurrence_rest_*`, `cooccurrence_active_*`) exported from the GUI depended on how the Scores table was sorted; Dominant Band maps drew bins the animal did not visit as Delta (the tables were right); a Spatial GUI result could be saved under another session's name if a second render was started before the first had finished. The Spatial GUI's frequency map of the full duration (also saved as `<session>_FrequencyMap_FullDuration.png`, now with the band in its name) averaged the colours of the chunk maps, so places visited in few chunks looked low in power whatever their power was; it is now the mean power of the whole recording, with a colour scale. Hand-scored events that were dragged from right to left were saved with a start later than the stop and no duration: they lowered the mean durations, were never counted as longer than 100 ms, and got their rest/active state from a single tracking sample (counts and rates of all events were right). Look for scores with a blank duration.
- **Main window:** the signal plot fills the window at any size; times are shown with at most 4 decimals; the scrollbar covers the whole recording; trace labels stay in view while scrolling; `Start Time` and `Stop Time` show the selected event or the region you drag over the signal, and `Stop Time` cannot be typed; a `Window Size` above 10,000 ms asks first (memory). After typing a PPM, the next imported session is drawn again (the graph stayed empty), and a plot that fails says so. Right-click > `Save Figure` works again. Importing another session no longer kills a running thread, and detections run several times faster because the GUI no longer polls its fields continuously.
- **Time-frequency window:** `Re-Plot` works without a click on the trace: it uses the clicked point or selected event if it is in view, else the middle of the main window. The notch filter is no longer applied again on every `Re-Plot`.
- **Training:** the `Start Training` button (or Escape) stops a running training; the best model so far is kept.
- **Score window:** a region dragged from right to left is scored correctly (see Results to redo). the lists show times with at most 4 decimals (saved files keep the full values). `Update EOI Region` updates the duration. `Export for DL Training` asks for the subject ID, which `CSV convert` needs. `Start Training` and `Export Model` work again. Files that are not EOI/score files are refused with a message.
- **Spatial GUI:** the frequency map is round for a round arena and names the band it shows; a click on a band in the power panel shows its map (the menu for it was lost in December 2025, and since then the map was always Delta); arrow buttons step through the chunks; a chunk without data is grey and says why, e.g. that the animal was never within the speed filter for a full second; the power panel for the full duration no longer says 'No data available' when only some chunks are empty, nor for `.eeg` files, which have no ripple bands; Graph mode keeps its axis labels inside the plot, and `Full Duration` there no longer closes the program when the last chunk is shorter than the others. the window keeps its width and the chunk label is updated after a re-render; one render at a time; a failed render shows a message instead of closing the program.

## Before 1.0

### Clean-install fixes (2026-12) — from a fresh-clone test in new environments
- The test suite runs in a core-only install (no PyTorch): torch tests skip instead of aborting collection (`tests/test_cwt_debug.py` was a demo script that imported torch at module level).
- `pip install .` no longer pulls untested major versions: `pyproject.toml` declares lower and upper bounds. The HFO GUI crashed at start with matplotlib 3.11 (`cm.get_cmap` removed); numpy 2.5 removed `np.trapz`/`np.in1d` (used by the Axona readers). All fixed.
- ONNX: optional `[onnx]` extra / `requirements-onnx.txt` (`onnx` + `onnxscript`, both needed by torch's exporter); `export-dl` exports TorchScript alone when `--onnx` is omitted (it used to require `--onnx`); a requested ONNX that is not produced is an error; the ONNX graph accepts batch > 1 (it had batch 1 baked in, so onnxruntime failed); `dl-batch` scan mode runs `.onnx` models (it could not load them).
- `prepare-dl` refuses EOIs without labels (it wrote empty labels and `train-dl` failed later); `train-dl --use-cwt` selects model type 6 (it trained the 1-D default on scalograms and crashed); incompatible `--use-cwt`/model-type combinations are errors in `train-dl`, `export-dl` and `dl-batch`.
- `train-dl`/`export-dl` without PyTorch: one line, exit 5 (was a traceback). Existing outputs and missing files: one `error:` line, exit 1 (was a traceback).
- `metrics-batch` finds the recording duration without `--data` when it can (settings JSON / default layout) and warns when it cannot (it wrote rate `nan` silently).
- Usage lines read `stlar <command>` / `python -m stlar <command>` (were `__main__.py <command>`); the `stlar --help` examples are valid.
- `requirements.txt`: `PyQt5-Qt5` pin per platform (5.15.2 has no macOS arm64 wheel); removed stale pins (torch/onnxruntime dependencies left from before the DL split, and unused dask/h5py/click).

### Final review fixes (2026-12-22)
- **HFO GUI speed was wrong with the DarkRoom (default) or BehaviorRoom arena:** a built-in scale (711.37 or 495.52 pixels/m) replaced both the typed PPM and the `.pos` header value. **Redo rest/active labels and rates exported from the GUI with those arenas.** The CLI, `batch-ssm` and the Spatial GUI were not affected.
- Importing a session during a detection could put the old session's events in the new one; import is now refused while a detection runs.
- Published MNI: zeroed or constant stretches no longer count as baseline (they raised the threshold and hid events), and heavily clipped data no longer crash it. **MNI counts can change slightly for recordings that contain such stretches.**
- `dl-batch --eoi-file <folder>` matches candidates to the right recording and channel, and stops if the match is ambiguous (it could use another animal's or channel's file).
- `batch-ssm` skips DL bursts in event files, processes recordings such as `rat-1` and `rat-12` together (it dropped the second), and reports failed binned exports.
- Consensus fails a recording when too few detectors ran, and otherwise records `failed_detectors` in the settings file. A GUI tolerance of 0 ms is honoured.
- TorchScript models of type 5 exported earlier crash on NVIDIA GPUs; **re-export them**.
- Spatial GUI: Save data uses the rendered settings, and events from a previous session are cleared when another is opened.

### GUI fixes and arena geometry (2026-12)
- GUI settings moved from the launch folder to a per-user folder; the repository's old `settings/*.json`, which could override current defaults, were removed.
- Region presets use the shared detection defaults and ask for the band to detect.
- Spatial GUI: PPM is no longer hard-coded to 511 (blank = `.pos` header), decimals are accepted, exports ask for an output folder, and the folder batch's binned export works.
- Cancelling Find EOIs keeps the EOI list; EOIs moved to Score keep their detector ID; detection errors open a dialog.
- Rest/active rates divide by time in that state. **Earlier GUI exports divided by the whole recording; do not compare the two.**
- `--arena-size-cm` (and the Spatial GUI's arena fields) fixes spatial bins to a known arena. Without it, binning is unchanged.

### Batch exit codes and DL bursts (2026-12)
- Folder batches exit with distinct codes - 0 all processed, 3 some recordings failed or were skipped, 4 nothing processed, 5 PyTorch missing (1 fatal, 2 usage) - always print a processed/failed/skipped summary to stderr and write `batch_errors.csv`; recordings without a `.set` file are reported, not skipped silently. See [Exit codes](docs/CLI_ADVANCED.md#exit-codes-and-batch-error-reports). **Scripts that relied on exit status 0 after partial failures will now see 3.**
- The DL full-recording scan reports merged positive stretches longer than 2 s as DL burst records instead of discarding them silently; they are excluded from event counts and `metrics-batch` rates unless `--include-dl-bursts`. Ordinary DL events are unchanged (the `--use-cwt` scan now also flags > 2 s runs as bursts instead of counting them as events).

### GUI loading fixes
- Fixed hang when importing a `.set` file (progress dialog deadlock)
- Fixed spurious "Invalid source filename" error on EEG-only sessions
- Status bar now shows whether an EEG or EGF file is loaded and the corresponding frequency limit
- EEG-only sessions load with safe theta-band defaults (4–12 Hz); a clear warning explains that HFO detection requires EGF

### New features
- **Brain-region presets** — `--region` on `prepare-dl`, `--preset` on `metrics-batch` and `filter-scores` (frequency bands, duration filters, speed threshold). For score files without a band label (e.g. Hilbert `_HIL.txt`), pass `--band fast_ripple` to apply the fast-ripple duration limits. Pass `--pos-file <dir>` to give each session its own `.pos`
- **TorchScript and (optional) ONNX export** — `export-dl` produces portable models for use outside Python
- **Polar spatial mapping** — circular arenas now use 2-ring × 8-sector equal-area polar binning; chunk-size of 30 s recommended for open-field
- **Test suite** — `python -m pytest tests/` exercises the wavelet transform, model architectures, manifest splitting, the CLI, and consensus detection; passing tests do not establish complete workflow or scientific validation.

### Bug fixes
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
