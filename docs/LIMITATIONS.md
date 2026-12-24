# Good to know before you interpret results

Back to the [README](../README.md). This page lists what STLAR's numbers do and do not mean. Please read the parts
that apply to your analysis before you publish.

## Clipped recordings

Axona writes the same
signal at several gains (`.egf`, `.egf2`, `.egf3`, `.egf4`); the highest-gain file
often clips. STE and MNI are amplitude-based and degrade sharply when it does — on a
test session with only **2.29 %** of samples railed, both returned **zero** events at
every threshold tried, while Hilbert returned 65. On the unclipped `.egf4` copy of the
same recording the detectors returned 71 (Hilbert), 3 (STE) and 2 (MNI). (The MNI counts are from the earlier
RMS-percentile detector, now `--mni-method percentile`.) A detector
reporting nothing is therefore a reason to check clipping first, not to lower the
threshold. STE, MNI and Hilbert use different statistics (RMS energy, percentile,
envelope SD), so they are not drop-in substitutes for one another.

## Consensus detection

Strict voting needs simultaneous support from all three detectors; majority needs two. By default each detector's interval is expanded by 10 ms on each side (20 ms total tolerance) before voting. The boundaries returned describe the supported *expanded* interval, so they can include tolerance gaps or extend beyond a detector's original event. Compare consensus with manually scored data; it is not ground truth.

## Other points

- **Validation splits:** The standalone manifest splitter requires reliable subject identities for subject-wise validation. Single-subject or unidentified event-level splitting requires `--allow-event-split` and does not measure generalization to new animals. `prepare-dl --split-train-val` also requires `--allow-event-split` because it splits events, not subjects; verify train/validation animal IDs independently.
- **Spatial counts:** Per-chunk EOI counts are counts of events touching each bin; do not sum them across chunks as a count of unique whole-session events. For files without time units in their headers, select seconds or milliseconds explicitly in the Spatial GUI.
- **Spatial interpretation:** Relative band powers divide by the sum of the configured, overlapping bands. They are not independent fractions of unique broadband power, even when the displayed values sum to 100%. Bands without data are left empty rather than set to zero; the summary and polar exports report how many bands were available. Band summaries can also cover different valid chunks; check coverage before comparing them. By default, arena shape and bin geometry are inferred from the recorded trajectory, not measured arena boundaries, so incomplete exploration biases them. When the arena is known, give its shape, size and scale, e.g. a 45 cm circular arena tracked at 485 pixels/m: `--arena circle --arena-size-cm 45 --ppm 485` (square or rectangle: `--arena square --arena-size-cm <width> <height>`). Bins are then fixed to the physical arena, centred on the `.pos` tracking window (falling back to the trajectory midpoint with a warning); positions more than `--arena-tolerance-cm` (default 2) outside are excluded and counted. Every run writes `<stem>_arena_geometry.csv` recording the shape, size, PPM, centre and their sources.
- **Behaviour and Axona input:** Missing tracking or tracking gaps can leave speed and behaviour unknown; unknown is not evidence of rest or activity. Check the fraction of usable tracking. Validate Axona recordings, sample counts, calibration and gain against the source acquisition before interpreting results; input checks and synthetic tests cannot establish recording integrity or scientific validity.
- **Existing outputs:** Detection batches refuse to overwrite existing score or settings files; choose a fresh output directory or deliberately archive previous results before rerunning. The GUI blocks a second DL launch while one is running; during the same application session it asks before repeating DL on a recording. This prompt does not persist after restarting the application. Other workflows can have different output policies: inspect their paths and logs.
- **DL scanning:** Positive stretches longer than two seconds are reported separately, each as one **DL burst** record (`Is Burst: True` in the `dl-batch` score file, with duration, number of positive windows and mean/max probability; listed as `DL burst` in the GUI Scores list; a per-file count is printed). A burst is a chain of positive windows (often movement or chewing artefact, sometimes a long oscillatory episode), not one HFO: bursts skip the peak check, are excluded from `metrics-batch` counts and rates unless `--include-dl-bursts` is given, and are skipped by EOI readers (`batch-ssm --eoi-file`, `dl-batch --eoi-file`, GUI EOI loading). Inspect them rather than counting them as events.
- **Failure handling and export:** Folder batches exit with a non-zero code when any recording fails or is skipped (see [Exit codes](CLI_ADVANCED.md#exit-codes-and-batch-error-reports)); single-file runs exit 1 on error. A requested ONNX export that fails is an error (exit 1; 5 if `onnx`/`onnxscript` are missing), but the TorchScript file of that run has already been written. For HFO_2D_CNN (model type 6) the ONNX graph accepts any batch size but only the `--example-len` input length; `dl-batch` refuses other lengths with an error. Use TorchScript for type 6. ONNX was checked on CPU onnxruntime only. Inspect logs and verify every expected artifact.
- **DL training labels:** `prepare-dl` needs labelled events (1 = HFO, 0 = not HFO): detector output such as `_HIL.txt` has no labels and is refused unless `--allow-unlabelled` (inference-only manifests). Labels must come from scored or curated events, never from the detector being evaluated.
- **Recording duration in `metrics-batch`:** without `--data`, the duration is read from the recording named in the detector's `_settings.json` (`source_file`) or a recording next to the default `HFOScores/<session>/` folder; otherwise rates are recorded as missing (`duration_source = missing`) with a warning.

The issues found in a code audit before release, and how they were handled, are recorded in the
[release audit](RELEASE_AUDIT.md). It is a historical record, not a list of open bugs.
