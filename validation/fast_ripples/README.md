# Fast-ripple validation

This directory provides a research benchmark for 250–500 Hz candidate detection. The scripts call STLAR through its existing Python interface. They do not change the GUI, production settings or installed package. The experimental detectors have no clinical validation.

## Setup

Run from the repository root using Python 3.11–3.13 in a dedicated environment.

```sh
python -m pip install -r validation/fast_ripples/requirements.txt
python -m unittest discover -s validation/fast_ripples/tests -v
python -m validation.fast_ripples.synthetic_challenge ../stress-smoke --traces 1
```

For the recording benchmark, obtain the original [Roehri et al. simulation archive](https://doi.org/10.6084/m9.figshare.4729645) separately. See the [benchmark paper](https://doi.org/10.1371/journal.pone.0174702) for simulation methods. Replace the ZIP path below with your local file. Use a new output directory for every run. Allow about 1 GB for temporary waveform storage in addition to the ZIP and results.

```sh
python -m validation.fast_ripples.benchmark_roehri ../simulation_rate_3.zip ../rate3-smoke --channels 2
python -m validation.fast_ripples.benchmark_roehri ../simulation_rate_3.zip ../rate3
```

The default run processes 960 two-minute traces at 2,048 Hz sequentially and can take hours. The first few channels are a software check only. The archive checksum, ADES header and marker names are checked before scoring. Only the named signal is unpacked to temporary storage. Provide the ZIP unchanged. The supplied Delphos markers are scored directly, without rerunning AnyWave.

## Optional experimental code

Install the repository's optional dependencies first. The scripts use CUDA when available. No datasets, trained weights or local results are included.

```sh
python -m pip install -r requirements-dl.txt
python -m validation.fast_ripples.experimental.multilabel_cnn ../fr-development
python -m validation.fast_ripples.synthetic_challenge ../fr-stress --wavelet --checkpoint ../fr-development/development.pt
python -m validation.fast_ripples.benchmark_roehri ../simulation_rate_3.zip ../fr-comparison --wavelet --checkpoint ../fr-development/development.pt
```

The CNN trains on generated signals only. It predicts ripple, fast ripple and spike independently from time-frequency maps of 500 ms windows. A separate generator variant sets the FR cutoff to the larger of 0.5 and the 95th percentile on isolated validation spikes. The resulting checkpoint includes weights, class order and cutoff. Treat scores as uncalibrated. Use only trusted checkpoints. The wavelet baseline uses local maxima, robust per-frequency scaling and a peak-shape test. It is an independent implementation inspired by [Delphos](https://meg.univ-amu.fr/lib/exe/fetch.php?media=plugins%3Auser_manual_delphos.pdf). Differences in normalization and detection rules preclude claiming equivalence.

## Evaluation

- STLAR uses the 250–500 Hz profile in production.py with Hilbert, STE and published MNI majority voting. The optional labeled subset accepts fast ripple or both. Detector failures stop the run. The existing labeler uses its own per-trace synthetic calibration without consulting event markers.
- Candidate centers and detector markers are in seconds in detections.jsonl. The CNN can filter candidates using their midpoints or run a separate scan with an 80-sample step and at least three steps between peaks. Windows without complete 250 ms context on both sides are excluded from CNN calls.
- summary.csv reports pooled recall, precision, F1 and the fraction of isolated spikes receiving an FR call. channels.csv, snr.csv and source.csv provide strata. Match within the same channel at ±25 and ±50 ms. Credit at most one hit per FR-containing insertion. Extra calls, including repeats, count against precision. Overlapping reference windows raise an error. Undefined precision is blank.
- The synthetic challenge generates 60 seeded traces with eight signal types including spike trains, ringing, muscle-like noise and mixed events. Each paired set has matched FR-band RMS over the central 50 ms before downsampling. events.csv records calls within ±50 ms. rates.csv summarizes the fraction flagged per construction. These rates omit unrelated background calls.
- Keep benchmark data, subjects, source templates and biological holdouts separate from training and threshold selection. Multiple simulated realizations do not represent independent animals. Simulation performance cannot establish biological origin. Spike association alone does not exclude a fast ripple.
