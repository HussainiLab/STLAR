# Notes for developers

Back to the [README](../README.md). You do not need this page to use STLAR.

## Where things are

| Folder | Contents |
|---|---|
| `hfoGUI/` | HFO GUI, detectors, scoring and the command-line tools |
| `hfoGUI/dl_training/` | Deep-learning data preparation, training and export |
| `spatial_mapper/` | Spatial GUI and `batch-ssm` |
| `stlar/` | The `python -m stlar` entry point |
| `tests/` | Test suite |

All detector defaults are in one file, `hfoGUI/core/detection_defaults.py`. The methods are described in the
[Technical Reference](TECHNICAL_REFERENCE.md).

## Installing as a package

An editable install adds the `stlar` command:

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

**If a machine has more than one STLAR checkout**, remember that an editable
install binds to one specific folder — so `git pull` in the folder you edit may
not change the code Python actually runs. Confirm which copy is live before
debugging unexpected behaviour:

```bash
cd ~   # anywhere outside the repo
python -c "import hfoGUI.dl_training.cwt_utils as m; print(m.__file__)"
```

## Deep-learning dependencies

PyTorch and ONNX Runtime are needed only for the deep-learning features (training, `dl-batch`, the GUI's Deep Learning detector and classifier, model export). Everything else — Hilbert/STE/MNI/consensus detection, scoring, metrics and spatial mapping — runs without them. To add them, either install the pinned versions with `pip install -r requirements-dl.txt`, or use the package's `dl` extra (`pip install '.[dl]'`, version ranges). PyPI's PyTorch wheel for Windows is the CPU build (`2.9.1+cpu`); for a GPU, install a CUDA build from [pytorch.org](https://pytorch.org) first (2.5.1+cu121, 2.9.1 and 2.15.0 are tested). **PyTorch 2.16 and later cannot be used:** they removed TorchScript (`torch.jit`), STLAR's model export and inference format. Without PyTorch, `dl-batch`, `train-dl` and `export-dl` print one line naming the missing package and exit with status 5.

Trained models export to TorchScript (`export-dl --ts`), the main format, which STLAR uses for inference. ONNX export (`--onnx`) is optional, for use in other tools: it needs `pip install -r requirements-onnx.txt` (`onnx` and `onnxscript`; or the `[onnx]` extra). Without them `export-dl --onnx` stops before writing anything (exit 5) and names the missing package(s); an ONNX file that cannot be produced is an error (exit 1), not a warning. Every exported ONNX graph is checked with onnxruntime against the PyTorch model at batch size 3 and several segment lengths. `dl-batch` runs `.onnx` models (full-recording scan and `--eoi-file`) through onnxruntime.

## Running the tests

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
| Manifest splitting | basic subject-wise split tests; see [Limitations](LIMITATIONS.md) for multiple manifests per animal |
| Spatial mapper | pixel→cm conversion at load, speed in cm/s, distance export in true cm and independent of PPM, arena-shape detection |
| CLI | module imports and command dispatch |
| Consensus detection | multi-detector voting |
| Detectors | Hilbert / STE / MNI recover a planted ripple, reject pure noise, and respect the frequency band |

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

## Other documents

- [Containerization](CONTAINERIZATION_GUIDE.md) and [optimization review](OPTIMIZATION_REVIEW.md): proposals, not
  implemented.
- [Release audit](RELEASE_AUDIT.md) and [GUI hang history](GUI_HANG_FIX_HISTORY.md): historical records.
