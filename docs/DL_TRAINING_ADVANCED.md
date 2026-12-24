# Advanced DL Training Guide

Back to quick workflow: [README DL Workflow](../README.md#complete-deep-learning-training-workflow)

This guide covers advanced deep learning training configuration, CWT usage, monitoring, and troubleshooting.

## End-to-End Pipeline

0. Label events — `train-dl` needs labels (1 = HFO, 0 = not HFO) from scored/curated events; detector output
   (`_HIL.txt` etc.) has none and `prepare-dl` refuses it (`--allow-unlabelled`: inference-only manifests). The GUI's
   Score tab → **Export for DL Training** writes labelled segments + `manifest.csv` directly.
1. `prepare-dl` — build training manifests and segments from labelled events (CSV `start_ms, stop_ms, label`)
2. `train-dl` — train model
3. `export-dl` — export TorchScript (main format) and optionally ONNX
4. `dl-batch` — run model on new recordings

---

## Step 1: Prepare Training Data (`prepare-dl`)

**Validation warning:** These illustrative commands split events, not animals. They require explicit `--allow-event-split` and cannot assess generalization to new animals or sessions. For that purpose, prepare manifests without this split and use subject-wise splitting with verified animal identities.

Single-session:

```bash
python -m stlar prepare-dl --eoi-file scored_events.csv --egf-file recording.egf --output training_data --split-train-val --allow-event-split --val-fraction 0.2
```

Batch mode:

```bash
python -m stlar prepare-dl --batch-dir study_data --region Hippocampus --split-train-val --allow-event-split -v
```

Useful options:
- `--region`
- `--set-file`
- `--pos-file`, `--ppm` (behavior-aware prep)
- `--split-train-val`, `--val-fraction`, `--random-seed`
- `--allow-unlabelled` (unlabelled, inference-only manifests; not usable by `train-dl`)

---

## Step 2: Train (`train-dl`)

Basic:

```bash
python -m stlar train-dl --train training_data/manifest_train.csv --val training_data/manifest_val.csv --epochs 15 --batch-size 64 --lr 1e-3 --weight-decay 1e-4 --out-dir models
```

With CWT (model type 6, HFO_2D_CNN — the only type that takes 2-D scalograms; `--use-cwt` alone selects it, and
`--use-cwt` with types 1-5 is an error):

```bash
python -m stlar train-dl --train training_data/manifest_train.csv --val training_data/manifest_val.csv --model-type 6 --use-cwt --fs 4800 --epochs 15 --out-dir models
```

Batch training:

```bash
python -m stlar train-dl --batch-dir study_data --epochs 15 --batch-size 64 -v
```

Monitoring options:
- `--gui` for live diagnostics
- `--no-plot` for headless runs
- `--debug-cwt <dir>` to save scalograms for validation

---

## Step 3: Export (`export-dl`)

Single-session:

```bash
python -m stlar export-dl --ckpt models/best.pt --ts models/model.pt --example-len 2000
# optional ONNX copy (pip install -r requirements-onnx.txt: onnx + onnxscript)
python -m stlar export-dl --ckpt models/best.pt --ts models/model.pt --onnx models/model.onnx --example-len 2000
```

Batch export:

```bash
python -m stlar export-dl --batch-dir study_data -v
```

Notes:
- The model type is read from the checkpoint; an explicit `--model-type` that differs from it, or `--use-cwt` with a
  1-D model, is an error. TorchScript and ONNX files record the model type, so `dl-batch` can check `--use-cwt`.
- ONNX export needs `onnx` and `onnxscript` (`requirements-onnx.txt`); if either is missing, `export-dl --onnx`
  stops before writing anything (exit 5). A requested ONNX that cannot be produced is an error (exit 1). Each ONNX
  graph is checked with onnxruntime against the PyTorch model at batch size 3 and several input lengths.
- Model type 6 (HFO_2D_CNN): its ONNX graph accepts only the `--example-len` input length (any batch size); use the
  TorchScript model, or set `--example-len` to the `dl-batch` window length in samples.
- Batch export writes ONNX only when `--onnx <file name>` is given.

---

## Step 4: Detection (`dl-batch`)

**Standard 1D models:**
```bash
python -m stlar dl-batch -f recordings/ --model-path models/model.pt --threshold 0.5 --batch-size 64 -v
```

**CWT 2D models (CRITICAL):**
If your model was trained with `--use-cwt`, you **must** enable CWT preprocessing during inference:
```bash
python -m stlar dl-batch -f recordings/ --model-path models/cwt_model.pt --use-cwt --fs 4800 --threshold 0.5 --batch-size 64 -v
```

**Important:** `--use-cwt` and `--fs` must match your training configuration. `dl-batch --use-cwt` with a model that
records a 1-D type (checkpoints and 2026-12+ exports), or a type-6 model without `--use-cwt`, stops with an error.
`.onnx` models run through onnxruntime in both scan and `--eoi-file` modes.

Additional options:
- `--dump-probs`: Print probability statistics for debugging
- `--debug-cwt <dir>`: Save CWT scalogram images for visual inspection
- `--window-size <secs>`: Window size in seconds (default: 0.1)
- `--overlap <fraction>`: Window overlap fraction (default: 0.5)
- `--gap-threshold <secs>`: Gap for merging nearby detections (default: 0.05 = 50ms for ripples; increase to 0.5 for longer epileptic events)

---

## Tuning Recommendations

- Start defaults: `--lr 1e-3`, `--batch-size 64`, `--weight-decay 1e-4`
- If validation plateaus: reduce learning rate (2–5x)
- If overfitting appears: increase weight decay
- If unstable: reduce batch size

Related docs:
- [Training Visualization](TRAINING_VISUALIZATION.md)
- [CWT Debug Guide](CWT_DEBUG_GUIDE.md)

---

## Troubleshooting

- CUDA OOM → reduce `--batch-size`
- No convergence → lower `--lr`, verify labels
- Export failure → verify checkpoint path and model type
- Missing plots → install `matplotlib`

---

## Cross-Links

- Quick commands: [README](../README.md)
- Advanced CLI operations (metrics/filtering/spatial): [Advanced CLI Guide](CLI_ADVANCED.md)
