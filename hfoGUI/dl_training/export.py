"""Export a train-dl checkpoint to TorchScript (the main inference format) and, optionally, ONNX.

TorchScript (--ts) needs only PyTorch. ONNX (--onnx) is optional: torch's exporter needs the `onnx` and
`onnxscript` packages (requirements-onnx.txt / the [onnx] extra), and a requested ONNX file that cannot be produced
is an error (exit status 1, or 5 if those packages are missing) -- before 2026-12 it was a printed warning with exit 0,
and the message always named `onnx` even when `onnxscript` was the missing package.

The ONNX graph must accept any batch size (and, for 1-D models, any segment length): with torch >= 2.9 the default
(dynamo) exporter ignored `dynamic_axes` and baked batch = 1 into a Reshape, so onnxruntime failed on batch > 1
(dl-batch --eoi-file). Every exported graph is now checked with onnxruntime against the eager model at batch 3 and
several lengths before it is kept; the dynamo exporter is tried first, then the legacy (TorchScript-based) one.
Model metadata (model type, input kind) is stored in both files, so dl-batch can check --use-cwt against the model.
"""
import argparse
import contextlib
import importlib.util
import io
import json
import logging
import os
import shutil
import tempfile
import warnings
from pathlib import Path

import torch

from .model import build_model
from .model_types import MODEL_NAMES, MODEL_TYPE_HELP, check_cwt_compatible

try:
    from ..batch_status import BatchExit, EXIT_ERROR, MissingDependencyError, UsageError
except ImportError:     # loaded as top-level `dl_training.export`
    from hfoGUI.batch_status import BatchExit, EXIT_ERROR, MissingDependencyError, UsageError

METADATA_FILE = 'stlar_model.json'           # TorchScript _extra_files entry
ONNX_METADATA_PREFIX = 'stlar_'              # ONNX metadata_props keys: stlar_model_type, stlar_input, ...
ONNX_EXPORT_MODULES = ('onnx', 'onnxscript')
VERIFY_LENGTHS = (119, 576, 2400)            # besides --example-len; 119 = 25 ms at 4.8 kHz


def trace_and_verify(model, dummy, is_2d_input=False, lengths=(119, 576, 2400)):
    """torch.jit.trace the model; if the tracer's own sanity check fails (HFOTransformer's
    encoder fast path differs between tracing runs), retrace with check_trace=False and accept the
    result only if it matches the eager model at several input lengths (raises otherwise)."""
    with torch.no_grad():
        try:
            return torch.jit.trace(model, dummy)
        except torch.jit.TracingCheckError:
            ts = torch.jit.trace(model, dummy, check_trace=False)
        for L in lengths:
            x = torch.randn(2, 1, 64, L) if is_2d_input else torch.randn(2, 1, L)
            x = x.to(dummy.device)
            if not torch.allclose(ts(x), model(x), atol=1e-4):
                raise RuntimeError(f"traced model differs from the eager model at length {L}")
    return ts


def missing_onnx_export_modules():
    """Names of the packages torch's ONNX exporter needs that are not installed."""
    return [m for m in ONNX_EXPORT_MODULES if importlib.util.find_spec(m) is None]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Export an HFO model to TorchScript (and optionally ONNX)")
    p.add_argument('--ckpt', required=True, help='Path to best.pt checkpoint')
    p.add_argument('--ts', required=True, help='Output TorchScript path (.pt)')
    p.add_argument('--onnx', default=None, help='Optional output ONNX path (needs onnx + onnxscript)')
    p.add_argument('--example-len', type=int, default=2000, help='Example segment length for tracing')
    p.add_argument('--model-type', type=int, default=None,
                   help=MODEL_TYPE_HELP + ' (normally read from the checkpoint)')
    p.add_argument('--use-cwt', action='store_true', help='Model takes CWT scalograms (model type 6)')
    return p.parse_args(argv)


def _resolve_type(ckpt, model_type, use_cwt):
    ckpt_type = ckpt.get('model_type') if isinstance(ckpt, dict) else None
    if model_type is not None and ckpt_type is not None and int(model_type) != int(ckpt_type):
        raise UsageError(f"export-dl: --model-type {model_type} does not match the checkpoint's model type "
                         f"{ckpt_type} ({MODEL_NAMES.get(int(ckpt_type), '?')}); omit --model-type")
    if ckpt_type is not None:
        mt = int(ckpt_type)
    elif model_type is not None:
        mt = int(model_type)
    else:
        mt = 6 if use_cwt else 2
    if mt not in MODEL_NAMES:
        raise UsageError(f"export-dl: unknown model type {mt}")
    # a type-6 checkpoint implies CWT input; only --use-cwt with a 1-D model is contradictory
    check_cwt_compatible(mt, use_cwt, 'export-dl', require_flag_for_cwt_model=False)
    return mt


def export_model(ckpt_path, ts_path, onnx_path=None, example_len=2000, model_type=None, use_cwt=False,
                 verify_onnx=True):
    """Write TorchScript (always) and ONNX (if onnx_path). Returns {'ts': path, 'onnx': path or None, ...}."""
    if onnx_path:
        missing = missing_onnx_export_modules()
        if missing:     # fail before writing anything
            raise MissingDependencyError(
                f"export-dl --onnx needs the package(s) {' and '.join(missing)}, which are not installed; install "
                f"them with: pip install -r requirements-onnx.txt (or pip install {' '.join(missing)}). "
                f"Omit --onnx to export TorchScript only")
    if not hasattr(torch.jit, 'trace'):
        raise MissingDependencyError(
            f"export-dl writes TorchScript, which PyTorch {torch.__version__} no longer provides (torch.jit was "
            f"removed in PyTorch 2.16); install torch<2.16, e.g. pip install -r requirements-dl.txt")
    device = torch.device('cpu')
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    mt = _resolve_type(ckpt, model_type, use_cwt)
    num_classes = ckpt.get('num_classes', 1)
    model = build_model(mt, num_classes=num_classes)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    is_2d_input = mt == 6          # HFO_2D_CNN takes (B, 1, F=64, T) scalograms; all other types (B, 1, L)
    ex_len = int(example_len)
    dummy = torch.randn(1, 1, 64, ex_len, device=device) if is_2d_input else torch.randn(1, 1, ex_len, device=device)
    meta = {'model_type': mt, 'model_type_name': MODEL_NAMES[mt], 'num_classes': int(num_classes),
            'input': 'cwt_scalogram' if is_2d_input else 'trace', 'example_len': ex_len}

    ts = trace_and_verify(model, dummy, is_2d_input)
    Path(ts_path).parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(ts, str(ts_path), _extra_files={METADATA_FILE: json.dumps(meta)})
    print(f"✓ Saved TorchScript to {ts_path}")
    result = {'ts': str(ts_path), 'onnx': None, 'meta': meta}

    if onnx_path:
        info = export_onnx(model, onnx_path, is_2d_input, ex_len, meta, verify=verify_onnx)
        result['onnx'] = str(onnx_path)
        result['onnx_info'] = info
    return result


def _onnx_export(model, path, is_2d_input, ex_len, exporter):
    axis = 3 if is_2d_input else 2
    # batch 2 in the example: torch.export specialises dimensions whose example size is 1
    x = torch.randn(2, 1, 64, ex_len) if is_2d_input else torch.randn(2, 1, ex_len)
    onnx_log = logging.getLogger('torch.onnx')          # 'torchvision is not installed. Skipping ...' notices
    old_level = onnx_log.level
    onnx_log.setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter('ignore')
            if exporter == 'dynamo':
                from torch.export import Dim
                dyn = getattr(Dim, 'DYNAMIC', None)
                batch, length = (dyn, dyn) if dyn is not None else (Dim('batch'), Dim('length'))
                torch.onnx.export(model, (x,), str(path), input_names=['input'], output_names=['logits'],
                                  dynamo=True, dynamic_shapes=({0: batch, axis: length},), verbose=False)
            else:
                torch.onnx.export(model, (x,), str(path), input_names=['input'], output_names=['logits'],
                                  opset_version=17, dynamo=False,
                                  dynamic_axes={'input': {0: 'batch', axis: 'length'}, 'logits': {0: 'batch'}})
    finally:
        onnx_log.setLevel(old_level)


def _check_onnx(model, path, is_2d_input, lengths):
    """{length: max |onnx - eager| or error string} at batch 3 (onnxruntime)."""
    import numpy as np
    import onnxruntime as ort
    try:
        sess = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    except Exception as exc:        # invalid graph: a failed check, so export_onnx tries the next exporter
        return {L: f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}" for L in lengths}
    name = sess.get_inputs()[0].name
    out = {}
    for L in lengths:
        x = torch.randn(3, 1, 64, L) if is_2d_input else torch.randn(3, 1, L)
        with torch.no_grad():
            ref = model(x).numpy()
        try:
            got = sess.run(None, {name: x.numpy()})[0]
        except Exception as exc:
            out[L] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}"
            continue
        out[L] = float(np.abs(got - ref).max()) if got.shape == ref.shape else f"shape {got.shape} != {ref.shape}"
    return out


def _ok(v):
    return isinstance(v, float) and v <= 1e-3


def _write_onnx_metadata(path, meta):
    import onnx
    m = onnx.load(str(path))
    for k, v in meta.items():
        entry = m.metadata_props.add()
        entry.key, entry.value = ONNX_METADATA_PREFIX + k, str(v)
    onnx.save(m, str(path))


def export_onnx(model, onnx_path, is_2d_input, ex_len, meta, verify=True):
    """Export ONNX with dynamic batch (and length); raise BatchExit (exit 1) if no exporter gives a valid graph."""
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    have_ort = importlib.util.find_spec('onnxruntime') is not None
    lengths = [ex_len] + [L for L in VERIFY_LENGTHS if L != ex_len]
    attempts, fixed_length_candidate = [], None
    tmp = Path(tempfile.mkdtemp(prefix='stlar-onnx-'))
    try:
        for exporter in ('dynamo', 'legacy'):
            cand = tmp / f'{exporter}.onnx'
            try:
                _onnx_export(model, cand, is_2d_input, ex_len, exporter)
            except Exception as exc:
                attempts.append(f"{exporter} exporter: {type(exc).__name__}: {str(exc).splitlines()[0][:160] if str(exc) else ''}")
                continue
            if not (verify and have_ort):
                chosen, info = cand, {'exporter': exporter, 'verified': False}
                break
            res = _check_onnx(model, cand, is_2d_input, lengths)
            if all(_ok(v) for v in res.values()):
                chosen, info = cand, {'exporter': exporter, 'verified': True, 'max_abs_diff': res}
                break
            attempts.append(f"{exporter} exporter: onnxruntime check at batch 3 failed {res}")
            if _ok(res[ex_len]) and fixed_length_candidate is None:
                fixed_length_candidate = (cand, {'exporter': exporter, 'verified': True, 'max_abs_diff': res})
        else:
            if fixed_length_candidate is None:
                raise BatchExit(f"ONNX export to {onnx_path} failed ({'; '.join(attempts)}). The TorchScript model "
                                f"was written and is the recommended format", EXIT_ERROR)
            chosen, info = fixed_length_candidate
            info['fixed_input_length'] = ex_len
            meta = dict(meta, fixed_input_length=ex_len)
            print(f"⚠️  The ONNX graph only accepts inputs of length {ex_len} (--example-len) for this model type "
                  f"({meta['model_type_name']}); any batch size works. Re-export with --example-len equal to the "
                  f"dl-batch window length in samples, or use the TorchScript model")
        _write_onnx_metadata(chosen, meta)
        shutil.move(str(chosen), str(onnx_path))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if info.get('verified'):
        print(f"✓ Saved ONNX to {onnx_path} ({info['exporter']} exporter; matches the PyTorch model at batch 3)")
    else:
        print(f"✓ Saved ONNX to {onnx_path} ({info['exporter']} exporter; NOT checked: onnxruntime is not "
              f"installed)")
    return info


def main(argv=None):
    args = parse_args(argv)
    return export_model(args.ckpt, args.ts, args.onnx, args.example_len, args.model_type, args.use_cwt)


if __name__ == '__main__':
    main()
