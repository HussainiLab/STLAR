import numpy as np
from scipy.signal import butter, sosfiltfilt
from dataclasses import dataclass
from pathlib import Path
import threading
import os

from .detection_defaults import HILBERT as _HIL_DEF, PEAK_VALIDATION as _PV_DEF, DL as _DL_DEF, STE as _STE_DEF, \
    MNI as _MNI_DEF, RMS_PERCENTILE as _RMS_PCT_DEF

# All detection methods now use local implementations
# No external dependencies required


try:
    from ..batch_status import (UsageError as _UsageError, BatchExit as _BatchExit,
                                MissingDependencyError as _MissingDependencyError)
except ImportError:     # imported as top-level `core.Detector` (GUI)
    from hfoGUI.batch_status import (UsageError as _UsageError, BatchExit as _BatchExit,
                                     MissingDependencyError as _MissingDependencyError)


class DLModelInputError(_UsageError, RuntimeError):
    """The model and the requested input preprocessing disagree (--use-cwt with a 1-D model, or a CWT model without
    --use-cwt). A RuntimeError for in-process callers; `stlar` prints one line and exits 2."""


class OnnxRuntimeMissingError(_MissingDependencyError, RuntimeError):
    """An .onnx model was requested but onnxruntime is not installed (`stlar`: one line, exit 5). A RuntimeError for
    in-process callers, as before."""


class ConsensusDetectorError(_BatchExit):
    """Too few consensus detectors ran for the requested vote (a RuntimeError; `stlar` prints one line, exit 1)."""


def _check_package():
    """Ensure torch is available for DL detection; raise a clear error if not."""
    try:
        import torch  # noqa: F401
    except ImportError as e:
        raise RuntimeError("PyTorch is required for deep learning detection. Install with `pip install torch`." ) from e


@dataclass
class ParamDL:
    sample_freq: float
    model_path: str
    threshold: float = 0.5
    batch_size: int = 32
    window_size: float = 1.0
    overlap: float = 0.5
    use_cwt: bool = False
    debug_cwt_dir: str = None
    gap_threshold: float = 0.05  # seconds, gap for merging nearby detections (default 50ms for ripples)


class _LocalDLDetector:
    """Sliding-window DL detector (TorchScript or train-dl checkpoint). Raises if the model cannot
    be loaded; there is no RMS fallback (its output used to be saved as DL results)."""

    def __init__(self, params: ParamDL, progress_callback=None):
        self.params = params
        self.model = None
        self.window_secs = params.window_size
        self.hop_frac = params.overlap
        self.progress_callback = progress_callback
        # Auto-detect CUDA availability; fall back to CPU if not available
        self._init_device()
        self._load_model()
    
    def _init_device(self):
        """Initialize device: use CUDA if available, otherwise CPU."""
        import sys
        try:
            import torch
            print("[DL Detection] Checking CUDA availability...", file=sys.stderr, flush=True)
            if torch.cuda.is_available():
                self.device = 'cuda'
                cuda_device = torch.cuda.current_device()
                device_name = torch.cuda.get_device_name(cuda_device)
                msg = f"[DL Detection] CUDA available - using GPU ({device_name})"
                print(msg, file=sys.stderr, flush=True)
                self._progress(msg)
            else:
                self.device = 'cpu'
                msg = "[DL Detection] CUDA not available - using CPU"
                print(msg, file=sys.stderr, flush=True)
                self._progress(msg)
        except Exception as e:
            self.device = 'cpu'
            msg = f"[DL Detection] Device detection failed: {e} - falling back to CPU"
            print(msg, file=sys.stderr, flush=True)
            self._progress(msg)

    def _progress(self, msg):
        """Send progress message to callback and print to console."""
        import sys
        print(msg, flush=True)
        sys.stdout.flush()
        if self.progress_callback:
            try:
                self.progress_callback(msg)
            except Exception as e:
                print(f"Progress callback error: {e}", flush=True)

    def _load_model(self):
        self._progress(f"[DL Detection] Loading model {Path(self.params.model_path).name} ...")
        self.model, model_type = load_dl_model(self.params.model_path, self.device)
        if model_type == 6 and not self.params.use_cwt:
            raise DLModelInputError("model_type 6 (HFO_2D_CNN) needs CWT input: run with --use-cwt")
        if model_type is not None and model_type != 6 and self.params.use_cwt:
            raise DLModelInputError(f"--use-cwt makes 2-D CWT scalograms, but this is a model of type {model_type}, which "
                               f"takes a 1-D trace: drop --use-cwt (only model type 6, HFO_2D_CNN, takes CWT input)")
        self._progress(f"[DL Detection] Model ready for inference on {str(self.device).upper()}")

    def detect(self, signal, ch_name='chn1', collect_probs=False):
        prob_values = []

        if self.model is None:
            raise RuntimeError("DL model is not loaded")

        import torch
        x = np.asarray(signal, dtype=np.float32)
        fs = float(self.params.sample_freq)
        win = max(1, int(self.window_secs * fs))
        hop = max(1, int(win * (1.0 - self.hop_frac)))

        # CWT preprocessing path
        if self.params.use_cwt:
            return self._detect_cwt(x, fs, collect_probs)

        # Collect all windows first for batch processing
        windows = []
        window_indices = []
        for start in range(0, len(x), hop):
            end = min(len(x), start + win)
            seg = x[start:end]
            if seg.size == 0:
                continue
            # Normalize
            mu = seg.mean()
            sd = seg.std() + 1e-8
            seg = (seg - mu) / sd
            
            # Pad if needed to ensure consistent window size
            if len(seg) < win:
                seg = np.pad(seg, (0, win - len(seg)), mode='constant', constant_values=0)
            
            windows.append(seg)
            window_indices.append((start, end))
        
        # Batch inference for speed
        batch_size = int(self.params.batch_size)
        pos_windows = []
        pos_probs = []
        
        for batch_start in range(0, len(windows), batch_size):
            batch_end = min(len(windows), batch_start + batch_size)
            batch = windows[batch_start:batch_end]
            
            # Stack into tensor (B, 1, L) and move to device
            batch_tensor = torch.from_numpy(np.stack(batch)).unsqueeze(1).to(self.device)
            
            with torch.no_grad():
                logits = self.model(batch_tensor)
                if isinstance(logits, (list, tuple)):
                    logits = logits[0]
                probs = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
                
                # Handle both 1D and 2D outputs
                if probs.ndim > 1:
                    probs = probs.squeeze()
                if probs.ndim == 0:
                    probs = np.array([probs])
                
                prob_values.extend(probs.tolist())
                
                # Identify positive windows
                for i, prob in enumerate(probs):
                    if prob >= float(self.params.threshold):
                        idx = batch_start + i
                        pos_windows.append(window_indices[idx])
                        pos_probs.append(float(prob))

        # Debug: show probability distribution
        if prob_values:
            prob_min = min(prob_values)
            prob_max = max(prob_values)
            prob_mean = sum(prob_values) / len(prob_values)
            self._progress(f"[DL Detection] Probability distribution - min: {prob_min:.4f}, max: {prob_max:.4f}, mean: {prob_mean:.4f}")
            self._progress(f"[DL Detection] Threshold: {float(self.params.threshold):.4f}")
        self._progress(f"[DL Detection] Found {len(pos_windows)} positive windows out of {len(prob_values)} total windows")
        
        # Merge overlapping/nearby windows within configurable gap threshold (default 50 ms for ripples, can be
        # increased for longer epileptic events); drop < 20 ms runs as noise. Runs longer than 2 s are no longer
        # discarded silently: each is reported as ONE burst record (is_burst=True), see _merge_positive_windows.
        records = _merge_positive_windows(pos_windows, pos_probs, fs, self.params.gap_threshold,
                                          min_duration_s=_DL_DEF['min_event_duration_s'],
                                          max_duration_s=_DL_DEF['max_event_duration_s'])
        events = [r for r in records if not r['is_burst']]
        bursts = [r for r in records if r['is_burst']]
        self._progress(f"[DL Detection] After merging ({self.params.gap_threshold*1000:.0f}ms gap, runs < "
                       f"{_DL_DEF['min_event_duration_s']*1000:.0f}ms dropped): {len(events)} events (<= "
                       f"{_DL_DEF['max_event_duration_s']:g}s) + {len(bursts)} DL burst(s) (> "
                       f"{_DL_DEF['max_event_duration_s']:g}s, reported separately, not counted as events)")
        for i, r in enumerate(records):
            kind = 'Burst' if r['is_burst'] else 'Event'
            self._progress(f"[DL Detection]   {kind} {i+1}: {r['start']:.3f}s - {r['end']:.3f}s "
                           f"(duration: {r['end'] - r['start']:.3f}s)")
        return (records, prob_values) if collect_probs else records

    def _detect_cwt(self, signal, fs, collect_probs=False):
        """Run detection with CWT scalogram preprocessing."""
        import torch
        from torch.utils.data import DataLoader
        
        try:
            from dl_training.data import CWT_InferenceDataset, pad_collate_fn_2d
        except ImportError:
            from ..dl_training.data import CWT_InferenceDataset, pad_collate_fn_2d
        
        self._progress("[DL Detection with CWT] Segmenting signal...")
        
        # Segment signal into windows
        win = max(1, int(self.window_secs * fs))
        hop = max(1, int(win * (1.0 - self.hop_frac)))
        
        segments = []
        window_indices = []
        for start in range(0, len(signal), hop):
            end = min(len(signal), start + win)
            seg = signal[start:end]
            if seg.size == 0:
                continue
            segments.append(seg)
            window_indices.append((start, end))
        
        if not segments:
            self._progress("[DL Detection with CWT] No segments found")
            return ([], []) if collect_probs else []
        
        self._progress(f"[DL Detection with CWT] Processing {len(segments)} windows with CWT preprocessing...")
        
        # Create CWT dataset
        dataset = CWT_InferenceDataset(segments, fs=fs, debug_cwt_dir=self.params.debug_cwt_dir)
        loader = DataLoader(dataset, batch_size=self.params.batch_size, shuffle=False, collate_fn=pad_collate_fn_2d)
        
        # Run inference
        prob_values = []
        pos_windows = []
        pos_probs = []
        
        with torch.no_grad():
            for batch_idx, batch_data in enumerate(loader):
                # Handle tuple (inputs, labels) or just inputs
                if isinstance(batch_data, tuple):
                    inputs, _ = batch_data
                else:
                    inputs = batch_data
                
                inputs = inputs.to(self.device)
                logits = self.model(inputs)
                
                if isinstance(logits, (list, tuple)):
                    logits = logits[0]
                
                # Handle different output shapes
                if logits.shape[1] > 1:
                    probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                else:
                    probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
                
                prob_values.extend(probs.tolist())
                
                # Identify positive windows
                for i, prob in enumerate(probs):
                    if prob >= float(self.params.threshold):
                        idx = batch_idx * self.params.batch_size + i
                        if idx < len(window_indices):
                            pos_windows.append(window_indices[idx])
                            pos_probs.append(float(prob))
        
        self._progress(f"[DL Detection with CWT] Found {len(pos_windows)} positive windows out of {len(prob_values)} total")
        
        # Merge overlapping/nearby windows within the gap threshold (default 50 ms for ripples). As before, the CWT
        # path keeps short runs; runs longer than 2 s are reported as burst records (is_burst=True), as in the
        # 1-D path, instead of being counted as single events.
        records = _merge_positive_windows(pos_windows, pos_probs, fs, self.params.gap_threshold,
                                          min_duration_s=None, max_duration_s=_DL_DEF['max_event_duration_s'])
        n_bursts = sum(r['is_burst'] for r in records)
        if n_bursts:
            self._progress(f"[DL Detection with CWT] {n_bursts} DL burst(s) > {_DL_DEF['max_event_duration_s']:g}s "
                           f"reported separately (not counted as events)")
        return (records, prob_values) if collect_probs else records


def _merge_positive_windows(pos_windows, pos_probs, fs, gap_s, min_duration_s=None, max_duration_s=None):
    """Merge positive DL windows into records (seconds) and flag over-long runs as bursts.

    Windows whose start lies within `gap_s` of the current run's end are joined. Runs shorter than `min_duration_s`
    are dropped (None: keep all). Runs longer than `max_duration_s` (2 s by default) used to be discarded silently
    as artefact; each is now returned as ONE record with is_burst=True so it can be reported, inspected, included or
    excluded. A burst is a chain of positive windows (typically movement/chewing artefact or a long oscillatory
    episode), not a single HFO. Every record carries start, end (s), n_positive_windows, mean_prob and max_prob.
    """
    order = sorted(range(len(pos_windows)), key=lambda k: pos_windows[k][0])
    gap = int(float(gap_s) * fs)
    runs = []
    for k in order:
        start, end = pos_windows[k]
        p = float(pos_probs[k]) if k < len(pos_probs) else float('nan')
        if runs and start <= runs[-1]['end'] + gap:
            runs[-1]['end'] = max(runs[-1]['end'], end)
            runs[-1]['probs'].append(p)
        else:
            runs.append({'start': start, 'end': end, 'probs': [p]})
    min_n = int(float(min_duration_s) * fs) if min_duration_s is not None else None
    max_n = int(float(max_duration_s) * fs) if max_duration_s is not None else None
    records = []
    for r in runs:
        dur = r['end'] - r['start']
        if min_n is not None and dur < min_n:
            continue
        probs = np.asarray(r['probs'], dtype=float)
        records.append({'start': r['start'] / float(fs), 'end': r['end'] / float(fs),
                        'is_burst': bool(max_n is not None and dur > max_n),
                        'n_positive_windows': int(len(probs)),
                        'mean_prob': float(np.nanmean(probs)) if np.isfinite(probs).any() else float('nan'),
                        'max_prob': float(np.nanmax(probs)) if np.isfinite(probs).any() else float('nan')})
    return records


class _OnnxModel:
    """onnxruntime session with the call interface the DL detectors use for PyTorch models (tensor in, tensor out).

    Before 2026-12 only `dl-batch --eoi-file` (dl_classify_segments) could run an .onnx model; the full-recording scan
    (dl_detect_events / the GUI DL detector) tried torch.jit.load / torch.load on it and failed.
    """

    def __init__(self, path):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise OnnxRuntimeMissingError(f"Running the ONNX model {Path(str(path)).name} needs onnxruntime, which is not "
                               f"installed: pip install onnxruntime (in requirements-dl.txt), or use the "
                               f"TorchScript (.pt) model from export-dl") from exc
        self.path = str(path)
        self.session = ort.InferenceSession(self.path, providers=['CPUExecutionProvider'])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_rank = len(inp.shape)
        props = self.session.get_modelmeta().custom_metadata_map or {}
        self.metadata = {k[len('stlar_'):]: v for k, v in props.items() if k.startswith('stlar_')}
        fixed = self.metadata.get('fixed_input_length')
        self.fixed_input_length = int(fixed) if fixed not in (None, '') else None

    @property
    def model_type(self):
        mt = self.metadata.get('model_type')
        if mt not in (None, ''):
            return int(mt)
        return 6 if self.input_rank == 4 else None     # only HFO_2D_CNN takes (B, 1, F, T)

    def run_numpy(self, arr):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if self.fixed_input_length is not None and arr.shape[-1] != self.fixed_input_length:
            raise RuntimeError(f"{Path(self.path).name} was exported for inputs of {self.fixed_input_length} samples "
                               f"only, got {arr.shape[-1]}: re-export with --example-len {arr.shape[-1]} or use "
                               f"the TorchScript model")
        return self.session.run(None, {self.input_name: arr})[0]

    def __call__(self, x):
        import torch
        out = self.run_numpy(x.detach().cpu().numpy())
        return torch.from_numpy(np.asarray(out, dtype=np.float32)).to(x.device)

    def eval(self):
        return self

    def to(self, *args, **kwargs):
        return self


def _torchscript_metadata(path, device):
    """(module, model_type or None) from a TorchScript file; export-dl stores the type in an extra file."""
    import json
    import torch
    if not hasattr(torch.jit, 'load'):
        raise RuntimeError(f"PyTorch {torch.__version__} cannot load TorchScript (removed in PyTorch 2.16): install "
                           f"torch<2.16 (pip install -r requirements-dl.txt), or use the train-dl checkpoint (best.pt)")
    extra = {'stlar_model.json': ''}
    mdl = torch.jit.load(str(path), map_location=device, _extra_files=extra)
    model_type = None
    try:
        raw = extra.get('stlar_model.json') or ''
        if isinstance(raw, bytes):
            raw = raw.decode('utf-8')
        if raw:
            model_type = json.loads(raw).get('model_type')
            model_type = int(model_type) if model_type is not None else None
    except Exception:
        model_type = None
    return mdl, model_type


def load_dl_model(model_path, device='cpu'):
    """
    Load an HFO classifier for inference and return (model, model_type or None).

    Accepts a TorchScript file (export-dl / torch.jit.trace), a train-dl checkpoint
    ({'model_state', 'model_type'}), which is rebuilt with build_model(model_type), or an ONNX file (export-dl
    --onnx; run with onnxruntime). model_type comes from the checkpoint or from the metadata export-dl writes into
    TorchScript/ONNX files (None for older exports).
    Raises RuntimeError if the model cannot be loaded - there is NO silent fallback: before 2026-12
    a checkpoint .pt (or any load failure) quietly switched to an energy/RMS heuristic whose output
    was saved as DL results.
    """
    path = Path(str(model_path))
    if not path.exists():
        raise RuntimeError(f"DL model file not found: {path}")
    if path.suffix.lower() == '.onnx':
        try:
            mdl = _OnnxModel(path)
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Could not load ONNX model {path.name}: {type(exc).__name__}: {exc}") from exc
        return mdl, mdl.model_type
    import torch
    errors = []
    try:
        mdl, model_type = _torchscript_metadata(path, device)
        mdl.eval()
        return mdl, model_type
    except Exception as exc:
        errors.append(f"torch.jit.load: {type(exc).__name__}: {exc}")
    try:
        obj = torch.load(str(path), map_location=device, weights_only=True)
    except Exception as exc:
        errors.append(f"torch.load: {type(exc).__name__}: {exc}")
        raise RuntimeError(f"Could not load DL model {path.name}: " + " | ".join(errors))
    if isinstance(obj, dict) and 'model_state' in obj:
        try:
            from ..dl_training.model import build_model
        except ImportError:
            from dl_training.model import build_model
        model_type = int(obj.get('model_type', 2))
        mdl = build_model(model_type)
        mdl.load_state_dict(obj['model_state'])
        mdl.to(device).eval()
        return mdl, model_type
    raise RuntimeError(f"{path.name} is neither TorchScript nor a train-dl checkpoint "
                       f"(got {type(obj).__name__}); export it with export-dl")


def _probabilities(logits):
    """(N,) positive-class probabilities from (N,), (N,1) or (N,2) logits."""
    y = np.asarray(logits, dtype=np.float64)
    if y.ndim == 2 and y.shape[1] == 2:
        return 1.0 / (1.0 + np.exp(-(y[:, 1] - y[:, 0])))
    return 1.0 / (1.0 + np.exp(-y.reshape(-1)))


def set_DL_detector(params: ParamDL, progress_callback=None):
    return _LocalDLDetector(params, progress_callback=progress_callback)


def _convert_pyhfo_results_to_eois(hfos, Fs):
    """
    Attempt to convert pyHFO results into Nx2 array of [start_ms, stop_ms].
    This is a copy of the helper function from Score.py.
    """
    # Case 1.5: tuple like (array, channel_name)
    if isinstance(hfos, tuple) and len(hfos) >= 1:
        hfos = hfos[0]

    # Case 1: list of dicts with seconds
    if isinstance(hfos, (list, tuple)) and len(hfos) and isinstance(hfos[0], dict):
        start_keys = ['start', 'start_time', 't_start', 'onset']
        stop_keys = ['end', 'stop_time', 't_end', 'offset']
        rows = []
        for ev in hfos:
            s = None
            e = None
            for k in start_keys:
                if k in ev:
                    s = ev[k]
                    break
            for k in stop_keys:
                if k in ev:
                    e = ev[k]
                    break
            if s is None or e is None:
                continue
            # Many libs report seconds; if clearly too small, assume seconds
            if max(abs(s), abs(e)) < 1e6:  # not already in ms
                s_ms = float(s) * 1000.0
                e_ms = float(e) * 1000.0
            else:
                s_ms = float(s)
                e_ms = float(e)
            rows.append([s_ms, e_ms])
        if rows:
            return np.asarray(rows, dtype=float)

    # Case 2: dict with numpy arrays in samples
    if isinstance(hfos, dict):
        s = None
        e = None
        for k in ['start_samples', 'starts', 'start_idx']:
            if k in hfos:
                s = hfos[k]
                break
        for k in ['end_samples', 'ends', 'stop_idx']:
            if k in hfos:
                e = hfos[k]
                break
        if s is not None and e is not None:
            s = np.asarray(s)
            e = np.asarray(e)
            ms = 1000.0 * s / float(Fs)
            me = 1000.0 * e / float(Fs)
            return np.column_stack([ms, me]).astype(float)

    # Case 3: Nx2 numpy array in seconds or samples
    try:
        arr = np.asarray(hfos)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            first_two = arr[:, :2]
            # Heuristic: if values look like small (<1e6), could be seconds; if integers and large, samples
            if np.issubdtype(first_two.dtype, np.integer):
                ms = 1000.0 * first_two[:, 0] / float(Fs)
                me = 1000.0 * first_two[:, 1] / float(Fs)
                return np.column_stack([ms, me]).astype(float)
            else:
                # assume seconds
                return (first_two.astype(float) * 1000.0)
    except Exception:
        pass

    return np.asarray([])


def _validate_frequency_band(fs, min_freq, max_freq):
    fs = float(fs)
    low = float(min_freq)
    nyq = fs / 2.0
    high = float(max_freq) if max_freq is not None else None
    if (not np.isfinite(fs) or fs <= 0 or not np.isfinite(low) or
            not 0 < low < nyq or (high is not None and
            (not np.isfinite(high) or not low < high < nyq))):
        raise ValueError(f"Invalid frequency band [{low}, {high}]; require 0 < low < high < Nyquist ({nyq} Hz)")
    return fs, low, high


def _band_filter(data, fs, min_freq, max_freq):
    """Zero-phase Butterworth band-pass, or high-pass when max_freq is None.

    Invalid bands and filtering failures raise instead of returning broadband data.
    """
    x = np.asarray(data, dtype=np.float64)
    fs, low, high = _validate_frequency_band(fs, min_freq, max_freq)
    if high is None:
        sos = butter(4, low, btype='highpass', fs=fs, output='sos')
    else:
        sos = butter(4, [low, high], btype='bandpass', fs=fs, output='sos')
    return sosfiltfilt(sos, x)


def _validate_peaks(data, fs, events_ms, required_peaks=_PV_DEF['required_peaks'],
                    peak_threshold_sd=_PV_DEF['peak_threshold_sd']):
    """
    Validate that events contain minimum required peaks above threshold.
    
    Args:
        data: the BAND-FILTERED signal the events were detected in (validating on the raw broadband
              signal rejects nearly every ripple / fast ripple: low-frequency LFP dominates its SD)
        fs: sampling frequency
        events_ms: Nx2 array of [start_ms, end_ms]
        required_peaks: minimum number of peaks required (default 4)
        peak_threshold_sd: SD threshold for peaks (default 5.0)
    
    Returns:
        Filtered Nx2 array with only events that pass peak validation
    """
    from scipy.signal import find_peaks
    
    if len(events_ms) == 0:
        return np.asarray([])
    
    # Rectify signal (absolute value)
    rectified = np.abs(data)
    
    # Compute baseline for peak threshold
    baseline_mean = np.mean(rectified)
    baseline_std = np.std(rectified)
    peak_threshold = baseline_mean + peak_threshold_sd * baseline_std
    
    valid_events = []
    for start_ms, end_ms in events_ms:
        # Extract event segment
        start_idx = int(start_ms * fs / 1000.0)
        end_idx = int(end_ms * fs / 1000.0)
        if end_idx > len(rectified):
            end_idx = len(rectified)
        if start_idx >= end_idx:
            continue
            
        event_segment = rectified[start_idx:end_idx]
        
        # Find peaks in segment
        peaks, _ = find_peaks(event_segment)
        
        # Count peaks above threshold
        peaks_above_threshold = np.sum(event_segment[peaks] >= peak_threshold)
        
        # Keep event if it has enough peaks
        if peaks_above_threshold >= required_peaks:
            valid_events.append([start_ms, end_ms])
    
    if not valid_events:
        return np.asarray([])
    return np.asarray(valid_events, dtype=float)


def _local_ste_rms_detect(data, fs, threshold=3.0, window_size=0.01, overlap=0.5, min_freq=80.0, max_freq=500.0):
    """
    Local STE/RMS detector using scipy signal processing.
    - Bandpass filters to [min_freq, max_freq]
    - Computes windowed RMS with given window size and overlap
    - Flags windows exceeding mean + threshold * std of RMS
    - Merges contiguous windows into events and returns Nx2 [start_ms, end_ms]
    """
    x = _band_filter(data, fs, min_freq, max_freq)

    win = max(1, int(window_size * float(fs)))
    step = max(1, int(win * (1.0 - float(overlap))))
    if step <= 0:
        step = 1

    # Compute RMS per window
    rms = []
    starts = []
    n = len(x)
    i = 0
    while i < n:
        j = min(n, i + win)
        seg = x[i:j]
        if seg.size == 0:
            break
        rms.append(float(np.sqrt(np.mean(seg * seg))))
        starts.append(i)
        if j >= n:
            break
        i += step

    if not rms:
        return np.asarray([])

    rms = np.asarray(rms, dtype=float)
    mu = float(np.mean(rms))
    sigma = float(np.std(rms))
    thr = mu + float(threshold) * sigma
    hot = rms > thr

    # Merge contiguous hot windows
    events = []
    k = 0
    W = win
    while k < len(hot):
        if not hot[k]:
            k += 1
            continue
        start_sample = starts[k]
        # extend while contiguous hot
        end_sample = min(n, start_sample + W)
        k += 1
        while k < len(hot) and hot[k]:
            end_sample = min(n, starts[k] + W)
            k += 1
        # Convert to ms
        s_ms = 1000.0 * start_sample / float(fs)
        e_ms = 1000.0 * end_sample / float(fs)
        if e_ms > s_ms:
            events.append([s_ms, e_ms])

    if not events:
        return np.asarray([])
    return np.asarray(events, dtype=float)


def dl_peak_validate(data, fs, events_ms, required_peaks=_PV_DEF['required_peaks'],
                     peak_threshold_sd=_PV_DEF['peak_threshold_sd'], min_freq=_DL_DEF['peak_band_hz'][0],
                     max_freq=_DL_DEF['peak_band_hz'][1]):
    """Oscillation check for deep-learning detections, used by the GUI and `stlar dl-batch`.

    Same rule as STE/MNI: count peaks of the rectified signal band-passed to [min_freq, max_freq],
    or high-passed from min_freq when max_freq reaches/exceeds Nyquist, above mean + peak_threshold_sd * SD.
    The lower edge must remain below Nyquist. Before 2026-12 the GUI applied it to
    the raw broadband signal, where theta and 1/f power set the SD and almost every HFO failed.
    """
    events_ms = np.asarray(events_ms, dtype=float).reshape(-1, 2) if len(events_ms) else np.empty((0, 2))
    if len(events_ms) == 0:
        return events_ms
    # DL peak validation has historically used the available high-frequency band
    # on low-rate EEG; when its upper edge exceeds Nyquist, use a high-pass.
    # The lower edge is still checked by _band_filter and cannot exceed Nyquist.
    peak_max = max_freq
    if (max_freq is not None and np.isfinite(float(max_freq)) and
            float(max_freq) >= float(fs) / 2 and float(max_freq) > float(min_freq)):
        peak_max = None
    filtered = _band_filter(data, fs, min_freq, peak_max)
    out = _validate_peaks(filtered, fs, events_ms, required_peaks, peak_threshold_sd)
    return np.asarray(out, dtype=float).reshape(-1, 2) if len(out) else np.empty((0, 2))


def ste_default_max_freq(fs):
    """Default STE upper edge: 500 Hz or 99% of Nyquist, whichever is lower."""
    return min(500.0, 0.99 * float(fs) / 2.0)


def ste_detect_events(data, fs, threshold=_STE_DEF['threshold'], window_size=_STE_DEF['window_size_s'],
                      overlap=_STE_DEF['overlap'], min_freq=80.0, max_freq=None,
                      required_peaks=_PV_DEF['required_peaks'], peak_threshold_sd=_PV_DEF['peak_threshold_sd'],
                      **kwargs):
    """
    Run Short-Term Energy (RMS) detection using local implementation.
    
    Implements a windowed RMS energy detector inspired by STE/RMS methods:
    - Bandpass filters to [min_freq, max_freq]
    - Computes windowed RMS with given window size and overlap
    - Flags windows exceeding mean + threshold * std of RMS
    - Merges contiguous windows into events
    - Validates oscillatory content (default >= 4 peaks above 5 SD, core.detection_defaults.PEAK_VALIDATION)
    
    If max_freq is omitted (or None), use min(500 Hz, 0.99 * Nyquist).
    Explicit upper edges must be strictly below Nyquist; this does not recover
    frequencies at or above Nyquist.
    Returns Nx2 [start_ms, end_ms] array.
    """
    if max_freq is None:
        max_freq = ste_default_max_freq(fs)
    events = _local_ste_rms_detect(data, fs, threshold, window_size, overlap, min_freq, max_freq)

    # Peak validation (default >= 4 peaks above 5 SD) on the same band-filtered signal
    if len(events) > 0:
        filtered = _band_filter(data, fs, min_freq, max_freq)
        events = _validate_peaks(filtered, fs, events, required_peaks, peak_threshold_sd)
    
    return events


def rms_percentile_detect_events(data, fs, threshold_percentile=_RMS_PCT_DEF['threshold_percentile'],
                                 min_freq=80.0, max_freq=None, required_peaks=_PV_DEF['required_peaks'],
                                 peak_threshold_sd=_PV_DEF['peak_threshold_sd']):
    """STLAR's RMS-percentile detector: what `mni_detect_events` ran before 2026-12 (then mislabelled 'MNI').

    Not the published MNI detector (see `mni_published_detect_events` and docs/MNI_DETECTOR.md). Kept unchanged so
    earlier STLAR MNI and consensus outputs stay reproducible:
    - Butterworth band-pass [min_freq, max_freq] (high-pass at min_freq when max_freq is None)
    - RMS in 20-ms windows with 50% overlap
    - one global threshold: the `threshold_percentile` of those RMS values over the whole recording
    - contiguous supra-threshold windows merged into events
    - STLAR peak check on the band-passed signal (default >= 4 peaks above 5 SD, detection_defaults.PEAK_VALIDATION)

    Returns Nx2 [start_ms, end_ms] array.
    """
    events = _local_rms_percentile_detect(data, fs, threshold_percentile, min_freq, max_freq)
    if len(events) > 0:
        filtered = _band_filter(data, fs, min_freq, max_freq)
        events = _validate_peaks(filtered, fs, events, required_peaks, peak_threshold_sd)
    return events


def _local_rms_percentile_detect(data, fs, threshold_percentile=95.0, min_freq=80.0, max_freq=None):
    """Global-percentile RMS candidates (20-ms windows, 50% overlap); Nx2 [start_ms, end_ms]."""
    x = _band_filter(data, fs, min_freq, max_freq)

    # Use 20 ms detection window
    det_win = max(1, int(0.02 * float(fs)))
    step = max(1, int(det_win * 0.5))
    n = len(x)

    rms = []
    starts = []
    i = 0
    while i < n:
        j = min(n, i + det_win)
        seg = x[i:j]
        if seg.size == 0:
            break
        rms.append(float(np.sqrt(np.mean(seg * seg))))
        starts.append(i)
        if j >= n:
            break
        i += step

    if not rms:
        return np.asarray([])

    rms = np.asarray(rms, dtype=float)
    thr = float(np.percentile(rms, float(threshold_percentile)))
    hot = rms > thr

    events = []
    k = 0
    W = det_win
    while k < len(hot):
        if not hot[k]:
            k += 1
            continue
        start_sample = starts[k]
        end_sample = min(n, start_sample + W)
        k += 1
        while k < len(hot) and hot[k]:
            end_sample = min(n, starts[k] + W)
            k += 1
        s_ms = 1000.0 * start_sample / float(fs)
        e_ms = 1000.0 * end_sample / float(fs)
        if e_ms > s_ms:
            events.append([s_ms, e_ms])

    if not events:
        return np.asarray([])
    return np.asarray(events, dtype=float)


def mni_detect_events(data, fs, min_freq=80.0, max_freq=None, method=_MNI_DEF['method'], return_info=False,
                      **kwargs):
    """MNI HFO detection.

    method='published' (default): the published MNI detector (Zelmann et al. 2012, Clin Neurophysiol 123:106-116),
        see `mni_published_detect_events`; keyword arguments are its parameters. max_freq=None means
        min(500 Hz, 99% of Nyquist), as for STE.
    method='percentile': STLAR's RMS-percentile detector used before 2026-12 (`rms_percentile_detect_events`;
        max_freq=None means high-pass at min_freq, as it always did).

    Returns Nx2 [start_ms, end_ms]; with return_info=True, (events, info) where info reports the method and, for
    the published detector, the mode (baseline / continuous_hf), baseline amount, band and epoch thresholds.
    """
    if 'baseline_window' in kwargs:
        # Pre-2026-12 parameter that was accepted but never used by any STLAR 'MNI' implementation.
        import warnings
        kwargs.pop('baseline_window')
        warnings.warn("mni_detect_events: 'baseline_window' was never used and is ignored", DeprecationWarning,
                      stacklevel=2)
    if method == 'published':
        if 'threshold_percentile' in kwargs:
            raise TypeError("threshold_percentile applies to method='percentile' (STLAR RMS-percentile detector); "
                            "the published MNI detector uses baseline_percentile and chf_percentile")
        return mni_published_detect_events(data, fs, min_freq=min_freq, max_freq=max_freq,
                                           return_info=return_info, **kwargs)
    if method == 'percentile':
        events = rms_percentile_detect_events(data, fs, min_freq=min_freq, max_freq=max_freq, **kwargs)
        if return_info:
            return events, {'method': 'percentile', 'band_hz': [float(min_freq),
                                                                None if max_freq is None else float(max_freq)]}
        return events
    raise ValueError(f"method must be 'published' or 'percentile', not {method!r}")


# ----------------------------------------------------------------------------------------------------------------
# Published MNI detector (Zelmann et al. 2012; 2010 EMBC). Spec, sources and deviations: docs/MNI_DETECTOR.md.
# ----------------------------------------------------------------------------------------------------------------

_MNI_FIR_CACHE = {}


def _mni_fir(fs, low, high, transition_hz=_MNI_DEF['band_transition_hz'],
             attenuation_db=_MNI_DEF['stopband_attenuation_db']):
    """Linear-phase FIR band-pass with `transition_hz` transition bands and >= attenuation_db stop bands.

    Parks-McClellan (equiripple, as published); Kaiser-window FIR with the same edges if remez misses the spec.
    The upper stop band is dropped when high + transition reaches Nyquist (the lower one when low - transition
    reaches 0). Returns (taps, description dict).
    """
    from scipy import signal
    key = (float(fs), float(low), float(high), float(transition_hz), float(attenuation_db))
    if key in _MNI_FIR_CACHE:
        return _MNI_FIR_CACHE[key]
    nyq = fs / 2.0
    numtaps, beta = signal.kaiserord(attenuation_db, transition_hz / nyq)
    numtaps = int(numtaps) | 1                      # odd length: type I, any pass band
    lower_stop = low - transition_hz > 0
    upper_stop = high + transition_hz < nyq
    bands, desired = [], []
    if lower_stop:
        bands += [0.0, low - transition_hz]
        desired += [0.0]
    bands += [low, high if upper_stop else nyq]
    desired += [1.0]
    if upper_stop:
        bands += [high + transition_hz, nyq]
        desired += [0.0]
    design = 'remez'
    taps = None
    try:
        taps = signal.remez(numtaps, bands, desired, fs=fs, maxiter=100)
        w, h = signal.freqz(taps, worN=max(8192, 8 * numtaps), fs=fs)
        stop = np.zeros_like(w, dtype=bool)
        if lower_stop:
            stop |= w <= low - transition_hz
        if upper_stop:
            stop |= w >= high + transition_hz
        if stop.any() and 20 * np.log10(np.max(np.abs(h[stop])) + 1e-300) > -attenuation_db:
            taps = None
    except Exception:
        taps = None
    if taps is None:
        design = 'kaiser'
        if lower_stop and upper_stop:
            cut, pass_zero = [low - transition_hz / 2, high + transition_hz / 2], False
        elif lower_stop:
            cut, pass_zero = low - transition_hz / 2, False
        elif upper_stop:
            cut, pass_zero = high + transition_hz / 2, True
        else:
            cut = None
        taps = (np.array([1.0]) if cut is None else
                signal.firwin(numtaps, cut, window=('kaiser', beta), pass_zero=pass_zero, fs=fs))
    out = (np.asarray(taps, dtype=float),
           {'type': 'FIR', 'design': design, 'numtaps': int(len(taps)), 'transition_hz': float(transition_hz),
            'stopband_attenuation_db': float(attenuation_db), 'upper_stop_band': bool(upper_stop),
            'lower_stop_band': bool(lower_stop), 'zero_phase': 'forward-backward'})
    _MNI_FIR_CACHE[key] = out
    return out


def _mni_filter(data, fs, min_freq, max_freq, return_design=False):
    """Published MNI band-pass: equiripple FIR applied forward and backward (zero phase). Invalid bands raise."""
    from scipy.signal import oaconvolve
    fs, low, high = _validate_frequency_band(fs, min_freq, max_freq)
    if high is None:
        raise ValueError('the MNI band-pass needs an upper edge')
    taps, design = _mni_fir(fs, low, high)
    x = np.asarray(data, dtype=np.float64)
    pad = min(len(taps), max(len(x) - 1, 0))
    if pad > 0:   # odd reflection at the edges, as filtfilt does
        x = np.concatenate([2 * x[0] - x[pad:0:-1], x, 2 * x[-1] - x[-2:-pad - 2:-1]])
    y = oaconvolve(x, taps, mode='same')
    y = oaconvolve(y[::-1], taps, mode='same')[::-1]
    if pad > 0:
        y = y[pad:-pad]
    return (y, design) if return_design else y


def _mni_gabor_windows(n, fs, f1, f2, step_hz, cycles):
    """Frequency-domain Gabor (complex Morlet) windows as in RIPPLELAB f_GaborTransformWait (n must be odd)."""
    freqs = np.arange(float(f1), float(f2) + 1e-9, float(step_hz))
    if freqs.size < 2:
        freqs = np.array([float(f1), float(f2)])
    w = 2 * np.pi * np.arange(n) / n * fs
    half = n // 2 + 1
    sd = cycles / freqs                                              # Gaussian SD in seconds
    win = np.zeros((freqs.size, n))
    win[:, :half] = np.exp(-0.5 * (w[None, :half] - 2 * np.pi * freqs[:, None]) ** 2 * sd[:, None] ** 2)
    win *= np.sqrt(n) / np.linalg.norm(win, axis=1, keepdims=True)
    return win / np.sqrt(sd)[:, None], freqs


def _mni_min_wavelet_entropy(segments, fs, f1, f2, step_hz, cycles, batch=64):
    """Normalised minimum wavelet entropy of the autocorrelation of each row of `segments` (Zelmann 2010 eq. 1-3)."""
    from scipy import fft as sfft
    segments = np.atleast_2d(np.asarray(segments, dtype=float))
    L = segments.shape[1]
    n = L if L % 2 else L - 1                                        # RIPPLELAB drops a sample for odd length
    win, freqs = _mni_gabor_windows(n, fs, f1, f2, step_hz, cycles)
    half = n // 2 + 1                                                 # windows are zero above Nyquist (analytic)
    win = win[:, :half].astype(np.complex64)
    log_na = np.log(freqs.size)
    out = np.empty(segments.shape[0])
    nfft = int(2 ** np.ceil(np.log2(2 * L)))
    for i in range(0, segments.shape[0], batch):
        seg = segments[i:i + batch]
        energy = np.sum(seg * seg, axis=1)
        spec = sfft.rfft(seg, n=nfft, axis=1)
        acf = sfft.irfft(np.abs(spec) ** 2, n=nfft, axis=1)[:, :n]   # one-sided, lags 0..n-1
        with np.errstate(invalid='ignore', divide='ignore'):
            acf = acf / energy[:, None]
        acf[~np.isfinite(acf)] = 0.0
        acf_f = sfft.fft(acf, axis=1)[:, :half].astype(np.complex64)
        full = np.zeros((seg.shape[0], win.shape[0], n), dtype=np.complex64)
        full[:, :, :half] = acf_f[:, None, :] * win[None, :, :]
        coef = sfft.ifft(full, axis=2, workers=-1, overwrite_x=True)
        power = coef.real ** 2 + coef.imag ** 2                       # (segment, scale, translation)
        total = power.sum(axis=1, keepdims=True)
        with np.errstate(invalid='ignore', divide='ignore'):
            p = power / total
            plogp = p * np.log(p)
        plogp[~np.isfinite(plogp)] = 0.0                              # 0 log 0 = 0
        ent = -plogp.sum(axis=1) / log_na
        out[i:i + batch] = ent.min(axis=1)
        out[i:i + batch][energy <= 0] = 0.0                           # flat segment: no evidence of baseline
    return out


def mni_segment_wavelet_entropy(segment, fs, min_freq, max_freq, step_hz=_MNI_DEF['wavelet_step_hz'],
                                cycles=_MNI_DEF['wavelet_cycles']):
    """Normalised minimum wavelet entropy (0-1) of one band-passed segment's autocorrelation.

    White noise gives values near 1 (similar power at all scales); an oscillation gives low values.
    """
    return float(_mni_min_wavelet_entropy(np.asarray(segment, dtype=float)[None, :], float(fs), min_freq, max_freq,
                                          step_hz, cycles)[0])


_MNI_FLAT_REL_RMS = 0.01     # a segment is flat if its band RMS is < 1% (-40 dB) of the recording's median segment


def _mni_flat_samples(filtered, fs, raw=None, segment_s=_MNI_DEF['baseline_segment_s'],
                      overlap=_MNI_DEF['baseline_overlap'], filter_taps=0):
    """Boolean mask of samples without signal (zeroed, railed or disconnected input); STLAR safeguard, not published.

    Such stretches are not background EEG, but their band-passed trace is filter residue (rounding error, or
    stop-band leakage of a constant offset), whose wavelet entropy is noise-like. They used to be accepted as
    baseline, which widened the gamma fit and raised the threshold. A segment is flat if
      * its band-passed RMS is below _MNI_FLAT_REL_RMS x the median RMS of the segments with signal, or
      * the raw signal is constant there and for `filter_taps` samples on either side (the reach of the
        forward-backward filter), so that nothing but residue can be left.
    Short clipped runs within a live signal match neither rule and are treated as before.
    """
    x = np.asarray(filtered, dtype=float)
    flat = np.zeros(x.size, dtype=bool)
    L = int(round(segment_s * float(fs)))
    if L < 3 or x.size < L:
        return flat
    starts = np.arange(0, x.size - L + 1, max(1, int(round(L * (1.0 - overlap)))))
    segs = np.lib.stride_tricks.sliding_window_view(x, L)[starts]
    rms = np.sqrt(np.einsum('ij,ij->i', segs, segs) / L)
    if not np.isfinite(rms).all():
        return flat
    live = rms > 1e-9 * np.max(rms)
    residue = np.zeros(starts.size, dtype=bool)
    if raw is not None:
        run_a, run_b = _mni_runs(np.diff(np.asarray(raw, dtype=float)) == 0)         # samples run_a..run_b are equal
        long_enough = run_b - run_a + 1 >= L
        for a, b in zip(run_a[long_enough], run_b[long_enough]):
            live[(starts >= a) & (starts + L - 1 <= b)] = False
            residue |= (starts >= a + filter_taps) & (starts + L - 1 <= b - filter_taps)
    if live.any():
        residue |= rms < _MNI_FLAT_REL_RMS * np.median(rms[live])
    for s in starts[residue]:
        flat[s:s + L] = True
    return flat


def mni_detect_baseline(filtered, fs, min_freq, max_freq, segment_s=_MNI_DEF['baseline_segment_s'],
                        overlap=_MNI_DEF['baseline_overlap'], we_threshold=_MNI_DEF['wavelet_entropy_threshold'],
                        step_hz=_MNI_DEF['wavelet_step_hz'], cycles=_MNI_DEF['wavelet_cycles'], flat=None):
    """Boolean per-sample baseline mask: 125-ms segments (50% overlap) whose minimum normalised wavelet entropy
    exceeds `we_threshold` (0.67 WE_max), joined (Zelmann et al. 2012, section 2.4.2). Segments containing `flat`
    samples (see _mni_flat_samples; computed from `filtered` if None) are never baseline."""
    x = np.asarray(filtered, dtype=float)
    fs = float(fs)
    L = int(round(segment_s * fs))
    mask = np.zeros(x.size, dtype=bool)
    if L < 3 or x.size < L:
        return mask
    hop = max(1, int(round(L * (1.0 - overlap))))
    starts = np.arange(0, x.size - L + 1, hop)
    segs = np.lib.stride_tricks.sliding_window_view(x, L)[starts]
    we = _mni_min_wavelet_entropy(segs, fs, min_freq, max_freq, step_hz, cycles)
    if flat is None:
        flat = _mni_flat_samples(x, fs, None, segment_s, overlap)
    n_flat = np.concatenate([[0], np.cumsum(flat)])
    for s in starts[(we > we_threshold) & (n_flat[starts + L] == n_flat[starts])]:
        mask[s:s + L] = True
    return mask


def _mni_moving_rms(x, fs, window_s):
    from scipy.ndimage import uniform_filter1d
    w = max(1, int(round(window_s * fs)))
    w += (w + 1) % 2                                                  # odd, centred
    return np.sqrt(np.maximum(uniform_filter1d(np.asarray(x, dtype=float) ** 2, size=w, mode='reflect'), 0.0))


def _mni_gamma_threshold(values, percentile, notes=None):
    """Value at `percentile` (%) of a gamma distribution fitted (ML, location 0) to `values`.

    Fallback (STLAR, not published): the ML fit has no solution for nearly constant energy (e.g. railed data) and
    scipy raises. The gamma with the same mean and variance (method of moments) is used instead, with a warning; if
    that is undefined too, the threshold is inf (no events). `notes` (a list) receives 'moments' or 'none' then.
    """
    from scipy import stats
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    if v.size < 2 or np.ptp(v) == 0:
        return np.inf
    try:
        with np.errstate(invalid='ignore', divide='ignore'):
            shape, _, scale = stats.gamma.fit(v, floc=0)
            thr = float(stats.gamma.ppf(percentile / 100.0, shape, loc=0, scale=scale))
        if np.isfinite(thr):
            return thr
        reason = 'non-finite result'
    except Exception as exc:       # scipy: FitError/FitDataError (RuntimeError) or ValueError from the root search
        reason = f'{type(exc).__name__}: {exc}'
    import warnings
    mean, var = float(np.mean(v)), float(np.var(v))
    thr = float(stats.gamma.ppf(percentile / 100.0, mean ** 2 / var, loc=0, scale=var / mean)) if var > 0 else np.inf
    ok = np.isfinite(thr) and thr > 0
    if notes is not None:
        notes.append('moments' if ok else 'none')
    warnings.warn(f"MNI: gamma fit failed on nearly constant energy, check the recording for railed or flat data; "
                  f"{'method-of-moments threshold used' if ok else 'no threshold, no events'} ({reason})")
    return thr if ok else np.inf


def _mni_runs(mask):
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    d = np.diff(m.astype(np.int8))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)           # [start, stop)


def _mni_events(energy, threshold, fs, min_duration_s, merge_gap_s):
    """Runs of energy >= threshold lasting more than min_duration, merged when less than merge_gap apart."""
    starts, stops = _mni_runs(energy >= threshold)
    keep = (stops - starts) > min_duration_s * fs
    starts, stops = starts[keep], stops[keep]
    if starts.size == 0:
        return np.empty((0, 2))
    merged = [[starts[0], stops[0]]]
    for s, e in zip(starts[1:], stops[1:]):
        if s - merged[-1][1] < merge_gap_s * fs:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return np.asarray(merged, dtype=float) * 1000.0 / fs


def _mni_epoch_bounds(n, samples_per_epoch):
    """[start, stop) epochs of `samples_per_epoch`; a shorter remainder joins the last epoch."""
    k = max(1, n // max(1, samples_per_epoch))
    edges = [i * samples_per_epoch for i in range(k)] + [n]
    return list(zip(edges[:-1], edges[1:]))


def check_mni_parameters(baseline_percentile=None, chf_percentile=None, wavelet_entropy_threshold=None,
                         min_baseline_s_per_min=None, threshold_percentile=None):
    """Raise a one-line UsageError (a ValueError) for MNI parameters outside their valid range (None: not checked)."""
    for name, v in (('baseline_percentile', baseline_percentile), ('chf_percentile', chf_percentile),
                    ('threshold_percentile', threshold_percentile)):
        if v is not None and not 0 < float(v) < 100:
            raise _UsageError(f'MNI {name} must be strictly between 0 and 100 (percent), not {float(v):g}')
    if wavelet_entropy_threshold is not None and not 0 <= float(wavelet_entropy_threshold) <= 1:
        raise _UsageError(f'MNI wavelet_entropy_threshold is a fraction of WE_max and must be between 0 and 1, '
                          f'not {float(wavelet_entropy_threshold):g}')
    if min_baseline_s_per_min is not None and not float(min_baseline_s_per_min) >= 0:
        raise _UsageError(f'MNI min_baseline_s_per_min must be >= 0, not {float(min_baseline_s_per_min):g}')


def mni_published_detect_events(data, fs, min_freq=80.0, max_freq=None,
                                baseline_percentile=_MNI_DEF['baseline_percentile'],
                                chf_percentile=_MNI_DEF['chf_percentile'],
                                wavelet_entropy_threshold=_MNI_DEF['wavelet_entropy_threshold'],
                                min_baseline_s_per_min=_MNI_DEF['min_baseline_s_per_min'],
                                baseline_segment_s=_MNI_DEF['baseline_segment_s'],
                                baseline_overlap=_MNI_DEF['baseline_overlap'],
                                baseline_epoch_s=_MNI_DEF['baseline_epoch_s'],
                                chf_epoch_s=_MNI_DEF['chf_epoch_s'],
                                rms_window_s=_MNI_DEF['rms_window_s'],
                                chf_rms_window_s=_MNI_DEF['chf_rms_window_s'],
                                chf_smoothing_s=_MNI_DEF['chf_smoothing_s'],
                                min_duration_s=_MNI_DEF['min_duration_s'],
                                merge_gap_s=_MNI_DEF['merge_gap_s'],
                                wavelet_step_hz=_MNI_DEF['wavelet_step_hz'],
                                wavelet_cycles=_MNI_DEF['wavelet_cycles'],
                                chf_max_iterations=_MNI_DEF['chf_max_iterations'],
                                required_peaks=None, peak_threshold_sd=_PV_DEF['peak_threshold_sd'],
                                return_info=False):
    """Published MNI HFO detector (Zelmann et al. 2012 Clin Neurophysiol 123:106-116, section 2.4; 2010 EMBC).

    1. Equiripple FIR band-pass [min_freq, max_freq], 10 Hz transitions, 60 dB, forward-backward.
    2. Baseline: 125-ms segments (50% overlap) whose autocorrelation has minimum wavelet entropy > 0.67 WE_max.
    3. >= 5 s of baseline per minute: energy = 10-ms moving RMS; the recording is cut into epochs each holding
       10 s of baseline; threshold = baseline_percentile (default 99.9, the Zelmann 2012 Table 3 ROC optimum; original 99.9999)
       of a gamma fitted to the epoch's baseline energy.
       Otherwise (continuous high-frequency activity): energy = 10-ms moving average of the 5-ms RMS; per 60-s
       epoch, threshold = chf_percentile (default 90; original 95) of a gamma fitted to the energy, iterated with detected events removed
       until nothing more is detected; the last threshold that detected events is applied to the whole epoch.
    4. Events: energy >= threshold for more than 10 ms; events less than 10 ms apart are merged.

    There is no oscillation-count rule in the published method. Passing `required_peaks` adds STLAR's peak check
    (>= required_peaks peaks above peak_threshold_sd SD of the band-passed signal), an STLAR extension.
    max_freq=None uses min(500 Hz, 99% of Nyquist). See docs/MNI_DETECTOR.md for sources and deviations.
    Returns Nx2 [start_ms, end_ms]; with return_info=True, (events, info).
    """
    check_mni_parameters(baseline_percentile, chf_percentile, wavelet_entropy_threshold, min_baseline_s_per_min)
    fs = float(fs)
    if max_freq is None:
        max_freq = ste_default_max_freq(fs)
    fs, low, high = _validate_frequency_band(fs, min_freq, max_freq)
    x = np.asarray(data, dtype=float).ravel()
    n = x.size
    filtered, design = _mni_filter(x, fs, low, high, return_design=True)

    flat = _mni_flat_samples(filtered, fs, x, baseline_segment_s, baseline_overlap, design['numtaps'])
    baseline = mni_detect_baseline(filtered, fs, low, high, baseline_segment_s, baseline_overlap,
                                   wavelet_entropy_threshold, wavelet_step_hz, wavelet_cycles, flat=flat)
    duration_min = (n - int(flat.sum())) / fs / 60.0         # flat stretches are neither baseline nor signal
    baseline_s = float(baseline.sum()) / fs
    per_min = baseline_s / duration_min if duration_min > 0 else 0.0
    threshold = np.full(n, np.inf)
    epochs = []

    if n > 0 and per_min >= min_baseline_s_per_min:
        mode = 'baseline'
        energy = _mni_moving_rms(filtered, fs, rms_window_s)
        # Epochs that each hold `baseline_epoch_s` of baseline (Zelmann 2010 epoch rule, 10 s as in 2012); the
        # remainder (< baseline_epoch_s of baseline) joins the last epoch; < baseline_epoch_s in total -> one epoch.
        need = max(1, int(round(baseline_epoch_s * fs)))
        cum = np.cumsum(baseline)
        n_epochs = max(1, int(cum[-1] // need))
        edges = [0] + [int(np.searchsorted(cum, k * need)) + 1 for k in range(1, n_epochs)] + [n]
        for s, e in zip(edges[:-1], edges[1:]):
            notes = []
            thr = _mni_gamma_threshold(energy[s:e][baseline[s:e]], baseline_percentile, notes)
            threshold[s:e] = thr
            epochs.append({'start_s': s / fs, 'stop_s': e / fs, 'baseline_s': float(baseline[s:e].sum()) / fs,
                           'threshold': thr})
            if notes:
                epochs[-1]['threshold_fallback'] = notes[-1]
    else:
        mode = 'continuous_hf'
        energy = _mni_moving_rms(filtered, fs, chf_rms_window_s)
        if chf_smoothing_s:
            from scipy.ndimage import uniform_filter1d
            w = max(1, int(round(chf_smoothing_s * fs)))
            energy = uniform_filter1d(energy, size=w + (w + 1) % 2, mode='reflect')
        for s, e in _mni_epoch_bounds(n, int(round(chf_epoch_s * fs))):
            seg = energy[s:e]
            avail = ~flat[s:e]
            n_live = int(avail.sum())
            notes = []
            thr_last = None
            first = None
            iterations = 0
            converged = False
            for iterations in range(1, int(chf_max_iterations) + 1):
                thr = _mni_gamma_threshold(seg[avail], chf_percentile, notes)
                first = thr if first is None else first
                if not np.isfinite(thr):
                    converged = True
                    break
                starts, stops = _mni_runs((seg >= thr) & avail)
                keep = (stops - starts) > min_duration_s * fs
                if not keep.any():
                    converged = True
                    break
                for a, b in zip(starts[keep], stops[keep]):
                    avail[a:b] = False
                thr_last = thr
            final = thr_last if thr_last is not None else first
            threshold[s:e] = final
            epochs.append({'start_s': s / fs, 'stop_s': e / fs, 'threshold': final, 'iterations': iterations,
                           'converged': converged,
                           'removed_fraction': float(1 - avail.sum() / n_live) if n_live else 0.0})
            if notes:
                epochs[-1]['threshold_fallback'] = notes[-1]

    events = _mni_events(energy, threshold, fs, min_duration_s, merge_gap_s) if n else np.empty((0, 2))
    n_candidates = len(events)
    if required_peaks is not None and len(events):
        events = _validate_peaks(filtered, fs, events, int(required_peaks), float(peak_threshold_sd))
        events = np.asarray(events, dtype=float).reshape(-1, 2) if len(events) else np.empty((0, 2))
    if not return_info:
        return events
    info = {'method': 'published', 'mode': mode, 'band_hz': [low, high], 'filter': design,
            'baseline_s': baseline_s, 'baseline_s_per_min': per_min, 'flat_s': float(flat.sum()) / fs,
            'min_baseline_s_per_min': float(min_baseline_s_per_min), 'epochs': epochs,
            'n_candidates': int(n_candidates), 'n_events': int(len(events)),
            'peak_validation': None if required_peaks is None else
            {'required_peaks': int(required_peaks), 'peak_threshold_sd': float(peak_threshold_sd)}}
    return events, info


def dl_detect_events(data, fs, model_path, threshold=_DL_DEF['threshold'], batch_size=_DL_DEF['batch_size'],
                     window_size=_DL_DEF['window_size_s'], overlap=_DL_DEF['overlap'], progress_callback=None,
                     dump_probs=False, use_cwt=False, debug_cwt_dir=None, gap_threshold=_DL_DEF['gap_threshold_s'],
                     return_info=False, **kwargs):
    """
    Run Deep Learning detection using local PyTorch/ONNX implementation.
    
    Args:
        use_cwt: If True, apply CWT scalogram preprocessing (for models trained with --use-cwt)
        debug_cwt_dir: Optional directory to save CWT scalogram images for debugging
        gap_threshold: Gap in seconds for merging nearby detections (default 0.05s = 50ms for ripples)
        return_info: If True, also return a dict with per-event details and the DL bursts.

    Returns:
        eois: (N, 2) [start_ms, stop_ms] of ordinary DL events (merged positive runs of at most 2 s). DL bursts --
        merged positive stretches longer than 2 s, which were discarded silently before 2026-12 -- are never in
        `eois`; they are returned in info['bursts'] (one record each: start_ms, stop_ms, duration_ms,
        n_positive_windows, mean_prob, max_prob, is_burst=True). STLAR's CLI and GUI always request them.
        Return value: eois, then probs if dump_probs, then info if return_info (a tuple when either is set).
        info = {'events': [per-event dicts, aligned with eois, is_burst=False], 'bursts': [...], 'n_bursts': int,
        'max_event_duration_s': 2.0}.
    """
    _check_package()

    args = ParamDL(
        sample_freq=float(fs),
        model_path=str(model_path),
        threshold=float(threshold),
        batch_size=int(batch_size),
        window_size=float(window_size),
        overlap=float(overlap),
        use_cwt=bool(use_cwt),
        debug_cwt_dir=debug_cwt_dir,
        gap_threshold=float(gap_threshold)
    )
    detector = set_DL_detector(args, progress_callback=progress_callback)
    signal = np.asarray(data, dtype=np.float32)
    detection_results = detector.detect(signal, 'chn1', collect_probs=dump_probs)

    prob_values = None
    if dump_probs:
        detection_results, prob_values = detection_results

    events_info, bursts_info = [], []
    if (isinstance(detection_results, (list, tuple)) and len(detection_results)
            and all(isinstance(r, dict) and 'is_burst' in r for r in detection_results)):
        for r in detection_results:
            rec = {'start_ms': float(r['start']) * 1000.0, 'stop_ms': float(r['end']) * 1000.0}
            rec['duration_ms'] = rec['stop_ms'] - rec['start_ms']
            rec.update(n_positive_windows=int(r['n_positive_windows']), mean_prob=float(r['mean_prob']),
                       max_prob=float(r['max_prob']), is_burst=bool(r['is_burst']))
            (bursts_info if rec['is_burst'] else events_info).append(rec)
        eois = (np.asarray([[e['start_ms'], e['stop_ms']] for e in events_info], dtype=float)
                if events_info else np.empty((0, 2)))
    else:
        eois = _convert_pyhfo_results_to_eois(detection_results, fs)
    if bursts_info and not return_info:
        msg = (f"[DL Detection] {len(bursts_info)} DL burst(s) > {_DL_DEF['max_event_duration_s']:g} s not returned "
               f"(call dl_detect_events(..., return_info=True) to get them)")
        print(msg)
        if progress_callback:
            progress_callback(msg)
    out = [eois]
    if dump_probs:
        out.append(np.asarray(prob_values, dtype=float) if prob_values is not None else np.asarray([]))
    if return_info:
        out.append({'events': events_info, 'bursts': bursts_info, 'n_bursts': len(bursts_info),
                    'max_event_duration_s': float(_DL_DEF['max_event_duration_s'])})
    return out[0] if len(out) == 1 else tuple(out)


DL_MIN_SEGMENT_SAMPLES = 96   # Spectrogram2DCNN.MIN_LEN; longer segments are never padded


def dl_classify_segments(data, fs, segments_ms, model_path, threshold=0.5, batch_size=32, progress_callback=None):
    """
    Classify provided segments (EOIs) using a deep learning model if available.

    Inputs:
    - data: 1D signal array
    - fs: sampling frequency (Hz)
    - segments_ms: Nx2 array/list of [start_ms, end_ms]
    - model_path: path to model file (.pt/.pth for PyTorch, .onnx for ONNX)
    - threshold: probability threshold for positive class
    - batch_size: batch size for inference
    - progress_callback: optional function to call with progress updates

    Returns:
    - probs: 1D array of probabilities per segment (float in [0,1])
    - labels: list of string labels ('positive'/'negative') based on threshold
    """
    def _progress(msg):
        print(msg)
        if progress_callback:
            try:
                progress_callback(msg)
            except Exception as e:
                print(f"Progress callback error: {e}")
    
    segments_ms = np.asarray(segments_ms, dtype=float)
    if segments_ms.size == 0:
        return np.asarray([]), []

    # Extract segments and z-score EACH ONE on its own samples, as the training dataset does
    # (dl_training.data.SegmentDataset). Before 2026-12 every segment was zero-padded to the longest segment
    # in the call and z-scored INCLUDING the padding, so a segment's input (and probability)
    # depended on the other segments; failures fell back silently to an energy heuristic.
    x = np.asarray(data, dtype=np.float32)
    idx = np.round(segments_ms * float(fs) / 1000.0).astype(int)
    idx = np.clip(idx, 0, len(x))
    segs = []
    for s_i, e_i in idx:
        seg = x[s_i:e_i].astype(np.float32) if e_i > s_i else np.zeros(1, dtype=np.float32)
        seg = (seg - seg.mean()) / (seg.std() + 1e-8)
        if len(seg) < DL_MIN_SEGMENT_SAMPLES:
            # zero-pad very short segments AFTER normalisation, as training batch padding does;
            # Spectrogram2DCNN cannot take shorter inputs (STFT reflect pad + 2 max-pools)
            seg = np.pad(seg, (0, DL_MIN_SEGMENT_SAMPLES - len(seg)))
        segs.append(seg.astype(np.float32))

    if str(model_path).lower().endswith('.onnx'):
        _progress(f"[DL] Loading ONNX model {os.path.basename(str(model_path))}")
        if not Path(str(model_path)).exists():
            raise RuntimeError(f"DL model file not found: {model_path}")
        onnx_model = _OnnxModel(model_path)
        if onnx_model.model_type == 6:
            raise DLModelInputError("model_type 6 (HFO_2D_CNN) needs CWT scalograms, not raw segments (--eoi-file classification supports 1-D models only)")
        run = onnx_model.run_numpy
    else:
        import torch
        _progress(f"[DL] Loading model {os.path.basename(str(model_path))}")
        mdl, model_type = load_dl_model(model_path, 'cpu')
        if model_type == 6:
            raise DLModelInputError("model_type 6 (HFO_2D_CNN) needs CWT scalograms, not raw segments (--eoi-file classification supports 1-D models only)")
        def run(arr):
            with torch.no_grad():
                return mdl(torch.from_numpy(arr)).detach().cpu().numpy()

    # Batch segments of equal length together, so no padding enters any segment's input
    probs = np.empty(len(segs), dtype=float)
    by_len = {}
    for k, seg in enumerate(segs):
        by_len.setdefault(len(seg), []).append(k)
    _progress(f"[DL] Classifying {len(segs)} segments ({len(by_len)} distinct lengths)")
    for L, ks in by_len.items():
        for i in range(0, len(ks), int(batch_size)):
            chunk = ks[i:i + int(batch_size)]
            arr = np.stack([segs[k] for k in chunk])[:, None, :].astype(np.float32)
            probs[chunk] = _probabilities(run(arr))

    labels = ['positive' if float(p) >= float(threshold) else 'negative' for p in probs]
    return np.asarray(probs, dtype=float), labels


# ============================================================================
# Consensus Detection: Combine Hilbert, STE, and MNI via voting
# ============================================================================

def _merge_overlaps(events, overlap_threshold_ms=10.0):
    """
    Merge overlapping or near-overlapping events.
    
    Args:
        events: Nx2 array of [start_ms, stop_ms]
        overlap_threshold_ms: events within this distance are merged
    
    Returns:
        Merged Nx2 array
    """
    if events is None or len(events) == 0:
        return np.asarray([])
    
    events = np.asarray(events, dtype=float)
    if events.ndim == 1:
        events = events.reshape(-1, 2)
    
    # Sort by start time
    events = events[np.argsort(events[:, 0])]
    
    merged = []
    current_start, current_stop = events[0]
    
    for i in range(1, len(events)):
        start, stop = events[i]
        # Check if this event overlaps or is within threshold of current
        if start <= current_stop + overlap_threshold_ms:
            # Merge: extend current_stop
            current_stop = max(current_stop, stop)
        else:
            # No overlap: save current and start new
            merged.append([current_start, current_stop])
            current_start, current_stop = start, stop
    
    # Add final event
    merged.append([current_start, current_stop])
    
    return np.asarray(merged, dtype=float)


def _vote_consensus(all_events_list, voting_strategy='majority', overlap_threshold_ms=10.0):
    """Return connected regions of simultaneous distinct-detector support (ms).

    Expand each closed input interval by half the nonnegative tolerance on each
    side. A time qualifies when at least 3, 2, or 1 distinct detectors cover it
    for strict, majority, or any voting, respectively. Duplicate intervals
    from one detector contribute only one vote. Output bounds are the connected
    components of these qualifying *expanded* intervals, not original event
    bounds: they can extend outside the input and can include tolerance gaps.
    Point-only coincidence is rejected: every output has positive duration.
    Separate coincident regions are not joined through unsupported time.
    """
    required = {'strict': 3, 'majority': 2, 'any': 1}
    if voting_strategy not in required:
        raise ValueError("voting_strategy must be 'strict', 'majority', or 'any'")
    tolerance = float(overlap_threshold_ms)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('overlap_threshold_ms must be finite and nonnegative')

    boundaries = {}
    for detector, events in enumerate(all_events_list):
        if events is None:
            continue
        for start, stop in np.asarray(events, dtype=float).reshape(-1, 2):
            if not np.isfinite(start) or not np.isfinite(stop) or stop < start:
                raise ValueError('event bounds must be finite and ordered')
            boundaries.setdefault(start - tolerance / 2, [[], []])[0].append(detector)
            boundaries.setdefault(stop + tolerance / 2, [[], []])[1].append(detector)

    active = {}
    components = []
    previous = None

    def add(start, stop):
        if components and start <= components[-1][1]:
            components[-1][1] = max(components[-1][1], stop)
        else:
            components.append([start, stop])

    for time in sorted(boundaries):
        if previous is not None and len(active) >= required[voting_strategy]:
            add(previous, time)
        starts, stops = boundaries[time]
        for detector in starts:
            active[detector] = active.get(detector, 0) + 1
        if len(active) >= required[voting_strategy]:
            add(time, time)
        for detector in stops:
            active[detector] -= 1
            if active[detector] == 0:
                del active[detector]
        previous = time
    positive = [event for event in components if event[1] > event[0]]
    return np.asarray(positive, dtype=float) if positive else np.empty((0, 2), dtype=float)


def consensus_detect_events(data, fs, 
                           hilbert_params=None, ste_params=None, mni_params=None,
                           voting_strategy='majority', overlap_threshold_ms=20.0, return_info=False, **kwargs):
    """
    Run Hilbert, STE, and MNI detectors and return consensus events.
    
    Args:
        data: 1D signal array
        fs: sampling frequency (Hz)
        hilbert_params: dict of hilbert_detect_events kwargs
        ste_params: dict of ste_detect_events kwargs
        mni_params: dict of mni_detect_events kwargs
        voting_strategy: 'strict' (3/3), 'majority' (2/3), 'any' (1/3)
        overlap_threshold_ms: expand each event by half this distance for voting (default 20 ms)
        return_info: also return {'failed_detectors': {name: error}}
    
    A detector that raises casts no votes and a warning is issued. If fewer detectors ran than the vote needs
    (strict 3, majority 2, any 1), ConsensusDetectorError (a RuntimeError) is raised instead of returning no events.

    Returns:
        Nx2 array of [start_ms, stop_ms] consensus events; with return_info=True, (events, info)
    """
    # Import locally to handle circular deps
    from .Score import hilbert_detect_events
    
    # All default detectors use the same available band; supplied bands are never clipped.
    default_max = ste_default_max_freq(fs)
    # Default parameters: shared defaults (core.detection_defaults)
    if hilbert_params is None:
        hilbert_params = {
            'epoch': _HIL_DEF['epoch_s'],
            'sd_num': _HIL_DEF['threshold_sd'],
            'min_duration': _HIL_DEF['min_duration_ms'],
            'min_freq': 80.0,
            'max_freq': default_max,
            'required_peak_number': _HIL_DEF['required_peaks'],
            'required_peak_sd': _HIL_DEF['required_peak_sd'],
            'boundary_fraction': _HIL_DEF['boundary_percent'] / 100.0
        }
    elif hilbert_params.get('max_freq', 1) is None:
        # Resolve an explicit automatic cutoff without mutating the caller's dict.
        hilbert_params = {**hilbert_params, 'max_freq': default_max}
    
    if ste_params is None:
        ste_params = {
            'threshold': _STE_DEF['threshold'],
            'window_size': _STE_DEF['window_size_s'],
            'overlap': _STE_DEF['overlap'],
            'min_freq': 80.0,
            'max_freq': default_max,
            'required_peaks': _PV_DEF['required_peaks'],
            'peak_threshold_sd': _PV_DEF['peak_threshold_sd']
        }
    
    if mni_params is None:
        # Published MNI detector (Zelmann et al. 2012) since 2026-12; before that consensus used STLAR's
        # RMS-percentile detector (pass {'method': 'percentile', 'threshold_percentile': 95.0, ...} to reproduce).
        mni_params = {
            'method': _MNI_DEF['method'],
            'min_freq': 80.0,
            'max_freq': default_max,
        }
    elif mni_params.get('max_freq', 1) is None and mni_params.get('method', _MNI_DEF['method']) == 'published':
        mni_params = {**mni_params, 'max_freq': default_max}
    
    # Reject invalid requested bands before detector errors can be downgraded to warnings.
    for params, kind in ((hilbert_params, 'hilbert'), (ste_params, 'ste'), (mni_params, 'mni')):
        low = params.get('min_freq', 80.0)
        high = params.get('max_freq')
        if kind == 'ste' and high is None:
            high = default_max
        _validate_frequency_band(fs, low, high)

    # Run all three detectors. A failed detector casts no votes; say so (majority would silently need the other two).
    import warnings
    required = {'strict': 3, 'majority': 2, 'any': 1}.get(voting_strategy, 0)      # invalid names raise in the vote
    all_events, failed = [], {}
    for name, detect, params in (('hilbert', hilbert_detect_events, hilbert_params),
                                 ('ste', ste_detect_events, ste_params),
                                 ('mni', mni_detect_events, mni_params)):
        try:
            eois = detect(data, fs, **params)
        except Exception as exc:
            failed[name] = f'{type(exc).__name__}: {exc}'
            warnings.warn(f"consensus: {name} detector failed and casts no votes: {exc!r}")
            eois = np.asarray([])
        # Merge overlaps within each detector result
        all_events.append(_merge_overlaps(eois, overlap_threshold_ms) if len(eois) > 0 else eois)
    if 3 - len(failed) < required:
        raise ConsensusDetectorError(
            f"consensus '{voting_strategy}' needs {required} working detector(s), only {3 - len(failed)} of 3 ran ("
            + '; '.join(f'{k} failed: {v}' for k, v in failed.items()) + ')')

    # Vote on consensus
    consensus_eois = _vote_consensus(all_events, voting_strategy, overlap_threshold_ms)
    # Expansion during voting may extend beyond the recording; retain only
    # positive-duration intersections with the recorded time span.
    consensus_eois = np.clip(consensus_eois, 0, 1000.0 * len(data) / fs)
    consensus_eois = consensus_eois[consensus_eois[:, 1] > consensus_eois[:, 0]]
    return (consensus_eois, {'failed_detectors': failed}) if return_info else consensus_eois