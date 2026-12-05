import numpy as np
from scipy.signal import butter, sosfiltfilt
from dataclasses import dataclass
from pathlib import Path
import threading
import os

# All detection methods now use local implementations
# No external dependencies required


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
        import torch
        torch.set_grad_enabled(False)
        self.model, model_type = load_dl_model(self.params.model_path, self.device)
        if model_type == 6 and not self.params.use_cwt:
            raise RuntimeError("model_type 6 (HFO_2D_CNN) needs CWT input: run with --use-cwt")
        self._progress(f"[DL Detection] Model ready for inference on {str(self.device).upper()}")

    def detect(self, signal, ch_name='chn1', collect_probs=False):
        prob_values = []

        if self.model is None:
            raise RuntimeError("DL model is not loaded")

        import torch
        x = np.asarray(signal, dtype=np.float32)
        fs = float(self.params.sample_freq)
        win = max(1, int(self.window_secs * fs))
        hop = max(1, int(win * self.hop_frac))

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
        batch_size = 256  # Process 256 windows at a time
        pos_windows = []
        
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

        # Debug: show probability distribution
        if prob_values:
            prob_min = min(prob_values)
            prob_max = max(prob_values)
            prob_mean = sum(prob_values) / len(prob_values)
            self._progress(f"[DL Detection] Probability distribution - min: {prob_min:.4f}, max: {prob_max:.4f}, mean: {prob_mean:.4f}")
            self._progress(f"[DL Detection] Threshold: {float(self.params.threshold):.4f}")
        self._progress(f"[DL Detection] Found {len(pos_windows)} positive windows out of {len(prob_values)} total windows")
        
        # Merge overlapping/nearby windows within configurable gap threshold
        # Default 50ms for ripples, can be increased for longer epileptic events
        max_gap_samples = int(self.params.gap_threshold * fs)
        merged = []
        for start, end in pos_windows:
            if not merged:
                merged.append([start, end])
            elif start <= merged[-1][1] + max_gap_samples:
                # Within gap threshold, merge by extending the end
                merged[-1][1] = max(merged[-1][1], end)
            else:
                # Gap too large, start new event
                merged.append([start, end])

        # Filter out very short events (< 20ms noise) and extremely long events (> 2 seconds artifact)
        min_duration_samples = int(0.02 * fs)  # 20ms minimum
        max_duration_samples = int(2.0 * fs)   # 2 second maximum
        filtered = []
        for start, end in merged:
            duration = end - start
            if min_duration_samples <= duration <= max_duration_samples:
                filtered.append([start, end])

        self._progress(f"[DL Detection] After merging: {len(merged)} events ({self.params.gap_threshold*1000:.0f}ms gap)")
        self._progress(f"[DL Detection] After filtering (20ms-2s): {len(filtered)} events")
        for i, (start, end) in enumerate(filtered):
            duration_sec = (end - start) / float(fs)
            self._progress(f"[DL Detection]   Event {i+1}: {start//int(fs)}s - {end//int(fs)}s (duration: {duration_sec:.3f}s)")
        events_sec = [{'start': s/float(fs), 'end': e/float(fs)} for s, e in filtered]
        return (events_sec, prob_values) if collect_probs else events_sec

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
        hop = max(1, int(win * self.hop_frac))
        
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
        
        self._progress(f"[DL Detection with CWT] Found {len(pos_windows)} positive windows out of {len(prob_values)} total")
        
        # Merge overlapping/nearby windows
        if not pos_windows:
            return ([], prob_values) if collect_probs else []
        
        # Sort by start time
        pos_windows.sort(key=lambda x: x[0])
        
        # Merge windows within configurable gap threshold (default 50ms for ripples)
        gap_samples = int(self.params.gap_threshold * fs)
        merged = []
        curr_start, curr_end = pos_windows[0]
        
        for start, end in pos_windows[1:]:
            if start - curr_end <= gap_samples:
                curr_end = max(curr_end, end)
            else:
                merged.append((curr_start, curr_end))
                curr_start, curr_end = start, end
        merged.append((curr_start, curr_end))
        
        # Convert to seconds
        events_sec = [{'start': s/fs, 'end': e/fs} for s, e in merged]
        
        return (events_sec, prob_values) if collect_probs else events_sec


def load_dl_model(model_path, device='cpu'):
    """
    Load an HFO classifier for inference and return (model, model_type or None).

    Accepts a TorchScript file (export-dl / torch.jit.trace) or a train-dl checkpoint
    ({'model_state', 'model_type'}), which is rebuilt with build_model(model_type).
    Raises RuntimeError if the model cannot be loaded - there is NO silent fallback: before 2026-12
    a checkpoint .pt (or any load failure) quietly switched to an energy/RMS heuristic whose output
    was saved as DL results.
    """
    import torch
    path = Path(str(model_path))
    if not path.exists():
        raise RuntimeError(f"DL model file not found: {path}")
    errors = []
    try:
        mdl = torch.jit.load(str(path), map_location=device)
        mdl.eval()
        return mdl, None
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


def _band_filter(data, fs, min_freq, max_freq):
    """4th-order Butterworth zero-phase band-pass [min_freq, max_freq] (high-pass to Nyquist if
    max_freq is None). Returns float array; unfiltered input if the band is invalid."""
    x = np.asarray(data, dtype=np.float64)
    nyq = 0.5 * float(fs)
    low = max(float(min_freq) / nyq if min_freq else 1e-6, 1e-6)
    high = min(float(max_freq) / nyq if max_freq else 0.999999, 0.999999)
    if fs > 0 and low < high:
        try:
            return sosfiltfilt(butter(4, [low, high], btype='band', output='sos'), x)
        except Exception:
            pass
    return x


def _validate_peaks(data, fs, events_ms, required_peaks=4, peak_threshold_sd=5.0):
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
    x = np.asarray(data, dtype=np.float32)

    # Optional bandpass
    if min_freq and max_freq and max_freq > (min_freq or 0) and fs > 0:
        nyq = 0.5 * float(fs)
        low = float(min_freq) / nyq
        high = float(max_freq) / nyq
        low = max(low, 1e-6)
        high = min(high, 0.999999)
        if low < high:
            sos = butter(4, [low, high], btype='band', output='sos')
            try:
                x = sosfiltfilt(sos, x)
            except Exception:
                # Fallback to no filter if filtering fails
                pass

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


def ste_detect_events(data, fs, threshold=3.0, window_size=0.01, overlap=0.5, min_freq=80.0, max_freq=500.0, 
                      required_peaks=4, peak_threshold_sd=5.0, **kwargs):
    """
    Run Short-Term Energy (RMS) detection using local implementation.
    
    Implements a windowed RMS energy detector inspired by STE/RMS methods:
    - Bandpass filters to [min_freq, max_freq]
    - Computes windowed RMS with given window size and overlap
    - Flags windows exceeding mean + threshold * std of RMS
    - Merges contiguous windows into events
    - Validates minimum 4 peaks above 5 SD threshold
    
    Returns Nx2 [start_ms, end_ms] array.
    """
    events = _local_ste_rms_detect(data, fs, threshold, window_size, overlap, min_freq, max_freq)

    # Peak validation (minimum 4 peaks above 5 SD) on the same band-filtered signal
    if len(events) > 0:
        filtered = _band_filter(data, fs, min_freq, max_freq)
        events = _validate_peaks(filtered, fs, events, required_peaks, peak_threshold_sd)
    
    return events


def mni_detect_events(data, fs, baseline_window=10.0, threshold_percentile=99.0, min_freq=80.0, 
                      required_peaks=4, peak_threshold_sd=5.0, **kwargs):
    """
    Run MNI-style detection using local implementation.
    
    Implements a percentile-based energy detector inspired by MNI methods:
    - Optional bandpass with lower cutoff at min_freq
    - Computes windowed RMS (20 ms, 50% overlap)
    - Computes global RMS threshold at given percentile
    - Merges contiguous supra-threshold windows into events
    - Validates minimum 4 peaks above 5 SD threshold
    
    Returns Nx2 [start_ms, end_ms] array.
    """
    events = _local_mni_detect(data, fs, baseline_window, threshold_percentile, min_freq, kwargs.get('max_freq'))

    # Peak validation (minimum 4 peaks above 5 SD) on the same band-filtered signal
    if len(events) > 0:
        filtered = _band_filter(data, fs, min_freq, kwargs.get('max_freq'))
        events = _validate_peaks(filtered, fs, events, required_peaks, peak_threshold_sd)
    
    return events


def _local_mni_detect(data, fs, baseline_window=10.0, threshold_percentile=99.0, min_freq=80.0, max_freq=None):
    """
    Local fallback for MNI-like detection:
    NOTE: baseline_window is accepted for API compatibility but NOT used; the threshold is a global
    percentile of the 20-ms RMS over the whole recording (not the MNI baseline-detection method).
    - Optional bandpass with lower cutoff at min_freq
    - Compute windowed RMS (20 ms, 50% overlap)
    - Compute global RMS threshold at given percentile
    - Merge contiguous supra-threshold windows into events
    Returns Nx2 array of [start_ms, end_ms]
    """
    x = np.asarray(data, dtype=np.float32)

    # Optional bandpass using provided max_freq or Nyquist
    nyq = 0.5 * float(fs)
    low = float(min_freq) / nyq if min_freq else 1e-6
    hi_val = (float(max_freq) / nyq) if (max_freq is not None) else 0.999999
    low = max(low, 1e-6)
    high = min(max(low + 1e-6, hi_val), 0.999999)
    if low < high and fs > 0:
        try:
            sos = butter(4, [low, high], btype='band', output='sos')
            x = sosfiltfilt(sos, x)
        except Exception:
            # ignore filter failures
            pass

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


def dl_detect_events(data, fs, model_path, threshold=0.5, batch_size=32, window_size=1.0, overlap=0.5, progress_callback=None, dump_probs=False, use_cwt=False, debug_cwt_dir=None, gap_threshold=0.05, **kwargs):
    """
    Run Deep Learning detection using local PyTorch/ONNX implementation.
    
    Args:
        use_cwt: If True, apply CWT scalogram preprocessing (for models trained with --use-cwt)
        debug_cwt_dir: Optional directory to save CWT scalogram images for debugging
        gap_threshold: Gap in seconds for merging nearby detections (default 0.05s = 50ms for ripples)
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

    eois = _convert_pyhfo_results_to_eois(detection_results, fs)
    if dump_probs:
        probs_arr = np.asarray(prob_values, dtype=float) if prob_values is not None else np.asarray([])
        return eois, probs_arr
    return eois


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
        import onnxruntime as ort
        sess = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
        inp = sess.get_inputs()[0].name
        run = lambda arr: sess.run(None, {inp: arr})[0]
    else:
        import torch
        torch.set_grad_enabled(False)
        _progress(f"[DL] Loading model {os.path.basename(str(model_path))}")
        mdl, model_type = load_dl_model(model_path, 'cpu')
        if model_type == 6:
            raise RuntimeError("model_type 6 (HFO_2D_CNN) needs CWT scalograms, not raw segments")
        run = lambda arr: mdl(torch.from_numpy(arr)).detach().cpu().numpy()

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
    """
    Vote on consensus events: count how many detectors detected each event.
    
    Args:
        all_events_list: List of 3 Nx2 arrays (Hilbert, STE, MNI events)
        voting_strategy: 'strict' (3/3), 'majority' (2/3), 'any' (1/3)
        overlap_threshold_ms: events within this distance are considered same event
    
    Returns:
        Nx2 array of consensus events
    """
    if not all_events_list or all(len(e) == 0 for e in all_events_list):
        return np.asarray([])
    
    # Flatten and collect all events with detector labels
    event_detectors = []  # List of (start, stop, detector_idx)
    for detector_idx, events in enumerate(all_events_list):
        if events is None or len(events) == 0:
            continue
        for start, stop in np.asarray(events, dtype=float):
            event_detectors.append((float(start), float(stop), detector_idx))
    
    if not event_detectors:
        return np.asarray([])
    
    # Sort by start time
    event_detectors.sort(key=lambda x: x[0])
    
    # Group events by overlap (against the LATEST stop in the group, not the last-added event's
    # stop: an event nested inside a longer one used to split the group)
    consensus_events = []
    current_group = [event_detectors[0]]
    group_stop = event_detectors[0][1]

    for i in range(1, len(event_detectors)):
        start, stop, det_idx = event_detectors[i]
        if start <= group_stop + overlap_threshold_ms:
            current_group.append((start, stop, det_idx))
            group_stop = max(group_stop, stop)
        else:
            consensus_events.append(current_group)
            current_group = [(start, stop, det_idx)]
            group_stop = stop
    
    # Process final group
    if current_group:
        consensus_events.append(current_group)
    
    # Vote: count unique detectors per group
    voted_events = []
    
    for group in consensus_events:
        # Get unique detectors and aggregate time bounds
        detectors_in_group = set(det_idx for _, _, det_idx in group)
        num_votes = len(detectors_in_group)
        
        # Check voting strategy
        pass_vote = False
        if voting_strategy == 'strict':
            pass_vote = (num_votes == 3)
        elif voting_strategy == 'majority':
            pass_vote = (num_votes >= 2)
        elif voting_strategy == 'any':
            pass_vote = (num_votes >= 1)
        
        if pass_vote:
            # Compute union of time bounds
            starts = [s for s, _, _ in group]
            stops = [st for _, st, _ in group]
            consensus_start = min(starts)
            consensus_stop = max(stops)
            voted_events.append([consensus_start, consensus_stop])
    
    if not voted_events:
        return np.asarray([])
    
    return np.asarray(voted_events, dtype=float)


def consensus_detect_events(data, fs, 
                           hilbert_params=None, ste_params=None, mni_params=None,
                           voting_strategy='majority', overlap_threshold_ms=25.0, **kwargs):
    """
    Run Hilbert, STE, and MNI detectors and return consensus events.
    
    Args:
        data: 1D signal array
        fs: sampling frequency (Hz)
        hilbert_params: dict of hilbert_detect_events kwargs
        ste_params: dict of ste_detect_events kwargs
        mni_params: dict of mni_detect_events kwargs
        voting_strategy: 'strict' (3/3), 'majority' (2/3), 'any' (1/3)
        overlap_threshold_ms: events within this distance are merged (default 25 ms)
    
    Returns:
        Nx2 array of [start_ms, stop_ms] consensus events
    """
    # Import locally to handle circular deps
    from .Score import hilbert_detect_events
    
    # Default parameters (conservative/balanced) - 4 peaks @ 5 SD
    if hilbert_params is None:
        hilbert_params = {
            'epoch': 300.0,
            'sd_num': 3.5,
            'min_duration': 10.0,
            'min_freq': 80.0,
            'max_freq': 500.0,
            'required_peak_number': 4,
            'required_peak_sd': 5.0,
            'boundary_fraction': 0.3
        }
    
    if ste_params is None:
        ste_params = {
            'threshold': 2.5,
            'window_size': 0.01,
            'overlap': 0.5,
            'min_freq': 80.0,
            'max_freq': 500.0,
            'required_peaks': 4,
            'peak_threshold_sd': 5.0
        }
    
    if mni_params is None:
        mni_params = {
            'baseline_window': 10.0,
            'threshold_percentile': 98.0,
            'min_freq': 80.0,
            'max_freq': 500.0,
            'required_peaks': 4,
            'peak_threshold_sd': 5.0
        }
    
    # Run all three detectors
    try:
        hilbert_eois = hilbert_detect_events(data, fs, **hilbert_params)
    except Exception as exc:
        # a failed detector casts no votes; say so (majority would silently need the other two)
        import warnings
        warnings.warn(f"consensus: hilbert detector failed and casts no votes: {exc!r}")
        hilbert_eois = np.asarray([])
    
    try:
        ste_eois = ste_detect_events(data, fs, **ste_params)
    except Exception as exc:
        # a failed detector casts no votes; say so (majority would silently need the other two)
        import warnings
        warnings.warn(f"consensus: ste detector failed and casts no votes: {exc!r}")
        ste_eois = np.asarray([])
    
    try:
        mni_eois = mni_detect_events(data, fs, **mni_params)
    except Exception as exc:
        # a failed detector casts no votes; say so (majority would silently need the other two)
        import warnings
        warnings.warn(f"consensus: mni detector failed and casts no votes: {exc!r}")
        mni_eois = np.asarray([])
    
    # Merge overlaps within each detector result
    if len(hilbert_eois) > 0:
        hilbert_eois = _merge_overlaps(hilbert_eois, overlap_threshold_ms)
    if len(ste_eois) > 0:
        ste_eois = _merge_overlaps(ste_eois, overlap_threshold_ms)
    if len(mni_eois) > 0:
        mni_eois = _merge_overlaps(mni_eois, overlap_threshold_ms)
    
    # Vote on consensus
    all_events = [hilbert_eois, ste_eois, mni_eois]
    consensus_eois = _vote_consensus(all_events, voting_strategy, overlap_threshold_ms)
    
    return consensus_eois