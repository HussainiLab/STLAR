"""Single source of truth for STLAR detector defaults and brain-region presets.

The CLI (``hfoGUI/cli.py``), the GUI parameter windows (``hfoGUI/core/Score.py``) and the detector functions
(``hfoGUI/core/Detector.py``) all read their defaults from here, so a default can no longer differ between the
command line and the GUI.

Two peak criteria exist on purpose: ``HILBERT`` (envelope detector) and ``PEAK_VALIDATION`` (STE, MNI and DL
candidates; see the note at its definition).

Hilbert / peak-validation default = the Hussaini lab's scorer-tested setting: envelope > mean + 4 SD, at least
6 peaks of the rectified band-passed signal > mean + 3 SD, 10 ms minimum duration, 30% boundary, 300-s epochs.
The peak criterion matches Staba et al. (2002, J Neurophysiol 88:1743) (>= 6 peaks > 3 SD). The earlier
default (>= 4 peaks > 5 SD) was markedly stricter than both and made rates depend strongly on band background.

Events closer than ``MERGE_GAP_MS`` are merged, in the CLI and the GUI alike.
"""
import copy

import numpy as np

HILBERT = {
    'epoch_s': 300.0,
    'threshold_sd': 4.0,
    'min_duration_ms': 10.0,
    'required_peaks': 6,
    'required_peak_sd': 3.0,
    'boundary_percent': 30.0,
}

# Oscillation check applied to STE, MNI and DL candidates (band-filtered signal for STE/MNI). Deliberately
# stricter than the Hilbert peak criterion: STE and MNI use permissive primary thresholds (RMS z-score, a global
# 95-98th percentile), and with >= 6 peaks > 3 SD MNI accepts background 1/f fluctuations as fast ripples
# (tests/test_detector_accuracy.py). Defined once here so the CLI, GUI and Detector cannot drift apart.
PEAK_VALIDATION = {
    'required_peaks': 4,
    'peak_threshold_sd': 5.0,
}

MERGE_GAP_MS = 25.0

# STE (windowed RMS) primary threshold: the value `ste-batch` and `consensus-batch` have always used, so every batch
# output stays reproducible; the GUI STE window, the consensus dialog and region presets used 3.0 and 2.5 instead
# (fixed 2026-12). On one 15-min LEC open-field recording (100-160 / 250-500 Hz), STE 5.0 gave 8.1 / 24.4
# events/min, close to the laboratory Hilbert setting (~10 / ~23); STE 2.5-3.0 gave ~14 / ~60.
STE = {
    'threshold': 5.0,
    'window_size_s': 0.01,
    'overlap': 0.5,
}

# Published MNI detector (Zelmann et al. 2012 Clin Neurophysiol 123:106-116; 2010 EMBC), the default for
# `mni-batch`, the GUI MNI window and consensus since 2026-12. Values and their sources: docs/MNI_DETECTOR.md.
MNI = {
    'method': 'published',
    'band_transition_hz': 10.0,          # FIR fStop1 = fPass1 - 10, fStop2 = fPass2 + 10 (Z12 2.4.1)
    'stopband_attenuation_db': 60.0,     # Z12 2.4.1
    'baseline_segment_s': 0.125,         # Z12 2.4.2 / Table 1; RIPPLELAB default 125 ms
    'baseline_overlap': 0.5,             # Z12 2.4.2; RIPPLELAB shift 0.5
    'wavelet_entropy_threshold': 0.67,   # x WE_max (Z12 2.4.2 / Table 1; RIPPLELAB 0.67)
    'wavelet_step_hz': 5.0,              # scales: not in the papers; RIPPLELAB f1:5:f2
    'wavelet_cycles': 3.0,               # Gabor SD in cycles: not in the papers; RIPPLELAB s_StDevCycles = 3
    'min_baseline_s_per_min': 5.0,       # Z12 2.4.3 / Table 1; RIPPLELAB 5 s/min
    'baseline_epoch_s': 10.0,            # seconds of baseline per threshold epoch (Z12 2.4.3; RIPPLELAB 10 s)
    'baseline_percentile': 99.9,         # gamma-CDF percentile: Z12 Table 3 ROC-optimum (original Table 1 / RIPPLELAB: 99.9999)
    'rms_window_s': 0.010,               # Z12 Table 1 (10 ms); Z10 "short RMS window = 10ms"
    'chf_epoch_s': 60.0,                 # Z12 2.4.4 ("1 min"); RIPPLELAB CHF epoch 60 s
    'chf_percentile': 90.0,              # Z12 Table 3 ROC-optimum (original Table 1 / RIPPLELAB: 95)
    'chf_rms_window_s': 0.005,           # Z12 Table 1 (5 ms, continuous-HF block)
    'chf_smoothing_s': 0.010,            # Z12 Table 1 "window size long" 10 ms (interpretation, see docs)
    'chf_max_iterations': 1000,          # STLAR safety cap (not in the papers)
    'min_duration_s': 0.010,             # "more than 10 ms" (Z12 2.4.3-4; RIPPLELAB 10 ms)
    'merge_gap_s': 0.010,                # "less than 10 ms apart" (Z12 2.4.3; RIPPLELAB 10 ms)
}

# STLAR's RMS-percentile detector: what `mni-batch`/GUI MNI/consensus ran under the name "MNI" before 2026-12
# (one global percentile of 20-ms RMS + the PEAK_VALIDATION check; it never used its "baseline window" setting).
# Kept as `--mni-method percentile` so earlier outputs stay reproducible. On one 15-min LEC open-field recording
# (100-160 / 250-500 Hz) 95 gave 15.1 / 49.0 events/min (99: 14.3 / 26.1).
RMS_PERCENTILE = {
    'threshold_percentile': 95.0,
}

# Deep-learning detection (GUI "Deep Learning" window and `stlar dl-batch`). The peak check runs on the signal
# band-passed to `peak_band_hz` (as for STE/MNI), with the PEAK_VALIDATION criterion.
DL = {
    'threshold': 0.5,
    'batch_size': 32,
    'window_size_s': 0.1,
    'overlap': 0.5,
    'gap_threshold_s': 0.05,
    # Full-recording scan: merged positive runs shorter than this are dropped as noise ...
    'min_event_duration_s': 0.02,
    # ... and runs longer than this are reported as ONE 'DL burst' record each (is_burst=True), kept out of event
    # counts and rates by default. Before 2026-12 they were discarded silently.
    'max_event_duration_s': 2.0,
    'peak_validation': True,
    'peak_band_hz': (80.0, 500.0),
}

_DL_EXPORT = {
    'filter_by_duration': False,
    'annotate_band': True,
    'behavior_gating': True,
    'min_hfo_amplitude_uv': 0.0,  # optional QC filter; disabled by default
}

_COMMON = {
    'threshold_sd': HILBERT['threshold_sd'],
    'required_peaks': HILBERT['required_peaks'],
    'required_peak_sd': HILBERT['required_peak_sd'],
    'epoch_s': HILBERT['epoch_s'],
    'behavior_gating': True,
    'speed_threshold_min_cm_s': 0.0,
    'speed_threshold_max_cm_s': 5.0,
    'dl_export': _DL_EXPORT,
}

_DURATIONS = {'ripple_min_ms': 15, 'ripple_max_ms': 120, 'fast_min_ms': 10, 'fast_max_ms': 80}

_REGION_PRESETS = {
    # LEC ripple-band events: 100-160 Hz (event spectra peak ~120-130 Hz in LEC, below the CA1 ripple band).
    'LEC': {'bands': {'ripple': [100, 160], 'fast_ripple': [250, 500], 'gamma': [30, 80]}, 'durations': _DURATIONS,
            **_COMMON},
    'Hippocampus': {'bands': {'ripple': [100, 250], 'fast_ripple': [250, 500], 'gamma': [30, 80]},
                    'durations': _DURATIONS, **_COMMON},
    'MEC': {'bands': {'ripple': [80, 200], 'fast_ripple': [200, 500], 'gamma': [30, 80]}, 'durations': _DURATIONS,
            **_COMMON},
}


def region_presets():
    """Return a fresh deep copy of the region presets (callers may mutate it)."""
    return copy.deepcopy(_REGION_PRESETS)


def merge_events(events, gap_ms=MERGE_GAP_MS):
    """Merge events whose gap (next start - current end) is <= ``gap_ms``.

    ``events`` is array-like (N, 2) of [start_ms, stop_ms]; returns an (M, 2) float array sorted by start.
    """
    if events is None or len(events) == 0:
        return np.empty((0, 2))
    ev = np.asarray(events, dtype=float).reshape(-1, 2)
    ev = ev[np.argsort(ev[:, 0], kind='stable')]
    merged = [list(ev[0])]
    for s, e in ev[1:]:
        if s - merged[-1][1] <= gap_ms:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return np.asarray(merged, dtype=float)