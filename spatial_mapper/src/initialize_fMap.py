# -*- coding: utf-8 -*-
"""
Created on Thu May 20 15:47:42 2021
@author: vajramsrujan
"""

import numpy as np

from math import floor, ceil
from matplotlib import cm
from scipy.signal import welch
from matplotlib import pyplot as plt
from core.data_loaders import grab_position_data, grab_lfp, chunk_signal
from core.processors.Tint_Matlab import get_active_eeg, remEEGShift, ReadEEG, bits2uV, speed2D
from core.processors.spectral_functions import *

# =========================================================================== #

def detect_arena_shape(pos_x, pos_y):
    """
    Detects if the arena is circular or rectangular based on trajectory bounds.
    Returns a string describing the shape.
    """
    # Ensure numpy arrays
    x = np.array(pos_x)
    y = np.array(pos_y)
    
    if len(x) < 100:
        return "Unknown (insufficient data)"
        
    # Calculate bounds
    min_x, max_x = np.min(x), np.max(x)
    min_y, max_y = np.min(y), np.max(y)
    
    width = max_x - min_x
    height = max_y - min_y
    
    if width == 0 or height == 0:
        return "Unknown (degenerate)"
        
    # Normalize coordinates to [-1, 1]
    # Center at 0
    norm_x = 2 * (x - min_x) / width - 1
    norm_y = 2 * (y - min_y) / height - 1
    
    # Calculate radius from center
    r = np.sqrt(norm_x**2 + norm_y**2)
    
    # Check 99th percentile of radius
    # For a circle, this should be close to 1.0
    # For a square/rectangle, this should be closer to sqrt(2) ≈ 1.41 (if corners are visited)
    r_99 = np.percentile(r, 99)
    
    # Aspect ratio
    aspect_ratio = width / height
    
    shape_type = ""
    if 0.85 < aspect_ratio < 1.15:
        if r_99 > 1.15:
            shape_type = "Square"
        else:
            shape_type = "Circle"
    else:
        if r_99 > 1.15:
            shape_type = "Rectangle"
        else:
            shape_type = "Ellipse"
            
    return f"{shape_type} (AR: {aspect_ratio:.2f}, R99: {r_99:.2f})"

def compute_polar_binned_analysis(pos_x, pos_y, pos_t, n_chunks, chunk_size, seg_t, seg_pows,
                                  frame_gate=None, seg_valid=None, segment_s=SPATIAL_SEGMENT_S):
    """
    Band power in polar bins (2 equal-area rings x 8 sectors = 16 bins), per chunk and overall.

    Power is position-resolved: each `segment_s` band-power segment (segment_band_powers) is
    attributed to the bin occupied at the segment centre, and a bin's value is the MEAN power of
    the segments recorded there. Bins without segments are NaN (never 0), so values are not
    weighted by how often a bin was visited. Only segments in which every position frame passes
    `frame_gate` (the speed filter) contribute, so speed-gated maps contain only gated LFP.

    pos_x/pos_y/pos_t must be ALL tracked positions (not speed-filtered): the arena centre and
    radius come from the full trajectory, so bin geometry is identical for every speed gate.

    Before 2026-12 a chunk's whole-chunk power was copied onto every bin visited during the chunk
    and 0 written elsewhere, and the speed gate filtered positions only.
    """
    x = np.asarray(pos_x, dtype=float).ravel()
    y = np.asarray(pos_y, dtype=float).ravel()
    t = np.asarray(pos_t, dtype=float).ravel()
    gate = np.ones(len(t), dtype=bool) if frame_gate is None else np.asarray(frame_gate, dtype=bool).ravel()
    bands = list(seg_pows.keys())
    if seg_valid is None:
        seg_valid = gate_segments(seg_t, segment_s, t, gate)

    # Note: y-axis flip (camera top/bottom inversion) is already applied upstream
    # by getpos() via arena_config(flip_y=True) in data_loaders.grab_position_data.
    # Do NOT flip y here — it would double-flip and revert the correction.

    # Centre (midpoint of the tracked range) and normalise to [-1, 1] using ALL positions
    min_x, max_x = np.min(x), np.max(x)
    min_y, max_y = np.min(y), np.max(y)
    width = (max_x - min_x) or 1
    height = (max_y - min_y) or 1

    n_rings, n_sectors = 2, 8
    equal_area_radius = 1.0 / np.sqrt(2.0)  # inner and outer ring have equal area
    r_bins = [0, equal_area_radius, np.inf]
    theta_edges = np.linspace(-np.pi, np.pi, n_sectors + 1)

    def _flat_bin(xs, ys):
        nx = 2 * (xs - min_x) / width - 1
        ny = 2 * (ys - min_y) / height - 1
        r_idx = np.clip(np.digitize(np.sqrt(nx**2 + ny**2), r_bins) - 1, 0, n_rings - 1)
        th_idx = np.clip(np.digitize(np.arctan2(ny, nx), theta_edges) - 1, 0, n_sectors - 1)
        return r_idx * n_sectors + th_idx

    # Occupancy of gated position frames
    frame_chunk = np.floor(t / float(chunk_size)).astype(int)
    keep = gate & (frame_chunk >= 0) & (frame_chunk < n_chunks)
    occ_ts = np.zeros((n_rings * n_sectors, n_chunks))
    np.add.at(occ_ts, (_flat_bin(x[keep], y[keep]), frame_chunk[keep]), 1)

    # Segment power, attributed to the bin at the segment centre
    sx, sy, ok = segment_positions(seg_t, t, x, y, max_gap=segment_s / 2.0)
    seg_bin = np.where(seg_valid & ok, _flat_bin(sx, sy), -1)
    seg_chunk = np.floor(np.asarray(seg_t) / float(chunk_size)).astype(int)
    per_chunk, overall, counts, _ = bin_segment_powers(seg_bin, seg_chunk, n_rings * n_sectors, n_chunks, seg_pows)

    return {
        'type': 'polar',
        'time_chunks': n_chunks,
        'chunk_size': chunk_size,
        'duration': float(t[-1]) if len(t) else float(n_chunks * chunk_size),
        'bands': bands,
        'segment_s': segment_s,
        'bin_power_timeseries': {b_: per_chunk[b_].reshape(n_rings, n_sectors, n_chunks) for b_ in bands},
        'bin_mean_power': {b_: overall[b_].reshape(n_rings, n_sectors) for b_ in bands},
        'bin_segment_count': counts.reshape(n_rings, n_sectors),
        'bin_occupancy': occ_ts.sum(axis=1).reshape(n_rings, n_sectors),
        'bin_occupancy_timeseries': occ_ts.reshape(n_rings, n_sectors, n_chunks),
        'bin_dominant_band': np.array(dominant_band_labels(per_chunk, bands, (n_rings, n_sectors)), dtype=object),
    }

def initialize_fMap(self, files: list, ppm: int, chunk_size: int, window_type: str, 
                    low_speed: float, high_speed: float, arena: str = "auto") -> tuple:
    
    '''
        Master function for data acquisition, validation, and frequency map compute. 
        
        Params:
            files (list):
                List of filepaths for eeg/egf and position file
            arena (str): 'auto' (detect from trajectory), 'circle' (polar 2x8 bins) or 'square' (4x4).
            ppm (int | None): None -> the .pos header's pixels_per_metre.
                Pixel per meter value
            chunk_size (int):
                Size of chunks in seconds
            window_type 9str):
                Type of window for welch method. Choose between 'hamming','hann','backmanharris','boxcar'
            low_speed (flaot): 
                Lower bound for speed filtering 
            high_speed (float):
                Higher bound for speed filtering

        Returns:
            Tuple: freq_maps, plot_data, chosen_times, scaling_factor_crossband, chunk_pows_perBand
            --------
            freq_maps (dict):
                Dictionary containing a list of maps per freq band
            plot_data (np.ndarray):
                Array of power spectrum densities and frequencies per chunk
            chosen_times (np.ndarray):
                Array of times which match closest to the array of position times equally partitioned 
                using chunk_size. 
            scaling_factor_crossband (dict):
                Dictionary containing the percentage contribution of each band to the total 
                signal power.
            chunk_pows_perBand (dict):
                Dictionary containing array of chunk powers per band
    '''

    # Validate correct files are chosen
    for file in files:
        extension = file.split(sep='.')[1]
        if 'pos' in extension:
            pos_file = file
        else:
            if 'eeg' in extension:
                fs = 250
            elif 'egf' in extension:
                fs = 1200
            electrophys_file = file
    
    print("  → Loading position data...")
    # Extract position data and filter with speed filter settings
    pos_x, pos_y, pos_t, arena_size =  grab_position_data(pos_file , ppm)
    
    # Remove last 1 second from position data to avoid end-of-recording artifacts
    if len(pos_t) > 0 and pos_t[-1] > 1.0:
        cutoff = pos_t[-1] - 1.0
        mask = pos_t <= cutoff
        pos_x = pos_x[mask]
        pos_y = pos_y[mask]
        pos_t = pos_t[mask]
    
    # Detect arena shape
    detected = detect_arena_shape(pos_x, pos_y)
    if arena in ("circle", "square"):
        # explicit choice: auto-detection flips around its R99 cutoff for the same box when coverage
        # is sparse (12 of 426 AD-LFP open-field recordings), mixing 4x4 and polar outputs
        # (the label must not contain another shape's name: callers test `"Circle" in arena_shape`)
        arena_shape = ("Circle" if arena == "circle" else "Square") + " (set by user)"
        print(f"  → Auto-detection would have said: {detected}")
    else:
        arena_shape = detected
    print(f"  → Arena Shape: {arena_shape}")
    if hasattr(self, 'signals') and hasattr(self.signals, 'text_progress'):
        self.signals.text_progress.emit(f"Arena Shape: {arena_shape}")
    
    pos_v = speed2D(pos_x, pos_y, pos_t)
    new_pos_x, new_pos_y, new_pos_t = speed_bins(low_speed, high_speed, pos_v, pos_x, pos_y, pos_t)
    # Speed gate per position frame (same rule as speed_bins); applied to the LFP below
    pos_v_flat = np.asarray(pos_v, dtype=float).ravel()
    frame_gate = (pos_v_flat >= low_speed) & (pos_v_flat <= high_speed)

    print("  → Chunking EEG data...")
    # Load the trace once; chunk it for the per-chunk spectra, and keep it whole for the
    # position-resolved / speed-gated segment powers.
    signal_data, fs = grab_lfp(electrophys_file, notch=60)
    chunks = chunk_signal(signal_data, fs, chunk_size=chunk_size, chunk_overlap=0, label=electrophys_file)
    
    # Pad chunks if position data extends beyond EEG data
    if len(new_pos_t) > 0 and len(chunks) > 0:
        expected_chunks = ceil(new_pos_t[-1] / chunk_size)
        if len(chunks) < expected_chunks:
            print(f"  → Padding EEG: {len(chunks)} chunks found, {expected_chunks} expected. Padding with zeros.")
            zero_chunk = np.zeros_like(chunks[0])
            for _ in range(expected_chunks - len(chunks)):
                chunks.append(zero_chunk)
        elif len(chunks) > expected_chunks:
            chunks = chunks[:expected_chunks]
    
    print("  → Computing scaling factors and powers...")
    # Grab scaling factors. We compute this outside the loop since we only need it once. 
    scaling_factor_perBand, scaling_factor_crossband, chunk_pows_perBand, plot_data = compute_scaling_and_tPowers(self, window_type, pos_x, pos_y, pos_t, chunks, fs)

    print("  → Computing position-resolved band power...")
    seg_t, seg_pows = segment_band_powers(signal_data, fs, FREQ_RANGES, segment_s=SPATIAL_SEGMENT_S)
    seg_valid = gate_segments(seg_t, SPATIAL_SEGMENT_S, pos_t, frame_gate)

    # When a speed range is requested, per-chunk band power comes only from LFP recorded while the
    # animal was inside it (mean of gated 1-s segments; NaN for a chunk with none). Without a
    # requested gate the whole-chunk Welch estimate is kept.
    if speed_gate_requested(low_speed, high_speed):
        print(f"  → Speed gate {low_speed}-{high_speed} cm/s applied to the LFP "
              f"({int(seg_valid.sum())}/{len(seg_valid)} segments pass)")
        chunk_pows_perBand = gated_chunk_powers(seg_t, seg_pows, seg_valid, len(chunks), chunk_size)
        totals = {k: float(np.nansum(np.asarray(v, dtype=float))) for k, v in chunk_pows_perBand.items()}
        grand = sum(totals.values())
        scaling_factor_crossband = {k: (v / grand if grand > 0 else np.nan) for k, v in totals.items()}

    print("  → Aligning time bins...")
    # Choose indices from time vector that most closely match the chunk size time steps
    num_chunks = len(chunks)
    spaced_t = np.arange(0, num_chunks + 1, dtype=float) * float(chunk_size)
    if spaced_t[-1] < float(new_pos_t[-1]):
        spaced_t[-1] = float(new_pos_t[-1])

    boundaries = np.searchsorted(new_pos_t, spaced_t, side='left')
    boundaries[-1] = len(new_pos_t)
    boundaries = np.clip(boundaries, 0, len(new_pos_t))
    boundaries = np.maximum.accumulate(boundaries)
    chosen_times = new_pos_t[boundaries[:-1]]  # One timestamp per chunk boundary start
    
    # Create a dictionary storing freq bands and corresponding freq ranges in Hz
    freq_ranges = {'Delta': np.array([1, 3]), 
                   'Theta': np.array([4, 12]),
                   'Beta': np.array([13, 20]),
                   'Low Gamma': np.array([35, 55]),
                   'High Gamma': np.array([65, 120]),
                   'Ripple': np.array([80, 250]), 
                   'Fast Ripple': np.array([250, 500])}
    
    # Progress indicator communicated to the main UI for progress bar
    progress_indicator = 0

    # Compute freq maps
    freq_maps = dict()
    for key, value in freq_ranges.items():
        print(f"  → Computing {key} frequency maps...")
        self.signals.text_progress.emit("Computing mapping for " + key )
        maps = compute_freq_map(self, key, pos_x, pos_y, pos_t, fs, chunks, chunk_size,
                                seg_t=seg_t, seg_pows=seg_pows, seg_valid=seg_valid,
                                extent=(np.min(pos_x), np.max(pos_x), np.min(pos_y), np.max(pos_y)))
        # Store maps using freq band name as keys
        freq_maps[key] = maps
        progress_indicator += 1
        self.signals.progress.emit(progress_indicator*20)
    
    print("  → Computing tracking chunks...")
    # Compute tracking chunks locally to include time chunks for accurate EOI mapping
    pos_x_chunks = []
    pos_y_chunks = []
    pos_t_chunks = []
    for i in range(len(chunks)):
        t_start = i * chunk_size
        t_end = (i + 1) * chunk_size
        mask = (new_pos_t >= t_start) & (new_pos_t < t_end)
        pos_x_chunks.append(new_pos_x[mask])
        pos_y_chunks.append(new_pos_y[mask])
        pos_t_chunks.append(new_pos_t[mask])

    # Compute binned analysis (multi-band, time-tracked)
    try:
        if "Circle" in arena_shape or "Ellipse" in arena_shape:
            self.signals.text_progress.emit("Computing polar binned analysis (16 bins)...")
            binned_data = compute_polar_binned_analysis(
                pos_x, pos_y, pos_t, len(chunks), chunk_size, seg_t, seg_pows,
                frame_gate=frame_gate, seg_valid=seg_valid)
        else:
            self.signals.text_progress.emit("Computing 4x4 binned analysis...")
            binned_data = compute_binned_freq_analysis(
                pos_x, pos_y, pos_t, len(chunks), chunk_size, seg_t, seg_pows,
                frame_gate=frame_gate, seg_valid=seg_valid)
        if binned_data is not None:
            binned_data['speed_gate'] = (float(low_speed), float(high_speed))
        self.signals.text_progress.emit("Binned analysis complete!")
    except Exception as e:
        binned_data = None
        self.signals.text_progress.emit(f"Binned analysis skipped: {str(e)}")

    self.signals.text_progress.emit("Data loaded!")
    
    return freq_maps, plot_data, chosen_times, scaling_factor_crossband, chunk_pows_perBand, (pos_x_chunks, pos_y_chunks, pos_t_chunks), binned_data, arena_shape
