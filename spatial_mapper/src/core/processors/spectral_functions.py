
import json
import os
import warnings
import cv2
import numpy as np
import mmap
import contextlib

from PyQt5.QtGui import QPixmap, QImage
from matplotlib import cm
from matplotlib import pyplot as plt
 
from scipy import signal
from scipy.integrate import trapezoid
from scipy.signal import welch
from .Tint_Matlab import bits2uV
from ..data_loaders import get_output_filename

# Batch colormap defaults (batch/CLI paths). GUI keeps its own set.
BATCH_CMAP_POWER = 'turbo'
BATCH_CMAP_PERCENT = 'turbo'
BATCH_CMAP_OCCUPANCY = 'turbo'
BATCH_CMAP_DOMINANT = 'tab10'
UNVISITED_COLOR = '#d9d9d9'          # Dominant Band maps: bins the animal did not visit

# =========================================================================== # 

def tot_power_in_fband(fft_xaxis: np.ndarray, fft_yaxis: np.ndarray, 
                       low_freq: float, high_freq: float) -> float: 
    
    '''
        Computes the total power within a specified frequency band of a signal

        Params:
            fft_axis (np.ndarray):
                fast fourier transform axis array of frequencies 
            fft_yaxis (np.ndarray):
                fast fourier transform amplitude array of signal
            low_freq, high_freq (float):
                Low and high end of frequency band respectively
        
        Returns:
            tot_power (np.float): Value of total power in specific band
    '''

    # A partial band is not the declared band; report unavailable, not zero.
    if len(fft_xaxis) == 0 or high_freq > fft_xaxis[-1] or low_freq < fft_xaxis[0]:
        return np.nan
    # Grab indices of values between freq band of interest in the fft
    indices = np.where(  ((fft_xaxis >= low_freq) & (fft_xaxis <= high_freq)) )[0]
    if len(indices) < 2:
        return np.nan
    fft_xaxis_band = fft_xaxis[indices]
    fft_yaxis_band = fft_yaxis[indices]
    
    # Computes the total power in band via integration (trapezoidal rule)
    tot_power = trapezoid(fft_yaxis_band, x=fft_xaxis_band)
    
    return tot_power

# =========================================================================== # 

def tPowers_Fband_chunked(chunks: np.ndarray, fs: int, window: str, 
                          freq_low: float, freq_high: float) -> tuple:
    
    '''
        Computes the total power per chunk of a chunked signal within
        a specific frequency band

        Params: 
            chunks (np.ndarray): 
                List of numpy arrays representing the chunked signal
            fs (int): 
                Sampling frequency
            window (str): 
                Window type for pwelch (eg. hann, blackmann...)
            freq_low , freq_high (float): 
                Lower and upper bounds of specified frequency band of interest respectively
        
        Returns: 
            tuple: tot_chunk_pows, plot_data
            --------
            tot_chunk_pows (np.ndarray): 
                array of total powers per chunk for specific freq band
            plot_data (np.ndarray):
                array of power spectrum densities and frequencies per chunk
    '''
    
    # Instantiate empty arrays in preparation for plotting and 
    # consolidating total chunk powers
    plot_data = np.empty((len(chunks), 1), dtype=tuple)
    tot_chunk_pows = np.empty((len(chunks), 1), dtype=tuple)
    for i, data_chunk in enumerate(chunks): 
            # Compute the spectral density per chunk using welch method
            # Compute no. samples per segment for welch fft
            overlap = 0.5
            nPerSeg = len(data_chunk)
            nOverlap = np.round(overlap * nPerSeg)
            freq, psd = welch(data_chunk, fs=fs, window=window, 
                    nperseg=nPerSeg, noverlap=nOverlap, detrend="constant", 
                    return_onesided=True, scaling="density")
            
            # Compute average power within specified spectrum band per chunk
            plot_data[i][0] = (freq, psd) 
            tot_chunk_pows[i] = tot_power_in_fband(freq, psd, freq_low, freq_high)
            
    return tot_chunk_pows, plot_data
    
# =========================================================================== #

def compute_tracking_chunks(pos_x, pos_y, pos_t, chunk_size, n_chunks=None):
    
    '''
        Chunks the position data into 'n' second intervals based on chunk size.
        Used for plotting subject tracking

        Params:
            pos_x, pos_y, pos_t (np.ndarray) :
                x,y position data coordinates and timestamp arrays respectively
            chunk_size (int):
                Length of each chunk of position data in seconds
            n_chunks (int, optional):
                Expected number of chunks (aligns with EEG chunks to prevent off-by-one loss)

        Returns:
            Tuple: pos_x_chunks, pos_y_chunks
            --------
            pos_x_chunks (list):
                List of x coordinate data in the following format:
                    [ [x coordinates between 0s and n seconds], [x coordinates between 0 seconds and 2n seconds...] ...etc]
            pos_y_chunks (list):
                List of y coordinate data in the following format:
                    [ [y coordinates between 0s and n seconds], [y coordinates between 0 seconds and 2n seconds...] ...etc]
    '''

    # Align number of chunks to the EEG chunk count when available
    if n_chunks is None:
        n_chunks = int(np.ceil(float(pos_t[-1]) / float(chunk_size)))
    n_chunks = max(int(n_chunks), 1)

    # Build chunk boundaries in time, then convert to indices while ensuring full coverage
    spaced_t = np.arange(0, n_chunks + 1, dtype=float) * float(chunk_size)
    if spaced_t[-1] < float(pos_t[-1]):
        spaced_t[-1] = float(pos_t[-1])

    boundaries = np.searchsorted(pos_t, spaced_t, side='left')
    boundaries[-1] = len(pos_t)
    boundaries = np.clip(boundaries, 0, len(pos_t))
    boundaries = np.maximum.accumulate(boundaries)

    pos_x_chunks = []
    pos_y_chunks = []

    # Iterate through each 'time chunk', and append the tracking data per chunk (cumulative slices)
    for i in range(1, len(boundaries)):
        pos_x_chunks.append(pos_x[:boundaries[i]])
        pos_y_chunks.append(pos_y[:boundaries[i]])

    return pos_x_chunks, pos_y_chunks

# =========================================================================== #

def compute_freq_map_arrays(freq_range, pos_x, pos_y, pos_t, n_chunks, chunk_size, seg_t, seg_pows,
                            seg_valid=None, segment_s=1.0, map_res=100, extent=None, raw=False):
    """
    Per-chunk spatial maps of band power as float arrays (map_res x map_res, rotated for display,
    smoothed as sum/occupancy like a firing-rate map, scaled 0-1 by the maximum over ALL chunks so brightness is comparable across chunks).

    Each position frame takes the power of the 1-s segment (segment_band_powers) at that moment;
    a pixel's value is the MEAN power of the frames recorded there; only segments passing the speed
    gate (seg_valid) contribute. Before 2026-12 every frame in a chunk got the WHOLE-chunk power
    (looked up via linspace(0, T, n_chunks), which could also pick the next chunk), so a map was the
    animal's path painted in one value.

    extent: (min_x, max_x, min_y, max_y) of the map; default the range of pos_x/pos_y. Pass the full
    trajectory's range so speed-gated maps keep the same geometry.

    raw: return the mean power itself (uV^2), NaN where the animal was not recorded, instead of 0-1.
    """
    x = np.asarray(pos_x, dtype=float).ravel(); y = np.asarray(pos_y, dtype=float).ravel()
    t = np.asarray(pos_t, dtype=float).ravel()
    seg_t = np.asarray(seg_t, dtype=float); pw = np.asarray(seg_pows[freq_range], dtype=float)
    valid = np.ones(len(seg_t), bool) if seg_valid is None else np.asarray(seg_valid, bool)
    min_x, max_x, min_y, max_y = extent if extent is not None else (x.min(), x.max(), y.min(), y.max())

    kernlen = int(map_res * 0.2)
    kernel = gkern(kernlen, int(kernlen * 0.2))

    def _grid(v, lo, hi):
        span = (hi - lo) or 1.0
        return np.clip(np.rint((v - lo) / span * (map_res - 1)), 0, map_res - 1).astype(int)

    rows, cols = _grid(x, min_x, max_x), _grid(y, min_y, max_y)
    # power of the segment nearest each frame (if it is within the segment and passes the gate)
    k = np.clip(np.searchsorted(seg_t, t), 1, max(len(seg_t) - 1, 1)) if len(seg_t) > 1 else np.zeros(len(t), int)
    if len(seg_t) > 1:
        k = np.where(np.abs(seg_t[k - 1] - t) <= np.abs(seg_t[k] - t), k - 1, k)
    ok = (len(seg_t) > 0) & (np.abs(seg_t[k] - t) <= segment_s / 2.0) & valid[k] if len(seg_t) else np.zeros(len(t), bool)
    frame_power = np.where(ok, pw[k] if len(seg_t) else 0.0, 0.0)
    chunk_of = np.floor(t / float(chunk_size)).astype(int)

    maps, vmax = [], 0.0
    for i in range(n_chunks):
        m = ok & (chunk_of == i)
        tot = np.zeros((map_res, map_res)); cnt = np.zeros((map_res, map_res))
        np.add.at(tot, (rows[m], cols[m]), frame_power[m])
        np.add.at(cnt, (rows[m], cols[m]), 1)
        # smooth numerator and occupancy separately, then divide (as for firing-rate maps), so that
        # unvisited zero pixels do not dilute isolated visited ones
        tot_s = cv2.filter2D(tot, -1, kernel); cnt_s = cv2.filter2D(cnt, -1, kernel)
        visited = cnt_s > 1e-3 * max(cnt_s.max(), 1e-12)
        if raw:
            maps.append(np.rot90(np.divide(tot_s, cnt_s, out=np.full_like(tot_s, np.nan), where=visited)))
            continue
        fmap = np.divide(tot_s, cnt_s, out=np.zeros_like(tot_s), where=visited)
        sm = np.rot90(fmap)
        vmax = max(vmax, float(sm.max()))
        maps.append(sm)
    if raw:
        return maps
    return [mp / vmax if vmax > 0 else mp for mp in maps]


def full_duration_map(freq_range, pos_x, pos_y, pos_t, seg_t, seg_pows, seg_valid, extent, round_arena=False):
    """Band power map of the whole recording: every pixel is the mean power of all frames recorded there.

    'red' is the power drawn in the darkest red, the 95th percentile of the map: the colours run from 0 to it, so that
    one hot spot does not turn the rest blue. (The GUI used to average the COLOURS of the chunk maps, in which places
    not visited were blue: the fewer chunks a place was visited in, the bluer it became, whatever its power.)
    """
    power = compute_freq_map_arrays(freq_range, pos_x, pos_y, pos_t, 1, np.inf, seg_t, seg_pows, seg_valid=seg_valid,
                                    extent=extent, raw=True)[0]
    if round_arena:
        power = np.where(round_mask(*power.shape) > 0, power, np.nan)
    known = power[np.isfinite(power)]
    return dict(power=power, red=float(np.percentile(known, 95)) if len(known) else np.nan, extent=extent,
                round_arena=round_arena)


def round_map_extent(extent, pos_x, pos_y):
    """Extent of a round map that holds the whole path. The circle drawn through the ends of the trajectory range
    leaves out positions near the diagonals (often several percent of the frames), so it is widened to hold 99.9 %."""
    x, y = np.asarray(pos_x, dtype=float).ravel(), np.asarray(pos_y, dtype=float).ravel()
    min_x, max_x, min_y, max_y = extent
    cx, cy, half_x, half_y = (min_x + max_x) / 2, (min_y + max_y) / 2, (max_x - min_x) / 2, (max_y - min_y) / 2
    if not (len(x) and half_x > 0 and half_y > 0):
        return extent
    scale = max(1.0, float(np.percentile(np.hypot((x - cx) / half_x, (y - cy) / half_y), 99.9)))
    return cx - scale * half_x, cx + scale * half_x, cy - scale * half_y, cy + scale * half_y


def round_mask(height, width):
    """Opacity (0-255) of a height x width map of a round arena: the inscribed ellipse, with a soft edge."""
    rows, cols = np.mgrid[:height, :width]
    r = np.hypot((cols + .5) / width * 2 - 1, (rows + .5) / height * 2 - 1)
    return np.uint8(np.clip((1 - r) * min(height, width) / 2 + .5, 0, 1) * 255)


def map_pixmap(arr, extent, round_arena=False):
    """QPixmap of a map scaled 0-1 (above 1: darkest red), in the proportions of the extent; NaN is grey."""
    min_x, max_x, min_y, max_y = extent
    map_res = arr.shape[0]
    width, height = abs(max_x - min_x), abs(max_y - min_y)
    ratio = (width / height) if (width and height) else 1.0
    x_resize = int(np.ceil(map_res * ratio)) if ratio > 1 else map_res
    y_resize = int(np.ceil(map_res / ratio)) if ratio < 1 else map_res
    unknown = np.isnan(arr)
    img = cv2.resize(np.where(unknown, 0, arr), dsize=(x_resize, y_resize), interpolation=cv2.INTER_CUBIC)
    rgba = np.uint8(cm.jet(img) * 255)
    if unknown.any():
        grey = cv2.resize(np.uint8(unknown), dsize=(x_resize, y_resize), interpolation=cv2.INTER_NEAREST) > 0
        rgba[grey, :3] = [int(UNVISITED_COLOR[i:i + 2], 16) for i in (1, 3, 5)]
    h, w, _ = rgba.shape
    if round_arena:
        rgba[..., 3] = round_mask(h, w)
    return QPixmap.fromImage(QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888).copy())


def compute_freq_map(self, freq_range: str, pos_x: np.ndarray, pos_y: np.ndarray, pos_t: np.ndarray,
                     fs: int, chunks: list, chunk_size: int, **kwargs) -> list:
    """
    Per-chunk frequency maps of one band as QPixmaps (see compute_freq_map_arrays).

    Kwargs: seg_t, seg_pows (segment_band_powers output; required), seg_valid (speed gate per
    segment), extent (map range; default the range of pos_x/pos_y), round_arena (True: the map is transparent
    outside the circle / ellipse that fills the extent).
    """
    seg_t, seg_pows = kwargs.get('seg_t'), kwargs.get('seg_pows')
    if seg_t is None or seg_pows is None:
        raise ValueError("compute_freq_map needs seg_t and seg_pows (segment_band_powers output)")
    map_res = 100
    arrays = compute_freq_map_arrays(freq_range, pos_x, pos_y, pos_t, len(chunks), chunk_size, seg_t, seg_pows,
                                     seg_valid=kwargs.get('seg_valid'), map_res=map_res,
                                     extent=kwargs.get('extent'))
    extent = kwargs.get('extent') or (np.min(pos_x), np.max(pos_x), np.min(pos_y), np.max(pos_y))
    return [map_pixmap(arr, extent, kwargs.get('round_arena')) for arr in arrays]
    
# =========================================================================== #

def import_warning(electrophys_file, chunk_powers):
    """Warning if the recording was imported (hfoGUI/core/importer.py) from one without content in some of its bands,
    else ''. Those bands hold only what the filter let through, but their power looks like any other."""
    try:
        with open(os.path.splitext(str(electrophys_file))[0] + '_import.json', encoding='utf-8') as f:
            limit = float(json.load(f)['max_frequency_hz'])
    except (OSError, ValueError, KeyError, TypeError):
        return ''                                             # not an imported recording
    bands = [band for band, (low, high) in FREQ_RANGES.items() if high > limit and band in chunk_powers
             and np.isfinite(np.asarray(chunk_powers[band], dtype=float)).any()]
    if not bands:
        return ''
    return (f"Imported from a recording without content above {limit:g} Hz. "
            f"Do not use the power shown for: {', '.join(bands)}.")


def finite_band_percentages(powers):
    """Percent of the sum of finite band estimates, not broadband power.

    Overlapping bands are counted separately; a changing set of available bands
    changes the denominator. Undefined/zero denominators and missing bands are NaN.
    """
    values = np.asarray(powers, dtype=float)
    valid = np.isfinite(values)
    total = np.where(valid, values, 0.0).sum(axis=0)
    return np.divide(values * 100.0, total, out=np.full_like(values, np.nan),
                     where=valid & (total > 0))


def compute_scaling_and_tPowers(self, window: str, pos_x: np.ndarray, pos_y: np.ndarray, 
                                pos_t: np.ndarray, chunks: list, fs: int) -> tuple:
    
    '''
        Compute 2 sets of scaling factors. The first set helps normalize maps belonging to the same band. 
        The second helps compute what percentage each bands total power contributes to the entire signal. 

        Params:
            window (str):
                Type of window for fourier transform. Choose between 'hamming','hann','backmanharris','boxcar'
            pos_x, pos_y, pos_t (np.ndarray): 
                x,y coordinates, and timestamp arrays respectively
            chunks (list):
                List of chunked signals, each 'n' seconds long
            fs (int):
                Sampling frequency for Welch method. 

        Return:
            Tuple: scaling_factor_perBand, scaling_factor_crossband, chunk_pows_perBand, plot_data
            --------
            scaling_factor_perBand (dict):
                Dictionary containing the total power of each band, indexed using band name.
            scaling_factor_crossband (dict):
                Dictionary containing the percentage contribution of each band to the total 
                signal power.
            chunk_pows_perBand (dict):
                Dictionary containing array of chunk powers per band
            plot_data (np.ndarray):
                Array of power spectrum densities and frequencies per chunk
    '''

    # Smooth via kernel convolution (keep consistent with map resolution of 200px)
    kernlen = int(200 * 0.2)
    std = int(kernlen * 0.2)
    kernel = gkern(kernlen, std)
    
    # Create dictionary defining frequency bands and corresponding ranges in Hz
    freq_ranges = {'Delta': np.array([1, 3]), 
                   'Theta': np.array([4, 12]),
                   'Beta': np.array([13, 20]),
                   'Low Gamma': np.array([35, 55]),
                   'High Gamma': np.array([65, 120]),
                   'Ripple': np.array([80, 250]),
                   'Fast Ripple': np.array([250, 500])} #Abid
    
    # Dict to store total power per band
    scaling_factor_perBand = dict()
    # Vector that will help associate each chunk with the current time in pos_t
    time_vec = np.linspace(0,pos_t[-1], len(chunks))
    
    # Will store the total chunk powers per freq band
    chunk_pows_perBand = dict()
    
    ########### Compute the spectral density per chunk ###########
    
    # Grab chunks
    # Calculate a scaling factor by adding up all the power PER band. This will help us 
    # normalize the eeg graphs per band. 
    for key, value in freq_ranges.items():
        self.signals.text_progress.emit("Computing " + key + " scaling")
        # Compute chunk powers for each band
        chunk_pows, plot_data = tPowers_Fband_chunked(chunks, fs, window, value[0], value[1])
        supported = [(float(chunk_pows[i, 0]), len(chunk))
                     for i, chunk in enumerate(chunks) if np.isfinite(float(chunk_pows[i, 0]))]
        total_powInBand = sum(power * length for power, length in supported) if supported else np.nan
        
        chunk_pows_perBand[key] = chunk_pows
        scaling_factor_perBand[key] = total_powInBand
        
        print(key + ' scaling is done')
    self.signals.text_progress.emit("Scaling complete!")    

    # Fractions of available band estimates, not broadband (bands overlap).
    fractions = finite_band_percentages(list(scaling_factor_perBand.values())) / 100.0
    scaling_factor_crossband = dict(zip(scaling_factor_perBand, fractions))
    
    return scaling_factor_perBand, scaling_factor_crossband, chunk_pows_perBand, plot_data

# =========================================================================== #

def speed_bins(lower_speed: float, higher_speed: float, pos_v: np.ndarray, 
               pos_x: np.ndarray, pos_y: np.ndarray, pos_t: np.ndarray) -> tuple: 
    
    '''
        Selectively filters position values of subject travelling between
        specific speed limits. 
        
        Params: 
            lower_speed (float): 
                Lower speed bound (cm/s) 
            higher_speed (float): 
                Higher speed bound (cm/s) 
            pos_v (np.ndarray): 
                Array holding speed values of subject for entire experiment
            pos_x, pos_y, pos_t (np.ndarray): X, Y coordinates and timestamp array of subject respectively
            
            Returns: 
                Tuple: new_pos_x, new_pos_y, new_pos_t  
                --------
                New x,y coordinates and time array 
    '''
        
    chosen_indices = np.where((pos_v >= lower_speed) & (pos_v <= higher_speed))
    new_pos_x = pos_x[chosen_indices].flatten()
    new_pos_y = pos_y[chosen_indices].flatten()
    new_pos_t = pos_t[chosen_indices].flatten()
            
    return new_pos_x, new_pos_y, new_pos_t  

# =========================================================================== #
# Position-resolved and speed-gated band power (2026-12)
#
# A chunk's Welch power describes the whole chunk. Copying it onto every spatial bin visited
# during the chunk gives every visited bin the same value, so binned maps carried no within-chunk
# spatial information, and averaging them over chunks (unvisited bins held 0) measured visit
# frequency. Likewise the speed gate used to filter only the POSITION samples, so "rest" and
# "active" runs analysed identical LFP. The helpers below estimate band power in short segments,
# so power can be attributed to where (and at what speed) the animal was when it was recorded.
# =========================================================================== #

SPATIAL_SEGMENT_S = 1.0            # segment length (s) for position-resolved / gated band power
DEFAULT_SPEED_RANGE = (0.0, 100.0)  # CLI and GUI default speed filter (cm/s)

FREQ_RANGES = {'Delta': np.array([1, 3]),
               'Theta': np.array([4, 12]),
               'Beta': np.array([13, 20]),
               'Low Gamma': np.array([35, 55]),
               'High Gamma': np.array([65, 120]),
               'Ripple': np.array([80, 250]),
               'Fast Ripple': np.array([250, 500])}


def speed_gate_requested(low_speed: float, high_speed: float) -> bool:
    '''True when the user asked for a speed range narrower than the default 0-100 cm/s.'''
    return float(low_speed) > DEFAULT_SPEED_RANGE[0] or float(high_speed) < DEFAULT_SPEED_RANGE[1]


def segment_band_powers(signal_data, fs, freq_ranges=None, segment_s=SPATIAL_SEGMENT_S, window='hann'):

    '''
        Band power in consecutive, half-overlapping segments of `segment_s` seconds.

        Each segment's PSD is a windowed periodogram (scipy.signal.spectrogram, density scaling,
        constant detrend) integrated over each band with the trapezoid rule, exactly as
        tot_power_in_fband does for a whole chunk. A segment value therefore estimates the same
        quantity (band-limited power) as the chunk value, over `segment_s` instead of a chunk.

        Returns:
            Tuple: seg_t, seg_pows
            seg_t (np.ndarray): segment centre times in seconds from the start of the signal
            seg_pows (dict): {band: np.ndarray of per-segment band power}
    '''

    freq_ranges = FREQ_RANGES if freq_ranges is None else freq_ranges
    x = np.asarray(signal_data, dtype=float).ravel()
    nper = int(round(segment_s * fs))
    if nper < 4 or len(x) < nper:
        return np.zeros(0), {band: np.zeros(0) for band in freq_ranges}
    freq, seg_t, sxx = signal.spectrogram(x, fs=fs, window=window, nperseg=nper,
                                          noverlap=nper - nper // 2, detrend='constant',
                                          scaling='density', mode='psd')
    seg_pows = {}
    for band, (low, high) in freq_ranges.items():
        idx = (freq >= low) & (freq <= high)
        seg_pows[band] = (trapezoid(sxx[idx], x=freq[idx], axis=0)
                          if low >= freq[0] and high <= fs / 2 and idx.sum() >= 2
                          else np.full(len(seg_t), np.nan))
    return seg_t, seg_pows


def gate_segments(seg_t, segment_s, pos_t, frame_gate):

    '''
        Speed gate for segments: all surviving frames must pass, and frame count must be at
        least 90% of the count expected from the median positive tracking interval. This
        heuristic cannot establish nominal cadence when the whole recording is sparse.
        NaNs or gaps removed by the upstream loader cannot otherwise be reconstructed.
    '''

    pos_t = np.asarray(pos_t, dtype=float).ravel()
    gate = np.asarray(frame_gate, dtype=bool).ravel()
    seg_t = np.asarray(seg_t, dtype=float).ravel()
    lo = np.searchsorted(pos_t, seg_t - segment_s / 2.0, side='left')
    hi = np.searchsorted(pos_t, seg_t + segment_s / 2.0, side='left')
    cum = np.concatenate([[0], np.cumsum(gate)])
    n_frames = hi - lo
    # Infer nominal cadence from the median positive interval; require 90% of
    # expected frames, otherwise sparse surviving frames falsely certify a gap.
    # This is a coverage heuristic, not proof of continuous valid tracking.
    dt = np.diff(pos_t)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if len(dt) == 0:
        return np.zeros(len(seg_t), dtype=bool)
    expected = segment_s / np.median(dt)
    return (n_frames >= 0.9 * expected) & ((cum[hi] - cum[lo]) == n_frames)


def segment_positions(seg_t, pos_t, pos_x, pos_y, max_gap):

    '''
        Position of the animal at each segment centre (nearest frame). `ok` is False where the
        nearest frame is more than `max_gap` seconds away (tracking gap).
    '''

    pos_t = np.asarray(pos_t, dtype=float).ravel()
    seg_t = np.asarray(seg_t, dtype=float).ravel()
    if len(pos_t) == 0 or len(seg_t) == 0:
        return np.zeros(len(seg_t)), np.zeros(len(seg_t)), np.zeros(len(seg_t), dtype=bool)
    i = np.clip(np.searchsorted(pos_t, seg_t), 1, max(len(pos_t) - 1, 1))
    if len(pos_t) == 1:
        i = np.zeros(len(seg_t), dtype=int)
    else:
        i = np.where(np.abs(pos_t[i - 1] - seg_t) <= np.abs(pos_t[i] - seg_t), i - 1, i)
    ok = np.abs(pos_t[i] - seg_t) <= max_gap
    return np.asarray(pos_x).ravel()[i], np.asarray(pos_y).ravel()[i], ok


def gated_chunk_powers(seg_t, seg_pows, seg_valid, n_chunks, chunk_size):

    '''
        Per-chunk band power from speed-gated segments only: mean over the valid segments whose
        centre lies in the chunk; NaN for a chunk with no valid segment. Same (n_chunks, 1)
        layout as tPowers_Fband_chunked.
    '''

    seg_t = np.asarray(seg_t, dtype=float)
    chunk_idx = np.floor(seg_t / float(chunk_size)).astype(int)
    out = {}
    for band, pows in seg_pows.items():
        arr = np.empty((n_chunks, 1), dtype=object)
        for i in range(n_chunks):
            m = seg_valid & (chunk_idx == i)
            arr[i, 0] = float(np.mean(pows[m])) if m.any() else np.nan
        out[band] = arr
    return out


def bin_segment_powers(seg_bin, seg_chunk, n_bins, n_chunks, seg_pows):

    '''
        Average segment band powers per spatial bin, per chunk and overall.

        seg_bin: flat bin index per segment (-1 = excluded); seg_chunk: chunk index per segment.
        Returns (per_chunk {band: (n_bins, n_chunks)}, overall {band: (n_bins,)}, counts (n_bins,),
        counts_per_chunk (n_bins, n_chunks)). Bins without segments are NaN, never 0.
    '''

    use = (seg_bin >= 0) & (seg_chunk >= 0) & (seg_chunk < n_chunks)
    b, c = seg_bin[use], seg_chunk[use]
    counts_pc = np.zeros((n_bins, n_chunks))
    np.add.at(counts_pc, (b, c), 1)
    counts = counts_pc.sum(axis=1)
    per_chunk, overall = {}, {}
    for band, pows in seg_pows.items():
        sums_pc = np.zeros((n_bins, n_chunks))
        np.add.at(sums_pc, (b, c), np.asarray(pows)[use])
        with np.errstate(divide='ignore', invalid='ignore'):
            per_chunk[band] = np.where(counts_pc > 0, sums_pc / counts_pc, np.nan)
            overall[band] = np.where(counts > 0, sums_pc.sum(axis=1) / counts, np.nan)
    return per_chunk, overall, counts, counts_pc


def dominant_band_labels(per_chunk_power, bands, shape):

    '''Label of the highest-power band per bin per chunk; "None" where no band has data.'''

    n_chunks = per_chunk_power[bands[0]].shape[-1]
    stacked = np.stack([per_chunk_power[b] for b in bands])          # (n_bands, n_bins, n_chunks)
    labels = []
    for i in range(n_chunks):
        lab = np.empty(shape, dtype=object)
        flat = lab.reshape(-1)
        col = stacked[:, :, i]
        for j in range(col.shape[1]):
            v = col[:, j]
            flat[j] = bands[int(np.nanargmax(v))] if np.isfinite(v).any() and np.nanmax(v) > 0 else "None"
        labels.append(lab)
    return labels

# =========================================================================== #  

# Credit:
# https://stackoverflow.com/questions/29731726/how-to-calculate-a-gaussian-kernel-matrix-efficiently-in-numpy

def gkern(kernlen, std):
    
    '''
        Returns a 2D Gaussian kernel array
    '''

    gkern1d = signal.windows.gaussian(kernlen, std=std).reshape(kernlen, 1)
    gkern2d = np.outer(gkern1d, gkern1d)
    return gkern2d

# =========================================================================== #

# Credit:
# https://stackoverflow.com/questions/44526121/finding-closest-values-in-two-numpy-arrays

def finder(a, b):

    '''
         Finds the common indices between two arrays
    '''
    dup = np.searchsorted(a, b)
    uni = np.unique(dup)
    uni = uni[uni < a.shape[0]]
    ret_b = np.zeros(uni.shape[0])
    for idx, val in enumerate(uni):
        bw = np.argmin(np.abs(a[val]-b[dup == val]))
        tt = dup == val
        ret_b[idx] = np.where(tt == True)[0][bw]
    
    common_indices = np.column_stack((uni, ret_b))
    return common_indices[:,0].astype(int)

# =========================================================================== #

def compute_binned_freq_analysis(pos_x: np.ndarray, pos_y: np.ndarray, pos_t: np.ndarray,
                                 n_chunks: int, chunk_size: float, seg_t: np.ndarray, seg_pows: dict,
                                 frame_gate: np.ndarray = None, seg_valid: np.ndarray = None,
                                 segment_s: float = SPATIAL_SEGMENT_S, geometry=None) -> dict:

    '''
        Band power in 4x4 spatial bins (rectangular arenas), per time chunk and overall.

        Power is position-resolved: each `segment_s` band-power segment (segment_band_powers) is
        attributed to the bin the animal occupied at the segment centre, and a bin's value is the
        MEAN power of the segments recorded there. Bins without segments are NaN (not 0), so
        averages are not weighted by visit frequency. Only segments that pass the speed gate
        (every position frame inside the segment passes `frame_gate`) are used.

        Params:
            pos_x, pos_y, pos_t (np.ndarray):
                ALL tracked positions/times (not speed-filtered). Bin edges come from the full
                trajectory, so bin geometry does not change with the speed gate.
            n_chunks (int), chunk_size (float):
                Number and length (s) of the time chunks.
            seg_t, seg_pows:
                Output of segment_band_powers.
            frame_gate (np.ndarray[bool], optional):
                Speed gate per position frame (default: all frames pass).
            seg_valid (np.ndarray[bool], optional):
                Precomputed segment gate (default: gate_segments(seg_t, segment_s, pos_t, frame_gate)).
            geometry (arena_geometry.ArenaGeometry, optional):
                User-defined arena (size in cm, centre). Bin edges are then fixed to the physical
                arena instead of the trajectory range; positions beyond the edge by more than its
                tolerance are excluded and counted ('arena_out_of_bounds'). None = trajectory range
                (default, unchanged).

        Returns:
            dict with keys
                'bin_power_timeseries': {band: 4x4xn_chunks mean power, NaN where no data},
                'bin_mean_power': {band: 4x4 mean power over the whole recording},
                'bin_segment_count': 4x4 number of segments contributing,
                'bin_occupancy': 4x4 seconds of gated position frames,
                'bin_occupancy_timeseries': 4x4xn_chunks gated frame counts,
                'bin_dominant_band': list (per chunk) of 4x4 band labels,
                'bin_statistics': {band: {'mean','max','min','std'}} across chunks,
                plus 'x_bin_edges', 'y_bin_edges', 'time_chunks', 'chunk_size', 'duration',
                'bands', 'segment_s'.
    '''

    x = np.asarray(pos_x, dtype=float).ravel()
    y = np.asarray(pos_y, dtype=float).ravel()
    t = np.asarray(pos_t, dtype=float).ravel()
    gate = np.ones(len(t), dtype=bool) if frame_gate is None else np.asarray(frame_gate, dtype=bool).ravel()
    bands = list(seg_pows.keys())
    if seg_valid is None:
        seg_valid = gate_segments(seg_t, segment_s, t, gate)

    x_bin_edges = np.linspace(np.min(x), np.max(x), 5)
    y_bin_edges = np.linspace(np.min(y), np.max(y), 5)

    def _flat_bin(xs, ys):
        xb = np.clip(np.digitize(xs, x_bin_edges) - 1, 0, 3)
        yb = np.clip(np.digitize(ys, y_bin_edges) - 1, 0, 3)
        return xb * 4 + yb

    if geometry is not None:
        x_bin_edges, y_bin_edges = geometry.x_edges, geometry.y_edges
        _flat_bin = geometry.assign_bins

    # occupancy of gated frames
    frame_chunk = np.floor(t / float(chunk_size)).astype(int)
    keep = gate & (frame_chunk >= 0) & (frame_chunk < n_chunks)
    if geometry is not None:
        keep = keep & (_flat_bin(x, y) >= 0)          # out-of-arena frames carry no occupancy
    occ_ts = np.zeros((16, n_chunks))
    np.add.at(occ_ts, (_flat_bin(x[keep], y[keep]), frame_chunk[keep]), 1)
    occ_dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0

    # power per segment, attributed to the bin at the segment centre
    sx, sy, ok = segment_positions(seg_t, t, x, y, max_gap=segment_s / 2.0)
    seg_bin = np.where(seg_valid & ok, _flat_bin(sx, sy), -1)
    seg_chunk = np.floor(np.asarray(seg_t) / float(chunk_size)).astype(int)
    per_chunk, overall, counts, _ = bin_segment_powers(seg_bin, seg_chunk, 16, n_chunks, seg_pows)

    bin_power_timeseries = {b: per_chunk[b].reshape(4, 4, n_chunks) for b in bands}
    bin_mean_power = {b: overall[b].reshape(4, 4) for b in bands}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)       # all-NaN bins
        bin_statistics = {b: {'mean': bin_mean_power[b],
                              'max': np.nanmax(bin_power_timeseries[b], axis=2),
                              'min': np.nanmin(bin_power_timeseries[b], axis=2),
                              'std': np.nanstd(bin_power_timeseries[b], axis=2)} for b in bands}

    return _attach_geometry({
        'x_bin_edges': x_bin_edges,
        'y_bin_edges': y_bin_edges,
        'time_chunks': n_chunks,
        'chunk_size': chunk_size,
        'duration': float(t[-1]) if len(t) else float(n_chunks * chunk_size),
        'bands': bands,
        'segment_s': segment_s,
        'bin_power_timeseries': bin_power_timeseries,
        'bin_mean_power': bin_mean_power,
        'bin_segment_count': counts.reshape(4, 4),
        'bin_dominant_band': dominant_band_labels(per_chunk, bands, (4, 4)),
        'bin_occupancy': occ_ts.sum(axis=1).reshape(4, 4) * occ_dt,
        'bin_occupancy_timeseries': occ_ts.reshape(4, 4, n_chunks),
        'bin_statistics': bin_statistics,
    }, geometry, x, y, seg_valid & ok, seg_bin)


def _attach_geometry(binned, geometry, x, y, seg_considered, seg_bin):
    """Add the user-defined geometry and its out-of-arena counts (no-op for the default geometry)."""
    if geometry is None:
        return binned
    status = geometry.classify(x, y)
    oob = {'frames_total': int(len(x)),
           'frames_clamped': int(np.sum(status == 1)),
           'frames_excluded': int(np.sum(status == 2)),
           'segments_excluded': int(np.sum(np.asarray(seg_considered, bool) & (np.asarray(seg_bin) < 0)))}
    geometry.out_of_bounds = oob
    binned['arena_out_of_bounds'] = oob
    binned['arena_geometry'] = geometry.to_metadata()
    binned['arena_geometry_obj'] = geometry
    return binned

# =========================================================================== #

def export_binned_analysis_to_csv(binned_data: dict, output_path: str, pos_x_chunks=None, pos_y_chunks=None, eoi_segments=None):
    
    '''
        Exports binned frequency analysis to Excel files with multiple sheets per metric

        Params:
            binned_data (dict):
                Dictionary returned from compute_binned_freq_analysis
            output_path (str):
                Base path for output files (without extension)
    '''
    
    # Prefer Excel via openpyxl if available; else fall back to CSV
    try:
        import openpyxl
        use_excel = True
    except ImportError:
        use_excel = False
        import csv
    
    bands = binned_data['bands']

    # Detect whether meaningful EOI data was provided; skip EOI exports otherwise
    def _has_eoi_data(segments_dict):
        if not segments_dict:
            return False
        try:
            for seg_list in segments_dict.values():
                if not seg_list:
                    continue
                # If any segment has at least one coordinate, treat as valid
                for seg in seg_list:
                    if seg and len(seg) >= 2 and (len(seg[0]) > 0 or len(seg[1]) > 0):
                        return True
        except Exception:
            return False
        return False

    has_eoi_segments = _has_eoi_data(eoi_segments)
    geometry = binned_data.get('arena_geometry_obj')

    def _eoi_cells(xs, ys, x_edges, y_edges):
        """(x index, y index) of each EOI sample; user-defined arenas drop out-of-arena samples."""
        if geometry is not None:
            flat = geometry.assign_bins(xs, ys)
            flat = flat[flat >= 0]
            return flat // 4, flat % 4
        return np.clip(np.digitize(xs, x_edges) - 1, 0, 3), np.clip(np.digitize(ys, y_edges) - 1, 0, 3)
    
    # Percentage of finite band estimates; bands overlap, so this is not broadband.
    n_chunks = binned_data['time_chunks']
    all_bands_power = np.stack([binned_data['bin_power_timeseries'][b] for b in bands])
    percentages = finite_band_percentages(all_bands_power)
    coverage = np.isfinite(all_bands_power).sum(axis=0)

    # Helper to reshape (4,4,n_chunks) -> (n_chunks, 16) and add Chunk column
    def prepare_matrix(data_3d):
        flat = data_3d.reshape(16, -1).T
        chunks_col = np.arange(1, n_chunks + 1).reshape(-1, 1)
        return np.hstack([chunks_col, flat])

    # Prepare per-chunk matrices
    power_per_chunk = {band: prepare_matrix(binned_data['bin_power_timeseries'][band]) for band in bands}

    # Percent power (per chunk)
    percent_per_chunk = {band: prepare_matrix(percentages[i]) for i, band in enumerate(bands)}

    # Whole-recording mean power per bin (position-resolved; NaN where the bin has no data)
    overall_rows = None
    if 'bin_mean_power' in binned_data:
        overall_rows = [[band] + [float(v) for v in np.asarray(binned_data['bin_mean_power'][band]).reshape(-1)]
                        for band in bands]
        overall_rows.append(['Segments'] + [float(v) for v in np.asarray(binned_data['bin_segment_count']).reshape(-1)])

    # Dominant band per chunk matrix (strings)
    dom_data = np.array(binned_data['bin_dominant_band'])  # (n_chunks, 4, 4)
    dom_data_T = dom_data.transpose(1, 2, 0)  # (4,4,n_chunks)
    dom_export_matrix = prepare_matrix(dom_data_T)

    # Occupancy per chunk: prefer explicit timeseries if present in binned_data,
    # else compute from pos_x_chunks/pos_y_chunks if provided.
    occ_timeseries_matrix = None
    occ_ts = None
    if 'bin_occupancy_timeseries' in binned_data:
        occ_ts = binned_data['bin_occupancy_timeseries']
    elif pos_x_chunks is not None and pos_y_chunks is not None:
        # compute occupancy timeseries (counts per bin per chunk)
        x_edges = binned_data.get('x_bin_edges')
        y_edges = binned_data.get('y_bin_edges')
        n_chunks = binned_data['time_chunks']
        occ_ts = np.zeros((4, 4, n_chunks))
        for chunk_idx in range(min(n_chunks, len(pos_x_chunks))):
            xs = np.array(pos_x_chunks[chunk_idx])
            ys = np.array(pos_y_chunks[chunk_idx])
            if xs.size == 0:
                continue
            x_inds = np.clip(np.digitize(xs, x_edges) - 1, 0, 3)
            y_inds = np.clip(np.digitize(ys, y_edges) - 1, 0, 3)
            for xi, yi in zip(x_inds, y_inds):
                occ_ts[xi, yi, chunk_idx] += 1
    # If we have occ_ts, convert to percent per chunk and prepare matrix
    if occ_ts is not None:
        occ_sums = np.sum(occ_ts, axis=(0, 1))
        with np.errstate(divide='ignore', invalid='ignore'):
            occ_pct = np.where(occ_sums[None, None, :] > 0, (occ_ts / occ_sums[None, None, :]) * 100.0, 0.0)
        occ_timeseries_matrix = prepare_matrix(occ_pct)

    if use_excel:
        try:
            import openpyxl
        except ImportError:
            use_excel = False

    if use_excel:
        bin_headers = ["Chunk"] + [f"Bin_{i+1}" for i in range(16)]

        # Save per-chunk mean power (one workbook with one sheet per band)
        mean_power_file = f"{output_path}_mean_power_per_chunk.xlsx"
        wb_mean = openpyxl.Workbook()
        wb_mean.remove(wb_mean.active)
        for band in bands:
            ws = wb_mean.create_sheet(title=band)
            ws.append(bin_headers)
            matrix = power_per_chunk[band]
            for row in matrix:
                ws.append([float(val) for val in row])
        wb_mean.save(mean_power_file)

        # Save percent power per chunk
        percent_file = f"{output_path}_percent_power_per_chunk.xlsx"
        wb_pct = openpyxl.Workbook()
        wb_pct.remove(wb_pct.active)
        for band in bands:
            ws = wb_pct.create_sheet(title=band)
            ws.append(bin_headers)
            matrix = percent_per_chunk[band]
            for row in matrix:
                ws.append([float(val) for val in row])
        ws = wb_pct.create_sheet('Coverage')
        ws.append(bin_headers)
        for row in prepare_matrix(coverage):
            ws.append([float(val) for val in row])
        ws = wb_pct.create_sheet('Interpretation')
        ws.append(['Percent of sum of finite band estimates; overlapping bands counted separately, not broadband. Coverage is finite band count per bin and chunk.'])
        wb_pct.save(percent_file)

        # If occupancy timeseries exists, save percent occupancy per chunk
        occ_ts_file = None
        if occ_timeseries_matrix is not None:
            occ_ts_file = f"{output_path}_percent_occupancy_per_chunk.xlsx"
            wb_occ_ts = openpyxl.Workbook()
            ws = wb_occ_ts.active
            ws.title = 'Percent Occupancy'
            ws.append(bin_headers)
            for row in occ_timeseries_matrix:
                ws.append([float(val) for val in row])
            wb_occ_ts.save(occ_ts_file)

        # Dominant band per chunk (single sheet, strings)
        dom_file = f"{output_path}_dominant_band_per_chunk.xlsx"
        wb_dom = openpyxl.Workbook()
        ws_dom = wb_dom.active
        ws_dom.title = 'Dominant Band'
        ws_dom.append(bin_headers)
        for row in dom_export_matrix:
            ws_dom.append([row[0]] + list(row[1:]))
        wb_dom.save(dom_file)

        files = [mean_power_file, percent_file, dom_file]
        if occ_ts_file is not None:
            files.append(occ_ts_file)

        if overall_rows is not None:
            overall_file = f"{output_path}_mean_power_overall.xlsx"
            wb_all = openpyxl.Workbook()
            ws = wb_all.active
            ws.title = 'Mean Power (recording)'
            ws.append(["Band"] + [f"Bin_{i+1}" for i in range(16)])
            for row in overall_rows:
                ws.append(row)
            if binned_data.get('arena_geometry'):
                ws_geo = wb_all.create_sheet('Arena Geometry')
                ws_geo.append(['key', 'value'])
                for k, v in binned_data['arena_geometry'].items():
                    ws_geo.append([k, v])
            wb_all.save(overall_file)
            files.append(overall_file)

        # EOIs per chunk if provided: compute and save
        eoi_file = None
        if has_eoi_segments:
            n_chunks = binned_data['time_chunks']
            eoi_counts_per_chunk = np.zeros((4, 4, n_chunks))
            x_edges = binned_data.get('x_bin_edges')
            y_edges = binned_data.get('y_bin_edges')
            for chunk_idx, segments in eoi_segments.items():
                if chunk_idx >= n_chunks: continue
                for seg in segments:
                    xs = np.array(seg[0])
                    ys = np.array(seg[1])
                    if xs.size == 0: continue
                    x_inds, y_inds = _eoi_cells(xs, ys, x_edges, y_edges)
                    for xi, yi in zip(x_inds, y_inds):
                        eoi_counts_per_chunk[xi, yi, chunk_idx] += 1
            eoi_export_matrix = prepare_matrix(eoi_counts_per_chunk)
            eoi_file = f"{output_path}_eois_per_chunk.xlsx"
            wb_eoi = openpyxl.Workbook()
            ws = wb_eoi.active
            ws.title = 'EOIs'
            ws.append(bin_headers)
            for row in eoi_export_matrix:
                ws.append([float(val) for val in row])
            wb_eoi.save(eoi_file)
            files.append(eoi_file)

        return {
            'format': 'excel',
            'files': files,
            'reason': None
        }

    else:
        # CSV fallback: export per-chunk matrices
        csv_files = []
        for band in bands:
            out_file = f"{output_path}_mean_power_{band}_per_chunk.csv"
            np.savetxt(out_file, power_per_chunk[band], delimiter=',')
            csv_files.append(out_file)

        for band in bands:
            out_file = f"{output_path}_percent_power_{band}_per_chunk.csv"
            np.savetxt(out_file, percent_per_chunk[band], delimiter=',')
            csv_files.append(out_file)

        coverage_out = f"{output_path}_percent_power_coverage_per_chunk.csv"
        np.savetxt(coverage_out, prepare_matrix(coverage), delimiter=',',
                   header='Finite band count; overlapping bands counted separately; percentages are not broadband', comments='# ')
        csv_files.append(coverage_out)

        if overall_rows is not None:
            overall_out = f"{output_path}_mean_power_overall.csv"
            with open(overall_out, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Band"] + [f"Bin_{i+1}" for i in range(16)])
                writer.writerows(overall_rows)
            csv_files.append(overall_out)

        # Occupancy per chunk CSV if available
        if occ_timeseries_matrix is not None:
            occ_out = f"{output_path}_percent_occupancy_per_chunk.csv"
            np.savetxt(occ_out, occ_timeseries_matrix, delimiter=',')
            csv_files.append(occ_out)

        # Dominant band per chunk (strings)
        dom_out = f"{output_path}_dominant_band_per_chunk.csv"
        with open(dom_out, 'w', newline='') as f:
            writer = csv.writer(f)
            for row in dom_export_matrix:
                writer.writerow(row.tolist())
        csv_files.append(dom_out)

        # EOIs per chunk CSV if provided
        if has_eoi_segments:
            n_chunks = binned_data['time_chunks']
            eoi_counts_per_chunk = np.zeros((4, 4, n_chunks))
            x_edges = binned_data.get('x_bin_edges')
            y_edges = binned_data.get('y_bin_edges')
            for chunk_idx, segments in eoi_segments.items():
                if chunk_idx >= n_chunks: continue
                for seg in segments:
                    xs = np.array(seg[0])
                    ys = np.array(seg[1])
                    if xs.size == 0: continue
                    x_inds, y_inds = _eoi_cells(xs, ys, x_edges, y_edges)
                    for xi, yi in zip(x_inds, y_inds):
                        eoi_counts_per_chunk[xi, yi, chunk_idx] += 1
            eoi_export_matrix = prepare_matrix(eoi_counts_per_chunk)
            eoi_out = f"{output_path}_eois_per_chunk.csv"
            np.savetxt(eoi_out, eoi_export_matrix, delimiter=',')
            csv_files.append(eoi_out)

        return {
            'format': 'csv',
            'files': csv_files,
            'reason': 'openpyxl_not_installed'
        }

# =========================================================================== #

def visualize_binned_analysis(binned_data: dict, save_path: str = None) -> None:
    
    '''
        Creates visualization of 4x4 binned frequency analysis

        Params:
            binned_data (dict):
                Dictionary returned from compute_binned_freq_analysis
            save_path (str, optional):
                Path to save visualization. If None, displays to screen
    '''
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('4x4 Spatial Bins - Frequency Band Analysis', fontsize=14, fontweight='bold')
    
    bands = binned_data['bands']
    
    # First row: Mean power per band
    for idx, band in enumerate(bands[:4]):
        mean_power = binned_data['bin_statistics'][band]['mean']
        im = axes[0, idx].imshow(mean_power, cmap='hot', aspect='auto')
        axes[0, idx].set_title(f'{band}\n(Mean Power)')
        axes[0, idx].set_xticks([0, 1, 2, 3])
        axes[0, idx].set_yticks([0, 1, 2, 3])
        axes[0, idx].grid(True, alpha=0.3)
        plt.colorbar(im, ax=axes[0, idx])
    
    # Second row: Remaining bands
    remaining_bands = bands[4:]
    for idx, band in enumerate(remaining_bands):
        mean_power = binned_data['bin_statistics'][band]['mean']
        im = axes[1, idx].imshow(mean_power, cmap='hot', aspect='auto')
        axes[1, idx].set_title(f'{band}\n(Mean Power)')
        axes[1, idx].set_xticks([0, 1, 2, 3])
        axes[1, idx].set_yticks([0, 1, 2, 3])
        axes[1, idx].grid(True, alpha=0.3)
        plt.colorbar(im, ax=axes[1, idx])
    
    # Hide unused subplots
    for idx in range(len(remaining_bands), 4):
        axes[1, idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()

# =========================================================================== #

def visualize_binned_analysis_by_chunk(binned_data: dict, chunk_idx: int, save_path: str = None, 
                                        show_percent: bool = False) -> None:
    
    '''
        Creates visualization of 4x4 binned frequency analysis for a specific time chunk

        Params:
            binned_data (dict):
                Dictionary returned from compute_binned_freq_analysis
            chunk_idx (int):
                Index of the time chunk to visualize (0-based)
            save_path (str, optional):
                Path to save visualization. If None, displays to screen
            show_percent (bool):
                If True, show percent power; if False, show absolute power
    '''
    
    # Validate chunk index
    n_chunks = binned_data['time_chunks']
    if chunk_idx < 0 or chunk_idx >= n_chunks:
        chunk_idx = max(0, min(chunk_idx, n_chunks - 1))
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    power_type = "Percent Power" if show_percent else "Power"
    fig.suptitle(f'4x4 Spatial Bins - Chunk {chunk_idx} (Frequency Band {power_type})', 
                 fontsize=14, fontweight='bold')
    
    bands = binned_data['bands']
    
    # Get min/max across all chunks for consistent color scale
    percent_values = finite_band_percentages(np.stack([
        binned_data['bin_power_timeseries'][b] for b in bands])) if show_percent else None
    vmin_all = {}
    vmax_all = {}
    for idx, band in enumerate(bands):
        timeseries_data = percent_values[idx] if show_percent else binned_data['bin_power_timeseries'][band]
        finite = timeseries_data[np.isfinite(timeseries_data)]
        vmin_all[band] = float(finite.min()) if finite.size else 0.0
        vmax_all[band] = float(finite.max()) if finite.size else 1.0
    
    # First row: First 4 bands
    for idx, band in enumerate(bands[:4]):
        chunk_power = binned_data['bin_power_timeseries'][band][:, :, chunk_idx]
        
        if show_percent:
            chunk_power = percent_values[bands.index(band)][:, :, chunk_idx]
        
        im = axes[0, idx].imshow(chunk_power, cmap='hot', aspect='auto',
                                 vmin=vmin_all[band], vmax=vmax_all[band])
        axes[0, idx].set_title(f'{band}')
        axes[0, idx].set_xticks([0, 1, 2, 3])
        axes[0, idx].set_yticks([0, 1, 2, 3])
        axes[0, idx].grid(True, alpha=0.3)
        cbar = plt.colorbar(im, ax=axes[0, idx])
        cbar.set_label('%' if show_percent else 'Power', fontsize=9)
    
    # Second row: Remaining bands
    remaining_bands = bands[4:]
    for idx, band in enumerate(remaining_bands):
        chunk_power = binned_data['bin_power_timeseries'][band][:, :, chunk_idx]
        
        if show_percent:
            chunk_power = percent_values[bands.index(band)][:, :, chunk_idx]
        
        im = axes[1, idx].imshow(chunk_power, cmap='hot', aspect='auto',
                                 vmin=vmin_all[band], vmax=vmax_all[band])
        axes[1, idx].set_title(f'{band}')
        axes[1, idx].set_xticks([0, 1, 2, 3])
        axes[1, idx].set_yticks([0, 1, 2, 3])
        axes[1, idx].grid(True, alpha=0.3)
        cbar = plt.colorbar(im, ax=axes[1, idx])
        cbar.set_label('%' if show_percent else 'Power', fontsize=9)
    
    # Hide unused subplots
    for idx in range(len(remaining_bands), 4):
        axes[1, idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()

# =========================================================================== #

def visualize_binned_occupancy_and_dominant(binned_data: dict, chunk_idx: int = None, 
                                             save_path: str = None) -> None:
    
    '''
        Creates visualization of bin occupancy and dominant band for time chunks

        Params:
            binned_data (dict):
                Dictionary returned from compute_binned_freq_analysis
            chunk_idx (int, optional):
                Index of specific time chunk. If None, shows aggregated occupancy 
                and dominant band counts across all chunks.
            save_path (str, optional):
                Path to save visualization.
    '''
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    n_chunks = binned_data['time_chunks']
    if chunk_idx is not None:
        if chunk_idx < 0 or chunk_idx >= n_chunks:
            chunk_idx = max(0, min(chunk_idx, n_chunks - 1))
    
    # Left panel: Occupancy
    occupancy = binned_data['bin_occupancy']
    im1 = axes[0].imshow(occupancy, cmap='viridis', aspect='auto')
    axes[0].set_title('Bin Occupancy (Total Time Spent)')
    axes[0].set_xticks([0, 1, 2, 3])
    axes[0].set_yticks([0, 1, 2, 3])
    axes[0].grid(True, alpha=0.3)
    cbar1 = plt.colorbar(im1, ax=axes[0])
    cbar1.set_label('Occupancy (samples)', fontsize=9)
    
    # Right panel: Dominant band
    if chunk_idx is not None:
        # Show dominant band for specific chunk
        dominant_chunk = binned_data['bin_dominant_band'][chunk_idx]
        title = f'Dominant Band - Chunk {chunk_idx}'
        # Create numeric mapping for visualization
        bands = binned_data['bands']
        band_map = {band: idx for idx, band in enumerate(bands)}
        numeric_dominant = np.full((4, 4), np.nan)       # unvisited bins stay blank (they were drawn as Delta)
        axes[1].set_facecolor(UNVISITED_COLOR)
        for x in range(4):
            for y in range(4):
                band = dominant_chunk[x, y]
                numeric_dominant[x, y] = band_map.get(band, np.nan)
        
        im2 = axes[1].imshow(numeric_dominant, cmap=BATCH_CMAP_DOMINANT, aspect='auto', vmin=0, vmax=len(bands)-1)
        axes[1].set_title(title)
    else:
        # Show dominant band frequency across all chunks
        bands = binned_data['bands']
        band_map = {band: idx for idx, band in enumerate(bands)}
        dominant_counts = {band: np.zeros((4, 4)) for band in bands}
        
        for chunk_data in binned_data['bin_dominant_band']:
            for x in range(4):
                for y in range(4):
                    band = chunk_data[x, y]
                    if band in dominant_counts:          # "None" = not visited in this chunk
                        dominant_counts[band][x, y] += 1
        
        # Show the most dominant band per bin
        max_dominant = np.full((4, 4), np.nan)
        axes[1].set_facecolor(UNVISITED_COLOR)
        for x in range(4):
            for y in range(4):
                max_band = max(dominant_counts.keys(), 
                             key=lambda b: dominant_counts[b][x, y])
                if dominant_counts[max_band][x, y] > 0:
                    max_dominant[x, y] = band_map[max_band]
        
        im2 = axes[1].imshow(max_dominant, cmap=BATCH_CMAP_DOMINANT, aspect='auto', vmin=0, vmax=len(bands)-1)
        axes[1].set_title('Most Frequent Dominant Band (Across All Chunks)')
    
    axes[1].set_xticks([0, 1, 2, 3])
    axes[1].set_yticks([0, 1, 2, 3])
    axes[1].grid(True, alpha=0.3)
    
    # Add colorbar with band labels
    bands = binned_data['bands']
    cbar2 = plt.colorbar(im2, ax=axes[1], ticks=range(len(bands)))
    cbar2.set_ticklabels(bands, fontsize=8)
    cbar2.set_label('Band', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()

# =========================================================================== #

def export_binned_analysis_jpgs(binned_data: dict, output_folder: str, base_name: str) -> int:
    
    '''
        Export all per-chunk JPG visualizations for binned analysis (batch mode).
        Exports mean power, percent power, dominant band per chunk, and occupancy once.

        Params:
            binned_data (dict):
                Dictionary returned from compute_binned_freq_analysis
            output_folder (str):
                Output folder for JPG files
            base_name (str):
                Base filename (without extension)
        
        Returns:
            int: Number of JPGs exported
    '''
    
    if not os.path.exists(output_folder):
        os.makedirs(output_folder, exist_ok=True)
    
    bands = binned_data['bands']
    n_chunks = binned_data['time_chunks']
    export_count = 0

    # Compute vmin/vmax across all chunks per band for consistent color scales
    vmin_all = {}
    vmax_all = {}
    for band in bands:
        timeseries_data = binned_data['bin_power_timeseries'][band]
        vmin_all[band] = np.nanmin(timeseries_data)
        vmax_all[band] = np.nanmax(timeseries_data)

    # Export mean power + occupancy for all chunks (uses GUI styling)
    from matplotlib.ticker import FuncFormatter
    for chunk_idx in range(n_chunks):
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        fig.suptitle(f'4x4 Spatial Bins - Chunk {chunk_idx + 1:02d} (Frequency Band Power & Occupancy)',
                     fontsize=14, fontweight='bold')

        # First row: First 4 bands
        for idx, band in enumerate(bands[:4]):
            chunk_power = binned_data['bin_power_timeseries'][band][:, :, chunk_idx]
            im = axes[0, idx].imshow(chunk_power, cmap=BATCH_CMAP_POWER, aspect='equal', interpolation='nearest',
                                     vmin=vmin_all[band], vmax=vmax_all[band])
            axes[0, idx].set_title(f'{band}')
            axes[0, idx].set_xticks([0, 1, 2, 3])
            axes[0, idx].set_yticks([0, 1, 2, 3])
            axes[0, idx].grid(True, alpha=0.3)
            cbar = plt.colorbar(im, ax=axes[0, idx])
            cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x*1e-3:g}K' if x >= 1000 else f'{x:g}'))
            cbar.set_label('Power', fontsize=9)

        # Second row: Remaining bands
        remaining_bands = bands[4:]
        for idx, band in enumerate(remaining_bands):
            chunk_power = binned_data['bin_power_timeseries'][band][:, :, chunk_idx]
            im = axes[1, idx].imshow(chunk_power, cmap=BATCH_CMAP_POWER, aspect='equal', interpolation='nearest',
                                     vmin=vmin_all[band], vmax=vmax_all[band])
            axes[1, idx].set_title(f'{band}')
            axes[1, idx].set_xticks([0, 1, 2, 3])
            axes[1, idx].set_yticks([0, 1, 2, 3])
            axes[1, idx].grid(True, alpha=0.3)
            cbar = plt.colorbar(im, ax=axes[1, idx])
            cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x*1e-3:g}K' if x >= 1000 else f'{x:g}'))
            cbar.set_label('Power', fontsize=9)

        # 8th slot: Occupancy (percent per chunk)
        ax_occ = axes[1, 3]
        occ_data = None
        if 'bin_occupancy_timeseries' in binned_data:
            occ_data = binned_data['bin_occupancy_timeseries'][:, :, chunk_idx]
            occ_sum = np.sum(occ_data)
            if occ_sum > 0:
                occ_data = (occ_data / occ_sum) * 100.0
        else:
            occ = binned_data.get('bin_occupancy')
            if occ is not None:
                total = np.sum(occ)
                if total > 0:
                    occ_data = (occ / total) * 100.0

        if occ_data is not None:
            im = ax_occ.imshow(occ_data, cmap=BATCH_CMAP_OCCUPANCY, aspect='equal', interpolation='nearest', vmin=0, vmax=100)
            ax_occ.set_title('Occupancy (%)')
            ax_occ.set_xticks([0, 1, 2, 3])
            ax_occ.set_yticks([0, 1, 2, 3])
            ax_occ.grid(True, alpha=0.3)
            cbar = plt.colorbar(im, ax=ax_occ)
            cbar.set_label('%', fontsize=9)
        else:
            ax_occ.text(0.5, 0.5, 'No Data', ha='center', va='center')
            ax_occ.axis('off')

        # Hide any unused subplots if necessary
        for idx in range(len(remaining_bands), 3):
            axes[1, idx].axis('off')

        plt.tight_layout()
        jpg_path = os.path.join(output_folder, f"{base_name}_chunk{chunk_idx+1:02d}_mean_power.jpg")
        fig.savefig(jpg_path, format='jpg', pil_kwargs={'quality': 85}, bbox_inches='tight')
        plt.close(fig)
        export_count += 1

    # Export percent power + occupancy for all chunks
    for chunk_idx in range(n_chunks):
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        fig.suptitle(f'4x4 Spatial Bins - Chunk {chunk_idx + 1:02d} (Frequency Band Percent Power & Occupancy)',
                     fontsize=14, fontweight='bold')

        # Compute percent power for this chunk
        percent_stack = finite_band_percentages(np.stack([
            binned_data['bin_power_timeseries'][band][:, :, chunk_idx] for band in bands]))
        percent_power_chunk = dict(zip(bands, percent_stack))

        # Display bands
        for idx, band in enumerate(bands[:4]):
            im = axes[0, idx].imshow(percent_power_chunk[band], cmap=BATCH_CMAP_PERCENT, aspect='equal', interpolation='nearest', vmin=0, vmax=100)
            axes[0, idx].set_title(f'{band}')
            axes[0, idx].set_xticks([0, 1, 2, 3])
            axes[0, idx].set_yticks([0, 1, 2, 3])
            axes[0, idx].grid(True, alpha=0.3)
            cbar = plt.colorbar(im, ax=axes[0, idx])
            cbar.set_label('%', fontsize=9)

        remaining_bands = bands[4:]
        for idx, band in enumerate(remaining_bands):
            im = axes[1, idx].imshow(percent_power_chunk[band], cmap=BATCH_CMAP_PERCENT, aspect='equal', interpolation='nearest', vmin=0, vmax=100)
            axes[1, idx].set_title(f'{band}')
            axes[1, idx].set_xticks([0, 1, 2, 3])
            axes[1, idx].set_yticks([0, 1, 2, 3])
            axes[1, idx].grid(True, alpha=0.3)
            cbar = plt.colorbar(im, ax=axes[1, idx])
            cbar.set_label('%', fontsize=9)

        # Occupancy in the 8th slot
        ax_occ = axes[1, 3]
        occ_data = None
        if 'bin_occupancy_timeseries' in binned_data:
            occ_data = binned_data['bin_occupancy_timeseries'][:, :, chunk_idx]
        else:
            occ = binned_data.get('bin_occupancy')
            if occ is not None:
                total = np.sum(occ)
                if total > 0:
                    occ_data = (occ / total) * 100.0

        if occ_data is not None:
            im = ax_occ.imshow(occ_data, cmap=BATCH_CMAP_OCCUPANCY, aspect='equal', interpolation='nearest', vmin=0, vmax=100)
            ax_occ.set_title('Occupancy (%)')
            ax_occ.set_xticks([0, 1, 2, 3])
            ax_occ.set_yticks([0, 1, 2, 3])
            ax_occ.grid(True, alpha=0.3)
            cbar = plt.colorbar(im, ax=ax_occ)
            cbar.set_label('%', fontsize=9)
        else:
            ax_occ.text(0.5, 0.5, 'No Data', ha='center', va='center')
            ax_occ.axis('off')

        for idx in range(len(remaining_bands), 3):
            axes[1, idx].axis('off')

        plt.tight_layout()
        jpg_path = os.path.join(output_folder, f"{base_name}_chunk{chunk_idx+1:02d}_percent_power.jpg")
        fig.savefig(jpg_path, format='jpg', pil_kwargs={'quality': 85}, bbox_inches='tight')
        plt.close(fig)
        export_count += 1

    # Helper: detect whether EOI segments have any coordinates
    def _has_eoi_data(segments_dict):
        if not isinstance(segments_dict, dict) or not segments_dict:
            return False
        try:
            for seg_list in segments_dict.values():
                if not seg_list:
                    continue
                for seg in seg_list:
                    if seg and len(seg) >= 2 and (len(seg[0]) > 0 or len(seg[1]) > 0):
                        return True
        except Exception:
            return False
        return False

    has_eoi_segments = _has_eoi_data(binned_data.get('eoi_segments'))

    # Export dominant band + EOI per chunk (combined)
    for chunk_idx in range(n_chunks):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Dominant band (left)
        dominant_chunk = binned_data['bin_dominant_band'][chunk_idx]
        band_map = {band: idx for idx, band in enumerate(bands)}
        numeric_dominant = np.full((4, 4), np.nan)
        axes[0].set_facecolor(UNVISITED_COLOR)
        for x in range(4):
            for y in range(4):
                band = dominant_chunk[x, y]
                numeric_dominant[x, y] = band_map.get(band, np.nan)

        im1 = axes[0].imshow(numeric_dominant, cmap=BATCH_CMAP_DOMINANT, aspect='equal', interpolation='nearest', vmin=0, vmax=len(bands)-1)
        axes[0].set_title(f'Dominant Band - Chunk {chunk_idx + 1:02d} (grey: not visited)')
        axes[0].set_xticks([0, 1, 2, 3])
        axes[0].set_yticks([0, 1, 2, 3])
        axes[0].grid(True, alpha=0.3)
        cbar1 = plt.colorbar(im1, ax=axes[0], ticks=range(len(bands)))
        cbar1.set_ticklabels(bands, fontsize=8)
        cbar1.set_label('Band', fontsize=9)

        # EOI distribution (right)
        occ_hist = None
        if has_eoi_segments:
            eoi_segments = binned_data.get('eoi_segments') if isinstance(binned_data.get('eoi_segments'), dict) else None
            if eoi_segments and chunk_idx in eoi_segments:
                segs = eoi_segments[chunk_idx]
                # Try to compute bounds from binned_data if available
                min_x = binned_data.get('min_x') if binned_data.get('min_x') is not None else 0
                max_x = binned_data.get('max_x') if binned_data.get('max_x') is not None else 1
                min_y = binned_data.get('min_y') if binned_data.get('min_y') is not None else 0
                max_y = binned_data.get('max_y') if binned_data.get('max_y') is not None else 1
                x_edges = np.linspace(min_x, max_x, 5)
                y_edges = np.linspace(min_y, max_y, 5)
                eoi_x_all = []
                eoi_y_all = []
                for seg in segs:
                    eoi_x_all.extend(seg[0])
                    eoi_y_all.extend(seg[1])
                if eoi_x_all:
                    H, _, _ = np.histogram2d(eoi_x_all, eoi_y_all, bins=[x_edges, y_edges])
                    occ_hist = np.flipud(H.T)

        if occ_hist is None:
            axes[1].axis('off')
        else:
            im2 = axes[1].imshow(occ_hist, cmap=BATCH_CMAP_OCCUPANCY, aspect='equal', interpolation='nearest')
            axes[1].set_title(f'EOI Distribution - Chunk {chunk_idx + 1:02d}')
            axes[1].set_xticks([0, 1, 2, 3])
            axes[1].set_yticks([0, 1, 2, 3])
            axes[1].grid(True, alpha=0.3)
            cbar2 = plt.colorbar(im2, ax=axes[1])
            cbar2.set_label('EOI Count', fontsize=9)

        plt.tight_layout()
        jpg_path = os.path.join(output_folder, f"{base_name}_chunk{chunk_idx+1:02d}_dominant_eoi.jpg")
        fig.savefig(jpg_path, format='jpg', pil_kwargs={'quality': 85}, bbox_inches='tight')
        plt.close(fig)
        export_count += 1

    return export_count
