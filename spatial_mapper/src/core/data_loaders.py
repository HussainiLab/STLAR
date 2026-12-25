# -*- coding: utf-8 -*-

"""
Created on Mon May 24 15:11:53 2021
@author: vajramsrujan
"""

import os
import mmap
import scipy
import numpy as np
import contextlib
import datetime

from .processors import filtering as filt
from .processors.Tint_Matlab import getpos, centerBox, remBadTrack, find_tetrodes, bits2uV, _axona_lfp_kind, ReadEEG
from .arena_geometry import read_pos_header, header_ppm, PPM_SOURCE_USER, PPM_SOURCE_HEADER

# ============================================================================== # 

def _position_frame(pos_path, ppm, center):
    '''
        The pixel -> cm transform grab_position_data applies (see arena_geometry.px_to_cm):
        getpos centres the RAW pixels on their range midpoint (centerBox, NaN = 1023 removed), flips y and
        scales by 100/ppm; grab_position_data then subtracts `center` (centerBox of the cm positions).
    '''
    raw_x, raw_y, _, _ = getpos(pos_path, ppm, method='raw')
    raw_x = np.array(raw_x, dtype=float)
    raw_y = np.array(raw_y, dtype=float)
    raw_x[np.where(raw_x == 1023)] = np.nan          # exactly as getpos does before centerBox
    raw_y[np.where(raw_y == 1023)] = np.nan
    px_centre = centerBox(raw_x, raw_y)
    header = read_pos_header(pos_path)
    if ppm is None:
        ppm_used, ppm_source = header_ppm(header), PPM_SOURCE_HEADER
    else:
        ppm_used, ppm_source = float(ppm), PPM_SOURCE_USER
    return {
        'ppm': ppm_used,
        'ppm_source': ppm_source,
        'px_centre': (float(px_centre[0]), float(px_centre[1])),
        'cm_offset': (float(np.ravel(center)[0]), float(np.ravel(center)[1])),
        'flip_y': True,
        'raw_range_px': (float(np.nanmin(raw_x)), float(np.nanmax(raw_x)),
                         float(np.nanmin(raw_y)), float(np.nanmax(raw_y))),
    }


def grab_position_data(pos_path: str, ppm: int, return_frame: bool = False) -> tuple: 
    
    '''
        Extracts position data and corrects bad tracking from .pos file

        Params: 
            pos_path (str): 
                The absolute path of the .pos file
            ppm (int): 
                Pixel per meter value
            return_frame (bool):
                Also return the pixel -> cm transform (dict: ppm, ppm_source, px_centre, cm_offset,
                flip_y, raw_range_px) as a 5th element, used to place the .pos tracking window in
                the same coordinate frame (arena_geometry). Positions are identical either way.

        Returns: 
            Tuple: pos_x,pos_y,pos_t,(pos_x_width,pos_y_width)[, frame]
            --------
            pos_x, posy_pos_t: x,y coordinate, and time arrays respectively
            pos_x_width (float): max(pos_x) - min(pos_x)
            pos_y_width (float): max(pos_y) - min(pos_y)
    '''

    if ppm is None:
        in_header = header_ppm(read_pos_header(pos_path))
        if in_header is not None and not in_header > 0:
            raise ValueError(f"the .pos header gives pixels_per_metre = {in_header:g}. Type the pixels per metre of "
                             "your setup (PPM field / --ppm)")

    print("    → Reading .pos file...")
    # Acquire position data
    pos_data = getpos(pos_path, ppm)
    print("    → .pos file loaded, correcting timestamps...")
    
    # Correcting pos_t data in case of bad position file
    new_pos_t = np.copy(pos_data[2])
    if len(new_pos_t) < len(pos_data[0]):
        # If timestamps are shorter, append missing ones
        while len(new_pos_t) < len(pos_data[0]):
            new_pos_t = np.append(new_pos_t, float(new_pos_t[-1] + 0.02))
    elif len(new_pos_t) > len(pos_data[0]):
        # If timestamps are longer, trim them
        new_pos_t = new_pos_t[:len(pos_data[0])]
    
    Fs_pos = pos_data[3]
    
    print("    → Extracting and centering coordinates...")
    # Extract x,y coordinate, and t(ime) arrays
    pos_x = pos_data[0]
    pos_y = pos_data[1]
    pos_t = new_pos_t
    
    # Center pos_x and pos_y arrays to the middle of the arena 
    center = centerBox(pos_x, pos_y)
    pos_x = pos_x - center[0]
    pos_y = pos_y - center[1]
    
    print("    → Removing bad tracking...")
    # Remove any bad tracking
    pos_data_corrected = remBadTrack(pos_x, pos_y, pos_t, 2)
    pos_x = pos_data_corrected[0]
    pos_y = pos_data_corrected[1]
    pos_t = pos_data_corrected[2]  
    
    nonNanValues = np.where(np.isnan(pos_x) == False)[0]
    pos_t = pos_t[nonNanValues]
    pos_x = pos_x[nonNanValues]
    pos_y = pos_y[nonNanValues]
    
    print("    → Smoothing position data...")
    # Boxcar smooth positioin data using convolution
    B = np.ones((int(np.ceil(0.4 * Fs_pos)), 1)) / np.ceil(0.4 * Fs_pos)
    pos_x = scipy.ndimage.convolve(pos_x, B, mode='nearest')
    pos_y = scipy.ndimage.convolve(pos_y, B, mode='nearest')
    
    print("    → Position data processing complete")
    # Grab width and height of 2D arena
    pos_x_width = max(pos_x) - min(pos_x)
    pos_y_width = max(pos_y) - min(pos_y)
    
    if return_frame:
        return pos_x, pos_y, pos_t, (pos_x_width, pos_y_width), _position_frame(pos_path, ppm, center)
    return pos_x,pos_y,pos_t,(pos_x_width,pos_y_width)
    
# =========================================================================== #

def get_output_filename(filename: str) -> str:
    
    '''
        Returns the output filename for the input eeg file,
        this is the name of the file that the data will be saved to.

        Params:
            filename (str):
                Name of the eeg file

        Returns:
            str: File name prefix with which the output files are labelled for saving. 
    '''

    # figure out what the extension is
    extension = os.path.splitext(filename)[-1]

    tint_basename = os.path.basename(os.path.splitext(filename)[0])

    return os.path.join(os.path.dirname(filename), 'spatialSpectral', tint_basename,
                        '%s_%s.h5' % (tint_basename, extension[1:]))

# =========================================================================== #

EGF_RECORDED_FS = 4800   # Axona .egf sampling rate (Hz)
EGF_ANALYSIS_FS = 1200   # rate the spatial mapper analyses .egf data at (Hz)


def downsample_egf(data, recorded_fs=EGF_RECORDED_FS, target_fs=EGF_ANALYSIS_FS):

    """
        Anti-alias and decimate an .egf trace from recorded_fs to target_fs.

        Uses scipy.signal.resample_poly (linear-phase Kaiser-windowed FIR, cutoff at the NEW
        Nyquist frequency), so content above target_fs/2 is removed before decimation.

        Before 2026-12 this was a 6th-order Butterworth low-pass at Wp=target_fs (1200 Hz), i.e.
        TWICE the new Nyquist (600 Hz), followed by plain decimation: 600-1200 Hz content
        (spikes / multi-unit activity) aliased into 0-600 Hz, 700-950 Hz landing in the
        250-500 Hz Fast Ripple band and ~950-1135 Hz in Ripple / High Gamma.
    """

    factor = int(round(recorded_fs / target_fs))
    if factor * target_fs != recorded_fs:
        raise ValueError(f"recorded_fs ({recorded_fs}) must be an integer multiple of target_fs ({target_fs})")
    return scipy.signal.resample_poly(np.asarray(data, dtype=float), 1, factor)


def grab_lfp(filename, notch=60):

    """
        Load an .eeg/.egf file as one continuous, analysis-ready trace.

        .eeg: 250 Hz, used as recorded. .egf: anti-aliased and decimated 4.8 kHz -> 1.2 kHz
        (see downsample_egf). Both are then DC-blocked and notch-filtered at `notch` Hz.

        Returns: (signal (np.ndarray, uV), Fs (int))
    """

    with open(filename, 'rb') as f:
        is_eeg = _axona_lfp_kind(filename) == 'eeg'   # extension, not full path
        with contextlib.closing(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)) as m:
            start_index = int(m.find(b'data_start') + len('data_start'))  # start of the data
            stop_index = int(m.find(b'\r\ndata_end'))  # end of the data
            m = m[start_index:] if stop_index == -1 else m[start_index:stop_index]

            if is_eeg:
                Fs = 250
                m = np.frombuffer(m, dtype='>b')
                m, scalar = bits2uV(m, filename)
            else:
                Fs = EGF_ANALYSIS_FS
                if len(m) % 2 != 0:
                    m = m[:-1]
                m = np.frombuffer(m, dtype='<h')
                m, scalar = bits2uV(m, filename)
                m = downsample_egf(m, EGF_RECORDED_FS, Fs)

    m = filt.dcblock(m, 0.1, Fs)  # removes DC Offset
    m = filt.notch_filt(m, Fs, freq=notch, band=10, order=3)  # removes 60 (or 50 Hz)
    return m, Fs


def zero_padding_s(filename):

    """
        Seconds of exact zeros at the end of a recorded .eeg/.egf trace (Axona pads most .egf files with 1 s).
        Read from the raw samples: filtering leaves a small ripple there. 0 if the file cannot be read.
    """

    try:
        samples, fs = ReadEEG(filename)
    except (OSError, ValueError):
        return 0.0
    recorded = np.flatnonzero(samples)
    return (len(samples) - (recorded[-1] + 1 if len(recorded) else 0)) / float(fs)


def chunk_signal(m, Fs, chunk_size=10, chunk_overlap=0, label=''):

    """
        Split a continuous trace into chunk_size-second chunks (the last chunk is shifted back to
        end at the final sample, as grab_chunks always did).
    """

    chunks = []
    chunk_overlap = int(chunk_overlap * Fs)  # converting from seconds to samples
    concurrent_samples = int(chunk_size * Fs)  # samples that we will analyze per chunk
    n_samples = int(len(m))
    index_start = 0
    index_stop = index_start + concurrent_samples
    percentages = np.linspace(0.1, 1, 10)
    max_index = int(n_samples - 1)

    while index_start < max_index:

        if index_stop > max_index:
            index_stop = max_index
            index_start = max_index - concurrent_samples

        percent_bool = np.where(index_stop / max_index >= percentages)[0]
        if len(percent_bool) >= 1:
            print(
                '[%s %s]: %d percent complete for the following file: %s!' %
                (str(datetime.datetime.now().date()),
                 str(datetime.datetime.now().time())[:8], (int(100 * percentages[percent_bool[-1]])), label))
            try:
                percentages = percentages[percent_bool[-1] + 1:]
            except IndexError:
                percentages = np.array([])

        chunks.append(m[index_start:index_stop])

        if index_stop == max_index:
            break

        index_start += concurrent_samples - chunk_overlap  # need the overlap since we took off the beginning
        index_stop = index_start + concurrent_samples

    return chunks


def grab_chunks(filename, notch=60, chunk_size=10, chunk_overlap=0):

    """
        In some cases we will have files that are too long to at once, this function will break up
        the data into chunks and then downsample the frequency data into it's appropriate frequency bands
        as this will significantly decrease the memory usage (and is ultimately what we want anyways)

        -------------------------------inputs---------------------------------------------------------

        filename: full filepath to the .eeg or .egf file that you want to analyze

        notch: the frequency to notch filter (60 is generally the US value, 50 most likely in Europe)

        chunk_size: this is a size value the represents how many seconds of data you want to have analyzed per chunk

        chunk_overlap: the amount of overlap (half from the front, and half from the end)

    """

    if chunk_overlap >= chunk_size:
        print(
            '[%s %s]: Chunk Overlap is too large, must be less than chunk_size!' %
            (str(datetime.datetime.now().date()),
             str(datetime.datetime.now().time())[:8]))
        return

    if os.path.exists(get_output_filename(filename)):
        print(
            '[%s %s]: The output for this file already exists, skipping: %s!' %
            (str(datetime.datetime.now().date()),
             str(datetime.datetime.now().time())[:8], filename))
        return

    m, Fs = grab_lfp(filename, notch=notch)
    return chunk_signal(m, Fs, chunk_size=chunk_size, chunk_overlap=chunk_overlap, label=filename)

# =========================================================================== #
