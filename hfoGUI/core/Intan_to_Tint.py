from .load_intan_rhd_format.load_intan_rhd_format import read_rhd_data
from .filtering import notch_filt, iirfilt, get_a_b

import os
import numpy as np
import matplotlib.pyplot as plt
import scipy.signal
import struct
import datetime
import json

import numpy as np

ADC_FULLSCALE_MV = 1500        # written to the faux .set; bits2uV uses it with the per-channel gain
EGF_FS, EEG_FS = 4800, 250


def _resample(x, fs_in, fs_out):
    """Anti-aliased rational resampling (scipy.signal.resample_poly)."""
    from fractions import Fraction
    fr = Fraction(float(fs_out) / float(fs_in)).limit_denominator(10000)
    if abs(float(fr) * fs_in - fs_out) > 1e-6 * fs_out:
        raise ValueError(f"Cannot resample {fs_in} Hz -> {fs_out} Hz exactly")
    return scipy.signal.resample_poly(np.asarray(x, dtype=float), fr.numerator, fr.denominator)


def intan_channel_to_lfp(chan_uV, fs_in, lowpass_hz=500, notch_hz=60):
    """
    One Intan amplifier channel (uV at fs_in) -> (egf_uV at 4.8 kHz, eeg_uV at 250 Hz), both float.

    Low-pass (Chebyshev-I, 500 Hz, as before) and notch at the native rate, then anti-aliased
    resampling: native -> 4.8 kHz, and 4.8 kHz -> 250 Hz (removes > 125 Hz before decimating).
    """
    y = iirfilt(bandtype='low', data=np.asarray(chan_uV, dtype=float), Fs=fs_in, Wp=lowpass_hz, order=6,
                automatic=0, Rp=0.1, As=60, filttype='cheby1', showresponse=0)
    if notch_hz:
        y = notch_filt(y, Fs=fs_in, freq=notch_hz, band=10, order=2, showresponse=0)
    egf = _resample(y, fs_in, EGF_FS)
    eeg = _resample(egf, EGF_FS, EEG_FS)
    return egf, eeg


def tint_gain_for(peak_uV, adc_fullscale_mv=ADC_FULLSCALE_MV, headroom=1.1):
    """Largest integer Axona-style gain whose full scale (adc_fullscale_mv*1000/gain uV) still holds
    peak_uV*headroom, so int16/int8 samples use as much of their range as possible."""
    peak = max(float(peak_uV) * headroom, 1e-9)
    return max(1, int(np.floor(adc_fullscale_mv * 1000.0 / peak)))


def write_tint_session(intan_data: dict, session_name: str, output_dir: str, channel_indices=None,
                       lowpass_hz=500, notch_hz=60):
    """
    Convert Intan amplifier channels to Tint .egf/.eeg files plus a faux .set.

    Output channel j (0-based, in the order of channel_indices; default all channels) is written as
    <session>.egf / .eeg for j = 0 and .egf<j+1> / .eeg<j+1> otherwise, mapped in the .set by
    EEG_ch_<j+1> -> j+1 with gain_ch_<j> = that channel's gain. Samples are stored as
    round(uV / scalar) with scalar = ADC_fullscale_mv*1000 / (gain * 32768) for .egf and
    (gain * 128) for .eeg, so ReadEEG + bits2uV returns microvolts.

    Returns the list of (channel name, egf path, eeg path, gain).
    """
    fs_in = float(intan_data['frequency_parameters']['amplifier_sample_rate'])
    chans = intan_data['amplifier_channels']
    data = intan_data['amplifier_data']
    if channel_indices is None:
        channel_indices = list(range(len(chans)))
    if fs_in < EGF_FS:
        raise ValueError(f"Intan rate {fs_in} Hz is below the 4.8 kHz .egf rate")
    os.makedirs(output_dir, exist_ok=True)
    duration = data.shape[1] / fs_in

    out, gains = [], []
    for j, k in enumerate(channel_indices):
        egf, eeg = intan_channel_to_lfp(data[k], fs_in, lowpass_hz, notch_hz)
        gain = tint_gain_for(max(np.max(np.abs(egf)), np.max(np.abs(eeg))))
        s16 = ADC_FULLSCALE_MV * 1000.0 / (gain * 32768)
        s8 = ADC_FULLSCALE_MV * 1000.0 / (gain * 128)
        egf_bits = np.clip(np.round(egf / s16), -32768, 32767).astype(np.int16)
        eeg_bits = np.clip(np.round(eeg / s8), -128, 127).astype(np.int8)
        name = chans[k].get('native_channel_name', str(k))
        hdr = intan_to_lfp_header_dict(intan_data, True)
        write_eeg_or_egf_file(egf_bits, duration, hdr, name, session_name, output_dir, is_egf=True, file_index=j)
        write_eeg_or_egf_file(eeg_bits, duration, hdr, name, session_name, output_dir, is_egf=False, file_index=j)
        sfx = '' if j == 0 else str(j + 1)
        out.append((name, os.path.join(output_dir, f"{session_name}.egf{sfx}"),
                    os.path.join(output_dir, f"{session_name}.eeg{sfx}"), gain))
        gains.append(gain)

    hdr = intan_to_lfp_header_dict(intan_data, False)
    hdr['channels'] = [chans[k].get('native_channel_name', str(k)) for k in channel_indices]
    write_faux_set_file(hdr, session_name, output_dir, duration, channel_gains=gains)
    return out


def create_eeg_and_egf_files(intan_data: dict, session_name: str, output_dir: str):
    """Convert ALL amplifier channels (see write_tint_session).

    Before 2026-12 this decimated to 4.8 kHz, then filtered and decimated AGAIN as if the data were
    still at the Intan rate: files held ~1/6 of the recording and almost no signal."""
    return write_tint_session(intan_data, session_name, output_dir)


def write_eeg_or_egf_file(lfp_single_unit_data, duration,lfp_header_dict, channel_name, session_name, output_dir, is_egf=False, file_index=None):
    """Writes a single channel of eeg data to a .eeg file.

    Parameters
        lfp_single_unit_data : numpy.array
            The data to be written to the .eeg file.
        duration : float
            The duration of the data in seconds.
        eeg_header_dict : dict
            The header dictionary for the .eeg file.
        channel_name : str
            The name of the channel to be written to the .eeg file.
        session_name : str
            The name of the session to be written to the .eeg file.
        output_dir : str
            The output directory for the .eeg file.

    Returns
        None
            (Writes a .eeg file to the output directory without returning an output.)
    """

    if file_index is not None:
        # Output channel j -> .egf/.eeg (j = 0) or .egf<j+1>/.eeg<j+1>, matching EEG_ch_<j+1> in the .set
        filepath = os.path.join(output_dir, session_name + ('.egf' if is_egf else '.eeg') +
                                ('' if file_index == 0 else str(file_index + 1)))
    elif is_egf:
        # Legacy naming from the native channel number (collides across ports, e.g. A-000 / B-000)
        if channel_name[-3:] == '000':
            filepath = os.path.join(output_dir, session_name + '.egf')
        else:
            filepath = os.path.join(output_dir, session_name + '.egf{}'.format(channel_name[-3:]))
    else:
        # For channel 000, use .eeg without suffix; for others, use .eeg### with channel number
        if channel_name[-3:] == '000':
            filepath = os.path.join(output_dir, session_name + '.eeg')
        else:
            filepath = os.path.join(output_dir, session_name + '.eeg{}'.format(channel_name[-3:]))

    # Parse date and time from session name if possible (format: YYYYMMDD-X-YY-HHMM)
    # Default values if parsing fails
    trial_date = datetime.datetime.now().strftime('%A, %d %b %Y')
    trial_time = datetime.datetime.now().strftime('%H:%M:%S')
    
    # Try to parse from session_name (e.g., "20160908-2-NO-3700")
    import re
    date_match = re.match(r'(\d{4})(\d{2})(\d{2})', session_name)
    if date_match:
        year, month, day = date_match.groups()
        try:
            date_obj = datetime.datetime(int(year), int(month), int(day))
            trial_date = date_obj.strftime('%A, %d %b %Y')
        except:
            pass
    
    # Try to parse time from session_name (last 4 digits as HHMM)
    time_match = re.search(r'(\d{2})(\d{2})$', session_name)
    if time_match:
        hour, minute = time_match.groups()
        trial_time = f"{hour}:{minute}:00"

    num_samples = len(lfp_single_unit_data)

    # Build header lines using CRLF so downstream parsers can locate sample_rate and data_end reliably
    trial_date_line = f"trial_date {trial_date}"
    trial_time_line = f"trial_time {trial_time}"
    experimenter_line = "experimenter Abid"
    comments_line = "comments "
    duration_line = f"duration {int(duration)}"
    sw_version_line = "sw_version 1.2.2.16"
    num_chans_line = "num_chans 1"

    if is_egf:
        # EGF format
        sample_rate_line = "sample_rate 4800 Hz"
        bytes_per_sample_line = "bytes_per_sample 2"
        num_samples_line = f"num_EGF_samples {num_samples}"
        write_order = [
            trial_date_line,
            trial_time_line,
            experimenter_line,
            comments_line,
            duration_line,
            sw_version_line,
            num_chans_line,
            sample_rate_line,
            bytes_per_sample_line,
            num_samples_line,
            "data_start",
        ]
    else:
        # EEG format (includes EEG_samples_per_position)
        sample_rate_line = "sample_rate 250.0 hz"
        samples_per_position_line = "EEG_samples_per_position 5"
        bytes_per_sample_line = "bytes_per_sample 1"
        num_samples_line = f"num_EEG_samples {num_samples}"
        write_order = [
            trial_date_line,
            trial_time_line,
            experimenter_line,
            comments_line,
            duration_line,
            sw_version_line,
            num_chans_line,
            sample_rate_line,
            samples_per_position_line,
            bytes_per_sample_line,
            num_samples_line,
            "data_start",
        ]

    header_bytes = "\r\n".join(write_order).encode("ascii")
    with open(filepath, "wb") as f:
        f.write(header_bytes)

    # write the data to the file
    if is_egf:
        data = np.asarray(lfp_single_unit_data).astype('<i2').tobytes()
    else:
        data = np.asarray(lfp_single_unit_data).astype('i1').tobytes()


    with open(filepath, 'rb+') as f:
        f.seek(0, 2)
        f.writelines([data, bytes('\r\ndata_end\r\n', 'utf-8')])



def intan_to_lfp_dicts(intan_data: dict) -> dict:
    """
    Collects all the data needed for an egf file
    from the intan data and returns a dictionary
    ready for writing to an egf file for every channel.

    IMPORTANT NOTE: This function only collects
    electrophysiology data from the
    'amplifier_data' key. It does not collect
    signals from auxiliary inputs.
    """

    lfp_ephys_data = intan_ephys_to_lfp_dict(intan_data)

    lfp_header = intan_to_lfp_header_dict(intan_data)

    return lfp_ephys_data, lfp_header


def intan_ephys_to_lfp_dict(intan_data: dict, egf=True) -> dict:

    amplifier_sample_rate = float(intan_data['frequency_parameters']['amplifier_sample_rate'])

    if egf:
        sample_rate = 4.8e3
    else:
        sample_rate = 250.0

    try:
        assert len(intan_data['amplifier_data']) == len(intan_data['amplifier_channels'])
    except AssertionError:
        raise ValueError('The number of amplifier channels does not match the number of custom channel names. This file may be corrupted.')

    lfp_ephys_data = dict()
    lfp_ephys_data['time'] = down_sample_timeseries(intan_data['t_amplifier'].flatten(), amplifier_sample_rate, sample_rate)
    for i in range(len(intan_data['amplifier_data'])):
        if intan_data['amplifier_data'][i].size > 1:
            lfp_ephys_data[intan_data["amplifier_channels"][i]["native_channel_name"]] = down_sample_timeseries(intan_data['amplifier_data'][i], amplifier_sample_rate, sample_rate)

    return lfp_ephys_data

def down_sample_timeseries(data: np.ndarray, sample_rate: float, new_sample_rate: float):
    """
    Downsample a timeseries.
    """
    try:
        assert type(data) == np.ndarray
    except:
        raise TypeError('data must be a numpy array')
    try:
        assert data.ndim == 1
    except:
        raise ValueError('data must be a 1D array')
    try:
        assert type(float(sample_rate)) == float
    except:
        raise TypeError('sample_rate must be a number')
    try:
        assert type(float(new_sample_rate)) == float
    except:
        raise TypeError('new_sample_rate must be a float')
    try:
        assert sample_rate > new_sample_rate
    except:
        raise ValueError('sample_rate must be greater than new_sample_rate')

    #Generate a
    skip_size = sample_rate / new_sample_rate

    #is this necessary?
    data = data.flatten()

    #Generate a list of floating points where the new
    # data would ideally be sampled from.
    subsample = np.arange(0, data.size, skip_size)
    #Find the nearest index value to the subsample.
    new_index = [int(round(i)) for i in subsample]

    if len(data) == new_index[-1]:
        new_index.pop()

    #Downsample the data.
    downsampled_data = data[new_index]

    # clip the data to the lower bound of
    # the expected size
    end = int(round(len(data) / (sample_rate / new_sample_rate) - 1))

    if len(downsampled_data) >= end:
        downsampled_data = downsampled_data[:end]
    else:
        raise ValueError('The data is not long enough to downsample.')


    return downsampled_data



def fir_hann(data, Fs, cutoff, n_taps=101, showresponse=0):

    # The Nyquist rate of the signal.
    nyq_rate = Fs / 2

    b = scipy.signal.firwin(n_taps, cutoff / nyq_rate, window='hann')

    a = 1.0
    # Use lfilter to filter x with the FIR filter.
    data = scipy.signal.lfilter(b, a, data)
    # data = scipy.signal.filtfilt(b, a, data)

    if showresponse == 1:
        w, h = scipy.signal.freqz(b, a, worN=8000)  # returns the requency response h, and the angular frequencies
        # w in radians/sec
        # w (radians/sec) * (1 cycle/2pi*radians) = Hz
        # f = w / (2 * np.pi)  # Hz

        plt.figure(figsize=(20, 15))
        plt.subplot(211)
        plt.semilogx((w / np.pi) * nyq_rate, np.abs(h), 'b')
        plt.xscale('log')
        plt.title('%s Filter Frequency Response')
        plt.xlabel('Frequency(Hz)')
        plt.ylabel('Gain [V/V]')
        plt.margins(0, 0.1)
        plt.grid(which='both', axis='both')
        plt.axvline(cutoff, color='green')

    return data, n_taps

"""
def notch_filt(data, Fs, band=10, freq=60, ripple=1, order=2, filter_type='butter', analog_filt=False,
               showresponse=0):
    '''# Required input defintions are as follows;
    # time:   Time between samples
    # band:   The bandwidth around the centerline freqency that you wish to filter
    # freq:   The centerline frequency to be filtered
    # ripple: The maximum passband ripple that is allowed in db
    # order:  The filter order.  For FIR notch filters this is best set to 2 or 3,
    #         IIR filters are best suited for high values of order.  This algorithm
    #         is hard coded to FIR filters
    # filter_type: 'butter', 'bessel', 'cheby1', 'cheby2', 'ellip'
    # data:         the data to be filtered'''

    cutoff = freq
    nyq = Fs / 2.0
    low = freq - band / 2.0
    high = freq + band / 2.0
    low = low / nyq
    high = high / nyq
    b, a =scipy.signal.iirfilter(order, [low, high], rp=ripple, btype='bandstop', analog=analog_filt, ftype=filter_type)

    filtered_data = np.array([])

    if len(data) != 0:
        if len(data.shape) > 1:  # lfilter is one dimensional so we need to perform for loop on multi-dimensional array
            # filtered_data = np.zeros((data.shape[0], data.shape[1]))
            filtered_data =scipy.signal.filtfilt(b, a, data, axis=1)
            # for channel_num in range(0, data.shape[0]):
            # filtered_data[channel_num,:] =scipy.signal.lfilter(b, a, data[channel_num,:])
            #   filtered_data[channel_num, :] =scipy.signal.filtfilt(b, a, data[channel_num, :])
        else:
            # filtered_data =scipy.signal.lfilter(b, a, data)
            filtered_data =scipy.signal.filtfilt(b, a, data)

    FType = ''
    if showresponse == 1:
        if filter_type == 'butter':
            FType = 'Butterworth'
        elif filter_type == 'cheby1':
            FType = 'Chebyshev I'
        elif filter_type == 'cheby2':
            FType = 'Chebyshev II'
        elif filter_type == 'ellip':
            FType = 'Cauer/Elliptic'
        elif filter_type == 'bessel':
            FType = 'Bessel/Thomson'

        if analog_filt == 1:
            mode = 'Analog'
        else:
            mode = 'Digital'

        if analog_filt is False:
            w, h =scipy.signal.freqz(b, a, worN=8000)  # returns the requency response h, and the normalized angular
            # frequencies w in radians/sample
            # w (radians/sample) * Fs (samples/sec) * (1 cycle/2pi*radians) = Hz
            f = Fs * w / (2 * np.pi)  # Hz
        else:
            w, h =scipy.signal.freqs(b, a, worN=8000)  # returns the requency response h, and the angular frequencies
            # w in radians/sec
            # w (radians/sec) * (1 cycle/2pi*radians) = Hz
            f = w / (2 * np.pi)  # Hz

        plt.figure(figsize=(20, 15))
        plt.subplot(211)
        plt.semilogx(f, np.abs(h), 'b')
        plt.xscale('log')
        plt.title('%s Filter Frequency Response (%s)' % (FType, mode))
        plt.xlabel('Frequency(Hz)')
        plt.ylabel('Gain [V/V]')
        plt.margins(0, 0.1)
        plt.grid(which='both', axis='both')
        plt.axvline(cutoff, color='green')

    return filtered_data

def iirfilt(bandtype, data, Fs, Wp, Ws=[], order=3, analog_val=False, automatic=0, Rp=3, As=60, filttype='butter',
            showresponse=0):
    '''Designs butterworth filter:
    Data is the data that you want filtered
    Fs is the sampling frequency (in Hz)
    Ws and Wp are stop and pass frequencies respectively (in Hz)

    Passband (Wp) : This is the frequency range which we desire to let the signal through with minimal attenuation.
    Stopband (Ws) : This is the frequency range which the signal should be attenuated.

    Digital: Ws is the normalized stop frequency where 1 is the nyquist freq (pi radians/sample in digital)
             Wp is the normalized pass frequency

    Analog: Ws is the stop frequency in (rads/sec)
            Wp is the pass frequency in (rads/sec)

    Analog is false as default, automatic being one has Python select the order for you. pass_atten is the minimal attenuation
    the pass band, stop_atten is the minimal attenuation in the stop band. Fs is the sample frequency of the signal in Hz.

    Rp = 0.1      # passband maximum loss (gpass)
    As = 60 stoppand min attenuation (gstop)


    filttype : str, optional
        The type of IIR filter to design:
        Butterworth : ‘butter’
        Chebyshev I : ‘cheby1’
        Chebyshev II : ‘cheby2’
        Cauer/elliptic: ‘ellip’
        Bessel/Thomson: ‘bessel’

    bandtype : {‘bandpass’, ‘lowpass’, ‘highpass’, ‘bandstop’}, optional
    '''

    cutoff = Wp

    if Ws != []:
        cutoff2 = Ws

    b, a = get_a_b(bandtype, Fs, Wp, Ws, order=order, Rp=Rp, As=As, analog_val=analog_val, filttype=filttype, automatic=automatic)

    if len(data) != 0:
        if len(data.shape) > 1:

            filtered_data = np.zeros((data.shape[0], data.shape[1]))
            filtered_data = scipy.signal.filtfilt(b, a, data, axis=1)
        else:
            filtered_data = scipy.signal.filtfilt(b, a, data)

    if showresponse == 1:  # set to 1 if you want to visualize the frequency response of the filter
        if filttype == 'butter':
            FType = 'Butterworth'
        elif filttype == 'cheby1':
            FType = 'Chebyshev I'
        elif filttype == 'cheby2':
            FType = 'Chebyshev II'
        elif filttype == 'ellip':
            FType = 'Cauer/Elliptic'
        elif filttype == 'bessel':
            FType = 'Bessel/Thomson'

        if analog_val:
            mode = 'Analog'
        else:
            mode = 'Digital'

        if not analog_val:
            w, h = scipy.signal.freqz(b, a, worN=8000)  # returns the requency response h, and the normalized angular
            # frequencies w in radians/sample
            # w (radians/sample) * Fs (samples/sec) * (1 cycle/2pi*radians) = Hz
            f = Fs * w / (2 * np.pi)  # Hz
        else:
            w, h = scipy.signal.freqs(b, a, worN=8000)  # returns the requency response h,
            # and the angular frequencies w in radians/sec
            # w (radians/sec) * (1 cycle/2pi*radians) = Hz
            f = w / (2 * np.pi)  # Hz

        plt.figure(figsize=(10, 5))
        plt.semilogx(f, np.abs(h), 'b')
        plt.xscale('log')

        if 'cutoff2' in locals():
            plt.title('%s Bandpass Filter Frequency Response (Order = %s, Wp=%s (Hz), Ws =%s (Hz))'
                      % (FType, order, cutoff, cutoff2))
        else:
            plt.title('%s Lowpass Filter Frequency Response (Order = %s, Wp=%s (Hz))'
                      % (FType, order, cutoff))

        plt.xlabel('Frequency(Hz)')
        plt.ylabel('Gain [V/V]')
        plt.margins(0, 0.1)
        plt.grid(which='both', axis='both')
        plt.axvline(cutoff, color='green')
        if 'cutoff2' in locals():
            plt.axvline(cutoff2, color='green')
            # plt.plot(cutoff, 0.5*np.sqrt(2), 'ko') # cutoff frequency
        plt.show()
    if len(data) != 0:
        return filtered_data

def get_a_b(bandtype, Fs, Wp, Ws, order=3, Rp=3, As=60, analog_val=False, filttype='butter', automatic=0):

    stop_amp = 1.5
    stop_amp2 = 1.4

    if not analog_val:  # need to convert the Ws and Wp to have the units of pi radians/sample
        # this is for digital filters
        if bandtype in ['low', 'high']:
            Wp = Wp / (Fs / 2)  # converting to fraction of nyquist frequency

            Ws = Wp * stop_amp

        elif bandtype == 'band':
            Wp = Wp / (Fs / 2)  # converting to fraction of nyquist frequency
            Wp2 = Wp / stop_amp2

            Ws = Ws / (Fs / 2)  # converting to fraction of nyquist frequency
            Ws2 = Ws * stop_amp2

    else:  # need to convert the Ws and Wp to have the units of radians/sec
        # this is for analog filters
        if bandtype in ['low', 'high']:
            Wp = 2 * np.pi * Wp

            Ws = Wp * stop_amp

        elif bandtype == 'band':
            Wp = 2 * np.pi * Wp
            Wp2 = Wp / stop_amp2

            Ws = 2 * np.pi * Ws
            Ws2 = Ws * stop_amp2

    if automatic == 1:
        if bandtype in ['low', 'high']:
            b, a = scipy.signal.iirdesign(wp=Wp, ws=Ws, gpass=Rp, gstop=As, analog=analog_val, ftype=filttype)
        elif bandtype == 'band':
            b, a = scipy.signal.iirdesign(wp=[Wp, Ws], ws=[Wp2, Ws2], gpass=Rp, gstop=As, analog=analog_val, ftype=filttype)
    else:
        if bandtype in ['low', 'high']:
            if filttype == 'cheby1' or 'cheby2' or 'ellip':
                b, a = scipy.signal.iirfilter(order, Wp, rp=Rp, rs=As, btype=bandtype, analog=analog_val, ftype=filttype)
            else:
                b, a = scipy.signal.iirfilter(order, Wp, btype=bandtype, analog=analog_val, ftype=filttype)
        elif bandtype == 'band':
            if filttype == 'cheby1' or 'cheby2' or 'ellip':
                b, a = scipy.signal.iirfilter(order, [Wp, Ws], rp=Rp, rs=As, btype=bandtype, analog=analog_val,
                                        ftype=filttype)
            else:
                b, a = scipy.signal.iirfilter(order, [Wp, Ws], btype=bandtype, analog=analog_val, ftype=filttype)

    return b, a
"""

def get_set_header(set_filename):
    with open(set_filename, 'r+') as f:
        header = ''
        for line in f:
            header += line
            if 'sw_version' in line:
                break
    return header


def write_faux_set_file(intan_header_dict, session_name, output_dir, duration, channel_gains=None):
    set_filepath = os.path.join(output_dir, session_name + '.set')

    # Derive timing information from session name if possible
    trial_date = datetime.datetime.now().strftime('%A, %d %b %Y')
    trial_time = datetime.datetime.now().strftime('%H:%M:%S')
    import re
    date_match = re.match(r'(\d{4})(\d{2})(\d{2})', session_name)
    if date_match:
        y, m, d = date_match.groups()
        try:
            dt = datetime.datetime(int(y), int(m), int(d))
            trial_date = dt.strftime('%A, %d %b %Y')
        except Exception:
            pass
    time_match = re.search(r'(\d{2})(\d{2})(?:\d{2})?$', session_name)
    if time_match:
        hh, mm = time_match.groups()[:2]
        trial_time = f"{hh}:{mm}:00"

    duration_sec = int(round(float(duration)))
    eeg_samples = duration_sec * 250  # matches sample_rate 250.0 hz

    # Header block matching expected Tint-style set format
    header_lines = [
        f"trial_date {trial_date}",
        f"trial_time {trial_time}",
        "experimenter Abid",
        "comments ",
        f"duration {duration_sec}",
        "sw_version 1.2.2.16",
        "num_chans 1",
        "sample_rate 250.0 hz",
        "EEG_samples_per_position 5",
        "bytes_per_sample 1",
        f"num_EEG_samples {eeg_samples}",
        "data_start",
    ]

    # Fields needed by bits2uV()
    ADC_fullscale_mv = "ADC_fullscale_mv 1500"
    gains = []
    eeg_ch_map = []
    save_eeg = []
    default_gain = 192  # legacy value when no per-channel gains are given (NOT a correct uV scaling)
    for idx, _ in enumerate(intan_header_dict['channels']):
        g = default_gain if channel_gains is None else int(channel_gains[idx])
        gains.append(f"gain_ch_{idx} {g}")
        eeg_ch_id = idx + 1
        eeg_ch_map.append(f"EEG_ch_{eeg_ch_id} {eeg_ch_id}")
        save_eeg.append(f"saveEEG_ch_{eeg_ch_id} 1")

    footer = "This is a faux set file created by the hfoGUI software."

    # Assemble file with CRLF line endings to mirror Tint output
    body = header_lines + [ADC_fullscale_mv] + gains + eeg_ch_map + save_eeg + [footer]
    content = "\r\n".join(body) + "\r\n"

    with open(set_filepath, 'w+', encoding='cp1252', newline='') as f:
        f.write(content)

def intan_to_lfp_header_dict(intan_data: dict, egf=True) -> dict:
    """
    """
    lfp_header = dict()
    lfp_header['date'] = 'UNKNOWN'
    lfp_header['time'] = 'UNKNOWN'
    lfp_header['experimenter'] = 'UNKNOWN'
    lfp_header['comments'] = 'UNKNOWN'
    lfp_header['duration'] = 'UNKNOWN'
    lfp_header['version'] = 'UNKNOWN'
    if egf:
        lfp_header['sample_rate'] = 4.8e3
    else: #(if eeg)
        lfp_header['sample_rate'] = 250.0 #TODO: Check this

    for key in intan_data['frequency_parameters'].keys():
        lfp_header[key] = intan_data['frequency_parameters'][key]
    lfp_header['channels'] = [intan_data['amplifier_channels'][i]['native_channel_name'] for i in range(len(intan_data['amplifier_channels']))]

    return lfp_header


def get_set_header(set_filename):
    with open(set_filename, 'r+') as f:
        header = ''
        for line in f:
            header += line
            if 'sw_version' in line:
                break
    return header

def intan_scalar():
    """returns the scalar value that can be element-wise multiplied to the data
    to convert from bits to micro-volts"""
    Vswing = 2.45
    bit_range = 2 ** 16  # it's 16 bit system
    gain = 192  # V/V, listed in the intan chip's datasheet
    return (1e6) * (Vswing) / (bit_range * gain)