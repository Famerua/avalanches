import numpy as np
from scipy.io import loadmat
from scipy.integrate import trapezoid
from scipy.signal import butter, filtfilt, welch
import pandas as pd


def read_signal(data_path, signal_type = 'lfp', sampling_rate = 500):
    data = loadmat(data_path)
    signal = data[signal_type]
    num_channels, num_timepoints = signal.shape
    if num_channels > num_timepoints:
        signal = signal.T  
        num_channels, num_timepoints = signal.shape

    length_time=num_timepoints/sampling_rate
    minutes = int(length_time // 60)
    seconds = int(length_time % 60)

    #dict_keys(['__header__', '__version__', '__globals__', 'lfp', 
    # 'channel_names', 'channel_ids', 'file_origin', 'connector_ID', 
    # 'connector_pinID', 'nev_dig_factor', 'nb_sorted_units', 
    # 'nev_hi_freq_order', 'nev_hi_freq_type', 'nev_lo_freq_order', 
    # 'nev_lo_freq_type', 'nsx_hi_freq_order', 'nsx_lo_freq_order', 
    # 'nsx_hi_freq_type', 'nsx_lo_freq_type', 'description', 'nsx', 
    # 'Electrode_ID', 'NSP_ID', 'within_NSP_electrode_ID', 'Array_ID', 
    # 'within_array_electrode_ID', 'cortical_area', 'schematic_X_position',
    # 'schematic_Y_position'])

    data_description =  {k: v for k, v in data.items() if k != signal_type}



    print(f"Reading {data_path}")
    print(f"Number of Channels: {num_channels}")
    print(f"Number of timepoints: {num_timepoints}")
    print(f"Recording length: {minutes} min {seconds} sec")

    return signal, data_description
    


def high_pass_filter(signal, cutoff_freq, filter_order = 3, sfreq = 500):
    # normalised cutoff = Cutoff ÷ Nyquist
    # Nyquist frequency is half the sampling frequency
    signal = np.asarray(signal)
    if signal.ndim != 2:
        raise ValueError(
            "high_pass_filter expects a 2D array with shape (n_channels, n_samples). "
            "For one electrode use high_pass_filter_single."
        )

    b, a = butter(filter_order, cutoff_freq / (sfreq / 2), btype='highpass')
    signal_filtered = np.array([filtfilt(b, a, signal[ch,:]) for ch in range(signal.shape[0])])

    return signal_filtered


def high_pass_filter_single(signal, cutoff_freq, filter_order = 3, sfreq = 500):
    """High-pass filter for a single electrode (1D array)."""
    signal = np.asarray(signal)
    if signal.ndim != 1:
        raise ValueError(
            "high_pass_filter_single expects a 1D array with shape (n_samples)."
        )

    b, a = butter(filter_order, cutoff_freq / (sfreq / 2), btype='highpass')
    signal_filtered = filtfilt(b, a, signal)

    return signal_filtered



def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low, high = lowcut / nyq, highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def bandpass_filter(data, lowcut, highcut, fs, order=4):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    return filtfilt(b, a, data, axis=-1)

def exclude_sleep_states(lfp, fs, win_size=2.0, step_size=1.0, slow_band=(1, 10)):
    """
    Exclude sleep periods from LFP data based on slow-wave dominance.

    Parameters
    ----------
    lfp : ndarray
        LFP data of shape (n_channels, n_timesteps)
    fs : float
        Sampling frequency (Hz)
    win_size : float
        Window length in seconds (default 2 s)
    step_size : float
        Step size between windows in seconds (default 1 s)
    slow_band : tuple
        Frequency range for slow-wave activity (default 1–10 Hz)

    Returns
    -------
    lfp_awake : ndarray
        LFP with sleep segments substituted by awaked means
    mask_awake : ndarray
        Boolean mask of awake time points (True = awake, False = sleep)
    """

    n_chan, n_t = lfp.shape
    win_samples = int(win_size * fs)
    step_samples = int(step_size * fs)

    # Sliding window indices
    starts = np.arange(0, n_t - win_samples + 1, step_samples)
    
    sleep_mask = np.zeros(len(starts), dtype=bool)
    
    for i, start in enumerate(starts):
        end = start + win_samples
        segment = lfp[:, start:end]
        
        # Compute power spectra using Welch method
        freqs, psd = welch(segment, fs=fs, nperseg=win_samples, axis=-1)
        
        # Total power and slow-wave power
        total_power = trapezoid(psd, freqs, axis=-1)
        slow_mask = (freqs >= slow_band[0]) & (freqs <= slow_band[1])
        slow_power = trapezoid(psd[:, slow_mask], freqs[slow_mask], axis=-1)
        
        # Fraction of power in slow band
        frac_slow = slow_power / total_power
        
        # Channels with >90% power in 1–10 Hz
        slow_channels = frac_slow > 0.9
        
        # If >50% of channels are slow-wave dominant → mark as sleep
        if np.mean(slow_channels) > 0.5:
            sleep_mask[i] = True

    # Create continuous mask for all time points
    awake_mask = np.ones(n_t, dtype=bool)
    for i, start in enumerate(starts):
        if sleep_mask[i]:
            end = start + win_samples
            awake_mask[start:end] = False

    # Apply mask to LFP
    means = np.mean(lfp[:, awake_mask], axis=1)
    stds = np.std(lfp[:, awake_mask], axis=1)

    lfp_awake = np.copy(lfp)

    lfp_awake[:, ~awake_mask] = means[:, np.newaxis]
    
    print(f"Removed {(~awake_mask).mean()*100:.1f}% of the data (sleep periods).")

    return lfp_awake, awake_mask, means, stds


def exclude_sleep_states_single(signal, fs, win_size=2.0, step_size=1.0, slow_band=(1, 10)):
    """
    Exclude sleep periods from a single-channel LFP signal based on slow-wave dominance.

    Parameters
    ----------
    signal : ndarray
        1D LFP data of shape (n_timesteps,)
    fs : float
        Sampling frequency (Hz)
    win_size : float
        Window length in seconds (default 2 s)
    step_size : float
        Step size between windows in seconds (default 1 s)
    slow_band : tuple
        Frequency range for slow-wave activity (default 1–10 Hz)

    Returns
    -------
    signal_awake : ndarray
        Signal with sleep segments substituted by awake mean
    awake_mask : ndarray
        Boolean mask of awake time points (True = awake, False = sleep)
    mean_awake : float
        Mean value over awake time points
    std_awake : float
        Standard deviation over awake time points
    """
    signal = np.asarray(signal)
    if signal.ndim != 1:
        raise ValueError(
            "exclude_sleep_states_single expects a 1D array with shape (n_samples)."
        )

    n_t = signal.shape[0]
    win_samples = int(win_size * fs)
    step_samples = int(step_size * fs)

    if win_samples <= 0 or step_samples <= 0:
        raise ValueError("win_size and step_size must produce positive sample counts.")
    if win_samples > n_t:
        raise ValueError("win_size is too large for the provided signal length.")

    starts = np.arange(0, n_t - win_samples + 1, step_samples)
    sleep_mask = np.zeros(len(starts), dtype=bool)

    for i, start in enumerate(starts):
        end = start + win_samples
        segment = signal[start:end]

        freqs, psd = welch(segment, fs=fs, nperseg=win_samples, axis=-1)

        total_power = trapezoid(psd, freqs, axis=-1)
        slow_mask = (freqs >= slow_band[0]) & (freqs <= slow_band[1])
        slow_power = trapezoid(psd[slow_mask], freqs[slow_mask], axis=-1)

        frac_slow = slow_power / total_power
        if frac_slow > 0.9:
            sleep_mask[i] = True

    awake_mask = np.ones(n_t, dtype=bool)
    for i, start in enumerate(starts):
        if sleep_mask[i]:
            end = start + win_samples
            awake_mask[start:end] = False

    if np.any(awake_mask):
        mean_awake = float(np.mean(signal[awake_mask]))
        std_awake = float(np.std(signal[awake_mask]))
    else:
        mean_awake = float(np.mean(signal))
        std_awake = float(np.std(signal))

    signal_awake = np.copy(signal)
    signal_awake[~awake_mask] = mean_awake

    print(f"Removed {(~awake_mask).mean()*100:.1f}% of the data (sleep periods).")

    return signal_awake, awake_mask, mean_awake, std_awake



import numpy as np

def split_multichannel_lfp_by_eye_state(signal, sfreq, path_to_epochs):
    """
    Split a multi-channel LFP signal into open-eye and closed-eye versions,
    replacing non-relevant segments with the mean of the relevant state.
    

    Returns
    -------
    open_signal_with_mean : np.ndarray
        Shape (n_channels, n_timesteps); open-eye periods preserved,
        closed-eye replaced with open mean (per channel)
    closed_signal_with_mean : np.ndarray
        Shape (n_channels, n_timesteps); closed-eye periods preserved,
        open-eye replaced with closed mean (per channel)
    stats : dict
        {
          'open': {'mean': np.ndarray of shape (n_channels,), 'sd': np.ndarray of shape (n_channels,)},
          'closed': {'mean': ..., 'sd': ...}
        }
    """
    n_channels, n_samples = signal.shape
    eye_data = pd.read_csv(path_to_epochs)
    open_states = eye_data[eye_data['state'] == 'Open_eyes']
    closed_states = eye_data[eye_data['state'] == 'Closed_eyes']

    eyes_open_start = list(open_states['t_start'])
    eyes_open_end = list(open_states['t_stop'])
    eyes_closed_start = list(closed_states['t_start']) 
    eyes_closed_end = list(closed_states['t_stop'])

    # Create boolean masks (same for all channels)
    open_mask = np.zeros(n_samples, dtype=bool)
    closed_mask = np.zeros(n_samples, dtype=bool)

    # Convert time windows (in seconds) to sample indices
    for s, e in zip(eyes_open_start, eyes_open_end):
        open_mask[int(s * sfreq):int(e * sfreq)] = True
    for s, e in zip(eyes_closed_start, eyes_closed_end):
        closed_mask[int(s * sfreq):int(e * sfreq)] = True

    # Compute per-channel means and stds
    open_means = np.mean(signal[:, open_mask], axis=1)
    open_sds = np.std(signal[:, open_mask], axis=1)
    closed_means = np.mean(signal[:, closed_mask], axis=1)
    closed_sds = np.std(signal[:, closed_mask], axis=1)

    # Create output arrays
    open_signal_with_mean = np.copy(signal)
    closed_signal_with_mean = np.copy(signal)

    # Replace non-relevant segments with per-channel mean
    open_signal_with_mean[:, ~open_mask] = open_means[:, np.newaxis]
    closed_signal_with_mean[:, ~closed_mask] = closed_means[:, np.newaxis]

    stats = {
        'open': {'mean': open_means, 'sd': open_sds},
        'closed': {'mean': closed_means, 'sd': closed_sds}
    }

    return open_signal_with_mean, closed_signal_with_mean, stats

