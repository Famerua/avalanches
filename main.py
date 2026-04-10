from avalanches_project.code.utils.signal_preprocessing import (
    read_signal,
    high_pass_filter,
    exclude_sleep_states,
    split_multichannel_lfp_by_eye_state,
)

def process():
    sfreq = 500
    base_dt = 2
    num_chan = 64
    sigma = 3
    delta_ts = [2, 4, 8, 16, 32]

    file_path = "data/L_RF_260617/LFP/NSP1_array1_LFP.mat"

    signal, data_descr = read_signal(
        file_path,
        signal_type="lfp",
        sampling_rate=sfreq,
    )

    filteres_signal = high_pass_filter(signal, 1.5, filter_order=3, sfreq=sfreq)
    lfp_awake, awake_mask, awake_means, awake_stds = exclude_sleep_states(signal, sfreq)

    print(signal.shape)
    print(filteres_signal.shape)
    print(lfp_awake.shape)

process()