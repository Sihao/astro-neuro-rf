import numpy as np
from scipy.io.wavfile import read
import os
from sklearn.model_selection import train_test_split

import plotting
from file_handling import read_merged_cfus
from utils import get_compressed_psd, decompose_strf, resample_pca, trim_audio, compute_cosine_similarity
import matplotlib.pyplot as plt
import re
from scipy.io import savemat
from scipy.ndimage import gaussian_filter
np.random.seed(42)

plt.switch_backend('TkAgg')

# Load cfuf
wd = '/mnt/bronknas/Sihao/astro/concatenated/AQuA_outputs/'
cfu_dir = os.path.join(wd, 'CFU_outputs_all/20250705_1812/')
# Look for files with 'merged_cfu_outputs.h5' in the name
merged_cfu_name_pattern = 'merged_cfu_outputs.h5'

dir_content = os.listdir(cfu_dir)
merged_cfu_output_files = []
for file in dir_content:
    if re.search(merged_cfu_name_pattern, file):
        merged_cfu_output_files.append(file)
exp_dir = ('/').join(wd.split('/')[:-1])
exp_dir = os.path.join(exp_dir, 'MNE_inputs')
# Create output directory if it doesn't exist
if not os.path.exists(exp_dir):
    os.makedirs(exp_dir)

# Load hdf5 file
for file in merged_cfu_output_files:
    merged_cfu_output_path = os.path.join(cfu_dir, file)
    cfu_occurences, cfu_traces, cfu_footprints, fs = read_merged_cfus(merged_cfu_output_path)

    n_trials, n_frames, n_cfus = cfu_traces.shape

    # from plotting import plot_cfu_joy
    # fig, ax = plot_cfu_joy(cfu_occurences, fs=fs)
    # fig.show()

    # Read wav file
    wav_path = '/mnt/bronknas/Sihao/steadman2020/SihaoMNE/20241022/Silence_Onset_01-03.wav'
    wav_fs, waveform = read(wav_path)

    # Trim audio to match cfu traces
    n_pre = 15 # Deepinterpolation frames used
    framerate = fs

    waveform = trim_audio(waveform, wav_fs, n_pre, framerate, n_frames)

    # Compute STRF
    n_bins = 28
    f, t, Sxx_compressed_dB = get_compressed_psd(waveform, wav_fs, low_cut=45e3, high_cut=110e3, n_bins=n_bins, percentile=95)
    n_components = 128
    n_lags = 28
    print('Temporal Extent of STRF:', t[n_lags-1] - t[0], 's')

    pca_data, pca_input, pca = decompose_strf(Sxx_compressed_dB, n_lags=n_lags, n_components=n_components)

    # The temporal resolution is given by the segment length used in the PSD computation since that is
    # the resolution used as the PCA input.
    psd_t = t[:n_lags]

    # Remove first n_lags from t to match pca_data shape
    t = t[n_lags:]

    # Make PCA reconstruction of STRF
    pca_recon = np.dot(pca_data, pca.components_)
    # Reshape pca_recon to match Sxx_compressed_dB shape
    pca_recon = pca_recon[:, :n_bins].T

    # Find idx for time closest to 21.271s and 22.691s
    time_idx_21 = np.argmin(np.abs(t - 21.271))
    time_idx_22 = np.argmin(np.abs(t - 22.460))

    # Find idx for frequency closest to 50kHz and 80 kHz
    freq_idx_50k = np.argmin(np.abs(f - 50e3))
    freq_idx_80k = np.argmin(np.abs(f - 80e3))

    # PLot comparison between original and PCA projection
    fig_recon, ax_recon = plotting.plot_reconstruction_comparison(Sxx_compressed_dB[freq_idx_50k:freq_idx_80k, time_idx_21:time_idx_22],
                                                                  pca_recon[freq_idx_50k:freq_idx_80k, time_idx_21-n_lags:time_idx_22-n_lags],
                                                                  f[freq_idx_50k:freq_idx_80k],
                                                                  t[time_idx_21:time_idx_22],
                                                                  figsize=(3.2, 2.3)
                                                                  )
    # Save as pdf
    output_path_recon = os.path.join(exp_dir, file.replace('.h5', '_reconstruction_comparison.pdf'))
    fig_recon.savefig(output_path_recon)

    plt.close(fig_recon)


    # Downsample pca_data to match cfu_traces
    downsampled_n_frames = cfu_occurences.shape[1]
    downsampled_pca_data, resampled_t = resample_pca(pca_data, t, framerate, downsampled_n_frames)

    downsampled_pca_data_shift, _ = resample_pca(pca_data, t, framerate, downsampled_n_frames, shift=n_lags)

    # # Reconstruct original Sxx with components
    # reconstructed_Sxx = np.zeros_like(pca_input.T)
    # for comp in range(n_components):
    #     reconstructed_Sxx += np.outer(pca_data[:, comp], pca.components_[comp, :])

    # # Average across trials
    rasters_input = np.mean(cfu_occurences, axis=0)
    # rasters_input = cfu_occurences

    # Output matlab struct with tiled_pca_input and rasters_input
    # Separate file for each cfu in rasters_input (last dim)
    for cfu in range(rasters_input.shape[-1]):
        # Get the rasters for this cfu
        rasters_input_cfu = rasters_input[:, cfu]
        # skip if total number of occurences is less than 30 for some reason
        total_occurences = np.sum(cfu_occurences[:, :, cfu])
        if total_occurences < 30:
            print(f'Skipping cfu {cfu} with total occurences {total_occurences}')
            continue

        # Convolve with kernel to account for a bit of timing mismatch [0.25 0.5 1 0.5 0.25]
        kernel = np.array([np.e * 0, 1, np.e * 0])
        rasters_input_cfu = np.convolve(rasters_input_cfu, kernel, mode='same')

        # Output rasterplot to pdf
        fig_raster, ax_raster = plotting.rasterplot(cfu_occurences[:, :, cfu], framerate=fs, figsize=(2.3, 1.126))
        exp_name = '_'.join(file.split('/')[-1].split('_')[0:2])
        raster_dir = os.path.join(exp_dir, 'rasterplots')
        if not os.path.exists(raster_dir):
            os.makedirs(raster_dir)
        fig_raster.suptitle(f'{exp_name}, unit: {cfu}')
        fig_raster.savefig(os.path.join(raster_dir, file.replace('.h5', f'_rasterplot_cfu_{cfu}.pdf')))

        # Plot corresponding mean cfu activity
        fig_mean_cfu, ax_mean_cfu = plotting.plot_trace(rasters_input_cfu, fs=fs, title=f'{exp_name}, unit: {cfu}')
        fig_mean_cfu.savefig(os.path.join(raster_dir, file.replace('.h5', f'_mean_cfu_trace_{cfu}.pdf')))

        # Close figure objects
        plt.close(fig_raster)
        plt.close(fig_mean_cfu)

        # # Explicitly make dimension 1 X Nt
        # rasters_input_cfu = rasters_input_cfu.reshape(-1, 1)


        # Find times with no event (< 30% of activity values), set to 0
        non_event_time_idx = np.where(rasters_input_cfu <= np.percentile(rasters_input_cfu, 30))[0]
        rasters_input_cfu[non_event_time_idx] = 0
        # Find times with event
        event_time_idx = np.where(rasters_input_cfu > 0)[0]
        # Sample equal number of random times from times without event
        # non_event_time_idx = np.where(rasters_input_cfu < 0.05)[0]
        # Actually set raster to 0 for non-event times
        n_event_times = len(event_time_idx)

        n_non_event_times = len(non_event_time_idx)
        n_sample_times = min(n_event_times, n_non_event_times)

        # Randomly sample N x n_sample_times from non_event_times and same number from event_times
        non_event_time_idx = np.random.choice(non_event_time_idx, n_sample_times, replace=False)
        event_time_idx = np.random.choice(event_time_idx, n_sample_times, replace=False)

        # Create ones of length event_time_idx
        event_times = rasters_input_cfu[event_time_idx]
        pca_at_event_times = downsampled_pca_data[event_time_idx, :]
        pca_at_event_times_shift = downsampled_pca_data_shift[event_time_idx, :]
        # Duplicate event_times to match added pca vectors included by shift
        event_times_final = np.concatenate((event_times, event_times), axis=0)
        pca_final = np.concatenate((pca_at_event_times, pca_at_event_times_shift), axis=0)

        # Create zeros of length non_event_times
        non_event_times = np.zeros(len(non_event_time_idx))
        pca_at_non_event_times = downsampled_pca_data[non_event_time_idx, :]
        pca_at_non_event_times_shift = downsampled_pca_data_shift[non_event_time_idx, :]
        # Duplicate non_event_times to match added pca vectors included by shift
        non_event_times_final = np.concatenate((non_event_times, non_event_times), axis=0)
        pca_final_non = np.concatenate((pca_at_non_event_times, pca_at_non_event_times_shift), axis=0)

        # Train-test split separately for event and non-event times
        # raster_train, raster_test, pca_train, pca_test = train_test_split(event_times, pca_at_event_times, test_size=0.25, random_state=42)
        # raster_train_non, raster_test_non, pca_train_non, pca_test_non = train_test_split(non_event_times, pca_at_non_event_times, test_size=0.25, random_state=42)
        raster_train, raster_test, pca_train, pca_test = train_test_split(event_times_final, pca_final, test_size=0.2, random_state=42)
        raster_train_non, raster_test_non, pca_train_non, pca_test_non = train_test_split(non_event_times_final, pca_final_non, test_size=0.2, random_state=42)

        # Combine event and non-event times
        raster_train = np.concatenate((raster_train, raster_train_non))
        raster_test = np.concatenate((raster_test, raster_test_non))
        pca_train = np.concatenate((pca_train, pca_train_non))
        pca_test = np.concatenate((pca_test, pca_test_non))

        # Shuffle the data
        shuffle_idx_train = np.arange(len(raster_train))
        np.random.shuffle(shuffle_idx_train)
        raster_train = raster_train[shuffle_idx_train]
        pca_train = pca_train[shuffle_idx_train, :]

        shuffle_idx_test = np.arange(len(raster_test))
        np.random.shuffle(shuffle_idx_test)
        raster_test = raster_test[shuffle_idx_test]
        pca_test = pca_test[shuffle_idx_test, :]

        # Save to file
        # output_path_cfu = os.path.join(exp_dir, file.replace('.h5', f'_MLP_input_cfu_{cfu}.mat'))
        # savemat(output_path_cfu, {'resp_train': raster_train.T,
        #                           'resp_test': raster_test.T,
        #                           'stim_train': pca_train,
        #                           'stim_test': pca_test,
        #                           'freqs': f,
        #                           'n_lags': n_lags,
        #                           'times': psd_t,
        #                           'pca_components': pca.components_,
        #                           'cfu_occurences': cfu_occurences[:, :, cfu],
        #                           }
        #         )
