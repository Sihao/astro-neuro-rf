from file_handling import read_merged_cfus
import numpy as np
import matplotlib.pyplot as plt
import os
import seaborn as sns
from plotting import plot_cfu_joy, plot_footprints, plot_principle_angle_distributions
from utils import get_compressed_psd, decompose_strf
from scipy.io.wavfile import read

# Set to Agg to avoid GUI
plt.switch_backend('TkAgg')

# Set working directory containing AQuA CFU outputs for microdomain recordings
wd = '/mnt/bronknas/Sihao/astro/concatenated/zoomed_unprocessed/AQuA_outputs/CFU_outputs_all/20250705_1523/'
merged_cfu_output_file = '20211005_FOV4_concatenated_reps=10_AQuA2_evt1.mat_merged_cfu_outputs.h5'
merged_cfu_output_path = os.path.join(wd, merged_cfu_output_file)

cfu_occurences, cfu_traces, cfu_footprints, fs = read_merged_cfus(merged_cfu_output_path)

n_trials, n_frames, n_cfus = cfu_traces.shape

fig_joy, ax_joy = plot_cfu_joy(cfu_traces, trial_to_plot=7, fs=fs)
fig_joy.savefig(os.path.join(wd, 'cfu_joy_plot.pdf'), bbox_inches='tight')

# Plot footprints overlaid on standard deviation image
im_path = '/mnt/bronknas/Sihao/astro/concatenated/zoomed_unprocessed/STD_20211005_FOV4_concatenated_reps=10.png'
im = plt.imread(im_path)
# Cut 5 pixels of all edges
im = im[5:-5, 5:-5]

fig_footprints, ax_footprints = plot_footprints(cfu_footprints, im, title='CFU Footprints Overlay')
fig_footprints.savefig(os.path.join(wd, 'cfu_footprints_overlay.pdf'), bbox_inches='tight')

# Plot correlation between CFU traces
fig_corr, ax_corr = plt.subplots(figsize=(1.618, 1.618))
# Take first trial only
cfu_traces_sub = cfu_traces[7, :, :]
# Only plot upper triangle, no diagonal, no colorbar
sns.heatmap(np.abs(np.corrcoef(cfu_traces_sub.T)), ax=ax_corr, cmap='viridis', square=True, cbar=False,
              xticklabels=[1,2,3,4,5], yticklabels=[1,2,3,4,5], mask=np.triu(np.ones_like(np.corrcoef(cfu_traces_sub.T)), k=0),
              annot=True, fmt='.1f', annot_kws={"size": 8})

fig_corr.savefig(os.path.join(wd, 'cfu_trace_correlation.pdf'), bbox_inches='tight')

# Collate all cfu combinations for all trials and all files in wd
# list hdf5 files in wd
hdf5_files = [f for f in os.listdir(wd) if f.endswith('.h5')]

cor_coeff_all = []
for file in hdf5_files:
    merged_cfu_output_path = os.path.join(wd, file)
    cfu_occurences, cfu_traces, cfu_footprints, fs = read_merged_cfus(merged_cfu_output_path)

    n_trials, n_frames, n_cfus = cfu_traces.shape
    print(n_cfus)
    if n_cfus < 2:
        # Skip trials with less than 2 CFUs
        continue
    for trial in range(n_trials):

        cfu_traces_sub = cfu_traces[trial, :, :]
        # Get absolute correlation coefficients for this trial, minus the diagonal and upper triangle
        # and append to cor_coeff_all
        corr_coeffs = np.abs(np.corrcoef(cfu_traces_sub.T))
        # Mask the upper triangle and diagonal
        mask = np.triu(np.ones_like(corr_coeffs), k=0)
        corr_coeffs_masked = corr_coeffs.copy()[~mask.astype(bool)]

        # Append to cor_coeff_all
        if corr_coeffs_masked.size > 0:
            # Only append if there are valid correlation coefficients
            # Flatten the masked array and remove NaNs
            corr_coeffs_masked = corr_coeffs_masked[~np.isnan(corr_coeffs_masked)]
            cor_coeff_all.extend(corr_coeffs_masked)

# Plot histogram of correlation coefficients
fig_hist, ax_hist = plt.subplots(figsize=(1.618 * 1.2, 1.618 ))
sns.histplot(cor_coeff_all, ax=ax_hist, bins=10, kde=False)
ax_hist.set_xlabel('Correlation Coefficient')
ax_hist.set_ylabel('Count')
fig_hist.tight_layout()
fig_hist.savefig(os.path.join(wd, 'cfu_trace_correlation_histogram.pdf'), bbox_inches='tight')

#
# # get collated strfs
# from scipy.io import loadmat
# strf_path = '/mnt/bronknas/Sihao/astro/concatenated/zoomed_unprocessed/AQuA_outputs/MNE_outputs/analysis_outputs/collated_strfs.mat'
# strf_data = loadmat(strf_path)
# # Extract the STRFs from the data
# pos_strfs = [strf['strf'][0] for strf in strf_data['pos_strfs']]
# neg_strfs = [strf['strf'][0] for strf in strf_data['neg_strfs']]
# h_strfs = [strf['strf'][0] for strf in strf_data['h_strfs']]
# # Flatten the STRFs for UMAP
# pos_strfs_flat = [strf.flatten() for strf in pos_strfs]
# neg_strfs_flat = [strf.flatten() for strf in neg_strfs]
# h_strfs_flat = [strf.flatten() for strf in h_strfs]
# # Combine all STRFs
# strf_data_flat = {
#     'pos_strfs_flat': pos_strfs_flat,
#     'neg_strfs_flat': neg_strfs_flat,
#     'h_strfs_flat': h_strfs_flat
# }
# # plot grid
# fig_strfs, axs_strfs = plt.subplots(1, 10, figsize=(1.618 * 5.5, 1.618))
#
# axs_strfs = axs_strfs.flatten()
# # Plot the STRFs
# for i, strf in enumerate(pos_strfs[:10]):
#     # Normalize the STRF such that median is 0 and max is 1
#     axs_strfs[i].imshow(strf, aspect='auto', cmap='viridis', interpolation='bicubic')
#     # Make square
#     axs_strfs[i].set_aspect('equal')
#     axs_strfs[i].axis('off')
#     # invert y-axis
#     axs_strfs[i].invert_yaxis()
#
# # Compute subspace angles with full astro strfs
# from scipy.linalg import subspace_angles, qr
# astro_strf_file = '/mnt/bronknas/Sihao/astro/concatenated/AQuA_outputs/MNE_outputs/analysis_outputs/collated_strfs.mat'
# astro_strf_data = loadmat(astro_strf_file)
# astro_pos_strfs = [strf['strf'][0] for strf in astro_strf_data['pos_strfs']]
# astro_neg_strfs = [strf['strf'][0] for strf in astro_strf_data['neg_strfs']]
# astro_h_strfs = [strf['strf'][0] for strf in astro_strf_data['h_strfs']]
# # Flatten the STRFs for UMAP
# astro_pos_strfs_flat = [strf.flatten() for strf in astro_pos_strfs]
# astro_neg_strfs_flat = [strf.flatten() for strf in astro_neg_strfs]
# astro_h_strfs_flat = [strf.flatten() for strf in astro_h_strfs]
# # Combine all astro STRFs
# astro_strf_data_flat = {
#     'pos_strfs_flat': astro_pos_strfs_flat,
#     'neg_strfs_flat': astro_neg_strfs_flat,
#     'h_strfs_flat': astro_h_strfs_flat
# }
# # Combine all astro STRFs
# astro_strf_data_flat_all = np.vstack((astro_strf_data_flat['pos_strfs_flat'],
#                                         astro_strf_data_flat['neg_strfs_flat'],
#                                         astro_strf_data_flat['h_strfs_flat']))
# # Combine all neuro STRFs
# strf_data_flat_all = np.vstack((strf_data_flat['pos_strfs_flat'],
#                                         strf_data_flat['h_strfs_flat']))
# # Orthogonalize the embeddings with QR decomposition
# astro_subspace, _ = qr(astro_strf_data_flat_all.T, mode='economic')
# micro_subspace, _ = qr(strf_data_flat_all.T, mode='economic')
#
# # Compute the principal angles
# astro_micro_principal_angles = np.rad2deg(subspace_angles(astro_subspace, micro_subspace))
#
# # Plot subspace angles
# fig_subspace, ax_subspace = plt.subplots(figsize=(1.618 * 1.2, 1.618))
# sns.stripplot(data=astro_micro_principal_angles, ax=ax_subspace, orient='v', alpha=0.66)
#
# # Compare with neuro strfs
# neuro_strf_file = '/mnt/bronknas/Sihao/astro/neuro/MNE_outputs/analysis_outputs/collated_strfs.mat'
# neuro_strf_data = loadmat(neuro_strf_file)
# neuro_pos_strfs = [strf['strf'][0] for strf in neuro_strf_data['pos_strfs']]
# neuro_neg_strfs = [strf['strf'][0] for strf in neuro_strf_data['neg_strfs']]
# neuro_h_strfs = [strf['strf'][0] for strf in neuro_strf_data['h_strfs']]
# # Flatten the STRFs for UMAP
# neuro_pos_strfs_flat = [strf.flatten() for strf in neuro_pos_strfs]
# neuro_neg_strfs_flat = [strf.flatten() for strf in neuro_neg_strfs]
# neuro_h_strfs_flat = [strf.flatten() for strf in neuro_h_strfs]
# # Combine all neuro STRFs
# neuro_strf_data_flat = {
#     'pos_strfs_flat': neuro_pos_strfs_flat,
#     'neg_strfs_flat': neuro_neg_strfs_flat,
#     'h_strfs_flat': neuro_h_strfs_flat
# }
# # Combine all neuro STRFs
# neuro_strf_data_flat_all = np.vstack((neuro_strf_data_flat['pos_strfs_flat'],
#                                         neuro_strf_data_flat['neg_strfs_flat'],
#                                         neuro_strf_data_flat['h_strfs_flat']))
# # Orthogonalize the embeddings with QR decomposition
# neuro_subspace, _ = qr(neuro_strf_data_flat_all.T, mode='economic')
# # Compute the principal angles
# neuro_micro_principal_angles = np.rad2deg(subspace_angles(neuro_subspace, micro_subspace))
# # Plot subspace angles
# fig_subspace_neuro, ax_subspace = plt.subplots(figsize=(1.618 * 1.2, 1.618))
# sns.stripplot(data=neuro_micro_principal_angles, ax=ax_subspace, orient='v', alpha=0.66)
#
# # Compare against full stim
# # Compute stimulus subspace
# # Read wav file
# wav_path = '/mnt/bronknas/Sihao/steadman2020/SihaoMNE/20241022/Silence_Onset_01-03.wav'
# wav_fs, waveform = read(wav_path)
#
# # Compute STRF
# n_bins = 28
# f, t, Sxx_compressed_dB = get_compressed_psd(waveform, wav_fs, low_cut=45e3, high_cut=110e3, n_bins=n_bins,
#                                              percentile=95)
# n_components = 128
# n_lags = 28
# print('Temporal Extent of STRF:', t[n_lags - 1] - t[0], 's')
#
# _, pca_input, pca = decompose_strf(Sxx_compressed_dB, n_lags=n_lags, n_components=n_components)
# # Orthogonalize the PCA input
# pca_input_orthogonalized, _ = qr(pca_input.T, mode='economic')
#
# # Compare subspace angles between astro and neuro STRFs and stimulus subspace
# micro_stimulus_principal_angles = np.rad2deg(subspace_angles(micro_subspace, pca_input_orthogonalized.T))
#
# # Plot all principal angles distributions in interval [0, 90] degrees in swarmplot
# fig_angles, ax_angles = plot_principle_angle_distributions(
#     [astro_micro_principal_angles, neuro_micro_principal_angles, micro_stimulus_principal_angles],
#     ['astro\nmicro', 'neuro\nmicro', 'micro\nstimulus'], figsize=(1.618 * 2.5, 1.618 * 1.2)
# )