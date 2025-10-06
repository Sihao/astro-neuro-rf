import os
import numpy as np
from scipy.io import loadmat, savemat
import matplotlib.pyplot as plt
import matplotlib as mpl
import umap
import plotting
from scipy.io.wavfile import read
from scipy.linalg import subspace_angles, qr
from utils import get_compressed_psd, decompose_strf
mpl.use('TkAgg')  # Use TkAgg backend for interactive plotting

# Mat file holding the collated STRFs from the MNE pipeline
neuro_strf_file = '/mnt/bronknas/Sihao/astro/neuro/MNE_outputs/analysis_outputs/collated_strfs.mat'

# Load the STRFs
strf_data = loadmat(neuro_strf_file)

pos_strfs = [strf['strf'][0] for strf in strf_data['pos_strfs']]
neg_strfs = [strf['strf'][0] for strf in strf_data['neg_strfs']]
h_strfs = [strf['strf'][0] for strf in strf_data['h_strfs']]

# Flatten the STRFs for UMAP
pos_strfs_flat = [strf.flatten() for strf in pos_strfs]
neg_strfs_flat = [strf.flatten() for strf in neg_strfs]
h_strfs_flat = [strf.flatten() for strf in h_strfs]

# Plot grid of STRFs
fig_strfs, axs_strfs = plt.subplots(3, 15, figsize=(1.618 * 5.5, 1.618))
axs_strfs = axs_strfs.flatten()
# Find STRFs with most information
strf_idx = np.argsort([np.sum(np.std(strf)) for strf in pos_strfs])[-45:]

# Plot the STRFs
for i, strf in enumerate([pos_strfs[j] for j in strf_idx]):
    # Normalize the STRF such that median is 0 and max is 1
    axs_strfs[i].imshow(strf, aspect='auto', cmap='magma', interpolation='bicubic')
    # Make square
    axs_strfs[i].set_aspect('equal')
    axs_strfs[i].axis('off')
    # invert y-axis
    axs_strfs[i].invert_yaxis()

fig_strfs.savefig('/mnt/bronknas/Sihao/astro/neuro/MNE_outputs/strfs_grid.pdf', bbox_inches='tight')


# Read summary statistics from the STRFs csv
strf_stats_file = '/mnt/bronknas/Sihao/astro/neuro/MNE_outputs/summary_results.csv'
# Open csv
import pandas as pd
strf_stats = pd.read_csv(strf_stats_file)
# Get only significant STRFs 'Is_Significant' == True
strf_stats = strf_stats[strf_stats['Is_Significant'] == True]

# Stripplot of cosine sim (vertical)
import seaborn as sns
fig_cosine, ax_cosine = plt.subplots(figsize=(1.618*1.1618, 1.618 * 1.2))
cos_vals = np.array(strf_stats['Cosine_Similarity'])
sns.swarmplot(data=cos_vals, ax=ax_cosine, orient='x', alpha=0.66)
# Set range to [0,1]
ax_cosine.set_ylim(0, 1)
# Remove x-axis ticks
ax_cosine.set_xticks([])
# Set x-axis label
ax_cosine.set_ylabel('Cosine Similarity')
fig_cosine.tight_layout()
fig_cosine.savefig('/mnt/bronknas/Sihao/astro/neuro/MNE_outputs/strf_cosine_similarity.pdf', bbox_inches='tight')

# Compare number of significant STRFs across conditions
fig_num_feats, ax_num_feats = plt.subplots(figsize=(1.618 * 3.2, 1.618 * 1.2))
num_pos_strfs = strf_stats['Significant_Positive_Eigenvalues']
num_neg_strfs = strf_stats['Significant_Negative_Eigenvalues']
# New df
num_strfs_df = pd.DataFrame({
    'Condition': ['Inhibitory'] * len(num_pos_strfs) + ['Excitatory'] * len(num_neg_strfs),
    'n_sig_feats': np.concatenate([num_pos_strfs, num_neg_strfs])
})
# Get colors from cycler
prop_cycle = plt.rcParams['axes.prop_cycle']
colors = prop_cycle.by_key()['color']
sns.swarmplot(data=num_strfs_df, x='Condition', y='n_sig_feats', ax=ax_num_feats, alpha=0.66, palette=colors[:2])
# Remove xlabel
ax_num_feats.set_xlabel('')
#Change y-axis label
ax_num_feats.set_ylabel('Number of significant\nfeatures')
fig_num_feats.tight_layout()
fig_num_feats.savefig('/mnt/bronknas/Sihao/astro/neuro/MNE_outputs/strf_num_sig_feats.pdf', bbox_inches='tight')

# Read astro strfs
astro_strf_file = '/mnt/bronknas/Sihao/astro/concatenated/AQuA_outputs/MNE_outputs/analysis_outputs/collated_strfs.mat'
astro_strf_data = loadmat(astro_strf_file)
astro_pos_strfs = [strf['strf'][0] for strf in astro_strf_data['pos_strfs']]
astro_neg_strfs = [strf['strf'][0] for strf in astro_strf_data['neg_strfs']]
astro_h_strfs = [strf['strf'][0] for strf in astro_strf_data['h_strfs']]
# Flatten the astro STRFs for UMAP
astro_pos_strfs_flat = [strf.flatten() for strf in astro_pos_strfs]
astro_neg_strfs_flat = [strf.flatten() for strf in astro_neg_strfs]
astro_h_strfs_flat = [strf.flatten() for strf in astro_h_strfs]
# Combine all astro STRFs
astro_strf_data_flat = {
    'pos_strfs_flat': astro_pos_strfs_flat,
    'neg_strfs_flat': astro_neg_strfs_flat,
    'h_strfs_flat': astro_h_strfs_flat
}
# Combine all neuro STRFs
neuro_strf_data_flat = {
    'pos_strfs_flat': pos_strfs_flat,
    'neg_strfs_flat': neg_strfs_flat,
    'h_strfs_flat': h_strfs_flat
}
# Combine all modulation spectra for astro and neuro separately
astro_mod_spec = astro_pos_strfs_flat + \
    astro_neg_strfs_flat + \
    astro_h_strfs_flat
neuro_mod_spec = pos_strfs_flat + \
    neg_strfs_flat + \
    h_strfs_flat
# Add labels for the classes
labels = np.array(['Astro'] * len(astro_pos_strfs_flat) +
                   ['Astro'] * len(astro_neg_strfs_flat) +
                   ['Astro'] * len(astro_h_strfs_flat) +
                   ['Neuro'] * len(pos_strfs_flat) +
                   ['Neuro'] * len(neg_strfs_flat) +
                   ['Neuro'] * len(h_strfs_flat))
# Combine all modulation spectra
mod_spec = astro_mod_spec + neuro_mod_spec
# Reduce to 2D using UMAP
reducer = umap.UMAP(n_components=16, random_state=42, metric='correlation', n_neighbors=32, min_dist=0)
embeddings = reducer.fit_transform(np.array(mod_spec))
# PCA to 2D
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
embeddings_2d = pca.fit_transform(embeddings)
# Plot the UMAP embeddings
colors = ['#458B74', '#FF81C0']  # Astrocyte and Neuron colors
color_list = [colors[0] if label == 'Astro' else colors[1] for label in labels]
fig_embedding, ax_embedding = plotting.plot_umap(embeddings_2d, labels, xlabel='PC 1', ylabel='PC 2',
                                                  color_list=color_list)
# Add legend
ax_embedding.legend(handles=[mpl.lines.Line2D([0], [0], marker='o', color='w', label='Astrocyte',
                                                 markerfacecolor=colors[0], markersize=5),
                                                 mpl.lines.Line2D([0], [0], marker='o', color='w', label='Neuron',
                                                 markerfacecolor=colors[1], markersize=5)],
                                                 loc='upper right')
# Save the figure high dpi
fig_embedding.savefig('/mnt/bronknas/Sihao/astro/neuro/MNE_outputs/strf_umap.pdf', bbox_inches='tight', dpi=600)


# Compute principal angles between astro and neuro strfs
# Orthogonalize the embeddings with QR decomposition
astro_strf_data_flat_all = np.vstack((astro_strf_data_flat['pos_strfs_flat'],
                                        astro_strf_data_flat['neg_strfs_flat'],
                                        astro_strf_data_flat['h_strfs_flat']))
neuro_strf_data_flat_all = np.vstack((neuro_strf_data_flat['pos_strfs_flat'],
                                        neuro_strf_data_flat['neg_strfs_flat'],
                                        neuro_strf_data_flat['h_strfs_flat']))
astro_subspace, _ = qr(astro_strf_data_flat_all.T, mode='economic')
neuro_subspace, _ = qr(neuro_strf_data_flat_all.T, mode='economic')
# Compute the principal angles
astro_neuro_principal_angles = np.rad2deg(subspace_angles(astro_subspace, neuro_subspace))

# Compute stimulus subspace
# Read wav file
wav_path = '/mnt/bronknas/Sihao/steadman2020/SihaoMNE/20241022/Silence_Onset_01-03.wav'
wav_fs, waveform = read(wav_path)

# Compute STRF
n_bins = 28
f, t, Sxx_compressed_dB = get_compressed_psd(waveform, wav_fs, low_cut=45e3, high_cut=110e3, n_bins=n_bins,
                                             percentile=95)
n_components = 128
n_lags = 28
print('Temporal Extent of STRF:', t[n_lags - 1] - t[0], 's')

_, pca_input, pca = decompose_strf(Sxx_compressed_dB, n_lags=n_lags, n_components=n_components)
# Orthogonalize the PCA input
pca_input_orthogonalized, _ = qr(pca_input.T, mode='economic')
# Compare subspace angles between astro and neuro STRFs and stimulus subspace
astro_stimulus_principal_angles = np.rad2deg(subspace_angles(astro_subspace, pca_input_orthogonalized.T))
neuro_stimulus_principal_angles = np.rad2deg(subspace_angles(neuro_subspace, pca_input_orthogonalized.T))

# Plot all principal angles distributions in interval [0, 90] degrees in swarmplot
fig_angles, ax_angles = plotting.plot_principle_angle_distributions([astro_neuro_principal_angles, astro_stimulus_principal_angles, neuro_stimulus_principal_angles],
                                   ['astro\nneuro', 'astro\nstimulus', 'neuro\nstimulus'], figsize=(1.618 * 2.5, 1.618 * 1.2))
fig_angles.savefig('/mnt/bronknas/Sihao/astro/neuro/MNE_outputs/analysis_outputs/principal_angles.pdf')
