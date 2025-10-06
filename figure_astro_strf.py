import os
import numpy as np
from scipy.io import loadmat, savemat
import matplotlib.pyplot as plt
import matplotlib as mpl
import umap
from stack_data import markers_from_ranges

import plotting

mpl.use('TkAgg')  # Use TkAgg backend for interactive plotting

# Mat file holding the collated STRFs from the MNE pipeline
strf_file = '/mnt/bronknas/Sihao/astro/concatenated/AQuA_outputs/MNE_outputs/analysis_outputs/collated_strfs.mat'

# Load the STRFs
strf_data = loadmat(strf_file)
# Take only the significant STRFs

# Get number of STRFs
# Extract the STRFs from the data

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
    axs_strfs[i].imshow(strf, aspect='auto', cmap='viridis', interpolation='bicubic')
    # Make square
    axs_strfs[i].set_aspect('equal')
    axs_strfs[i].axis('off')
    # invert y-axis
    axs_strfs[i].invert_yaxis()

fig_strfs.savefig('/mnt/bronknas/Sihao/astro/concatenated/AQuA_outputs/MNE_outputs/strfs_grid.pdf', bbox_inches='tight')

# Read summary statistics from the STRFs csv
strf_stats_file = '/mnt/bronknas/Sihao/astro/concatenated/AQuA_outputs/MNE_outputs/summary_results.csv'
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
fig_cosine.savefig('/mnt/bronknas/Sihao/astro/concatenated/AQuA_outputs/MNE_outputs/strf_cosine_similarity.pdf', bbox_inches='tight')


# Compare number of significant STRFs across conditions
fig_num_feats, ax_num_feats = plt.subplots(figsize=(1.618 * 3.2, 1.618 * 1.2))
num_pos_strfs = strf_stats['Significant_Positive_Eigenvalues']
num_neg_strfs = strf_stats['Significant_Negative_Eigenvalues']
# New df
num_strfs_df = pd.DataFrame({
    'Condition': ['Inhibitory'] * len(num_pos_strfs) + ['Excitatory'] * len(num_neg_strfs),
    'n_sig_feats': np.concatenate([num_pos_strfs, num_neg_strfs])
})
prop_cycle = plt.rcParams['axes.prop_cycle']
colors = prop_cycle.by_key()['color']
sns.swarmplot(data=num_strfs_df, x='Condition', y='n_sig_feats', ax=ax_num_feats, alpha=0.66, palette=colors[:2])
# Remove xlabel
ax_num_feats.set_xlabel('')
#Change y-axis label
ax_num_feats.set_ylabel('Number of significant\nfeatures')
fig_num_feats.tight_layout()
fig_num_feats.savefig('/mnt/bronknas/Sihao/astro/concatenated/AQuA_outputs/MNE_outputs/strf_num_significant_features.pdf', bbox_inches='tight')

# Set y-axis label

# Compute the  modulation spectrum for each STRF
from utils import get_modulation_spectrum
pos_mod_spectra = [get_modulation_spectrum(strf) for strf in pos_strfs]
neg_mod_spectra = [get_modulation_spectrum(strf) for strf in neg_strfs]
h_mod_spectra = [get_modulation_spectrum(strf) for strf in h_strfs]

# Reduce to 2D using UMAP
reducer = umap.UMAP(n_components=16, random_state=42, metric='correlation', n_neighbors=4, min_dist=0)

# Linearize the  modulation spectra
pos_mod_spectra_flat = [spectrum.flatten() for spectrum in pos_mod_spectra]
neg_mod_spectra_flat = [spectrum.flatten() for spectrum in neg_mod_spectra]
# h_mod_spectra_flat = [spectrum.flatten() for spectrum in h_mod_spectra]
# Combine all modulation spectra


# Add labels for the classes
labels = np.array(['pos'] * len(pos_mod_spectra_flat) +
                     ['neg'] * len(neg_mod_spectra_flat))
                     # ['h'] * len(h_mod_spectra_flat))
embeddings = reducer.fit_transform(
    np.array(pos_strfs_flat + neg_strfs_flat)
)

# linear discriminant analysis on the embeddings to find the best 2D representation
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
lda = LinearDiscriminantAnalysis(n_components=1)
embeddings_lda = lda.fit_transform(embeddings, labels)


from sklearn.decomposition import PCA
pca = PCA(n_components=2)
embeddings_2d = pca.fit_transform(embeddings)

# Plot the UMAP embeddings
fig_embedding, ax_embedding = plotting.plot_strf_embeddings(embeddings_2d, labels,
                                                            title='UMAP of STRF Modulation Spectra',
                                                            xlabel='LDA 1', ylabel='LDA 2')
fig_embedding.show()
# Save as pdf
fig_embedding.savefig('/mnt/bronknas/Sihao/astro/concatenated/AQuA_outputs/MNE_outputs/strf_umap.pdf')


