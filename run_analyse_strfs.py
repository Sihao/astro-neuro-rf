import os
import numpy as np
from scipy.io import loadmat, savemat
import matplotlib.pyplot as plt
import matplotlib as mpl
import umap
import plotting

mpl.use('TkAgg')  # Use TkAgg backend for interactive plotting

# Mat file holding the collated STRFs from the MNE pipeline
strf_file = '/mnt/bronknas/Sihao/astro/concatenated/AQuA_outputs/MNE_outputs/analysis_outputs/collated_strfs.mat'

# Load the STRFs
strf_data = loadmat(strf_file)

pos_strfs = [strf['strf'][0] for strf in strf_data['pos_strfs']]
neg_strfs = [strf['strf'][0] for strf in strf_data['neg_strfs']]
h_strfs = [strf['strf'][0] for strf in strf_data['h_strfs']]

# Flatten the STRFs for UMAP
pos_strfs_flat = [strf.flatten() for strf in pos_strfs]
neg_strfs_flat = [strf.flatten() for strf in neg_strfs]
h_strfs_flat = [strf.flatten() for strf in h_strfs]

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
h_mod_spectra_flat = [spectrum.flatten() for spectrum in h_mod_spectra]
# Combine all modulation spectra


# Add labels for the classes
labels = np.array(['pos'] * len(pos_mod_spectra_flat) +
                     ['neg'] * len(neg_mod_spectra_flat) +
                     ['h'] * len(h_mod_spectra_flat))
embeddings = reducer.fit_transform(
    np.array(pos_strfs_flat + neg_strfs_flat + h_strfs_flat)
)

# linear discriminant analysis on the embeddings to find the best 2D representation
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
lda = LinearDiscriminantAnalysis(n_components=2)
embeddings_lda = lda.fit_transform(embeddings, labels)


from sklearn.decomposition import PCA
pca = PCA(n_components=2)
embeddings_2d = pca.fit_transform(embeddings)

# Plot the UMAP embeddings
fig_embedding, ax_embedding = plotting.plot_strf_embeddings(embeddings_lda, labels,
                                                            title='UMAP of STRF Modulation Spectra',
                                                            xlabel='LDA 1', ylabel='LDA 2')
fig_embedding.show()
# Save as pdf
fig_embedding.savefig('/mnt/bronknas/Sihao/astro/concatenated/AQuA_outputs/MNE_outputs/strf_umap.pdf')


# Plot 3x3 grid of STRFs
fig_strfs, axs_strfs = plt.subplots(3, 3, figsize=(1.618, 1.618))
axs_strfs = axs_strfs.flatten()
for i, strf in enumerate(pos_strfs[:9]):
    # Normalize the STRF such that median is 0 and max is 1
    axs_strfs[i].imshow(strf, aspect='auto', cmap='PiYG', interpolation='bicubic')
    # Make square
    axs_strfs[i].set_aspect('equal')
    axs_strfs[i].axis('off')
    # invert y-axis
    axs_strfs[i].invert_yaxis()

fig_strfs.suptitle('STRFs')
fig_strfs.tight_layout()
fig_strfs.show()