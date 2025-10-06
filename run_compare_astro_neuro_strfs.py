import numpy as np
from scipy.io import loadmat, savemat
import matplotlib.pyplot as plt
import matplotlib as mpl
import umap
import plotting
from utils import flatten_strfs, get_compressed_psd, decompose_strf
from scipy.io.wavfile import read
from scipy.linalg import subspace_angles, qr


mpl.use('TkAgg')  # Use TkAgg backend for interactive plotting

# Mat file holding the collated STRFs from the MNE pipeline
astro_strf_file = '/mnt/bronknas/Sihao/astro/concatenated/AQuA_outputs/MNE_outputs/analysis_outputs/collated_strfs.mat'
neuro_strf_file = '/mnt/bronknas/Sihao/astro/neuro/MNE_outputs/analysis_outputs/collated_strfs.mat'

# Load the STRFs
astro_strf_data = loadmat(astro_strf_file)
neuro_strf_data = loadmat(neuro_strf_file)

# Extract the STRFs from the astro and neuro data
astro_strf_data = {
    'pos_strfs': [strf['strf'][0] for strf in astro_strf_data['pos_strfs']],
    'neg_strfs': [strf['strf'][0] for strf in astro_strf_data['neg_strfs']],
    'h_strfs': [strf['strf'][0] for strf in astro_strf_data['h_strfs']]
}

neuro_strf_data = {
    'pos_strfs': [strf['strf'][0] for strf in neuro_strf_data['pos_strfs']],
    'neg_strfs': [strf['strf'][0] for strf in neuro_strf_data['neg_strfs']],
    'h_strfs': [strf['strf'][0] for strf in neuro_strf_data['h_strfs']]
}

# Flatten the STRFs for UMAP
astro_strf_data_flat = {
    'pos_strfs_flat': flatten_strfs(astro_strf_data['pos_strfs']),
    'neg_strfs_flat': flatten_strfs(astro_strf_data['neg_strfs']),
    'h_strfs_flat': flatten_strfs(astro_strf_data['h_strfs'])
}
neuro_strf_data_flat = {
    'pos_strfs_flat': flatten_strfs(neuro_strf_data['pos_strfs']),
    'neg_strfs_flat': flatten_strfs(neuro_strf_data['neg_strfs']),
    'h_strfs_flat': flatten_strfs(neuro_strf_data['h_strfs'])
}


# Compute the  modulation spectrum for each STRF
from utils import get_modulation_spectrum
astro_mod_spectra = {
    'pos_mod_spectra': [get_modulation_spectrum(strf) for strf in astro_strf_data['pos_strfs']],
    'neg_mod_spectra': [get_modulation_spectrum(strf) for strf in astro_strf_data['neg_strfs']],
    'h_mod_spectra': [get_modulation_spectrum(strf) for strf in astro_strf_data['h_strfs']]
}
neuro_mod_spectra = {
    'pos_mod_spectra': [get_modulation_spectrum(strf) for strf in neuro_strf_data['pos_strfs']],
    'neg_mod_spectra': [get_modulation_spectrum(strf) for strf in neuro_strf_data['neg_strfs']],
    'h_mod_spectra': [get_modulation_spectrum(strf) for strf in neuro_strf_data['h_strfs']]
}

# Linearize the  modulation spectra
astro_mod_spectra_flat = {
    'pos_mod_spectra_flat': [spectrum.flatten() for spectrum in astro_mod_spectra['pos_mod_spectra']],
    'neg_mod_spectra_flat': [spectrum.flatten() for spectrum in astro_mod_spectra['neg_mod_spectra']],
    'h_mod_spectra_flat': [spectrum.flatten() for spectrum in astro_mod_spectra['h_mod_spectra']]
}
neuro_mod_spectra_flat = {
    'pos_mod_spectra_flat': [spectrum.flatten() for spectrum in neuro_mod_spectra['pos_mod_spectra']],
    'neg_mod_spectra_flat': [spectrum.flatten() for spectrum in neuro_mod_spectra['neg_mod_spectra']],
    'h_mod_spectra_flat': [spectrum.flatten() for spectrum in neuro_mod_spectra['h_mod_spectra']]
}
# Combine all modulation spectra for astro and neuro separately
astro_mod_spec = astro_mod_spectra_flat['pos_mod_spectra_flat'] + \
    astro_mod_spectra_flat['neg_mod_spectra_flat'] + \
    astro_mod_spectra_flat['h_mod_spectra_flat']
neuro_mod_spec = neuro_mod_spectra_flat['pos_mod_spectra_flat'] + \
    neuro_mod_spectra_flat['neg_mod_spectra_flat'] + \
    neuro_mod_spectra_flat['h_mod_spectra_flat']

# Add labels for the classes
labels = np.array(['Astrocyte'] * len(astro_mod_spec) +
                     ['Neuron'] * len(neuro_mod_spec))

# Reduce to 2D using UMAP
reducer = umap.UMAP(n_components=16, random_state=42, metric='correlation', n_neighbors=16, min_dist=0)

embeddings = reducer.fit_transform(
    np.array(astro_mod_spec + neuro_mod_spec)
)

# # linear discriminant analysis on the embeddings to find the best 2D representation
# from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
# lda = LinearDiscriminantAnalysis(n_components=1)
# embeddings_lda = lda.fit_transform(embeddings, labels)
#

from sklearn.decomposition import PCA
pca = PCA(n_components=2)
embeddings_2d = pca.fit_transform(embeddings)

# Plot the UMAP embeddings
# Color list according to labels
colors = ['#FF81C0', '#458B74']
color_list = [colors[0] if label == 'Astrocyte' else colors[1] for label in labels]
fig_embedding, ax_embedding = plotting.plot_umap(embeddings_2d, labels, xlabel='PC 1', ylabel='PC 2',
                                                 color_list=color_list)
# Add a legend with dots instead of lines
ax_embedding.legend(handles=[mpl.lines.Line2D([0], [0], marker='o', color='w', label='Astrocyte',
                                                markerfacecolor=colors[0], markersize=5),
                                                mpl.lines.Line2D([0], [0], marker='o', color='w', label='Neuron',
                                                markerfacecolor=colors[1], markersize=5)],
                                                loc='upper right')
fig_embedding.show()
# Save as pdf
fig_embedding.savefig('/mnt/bronknas/Sihao/astro/neuro/MNE_outputs/analysis_outputs/strf_umap.pdf')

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
                                   ['astro\nneuro', 'astro\nstimulus', 'neuro\nstimulus'])
fig_angles.savefig('/mnt/bronknas/Sihao/astro/neuro/MNE_outputs/analysis_outputs/principal_angles.pdf')

# Plot 3x3 grid of STRFs
fig_strfs, axs_strfs = plt.subplots(3, 3, figsize=(1.618, 1.618))
axs_strfs = axs_strfs.flatten()
for i, strf in enumerate(neuro_strf_data['pos_strfs'][:9]):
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

# Random vector
random_vec = np.random.randn(900)
random_vec_1 = np.random.randn(900)

# Compute cosine similarity between random_vecs
cosine_similarity = np.dot(random_vec, random_vec_1) / (np.linalg.norm(random_vec) * np.linalg.norm(random_vec_1))
