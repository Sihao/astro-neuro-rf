import os
import h5py
import numpy as np
import plotting
import matplotlib.pyplot as plt
plt.switch_backend('TkAgg')

wd = '/mnt/bronknas/Sihao/astro/concatenated/AQuA_outputs/'

# Find all files with fts1 in name
files = [file for file in os.listdir(wd) if 'fts1' in file and file.endswith('.mat')]
files.sort()  # Sort files to ensure consistent order

# Initialize empty array for labels
labels = []
area_all = []
duration_all = []
rise_time_all = []
fal_time_all = []
circularity_all = []

# Load mat files
for file in files[0:7]:
    file_path = os.path.join(wd, file)
    print(f'Loading {file_path}')
    try:
        data = h5py.File(file_path, 'r')
        print(f'Loaded {file_path} successfully.')
    except Exception as e:
        print(f'Error loading {file_path}: {e}')
    # Get 'fts1' data
    if 'fts1' in data:
        fts1_data = data['fts1']
        # Get area and duration
        area = [datum[0] for datum in fts1_data['basic']['area'][()]]
        duration = [datum[0] for datum in fts1_data['curve']['duration'][()]]
        rise_time = [datum[0] for datum in fts1_data['curve']['rise19'][()]]
        fal_time = [datum[0] for datum in fts1_data['curve']['fall91'][()]]
        circularity = [datum[0] for datum in fts1_data['basic']['circMetric'][()]]
        # Append to all lists
        area_all.extend(area)
        duration_all.extend(duration)
        rise_time_all.extend(rise_time)
        fal_time_all.extend(fal_time)
        circularity_all.extend(circularity)

    # Create label list from file name
    label = '_'.join(file.split('_')[0:2])
    # Concatenate labels into one long vector
    labels.extend([label] * len(area))

# For microdomain, filter out events with area > 800 (new trial artifact)
area_all = np.array(area_all)
duration_all = np.array(duration_all)
rise_time_all = np.array(rise_time_all)
fal_time_all = np.array(fal_time_all)
circularity_all = np.array(circularity_all)
valid_idx = area_all <= 5000
area_all = area_all[valid_idx]
duration_all = duration_all[valid_idx]
rise_time_all = rise_time_all[valid_idx]
fal_time_all = fal_time_all[valid_idx]
circularity_all = circularity_all[valid_idx]
labels = np.array(labels)[valid_idx]


# Plot distribution of features
fig_dur, ax_dur = plotting.plot_feature_dist(duration_all, xlabel='Duration (s)', ylabel='Count',
                                             figsize=(4.36, 1.62))

# Write the figure to a file
output_path = os.path.join(wd, 'duration_distribution.pdf')
fig_dur.savefig(output_path)

# Close the figure
plt.close(fig_dur)
# Plot area distribution
# Make label with latex engine
fig_area, ax_area = plotting.plot_feature_dist(area_all[:-1], xlabel=r'Area (μm$^2$)', ylabel='Count',
                                               figsize=(4.36, 1.62))
fig_area.savefig(os.path.join(wd, 'area_distribution.pdf'))

# Combine lists into feature vectors
feature_vectors_all = []
for i in range(len(labels)):
    feature_vector = np.array([area_all[i], duration_all[i], rise_time_all[i], fal_time_all[i], circularity_all[i]])
    feature_vectors_all.append(feature_vector)

# Run UMAP,
import umap
umap_model = umap.UMAP(n_components=4, n_neighbors=8, min_dist=0, metric='euclidean')
umap_embedding = umap_model.fit_transform(feature_vectors_all)

# PCA to 2D
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
pca_embedding = pca.fit_transform(umap_embedding)

# Plot UMAP embedding and color by label
unique_labels = list(set(labels))
fig_umap, ax_umap = plotting.plot_umap(pca_embedding, xlabel='PC 1', ylabel='PC 2')
fig_umap.savefig(os.path.join(wd, 'umap_embedding.pdf'), dpi=600)

# Do HDBSCAN clustering
import hdbscan
clusterer = hdbscan.HDBSCAN(min_cluster_size=512, metric='euclidean')
cluster_labels = clusterer.fit_predict(umap_embedding)
# Plot clusters
# Custom colormap based on viridis, but -1 is grey
cmap = plt.cm.get_cmap('viridis', np.max(cluster_labels) + 2)
# Create a color array where -1 is grey
cmap_colors = cmap(np.arange(cmap.N))
cmap_colors[0] = [0.88, 0.88, 0.88, 0.0001]  # Set -1 cluster color to grey
# Make list of colors based on cluster labels
cmap_list = [cmap_colors[label+1] for label in cluster_labels]

fig_clusters, ax_clusters = plotting.plot_umap(pca_embedding, cluster_labels, cmap_list, xlabel='PC 1', ylabel='PC 2')
# Save clusters figure
fig_clusters.savefig(os.path.join(wd, 'umap_clusters.pdf'), dpi=600)
