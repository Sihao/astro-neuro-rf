from matplotlib import pyplot as plt
import numpy as np
import os
import h5py
import scipy.sparse as sp
import matplotlib as mpl
mpl.use('TkAgg')  # Use TkAgg backend for interactive plotting
import caiman as cm
from caiman.base.rois import register_multisession
from caiman.source_extraction.cnmf.cnmf import load_CNMF

# Define working directory
wd = '/mnt/bronknas/Sihao/astro/neuro/20211009/FOV3/cnmf_models/'
output_dir = '/mnt/bronknas/Sihao/astro/neuro/caiman_outputs/'

# Find all hdf5 files in the directory
hdf5_files = [f for f in os.listdir(wd) if f.endswith('.hdf5')]

# Load all CNMF models
cnmf_models = []
spatial_list = []
template_list = []

for hdf5_file in hdf5_files:
    cnmf_model = load_CNMF(os.path.join(wd, hdf5_file))
    cnmf_models.append(cnmf_model)
    spatial_list.append(cnmf_model.estimates.A)
    # Select only accepted components
    cnmf_model.estimates.A = cnmf_model.estimates.A[:, cnmf_model.estimates.idx_components]
    template_list.append(cnmf_model.template)
    dims = cnmf_model.estimates.dims
fr = cnmf_model.params.data['fr']

_, assignments, matchings = register_multisession(A=spatial_list, dims=dims, templates=template_list)

# Filter components by number of sessions the component could be found
n_reg = 6  # minimal number of sessions that each component has to be registered in

# Use number of non-NaNs in each row to filter out components that were not registered in enough sessions
assignments_filtered = np.array(assignments[np.sum(~np.isnan(assignments), axis=1) >= n_reg])

traces_spike = np.zeros(assignments_filtered.shape, dtype=np.ndarray)
traces_dff = np.zeros(assignments_filtered.shape, dtype=np.ndarray)
traces_deconv = np.zeros(assignments_filtered.shape, dtype=np.ndarray)

for i in range(traces_spike.shape[0]):
    for j in range(traces_spike.shape[1]):
        try:
            traces_spike[i,j] = cnmf_models[j].estimates.S[int(assignments_filtered[i,j]), :]
            traces_dff[i,j] = cnmf_models[j].estimates.F_dff[int(assignments_filtered[i,j]), :]
            traces_deconv[i,j] = cnmf_models[j].estimates.C[int(assignments_filtered[i,j]), :]
        except ValueError:
            # Catch NaN. Just put zeros
            traces_spike[i,j] = np.zeros(cnmf_models[j].estimates.S.shape[1])
            traces_dff[i,j] = np.zeros(cnmf_models[j].estimates.C.shape[1])
            traces_deconv[i,j] = np.zeros(cnmf_models[j].estimates.C.shape[1])

raster_spikes = np.zeros((traces_spike.shape[1], traces_spike[0,0].shape[0], traces_spike.shape[0]))
raster_dff = np.zeros((traces_dff.shape[1], traces_dff[0,0].shape[0], traces_dff.shape[0]))
raster_deconv = np.zeros((traces_deconv.shape[1], traces_deconv[0,0].shape[0], traces_deconv.shape[0]))

for i in range(traces_spike.shape[0]):
    for j in range(traces_spike.shape[1]):
        trace_spikes = traces_spike[i, j]
        trace_dff = traces_dff[i, j]
        # Convert sparse matrix to dense array and transpose it
        raster_spikes[j, :, i] = trace_spikes
        raster_dff[j, :, i] = trace_dff
        raster_deconv[j, :, i] = traces_deconv[i, j]

# Save raster array to hdf5 file
filename = '_'.join(wd.split('/')[-4:-2]) + '_neuro.hdf5'
output_path = os.path.join(output_dir, filename)

with h5py.File(output_path, 'w') as f:
    f.create_dataset('raster_spikes', data=raster_spikes)
    f.create_dataset('raster_dff', data=raster_dff)
    f.create_dataset('raster_deconv', data=raster_deconv)
    f.create_dataset('fr', data=fr)
