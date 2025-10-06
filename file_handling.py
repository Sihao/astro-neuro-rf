from ScanImageTiffReader import ScanImageTiffReader
import numpy as np
from experiment_io import load_tiff
from scipy.io import loadmat
import h5py
import os


def concatenate_tif_files(tif_files):
    """Concatenate list of tif files into a single numpy array.

    Parameters
    ----------
    tif_files : list
        List of tif file paths. Individual tif files are assumed to have the same dimensions:
        (height, width, n_samples)

    Returns
    -------
    tiff : np.ndarray
        Numpy array with all tif files stacked along the time dimension.
    """
    trials = []
    for tif_file in tif_files:
        data = load_tiff(tif_file)
        trials.append(data)

    if len(trials) == 0:
        raise ValueError("No tif files found.")

    # Stack along time dimension (axis=0)
    out_tiff = np.concatenate(trials, axis=0)

    return out_tiff


def read_cfus(cfu_path):
    """ Read CFUs from AQuA2 output

    Parameters
    ----------
    cfu_path : str
        Path to the CFU file

    Returns
    -------
    cfu_dict : dict
        Dictionary containing the CFUs. Keys are 'CFU'_id', 'event_idx', 'mask', 'occurences',
        'F', 'dFF'

    """
    cfu_data = loadmat(cfu_path)

    # Will be n_CFU x 8 array
    cfu_data = cfu_data['cfuInfo1']

    # Unpack into dictionary
    cfu_dict = {}
    cfu_dict['CFU_id'] = np.array([val[0][0] for val in cfu_data[:, 0]])
    cfu_dict['event_idx'] = [np.array([val[0] for val in evt_list]) for evt_list in cfu_data[:, 1]]
    cfu_dict['mask'] = [np.array(val) for val in cfu_data[:, 2]]
    cfu_dict['occurences'] = [np.array(val) for val in cfu_data[:, 3]]
    cfu_dict['F'] = [np.array(val) for val in cfu_data[:, 4]]
    cfu_dict['dFF'] = [np.array(val) for val in cfu_data[:, 5]]

    return cfu_dict


def read_merged_cfus(path):
    with h5py.File(path, 'r') as f:
        cfu_occurences = f['cfu_occurrences'][:]
        cfu_traces = f['cfu_traces'][:]
        cfu_footprints = f['footprints'][:]
        fs = f['fs'][()][0][0]

    return cfu_occurences, cfu_traces, cfu_footprints, fs


def read_caiman_outputs(path):
    with h5py.File(path, 'r') as f:
        raster_spikes = f['raster_spikes'][:]
        raster_dff = f['raster_dff'][:]
        fs = f['fr'][()]
    return raster_spikes, raster_dff, fs