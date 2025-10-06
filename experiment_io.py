import glob
import numpy as np
from skimage import io as skio
from scipy.io import wavfile

import numpy as np
import scipy.io as io
import matplotlib.pyplot as plt
from ScanImageTiffReader import ScanImageTiffReader
import re


def load_tiff(path):
    """Load a tiff file

    Parameters
    ----------
    path : str
        Path to the tiff file

    Returns
    -------
    data : array
        Array with shape (n_frames, n_rows, n_columns, n_channels). The data in the tiff file.
        Deinterleaved if more than one channel.

    """
    # Load tiff file
    tiff = ScanImageTiffReader(path)
    # Get metadata
    metadata = tiff.metadata()
    # Define regular expression patterns to match key-value pairs

    # Create a dictionary to store the parsed data
    parsed_data = parse_json(metadata)

    # Determine if offset was used
    try:
        channel_offsets_used = parsed_data['SI.hChannels.channelSubtractOffset']
    except KeyError:
        channel_offsets_used = [False]

    # Get channel offsets
    if channel_offsets_used[0]:
        channel_offsets = parsed_data['SI.hChannels.channelOffset']

    # Get number of channels saved
    try:
        channels_used = parsed_data['SI.hChannels.channelSave']
    except KeyError:
        channels_used = [1]

    # Get data
    data = tiff.data()
    # If more than one channel, deiniterleave data
    try:
        n_channels = len(channels_used)
    except TypeError:
        n_channels = 1

    if n_channels > 1:
        # Get number of frames
        n_frames = data.shape[0]
        n_frames = int(n_frames / n_channels)
        # Get number of rows
        n_rows = data.shape[1]
        # Get number of columns
        n_columns = data.shape[2]

        # Create empty array to store data
        data_deinterleaved = np.zeros((n_frames, n_rows, n_columns, n_channels), dtype=data.dtype)
        # Deinterleave data
        for channel in channels_used:
            channel_idx = channel - 1
            # Take every nth frame
            data_deinterleaved[:, :, :, channel_idx] = data[channel_idx::n_channels, :, :]
        # Set data to deinterleaved data
        data = data_deinterleaved
    else:
        # Add channel dimension
        data = np.expand_dims(data, axis=-1)

    # Add offset if used
    for i in range(n_channels):
        if channel_offsets_used[i]:
            # Flip negative values and add offset
            data[:, :, :, i][np.where(data[:, :, :, i] < 0)] = -data[:, :, :, i][np.where(data[:, :, :, i] < 0)] - int(channel_offsets[i])

    # Return data
    return data


# Read series of tif files based on base name
def load_trials(base_name):
    """
    Read a series of tif files based on base name

    Params:
    -------
    base_name: str, base name of the tif files

    Returns:
    --------
    trials: np.ndarray, 3D array of tif files. Shape (height, width, n_samples, n_trials)
    """
    # Get all tif files
    tif_files = glob.glob(base_name + '*.tif')

    # Read all tif files
    trials = []
    for tif_file in tif_files:
        trials.append(skio.imread(tif_file))

    # Stack all trials
    trials = np.stack(trials, axis=-1)

    return trials


def parse_json(text):
    """Parse a json string

    Parameters
    ----------
    text : str
        String to parse

    Returns
    -------
    data : dict
        Dictionary with parsed data

    """
    # Define regular expression patterns to match key-value pairs
    pattern = r'(\S+)\s*=\s*(.*)'

    # Use regex to find and extract key-value pairs
    matches = re.findall(pattern, text)
    # Create a dictionary to store the parsed data
    parsed_data = {}
    for match in matches:
        key = match[0]
        value = match[1]

        # Handle special cases where the value needs further processing
        if value.isdigit():
            value = int(value)
        elif value.replace('.', '', 1).isdigit():
            value = float(value)
        elif value.lower() == 'true':
            value = True
        elif value.lower() == 'false':
            value = False
        elif value.startswith('[') and value.endswith(']'):
            # Split string by space or ';' or ','
            if ';' in value:
                value = re.split(r'[\s;]+', value[1:-1])
            elif ' ' in value:
                value = re.split(r'[\s]+', value[1:-1])
            # Convert str in list to int or float or bool
            for i, v in enumerate(value):
                if v.isdigit():
                    value[i] = int(v)
                elif v.replace('.', '', 1).isdigit():
                    value[i] = float(v)
                elif v.lower() == 'true':
                    value[i] = True
                elif v.lower() == 'false':
                    value[i] = False
        elif value.startswith('{') and value.endswith('}'):
            # Split string by space or ';'
            if ';' in value:
                value = re.split(r'[\s;]+', value[1:-1])
            elif ' ' in value:
                value = re.split(r'[\s]+', value[1:-1])
            # Convert str in list to int or float or bool
            for i, v in enumerate(value):
                if v.isdigit():
                    value[i] = int(v)
                elif v.replace('.', '', 1).isdigit():
                    value[i] = float(v)
                elif v.lower() == 'true':
                    value[i] = True
                elif v.lower() == 'false':
                    value[i] = False
        parsed_data[key] = value

    return parsed_data


def load_stim(path):
    """
    Load stimulus waveform

    Params:
    -------
    path: str, path to the stimulus information file

    Returns:
    --------
    fs: int, sampling rate of the stimulus waveforms
    stim: np.ndarray, stimulus waveform
    """
    fs, stim = wavfile.read(path)

    return fs, stim


def load_aqua_cfu(path):
    """
    Load aqua CFU data

    Params:
    -------
    path: str, path to the aqua CFU data file

    Returns:
    --------
    cfus: dict, dictionary of CFU data with keys: 'footprint', 'f', 'dff', 'evt'
        footprint: np.ndarray, 2D array of the CFU footprint
        f: np.ndarray, 1D array of the CFU fluorescence
        dff: np.ndarray, 1D array of the CFU dff
        evt: np.ndarray, 1D array of the CFU events (binary)
    """
    data = io.loadmat(path, struct_as_record=True, squeeze_me=True)

    footprint = data['cfuInfo1'][:, 2]
    f_ = data['cfuInfo1'][:, 4]
    f = np.empty((len(f_), len(f_[0])))
    for i in range(len(f_)):
        f[i, :] = f_[i]

    dff_ = data['cfuInfo1'][:, 5]
    dff = np.empty((len(dff_), len(dff_[0])))
    for i in range(len(dff_)):
        dff[i, :] = dff_[i]

    evt_ = data['cfuInfo1'][:, 3]
    evt = np.empty((len(evt_), len(evt_[0])))
    for i in range(len(evt_)):
        evt[i, :] = evt_[i]

    cfus = {'footprint': footprint, 'f': f, 'dff': dff, 'evt': evt}

    return cfus


def load_aqua_outputs(path):
    """
    Load aqua outputs

    Params:
    -------
    path: str, path to the AQuA2 output file containing the 'res' variable

    Returns:
    --------
    outputs: dict, dictionary of aqua outputs with keys: 'res
        res: dict, dictionary of AQuA2 outputs
    """
    data = io.loadmat(path, struct_as_record=True, squeeze_me=True)

    outputs = {'res': data['res']}

    return outputs
