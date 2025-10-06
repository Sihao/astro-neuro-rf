from rastermap import Rastermap
import numpy as np
from scipy.signal import spectrogram
from sklearn.decomposition import PCA
from scipy.fft import fft2, fftshift


def get_rmap_idx(traces, n_clusters=9, locality=0.5, time_lag_window=5):
    """Compute rastermap embedding and sort traces by embedding

    Parameters
    ----------
    traces : array
        Array with shape (n_neurons, n_frames). The fluorescence traces of each neuron.
    n_clusters : int, optional
        Number of clusters to compute. Set to correspond to number of stimuli. Default is 9.
    locality : float, optional
        Locality in sorting is low here to get more global sorting (this is a value from 0-1). Default is 0.5.
    time_lag_window : int, optional
        Use future timepoints to compute correlation. Default is 5.

    Returns
    -------
    isort : array
        Array with shape (n_neurons,). The indices of the sorted neurons.
    """

    # Run rastermap
    model = Rastermap(n_clusters=n_clusters,  # number of clusters to compute
                      n_PCs=512,  # number of PCs to use
                      locality=locality,
                      # locality in sorting is low here to get more global sorting (this is a value from 0-1)
                      time_lag_window=5,  # use future timepoints to compute correlation
                      grid_upsample=10,  # default value, 10 is good for large recordings
                      ).fit(traces)
    y = model.embedding  # neurons x 1
    isort = model.isort

    return isort


def trim_audio(waveform, fs, framerate, n_pre, n_frames):
    """ Trim audio file to fit stimulus post-DeepInterpolation where frames were removed.

    Parameters
    ----------
    waveform : array
        The audio waveform.
    fs : int
        The sampling frequency of the waveform.
    framerate : float
        The framerate of the imaging.
    n_pre :
        The number of frames removed at the start.
    n_frames :
        The number of frames in the imaging.

    Returns
    -------
    trim_waveform : array
        The trimmed audio waveform.
    """
    seconds_pre = n_pre / framerate

    recording_time = n_frames / framerate

    # Trim audio
    start_cut = np.floor(seconds_pre * fs)
    end_cut = np.floor((seconds_pre + recording_time) * fs)
    trim_waveform = waveform[int(start_cut):int(end_cut)]

    return trim_waveform


def get_compressed_psd(waveform, fs, low_cut=32e3, high_cut=96e3, n_bins=32, percentile=95):
    """Compute the power spectral density of the waveform. And do some clipping and compression.

    Parameters
    ----------
    waveform : array
        The audio waveform.
    fs : int
        The sampling frequency of the waveform.
    low_cut : float, optional
        The lowest frequency to keep in Hz. Default is 32 kHz
    high_cut : float, optional
        The highest frequency to keep in Hz. Default is 96 kHz
    n_bins : int, optional
        The number of frequency bins to compress the data into. Default is 32.
    percentile : int, optional
        The percentile to clip the data at before computing the power spectral density. Default is 95.

    Returns
    -------
    f : array
        The frequency vector.
    t : array
        The time vector.
    Sxx_compressed_dB : array
        The compressed power spectral density.
    """
    f, t, Sxx = spectrogram(waveform, fs, nperseg=2**10, noverlap=2**0, nfft=2**12)

    # Remove any frequencies below 32 Khz
    Sxx = Sxx[f > low_cut, :]
    f = f[f > low_cut]
    # Remove any frequencies above 96 Khz
    Sxx = Sxx[f < high_cut, :]
    f = f[f < high_cut]

    # Compress frequency axis into 32 bins
    bin_edges = np.linspace(0, len(f), n_bins + 1)
    bin_edges = bin_edges.astype(int)
    Sxx_compressed = np.zeros((n_bins, Sxx.shape[1]))
    for i in range(n_bins):
        Sxx_compressed[i, :] = np.mean(Sxx[bin_edges[i]:bin_edges[i + 1], :], axis=0)

    # Only take positive decibel values
    Sxx_compressed_dB = 20 * np.log10(Sxx_compressed)
    Sxx_compressed_dB[Sxx_compressed_dB < 0] = 0

    f_compressed = f[bin_edges[:-1]]

    return f_compressed, t, Sxx_compressed_dB


def decompose_strf(strf, n_lags, n_components):
    """
    Split STRF into segments and perform PCA on the segments.

    Parameters
    ----------
    strf : np.ndarray
        The STRF to decompose. Expected shape (n_frequencies, n_time)
    n_lags : int
        Number of lags to use in the decomposition. I.e time points for the segments.
    n_components : int
        Number of components to use in the PCA.

    Returns
    -------
    pca_data : np.ndarray
        The PCA data. Expected shape (n_time, n_components)
    pca_input : np.ndarray
        The input before PCA. Expected shape (n_lags * n_frequencies, n_time)
    pca : sklearn.decomposition.PCA
        The PCA object.
    """
    lagged_strf = np.zeros((n_lags, strf.shape[0], strf.shape[1]))
    for lag in range(n_lags):
        lagged_strf[lag, :, :] = np.roll(strf, lag, axis=1)
    # Cut off the first n_lags frames
    lagged_strf = lagged_strf[:, :, n_lags:]

    # Unroll dim 0 and 1 into a single dimension
    pca_input = np.zeros((n_lags * lagged_strf.shape[1], lagged_strf.shape[2]))
    for lag in range(n_lags):
        pca_input[lag * strf.shape[0]: (lag + 1) * strf.shape[0], :] = lagged_strf[lag, :, :]

    # PCA
    pca = PCA(n_components=n_components, whiten=True)
    pca_data = pca.fit_transform(pca_input.T)

    # Print max explained variance
    print('Max explained variance:', np.sum(pca.explained_variance_ratio_))

    return pca_data, pca_input, pca


def resample_pca(pca_data, t, fs_target, n_samples, shift=0):
    """ Resample PCA data to match the target sampling frequency by selecting the nearest frame, explicitly not
    interpolating.

    Parameters
    ----------
    pca_data : np.ndarray
        The PCA data to resample. Expected shape (n_samples, n_components)
    t : np.ndarray
        The time vector of the PCA data (from the spectrogram)
    fs_target : int
        The target sampling frequency
    n_samples : int
        The number of samples to resample to
    shift : int, optional
        The number of samples to shift the resampling by. This is useful if the stimulus occurs before the activity.

    Returns
    -------
    resampled_pca_data : np.ndarray
        The resampled PCA data. Expected shape (n_samples, n_components)
    resampled_t : np.ndarray
        The resampled time vector. Expected shape (n_samples,)
    """

    # Resample
    resampled_pca_data = np.zeros((n_samples, pca_data.shape[1]))
    for i in range(n_samples):
        # Find time point in the new fs
        time_point = i / fs_target
        # Find the nearest time point in the original data which occurs before the time point
        time_diffs = t - time_point
        time_diffs[time_diffs > 0] = np.inf
        # Find the index of the minimum time difference
        # This ensures we always take the closest time point that is before the current time point
        subsample_i = np.argmin(np.abs(time_diffs))
        if subsample_i >= shift:
            subsample_i -= shift
        resampled_pca_data[i, :] = pca_data[subsample_i, :]

    # Resample time vector
    resampled_t = np.linspace(0, n_samples / fs_target, n_samples)

    return resampled_pca_data, resampled_t


def compute_cosine_similarity(y_test, y_pred):
    """Compute the cosine similarity between two arrays.

    Parameters
    ----------
    y_test : np.ndarray
        The test data. Expected shape (n_samples, n_features)
    y_pred : np.ndarray
        The predicted data. Expected shape (n_samples, n_features)

    Returns
    -------
    cosine_similarity : float
        The cosine similarity between the two arrays.
    """
    cosine_sim = np.sum(y_test * y_pred, axis=1) / (np.linalg.norm(y_test, axis=1) * np.linalg.norm(y_pred, axis=1))
    return cosine_sim


def get_modulation_spectrum(spectrogram):
    """
    Returns the modulation spectrum of the input spectrogram. The modulation spectrum is the
    2D-Fourier transform of the input spectrogram with the zero-frequency centred.
    :param spectrogram: Numpy array representing a spectrogram, with the first dimension being
    the frequencies and the second dimension the time.
    :return: Numpy array representing the modulation spectrum of the spectrogram.
    """

    mod_spec = fft2(spectrogram)
    mod_spec = fftshift(mod_spec)

    # Take the absolute value of the complex result
    mod_spec = np.abs(mod_spec)

    # Take the logarithm of the result to visualise differences better
    mod_spec = np.log10(mod_spec)

    # Only take top half of fft2 output
    mod_spec = mod_spec[0:int(np.ceil(mod_spec.shape[0] / 2)), :]

    return mod_spec


def get_spectrum_projections(modulation_spectrum):
    """
    Calculate the projections of the modulation spectrum on both the temporal axis
    and the frequency axis.
    :param modulation_spectrum: Modulation spectrum as numpy array. Where the first
    dimension are the frequency modulations and the second axis are the temporal modulations
    :return:
        - omega_t: temporal modulation projection
        - omega_f: frequency modulation projection
    """
    # Temporal modulations
    omega_t = np.mean(modulation_spectrum, axis=0)

    # Frequency modulations
    omega_f = np.flip(np.mean(modulation_spectrum, axis=1))

    # Normalise to 0-1 range
    omega_t = omega_t - np.min(omega_t)
    omega_f = omega_f - np.min(omega_f)

    omega_t = omega_t / np.max(omega_t)
    omega_f = omega_f / np.max(omega_f)

    return omega_t, omega_f


def flatten_strfs(strf_list):
    """
    Flatten a list of 2D STRFs into a list of 1D vectors

    Parameters
    ----------
    strf_list : list of np.ndarray
        List of STRFs to flatten. Each STRF is expected to be a 2D array.

    Returns
    -------
        List of flattened STRFs, each as a 1D numpy array.
    """
    return np.array([strf.flatten() for strf in strf_list])