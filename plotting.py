import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl
import scipy
import seaborn as sns
import pandas as pd

plt.rcParams['axes.titlesize'] = 10
plt.rcParams['axes.labelsize'] = 8
plt.rcParams['xtick.labelsize'] = 8
plt.rcParams['ytick.labelsize'] = 8
# Set standard figure size
plt.rcParams['figure.figsize'] = [18.3 / 2.54, 9 / 2.54]
# Set title padding
plt.rcParams['axes.titlepad'] = 16.8

font_size = 10.45619
# plot_font = 'Arial'
plot_font = 'Helvetica'

def set_style():
    """Set the style of the plots.
    Will run when this module is imported.
    """

    # Set font

    # plt.rcParams['font.family'] = plot_font

    # Set font size
    plt.rcParams['font.size'] = font_size

    # Make title font bold
    plt.rcParams['axes.titleweight'] = 'bold'

    # Remove top and right spines by default
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False

    # Set default axes labels
    mpl.rcParams['axes.formatter.limits'] = (0, 0)  # Use scientific notation for all numbers
    mpl.rcParams['axes.formatter.useoffset'] = False  # Disable offset notation
    mpl.rcParams['axes.formatter.use_mathtext'] = True  # Use MathText for better appearance

    # Set line color
    plt.rcParams['axes.prop_cycle'] = plt.cycler(color=['#458B74', '#F0B92B', '#CD2BF0', '#F0302B'])


# Run style settings upon import
set_style()


def rasterplot(in_data, framerate=10, figsize=(5.1088, 1.126)):
    """
    Plot a rasterplot of the data.

    Parameters
    ----------
    in_data : np.ndarray
        Expected shape (n_trials, n_time)
    framerate : float
        Framerate of the data in Hz. Default is 10 Hz.

    Returns
    -------
    fig : plt.Figure
        Figure object
    ax : plt.Axes
        Axes object
    """
    n_trials, n_time = in_data.shape

    fig, ax = plt.subplots(figsize=figsize)
    for trial in range(n_trials):
        occurences = in_data[trial, :]  * (trial) + 1

        # Make all zeros nan
        occurences[occurences == 1] = np.nan
        # Time vector
        time_vector = np.arange(0, n_time) / framerate
        # Pick first colour of cycler
        colour = plt.rcParams['axes.prop_cycle'].by_key()['color'][0]
        ax.scatter(time_vector, occurences, s=1.5, color=colour)
    # Remove y and left spine
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)

    # Set y label
    ax.set_ylabel('Trials')

    # Set x label
    ax.set_xlabel('Time (s)')

    fig.tight_layout()

    return fig, ax


def plot_usv_spec(Sxx, f, t, freq_slice=None, time_slice=None, figsize=(2.3, 1.1)):
    """
    Plot the spectrogram of the USV data

    Parameters
    ----------
    Sxx : np.ndarray
        Spectrogram data. Expected shape (n_frequencies, n_time) Already in decibels
    f : np.ndarray
        Frequency vector
    t : np.ndarray
        Time vector
    freq_slice : tuple
        Frequency slice to plot. Tuple of (start_freq, end_freq) in Hz
        Default is None, which plots the entire spectrogram
    time_slice : tuple
        Time slice to plot. Tuple of (start_time, end_time) in seconds
        Default is None, which plots the entire spectrogram
    figsize : tuple
        Figure size in inches
    Returns
    -------
    fig : plt.Figure
        Figure object
    ax : plt.Axes
        Axes object
    """
    fig, ax = plt.subplots(figsize=figsize)

    if freq_slice is not None:
        start_freq, end_freq = freq_slice
        start_idx = np.argmin(np.abs(f - start_freq))
        end_idx = np.argmin(np.abs(f - end_freq))
        Sxx = Sxx[start_idx:end_idx, :]
        f = f[start_idx:end_idx]

    if time_slice is not None:
        start_time, end_time = time_slice
        start_idx = np.argmin(np.abs(t - start_time))
        end_idx = np.argmin(np.abs(t - end_time))
        Sxx = Sxx[:, start_idx:end_idx]
        t = t[start_idx:end_idx]

    ax.imshow(Sxx, aspect='auto', cmap='gray_r', origin='lower', extent=[t[0], t[-1], f[0], f[-1]])
    # ax.set_xlabel('Time (s)')
    ax.set_ylabel('Frequency (Hz)')

    # Grid off
    # ax.set_yticks([])
    ax.set_xticks([])
    # Determine length on axis equal to 1 second
    # Draw small arrow orthogonal arrows in bottrom left corner with time annotation
    min_x = np.min(t) + 0.01617
    min_y = np.min(f)

    # Draw 0.1 sec annotation
    # Override rcParams fontsize
    plt.rcParams['font.size'] = plt.rcParams['axes.labelsize']
    ax.annotate(' 0.1 s', xy=(min_x, min_y), xytext=(min_x + 0.1, min_y), va='center',
                arrowprops=dict(arrowstyle='-', shrinkA=0, shrinkB=0, capstyle='butt',
                                color='black', lw=1, relpos=(0, 0.5)),
                bbox=dict(boxstyle='square,pad=-0.1', fc='none', ec='none'))
    # Reset font size
    plt.rcParams['font.size'] = font_size

    # ax.spines['top'].set_visible(False)
    # ax.spines['right'].set_visible(False)
    # ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)

    return fig, ax


def plot_test_sample_MLP(y_test, pca, n_lags, n_bins, input_idx=[0], binsizes=(1,1), figsize=(2.875, 2.875/3)):
    """

    Parameters
    ----------
    y_test : np.ndarray
        Expected shape (n_samples, n_components)
    pca : sklearn.decomposition.PCA
    n_lags : int
        Number of lags
    n_bins : int
        Number of frequency bins
    input_idx : list
        List of indices of the test samples to plot
    binsizes : tuple
        Tuple of (Hz, s) to determine the resolution of the pixels
    figsize : tuple
        Figure size in inches
    """
    n_components = pca.components_.shape[0]

    # Reconstruct the test sample into STRF space
    reconstructed_y_test = np.zeros((y_test.shape[0], n_bins * n_lags))
    for comp in range(n_components):
        reconstructed_y_test += np.outer(y_test[:, comp], pca.components_[comp, :])

    # Plot the reconstructed STRF
    fig, ax = plt.subplots(1, len(input_idx), figsize=figsize)

    for i, idx in enumerate(input_idx):
        ax[i].imshow(reconstructed_y_test[idx, :].reshape(n_lags, n_bins).T, cmap='gray_r', vmin=0, origin='lower')
        # Set aspect ratio to n_lags/n_bins
        ax[i].set_aspect(n_lags/n_bins)

        ax[i].set_xticks([])
        ax[i].set_yticks([])
        ax[i].set_xticklabels([])
        ax[i].set_yticklabels([])

        # Bounding box on
        ax[i].spines['top'].set_visible(True)
        ax[i].spines['right'].set_visible(True)
        ax[i].spines['bottom'].set_visible(True)
        ax[i].spines['left'].set_visible(True)

        # Only annotate first one
        if i == 0:
            min_x = 0
            min_y = 0
            # Draw 0.1 sec annotation
            t_step_size = 0.05 / binsizes[1]
            f_step_size = 30000 / binsizes[0]
            # Determine
            plt.rcParams['font.size'] = plt.rcParams['axes.labelsize']
            ax[i].annotate(' 0.05 s', xy=(min_x, min_y-6.8), xytext=(min_x + t_step_size, min_y-6.8), xycoords='axes pixels',
                           textcoords='axes pixels', va='center',
                           arrowprops=dict(arrowstyle='-', color='black', shrinkA=0, shrinkB=0, capstyle='butt'),
                           bbox=dict(boxstyle='square,pad=-0.1', fc='none', ec='none'))

            ax[i].annotate(' 30 kHz', xy=(min_x-5, min_y), xytext=(min_x-5, min_y + f_step_size), xycoords='axes pixels',
                           textcoords='axes pixels', ha='center',
                           arrowprops=dict(arrowstyle='-', color='black', shrinkA=0, shrinkB=0, capstyle='butt'), rotation=90,
                           bbox=dict(boxstyle='square,pad=-0.1', fc='none', ec='none'))

            # Reset font size
            plt.rcParams['font.size'] = font_size

            ax[i].spines['left'].set_visible(False)

    return fig, ax


def plot_trace(trace, fs, figsize=(4.3, 1.6), title=None):
    """
    Plot a trace of the data.

    Parameters
    ----------
    trace : np.ndarray
        Expected shape (n_time,)
    fs : float
        Sampling frequency
    figsize : tuple
        Figure size in inches
    title : str, optional
        Title of the plot

    Returns
    -------
    fig : plt.Figure
        Figure object
    ax : plt.Axes
        Axes object
    """
    n_time = trace.shape[0]

    fig, ax = plt.subplots(1, 1, figsize=figsize)

    time_vector = np.arange(n_time) / fs
    ax.plot(time_vector, trace, linewidth=0.66)

    # Remove axes
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)

    ax.set_xticks([])
    ax.set_yticks([])

    if title:
        ax.set_title(title)

    return fig, ax


def plot_cfu_joy(cfu_traces, fs, mean_flag=False, trial_to_plot=0, figsize=(4.3, 1.6)):
    """
    Plot a joyplot of the CFU traces across the CFUs, averaging all trials.

    Parameters
    ----------
    cfu_traces : np.ndarray
        Expected shape (n_trials, n_time, n_cfus)
    fs : float
        Sampling frequency
    mean_flag : bool, optional
        If True, plot the mean of the traces across trials. Default is False, which plots all traces.
    trial_to_plot : int, optional
        Index of trial to plot. Default is 0, which plots the first trial. Only used if mean_flag is False.

    figsize : tuple
        Figure size in inches
    Returns
    -------
    fig : plt.Figure
        Figure object
    ax : plt.Axes
        Axes object
    """
    n_trials, n_time, n_cfus = cfu_traces.shape

    # Plot cfu traces
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    # Zscore cfu traces
    cfu_traces_zscore = scipy.stats.zscore(cfu_traces, axis=1)
    for cfu in range(n_cfus):
        if mean_flag:
            # Plot mean trace across trials
            ax.plot(np.nanmean(cfu_traces_zscore[:, 120:-120, cfu], axis=0) + cfu*1.618*2, label=f'CFU {cfu}', linewidth=0.66)
        else:
            # Plot first n trials as a continuous trace
            # Construct continuous trace
            ax.plot(cfu_traces_zscore[trial_to_plot, 120:-120, cfu] + cfu*1.618*2, label=f'CFU {cfu}', linewidth=0.66)
        ax.set_prop_cycle(None)

    # Remove axes
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    plt.rcParams['font.size'] = plt.rcParams['axes.labelsize']

    ax.annotate(' 5 s', xy=(0, -n_cfus * 0.135), xytext=(fs*5, -n_cfus * 0.135),
                   xycoords='data',
                   textcoords='data', va='center',
                   arrowprops=dict(arrowstyle='-', color='black', shrinkA=0, shrinkB=0, capstyle='butt'),
                   bbox=dict(boxstyle='square,pad=-0.1', fc='none', ec='none'))

    ax.annotate(' 1 z', xy=(-n_time * 0.0314, 0), xytext=(-n_time * 0.0314, 1), xycoords='data',
                   textcoords='data', ha='center',
                   arrowprops=dict(arrowstyle='-', color='black', shrinkA=0, shrinkB=0, capstyle='butt'), rotation=90,
                   bbox=dict(boxstyle='square,pad=-0.1', fc='none', ec='none'))

    plt.rcParams['font.size'] = font_size

    return fig, ax


def plot_accuracy(accuracy_list, null_accuracy_list, figsize=(1.6, 1.75), label='Astrocyte', metric='Cosine similarity'):
    """
    Plot a stripplot of the correlation values

    Parameters
    ----------
    accuracy_list : list
        List of accuracies values computed by scoring of choice
    null_accuracy_list : list
        List of null accuracies values computed by scoring of choice on shuffled data.
    figsize : tuple
        Figure size in inches
    label : str
        Label associated with the accuracy values of the data, null accuracy will be labelled 'Null model'
    metric : str
        Metric name to be displayed on the y-axis
    Returns
    -------
    fig : plt.Figure
        Figure object
    ax : plt.Axes
        Axes object
    """
    fig, ax = plt.subplots(figsize=figsize)

    df = pd.DataFrame({'Accuracy': accuracy_list, 'Null model': null_accuracy_list})
    ax.set_ylabel(metric)
    sns.stripplot(data=df, ax=ax)
    # Make 'Null' data grey
    ax.get_children()[1].set_facecolor('grey')
    # Set y ticks to regular format instead of scientific notation
    ax.yaxis.get_major_formatter().set_scientific(False)
    # Remove bottom
    ax.spines['bottom'].set_visible(False)
    fig.tight_layout()
    return fig, ax


def plot_significant_features(sig_feats):
    """
    Plot a jitter plot to compare the number of excitatory and inhibitory features

    Parameters
    ----------
    sig_feats : np.ndarray
        Significant features. Expected shape (n_cfus, 2). First column is excitatory, second column is inhibitory

    Returns
    -------
    fig : plt.Figure
        Figure object
    ax : plt.Axes
        Axes object
    """
    fig, ax = plt.subplots(figsize=(2.875, 2.875/3))

    # Plot jitter plot
    # Create a dataframe with the data
    df = pd.DataFrame({'Excitatory': sig_feats[:, 0], 'Inhibitory': sig_feats[:, 1]})
    # Plot the data
    sns.stripplot(data=df, ax=ax)
    # Set y ticks to regular format instead of scientific notation
    ax.yaxis.get_major_formatter().set_scientific(False)
    # Remove bottom
    ax.spines['bottom'].set_visible(False)
    # Remove ticks
    ax.set_xticks([])
    ax.set_yticks([])
    # Set x labels
    ax.set_xticklabels(['Excitatory', 'Inhibitory'])
    # Set y label
    ax.set_ylabel('Number of significant features')
    # Set title
    ax.set_title('Significant features')
    # Set x limits
    ax.set_xlim([-0.5, 1.5])
    # Set y limits
    ax.set_ylim([0, np.max(sig_feats) + 1])

    # Indicate significance
    import statannotations
    statannotations.Annotator(ax, [(0, 1)], [(0, 0)], data=df).configure(text_format='star').apply_and_annotate()

    return fig, ax


def plot_strf_embeddings(embeddings, labels, figsize=(2.875, 2.875), title=None, xlabel='UMAP 1', ylabel='UMAP 2'):
    """
    Plot the STRF embeddings in a scatter plot.

    Parameters
    ----------
    embeddings : np.ndarray
        Expected shape (n_samples, n_components)
    labels : list
        List of labels for each sample. Expected order is ['pos', 'neg', 'h'], corresponding to
        inhibitory, excitatory and linear strfs.
    figsize : tuple
        Figure size in inches
    title : str
        Title of the plot
    xlabel : str
        Label for the x-axis
    ylabel : str
        Label for the y-axis

    Returns
    -------
    fig : plt.Figure
        Figure object
    ax : plt.Axes
        Axes object
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Assign ID to labels if they are not already numeric
    if not np.issubdtype(type(labels[0]), np.number):
        unique_labels = np.unique(labels)
        label_to_id = {label: i for i, label in enumerate(unique_labels)}
        labels = [label_to_id[label] for label in labels]

    # Make color array based on custom array
    cmap = ['#FF81C0', '#458B74', '#FAC205']
    cmap = cmap[0:len(np.unique(labels))]
    # Scatter plot with labels as colors
    scatter = ax.scatter(embeddings[:, 0], embeddings[:, 1], c=labels,
                         cmap=mpl.colors.ListedColormap(cmap), s=16, alpha=0.66)

    # Create a legend
    legend_labels = [label for label in unique_labels]

    # Expland top right corner to make space for legend
    # Get current limits
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    ax.set_xlim([xlim[0], np.max(embeddings[:, 0]) * 1.6])
    ax.set_ylim([ylim[0], np.max(embeddings[:, 1]) * 1.2])

    handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=cmap[i], markersize=5) for i in range(len(legend_labels))]
    ax.legend(handles, legend_labels, title='STRF Type', loc='upper left', fontsize=8, title_fontsize=10)


    # Set title and labels if provided
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    # Remove ticks
    ax.set_xticks([])
    ax.set_yticks([])

    # Remove tick labels
    ax.set_xticklabels([])
    ax.set_yticklabels([])

    fig.tight_layout()

    return fig, ax


def plot_reconstruction_comparison(Sxx_compressed_dB, pca_recon, f, t, figsize=(6.5, 2.3)):
    fig, ax = plt.subplots(2, 1, figsize=figsize)
    ax[0].imshow(Sxx_compressed_dB, aspect='auto', origin='lower',
                     extent=(t[0], t[-1], f[0], f[-1]), vmin=0, cmap='gray_r')
    ax[0].set_title('Original spectrogram')
    ax[0].set_ylabel('')
    # Remove bottom spine and tick (labels)
    ax[0].spines['bottom'].set_visible(False)
    ax[0].tick_params(axis='x', which='both', bottom=False, labelbottom=False)

    ax[1].imshow(pca_recon, aspect='auto', origin='lower',
                        extent=(t[0], t[-1], f[0], f[-1]), vmin=0, cmap='gray_r')

    ax[1].set_title('PCA reconstructed\nspectrogram')
    ax[1].set_xlabel('Time (s)')
    ax[1].set_ylabel('')
    fig.supylabel('Frequency (Hz)', fontsize=font_size)
    fig.tight_layout()
    return fig, ax


def plot_feature_dist(in_data, log=True,
                      figsize=(4.36, 1.62),  title=None, xlabel='Feature unit', ylabel='Count'):
    """
    Visualise the distribution of a feature across samples in a swarm plot.

    Parameters
    ----------
    in_data : np.ndarray
        Expected shape (n_samples,)
    log : bool, optional
        If True, plot the data on a logarithmic scale. Default is True.
    figsize : tuple
        Figure size in inches
    title : str, optional
        Title of the plot
    xlabel : str, optional
        Label for the x-axis, i.e. 'm^2' for area, 's' for time, etc
    ylabel : str, optional
        Label for the y-axis

    Returns
    -------
    fig : plt.Figure
        Figure object
    ax : plt.Axes
        Axes object
    """
    fig, ax = plt.subplots(2, sharex=True, gridspec_kw={"height_ratios": (.383, .617)}, figsize=figsize)
    # Minimise spacing between rows
    fig.subplots_adjust(hspace=-0.01)
    ax[1].hist(in_data, bins=64, edgecolor='black', linewidth=0.5)
    # Set y scale to logarithmic if log is True
    if log:
        ax[1].set_yscale('log')
        # Increase upper y limit to ensure at least two y ticks
        ax[1].set_ylim([1, np.max(ax[1].get_ylim()[1] * 1.2)])



    # Draw horizontal boxplot on top of histogram, show maximum and minimum, adjust width to 2.7
    ax[0].violinplot(in_data, vert=False, showmeans=True, showmedians=False, widths=2.7,
                     showextrema=True, points=1000, bw_method='silverman')


    # Remove y ticks
    ax[0].set_yticks([])
    # Remove x ticks on top
    ax[0].spines['top'].set_visible(False)
    ax[0].spines['right'].set_visible(False)
    ax[0].spines['left'].set_visible(False)
    ax[0].spines['bottom'].set_visible(False)

    if title:
        ax[0].set_title(title)
    if xlabel:
        ax[1].set_xlabel(xlabel)
    if ylabel:
        ax[1].set_ylabel(ylabel)
    fig.tight_layout()

    return fig, ax


def plot_umap(embedding, labels=None, color_list=None, figsize=(2.875, 2.875), title=None, xlabel='UMAP 1', ylabel='UMAP 2'):
    """
    Plot a UMAP embedding.

    Parameters
    ----------
    embedding : np.ndarray
        Expected shape (n_samples, n_components)
    labels : list, optional
        List of labels for each sample. If None, all samples will be plotted in the same color.
    color_list : list, optional
        List of colors for each label. If None, a default colormap will be used.
    figsize : tuple
        Figure size in inches
    title : str, optional
        Title of the plot
    xlabel : str, optional
        Label for the x-axis
    ylabel : str, optional
        Label for the y-axis

    Returns
    -------
    fig : plt.Figure
        Figure object
    ax : plt.Axes
        Axes object
    """
    fig, ax = plt.subplots(figsize=figsize)

    if labels is not None:
        # Assign ID to labels if they are not already numeric
        if not np.issubdtype(type(labels[0]), np.number):
            unique_labels = np.unique(labels)
            label_to_id = {label: i for i, label in enumerate(unique_labels)}
            labels = [label_to_id[label] for label in labels]
        else:
            unique_labels = np.unique(labels)

        # If cmap is not provided, use viridis
        if color_list is not None:
            scatter = ax.scatter(embedding[:, 0], embedding[:, 1], c=color_list, s=5, alpha=0.66, rasterized=True)
        else:
            scatter = ax.scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap='viridis', s=5, alpha=0.66,
                                 rasterized=True)

    else:
        ax.scatter(embedding[:, 0], embedding[:, 1], s=5, alpha=0.66, rasterized=True)

    # Set title and labels if provided
    if title:
        ax.set_title(title)

    # Remove ticks and splines
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    # Set aspect ratio to equal
    ax.set_aspect('equal')

    # Draw small arrow orthogonal arrows in bottom left corner with time annotation
    min_x = np.min(embedding[:, 0])
    min_y = np.min(embedding[:, 1])
    # Draw 0.1 sec annotation
    # Override rcParams fontsize
    plt.rcParams['font.size'] = plt.rcParams['axes.labelsize']
    # Use reverse arrow to indicate direction
    offset_x = 0.1 * (np.max(embedding[:, 0]) - np.min(embedding[:, 0]))
    offset_y = 0.1 * (np.max(embedding[:, 0]) - np.min(embedding[:, 0]))
    ax.annotate(xlabel, xy=(min_x, min_y), xytext=(min_x + offset_x, min_y), va='center',
                    arrowprops=dict(arrowstyle='<-', color='black', relpos=(0, 0.5)))

    ax.annotate(ylabel, xy=(min_x, min_y), xytext=(min_x, min_y + offset_y), ha='center',
                    arrowprops=dict(arrowstyle='<-', color='black', relpos=(0.5, 0)))

    fig.tight_layout()

    return fig, ax


def plot_footprints(cfu_footprints, im, figsize=(6.42, 4.85), title='CFU Footprints Overlay'):
    """Plot the CFU footprints overlaid on a standard deviation image.
    Parameters
    ----------
    cfu_footprints : np.ndarray
        Expected shape (n_cfus, n_pixels_x, n_pixels_y)
    im : np.ndarray
        Standard deviation image to overlay the footprints on. Expected shape (n_pixels_x, n_pixels_y)
    figsize : tuple
        Figure size in inches
    title : str, optional
        Title of the plot

    Returns
    -------
    fig : plt.Figure
    Figure object
    ax : plt.Axes
    """
    fig, ax = plt.subplots(figsize=figsize)

    ax.imshow(im, cmap='gray', interpolation='none')

    # Make custom colormap for footprints based in viridis, but with alpha = 0 for values below 0.1
    cmap = sns.color_palette("viridis", as_cmap=True)
    cmap.set_under('none')
    # Set alpha for values below 0.1
    cfu_footprints = np.ma.masked_where(cfu_footprints < 0.1, cfu_footprints)
    cfu_footprints = np.ma.masked_array(cfu_footprints, mask=np.isnan(cfu_footprints))

    for i in range(cfu_footprints.shape[0]):
        # Plot each footprint in a different colour
        ax.imshow(cfu_footprints[i].T / cfu_footprints.shape[0] + i / cfu_footprints.shape[0], cmap=cmap, vmin=0.1,
                  vmax=np.max(cfu_footprints[i]), alpha=0.5, interpolation='none')
        # Annotate number of CFU in center of footprint
        # Find peak idx in footprint
        peak_idx = np.unravel_index(np.argmax(cfu_footprints[i, :, :]), cfu_footprints[i, :, :].shape)
        ax.text(peak_idx[0], peak_idx[1], str(i + 1), color='white', fontsize=18, ha='center', va='center')
    ax.set_title(title)

    # Remove all spines and ticks
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    fig.tight_layout()

    return fig, ax


def plot_principle_angle_distributions(principle_angles, xticklabels=None, figsize=(2.875, 2.875), title='Principle Angle Distribution'):
    """
    Plot the distribution of principle angles in a histogram.

    Parameters
    ----------
    principle_angles :list
        List of np.ndarray of principle angles in degrees. Each element in list represents a different comparison.
    xticklabels : list, optional
        List of labels for the x-axis. If None, no labels will be set. Expected to be same length as principle_angles.
    figsize : tuple
        Figure size in inches
    title : str, optional
        Title of the plot

    Returns
    -------
    fig : plt.Figure
        Figure object
    ax : plt.Axes
        Axes object
    """
    fig, ax = plt.subplots(figsize=figsize)

    import seaborn as sns
    # Grid off
    sns.stripplot(data=principle_angles, ax=ax, color='#458B74', alpha=0.66)
    ax.set_xticklabels(xticklabels if xticklabels is not None else [''] * len(principle_angles))

    ax.set_ylabel('Principle angle (degrees)')
    fig.tight_layout()

    return fig, ax