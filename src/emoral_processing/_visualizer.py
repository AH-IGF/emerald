

import matplotlib.pyplot as plt
import matplotlib.colors as colors
# from matplotlib.colors import LinearSegmentedColormap


import uncertainties as unc
import uncertainties.unumpy as unp
import numpy as np
import xarray as xr
try: 
    import cupy as cp
except ImportError:
    print("CuPy is not installed. Falling back to NumPy if available.")
import pandas as pd

import seaborn as snr

import os
from emoral_processing import _smoothing
# from numba import jit, float64, int64


def dataLabel(dataframe):
    labelPC = [label for label in dataframe.columns if '_ph' in label and 'Unnamed' not in label and 'alt' not in label]
    labelAD = [label for label in dataframe.columns if '_an' in label and 'Unnamed' not in label and 'alt' not in label]
    labelAL = [label for label in dataframe.columns if 'Unnamed' not in label and 'alt' not in label]
    return labelAL, labelAD, labelPC

# otriginal
# def plot_all_channels(dataframe, title="Give Title", psave=False):
#     dataframe = dataframe.head(1500)  # to limit plotting up to 1500 * 3.75 m
#     ch_label = dataLabel(dataframe)[0]  # all channel
#     ch_labelAD = dataLabel(dataframe)[1]  # all channel

#     fig, axs = plt.subplots(2, (len(ch_labelAD)), figsize=(20, 20), sharey=True)
#     n, nAD, nPC = 0, 0, 0
#     altitude = dataframe['altitude']

#     for channel in ch_label:
#         ch_sig = dataframe[channel]
#         # axs[n].set_title(f'Channel: {channel}')
#         if "_ph" in channel:
#             mode = 0
#             n = nPC
#             nPC += 1
#             xlabel = 'counts'
#         elif "_an" in channel:
#             mode = 1
#             n = nAD
#             nAD += 1
#             xlabel = 'mV'
#         else:
#             print(channel)
#             continue
#         # --> plotting fitted data
#         sig_values = np.array([unc.nominal_value(val) for val in ch_sig])
#         sig_errors = np.array([unc.std_dev(val) for val in ch_sig])

#         # axs[n].fill_between(sig_values - sig_errors, sig_values + sig_errors, altitude, color='grey', alpha=0.6)
#         axs[mode, n].errorbar(sig_values, altitude, xerr=sig_errors, color='grey', alpha=0.6)
#         axs[mode, n].plot(sig_values, altitude, '-', label=channel)  # plotting the avg data

#         # axs[n].plot(remove_outliers(df_sig[channel]),altitude,'.-',label="no_outliner")

#         axs[mode, n].set_xlabel('[au]')
#         axs[mode, n].set_ylim(0, max(altitude))
#         # axs[n].legend()
#         axs[mode, n].set_title(channel, fontsize=10)
#         axs[0, 0].set_xlabel(xlabel)
#         axs[1, 0].set_xlabel(xlabel)

#     axs[0, 0].set_ylabel('altitude a.g.l [m]')
#     axs[1, 0].set_ylabel('altitude a.g.l [m]')
#     fig.subplots_adjust(wspace=0.1, hspace=0.2)
#     fig.suptitle(title, fontsize=24)

def plot_channel(ax, sig_values, sig_errors, altitude, channel, xlabel):
    ax.errorbar(sig_values, altitude, xerr=sig_errors, fmt='o', color='grey', alpha=0.6)
    ax.plot(sig_values, altitude, '-', label=channel)
    ax.set_xlabel(xlabel)
    ax.set_ylim(0, max(altitude))
    ax.set_title(channel, fontsize=10)

def plot_all_channels(dataframe, title="Give Title", psave=False, limit=1500):
    dataframe = dataframe.head(limit)  # limit the number of data points
    channels = dataLabel(dataframe)  # get all channel labels

    fig, axs = plt.subplots(2, len(channels), sharey=True, figsize=(20,20))  # create subplots
    counts = {"_ph": 0, "_an": 0}
    labels = {"_ph": 'counts', "_an": 'mV'}

    for channel in channels:
        if "_ph" in channel or "_an" in channel:
            mode = 0 if "_ph" in channel else 1
            sig_values = np.array([unc.nominal_value(val) for val in dataframe[channel]])
            sig_errors = np.array([unc.std_dev(val) for val in dataframe[channel]])
            plot_channel(axs[mode, counts[channel[-3:]]], 
                         sig_values, 
                         sig_errors, 
                         dataframe['altitude'], 
                         channel, 
                         labels[channel[-3:]])
            counts[channel[-3:]] += 1

    axs[0, 0].set_ylabel('Altitude a.g.l [m]')
    axs[1, 0].set_ylabel('Altitude a.g.l [m]')
    fig.suptitle(title, fontsize=24)

    if psave:
        plt.savefig('output.png')


def plot_all_channels_gpu_v_1(dataframe, dataframe_std, title="Give Title", ymin=250, ymax=4000, psave=False):
    dataframe = dataframe[dataframe['altitude'] <= ymax]  # To limit plotting up to 1500 * 3.75 m
    dataframe_std = dataframe_std[dataframe_std['altitude'] <= ymax]  # To limit plotting up to 1500 * 3.75 m

    ch_label = dataLabel(dataframe)[0]  # All channels
    ch_labelAD = dataLabel(dataframe)[1]  # AD channels

    fig, axs = plt.subplots(2, (len(ch_labelAD)), figsize=(20, 20), sharey=True)
    n, nAD, nPC = 0, 0, 0
    altitude = dataframe['altitude']

    for channel in ch_label:
        ch_sig = dataframe[channel]  # Convert to CuPy array
        ch_std = dataframe_std[channel]  # Convert to CuPy array
        # axs[n].set_title(f'Channel: {channel}')
        if "_ph" in channel:
            mode = 0
            n = nPC
            nPC += 1
            xlabel = 'counts'
        elif "_an" in channel:
            mode = 1
            n = nAD
            nAD += 1
            xlabel = 'mV'
        else:
            print(channel)
            continue
        # --> plotting fitted data
        sig_values = cp.array([(val) for val in ch_sig])  # Convert to CuPy array
        sig_errors = cp.array([(val) for val in ch_std])  # Convert to CuPy array

        axs[mode, n].errorbar(cp.asnumpy(sig_values), cp.asnumpy(altitude), xerr=cp.asnumpy(sig_errors),
                              color='grey', alpha=0.6)
        axs[mode, n].plot(cp.asnumpy(sig_values), cp.asnumpy(altitude), '-', label=channel)  # plotting the avg data
        # x_min = cp.nanmin(sig_values)
        x_max = sig_values.max()
        axs[mode, n].set_xlabel(xlabel)
        axs[mode, n].set_ylim(ymin, cp.asnumpy(max(altitude)))  # Convert back to NumPy array
        #axs[mode, n].set_xlim(0, x_max*1.1)  # Convert back to NumPy array
        axs[mode, n].set_title(channel, fontsize=10)
        axs[0, 0].set_xlabel(xlabel)
        axs[1, 0].set_xlabel(xlabel)

    axs[0, 0].set_ylabel('altitude a.g.l [m]')
    axs[1, 0].set_ylabel('altitude a.g.l [m]')
    fig.subplots_adjust(wspace=0.1, hspace=0.2)
    fig.suptitle(title, fontsize=24)


def plot_all_channels_glued_gpu_v_1(dataframe, dataframe_std, ymin=250, maxAlti = 4000, lwidth = 2, title="Give Title", psave=False, pdir:str=''):
    dataframe = dataframe[dataframe['altitude']<=maxAlti]  # To limit plotting up to 1500 * 3.75 m
    dataframe_std = dataframe_std[dataframe_std['altitude']<=maxAlti]  # To limit plotting up to 1500 * 3.75 m
    ch_label = [label for label in dataframe.columns if 'altitude' not in label]  # All channels    
    fig, axs = plt.subplots(1, (len(ch_label)), figsize=(20, 10), sharey=True)
    altitude = dataframe['altitude']
    n = 0
    for channel in ch_label:
        ch_sig = dataframe[channel]  # Convert to CuPy arraya
        ch_std = dataframe_std[channel]  # Convert to CuPy arraya
        sig_values = cp.array([val for val in ch_sig])  # Convert to CuPy array
        sig_errors = cp.array([val for val in ch_std])  # Convert to CuPy array

        # Create upper and lower error bounds
        _upper = sig_values + sig_errors
        _lower = sig_values - sig_errors

        # axs[n].errorbar(cp.asnumpy(sig_values), cp.asnumpy(altitude), xerr=cp.asnumpy(sig_errors),
        #                 color='grey', alpha=0.6)
        axs[n].plot(cp.asnumpy(sig_values), cp.asnumpy(altitude), linewidth=lwidth, label=channel)  # plotting the avg data
        # Use fill_between to fill the region between upper and lower bounds
        axs[n].fill_betweenx(cp.asnumpy(altitude), cp.asnumpy(_upper), cp.asnumpy(_lower), alpha=0.5, label='Error', color='gray')

        axs[n].plot(cp.asnumpy([0]*len(sig_values)), cp.asnumpy(altitude), '--')       

        axs[n].set_ylim(ymin, cp.asnumpy(max(altitude)))  # Convert back to NumPy array
        axs[n].set_title(channel, fontsize=10)
        axs[n].set_xlabel('[a.u.]')
        
        n += 1

    axs[0].set_ylabel('altitude a.g.l [m]')
    fig.subplots_adjust(wspace=0.1, hspace=0.2)
    fig.suptitle(title, fontsize=24)
    if psave: plt.savefig(f'{pdir}\\{title}.png', dpi=300, bbox_inches='tight')


def plot_channel_gpu(dataframe, 
                     channel, ylimit=14000, 
                     title="Give title"):
    """_summary_

    Args:
        dataframe (_type_): _description_
        channel (_type_): _description_
        ylimit (int, optional): _description_. Defaults to 14000.
        title (str, optional): _description_. Defaults to "Give title".
    """
    dataframe = dataframe[dataframe['altitude'] <= ylimit]
    ch_sig = dataframe[channel]

    altitude = dataframe['altitude']
    sig_values = cp.array([unc.nominal_value(val) for val in ch_sig])  # Convert to CuPy array
    sig_errors = cp.array([unc.std_dev(val) for val in ch_sig])  # Convert to CuPy array

    plt.figure(figsize=(8, 8))
    plt.errorbar(cp.asnumpy(sig_values), cp.asnumpy(altitude), xerr=cp.asnumpy(sig_errors), color='grey', alpha=0.5)
    plt.plot(cp.asnumpy(sig_values), cp.asnumpy(altitude), '-', label=channel)  # plotting the avg data

    if '_an' in channel:
        xlabel = "mV"
    elif '_pc' in channel:
        xlabel = "counts"
    else: xlabel = 'a.u.'
    plt.ylim(0, ylimit)  # Convert back to NumPy array
    plt.title(channel, fontsize=10)
    plt.xlabel(xlabel)
    plt.ylabel('altitute a.g.l. [m]')


def plot_channel_gpu(dataframe, dataframe_std, channel, ymin=250, ylimit=14000, title="Give title"):
    dataframe = dataframe[dataframe['altitude'] <= ylimit]
    dataframe_std = dataframe_std[dataframe_std['altitude'] <= ylimit]
    ch_sig = dataframe[channel]
    ch_std = dataframe_std[channel]

    altitude = dataframe['altitude']
    sig_values = cp.array([(val) for val in ch_sig])  # Convert to CuPy array
    sig_errors = cp.array([(val) for val in ch_std])  # Convert to CuPy array

    plt.figure(figsize=(8, 8))
    plt.errorbar(cp.asnumpy(sig_values), cp.asnumpy(altitude), xerr=cp.asnumpy(sig_errors), color='grey', alpha=0.5)
    plt.plot(cp.asnumpy(sig_values), cp.asnumpy(altitude), '-', label=channel)  # plotting the avg data

    if '_an' in channel:
        xlabel = "mV"
    elif '_pc' in channel:
        xlabel = "counts"
    plt.ylim(ymin, ylimit)  # Convert back to NumPy array
    plt.title(channel, fontsize=10)
    plt.xlabel(xlabel)
    plt.ylabel('altitude a.g.l [m]')


def plot_profile(profile, std, altitude, plotSTD=False, lwidth=2, ymin=250, ymax=14000, xrange: list = False, xname='au', resolution=1, title="Give title"):
    plt.figure(figsize=(4, 8))
    # Apply resolution setting
    profile = profile[::resolution]
    std     = std[::resolution]
    altitude = altitude[::resolution]
    if plotSTD: 
        # plt.errorbar(profile, altitude, xerr=abs(std), color='grey', alpha=0.5)
        # Create upper and lower error bounds
        _upper = profile + std
        _lower = profile - std
        # Use fill_between to fill the region between upper and lower bounds
        plt.fill_betweenx(cp.asnumpy(altitude), cp.asnumpy(_upper), cp.asnumpy(_lower), alpha=0.5, label='Error', color='gray')

    plt.plot(profile, altitude, 'green', linewidth=lwidth)  # plotting the avg data
    if xrange:
        xmin,xmax = xrange[0], xrange[1]
    else:
        xmin = np.nanmin(profile[int(ymin/3.75):int(ymax/3.75)])
        xmax = np.nanmax(profile[int(ymin/3.75):int(ymax/3.75)])
    xlabel = xname
    plt.ylim(ymin, ymax)  # Convert back to NumPy array
    plt.xlim(xmin,xmax)
    plt.title(title, fontsize=10)
    plt.xlabel(xlabel)
    plt.ylabel('altitute a.g.l. [m]')


def plot_three_profiles(GF_355, GF_532, GF_1064, altitude_355, altitude_532, altitude_1064, title="title", ymin=250, ymax=4000, xrange=False, xname='a.u', resolution=1, psave=False):


    # Apply resolution setting
    GF_355 = GF_355[::resolution]
    altitude_355 = altitude_355[::resolution]
    
    GF_532 = GF_532[::resolution]
    altitude_532 = altitude_532[::resolution]

    GF_1064 = GF_1064[::resolution]
    altitude_1064 = altitude_1064[::resolution]
    
    snr.set_style("whitegrid")
    plt.figure(figsize=(4, 8))

    plt.plot(GF_1064, altitude_1064, 'red', linewidth=2, label="1064")  
    plt.plot(GF_532, altitude_532, 'green', linewidth=2, label="532")  
    plt.plot(GF_355, altitude_355, 'blue', linewidth=2, label="355")  
    plt.plot([0]*len(altitude_355), altitude_355, '--', linewidth=1) 

    if xrange: 
        xmin, xmax = xrange[0], xrange[1]
    else:
        xmin = np.nanmin(GF_355[int(ymin/3.75):int(ymax/3.75)])
        xmax = np.nanmax(GF_355[int(ymin/3.75):int(ymax/3.75)])

    plt.ylim(ymin, ymax) 
    plt.xlim(xmin, xmax)
    plt.title(title, fontsize=10)
    plt.legend()
    plt.xlabel(xname)
    plt.ylabel('altitude a.g.l. [m]')
    
    if psave:
        plt.savefig(f'{title}.png', dpi=300, bbox='tight')
    
    plt.show()


    
# GPU accelaration with numba (not ready)
# from numba import jit
import uncertainties.unumpy as unp
import uncertainties as unc

# @jit(nopython=True)
def get_nominal_values(ch_sig):
    return np.array([unp.nominal_value(val) for val in ch_sig])


# @jit(nopython=True)
def get_std_devs(ch_sig):
    return np.array([unp.std_dev(val) for val in ch_sig])


def plot_all_channels_gpu_v_2(dataframe, title="Give Title", psave=False):
    dataframe = dataframe.head(1500)  # to limit plotting up to 1500 * 3.75 m
    ch_label = dataLabel(dataframe)[0]  # all channel
    ch_labelAD = dataLabel(dataframe)[1]  # all channel

    fig, axs = plt.subplots(2, (len(ch_labelAD)), figsize=(20, 20), sharey=True)
    n, nAD, nPC = 0, 0, 0
    altitude = dataframe['altitude']

    for channel in ch_label:
        ch_sig = dataframe[channel].to_numpy()

        # --> plotting fitted data
        sig_values = get_nominal_values(ch_sig)
        sig_errors = get_std_devs(ch_sig)

        if "_ph" in channel:
            mode = 0
            n = nPC
            nPC += 1
            xlabel = 'counts'
        elif "_an" in channel:
            mode = 1
            n = nAD
            nAD += 1
            xlabel = 'mV'
        else:
            print(channel)
            continue

        # axs[n].fill_between(sig_values - sig_errors, sig_values + sig_errors, altitude, color='grey', alpha=0.6)
        axs[mode, n].errorbar(sig_values, altitude, xerr=sig_errors, color='grey', alpha=0.6)
        axs[mode, n].plot(sig_values, altitude, '-', label=channel)  # plotting the avg data

        # axs[n].plot(remove_outliers(df_sig[channel]),altitude,'.-',label="no_outliner")

        axs[mode, n].set_xlabel('[au]')
        axs[mode, n].set_ylim(0, max(altitude))
        # axs[n].legend()
        axs[mode, n].set_title(channel, fontsize=10)
        axs[0, 0].set_xlabel(xlabel)
        axs[1, 0].set_xlabel(xlabel)

    axs[0, 0].set_ylabel('altitude a.g.l [m]')
    axs[1, 0].set_ylabel('altitude a.g.l [m]')
    fig.subplots_adjust(wspace=0.1, hspace=0.2)
    fig.suptitle(title, fontsize=24)


# Quicklook generator 
# Plotting function for a subset of the data
def plot_quicklook_subset(dataset: xr.Dataset, start_time_idx: int = 0, end_time_idx: int = 10, channel: int = 0):
    subset_data = dataset.isel(time=slice(start_time_idx, end_time_idx))
    num_channels = len(subset_data["channels"])
    fig, axes = plt.subplots(num_channels, 1, figsize=(10, 4*num_channels), sharex=True)
    
    i = channel
    im = axes[i].imshow(subset_data["lidar_signal"][:, i, :].T, aspect='auto', origin='lower', cmap='viridis')
    axes[i].set_title(f"Channel: {subset_data['channels'].values[i]}")
    axes[i].set_ylabel("Data Points")
    fig.colorbar(im, ax=axes[i], orientation='vertical', label='Lidar Signal')
    
    axes[-1].set_xlabel("Time")
    plt.tight_layout()
    plt.show()

def plot_quicklook_subset_channel(dataset: xr.Dataset, 
                                  varName: "lidar_signal",
                                  start_time_idx: int = 0, 
                                  end_time_idx: int = 10, 
                                  channel: int = 0, 
                                  max_data_point = None, 
                                  logScale = False,
                                  vmin: float = None, 
                                  vmax: float = None,
                                  pSave=False,pPath='',pZoom=False):
    """
    Plots a subset of the 'lidar_signal' for a selected channel in a colormap plot with customization options.
    
    Parameters:
    - dataset (xr.Dataset): Input xarray dataset containing the 'lidar_signal' variable.
    - start_time_idx (int): Starting index for the time dimension subset.
    - end_time_idx (int): Ending index for the time dimension subset.
    - channel (int): Index of the channel to be plotted.
    - max_data_point (int): Maximum data point to be plotted.
    - vmin (float): Minimum value for colormap range.
    - vmax (float): Maximum value for colormap range.
    """
    
    subset_data = dataset.isel(time=slice(start_time_idx, end_time_idx))
    if max_data_point:
        try: subset_data = subset_data.isel(points=slice(0, max_data_point))
        except: subset_data = subset_data.isel(altitude=slice(0, max_data_point))
        
        # Find the global maximum value in the dataset
    global_max = np.nanmax(subset_data[varName])

    # Normalize the data by dividing by the global maximum
    normalized_data = subset_data[varName] / global_max

    fig, ax = plt.subplots(figsize=(10, 4))
    
   

    if logScale: 
        # Determine the extent of the axes. For example:
        x_min, x_max = subset_data['acquisition_time'].values.min(), subset_data['acquisition_time'].values.max()
        y_min, y_max = subset_data['altitude'].values.min(), subset_data['altitude'].values.max()
        # for custom colormap:
        # Define a list of colors. The list must be in the order of the colormap (bottom to top).
        # Define the color transition points
        cmap_colors = [
            (0.0, 'white'),  # White at the top
            (0.1, 'indigo'),    # Red
            (0.2, 'blue'), # Yellow
            (0.5, 'green'),  # Green
            (0.7, 'yellow'),   # Blue
            (0.9, 'red'), # Indigo
            (1.0, 'black')   # Black at the bottom
        ]

        # Create a new colormap with a name, and a number of points which define the transition
        # You can increase the number of points for a smoother gradient
        n_points = len(cmap_colors)*100
        custom_colormap = colors.LinearSegmentedColormap.from_list("custom_colormap", cmap_colors, N=n_points)
        
        # im = ax.imshow(subset_data[varName][:, channel, :].T, aspect='auto', origin='lower', cmap=custom_cmap, norm=colors.LogNorm(vmin=vmin, vmax=vmax), extent=(x_min, x_max, y_min, y_max))
        im = ax.imshow(normalized_data[:, channel, :].T, aspect='auto', origin='lower', cmap=custom_colormap, norm=colors.LogNorm(vmin=vmin, vmax=vmax), extent=(x_min, x_max, y_min, y_max))
    else: im = ax.imshow(subset_data[varName][:, channel, :].T, aspect='auto', origin='lower', cmap='viridis', vmin=vmin, vmax=vmax)
    measurement_start = subset_data.acquisition_time[0]
    start_date = f"{measurement_start.dt.year.values}-{measurement_start.dt.month.values}-{measurement_start.dt.day.values}"
    start_time = f"{measurement_start.dt.hour.values}:{measurement_start.dt.minute.values}"
    measurement_stop = subset_data.acquisition_time[-1]
    stop_date = f"{measurement_stop.dt.year.values}-{measurement_stop.dt.month.values}-{measurement_stop.dt.day.values}"
    stop_time = f"{measurement_stop.dt.hour.values}:{measurement_stop.dt.minute.values}"


    try: ax.set_title(f"System:{subset_data.System}, Channel: {subset_data['channel_str'].values[channel]}\nMeasurement Time: D{start_date} T{start_time} -- D{stop_date} T{stop_time}\nMeasurement Coordinates (Longitude: {subset_data.Longitude_degrees_east}, Latitude: {subset_data.Latitude_degrees_north}, Altitude: {subset_data.Altitude_meter_asl} m [a.s.l])")
    except: ax.set_title(f"System:{subset_data.Lidar_Name }, Channel: {subset_data['channel_str'].values[channel]}\nMeasurement Time: D{start_date} T{start_time} -- D{stop_date} T{stop_time}\nMeasurement Coordinates (Longitude: {subset_data.Longitude_degrees_east}, Latitude: {subset_data.Latitude_degrees_north}, Altitude: {subset_data.Altitude_meter_asl} m [a.s.l])")
    
    ax.set_ylabel("Range above the lidar [m]")
    fig.colorbar(im, ax=ax, orientation='vertical', label='Range Corrected Signal [au]', pad=0.01)    
    # Rotate the x-axis labels to be diagonal (for example, at a 45 degree angle)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Redraw the figure to ensure the update is displayed
    plt.draw()
    ax.set_xlabel("Measurement Time [UTC]")
    fig.tight_layout()
    plt.tight_layout()

    start_time = '_'.join(start_time.split(':'))
    if pSave: 
        
        if pZoom: file_name = f'qck_{start_date}({start_time})_{subset_data.channel_str.values[channel]} (zoomed in).png'
        else: file_name = f'qck_{start_date}({start_time})_{subset_data.channel_str.values[channel]}.png'
        # plt.savefig(f'{pPath}\\qck_{start_date}({start_time})_{subset_data.channel_str.values[channel]} (zoomed in).png', dpi=300, bbox_inches='tight')
        # Construct the file path
        
        file_path = os.path.join(pPath, file_name)

        # Overwrite the file if it exists
        if os.path.exists(file_path): os.remove(file_path)  # Remove the file if it exists

        # Save the figure
        plt.savefig(file_path, dpi=300, bbox_inches='tight')
    
    # plt.show()({start_time})


def plot_signal_matrix(signal_matrix, acquisition_time_matrix, dateTime_matrix, altitude, ch_name, 
                       date_matrix, logScale=True, normalize=False, custom_vmin=None, custom_vmax=None, 
                       ptitle='Range-Corrected-Signal', psave=True, outDir='', scalebin = 121):
    # Set default vmin and vmax if not provided
    
            # Find the global maximum value in the dataset
    global_max = np.nanmax(signal_matrix)
    global_min = np.nanmin(signal_matrix)

    # Normalize the data by dividing by the global maximum
    if normalize: signal_matrix = (signal_matrix - global_min) / (global_max - global_min)  # Normalize the rcs values

    vmin = custom_vmin if custom_vmin is not None else np.nanmin(signal_matrix)  # Find the global minimum value in the dataset
    vmax = custom_vmax if custom_vmax is not None else np.nanmax(signal_matrix)  # Find the global maximum value in the dataset

    # Define custom colormap
    cmap_colors = [
        (0.0, 'white'),  # White at the top
        (0.1, 'indigo'),    # Red
        (0.2, 'blue'),      # Yellow
        (0.5, 'green'),     # Green
        (0.7, 'yellow'),    # Blue
        (0.9, 'red'),       # Indigo
        (1.0, 'black')      # Black at the bottom
    ]

    n_points = len(cmap_colors) * 100
    custom_colormap = colors.LinearSegmentedColormap.from_list("custom_colormap", cmap_colors, N=n_points)

    # Plotting
    plt.figure(figsize=(20, 5))
    if logScale:
        if custom_vmax or custom_vmin is not None:         
            plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, norm=colors.LogNorm(vmin=vmin, vmax=vmax))
        else:
            try:
                vmax = (np.nanmax(signal_matrix[0:scalebin][:])) * 1.3
                # vmin = (np.nanmin(signal_matrix[0:scalebin][:])) * 0.5
                vmin = np.nanmin(signal_matrix[0:scalebin][signal_matrix[0:scalebin] > 0]) * 0.5
                # vmax = (np.isnan(signal_matrix[0:121][:])).mean() *1.3
                # vmin = abs((np.isnan(signal_matrix[0:121][:])).mean() - (np.isnan(signal_matrix[0:121][:]).std())) * 0.5
                print(vmin, vmax)
            except Exception as e:
                print(e)
                vmin, vmax = 1e-3, 0.2
            plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, norm=colors.LogNorm(vmin=vmin, vmax=vmax))
        plt.colorbar(label='Signal Strenght a.u. (log scale)', pad=0.01)
    else:
        if custom_vmax or custom_vmin is not None:   
            plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, vmin=vmin, vmax=vmax)
        else:
            try:
                # vmax = (np.nanmax(signal_matrix[0:121][:]))
                vmin = (np.nanmin(signal_matrix[121:421][:])) * 0.5
                vmax = (np.isnan(signal_matrix[0:scalebin][:])).mean() *1.3
                # vmin = ((np.isnan(signal_matrix[0:scalebin][:])).mean() - (np.isnan(signal_matrix[0:scalebin][:]).std())) * 0.5
                
            except Exception as e:
                print(e)
                vmin, vmax = 1e-3, 0.2
            plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, vmin=vmin, vmax=vmax)
        plt.colorbar(label='Signal Strenght a.u.', pad=0.01)
        # if ptitle == 'Range-Corrected-Signal': plt.colorbar(label='Signal Strenght a.u.', pad=0.01)
        # else: plt.colorbar(label='Signal Strength a.u.', pad=0.01)
    
    ## Development:
            # for i in range(121, signal_matrix.shape[0]):
            # # Check if the row contains only NaN values
            # if not np.all(np.isnan(signal_matrix[i][:])):
            #     # Apply smoothing only if the row is not all NaNs
    # print(np.nanmax(signal_matrix[121][:]))
    # print(np.nanmin(signal_matrix[121][:]))
    
    plt.xlabel('Time [UTC]')
    plt.ylabel('Range above the lidar [km]')

    
    # date_matrix = sorted(list(date_matrix))
    date_matrix = ((date_matrix))
    print(date_matrix)
    if len((date_matrix)) > 1: date = f'{(dateTime_matrix)[0]} - {(dateTime_matrix)[-1]}'
    else: 
        try: date = (date_matrix)[0]
        except: date = date_matrix
    
    plt.title(f'{ptitle} - {ch_name} \n{date}')

    # Set new x-axis labels
    if len(dateTime_matrix) > 24: step_size_x = int(len(dateTime_matrix) / 24)#6  # Step size for ticks
    else: step_size_x = int(len(dateTime_matrix) / 2)
    # print(step_size_x)
    # if dateTime_matrix!= None:
    tick_positions_x = np.arange(0, len(dateTime_matrix), step_size_x)
    tick_labels_x = np.array(dateTime_matrix)[tick_positions_x]
    # else:
    #     tick_positions_x = np.arange(0, len(acquisition_time_matrix), step_size_x)
    #     tick_labels_x = np.array(acquisition_time_matrix)[tick_positions_x]

    plt.xticks(ticks=tick_positions_x, labels=tick_labels_x, rotation=45, ha='right')

    # Set new y-axis labels
    step_size_y = int(len(altitude) / 10)  # Step size for ticks
    
    
    tick_positions_y = np.arange(0, len(altitude), step_size_y)
    # print(len(tick_positions_y))
    tick_labels_y = np.round(altitude / 1e3, 1)[tick_positions_y]
    # print(altitude)
    # print(step_size_y)
    # print(tick_labels_y)
    # print(tick_positions_y)
    
    plt.yticks(ticks=tick_positions_y, labels=tick_labels_y, ha='right')
    # print(round(max(altitude) / 1e3,0))
    # plt.ylim(top=round(max(altitude), 0))  # Set the y-axis limit to the maximum altitude in km
    plt.tight_layout()
    # plt.subplots_adjust(wspace=0.01)
    dataTitle = date  # convert to prper string formatl, eplace '\\' with '_' and remove ':', '/', etc.
    try: dataTitle = dataTitle.replace('\\', '_').replace(':', '_').replace('/', '_')
    except: dataTitle = list(dataTitle)[0].replace('\\', '_').replace(':', '_').replace('/', '_')
    if psave: plt.savefig(os.path.join(outDir, f'{ptitle} - {dataTitle} - {ch_name}.png'), dpi=300, bbox_inches='tight')


    plt.show()   
    plt.close()

# def plot_signal_matrix_v2(signal_matrix, dateTime_matrix, altitude, ch_name, 
#                        date_matrix, logScale=True, normalize=False, custom_vmin=None, custom_vmax=None, custom_ymax=None,
#                        ptitle='Range-Corrected-Signal', psave=True, outDir='', scalebin = 121):
#     # Set default vmin and vmax if not provided
    
#             # Find the global maximum value in the dataset
#     global_max = np.nanmax(signal_matrix)
#     global_min = np.nanmin(signal_matrix)

#     if custom_ymax is not None: 
#         signal_matrix = signal_matrix[:int(custom_ymax/3.75), :] #custom_ymax -> in meters
#         altitude = altitude[:int(custom_ymax/3.75)] #custom_ymax -> in meters
    
#     # Normalize the data by dividing by the global maximum
#     if normalize: signal_matrix = (signal_matrix - global_min) / (global_max - global_min)  # Normalize the rcs values

#     vmin = custom_vmin if custom_vmin is not None else np.nanmin(signal_matrix)  # Find the global minimum value in the dataset
#     vmax = custom_vmax if custom_vmax is not None else np.nanmax(signal_matrix)  # Find the global maximum value in the dataset

#     # Define custom colormap
#     cmap_colors = [
#         (0.0, 'white'),  # White at the top
#         (0.1, 'indigo'),    # Red
#         (0.2, 'blue'),      # Yellow
#         (0.5, 'green'),     # Green
#         (0.7, 'yellow'),    # Blue
#         (0.9, 'red'),       # Indigo
#         (1.0, 'black')      # Black at the bottom
#     ]

#     n_points = len(cmap_colors) * 100
#     custom_colormap = colors.LinearSegmentedColormap.from_list("custom_colormap", cmap_colors, N=n_points)

#     # Plotting
#     plt.figure(figsize=(20, 5))
#     if logScale:
#         if custom_vmax or custom_vmin is not None:   
            
#             plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, norm=colors.LogNorm(vmin=vmin, vmax=vmax))
#         else:
#             try:
#                 vmax = (np.nanmax(signal_matrix[0:scalebin][:])) * 1.3
#                 # vmin = (np.nanmin(signal_matrix[0:scalebin][:])) * 0.5
#                 vmin = np.nanmin(signal_matrix[0:scalebin][signal_matrix[0:scalebin] > 0]) * 0.5
#                 # vmax = (np.isnan(signal_matrix[0:121][:])).mean() *1.3
#                 # vmin = abs((np.isnan(signal_matrix[0:121][:])).mean() - (np.isnan(signal_matrix[0:121][:]).std())) * 0.5
#                 print(vmin, vmax)
#             except Exception as e:
#                 print(e)
#                 vmin, vmax = 1e-3, 0.2
#             plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, norm=colors.LogNorm(vmin=vmin, vmax=vmax))
#         plt.colorbar(label='Signal Strenght a.u. (log scale)', pad=0.01)
#     else:
#         if custom_vmax or custom_vmin is not None:   
#             plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, vmin=vmin, vmax=vmax)
#         else:
#             try:
#                 # vmax = (np.nanmax(signal_matrix[0:121][:]))
#                 vmin = (np.nanmin(signal_matrix[121:421][:])) * 0.5
#                 vmax = (np.isnan(signal_matrix[0:scalebin][:])).mean() *1.3
#                 # vmin = ((np.isnan(signal_matrix[0:scalebin][:])).mean() - (np.isnan(signal_matrix[0:scalebin][:]).std())) * 0.5
                
#             except Exception as e:
#                 print(e)
#                 vmin, vmax = 1e-3, 0.2
#             plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, vmin=vmin, vmax=vmax)
#         plt.colorbar(label='Signal Strenght a.u.', pad=0.01)
#         # if ptitle == 'Range-Corrected-Signal': plt.colorbar(label='Signal Strenght a.u.', pad=0.01)
#         # else: plt.colorbar(label='Signal Strength a.u.', pad=0.01)
    
#     ## Development:
#             # for i in range(121, signal_matrix.shape[0]):
#             # # Check if the row contains only NaN values
#             # if not np.all(np.isnan(signal_matrix[i][:])):
#             #     # Apply smoothing only if the row is not all NaNs
#     # print(np.nanmax(signal_matrix[121][:]))
#     # print(np.nanmin(signal_matrix[121][:]))
    
#     plt.xlabel('Time [UTC]')
#     plt.ylabel('Range above the lidar [km]')
#     # date_matrix = sorted(list(date_matrix))
#     date_matrix = ((date_matrix))
#     print(date_matrix)
#     if len((date_matrix)) > 1: date = f'{(dateTime_matrix)[0]} - {(dateTime_matrix)[-1]}'
#     else: 
#         try: date = (date_matrix)[0]
#         except: date = date_matrix
    
#     plt.title(f'{ptitle} - {ch_name} \n{date}')

#     # Set new x-axis labels
#     if len(dateTime_matrix) > 24: step_size_x = int(len(dateTime_matrix) / 24)#6  # Step size for ticks
#     else: step_size_x = int(len(dateTime_matrix) / 2)
#     # print(step_size_x)
#     # if dateTime_matrix!= None:
#     tick_positions_x = np.arange(0, len(dateTime_matrix), step_size_x)
#     tick_labels_x = np.array(dateTime_matrix)[tick_positions_x]
#     # else:
#     #     tick_positions_x = np.arange(0, len(acquisition_time_matrix), step_size_x)
#     #     tick_labels_x = np.array(acquisition_time_matrix)[tick_positions_x]

#     plt.xticks(ticks=tick_positions_x, labels=tick_labels_x, rotation=45, ha='right')

#     # Set new y-axis labels
#     step_size_y = int(len(altitude) / 10)  # Step size for ticks
#     # print(step_size_y)
#     tick_positions_y = np.arange(0, len(altitude), step_size_y)
#     # print(len(tick_positions_y))
#     tick_labels_y = np.round(altitude / 1e3, 1)[tick_positions_y]
#     plt.yticks(ticks=tick_positions_y, labels=tick_labels_y, ha='right')
#     # plt.ylim(top=round(max(altitude)))
#     plt.tight_layout()
#     # plt.subplots_adjust(wspace=0.01)
#     dataTitle = date  # convert to prper string formatl, eplace '\\' with '_' and remove ':', '/', etc.
#     try: dataTitle = dataTitle.replace('\\', '_').replace(':', '_').replace('/', '_')
#     except: dataTitle = list(dataTitle)[0].replace('\\', '_').replace(':', '_').replace('/', '_')
#     if psave: plt.savefig(os.path.join(outDir, f'{ptitle} - {dataTitle} - {ch_name}.png'), dpi=300, bbox_inches='tight')
#     plt.show()   
#     plt.close()


def plot_signal_matrix_v2(signal_matrix, dateTime_matrix, altitude, ch_name, 
                       date_matrix, logScale=True, normalize=False, custom_vmin=None, custom_vmax=None, custom_ymin=None, custom_ymax=None, custom_ylabel_text='Altitude [km a.g.l.]',
                       cmap_style='custom_colormap', ptitle='Range-Corrected-Signal', psave=True, outDir='', scalebin = 121, figSize=[16,4], Xticks=6, 
                       cleanFigure=False, cleanColorbar=False, altRes =3.75):
    # Set default vmin and vmax if not provided
    
            # Find the global maximum value in the dataset
    global_max = np.nanmax(signal_matrix)
    global_min = np.nanmin(signal_matrix)

    if custom_ymax is not None: 
        signal_matrix = signal_matrix[:int(custom_ymax/altRes), :] #custom_ymax -> in meters
        altitude = altitude[:int(custom_ymax/altRes)] #custom_ymax -> in meters
    if custom_ymin is not None:
        signal_matrix = signal_matrix[int(custom_ymin/altRes):, :] #custom_ymin -> in meters
        altitude = altitude[int(custom_ymin/altRes):] #custom_ymin -> in meters
    
    # Normalize the data by dividing by the global maximum
    if normalize: signal_matrix = (signal_matrix - global_min) / (global_max - global_min)  # Normalize the rcs values

    vmin = custom_vmin if custom_vmin is not None else np.nanmin(signal_matrix)  # Find the global minimum value in the dataset
    vmax = custom_vmax if custom_vmax is not None else np.nanmax(signal_matrix)  # Find the global maximum value in the dataset

    # Define custom colormap
    if cmap_style == 'custom_colormap':
        cmap_colors = [
            (0.0, 'white'),  # White at the top
            (0.1, 'indigo'),    # Red
            (0.2, 'blue'),      # Yellow
            (0.5, 'green'),     # Green
            (0.7, 'yellow'),    # Blue
            (0.9, 'red'),       # Indigo
            (1.0, 'black')      # Black at the bottom
        ]

        n_points = len(cmap_colors) * 100
        custom_colormap = colors.LinearSegmentedColormap.from_list("custom_colormap", cmap_colors, N=n_points)
    else: custom_colormap = cmap_style

    # Plotting
    plt.figure(figsize=(figSize[0], figSize[1]))
    if logScale:
        if custom_vmax or custom_vmin is not None:   
            
            plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, norm=colors.LogNorm(vmin=vmin, vmax=vmax))
        else:
            try:
                vmax = (np.nanmax(signal_matrix[0:scalebin][:])) * 1.3
                # vmin = (np.nanmin(signal_matrix[0:scalebin][:])) * 0.5
                vmin = np.nanmin(signal_matrix[0:scalebin][signal_matrix[0:scalebin] > 0]) * 0.5
                # vmax = (np.isnan(signal_matrix[0:121][:])).mean() *1.3
                # vmin = abs((np.isnan(signal_matrix[0:121][:])).mean() - (np.isnan(signal_matrix[0:121][:]).std())) * 0.5
                print(vmin, vmax)
            except Exception as e:
                print(e)
                vmin, vmax = 1e-3, 0.2
            plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, norm=colors.LogNorm(vmin=vmin, vmax=vmax))
        if cleanColorbar: plt.colorbar(label='', pad=0.01)
        else: plt.colorbar(label='Signal Strenght a.u. (log scale)', pad=0.01)
    else:
        if custom_vmax or custom_vmin is not None:   
            plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, vmin=vmin, vmax=vmax)
        else:
            try:
                # vmax = (np.nanmax(signal_matrix[0:121][:]))
                vmin = (np.nanmin(signal_matrix[121:421][:])) * 0.5
                vmax = (np.isnan(signal_matrix[0:scalebin][:])).mean() *1.3
                # vmin = ((np.isnan(signal_matrix[0:scalebin][:])).mean() - (np.isnan(signal_matrix[0:scalebin][:]).std())) * 0.5
                
            except Exception as e:
                print(e)
                vmin, vmax = 1e-3, 0.2
            plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, vmin=vmin, vmax=vmax)
        if cleanColorbar: plt.colorbar(label='', pad=0.01)
        else: plt.colorbar(label='Signal Strenght a.u.', pad=0.01)
        # if ptitle == 'Range-Corrected-Signal': plt.colorbar(label='Signal Strenght a.u.', pad=0.01)
        # else: plt.colorbar(label='Signal Strength a.u.', pad=0.01)
    
    ## Development:
            # for i in range(121, signal_matrix.shape[0]):
            # # Check if the row contains only NaN values
            # if not np.all(np.isnan(signal_matrix[i][:])):
            #     # Apply smoothing only if the row is not all NaNs
    # print(np.nanmax(signal_matrix[121][:]))
    # print(np.nanmin(signal_matrix[121][:]))
    
    plt.xlabel('Time [UTC]')
    ylabel_txt = custom_ylabel_text
    plt.ylabel(ylabel_txt)
    # date_matrix = sorted(list(date_matrix))
    date_matrix = ((date_matrix))
    print(date_matrix)
    if len((date_matrix)) > 1: date = f'{(dateTime_matrix)[0]} - {(dateTime_matrix)[-1]}'
    else: 
        try: date = (date_matrix)[0]
        except: date = date_matrix
    
    plt.title(f'{ptitle} - {ch_name} \n{date}')

    # Set new x-axis labels
    # Set new x-axis labels
    if Xticks is not None:            step_size_x = int(len(dateTime_matrix) / Xticks)
    else:
        if len(dateTime_matrix) > 24: 
            step_size_x = int(len(dateTime_matrix) / 24)
        else: step_size_x = int(len(dateTime_matrix) / 10)
    new_dateTime_matrix = []
    for ndate in dateTime_matrix:
        # date, time = ndate.split(' ')
        ndate = ndate.replace(' ', '\n')
        ndate = ndate.replace('T', '\n')
        new_dateTime_matrix.append(ndate)
    tick_positions_x = np.arange(0, len(dateTime_matrix), step_size_x)
    # tick_labels_x = np.array(dateTime_matrix)[tick_positions_x]
    tick_labels_x = np.array(new_dateTime_matrix)[tick_positions_x]
    # plt.xticks(tick_positions_x)
    plt.xticks(tick_positions_x, tick_labels_x, rotation=90, ha='center')
    plt.xlabel('Time [UTC]')       
    
    tick_positions_x = np.arange(0, len(dateTime_matrix), step_size_x)
    tick_labels_x = np.array(dateTime_matrix)[tick_positions_x]
    # else:
    #     tick_positions_x = np.arange(0, len(acquisition_time_matrix), step_size_x)
    #     tick_labels_x = np.array(acquisition_time_matrix)[tick_positions_x]

    # plt.xticks(ticks=tick_positions_x, labels=tick_labels_x, rotation=45, ha='right')

    # Set new y-axis labels
    step_size_y = int(len(altitude) / 10)  # Step size for ticks
    # print(step_size_y)
    tick_positions_y = np.arange(0, len(altitude), step_size_y)
    # print(len(tick_positions_y))
    tick_labels_y = np.round(altitude / 1e3, 1)[tick_positions_y]
    plt.yticks(ticks=tick_positions_y, labels=tick_labels_y, ha='right')
    try: plt.ticklabel_format(axis='z', style='sci', scilimits=(0, 0))
    except: pass
    # plt.ylim(top=round(max(altitude)))
    plt.grid(visible=True, which='both', axis='both', linestyle='--', color='k', linewidth=0.5)
    plt.tight_layout()
    # plt.subplots_adjust(wspace=0.01)
    # dataTitle = date  # convert to prper string formatl, eplace '\\' with '_' and remove ':', '/', etc.
    # try: dataTitle = dataTitle.replace('\\', '_').replace(':', '_').replace('/', '_')
    # except: dataTitle = list(dataTitle)[0].replace('\\', '_').replace(':', '_').replace('/', '_')
    try: 
        dataTitle_start = dateTime_matrix[0].replace(' ', 'T').replace(':', '').replace('/', '')
        dataTitle_end = dateTime_matrix[-1].replace(' ', 'T').replace(':', '').replace('/', '')
    except: 
        try: dataTitle_start = list(dateTime_matrix)[0].replace(' ', 'T').replace(':', '').replace('/', '')
        except: dataTitle_start = dateTime_matrix[0].replace(' ', 'T').replace(':', '').replace('/', '')
        try: dataTitle_end = list(dateTime_matrix)[-1].replace(' ', 'T').replace(':', '').replace('/', '')
        except: dataTitle_end = dateTime_matrix[-1].replace(' ', 'T').replace(':', '').replace('/', '')
    if cleanFigure:
        # remove all labels, titles, and legends
        plt.gca().set_title('')
        plt.gca().set_xlabel('')
        plt.gca().set_ylabel('')
        # remove xticks and yticks
        # plt.gca().set_xticks([])
        try: plt.gca().legend_.remove()
        except: pass  # if there is no legend, do nothing
        # also remove colorbar
    if cleanColorbar:
        # plt.colorbar(label='', pad=0.01)
        try: plt.gca().collections[0].colorbar.remove()
        except: pass  # if there is no colorbar, do nothing
        # remove ylabel in colorbar
        
    if psave: plt.savefig(os.path.join(outDir, f'{ptitle} - {dataTitle_start} - {dataTitle_end} - {ch_name}.png'), dpi=300, bbox_inches='tight')

    # plt.tight_layout()
    plt.show()   
    plt.close()
    


def plot_signal_matrix_v3(signal_matrix, dateTime_matrix, altitude, ch_name, 
                       date_matrix, logScale=True, closest_point=None, file_match=None, irow=0,
                       custom_vmin=None, custom_vmax=None, custom_ymax=None,
                       ptitle='Range-Corrected-Signal', psave=True, outDir='', scalebin = 121, figSize=[6,4], dbug=False):
    """
    Plot the signal matrix with a custom colormap and save the figure.
    Version 3.0 ==> include the option to customize the max altitude to plot and overpass line
        
        Parameters:
        signal_matrix (numpy.ndarray): The signal matrix to plot.
        dateTime_matrix (numpy.ndarray): The date and time matrix.
        altitude (numpy.ndarray): The altitude data.
        ch_name (str): The channel name.
        date_matrix (numpy.ndarray): The date matrix.
        logScale (bool): Whether to use a logarithmic scale for the color map.
        closest_point (dict): The closest point data.
        custom_vmin (float): Custom minimum value for the color map.
        custom_vmax (float): Custom maximum value for the color map.
        custom_ymax (float): Custom maximum value for the y-axis.
        ptitle (str): The title of the plot.
        psave (bool): Whether to save the plot as a PNG file.
        outDir (str): The output directory for saving the plot.
        scalebin (int): The scale bin value.
                                
    Returns:
    None
    """
    
            # Find the global maximum value in the dataset
    global_max = np.nanmax(signal_matrix)
    global_min = np.nanmin(signal_matrix)
    
        # print(closest_track, dateTime_matrix[closest_track])
    if custom_ymax is not None: 
        signal_matrix = signal_matrix[:int(custom_ymax/3.75), :] #custom_ymax -> in meters
        altitude = altitude[:int(custom_ymax/3.75)] #custom_ymax -> in meters
    
    # Normalize the data by dividing by the global maximum
    # if normalize: signal_matrix = (signal_matrix - global_min) / (global_max - global_min)  # Normalize the rcs values

    vmin = custom_vmin if custom_vmin is not None else np.nanmin(signal_matrix)  # Find the global minimum value in the dataset
    vmax = custom_vmax if custom_vmax is not None else np.nanmax(signal_matrix)  # Find the global maximum value in the dataset

    # Define custom colormap
    cmap_colors = [
        (0.0, 'white'),  # White at the top
        (0.1, 'indigo'),    # Red
        (0.2, 'blue'),      # Yellow
        (0.5, 'green'),     # Green
        (0.7, 'yellow'),    # Blue
        (0.9, 'red'),       # Indigo
        (1.0, 'black')      # Black at the bottom
    ]

    n_points = len(cmap_colors) * 100
    custom_colormap = colors.LinearSegmentedColormap.from_list("custom_colormap", cmap_colors, N=n_points)

    # Plotting
    plt.figure(figsize=(figSize[0], figSize[1]))
    if logScale:
        if custom_vmax or custom_vmin is not None:   
            
            plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, norm=colors.LogNorm(vmin=vmin, vmax=vmax))
        else:
            try:
                vmax = (np.nanmax(signal_matrix[0:scalebin][:])) * 1.3
                # vmin = (np.nanmin(signal_matrix[0:scalebin][:])) * 0.5
                vmin = np.nanmin(signal_matrix[0:scalebin][signal_matrix[0:scalebin] > 0]) * 0.5
                # vmax = (np.isnan(signal_matrix[0:121][:])).mean() *1.3
                # vmin = abs((np.isnan(signal_matrix[0:121][:])).mean() - (np.isnan(signal_matrix[0:121][:]).std())) * 0.5
                print(vmin, vmax)
            except Exception as e:
                print(e)
                vmin, vmax = 1e-3, 0.2
            plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, norm=colors.LogNorm(vmin=vmin, vmax=vmax))
        plt.colorbar(label='Signal Strenght a.u. (log scale)', pad=0.01)
    else:
        if custom_vmax or custom_vmin is not None:   
            plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, vmin=vmin, vmax=vmax)
        else:
            try:
                # vmax = (np.nanmax(signal_matrix[0:121][:]))
                vmin = (np.nanmin(signal_matrix[121:421][:])) * 0.5
                vmax = (np.isnan(signal_matrix[0:scalebin][:])).mean() *1.3
                # vmin = ((np.isnan(signal_matrix[0:scalebin][:])).mean() - (np.isnan(signal_matrix[0:scalebin][:]).std())) * 0.5
                
            except Exception as e:
                print(e)
                vmin, vmax = 1e-3, 0.2
            plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, vmin=vmin, vmax=vmax)
        plt.colorbar(label='Signal Strenght a.u.', pad=0.01)
        # if ptitle == 'Range-Corrected-Signal': plt.colorbar(label='Signal Strenght a.u.', pad=0.01)
        # else: plt.colorbar(label='Signal Strength a.u.', pad=0.01)
    
    ## Development:
            # for i in range(121, signal_matrix.shape[0]):
            # # Check if the row contains only NaN values
            # if not np.all(np.isnan(signal_matrix[i][:])):
            #     # Apply smoothing only if the row is not all NaNs
    # print(np.nanmax(signal_matrix[121][:]))
    # print(np.nanmin(signal_matrix[121][:]))
    
    plt.xlabel('Time [UTC]')
    plt.ylabel('Range above the lidar [km]')
    # date_matrix = sorted(list(date_matrix))
    date_matrix = ((date_matrix))
    # print(date_matrix)
    if closest_point is not None:
        time_overpass = closest_point['Time'] # format --> Timestamp('2025-02-18 00:03:22.759876992')
        # reformat time_overpass to have yyyy-m
        # find the index of the closest time in dateTime_matrix
        dateTime_matrix = pd.to_datetime(dateTime_matrix,  dayfirst=True)
        closest_track = np.argmin(np.abs(dateTime_matrix - time_overpass)) # find the index of the closest time in dateTime_matrix
        if dbug:
            print(time_overpass, type(time_overpass))
            print('closest_point: ', closest_track)
            print(len(dateTime_matrix))
            print(dateTime_matrix[closest_track], time_overpass)
        plt.axvline(x=closest_track, color='red', linestyle='--', linewidth=4, label=f'Overpass Time [UTC]\n{closest_point["Time"]:%Y-%m-%d %H:%M:%S}')
    plt.legend(loc='upper right', fontsize=10, frameon=True, handlelength=1.5, handleheight=0.5, borderpad=0.5)
    
    if len((date_matrix)) > 1: date = f'{(dateTime_matrix)[0]} - {(dateTime_matrix)[-1]}'
    else: 
        try: date = (date_matrix)[0]
        except: date = date_matrix
    if file_match is not None:    lidar_str = file_match['Lidar'][irow]
    else: lidar_str = 'EMORAL'
    plt.title(f'{lidar_str} {ptitle} - {ch_name} \n{date}')
    # update dateTime_matrix into only contain hour and minutes
    dateTime_only_matrix = [dt.strftime('%H:%M') for dt in dateTime_matrix]
    dateDate_only_matrix = [dt.strftime('%Y-%m-%d') for dt in dateTime_matrix]
    # add dateDate_matrix to the top of the plot
    # plt.gca().set_xticks([])  # Remove the default x-ticks
    # plt.gca().set_xticklabels([])  # Remove the default x-tick labels
    
    # Set new x-axis labels
    if len(dateTime_matrix) > 24: step_size_x = int(len(dateTime_matrix) / 24)#6  # Step size for ticks
    else: step_size_x = int(len(dateTime_matrix) / 6)
    # print(step_size_x)
    # if dateTime_matrix!= None:
    tick_positions_x = np.arange(0, len(dateTime_matrix), step_size_x)
    tick_labels_x = np.array(dateTime_only_matrix)[tick_positions_x]
    # else:
    #     tick_positions_x = np.arange(0, len(acquisition_time_matrix), step_size_x)
    #     tick_labels_x = np.array(acquisition_time_matrix)[tick_positions_x]

    plt.xticks(ticks=tick_positions_x, labels=tick_labels_x, rotation=45, ha='right')    
    
    # Set new y-axis labels
    step_size_y = int(len(altitude) / 10)  # Step size for ticks
    # print(step_size_y)
    tick_positions_y = np.arange(0, len(altitude), step_size_y)
    # print(len(tick_positions_y))
    tick_labels_y = np.round(altitude / 1e3, 1)[tick_positions_y]
    plt.yticks(ticks=tick_positions_y, labels=tick_labels_y, ha='right')
    # plt.ylim(top=round(max(altitude)))
    plt.tight_layout()
    # plt.subplots_adjust(wspace=0.01)
    dataTitle = date  # convert to prper string formatl, eplace '\\' with '_' and remove ':', '/', etc.
    try: dataTitle = dataTitle.replace('\\', '_').replace(':', '_').replace('/', '_')
    except: dataTitle = list(dataTitle)[0].replace('\\', '_').replace(':', '_').replace('/', '_')
    if psave: plt.savefig(os.path.join(outDir, f'{ptitle} - {dataTitle} - {ch_name}.png'), dpi=300, bbox_inches='tight')
    plt.show()   
    plt.close()
    
    

def plot_signal_matrix_v4(signal_matrix_list, dateTime_matrix, altitude, ch_name, 
                       date_matrix, logScale=True, normalize=False, custom_vmin=[0,0], custom_vmax=[10,10], custom_ymax=None,
                       ptitle='Range-Corrected-Signal', psave=True, outDir='', scalebin = 121):
    """
    Plot the signal matrix with a custom colormap and save the figure.      
    Version 4.0 ==> with the option to generate the quiclook for mutlliple channels at once.
    This function plots a signal matrix with a custom colormap and saves the figure.

        Parameters:
        signal_matrix (numpy.ndarray): The signal matrix to plot.
        dateTime_matrix (numpy.ndarray): The date and time matrix.
        altitude (numpy.ndarray): The altitude data.
        ch_name (str): The channel name.
        date_matrix (numpy.ndarray): The date matrix.
        logScale (bool): Whether to use a logarithmic scale for the color map.
        normalize (bool): Whether to normalize the signal matrix.
        custom_vmin (float): Custom minimum value for the color map.
        custom_vmax (float): Custom maximum value for the color map.
        custom_ymax (float): Custom maximum value for the y-axis.
        ptitle (str): The title of the plot.
        psave (bool): Whether to save the plot as a PNG file.
        outDir (str): The output directory for saving the plot.
        scalebin (int): The scale bin value.

    Returns:
        None
    """
            # Find the global maximum value in the dataset
    signal_matrix = signal_matrix_list[0]
    signal_matrix_1 = signal_matrix_list[1]
    global_max = np.nanmax(signal_matrix)
    global_min = np.nanmin(signal_matrix)

    if custom_ymax is not None: 
        signal_matrix = signal_matrix[:int(custom_ymax/3.75), :] #custom_ymax -> in meters
        signal_matrix_1 = signal_matrix_1[:int(custom_ymax/3.75), :]
        altitude = altitude[:int(custom_ymax/3.75)] #custom_ymax -> in meters
    
    # Normalize the data by dividing by the global maximum
    if normalize: 
        signal_matrix = (signal_matrix - global_min) / (global_max - global_min)  # Normalize the rcs values
        signal_matrix_1 = (signal_matrix_1 - global_min) / (global_max - global_min)  # Normalize the rcs values

    vmin    = custom_vmin[0] if custom_vmin is not None else np.nanmin(signal_matrix)  # Find the global minimum value in the dataset
    vmax    = custom_vmax[0] if custom_vmax is not None else np.nanmax(signal_matrix)  # Find the global maximum value in the dataset
    vmin_1  = custom_vmin[1] if custom_vmin is not None else np.nanmin(signal_matrix_1)  # Find the global minimum value in the dataset
    vmax_1  = custom_vmax[1] if custom_vmax is not None else np.nanmax(signal_matrix_1)  # Find the global maximum value in the dataset
    # Define custom colormap
    cmap_colors = [
        (0.0, 'white'),  # White at the top
        (0.1, 'indigo'),    # Red
        (0.2, 'blue'),      # Yellow
        (0.5, 'green'),     # Green
        (0.7, 'yellow'),    # Blue
        (0.9, 'red'),       # Indigo
        (1.0, 'black')      # Black at the bottom
    ]

    n_points = len(cmap_colors) * 100
    custom_colormap = colors.LinearSegmentedColormap.from_list("custom_colormap", cmap_colors, N=n_points)

    # Plotting
    fig, axs = plt.subplots(2, 1, figsize=(20, 10), sharex=True)
    # Plot on axs[0] instead of plt.
    # signal_matrix = signal_matrix_list[0]
    if logScale:
        if custom_vmax or custom_vmin is not None:   
            im = axs[0].imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, norm=colors.LogNorm(vmin=vmin, vmax=vmax))
            im_1 = axs[1].imshow(signal_matrix_1, aspect='auto', origin='lower', cmap=custom_colormap, norm=colors.LogNorm(vmin=vmin_1, vmax=vmax_1))
        else:
            try:
                vmax    = (np.nanmax(signal_matrix[0:scalebin][:])) * 1.3
                vmin    = np.nanmin(signal_matrix[0:scalebin][signal_matrix[0:scalebin] > 0]) * 0.5
                vmax_1  = (np.nanmax(signal_matrix_1[0:scalebin][:])) * 1.3
                vmin_1  = np.nanmin(signal_matrix_1[0:scalebin][signal_matrix_1[0:scalebin] > 0]) * 0.5
                print(vmin, vmax)
            except Exception as e:
                print(e)
                vmin, vmax = 1e-3, 0.2
                vmin_1, vmax_1 = 1e-3, 0.2
            im = axs[0].imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, norm=colors.LogNorm(vmin=vmin, vmax=vmax))
            im_1 = axs[1].imshow(signal_matrix_1, aspect='auto', origin='lower', cmap=custom_colormap, norm=colors.LogNorm(vmin=vmin_1, vmax=vmax_1))
        cbar = plt.colorbar(im, ax=axs[0], label='Fluorescence Backscatter Coeff. \n[1/Mmsr] (log scale)', pad=0.01)
        cbar_1 = plt.colorbar(im_1, ax=axs[1], label='Vol. Depolarisation Ratio\n(log scale)', pad=0.01)
    else:
        if custom_vmax or custom_vmin is not None:   
            im = axs[0].imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, vmin=vmin, vmax=vmax)
            im_1 = axs[1].imshow(signal_matrix_1, aspect='auto', origin='lower', cmap=custom_colormap, vmin=vmin_1, vmax=vmax_1)
        else:
            try:
                vmin = (np.nanmin(signal_matrix[121:421][:])) * 0.5
                vmax = (np.isnan(signal_matrix[0:scalebin][:])).mean() *1.3
                vmin_1 = (np.nanmin(signal_matrix_1[121:421][:])) * 0.5
                vmax_1 = (np.isnan(signal_matrix_1[0:scalebin][:])).mean() *1.3
            except Exception as e:
                print(e)
                vmin, vmax = 1e-3, 0.2
                vmin_1, vmax_1 = 1e-3, 0.2
            im = axs[0].imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, vmin=vmin, vmax=vmax)
            im_1 = axs[1].imshow(signal_matrix_1, aspect='auto', origin='lower', cmap=custom_colormap, vmin=vmin_1, vmax=vmax_1)
        cbar = plt.colorbar(im, ax=axs[0], label='Signal Strenght a.u.', pad=0.01)
        cbar_1 = plt.colorbar(im_1, ax=axs[1], label='Signal Strenght a.u.', pad=0.01)

    
    
    date_matrix = ((date_matrix))
    print(date_matrix)
    if len((date_matrix)) > 1: 
        date = f'{(dateTime_matrix)[0]} - {(dateTime_matrix)[-1]}'
    else: 
        try: 
            date = (date_matrix)[0]
        except: 
            date = date_matrix

    if ch_name is not None: axs[0].set_title(f'{ptitle} - {ch_name} \n{date}')
    else: axs[0].set_title(f'{ptitle} \n{date}')

    # Set new x-axis labels
    if len(dateTime_matrix) > 24: 
        step_size_x = int(len(dateTime_matrix) / 24)
    else: 
        step_size_x = int(len(dateTime_matrix) / 2)
    new_dateTime_matrix = []
    for ndate in dateTime_matrix:
        # date, time = ndate.split(' ')
        ndate = ndate.replace(' ', '\n')
        new_dateTime_matrix.append(ndate)
    tick_positions_x = np.arange(0, len(dateTime_matrix), step_size_x)
    # tick_labels_x = np.array(dateTime_matrix)[tick_positions_x]
    tick_labels_x = np.array(new_dateTime_matrix)[tick_positions_x]
    axs[-1].set_xticks(tick_positions_x)
    axs[-1].set_xticklabels(tick_labels_x, rotation=90, ha='center')
    axs[-1].set_xlabel('Time [UTC]')
    # Set new y-axis labels
    step_size_y = int(len(altitude) / 10)
    tick_positions_y = np.arange(0, len(altitude), step_size_y)
    tick_labels_y = np.round(altitude / 1e3, 1)[tick_positions_y]
    for ax in axs:
        ax.set_yticks(tick_positions_y)
        ax.set_yticklabels(tick_labels_y, ha='right')
        ax.set_ylabel('Range above the lidar [km]')

    fig.tight_layout()
    dataTitle = date  # convert to proper string format, replace '\\' with '_' and remove ':', '/', etc.
    try: dataTitle = dataTitle.replace('\\', '_').replace(':', '_').replace('/', '_')
    except: dataTitle = list(dataTitle)[0].replace('\\', '_').replace(':', '_').replace('/', '_')
    if ch_name is not None: fullTitle = f'{ptitle} - {dataTitle} - {ch_name}'
    else: fullTitle = f'{ptitle} - {dataTitle}'
    if psave: plt.savefig(os.path.join(outDir, f'{fullTitle}.png'), dpi=300, bbox_inches='tight')
    plt.show()   
    plt.close()


def plot_signal_matrix_v5(signal_matrix, dateTime_matrix, altitude, ch_name, 
                       date_matrix, logScale=True, normalize=False, custom_vmin=None, custom_vmax=None, custom_ymin=None, custom_ymax=None,
                       ptitle='Range-Corrected-Signal', psave=True, outDir='', scalebin = 121, figSize=[16,4], Xticks=6, cleanFigure=False, cleanColorbar=False, altRes =3.75):
    '''
    Plot the signal matrix with various customization options.
    Version 5 (23.10.2025) = adds custom_ymin and custom_ymax to limit altitude range.
        - change the colormap to 'jet'
        - change the colormap scaling to LogNorm when logScale is True
        - Change the colormap bar label when cleanColorbar is True
        - change the colormap range scaale to scientific notation when logScale is True and cleanColorbar is True
    Parameters:'''
    # Set default vmin and vmax if not provided
    from matplotlib.ticker import ScalarFormatter
    from matplotlib.ticker import FormatStrFormatter
            # Find the global maximum value in the dataset
    global_max = np.nanmax(signal_matrix)
    global_min = np.nanmin(signal_matrix)

    if custom_ymax is not None: 
        signal_matrix = signal_matrix[:int(custom_ymax/altRes), :] #custom_ymax -> in meters
        altitude = altitude[:int(custom_ymax/altRes)] #custom_ymax -> in meters
    if custom_ymin is not None:
        signal_matrix = signal_matrix[int(custom_ymin/altRes):, :] #custom_ymin -> in meters
        altitude = altitude[int(custom_ymin/altRes):] #custom_ymin -> in meters
    
    # Normalize the data by dividing by the global maximum
    if normalize: signal_matrix = (signal_matrix - global_min) / (global_max - global_min)  # Normalize the rcs values

    vmin = custom_vmin if custom_vmin is not None else np.nanmin(signal_matrix)  # Find the global minimum value in the dataset
    vmax = custom_vmax if custom_vmax is not None else np.nanmax(signal_matrix)  # Find the global maximum value in the dataset

    # Define custom colormap
    cmap_colors = [
        (0.0, 'white'),  # White at the top
        (0.1, 'indigo'),    # Red
        (0.2, 'blue'),      # Yellow
        (0.5, 'green'),     # Green
        (0.7, 'yellow'),    # Blue
        (0.9, 'red'),       # Indigo
        (1.0, 'black')      # Black at the bottom
    ]

    n_points = len(cmap_colors) * 100
    # custom_colormap = colors.LinearSegmentedColormap.from_list("custom_colormap", cmap_colors, N=n_points)
    custom_colormap = 'jet'

    # Plotting
    plt.figure(figsize=(figSize[0], figSize[1]))
    if logScale:
        if custom_vmax or custom_vmin is not None:   
            
            plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, norm=colors.LogNorm(vmin=vmin, vmax=vmax))
        else:
            try:
                vmax = (np.nanmax(signal_matrix[0:scalebin][:])) * 1.3
                # vmin = (np.nanmin(signal_matrix[0:scalebin][:])) * 0.5
                vmin = np.nanmin(signal_matrix[0:scalebin][signal_matrix[0:scalebin] > 0]) * 0.5
                # vmax = (np.isnan(signal_matrix[0:121][:])).mean() *1.3
                # vmin = abs((np.isnan(signal_matrix[0:121][:])).mean() - (np.isnan(signal_matrix[0:121][:]).std())) * 0.5
                print(vmin, vmax)
            except Exception as e:
                print(e)
                vmin, vmax = 1e-3, 0.2
            plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, norm=colors.LogNorm(vmin=vmin, vmax=vmax))
        if cleanColorbar: 
            cbar = plt.colorbar(label='', pad=0.01)
            cbar.formatter = ScalarFormatter(useMathText=True); cbar.formatter.set_powerlimits((-2,2)); cbar.update_ticks()
            # cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.1e'))  # e.g., 1 sig fig in sci. notation
        else: 
            cbar = plt.colorbar(label='Signal Strenght a.u. (log scale)', pad=0.01)
            # cbar = plt.colorbar()
            cbar.formatter = ScalarFormatter(useMathText=True); cbar.formatter.set_powerlimits((-2,2)); cbar.update_ticks()
            # cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.1e'))  # e.g., 1 sig fig in sci. notation
    else:
        if custom_vmax or custom_vmin is not None:   
            plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, vmin=vmin, vmax=vmax)
        else:
            try:
                # vmax = (np.nanmax(signal_matrix[0:121][:]))
                vmin = (np.nanmin(signal_matrix[121:421][:])) * 0.5
                vmax = (np.isnan(signal_matrix[0:scalebin][:])).mean() *1.3
                # vmin = ((np.isnan(signal_matrix[0:scalebin][:])).mean() - (np.isnan(signal_matrix[0:scalebin][:]).std())) * 0.5
                
            except Exception as e:
                print(e)
                vmin, vmax = 1e-3, 0.2
            plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, vmin=vmin, vmax=vmax)
        if cleanColorbar: 
            cbar = plt.colorbar(label='', pad=0.01)
            cbar.formatter = ScalarFormatter(useMathText=True); cbar.formatter.set_powerlimits((-2,2)); cbar.update_ticks()
            # cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.1e'))  # e.g., 1 sig fig in sci. notation
            
        else: 
            cbar = plt.colorbar(label='Signal Strenght a.u.', pad=0.01)
            # cbar = plt.colorbar(label='', pad=0.01)
            cbar.formatter = ScalarFormatter(useMathText=True); cbar.formatter.set_powerlimits((-2,2)); cbar.update_ticks()
            # cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.1e'))  # e.g., 1 sig fig in sci. notation
        # if ptitle == 'Range-Corrected-Signal': plt.colorbar(label='Signal Strenght a.u.', pad=0.01)
        # else: plt.colorbar(label='Signal Strength a.u.', pad=0.01)
    
    ## Development:
            # for i in range(121, signal_matrix.shape[0]):
            # # Check if the row contains only NaN values
            # if not np.all(np.isnan(signal_matrix[i][:])):
            #     # Apply smoothing only if the row is not all NaNs
    # print(np.nanmax(signal_matrix[121][:]))
    # print(np.nanmin(signal_matrix[121][:]))
    
    plt.xlabel('Time [UTC]')
    plt.ylabel('Range above the lidar [km]')
    # date_matrix = sorted(list(date_matrix))
    date_matrix = ((date_matrix))
    print(date_matrix)
    if len((date_matrix)) > 1: date = f'{(dateTime_matrix)[0]} - {(dateTime_matrix)[-1]}'
    else: 
        try: date = (date_matrix)[0]
        except: date = date_matrix
    
    plt.title(f'{ptitle} - {ch_name} \n{date}')

    # Set new x-axis labels
    # Set new x-axis labels
    if Xticks is not None:            step_size_x = int(len(dateTime_matrix) / Xticks)
    else:
        if len(dateTime_matrix) > 24: 
            step_size_x = int(len(dateTime_matrix) / 24)
        else: step_size_x = int(len(dateTime_matrix) / 10)
    new_dateTime_matrix = []
    for ndate in dateTime_matrix:
        # date, time = ndate.split(' ')
        ndate = ndate.replace(' ', '\n')
        ndate = ndate.replace('T', '\n')
        new_dateTime_matrix.append(ndate)
    tick_positions_x = np.arange(0, len(dateTime_matrix), step_size_x)
    # tick_labels_x = np.array(dateTime_matrix)[tick_positions_x]
    tick_labels_x = np.array(new_dateTime_matrix)[tick_positions_x]
    # plt.xticks(tick_positions_x)
    plt.xticks(tick_positions_x, tick_labels_x, rotation=90, ha='center')
    plt.xlabel('Time [UTC]')       
    
    tick_positions_x = np.arange(0, len(dateTime_matrix), step_size_x)
    tick_labels_x = np.array(dateTime_matrix)[tick_positions_x]
    # else:
    #     tick_positions_x = np.arange(0, len(acquisition_time_matrix), step_size_x)
    #     tick_labels_x = np.array(acquisition_time_matrix)[tick_positions_x]

    # plt.xticks(ticks=tick_positions_x, labels=tick_labels_x, rotation=45, ha='right')

    # Set new y-axis labels
    step_size_y = int(len(altitude) / 10)  # Step size for ticks
    # print(step_size_y)
    tick_positions_y = np.arange(0, len(altitude), step_size_y)
    # print(len(tick_positions_y))
    tick_labels_y = np.round(altitude / 1e3, 1)[tick_positions_y]
    
    
    plt.yticks(ticks=tick_positions_y, labels=tick_labels_y, ha='right')
    # plt.ylim(top=round(max(altitude)))
    plt.grid(visible=True, which='both', axis='both', linestyle='--', color='k', linewidth=0.5)
    plt.tight_layout()
    # plt.subplots_adjust(wspace=0.01)
    dataTitle = date  # convert to prper string formatl, eplace '\\' with '_' and remove ':', '/', etc.
    try: dataTitle = dataTitle.replace('\\', '_').replace(':', '_').replace('/', '_')
    except: dataTitle = list(dataTitle)[0].replace('\\', '_').replace(':', '_').replace('/', '_')
    if cleanFigure:
        # remove all labels, titles, and legends
        plt.gca().set_title('')
        plt.gca().set_xlabel('')
        plt.gca().set_ylabel('')
        # remove xticks and yticks
        # plt.gca().set_xticks([])
        try: plt.gca().legend_.remove()
        except: pass  # if there is no legend, do nothing
        # also remove colorbar
    if cleanColorbar:
        # plt.colorbar(label='', pad=0.01)
        try: plt.gca().collections[0].colorbar.remove()
        except: pass  # if there is no colorbar, do nothing
        # remove ylabel in colorbar
        
    if psave: plt.savefig(os.path.join(outDir, f'{ptitle} - {dataTitle} - {ch_name}.png'), dpi=300, bbox_inches='tight')

    # plt.tight_layout()
    plt.show()   
    plt.close()
#### Module for plotting products:
# additional module
def mask_outliers(data, threshold=3):
    """
    Mask outliers in a data array that are `threshold` standard deviations from the mean.
    
    Parameters:
        data (numpy array): The data to process.
        threshold (int or float): The number of standard deviations used to define an outlier.
        
    Returns:
        masked_data (numpy array): The data with outliers replaced by np.nan.
    """
    mean = np.mean(data)
    std = np.std(data)
    
    # Create a boolean mask for values within `threshold` standard deviations
    mask = np.abs(data - mean) < threshold * std
    
    # Copy the data to avoid changing the original array
    masked_data = np.copy(data)
    
    # Apply the mask
    masked_data[~mask] = np.nan
    
    return masked_data

def mask_moving_outliers(data, window_size=10, threshold=3):
    """
    Mask outliers in a data array based on a moving window that are `threshold` 
    standard deviations from the mean of the window.
    
    Parameters:
        data (numpy array): The data to process.
        window_size (int): The number of points in the moving window.
        threshold (int or float): The number of standard deviations used to define an outlier.
        
    Returns:
        masked_data (numpy array): The data with outliers replaced by np.nan.
    """
    # Pad the array for the calculation at the edges
    padded_data = np.pad(data, (window_size // 2, window_size - 1 - window_size // 2), mode='reflect')
    
    # Initialize the mask array with False
    mask = np.zeros(data.shape, dtype=bool)
    
    # Loop over the data with the moving window
    for i in range(len(data)):
        # Define the start and end of the window
        start_index = i
        end_index = i + window_size
        
        # Calculate the window's mean and std
        window_mean = np.mean(padded_data[start_index:end_index])
        window_std = np.std(padded_data[start_index:end_index])
        
        # Apply the mask for the current point if it's an outlier
        if np.abs(data[i] - window_mean) < threshold * window_std:
            mask[i] = True
    
    # Copy the data to avoid changing the original array
    masked_data = np.copy(data)
    
    # Apply the mask
    masked_data[~mask] = np.nan
    
    return masked_data


def plot_products_nc(data_df, listvar, list_corr, list_unit, list_scal, list_idx, y_lim=[3,5], campaign='Campaign Name', pSave=True, pPath='',customRange=False):
    """
    list_ds: list of full path to nc files from scc products
    """
    fig, axs = plt.subplots(1,(len(listvar)),sharey=True,figsize=(3*len(listvar), 10))  # Create a single plot
    max_value_within_x_limit = 0
    data = data_df.sel(altitude=slice(y_lim[0], y_lim[1]))
    # print(selChannel)
    for (var,idx,unit,scale,corr) in zip(listvar,list_idx,list_unit,list_scal,list_corr):
        nvar = 0
        # for col in data.columns:
        for col in data.channel.values:
        # same_var = 0 # for chekcing the same variables
            if var in col and 'std' not in col:
            # if any(var in v for v in data.data_vars if 'error' not in v):
                # if same_var==0:
                sig = data.lidar_signal.sel(channel=col).values
                
                # print(col)            

                pcolor='violet'
                if '355' in col: pcolor='blue'
                if '470' in col: pcolor='orange'
                if '532' in col: pcolor='green'
                if '1064' in col: pcolor='red'
                if 'wvmr' in col: 
                    lineLabel = col
                    pcolor='grey'
                    sig = _smoothing.smooth_data(sig,10)    
                # print(pcolor)
                if 'backscatter' in col: 
                    lineLabel = "$\u03B2_{%s}$"%(col.split('_')[-1])
                    subTitle = 'Backscatter Coeff.'
                if 'extinction' in col: 
                    lineLabel =  "$\u03B1_{%s}$"%(col.split('_')[-1])
                    subTitle = 'Extinction Coeff.'
                if 'depolarization' in col: 
                    lineLabel =  "$\u03B4^v_{%s}$"%(col.split('_')[-1])
                    subTitle = 'Depolarization Ratio'
                if 'GF' in col: 
                    lineLabel =  "$GF^{%s}_{%s}$"%('470',col.split('_')[-1])
                    subTitle = 'Fluo. Capacity'
                if 'wvmr' in col:
                    subTitle = 'Mixing Ratio (WVMR)'
                # else: lineLabel = col
                if 'GF' in col and '1064' in col: continue
                # axs[idx].fill_betweenx( data[f'altitude'], (sig-sig_std/(altitude**2))*corr, (sig+sig_std/(altitude**2))*corr, color='grey', alpha=0.3)
                axs[idx].plot(sig*corr, data[f'altitude'], color=pcolor, linewidth=3, label=lineLabel)
                axs[idx].set_xlim(left=scale[0],right=scale[1])
                
                axs[idx].set_xlabel(unit)
                axs[idx].set_title(subTitle)
                axs[idx].axvline(0, color='black', linestyle='--')
                # prev_wv, prev_var = wv, var
            else: continue
                    # same_var += 1
            nvar += 1
    axs[0].set_ylabel('altitude a.s.l [km]')
    if customRange:
        for ax in axs:
            ax.set_ylim(bottom=y_lim[0], top=y_lim[1])
            ax.legend(loc='upper right')
    
    # fig.suptitle(pd.to_datetime(data.time.values[0], format='%Y%m%dT%H%M%S', errors='coerce'))
    dtime = pd.to_datetime(data.start_datetime_UT) # start time
    stime = pd.to_datetime(data.stop_datetime_UT)  # stop time
    fig.suptitle(f"EMORAL products from {campaign} campaign\n Measurement Time: {dtime.day}/{dtime.month}/{dtime.year} {dtime.hour}:{dtime.minute}-{stime.hour}:{stime.minute}\nCoordinates: \t{data.Longitude_degrees_east}E \t{data.Latitude_degrees_north}N \t{data.Altitude_meter_asl} m a.s.l")
    fig.subplots_adjust(wspace=0.1)

    if pSave: 
        
        file_name = f'{dtime.day}-{dtime.month}-{dtime.year} ({dtime.hour}_{dtime.minute}) - {campaign}.png'
        # plt.savefig(f'{pPath}\\qck_{start_date}({start_time})_{subset_data.channel_str.values[channel]} (zoomed in).png', dpi=300, bbox_inches='tight')
        # Construct the file path
        
        file_path = os.path.join(pPath, file_name)

        # Overwrite the file if it exists
        if os.path.exists(file_path): os.remove(file_path)  # Remove the file if it exists

        # Save the figure
        plt.savefig(file_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    plt.close(fig)  # Ensure the figure is closed to free up memory



"""####
sample parameters for plot products_nc_v2
list_name = ["buc","wro","ora","vil"]
list_vars = ['backscatter','extinction','depolarization','wvmr','GF'] # list of variable in data to be plot --> must be correspond to the variable names in the data
list_idx  = [0,1,2,3,4,5]
list_corr = [1e1, 1e3, 100, 1, 1] # unit correction scaler
list_unit = ['$Mm^{-1}sr^{-1}$','$km^{-1}$','unitless','g/kg','unitless'] # keep in mind to change the unit everytime when changing the correction scale 
list_scal = [[-0.5,100],[-0.01,0.8],[-1,10],[-1,1],[-0.1,0.5]]
####"""
def plot_products_nc_v2(data_df, listvar, list_corr, list_unit, list_scal, y_lim=[3,5], 
                        normalize_depolarization=True, campaign='Campaign Name', 
                        pShow=True, pSave=True, pPath='', customRange=False):
    """
    Plots lidar data from a dataframe.

    Parameters:
    - data_df: xarray.Dataset containing the data.
    - listvar: List of variable names to plot.
    - list_corr: List of correction factors for each variable.
    - list_unit: List of units for each variable.
    - list_scal: List of scale limits for each variable.
    - list_idx: List of subplot indices for each variable.
    - y_lim: Altitude range to plot.
    - campaign: Name of the campaign.
    - pSave: Boolean to save the plot.
    - pPath: Path to save the plot.
    - customRange: Boolean to set custom y-axis range.
    """
    
    def get_pcolor(col):
        """ Returns plot color based on channel. """
        if '355' in col: return 'blue'
        if '470' in col: return 'orange'
        if '532' in col: return 'green'
        if '1064' in col: return 'red'
        if 'wvmr' in col: return 'black'
        return 'violet'

    def get_label_and_title(col):
        """ Returns label and subtitle based on variable type. """
        if 'backscatter' in col:
            return "$\u03B2_{%s}$" % (col.split('_')[-1]), 'Backscatter Coeff.'
        if 'extinction' in col:
            return "$\u03B1_{%s}$" % (col.split('_')[-1]), 'Extinction Coeff.'
        if 'depolarization' in col:
            return "$\u03B4^v_{%s}$" % (col.split('_')[-1]), 'Depolarization Ratio'
        if 'GF' in col:
            return "$GF^{%s}_{%s}$" % ('470', col.split('_')[-1]), 'Fluo. Capacity'
        if 'wvmr' in col:
            return col, 'Water Vapor Mix. Ratio'
        return col, ''

    fig, axs = plt.subplots(1, len(listvar)-1, sharey=True, figsize=(3 * len(listvar), 10))  # Create a single plot
    try: data = data_df.sel(altitude=slice(y_lim[0], y_lim[1]))
    except: 
        data_df = data_df.sortby('altitude')
        data = data_df.sel(altitude=slice(y_lim[0], y_lim[1]))


    for var, unit, scale, corr in zip(listvar, list_unit, list_scal, list_corr):
        handles,handles2 = [],[]
        labels,labels2 = [],[]
        prevMaxSig,prevMinSig = 0,9999
        # fluoLimBin = 1500
        for col in data.channel.values:
            if var in col and 'std' not in col:
                sig = data.lidar_signal.sel(channel=col).values
                pcolor = get_pcolor(col)
                lineLabel, subTitle = get_label_and_title(col)
                if 'backscatter' in col: 
                    idx=0
                    # axs[idx].set_xscale('log')
                    unit = 'Backscatter Coeff. $\u03B2_{\u03BB}$ ($Mm^{-1}sr^{-1}$)'
                    if '470' in col: unit = 'Backscatter Coeff. $\u03B2_{F}$ \n($10^{{-4}}$ $Mm^{-1}sr^{-1}$)'
                    if '1064' in col: sig = _smoothing.dynamic_MA(sig,10,500,10)
                elif 'extinction' in col: 
                    idx=1
                    unit = 'Extinction Coeff. $\u03B1_{\u03BB}$ (km$^{-1}$)'
                    sig  = sig*1e3
                    sig[sig<0] = np.nan
                    # negative_indices = [index for index, value in enumerate(sig[500:]) if value < 0] # the indeces that has negative values
                    # sig[100+negative_indices[0]:] = np.nan # index of the first negative value
                    minSig=-0.01

                elif 'depolarization' in col or 'wvmr' in col: 
                    idx=2
                    unit = 'Vol. Depol. $\u03B4^v_{\u03BB}$ (%)'                    
                    if normalize_depolarization:
                        test_signal = data.lidar_signal.sel(channel=col).values
                        test_signal = test_signal[-100:]
                        # normalize_depol(0.8, test_signal, test_signal[-200:])
                        # data_depo = data_df.sel(altitude=slice(11000, 12000))
                        # depo_norm_region = data_depo.sel(channel=col).values
                        if '355' in col: sig = normalize_depol(norm_val=0.8,depol_array=sig,depol_norm_region=test_signal)
                        elif '532' in col: sig = normalize_depol(norm_val=0.53,depol_array=sig,depol_norm_region=test_signal)
                    
                    if 'particle' in col: continue
                elif 'GF' in col: 
                    idx=3
                    if '1064' in col: continue#sig = remove_outliers_interpolate(pd.Series(sig), 0.05)
                    elif '532' in col: sig = remove_outliers_interpolate(pd.Series(sig), 0.01)
                    elif '355' in col: sig = remove_outliers_interpolate(pd.Series(sig), 0.005)
                    sig = _smoothing.dynamic_MA(sig,10,500,10)
                    non_linear_p = generate_polynomial_array(start=1, end=5, total_points=len(sig), transition_point=1000, n=2, a=1)[1] # # arbitraty non-linear noise supressor for far range signal
                    sig = sig/non_linear_p
                    negative_indices = [index for index, value in enumerate(sig) if value < 0] # the indeces that has negative values
                    if len(negative_indices) > 0: sig[negative_indices[0]:] = np.nan # index of the first negative value
                    unit = 'Fluo. Capacity $G_F$'
                if 'wvmr' in col:
                    sig = _smoothing.dynamic_MA(sig,10,200,10)
                
                if col == 'backscatter_470' and 'GF' not in col:
                    # linear_p    = np.linspace(1,5,len(sig)) # arbitraty noise supressor for far range signal
                    non_linear_p = generate_polynomial_array(start=1, end=5, total_points=len(sig), transition_point=1000, n=2, a=1)[1] # # arbitraty non-linear noise supressor for far range signal
                    axtwin = axs[idx].twiny()
                    # sig = sig/linear_p  * corr #* 1e-4
                    sig = sig/non_linear_p  * corr #* 1e-4
                    sig = np.array(_smoothing.dynamic_MA(sig,10,500,10))
                    # sig[fluoLimBin:] = np.nan

                    # cut the fluorescence signal when it goes to negative (this is currently the only method to filter very unstable signals, need improvemen in the future)
                    negative_indices = [index for index, value in enumerate(sig) if value < 0] # the indeces that has negative values
                    if len(negative_indices) > 0: sig[negative_indices[0]:] = np.nan # index of the first negative value
                    handle, = axtwin.plot(sig, data['altitude'], color=pcolor, linewidth=3, label=lineLabel)
                    # axtwin.plot(sig , data['altitude'], color=pcolor, linewidth=3, label=lineLabel)
                    axtwin.set_xlim(left=np.nanmin(sig[:-1000]), right=np.nanmax(sig)*1.5)
                    axtwin.set_xlabel(f'{unit}', color=pcolor)
                    # axtwin.set_title(subTitle)
                    # axtwin.axvline(0, color='black', linestyle='--')
                    # axtwin.legend(loc='upper left')
                    axtwin.grid(False)
                    handles.append(handle)
                    labels.append(lineLabel)
                
                elif col == 'wvmr' and 'GF' not in col:
                    axtwin = axs[idx].twiny()
                    # sig = sig  * corr * 1e-4
                    handle, = axtwin.plot(sig, data['altitude'], color=pcolor, linewidth=3, label=lineLabel)
                    # axtwin.plot(sig , data['altitude'], color=pcolor, linewidth=3, label=lineLabel)
                    axtwin.set_xlim(left=np.nanmin(sig[:-1000]), right=np.nanmax(sig))
                    axtwin.set_xlabel(f'{subTitle} (g/kg)', color=pcolor)
                    # axtwin.set_title(subTitle)
                    axtwin.grid(False)
                    # axtwin.axvline(0, color='black', linestyle='--')
                    axtwin.legend(loc='upper left')
                    handles2.append(handle)
                    labels2.append(lineLabel)


                else:
                    # sig = _smoothing.dynamic_MA(sig* corr,3,500,5)
                    handle, = axs[idx].plot(sig , data['altitude'], color=pcolor, linewidth=3, label=lineLabel)
                    # axs[idx].plot(sig * corr, data['altitude'], color=pcolor, linewidth=3, label=lineLabel)
                    # axs[idx].set_xlim(left=scale[0], right=scale[1])
                    maxBin=1000
                    if prevMaxSig < float(np.nanmax(np.array(sig)[:maxBin])): 
                        maxSig = np.nanmax(np.array(sig)[:maxBin])
                        prevMaxSig = maxSig
                    if prevMinSig > float(np.nanmin(np.array(sig)[500:maxBin])): 
                        minSig = np.nanmin(np.array(sig)[500:maxBin])
                        prevMinSig = minSig
                    if minSig > 0: axs[idx].set_xlim(left=0, right=maxSig*1.5)
                    else: axs[idx].set_xlim(left=minSig, right=maxSig*1.5)
                    axs[idx].set_xlabel(unit)
                    # axs[idx].set_title(subTitle)
                    # axs[idx].axvline(0, color='black', linestyle='--')
                    handles.append(handle)
                    labels.append(lineLabel)
        axs[idx].legend(handles=handles, labels=labels, loc='upper right', bbox_to_anchor=(1, 1))

    axs[0].set_ylabel('Altitude a.s.l [km]')
    
    if customRange:
        for ax in axs:
            ax.set_ylim(bottom=y_lim[0], top=y_lim[1])
            # Major grid
            ax.grid(True, which='major', linewidth=1)

            # Minor grid
            ax.grid(True, which='minor', linestyle=':', linewidth=0.5)

            # Enable minor ticks
            ax.minorticks_on()

            # Set the minor locator
            ax.xaxis.set_minor_locator(AutoMinorLocator())
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            # ax.legend(loc='upper right')

    dtime = pd.to_datetime(data.start_datetime_UT)
    stime = pd.to_datetime(data.stop_datetime_UT)
    fig.suptitle(
        f"EMORAL products from {campaign} campaign\n"
        f"Measurement Time: {dtime.day}/{dtime.month}/{dtime.year} {dtime.hour}:{dtime.minute}-{stime.hour}:{stime.minute}\n"
        f"Coordinates: {data.Longitude_degrees_east}E {data.Latitude_degrees_north}N {data.Altitude_meter_asl} m a.s.l"
    )
    fig.subplots_adjust(wspace=0.1, top=0.82)

    if pSave:
        file_name = f'{dtime.day}-{dtime.month}-{dtime.year} ({dtime.hour}_{dtime.minute}) - {campaign}.png'
        file_path = os.path.join(pPath, file_name)

        if os.path.exists(file_path):
            os.remove(file_path)  # Remove the file if it exists

        plt.savefig(file_path, dpi=300, bbox_inches='tight')
    if pShow: plt.show()
    plt.close(fig)  # Ensure the figure is closed to free up memory


class quicklook:
    def plot_signal_matrix(self, signal_matrix, acquisition_time_matrix, dateTime_matrix, altitude, ch_name, 
                        date_matrix, logScale=True, normalize=False, custom_vmin=None, custom_vmax=None, 
                        ptitle='Range-Corrected-Signal', psave=True, outDir='', scalebin = 121):
        # Set default vmin and vmax if not provided
        
                # Find the global maximum value in the dataset
        global_max = np.nanmax(signal_matrix)
        global_min = np.nanmin(signal_matrix)

        # Normalize the data by dividing by the global maximum
        if normalize: signal_matrix = (signal_matrix - global_min) / (global_max - global_min)  # Normalize the rcs values

        vmin = custom_vmin if custom_vmin is not None else np.nanmin(signal_matrix)  # Find the global minimum value in the dataset
        vmax = custom_vmax if custom_vmax is not None else np.nanmax(signal_matrix)  # Find the global maximum value in the dataset

        # Define custom colormap
        cmap_colors = [
            (0.0, 'white'),  # White at the top
            (0.1, 'indigo'),    # Red
            (0.2, 'blue'),      # Yellow
            (0.5, 'green'),     # Green
            (0.7, 'yellow'),    # Blue
            (0.9, 'red'),       # Indigo
            (1.0, 'black')      # Black at the bottom
        ]

        n_points = len(cmap_colors) * 100
        custom_colormap = colors.LinearSegmentedColormap.from_list("custom_colormap", cmap_colors, N=n_points)

        # Plotting
        plt.figure(figsize=(20, 5))
        if logScale:
            if custom_vmax or custom_vmin is not None:         
                plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, norm=colors.LogNorm(vmin=vmin, vmax=vmax))
            else:
                try:
                    vmax = (np.nanmax(signal_matrix[0:scalebin][:])) * 1.3
                    # vmin = (np.nanmin(signal_matrix[0:scalebin][:])) * 0.5
                    vmin = np.nanmin(signal_matrix[0:scalebin][signal_matrix[0:scalebin] > 0]) * 0.5
                    # vmax = (np.isnan(signal_matrix[0:121][:])).mean() *1.3
                    # vmin = abs((np.isnan(signal_matrix[0:121][:])).mean() - (np.isnan(signal_matrix[0:121][:]).std())) * 0.5
                    print(vmin, vmax)
                except Exception as e:
                    print(e)
                    vmin, vmax = 1e-3, 0.2
                plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, norm=colors.LogNorm(vmin=vmin, vmax=vmax))
            plt.colorbar(label='Signal Strenght a.u. (log scale)', pad=0.01)
        else:
            if custom_vmax or custom_vmin is not None:   
                plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, vmin=vmin, vmax=vmax)
            else:
                try:
                    # vmax = (np.nanmax(signal_matrix[0:121][:]))
                    vmin = (np.nanmin(signal_matrix[121:421][:])) * 0.5
                    vmax = (np.isnan(signal_matrix[0:scalebin][:])).mean() *1.3
                    # vmin = ((np.isnan(signal_matrix[0:scalebin][:])).mean() - (np.isnan(signal_matrix[0:scalebin][:]).std())) * 0.5
                    
                except Exception as e:
                    print(e)
                    vmin, vmax = 1e-3, 0.2
                plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, vmin=vmin, vmax=vmax)
            plt.colorbar(label='Signal Strenght a.u.', pad=0.01)
            # if ptitle == 'Range-Corrected-Signal': plt.colorbar(label='Signal Strenght a.u.', pad=0.01)
            # else: plt.colorbar(label='Signal Strength a.u.', pad=0.01)
        
        ## Development:
                # for i in range(121, signal_matrix.shape[0]):
                # # Check if the row contains only NaN values
                # if not np.all(np.isnan(signal_matrix[i][:])):
                #     # Apply smoothing only if the row is not all NaNs
        # print(np.nanmax(signal_matrix[121][:]))
        # print(np.nanmin(signal_matrix[121][:]))
        
        plt.xlabel('Time [UTC]')
        plt.ylabel('Range above the lidar [km]')

        
        # date_matrix = sorted(list(date_matrix))
        date_matrix = ((date_matrix))
        print(date_matrix)
        if len((date_matrix)) > 1: date = f'{(dateTime_matrix)[0]} - {(dateTime_matrix)[-1]}'
        else: 
            try: date = (date_matrix)[0]
            except: date = date_matrix
        
        plt.title(f'{ptitle} - {ch_name} \n{date}')

        # Set new x-axis labels
        step_size_x = int(len(dateTime_matrix) / 24)#6  # Step size for ticks
        # print(step_size_x)
        # if dateTime_matrix!= None:
        tick_positions_x = np.arange(0, len(dateTime_matrix), step_size_x)
        tick_labels_x = np.array(dateTime_matrix)[tick_positions_x]
        # else:
        #     tick_positions_x = np.arange(0, len(acquisition_time_matrix), step_size_x)
        #     tick_labels_x = np.array(acquisition_time_matrix)[tick_positions_x]

        plt.xticks(ticks=tick_positions_x, labels=tick_labels_x, rotation=45, ha='right')

        # Set new y-axis labels
        step_size_y = int(len(altitude) / 10)  # Step size for ticks
        # print(step_size_y)
        tick_positions_y = np.arange(0, len(altitude), step_size_y)
        # print(len(tick_positions_y))
        tick_labels_y = np.round(altitude / 1e3, 2)[tick_positions_y]
        plt.yticks(ticks=tick_positions_y, labels=tick_labels_y, ha='right')
        # plt.ylim(top=round(max(altitude)))
        plt.tight_layout()
        # plt.subplots_adjust(wspace=0.01)
        if psave: plt.savefig(os.path.join(outDir, f'{ptitle} - {ch_name}.png'), dpi=300)
        plt.show()   
        plt.close()
    @staticmethod
    def plot_signal_matrix_v2(signal_matrix, dateTime_matrix, altitude, ch_name, 
                        date_matrix, logScale=True, normalize=False, custom_vmin=None, custom_vmax=None, custom_ymax=None,
                        ptitle='Range-Corrected-Signal', psave=True, outDir='', scalebin = 121):
        # Set default vmin and vmax if not provided
        
                # Find the global maximum value in the dataset
        global_max = np.nanmax(signal_matrix)
        global_min = np.nanmin(signal_matrix)

        if custom_ymax is not None: 
            signal_matrix = signal_matrix[:int(custom_ymax/3.75), :] #custom_ymax -> in meters
            altitude = altitude[:int(custom_ymax/3.75)] #custom_ymax -> in meters
        
        # Normalize the data by dividing by the global maximum
        if normalize: signal_matrix = (signal_matrix - global_min) / (global_max - global_min)  # Normalize the rcs values

        vmin = custom_vmin if custom_vmin is not None else np.nanmin(signal_matrix)  # Find the global minimum value in the dataset
        vmax = custom_vmax if custom_vmax is not None else np.nanmax(signal_matrix)  # Find the global maximum value in the dataset

        # Define custom colormap
        cmap_colors = [
            (0.0, 'white'),  # White at the top
            (0.1, 'indigo'),    # Red
            (0.2, 'blue'),      # Yellow
            (0.5, 'green'),     # Green
            (0.7, 'yellow'),    # Blue
            (0.9, 'red'),       # Indigo
            (1.0, 'black')      # Black at the bottom
        ]

        n_points = len(cmap_colors) * 100
        custom_colormap = colors.LinearSegmentedColormap.from_list("custom_colormap", cmap_colors, N=n_points)

        # Plotting
        plt.figure(figsize=(20, 5))
        if logScale:
            if custom_vmax or custom_vmin is not None:   
                
                plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, norm=colors.LogNorm(vmin=vmin, vmax=vmax))
            else:
                try:
                    vmax = (np.nanmax(signal_matrix[0:scalebin][:])) * 1.3
                    # vmin = (np.nanmin(signal_matrix[0:scalebin][:])) * 0.5
                    vmin = np.nanmin(signal_matrix[0:scalebin][signal_matrix[0:scalebin] > 0]) * 0.5
                    # vmax = (np.isnan(signal_matrix[0:121][:])).mean() *1.3
                    # vmin = abs((np.isnan(signal_matrix[0:121][:])).mean() - (np.isnan(signal_matrix[0:121][:]).std())) * 0.5
                    print(vmin, vmax)
                except Exception as e:
                    print(e)
                    vmin, vmax = 1e-3, 0.2
                plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, norm=colors.LogNorm(vmin=vmin, vmax=vmax))
            plt.colorbar(label='Signal Strenght a.u. (log scale)', pad=0.01)
        else:
            if custom_vmax or custom_vmin is not None:   
                plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, vmin=vmin, vmax=vmax)
            else:
                try:
                    # vmax = (np.nanmax(signal_matrix[0:121][:]))
                    vmin = (np.nanmin(signal_matrix[121:421][:])) * 0.5
                    vmax = (np.isnan(signal_matrix[0:scalebin][:])).mean() *1.3
                    # vmin = ((np.isnan(signal_matrix[0:scalebin][:])).mean() - (np.isnan(signal_matrix[0:scalebin][:]).std())) * 0.5
                    
                except Exception as e:
                    print(e)
                    vmin, vmax = 1e-3, 0.2
                plt.imshow(signal_matrix, aspect='auto', origin='lower', cmap=custom_colormap, vmin=vmin, vmax=vmax)
            plt.colorbar(label='Signal Strenght a.u.', pad=0.01)
            # if ptitle == 'Range-Corrected-Signal': plt.colorbar(label='Signal Strenght a.u.', pad=0.01)
            # else: plt.colorbar(label='Signal Strength a.u.', pad=0.01)
        
        ## Development:
                # for i in range(121, signal_matrix.shape[0]):
                # # Check if the row contains only NaN values
                # if not np.all(np.isnan(signal_matrix[i][:])):
                #     # Apply smoothing only if the row is not all NaNs
        # print(np.nanmax(signal_matrix[121][:]))
        # print(np.nanmin(signal_matrix[121][:]))
        
        plt.xlabel('Time [UTC]')
        plt.ylabel('Range above the lidar [km]')
        # date_matrix = sorted(list(date_matrix))
        date_matrix = ((date_matrix))
        print(date_matrix)
        if len((date_matrix)) > 1: date = f'{(dateTime_matrix)[0]} - {(dateTime_matrix)[-1]}'
        else: 
            try: date = (date_matrix)[0]
            except: date = date_matrix
        
        plt.title(f'{ptitle} - {ch_name} \n{date}')

        # Set new x-axis labels
        if len(dateTime_matrix) > 24: step_size_x = int(len(dateTime_matrix) / 24)#6  # Step size for ticks
        else: step_size_x = int(len(dateTime_matrix) / 2)
        # print(step_size_x)
        # if dateTime_matrix!= None:
        tick_positions_x = np.arange(0, len(dateTime_matrix), step_size_x)
        tick_labels_x = np.array(dateTime_matrix)[tick_positions_x]
        # else:
        #     tick_positions_x = np.arange(0, len(acquisition_time_matrix), step_size_x)
        #     tick_labels_x = np.array(acquisition_time_matrix)[tick_positions_x]

        plt.xticks(tick_positions_x, tick_labels_x, rotation=90, ha='center')

        # Set new y-axis labels
        step_size_y = int(len(altitude) / 10)  # Step size for ticks
        # print(step_size_y)
        tick_positions_y = np.arange(0, len(altitude), step_size_y)
        # print(len(tick_positions_y))
        tick_labels_y = np.round(altitude / 1e3, 2)[tick_positions_y]
        plt.yticks(ticks=tick_positions_y, labels=tick_labels_y, ha='right')
        # plt.ylim(top=round(max(altitude)))
        plt.tight_layout()
        # plt.subplots_adjust(wspace=0.01)
        dataTitle = date  # convert to prper string formatl, eplace '\\' with '_' and remove ':', '/', etc.
        try: dataTitle = dataTitle.replace('\\', '_').replace(':', '_').replace('/', '_')
        except: dataTitle = list(dataTitle)[0].replace('\\', '_').replace(':', '_').replace('/', '_')
        if psave: plt.savefig(os.path.join(outDir, f'{ptitle} - {dataTitle} - {ch_name}.png'), dpi=300, bbox_inches='tight')
        plt.show()   
        plt.close()
###### End #####