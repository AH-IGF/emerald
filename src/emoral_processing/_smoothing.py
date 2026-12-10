"""
Module Name
===========

This module provides functionalities for ...

Author: Afwan Hafiz
Date: 05.07.2023
"""

import pandas as pd
import numpy as np
try: 
    import cupy as cp
except ImportError:
    print("CuPy is not installed. Falling back to NumPy if available.")
import matplotlib.pyplot as plt
import pdb, warnings
from scipy.signal import savgol_filter
from sklearn.model_selection import TimeSeriesSplit



def __init__(self, world_name):
    self.name = world_name

def smooth_data(data, window_size):
    """Smooth data using a moving average method.
    Parameters:
        data (list or numpy array): The data to be smoothed.
        window_size (int): The size of the moving average window.
    Returns:
        smoothed_data (list or numpy array): The smoothed data.
    """
    
    # Convert input data to numpy array
    try: data = np.array(data)
    except: data = cp.array(data)
    # Initialize list to store smoothed data
    smoothed_data = []
    # Loop through the data
    for i in range(len(data)):
        # Calculate the average of the data in the moving window
        window_start = max(i - window_size, 0)
        window_end = min(i + window_size + 1, len(data))
        try: window_mean = np.mean(data[window_start:window_end])
        except: window_mean = cp.mean(data[window_start:window_end])
        smoothed_data.append(window_mean)
    # Return the smoothed data as a numpy array
    try: return np.array(smoothed_data)
    except: return cp.array(smoothed_data)

def smooth_data_2D(data, window_size, useGPU=False):
    """Applies a moving average filter to a 2D array along the last axis."""
    if useGPU:
        window = cp.ones(window_size) / window_size
        smoothed_data = cp.apply_along_axis(lambda m: np.convolve(m, window, mode='same'), axis=-1, arr=data)
    else:    
        window = np.ones(window_size) / window_size
        smoothed_data = np.apply_along_axis(lambda m: np.convolve(m, window, mode='same'), axis=-1, arr=data)
    return smoothed_data

def dynamic_MA(arr,baseWinSize=10,interval=500,WinIncrease=3):   
    # perform dynamic moving average 
    averages = []    
    for i in range(len(arr)):
        # Determine the current window size based on the current index
        current_window_size = baseWinSize + (i // interval) * WinIncrease
        
        # Ensure the window size does not exceed the number of available data points
        current_window_size = min(current_window_size, i + 1)
        
        # Calculate the sum of the elements within the current window
        window_sum = sum(arr[max(0, i - current_window_size + 1):i + 1])
        
        # Calculate the average and append it to the list of averages
        current_average = window_sum / current_window_size
        averages.append(current_average)
    
    return averages

def dynamic_savgol_filter(y, base_window_size=7, increase_interval=1000, increase_amount=5, poly_order=2):
    smoothed = np.empty_like(y)
    
    for i in range(len(y)):
        # Calculate the current window size
        current_window_size = base_window_size + (i // increase_interval) * increase_amount
        current_window_size = max(current_window_size, poly_order + 2)  # Ensure window size > poly_order
        current_window_size = current_window_size + 1 if current_window_size % 2 == 0 else current_window_size  # Ensure window size is odd
        
        # Adjust for the beginning of the array
        if i < current_window_size // 2:
            current_window_size = i * 2 + 1
            
        # Apply Savitzky-Golay filter on the window
        if current_window_size > poly_order:
            window_start = max(0, i - current_window_size // 2)
            window_end = min(len(y), i + current_window_size // 2 + 1)
            window_length = window_end - window_start
            
            if window_length > poly_order:
                smoothed_section = savgol_filter(y[window_start:window_end], window_length, polyorder=poly_order)
                smoothed[i] = smoothed_section[min(len(smoothed_section) // 2, i - window_start)]
            else:
                smoothed[i] = y[i]
        else:
            smoothed[i] = y[i]
        
    return smoothed

def dynamic_MA_SA(arr,baseWinSize=10,interval=500,WinIncrease=10,savitWindow=21,savitOrder=2):
    """
    function to perform dynamic moving average with addition savgol filter to array
    """
    return savgol_filter(dynamic_MA(arr,baseWinSize,interval,WinIncrease),savitWindow,savitOrder)

def smooth_data_combined(data, SA_win, SA_order, MA_win):
    """Smooth data using a Savitzky-Golay filter followed by a moving average filter
    But before applying moving average, the date will be filtered starting at the finrt negative values, an fill in the rest with just.
    Parameters:
        data (list or numpy array): The data to be smoothed.
        SA_win (int): The window size for the Savitzky-Golay filter.
        SA_order (int): The order of the polynomial for the Savitzky-Golay filter.
        MA_win (int): The window size for the moving average filter.
    Returns:
        smoothed_data (list or numpy array): The smoothed data.
    """
    # applying an MA before SG
    data_smoothed = dynamic_MA(data, MA_win)# first apply MA with the same window size as SG
    # Apply the Savitzky-Golay filter
    data_smoothed = savgol_filter(data_smoothed, SA_win, SA_order)
    # apply MA after SG
    data_smoothed = smooth_data(data_smoothed, MA_win)
    return data_smoothed

def idx_split(array, n_split=5):
    '''
    funciton:
        get the index to splitt dataset for smoothing by part
    params:
        array (array or list): default format -> rcs array
        n_split (int): number of splittings
    return:
        (list) of integer values used as indexes
    '''

    # Example input array
    arr = array

    # Calculate the indices to split the array
    num: int = len(arr) // n_split
    start_idx = np.arange(0, len(arr), num)
    end_idx = np.arange(num, len(arr)+num, num)
    return start_idx[:-1], end_idx[:-1]

def find_best_savgol_params_v1(array, max_win=100, debug=False):
    """
    Identify the optimal parameters (window size and polynomial order) for Savitzky-Golay smoothing.

    Parameters:
    - array (numpy array): The input data to find optimal smoothing parameters for.
    - max_win (int): The maximum window size to consider.

    Returns:
    - dict: A dictionary containing the best 'window_size', 'poly_order', and 'mse'.
    """
    # Define a range of window sizes and polynomial orders to try
    window_sizes = range(5, max_win, 2)  # Window sizes must be odd, so increment by 2
    poly_orders = range(1, 10)  # Starting poly_order from 1

    # Use time-series cross-validation to evaluate performance
    tscv = TimeSeriesSplit(n_splits=5)
    best_params = {'window_size': None, 'poly_order': None, 'mse': np.inf}
    for window_size in window_sizes:
        # Ensure window_size is not greater than the length of the array
        if window_size > len(array):
            if debug:
                print(f"Window size {window_size} is too large for the array of length {len(array)}. Adjusting to valid size.")
            window_size = len(array) // 2 * 2 + 1  # Make window_size odd and less than length of array
        for poly_order in poly_orders:
            if poly_order < (window_size//2): # Ensuring poly_order is less than half the window_size
                # mse = 0
                for train_idx, val_idx in tscv.split(array):
                    y_train = array[train_idx]
                    y_val = array[val_idx]
                    if debug: print("Win_size and Poly_oder: ", window_size, poly_order)
                    try:
                        y_smooth = savgol_filter(y_train, window_size, poly_order)
                        min_len = min(len(y_smooth), len(y_val))
                        mse = np.mean((y_smooth[:min_len] - y_val[:min_len])**2)
                        # mse += np.mean((y_smooth - y_val)**2)
                        if mse < best_params['mse']:
                            best_params['mse'] = mse
                            best_params['window_size'] = window_size
                            best_params['poly_order'] = poly_order
                        
                        elif np.isnan(mse): # temporary solution for array that return mse as nan
                            best_params['window_size'] = window_size
                            best_params['poly_order'] = poly_order
                        if debug: print("mse", mse)
                    
                    except np.linalg.LinAlgError:
                        warnings.warn("SVD did not converge with window_size {} and poly_order {}. Skipping this combination.".format(window_size, poly_order))
                        continue
                                        
                # mse /= tscv.get_n_splits(array)
                
                
    if debug: print(f"best parameters: {best_params}")
    return best_params


def smooth_partial_data(data, window_size, poly_order, start_index, end_index):
    """
    Function:
        Applies a Savitzky-Golay filter to a portion of a data array, defined by a start and end index.        
    Parameters:
        data (numpy array): The input data to be smoothed.
        window_size (int): The size of the Savitzky-Golay window to use.
        poly_order (int): The order of the polynomial to fit to the data.
        start_index (int): The index of the first element to be included in the smoothing window.
        end_index (int): The index of the last element to be included in the smoothing window.
    Returns:
    smoothed_data (numpy array): An array containing the smoothed data.
    """
    
    # Select the subset of data to be smoothed
    subset_data = data[start_index:end_index+1]
    
    # Apply the Savitzky-Golay filter to the subset of data
    smoothed_subset_data = savgol_filter(subset_data, window_size, poly_order)
    
    # Copy the original data and replace the smoothed subset with the smoothed data
    smoothed_data = np.copy(data)
    smoothed_data[start_index:end_index+1] = smoothed_subset_data
    
    return smoothed_data

def smooth_partial_data_ma(data, win_size, start_index, end_index):
    """
    Function:
        Applies a moving average filter to a portion of a data array, defined by a start and end index.        
    Parameters:
        data (numpy array): The input data to be smoothed.
        window_size (int): The size of the Savitzky-Golay window to use.
        poly_order (int): The order of the polynomial to fit to the data.
        start_index (int): The index of the first element to be included in the smoothing window.
        end_index (int): The index of the last element to be included in the smoothing window.
    Returns:
    smoothed_data (numpy array): An array containing the smoothed data.
    """

    # Select the subset of data to be smoothed
    subset_data = data[start_index:end_index+1]
    
    # Apply the Savitzky-Golay filter to the subset of data
    smoothed_subset_data = smooth_data(subset_data, win_size)
    
    # Copy the original data and replace the smoothed subset with the smoothed data
    try: smoothed_data = np.copy(data)
    except: smoothed_data = cp.copy(data)
    smoothed_data[start_index:end_index+1] = smoothed_subset_data
    
    return smoothed_data

def interp_nan(data_array:np.array, debug=False):
    if np.isnan(data_array).any():
        if debug: print("Input array contains NaN values.\nProceed with interpolation of nan")
        # raise ValueError("Input array contains NaN values.")
        data_array = np.interp(np.arange(len(data_array)), 
                    np.arange(len(data_array))[~np.isnan(data_array)], 
                    data_array[~np.isnan(data_array)])
    return (data_array)
        
def smooth_rcs(profile_array,alti_array,n_split=5,ma_win=3,ma_step=15,plot=False,plt_title='at 470 nm',psave=False,out_path="path",key="key",debug=False):
    '''
    smooth rcs using savitz golay method
    params:
        channel_rcs (array or series) = rcs values
        channel_altitute (dataframe) = dataframe containing altitude values
        mode (str) = detection mode (analog or photon couting)
            in this function, this argument if only for labelling the legend
        n_split (int)
    return:
        smoothed_470 (array-like) = Savitz Golay smoothed RCS
        MA_smoothed (array-like) = Savitz Golay (+moving average win 5) smoothed RCS
        '''
    profile_array = interp_nan(profile_array)
    smoothed_470 = []# profile_array # this is the initial values (raw signals/nonsmoothed)  
    start_idx,end_idx=idx_split(array=profile_array,n_split=n_split)
    # print(start_idx,end_idx)
    max_win = 0
    if plot==True:
        plt.figure(figsize=(12,4))
        plt.plot(alti_array,(smoothed_470),alpha=0.5,label=f'{plt_title} raw')
    
    for (start_i,end_i) in zip(start_idx,end_idx):
        x = alti_array
        y = profile_array[start_i:end_i]
        y = np.array(y)
        max_win += 10 
        best_params = find_best_savgol_params_v1(y,max_win=max_win)     
        # best_params = find_best_savgol_params_v2(y,max_win=max_win,debug=debug)   
        # print(best_params) 
        win,order = best_params['window_size'],best_params['poly_order']
        if debug: print(win,order)
        # smoothed_470 = smooth_partial_data(smoothed_470,win,order,start_i,end_i)
        smoothed_470 = np.concatenate((smoothed_470, savgol_filter(y,win,order)), axis=0)
        
        if plot==True:
            plt.plot(alti_array[start_i:end_i],smoothed_470[start_i:end_i],alpha=1,label=f'{plt_title} smoothed: win={win}, order={order}')
            plt.legend()
    
    # additional ma smooting to smooth sections of savits smoothed
    ma_windows = ma_win # starting 
    smoothed_470_ma = smoothed_470
    for (start_i,end_i) in zip(start_idx,end_idx):
        smoothed_470_ma = smooth_partial_data_ma(smoothed_470_ma,ma_windows,start_i,end_i)
        ma_windows += ma_step
    # alternative, performing ma for entire datasets instead of part by part
    ma_smoothed = smooth_data(smoothed_470,ma_win) 
    if plot==True:
        plt.plot(alti_array,(ma_smoothed),'black',alpha=1,label=f'{plt_title} - additional MA smoothing {ma_win} wins')
        plt.plot(alti_array,[0]*len(alti_array),'r--',alpha=1)
        plt.legend(loc=1)
        plt.xlim(0,max(x))
    # # if max_y < max(smoothed_470): max_y = max(smoothed_470)
    
    if plot==True:
        max_y = max(smoothed_470) * 1.2
        plt.ylim(-max_y,max_y)
        plt.xlabel('altitude [m]')
        plt.ylabel('RCS')
        plt.title(f'RCS {plt_title}')
    if psave==True: plt.savefig(f"{out_path}\\plots\\smoother_{plt_title}_{key}.png",bbox_inches='tight',dpi=150)

    # keeping the original length of the array
    # profile_array = pd.Series(profile_array)
    # smoothed_470 = pd.Series(smoothed_470, index=profile_array.index[:len(profile_array)])
    # smoothed_470_ma = pd.Series(smoothed_470_ma, index=profile_array.index[:len(profile_array)])
    # ma_smoothed = pd.Series(ma_smoothed, index=profile_array.index[:len(profile_array)])

    return smoothed_470, smoothed_470_ma, ma_smoothed


# updated Versions
def find_best_savgol_params_v2(array, max_win=100, debug=False):
    """
    Identify the optimal parameters (window size and polynomial order) for Savitzky-Golay smoothing.

    Parameters:
    - array (numpy array or Pandas Series): The input data to find optimal smoothing parameters for.
    - max_win (int): The maximum window size to consider.
    - debug (bool): If True, prints debugging information.

    Returns:
    - dict: A dictionary containing the best 'window_size', 'poly_order', and 'mse'.
    """
    if len(array) == 0:
        raise ValueError("Input array is empty.")

    window_sizes = range(5, min(max_win, len(array)), 2)  # Window sizes must be odd and less than array length
    poly_orders = range(1, 10)

    tscv = TimeSeriesSplit(n_splits=5)
    best_params = {'window_size': None, 'poly_order': None, 'mse': np.inf}

    for window_size in window_sizes:
        for poly_order in poly_orders:
            if poly_order < window_size:
                mse = 0
                for train_idx, val_idx in tscv.split(array):
                    y_train = array.iloc[train_idx] if hasattr(array, 'iloc') else array[train_idx]
                    y_val = array.iloc[val_idx] if hasattr(array, 'iloc') else array[val_idx]
                    try:
                        y_smooth = savgol_filter(y_train, window_size, poly_order)
                        min_len = min(len(y_smooth), len(y_val))
                        mse += np.mean((y_smooth[:min_len] - y_val[:min_len])**2)
                    except Exception as e:
                        warnings.warn(f"Error encountered: {e}. Skipping combination: window_size={window_size}, poly_order={poly_order}.")
                        continue
                mse /= tscv.get_n_splits(array)
                if mse < best_params['mse']:
                    best_params.update({'mse': mse, 'window_size': window_size, 'poly_order': poly_order})

    if debug: print(f"Best parameters: {best_params}")
    return best_params


def smooth_rcs_SA(profile_array, alti_array, n_split=5, ma_win=3, ma_step=15, debug=False):
    """
    Smooth RCS using Savitzky-Golay method, followed by moving average smoothing.

    Parameters:
    - profile_array (array-like): RCS values.
    - alti_array (array-like): Altitude values.
    - n_split (int): Number of splits for segment-wise smoothing.
    - ma_win (int): Window size for moving average smoothing.
    - ma_step (int): Step size for incrementing the moving average window.
    - debug (bool): If True, prints debugging information.

    Returns:
    - tuple: Smoothed RCS, Smoothed RCS with moving average, and Moving average smoothed RCS.
    """
    profile_array = interp_nan(profile_array)  # Assuming interp_nan is a function defined elsewhere
    smoothed_470 = []

    start_idx, end_idx = idx_split(array=profile_array, n_split=n_split)  # Assuming idx_split is defined elsewhere
    max_win = ma_win
    for (start_i, end_i) in zip(start_idx, end_idx):
        y = profile_array[start_i:end_i]
        if len(y) == 0: 
            continue  # Skip if the segment is empty
        max_win += 10
        best_params = find_best_savgol_params_v2(y, max_win=max_win, debug=debug)
        win, order = best_params['window_size'], best_params['poly_order']
        smoothed_segment = savgol_filter(y, win, order)
        smoothed_470.extend(smoothed_segment)

    # Apply moving average smoothing
    ma_smoothed = smooth_data(smoothed_470, ma_win)  # Assuming smooth_data is defined elsewhere

    # Ensure the lengths of the outputs match the input
    smoothed_470 = np.array(smoothed_470)[:len(profile_array)]
    ma_smoothed = np.array(ma_smoothed)[:len(profile_array)]

    return smoothed_470, ma_smoothed


# DIfferent method of smoothing
import statsmodels.api as sm
def smooth_rcs_OLS(altitude, lidar_signal, window_size):
    """
    Perform a sliding linear fit on lidar data and calculate the fitted lidar signal values with a fixed windows size. Ordinary Least-Squared Fit (OLS)
    """
    # Step 1: Perform sliding linear fit
    slopes = []
    intercepts = []
    windows_start = []
    num_windows = len(altitude) - window_size + 1
    
    for start in range(num_windows):
        end = start + window_size
        altitude_window = altitude[start:end]
        signal_window = lidar_signal[start:end]
        altitude_with_const = sm.add_constant(altitude_window)
        model = sm.OLS(signal_window, altitude_with_const).fit()
        intercept, slope = model.params
        slopes.append(slope)
        intercepts.append(intercept)
        windows_start.append(altitude[start])

    # Step 2: Calculate fitted values
    fitted_profile = pd.DataFrame({'altitude': altitude, 'fitted_signal': np.nan})
    for start, slope, intercept in zip(windows_start, slopes, intercepts):
        end = start + window_size * (altitude[1] - altitude[0])
        window_altitudes = altitude[(altitude >= start) & (altitude <= end)]
        fitted_values = intercept + slope * window_altitudes
        for alt, fit in zip(window_altitudes, fitted_values):
            if not np.isnan(fitted_profile.loc[fitted_profile['altitude'] == alt, 'fitted_signal']).all():
                fitted_profile.loc[fitted_profile['altitude'] == alt, 'fitted_signal'] = (
                    fitted_profile.loc[fitted_profile['altitude'] == alt, 'fitted_signal'] + fit
                ) / 2
            else:
                fitted_profile.loc[fitted_profile['altitude'] == alt, 'fitted_signal'] = fit

    return fitted_profile

def smooth_rcs_WLS(altitude, lidar_signal, lidar_signal_error, window_size):
    """
    Perform a sliding linear fit on lidar data and calculate the fitted lidar signal values with a fixed windows size.
    Weights the fit using the lidar signal error.
    """
    # Step 1: Perform sliding linear fit
    slopes = []
    intercepts = []
    windows_start = []
    num_windows = len(altitude) - window_size + 1
    w_array = 1 / (lidar_signal_error ** 2)  # Inverse of the error squared for weighting
    
    for start in range(num_windows):
        end = start + window_size
        altitude_window = altitude[start:end]
        signal_window = lidar_signal[start:end]
        w = w_array[start:end]
        altitude_with_const = sm.add_constant(altitude_window)
        model = sm.WLS(signal_window, altitude_with_const, weights=w).fit()
        intercept, slope = model.params
        slopes.append(slope)
        intercepts.append(intercept)
        windows_start.append(altitude[start])

    # Step 2: Calculate fitted values
    fitted_profile = pd.DataFrame({'altitude': altitude, 'fitted_signal': np.nan})
    for start, slope, intercept in zip(windows_start, slopes, intercepts):
        end = start + window_size * (altitude[1] - altitude[0])
        window_altitudes = altitude[(altitude >= start) & (altitude <= end)]
        fitted_values = intercept + slope * window_altitudes
        for alt, fit in zip(window_altitudes, fitted_values):
            if not np.isnan(fitted_profile.loc[fitted_profile['altitude'] == alt, 'fitted_signal']).all():
                fitted_profile.loc[fitted_profile['altitude'] == alt, 'fitted_signal'] = (
                    fitted_profile.loc[fitted_profile['altitude'] == alt, 'fitted_signal'] + fit
                ) / 2
            else:
                fitted_profile.loc[fitted_profile['altitude'] == alt, 'fitted_signal'] = fit

    return fitted_profile







