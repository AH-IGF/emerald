"""
_Functions
===========

This module contains several mathemetical and physical functions-
- errors propagation
- Calculus for determining ABL values

Author: Afwan Hafiz
Date: 31.01.2024
"""

import os
import math
# from dev_python_module.emoral_processing.emoral_processing._preprocessor import Correction
import numpy as np
import uncertainties.unumpy as unp
import pandas as pd
try: import cupy as cp
except ImportError:
    print("CuPy is not installed. Falling back to NumPy if available.")
import xarray as xr
from scipy.integrate import cumulative_trapezoid as cumtrapz
from pyod.models.iforest import IForest

from .LicelReader.LicelReader import *
try:
    from _main import get_file_paths
except ImportError:
    from emoral_processing._main import get_file_paths

from emoral_processing._preprocessingHelper import InterpData
from emoral_processing._smoothing import interp_nan, smooth_data
from emoral_processing.molecular_properties import kings_factor_atmosphere

calcInterp = InterpData()



def get_std(std1, std2, debug=False):
    """
    Basic propagation of two variables with uncertainties for addition and substraction operation
    :param std1: array-like or scalar
    :param std2: array-like or scalar (default set to 0, module will generate zero-valued array in the size of std1)
    :return array-like or scalar propagated error from two input variables
    """
    std1 = cp.array(std1) 
    if type(std2) != type(std1):
        std2 = cp.array([std2]*(len(std1)))
    else:
        if std1.size != std2.size:
            if debug: print(std2.size)
            std2 = cp.array([std2] * (len(std1)))
        else:
            std2 = cp.array(std2)
    return cp.sqrt((std1 ** 2) + (std2 ** 2))

def get_std_cpu(std1, std2):
    """
    Basic propagation of two variables with uncertainties
    :param std1: array-like or scalar
    :param std2: array-like or scalar (default set to 0, module will generate zero-valued array in the size of std1)
    :return array-like or scalar propagated error from two input variables
    """
    try: std1 = np.array(std1.get())
    except: std1 = np.array(std1)
    if type(std2) != type(std1):
        try: std2 = np.array([std2]*(len(std1)))
        except: std2 = np.array([std2.get()] * (len(std1)))
    else:
        if std1.size != std2.size:
            std2 = np.array([std2] * (len(std1)))
        else:
            try: std2 = np.array(std2.get())
            except: std2 = np.array(std2)
    return np.sqrt(std1 ** 2 + (std2) ** 2)


def add_subtract_error(std1, std2):
    try: return math.sqrt(std1**2 + std2**2)
    except: return np.sqrt(std1**2 + std2**2)

def multiply_divide_error(std1, std2, A, B):
    try:    relative_std1 = std1 / A
    except: relative_std1 = np.nan
    try:    relative_std2 = std2 / B
    except: relative_std2 = np.nan
    return np.sqrt(relative_std1**2 + relative_std2**2)


# for range correction process:

def calc_std_rcs(sig_dataframe, rcs_dataframe, error_dataframe):
    """
    sig_dataframe, Dataframe of non rcs lidar signal
    rcs_dataframe, Dataframe of rcs lidar signal
    error_dataframe, Dataframe of std of non rcs lidar signal
    """

    rcs = rcs_dataframe
    std = error_dataframe
    ch_col = [col for col in rcs.columns if 'alti' not in col]
    std_rcs = pd.DataFrame(rcs['altitude'])
    for ch in ch_col:
        ch_rcs = rcs[ch]
        ch_std = std[ch]
        constant = rcs['altitude'] * 2
        # Calculate the absolute error in z
        # z = ch_rcs * constant**2
        absolute_error_z = abs(ch_rcs) * (ch_std / abs(sig_dataframe[ch]))
        std_rcs[ch] = absolute_error_z
    return std_rcs


def calc_std_fitting(a, b, x_values, delta_x_values):
    """
    Calculate error propagation for the fitting equation y = ax + b.

    Parameters:
    - a (float): The constant 'a' without error.
    - b (float): The constant 'b' without error.
    - x_values (array-like): An array of data values 'x'.
    - delta_x_values (array-like): An array of corresponding errors for 'x'.

    Returns:
    - y_values (numpy.ndarray): An array of calculated 'y' values.
    - delta_y_values (numpy.ndarray): An array of absolute errors in 'y'.
    """

    # Calculate the absolute error in y for each x
    delta_y_values = np.sqrt((a * delta_x_values)**2 + (0)**2)

    # Calculate y for each x
    # y_values = a * x_values + b

    return delta_y_values #y_values,

def is_array_safe_for_svd(A, condition_threshold=1e12):
    """
    Checks if a numpy array A is likely to run SVD without encountering convergence issues.
    
    Parameters:
        A (np.array): The input matrix.
        condition_threshold (float): Maximum acceptable condition number. Default is 1e12.
        
    Returns:
        safe (bool): True if the array passes all checks, False otherwise.
        message (str): Explanation of the check result.
    """
    # Check for NaN values
    if np.isnan(A).any():
        return False, "Array contains NaN values."
    
    # Check for infinite values
    if np.isinf(A).any():
        return False, "Array contains infinite values."
    
    # Check the condition number
    try:
        cond = np.linalg.cond(A)
    except Exception as e:
        return False, f"Error computing condition number: {e}"
    
    if cond > condition_threshold:
        return False, f"Matrix condition number is too high ({cond:.2e}); it may be ill-conditioned."

    # Attempt an SVD in a try/except block
    try:
        # We do not need the SVD results; we only check if it converges.
        _ = np.linalg.svd(A, full_matrices=False)
    except np.linalg.LinAlgError as e:
        return False, f"SVD did not converge: {e}"
    except Exception as e:
        return False, f"Unexpected error during SVD: {e}"
    
    return True, "Matrix is safe for SVD."

import math

def absolute_uncertainty(counts):
    """
    Calculate absolute uncertainty for photon counting assuming Poisson statistics.
    
    Parameters:
        counts (float/array-like): Measured photon counts.
        
    Returns:
        float: Absolute uncertainty (sqrt(counts)).
    """
    if isinstance(counts, (int, float)):
        print('int or float')
        return math.sqrt(counts)
    else:
        return np.sqrt(counts)


def relative_uncertainty(counts):
    """
    Calculate relative uncertainty for photon counting.
    Multiply by 100 to get percentage.
    
    Parameters:
        counts (float/array-like): Measured photon counts.
        
    Returns:
        float: Relative uncertainty as a fraction.
    """
    def absolute_uncertainty(counts):
        """
        Calculate absolute uncertainty for photon counting assuming Poisson statistics.
        
        Parameters:
            counts (float/array-like): Measured photon counts.
            
        Returns:
            float: Absolute uncertainty (sqrt(counts)).
        """
        if isinstance(counts, (int, float)):
            print('int or float')
            return math.sqrt(counts)
        else:
            return np.sqrt(counts)
    abs_unc = absolute_uncertainty(counts)
    if isinstance(counts, (int, float)):
        return abs_unc / counts if counts != 0 else float('inf')
    else:
        return np.divide(abs_unc, counts, out=np.full_like(abs_unc, float('inf')), where=counts != 0)

def mean_standard_error(data_std, n):
    """
    Calculate the mean standard error.
    
    Parameters:
        data_std (float/array-like): Standard deviation of the data.
        absolute_uncertainty (float/array-like): Absolute uncertainty of the data.
        n (int): Number of samples.
        
    Returns:
        float: Mean standard error.
    """
    if isinstance(data_std, (int, float)):
        return (data_std ) / math.sqrt(n)
    else:
        return (data_std ) / np.sqrt(n)

def error_rcs(sig_dataframe, rcs_dataframe, error_dataframe):
    """
    sig_dataframe, Dataframe of non rcs lidar signal
    rcs_dataframe, Dataframe of rcs lidar signal
    error_dataframe, Dataframe of std of non rcs lidar signal
    """

    rcs = rcs_dataframe
    std = error_dataframe
    ch_col = [col for col in rcs.columns if 'alti' not in col]
    std_rcs = pd.DataFrame(rcs['altitude'])
    for ch in ch_col:
        ch_rcs = rcs[ch]
        ch_std = std[ch]
        constant = rcs['altitude'] * 2
        # Calculate the absolute error in z
        # z = ch_rcs * constant**2
        absolute_error_z = abs(ch_rcs) * (ch_std / abs(sig_dataframe[ch]))
        std_rcs[ch] = absolute_error_z
    return std_rcs

def find_noise_start(signal, window_size=20, noise_threshold=1e-3):
    """
    Determines the index where the signal starts to only oscillate around zero.
    
    Parameters:
      signal          : numpy array of signal values.
      window_size     : the number of consecutive samples used to check for noise characteristics.
      noise_threshold : the maximum absolute value for all samples in the window to be considered noise.
    
    Returns:
      The index where the noise begins; returns -1 if no segment qualifies.
    """
    # Loop through the signal with the specified window size.
    for i in range(len(signal) - window_size + 1):
        window = signal[i:i+window_size]
        
        # Check if all values in the window are within the noise threshold.
        if np.max(np.abs(window)) < noise_threshold:
            return i  # Found the index where the signal is essentially noise.

        else:  # If no segment is found, return -1.
            return -1


def calc_std_fitting_v2(a, b, x_values, delta_x_values):
    """
    Calculate error propagation for the fitting equation y = ax + b.

    Parameters:
    - a (float): The constant 'a' without error.
    - b (float): The constant 'b' without error.
    - x_values (array-like): An array of data values 'x'.
    - delta_x_values (array-like): An array of corresponding errors for 'x'.

    Returns:
    - y_values (numpy.ndarray): An array of calculated 'y' values.
    - delta_y_values (numpy.ndarray): An array of absolute errors in 'y'.
    """

    # Calculate the absolute error in y for each x
    delta_y_values = np.sqrt((a * delta_x_values)**2 + (0)**2)

    # Calculate y for each x
    y_values = a * x_values + b

    return y_values, delta_y_values


# def avg_over_time(directory_path,ch_idx:int=4):
#     ch_names    = ['0355_s_an','0355_s_ph','0355_p_an','0355_p_ph','1064_s_an','0532_p_an','0532_p_ph','0532_s_an','0532_s_ph','0387_o_an','0387_o_ph','0408_o_an','0408_o_ph','0607_o_an','0607_o_ph','0470_o_an','0470_o_ph']
#     try:
#         # Get a list of all files in the directory
#         # files = os.listdir(directory_path)
#         files = sorted(get_file_paths(directory_path))        
#         if len(files)>1:
#             print('Files found: ',len(files))   
#             # Filter out directories from the list
#             first_data = LicelFileReader(files[0])
#             last_data  = LicelFileReader(files[-1])
#             ch_name, startTime, stopTime = ch_names[ch_idx], first_data.GlobalInfo.StartTime, last_data.GlobalInfo.StopTime
#             # file_names = [file for file in files if os.path.isfile(os.path.join(directory_path, file))]
#             avg_profile, counter = 0, 0
            
#             for file_name in files:
#                 data = LicelFileReader(file_name) 
#                 avg_profile += data.dataSet[ch_idx].physData 
#                 counter += 1
#             avg_profile/counter
        
#         elif len(files)==1: 
#             print('Single file found',files)
#             data = LicelFileReader(file_name) 
#             avg_profile = data.dataSet[ch_idx].physData 
#             ch_name, startTime, stopTime = ch_names[ch_idx], data.GlobalInfo.StartTime, data.GlobalInfo.StopTime
        
#         return avg_profile, ch_name, startTime, stopTime

#     except Exception as e:
#         print(f"Error: {e}")
#         return []
def avg_over_time(directory_path,
                  ch_idx:int=4,
                  debug=False, 
                  ch_names=None, 
                  ):
    if ch_names == None: ch_names    = ['0355_s_an','0355_s_ph','0355_p_an','0355_p_ph','1064_s_an','0532_p_an','0532_p_ph','0532_s_an','0532_s_ph','0387_o_an','0387_o_ph','0408_o_an','0408_o_ph','0607_o_an','0607_o_ph','0470_o_an','0470_o_ph']
    try:
        # Get a list of all files in the directory
        # files = os.listdir(directory_path)
        files = sorted(get_file_paths(directory_path))
        files = [file for file in files if '.dat' not in file]        
        startTime, stopTime = LicelFileReader(files[0]).GlobalInfo.StartTime, LicelFileReader(files[-1]).GlobalInfo.StopTime
        # sum_profile = None
        if len(files)>1:
            if debug: print('Files found: ',len(files))   
            # Filter out directories from the list
            # first_data = LicelFileReader(files[0])
            # last_data  = LicelFileReader(files[-1])
            print(files[0], files[-1])
            ch_name= ch_names[ch_idx]
            # file_names = [file for file in files if os.path.isfile(os.path.join(directory_path, file))]
            sum_profile, counter = None, 0
            for file_name in files:
                data = LicelFileReader(file_name) 
                if sum_profile is None: sum_profile = data.dataSet[ch_idx].physData 
                else: sum_profile += data.dataSet[ch_idx].physData
                counter += 1
            avg_profile = sum_profile/counter
            return avg_profile, ch_name, startTime, stopTime
        else: 
            print('Single file found',files)
            # continue
            data = LicelFileReader(files[0]) 
            avg_profile = data.dataSet[ch_idx].physData 
            ch_name, startTime, stopTime = ch_names[ch_idx], data.GlobalInfo.StartTime, data.GlobalInfo.StopTime
        
    except Exception as e:
        print(f"Error: {e}")
        return []
def get_profile(filePath, drkProfile=None, ch_idx:int=4, firstbin=21, maxbins=3000, debug=False):
    """
    get a single channel from the raw binary file (read a single raw file)
    filePath = the path to the raw file
    ch_idx   = the channel idx (int)
    maxbins  = the maximum number of bins to be included in the profile (int)
    debug    = a boolean flag to enable debugging (bool)

    This function retrieves a single channel from the raw binary file specified by 'filePath'.
    The 'ch_idx' parameter specifies the index of the desired channel.
    The 'maxbins' parameter sets the maximum number of bins to be included in the profile.
    The 'debug' parameter, when set to True, will print the channel name to the console.

    The function returns a tuple containing the profile data, the channel name, the start time, and the stop time.
    """
    data = LicelFileReader(filePath)
    # channel string name in new system (after september 2022 upgrade)
    ch_names    = ['0355_s_an','0355_s_ph','0355_p_an','0355_p_ph','1064_s_an','0532_p_an','0532_p_ph','0532_s_an','0532_s_ph','0387_o_an','0387_o_ph','0408_o_an','0408_o_ph','0607_o_an','0607_o_ph','0470_o_an','0470_o_ph']
    ch_name, startTime, stopTime, s_height = ch_names[ch_idx], data.GlobalInfo.StartTime, data.GlobalInfo.StopTime, data.GlobalInfo.Height
    if drkProfile is not None:
        profile = data.dataSet[ch_idx].physData - drkProfile
        bkgVal = np.mean(profile[-10000:])
        profile = (profile - bkgVal)[firstbin:maxbins]
    else:
        profile = data.dataSet[ch_idx].physData[firstbin:maxbins]
    # background = data.dataSet[ch_idx].physData[-10000:]

    if debug:
        print(ch_names[ch_idx])

    return profile, ch_name, startTime, stopTime, s_height

def get_elda_product(varName: str, elda_data: xr.Dataset):
    alti_beta = pd.Series([float(val) for val in (elda_data.altitude.values.T)])
    beta_data = pd.Series([float(val) for val in (elda_data[f'{varName}'].values.T)])
    beta_data_dts = pd.Series([float(val) for val in (elda_data[f'error_{varName}'].values.T)])
    return beta_data, beta_data_dts, alti_beta

def get_avg_profile(avgSigProfile, avgDrkProfile=None, firstbin=21, maxbins=3000, bkgHigh=15000, bkgLow=10000):
    """
    get a single channel from the raw binary file (read a single raw file)
    filePath = the path to the raw file
    ch_idx   = the channel idx (int)
    maxbins  = the maximum number of bins to be included in the profile (int)
    debug    = a boolean flag to enable debugging (bool)

    This function retrieves a single channel from the raw binary file specified by 'filePath'.
    The 'ch_idx' parameter specifies the index of the desired channel.
    The 'maxbins' parameter sets the maximum number of bins to be included in the profile.
    The 'debug' parameter, when set to True, will print the channel name to the console.

    The function returns a tuple containing the profile data, the channel name, the start time, and the stop time.
    """
    # channel string name in new system (after september 2022 upgrade)
    
    if avgDrkProfile is not None:
        print ("drk profile is available")
        profile = avgSigProfile - avgDrkProfile
        bkgVal  = np.mean(profile[bkgLow:bkgHigh])
        if firstbin is not None or maxbins is not None:
            profile = (profile - bkgVal)[firstbin:maxbins]  
        else: profile = (profile - bkgVal)
    else:
        profile = avgSigProfile
        bkgVal  = np.mean(profile[bkgLow:bkgHigh])
        if firstbin is not None or maxbins is not None:
            profile = (profile - bkgVal)[firstbin:maxbins]  
        else: profile = (profile - bkgVal)


    return profile

# gradient methods for ABLH
def ablh_GM(rcs:np.array, height:np.array, min_height:int=300, max_height:int=5000) -> float:
    """
    First order gradient method for determining ABLH, ref Hayden et al. [76] and Flamant [69]
    return: (float) of estimated ablh values
    """
    rcs      = smooth_data(rcs, 50)
    gradient = np.gradient(rcs, height)
    gradient = smooth_data(gradient, 30)
    gradient = pd.DataFrame({'altitude':height, 'gradient':gradient})
    gradient = gradient[(gradient['altitude'] <= max_height) & (gradient['altitude'] >= min_height)] # filtering since ablh should not exeed km and lower that 300m
    ABLH     = gradient['altitude'][gradient['gradient'].idxmin()]
    return ABLH

def norm_to_unity(rcs:np.array) -> np.array:
    """
    Normalize rcs values to unity (0 to 1 range).

    Parameters:
    rcs (np.array): An array of rcs values. The array should be of type np.array.

    Returns:
    np.array: A normalized array of rcs values. The values in the returned array will be in the range of 0 to 1.

    This function takes an array of rcs values as input and normalizes them to a range of 0 to 1.
    The normalization is done by subtracting the minimum value from each rcs value and then dividing by the difference between the maximum and minimum values.
    The resulting normalized array is returned.
    """
    rcs_min = np.nanmin(rcs)  # Find the minimum value in the rcs array
    rcs_max = np.nanmax(rcs)  # Find the maximum value in the rcs array
    rcs_norm = (rcs - rcs_min) / (rcs_max - rcs_min)  # Normalize the rcs values
    return rcs_norm  # Return the normalized array

def norm_to_one(rcs:np.array, norm_range:int = 1000) -> np.array:
    """
    Normalize rcs values to max as 1.

    Parameters:
    - rcs (np.array): rcs values
    - norm_range (int): number of bins to normalize (default is 1000)

    Returns:
    - np.array: normalized rcs values

    This function normalizes the given rcs values to a range of 0 to 1. The normalization is done by dividing each rcs value by the maximum value in the specified range. The resulting normalized array is returned.
    """
    norm_rcs = 1 / np.nanmax(rcs[:norm_range])  # normalization value
    rcs_norm = rcs * norm_rcs  # normalize the rcs values
    return rcs_norm


class advanceCalculation:
    def calc_angstrom_exponent_v1(self, extinction1, extinction2, wavelength1=355, wavelength2=532):
        """
        Calculates the Angstrom exponent given two wavelength bands and their
        corresponding aerosol extinction coefficients.
        based on the literature of 
        
        Parameters:
        extinction1 (np.ndarray): The aerosol extinction coefficient profile for the first band.
        extinction2 (np.ndarray): The aerosol extinction coefficient profile for the second band.
        wavelength1 (float, optional): The wavelength value for the first band in nm. Default is 440 nm.
        wavelength2 (float, optional): The wavelength value for the second band in nm. Default is 870 nm.
        
        Returns:
        angstrom_exp (float): The Angstrom exponent calculated from the given wavelengths and extinction coefficients.
        """
        # Calculate the Angstrom exponent
        angstrom_exp = -(np.log(extinction1/extinction2) / np.log(wavelength1/wavelength2))
        return angstrom_exp
    
    def calc_angstrom_exp_v2(self, extinction1, extinction2, wavelength1=355,wavelength2=532):
        """
        Calculates the Angstrom exponent given two wavelength bands and their
        corresponding aerosol extinction coefficients.
        based on the literature of C. Weitkamp: Lidar Range-Resolved Optical Remote Sensing of the Atmosphere, 2005
        
        Parameters:
        extinction1 (np.ndarray): The aerosol extinction coefficient profile for the first band.
        extinction2 (np.ndarray): The aerosol extinction coefficient profile for the second band.
        wavelength1 (float, optional): The wavelength value for the first band in nm. Default is 440 nm.
        wavelength2 (float, optional): The wavelength value for the second band in nm. Default is 870 nm.
        
        Returns:
        angstrom_exp (float): The Angstrom exponent calculated from the given wavelengths and extinction coefficients.
        """
        # Calculate the Angstrom exponent
        angstrom_exp = (np.log(extinction1/extinction2) / np.log(wavelength2/wavelength1))
        return angstrom_exp
    
    def calc_angstrom_exp_v3(self, extinction1, extinction2,
                            err1, err2,
                            wavelength1=355, wavelength2=532):
        """
        Calculates the Angstrom exponent and its propagated uncertainty 
        given two wavelength bands and their aerosol extinction coefficients.

        Based on C. Weitkamp (2005).

        Parameters
        ----------
        extinction1 : np.ndarray
            Aerosol extinction coefficient profile at wavelength1.
        extinction2 : np.ndarray
            Aerosol extinction coefficient profile at wavelength2.
        err1 : np.ndarray
            Uncertainty associated with extinction1.
        err2 : np.ndarray
            Uncertainty associated with extinction2.
        wavelength1 : float, default=355
            Wavelength in nm for extinction1.
        wavelength2 : float, default=532
            Wavelength in nm for extinction2.

        Returns
        -------
        angstrom_exp : np.ndarray
            Ångström exponent values.
        angstrom_err : np.ndarray
            Propagated uncertainties of the Ångström exponent.
        """

        # avoid division warnings
        valid = (extinction1 > 0) & (extinction2 > 0)
        extinction1 = np.where(valid, extinction1, np.nan)
        extinction2 = np.where(valid, extinction2, np.nan)
        err1 = np.where(valid, err1, np.nan)
        err2 = np.where(valid, err2, np.nan)

        # main calculation
        # log_ratio = np.log(wavelength2 / wavelength1)
        log_ratio = np.log(wavelength1 / wavelength2)
        angstrom_exp = - np.log(extinction1 / extinction2) / log_ratio

        # error propagation
        rel_err1 = (err1 / extinction1)**2
        rel_err2 = (err2 / extinction2)**2
        angstrom_err = (1.0 / abs(log_ratio)) * np.sqrt(rel_err1 + rel_err2)

        return angstrom_exp, angstrom_err

    @staticmethod
    def calc_AOD_profile_v2(alpha_z, alpha_err, altitude):
        """
        Calculate the optical depth by integrating the extinction coefficient over altitude.

        Parameters:
        alpha_z (array-like): Extinction coefficient as a function of altitude.
        z (array-like): Altitude values corresponding to the extinction coefficients.

        Returns:
        float: The optical depth.
        """
        alpha_z[alpha_z<0] = np.nan#0 # filter negative values and replace it with nan
        alpha_z = interp_nan(alpha_z)
        
        AOD = [0] # staring values
        for i in range (1,len(altitude)):
            AOD.append(trapz(alpha_z[:i],altitude[:i]))
        return AOD

    def calc_lr(self,alpha,beta):
            """
            Calculate the lidar ration from alpha and beta parameters

            Parameters:
            - alpha (float/array): alpha parameter
            - beta (float/array): beta parameter
            Returns:
            - float/array: lidar ratio
            """
            return alpha/beta

        # functions:
    def calc_cl(self, beta1, beta2, filter=False, minVal=-2, maxVal=6):
        """
        Calculate color ratio, beta1 should be smaller than beta2

        Parameters:
        - beta1 (float): The first color component value.
        - beta2 (float): The second color component value.    
        - filter (bool, optional): Whether to filter out the values that are outside the range (minValue, maxValue). Default is False. Default values is based on nataloi
        - minVal (float, optional): The minimum value of the range. Default is -2.
        - maxVal (float, optional): The maximum value of the range. Default is 6.

        Returns:
        - float: The calculated color ratio, beta1 divided by beta2.
        """
        cl = np.array(beta1 / beta2)
        # filter out the values that are outside the range (minValue, maxValue)
        if filter:
            cl[cl < minVal] = np.nan
            cl[cl > maxVal] = np.nan
        return cl

    def calc_ci(beta1, beta2,filter=False, minVal=-2, maxVal=6):
        """
        Calculate color index, beta1 should be smaller than beta2
        Parameters:
        Parameters:
        - beta1 (float): The first color component value.
        - beta2 (float): The second color component value.
        - filter (bool, optional): Whether to filter out the values that are outside the range (minValue, maxValue). Default is False. Default values is based on nataloi
        - minVal (float, optional): The minimum value of the range. Default is -2.
        - maxVal (float, optional): The maximum value of the range. Default is 6.

        Returns:
        - float: The calculated color index, beta1 divided by beta2.
        """
        ci = np.array( - (np.ln(beta1/beta2) / (beta1/beta2)))
        # filter out the values that are outside the range (minValue, maxValue)
        if filter:
            ci[ci < minVal] = np.nan
            ci[ci > maxVal] = np.nan
        return - (np.ln(beta1/beta2) / (beta1/beta2))
    def calc_ext_from_AE(desired_wv:float, ref_wv:float, ref_ext, AE_profile):
        """
        extrapolate extiction or backscatter profile for selected wavelength from know profiles and known AE
        args:
        desired_wv:float    = the values of the desired wavelength
        ref_wv:int          = the reference wavelength ie., 355.,
        ref_ext:np.arrray   = the reference extinction profile
        AE_profile:np.array = the reference AE profile
        """
        return ref_ext * (desired_wv / ref_wv)**(-AE_profile)

    def calc_ext_from_AE_v1(desired_wv:float, ref_wv:float, ref_alpha:float, ae: float):
        """
        extrapolate extinction or backscatter profile for selected wavelength from know profiles and known AE
        for desired wv is smaller thatn ref wv is larger
        args:
        desired_wv:float    = the values of the desired wavelength
        ref_wv:int          = the reference wavelength ie., 355.,
        """
        # manually calculate alpha_p using the formula
        desired_alpha =  ref_alpha * np.exp(-ae * np.log(desired_wv / ref_wv))
        return desired_alpha

    def calc_ext_from_AE_v2(desired_wv:float, ref_wv:float, ref_alpha:float, ae: float):
        """
        extrapolate extinction or backscatter profile for selected wavelength from know profiles and known AE
        for ref_wv smaller than desired wv
        args:
        desired_wv:float    = the values of the desired wavelength
        ref_wv:int          = the reference wavelength ie., 355.,
        """
        # manually calculate alpha_p using the formula
        desired_alpha =  ref_alpha / (np.exp(-ae * np.log(ref_wv / desired_wv)))
        return desired_alpha
    
    def calc_ext_from_AE_avg(self, desired_wv:float, AE_mean:float, ref_wv_1=355, ref_alpha_1=355., ref_wv_2=532, ref_alpha_2=532.):
        """
        extrapolate extiction or backscatter profile for selected wavelength from know profiles and known AE
        args:
        desired_wv:float    = the values of the desired wavelength
        ref_wv:int          = the reference wavelength ie., 355.,
        ref_ext:np.arrray   = the reference extinction profile
        AE_profile:np.array = the reference AE profile
        """
        def calc_ext_from_AE_v1(desired_wv:float, ref_wv:float, ref_alpha:float, ae: float):
            """
            extrapolate extinction or backscatter profile for selected wavelength from know profiles and known AE
            for desired wv is smaller thatn ref wv is larger
            args:
            desired_wv:float    = the values of the desired wavelength
            ref_wv:int          = the reference wavelength ie., 355.,
            """
            # manually calculate alpha_p using the formula
            desired_alpha =  ref_alpha * np.exp(-ae * np.log(desired_wv / ref_wv))
            return desired_alpha

        def calc_ext_from_AE_v2(desired_wv:float, ref_wv:float, ref_alpha:float, ae: float):
            """
            extrapolate extinction or backscatter profile for selected wavelength from know profiles and known AE
            for ref_wv smaller than desired wv
            args:
            desired_wv:float    = the values of the desired wavelength
            ref_wv:int          = the reference wavelength ie., 355.,
            """
            # manually calculate alpha_p using the formula
            desired_alpha =  ref_alpha / (np.exp(-ae * np.log(ref_wv / desired_wv)))
            return desired_alpha
        alpha_p387_v2 = calcInterp.interp_nan(calc_ext_from_AE_v2(desired_wv,ref_wv_1,ref_alpha_1,AE_mean))
        alpha_p387_v1 = calcInterp.interp_nan(calc_ext_from_AE_v1(desired_wv,ref_wv_2,ref_alpha_2,AE_mean))
        alpha_p387_avg = (alpha_p387_v1 + alpha_p387_v2) / 2
        return alpha_p387_avg

from datetime import datetime, timedelta
class calcAtmoParams:
    def find_closest_sonde_file(self,sondeDir, target_date):
        """
        Find the closest sonde file in the sondeDir based on the target_date.

        Parameters:
        sondeDir (str): The directory containing the sonde files.
        target_date (datetime): The target date to find the closest sonde file.

        Returns:
        str: The path to the closest sonde file.
        """
        sonde_files = [f for f in os.listdir(sondeDir) if f.endswith('.txt') and '-list' not in f]
        closest_file = None
        min_time_diff = float('inf')
        # print(sonde_files)
        if len(sonde_files) < 1:
            print('No sonde files found in the directory')
            return None
        for file in sonde_files:
            # print(file)
            file_date_str = file.split('_')[0] + file.split('_')[1]
            file_date = datetime.strptime(file_date_str, '%Y%m%d%H%M')
            time_diff = abs((file_date - target_date).total_seconds())

            if time_diff < min_time_diff:
                min_time_diff = time_diff
                closest_file = file

        if min_time_diff >= 3600:
            time_diff_str = f'{min_time_diff / 3600:.2f} hours'
        else:
            time_diff_str = f'{min_time_diff / 60:.2f} minutes'
        
        print(f'Time difference between closest sonde file and target date: {time_diff_str}')
        return os.path.join(sondeDir, closest_file), time_diff_str
    def calc_lidar_constant(self, lambda_, N_Mol):
            """
            Calculate the lidar constant.
            Function:
            alpha_O3 = c * E0(lambda) * Ohm(lamda,range) * Ar * Tt(lambda) * Tr(lambda)
            where:
            - c: Speed of light in vacuum (3e8 m/s)
            - E0: Single pulse energy of laser (???)
            - Ohm: lidar geometric factor (overlap factor)
            - Ar: Area of receiver telescope
            - Tt and Tr: Total transmittance of the transmitting and receiveing optical units
            
            Parameters:
            - lambda_ (float): Wavelength of light in meters.
            - N_Mol (float): Ozone number density in molecules/m^3.
                    
            Returns:
            - alpha_O3 (float): Ozone absorption coefficient.
            """
            
            # Ozone absorption cross-section
            return 3e8 * 112 * 0.3
    # Atmospheric transmission function
    def atm_transmission(self, wavelength_emitted, wavelength_received, altitudes):
        """
        Calculate atmospheric transmission based on the wavelength of the emitter laser and received laser,
        and using standard pressure and temperature to calculate atmospheric molecular extinction.
        
        Parameters:
        - wavelength_emitted (float): Wavelength of the emitter laser in meters.
        - wavelength_received (float): Wavelength of the received laser in meters.
        - altitudes (array-like): Altitudes at which to calculate the atmospheric transmission.
        
        Returns:
        - transmission (array-like): Atmospheric transmission values corresponding to the given altitudes.
        """
        
        # Constants
        temperature = 288.15  # Standard temperature in Kelvin
        pressure = 101325  # Standard pressure in Pascals
        
        # Calculate atmospheric molecular extinction coefficients
        alpha_emitted = calc_alpha_molecular(1, wavelength_emitted, temperature=temperature, pressure=pressure)
        alpha_received = calc_alpha_molecular(1, wavelength_received, temperature=temperature, pressure=pressure)
        
        # Calculate atmospheric transmission
        transmission = np.exp(-(alpha_emitted + alpha_received) * altitudes)
        
        return transmission

    def calc_alpha_molecular(self, N_Mol, lambda_ , n = 1.000277, temperature=None, pressure=None):
        """
        Calculate the molecular extinction coefficient accounting for both nitrogen 
        scattering and ozone absorption.
        
        Parameters:
        - N_Mol (float): Molecule number density (i.e N2, H) 
        - sigma_Mol (float): Molecule absorption cross-section ()
        - lambda_ (float): Wavelength of light in meters.
        - sigma_O3 (float): Ozone absorption cross-section in m^2/molecule.
        - N_O3 (float): Ozone number density in molecules/m^3.
        - n (float): Refractive index of standard air
        
        Returns:
        - alpha_total (float or array-like): Total molecular extinction coefficient.
        """
            
        

        def calculate_rayleigh_scattering_coefficient(wavelength=lambda_, pressure=[101325], temperature=[288.15]):
            """
            Calculate the Rayleigh scattering coefficient in the atmosphere.

            Parameters:
            - wavelength: The wavelength of light in meters.
            - pressure: The atmospheric pressure in Pascals. Default is 101325 Pa (standard atmospheric pressure).
            - temperature: The temperature in Kelvin. Default is 288.15 K (15°C, standard room temperature).

            Returns:
            - The Rayleigh scattering coefficient in 1/meters.

            Formula:
            - The Rayleigh scattering coefficient is calculated based on the formula:
            (8 * pi^3 * (n^2 - 1)^2) / (3 * N * wavelength^4)
            where n is the refractive index of air (assumed to be 1.000277),
            N is the number of molecules per unit volume, calculated as (pressure / (Boltzmann constant * temperature)).
            """

            # Constants
            pi = np.pi
            boltzmann_constant = 1.380649e-23  # m^2 kg s^-2 K^-1
            refractive_index_of_air = 1.000277
            ns  = 1e-8 * (5791817 / (238.0185 - (1/wavelength)**2) + 167909 / (57.362 - (1/wavelength)**2)) # refractive index of air
            # Calculate the number of molecules per unit volume (N)
            N = pressure / (boltzmann_constant * temperature)

            # # Calculate the Rayleigh scattering coefficient
            # rayleigh_scattering_coefficient = (8 * pi**3 * (refractive_index_of_air**2 - 1)**2) / (3 * N * (wavelength**4))   

            # modification since the profile seems to be flipped on x axis
            rayleigh_scattering_coefficient = []
            for p, t in zip(reversed(pressure), reversed(temperature)):
                N = p / (boltzmann_constant * t)
                # numerator   = 24 * np.pi**3 * (ns**2 - 1)**2 
                # denumerator = (wavelength** 4 * N**2 * (ns**2 + 2))**2
                # rayleigh_sca = numerator / denumerator
                # rayleigh_scattering_coefficient.append(rayleigh_sca)
                rayleigh_scattering_coefficient.append((8 * pi**3 * (refractive_index_of_air**2 - 1)**2) / (3 * N * (wavelength**4)))
                
            
            return np.array(rayleigh_scattering_coefficient)
        
        if temperature is None or pressure is None: 
            # Calculate Rayleigh scattering coefficient for nitrogen
            print('using standard atmosphere')
            beta_Rayleigh = (8 * np.pi**3 * (n**2 - 1)**2) / (3 * (lambda_**4) * N_Mol)
        else: 
            print('using sonde data --> need to be updated, convert the raw units of sonde to standard units')
            beta_Rayleigh = calculate_rayleigh_scattering_coefficient(wavelength=lambda_, pressure=pressure, temperature=temperature)
        
        # For Rayleigh scattering, the extinction coefficient is equal to the scattering coefficient + absorption coefficient (absoprtion for nitrogran is negligible)
        alpha_N2 = beta_Rayleigh #+ (N_Mol*sigma_Mol)
        
        
        # Calculate ozone absorption coefficient
            
        N_O3 = N_Mol
        sigma_O3 = 1.65e-22
        alpha_O3 = sigma_O3 * N_O3 # check unit
        
        # print(len(alpha_O3), len(alpha_N2))
        
        # Total extinction coefficient is the sum of nitrogen scattering and ozone absorption
        alpha_total = alpha_N2 + alpha_O3
        
        return beta_Rayleigh, alpha_total

    
    def calc_mol_alpha_beta(self, 
                            dwavelength, 
                            pressureArray,
                            temperatureArray, 
                            lr_part=55):
        """
        Calculate the alpha and beta values from the avaialbel pressure and temperature profiles
        params:
        - dwavelength: the wavelength of the laser --> in integer, ie., 355
        - pressureArray: the pressure profile --> in hPa
        - temperatureArray: the temperature profile --> in K
        - LR_part: the lidar ratio of the particle --> default values is 55
        """
        # Load the standard atmospheric data


        # P_groud = 1.013 * 10**5
        # NL = 2.479 * 10**25

        # range_tp = std_tp.iloc[1:, 0].values
        T = temperatureArray
        P = pressureArray

        wavelength = dwavelength / 1000 # this unit is from the calculation original

        ns = 1 + 10**(-8) * (5791817 / (238.0185 - (1 / wavelength)**2) + 167909 / (57.362 - (1 / wavelength)**2))
        Fk = kings_factor_atmosphere(dwavelength)
        Ns = 2.547 * 10**19  # unit cm^-3

        R_star = 8.31432
        M = 28.9644e-3
        R = R_star / M
        Na = 6.022141e23

        beta_m = 100 * ((9 * np.pi**2) / (Ns**2 * (wavelength * 0.0001)**4)) * ((ns**2 - 1) / (ns**2 + 2))**2 * Fk * 1e-6 * P / (R * T) * Na / M  # unit m^-1 sr^-1

        # attenuated_beta = data_signal / 1.9117e+12  # 1.3235e+12
        S1 = lr_part  # lidar ratio of particle
        S2 = 8 * np.pi / 3  # lidar ratio of molecule
        alpha_m = S2 * beta_m  # molecule alpha
        return beta_m, alpha_m

    # Deta = 1  # Assuming Deta is defined somewhere in the notebook
    # alpha_sum = np.exp(2 * np.sum(alpha_m * Deta))

    def calc_transmission_old(self, arrayAltitude, arrayExtCoeff):
        
        def calculate_expression(z, xi_values, alpha_lambda_N2_values, d_values):
            # Ensure that the xi_values are within the range of integration
            xi_values               = np.array(xi_values)
            alpha_lambda_N2_values  = np.array(alpha_lambda_N2_values)
            d_values                = np.array(d_values)

            # Find the indices up to the value of z
            z_index = np.searchsorted(xi_values, z)
            
            # Slice the arrays up to the corresponding z index
            xi_slice = xi_values[:z_index + 1]
            alpha_lambda_N2_slice = alpha_lambda_N2_values[:z_index + 1]
            d_slice = d_values[:z_index + 1]

            # Calculate the integrand values
            integrand_values = alpha_lambda_N2_slice * d_slice
            
            # Compute the integral using the trapezoidal rule
            integral_value = np.trapz(integrand_values, xi_slice)
            
            # Calculate the exponential of the negative integral
            # result = np.exp(-integral_value)
            result = (integral_value)
            return result

        # Example usage:
        xi_values               = arrayAltitude    # Example xi values, replace with actual xi values
        alpha_lambda_N2_values  = arrayExtCoeff    # Example alpha_lambda_N2 values, replace with actual values
        d_values                = np.diff(arrayAltitude)  # Example d values, replace with actual values
        d_values                = np.append(d_values, d_values[-1]) # to keep the same size
        # print(len(d_values), len(alpha_lambda_N2_values), len(xi_values))
        results = []
        for x in xi_values:
            result = calculate_expression(x, xi_values, alpha_lambda_N2_values, d_values)
            results.append(result)
            # print(f"The result of the expression at x={x} is: {result}")
        return np.exp(-np.array(results))
    
    def calc_transmission(self, altitudeArray, extinctionArray):
        """
        Calculate the transmission T(λ, z) as an array for each z value.
        
        Parameters:
            lambda_val: float
                Constant wavelength λ (not directly used since a is already given as an array).
            z_array: array-like
                Array of z values (e.g., [z0, z1, z2, ..., zn]).
            a_array: array-like
                Array of a(λ, z) values corresponding to z_array.
        
        Returns:
            array-like
                Array of transmission T(λ, z) values corresponding to z_array.
        """
        # Cumulative integral using the trapezoidal rule
        cumulative_integral = cumtrapz(extinctionArray, altitudeArray, initial=0)
        
        # Calculate the transmission for each z value
        T_array = np.exp(-cumulative_integral)
        
        return T_array
    
    def calc_integral(self, altitudeArray, extinctionArray):
        """
        Calculate the cumulative integral as an array for each z value.
        
        Parameters:
            lambda_val: float
                Constant wavelength λ (not directly used since a is already given as an array).
            z_array: array-like
                Array of z values (e.g., [z0, z1, z2, ..., zn]).
            a_array: array-like
                Array of a(λ, z) values corresponding to z_array.
        
        Returns:
            array-like
                Array of transmission T(λ, z) values corresponding to z_array.
        """
        # Cumulative integral using the trapezoidal rule
        cumulative_integral = cumtrapz(extinctionArray, altitudeArray, initial=0)
        
        # Calculate the transmission for each z value
        return cumulative_integral
    @staticmethod
    def epsilon_N2_v2(Fk):
        """ Returns the epsilon parameters of N2 for a given wavelength.
        
        epsilon = (gamma / alpha )**2 is the relative anisotropy.
        
        Ra according to  She (2000).
        
        She, C.-Y. Spectral structure of laser light scattering revisited: 
        bandwidths of nonresonant scattering lidars. 
        Appl. Opt. 40, 4875-4884 (2001)
        
        Parameters
        ----------
        wavenumber : float
        wavenumber (defined as 1/lamda) in m-1 

        Returns
        -------
        e : float
        ...
        """

        e = (Fk - 1.) * 9 / 2.

        return e
    @staticmethod
    def calc_beta_molecular_polarization(NumberDensity, Wavelength, Fk = 1.05289, mode='parallel'):
        """
        Calculate molecular backscatter coefficient

        Parameters
        ----------
        NumberDensity : float
            Number density of the atmosphere
        Temperature : float
            Temperature of the atmosphere
        Pressure : float
            Pressure of the atmosphere
        Wavelength : float
            Wavelength of the laser
        Fk = 1.05289 : at STD
        Returns
        -------
        beta_molecular : float
            Molecular backscatter coefficient
        """
        from emoral_processing._preprocessingHelper import hpa_to_pa, celsius_to_kelvin
        def epsilon_N2_v2(Fk):
            """ Returns the epsilon parameters of N2 for a given wavelength.
            
            epsilon = (gamma / alpha )**2 is the relative anisotropy.
            
            Ra according to  She (2000).
            
            She, C.-Y. Spectral structure of laser light scattering revisited: 
            bandwidths of nonresonant scattering lidars. 
            Appl. Opt. 40, 4875-4884 (2001)
            
            Parameters
            ----------
            wavenumber : float
            wavenumber (defined as 1/lamda) in m-1 

            Returns
            -------
            e : float
            ...
            """

            e = (Fk - 1.) * 9 / 2.

            return e
        Wavelength = Wavelength * 1e-3
        # Calculate the refractive index of the atmosphere
        # ns = 1.000285745 * 1e-8
        ns = 28572.4 * 1e-8
        N0 = 2.5477 * 1e25#* 1e19 * 1e9# in cm-3
        P0 = hpa_to_pa(1013.25) # in hPa
        T0 = celsius_to_kelvin(15) # in degree celcius
        # print(T0,P0)
        epsilon_N2 = epsilon_N2_v2(Fk)
        # Calculate the molecular backscatter coefficient
        if mode =='parallel': 
            beta_molecular = NumberDensity * ((9*np.pi**2)/(Wavelength**4 * N0**2)) * ((ns**2 -1)**2/(ns**2 + 2)**2) * ((45 + 4*epsilon_N2)/45)
        elif mode == 'perpendicular': 
            beta_molecular = NumberDensity * ((9*np.pi**2)/(Wavelength**4 * N0**2)) * ((ns**2 -1)**2/(ns**2 + 2)**2) * ((3*epsilon_N2)/45)
        else:
            raise ValueError("Mode must be either 'parallel' or 'perpendicular'")

        return beta_molecular


def calc_linregress(df_products, rcsName='rcs_387', molScaName='mol_sca_387', calRanges=[2000, 4000]):
    from scipy.stats import linregress
    df_norm = df_products.copy()
    df_norm = df_norm[(df_norm['altitude'] >= calRanges[0]) & (df_norm['altitude'] <= calRanges[1])]
    vRes = 10
    # Example data
    x = smooth_data(df_norm[rcsName], 21)[::vRes]
    y = df_norm[molScaName][::vRes]

    # Perform linear regression
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    print('slope', slope, 'intercept', intercept, 'r_value', r_value, 'p_value', p_value, 'std_err', std_err)
    # Calculate coefficient of determination (R²)
    r_squared = r_value ** 2

    # Display results
    print(slope, std_err, r_squared)
    return slope, intercept

def calc_linregress_v2(rcsArray, molScaArray, altiArray, calRanges=[2000, 4000]):
    """
    Perform linear regression on rcs based on calculated mol_sca.
    used array of rcs and mol_sca directly instead of one dataframe
    Parameters:
    rcsName (array): Column name for the independent variable (default is 'rcs_387').
    molScaName (array): Column name for the dependent variable (default is 'mol_sca_387').
    calRanges (list): List containing the altitude range [min, max] to filter the DataFrame (default is [2000, 4000]).
    Returns:
    tuple: A tuple containing the slope and intercept of the linear regression line.
    Notes:
    - The function filters the DataFrame based on the specified altitude range.
    - It performs linear regression on the smoothed data of the specified columns.
    - The results, including slope, intercept, R-value, p-value, and standard error, are printed.
    - The coefficient of determination (R²) is also calculated and printed.
    """

    from scipy.stats import linregress
    df_products = pd.DataFrame({'rcs': rcsArray, 'mol_sca': molScaArray, 'altitude': altiArray})
    df_norm = df_products.copy()
    df_norm = df_norm[(df_norm['altitude'] >= calRanges[0]) & (df_norm['altitude'] <= calRanges[1])]
    vRes = 10
    # Example data
    x = smooth_data(df_norm['rcs'], 21)[::vRes]
    y = df_norm['mol_sca'][::vRes]

    # Perform linear regression
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    print('slope', slope, 'intercept', intercept, 'r_value', r_value, 'p_value', p_value, 'std_err', std_err)
    # Calculate coefficient of determination (R²)
    r_squared = r_value ** 2

    # Display results
    print(slope, std_err, r_squared)
    return slope, intercept

# pred_y = slope * df_norm['rcs_387'] + intercept
# plt.plot(df_norm['altitude'], pred_y, 'r--', label=f'cal. rcs. 387')
# plt.plot(df_norm['altitude'], df_norm['mol_sca_387'], 'b--', label=f'mol. sca. coeff. 387')
# plt.legend(title=f'Slope={slope}±{std_err}\nIntercept={intercept}')

def _direct_fitting_coeff(array1, array2):
    """Calculate the direct fitting coefficient between two arrays.

    Args:
        array1 (np.ndarray): The first array (e.g., reference).
        array2 (np.ndarray): The second array (e.g., target).

    Returns:
        float: The direct fitting coefficient.
    """
    coef = np.mean(array1) / np.mean(array2)
    return coef


def _mask_filter_outliners(array, minVal, maxVal, fillVal= np.nan):
    """    Function:
        1. Mask outliers in the array based on min and max values
    Params:
        array (np.array): input array to be masked
        minVal (float): minimum value for masking
        maxVal (float): maximum value for masking
        fillVal (float, optional): value to fill the masked outliers, default is np.nan
    Returns:
        np.array: masked array with outliers replaced by fillVal
    """
    mask = np.where((array < minVal) | (array > maxVal), fillVal, array)
    return mask

def mask_outliners(data, threshold=3):
    """
    Mask outliers in a data array that are `threshold` standard deviations from the mean.
    
    Parameters:
        data (numpy array): The data to process.
        threshold (int or float): The number of standard deviations used to define an outlier.
        
    Returns:
        masked_data (numpy array): The data with outliers replaced by np.nan.
    """
    mean = np.mean(data[:1000]) # use the first 1000 data points for a more accurate mean and standard deviation calculation
    max = np.nanmax(data[:1000]) # use the first 1000 data points for a more accurate mean and standard deviation calculation
    std = np.std(data[:1000])
    
    # Create a boolean mask for values within `threshold` standard deviations
    mask = np.abs(data - mean) < threshold * std
    # mask = np.abs(data - mean) < threshold * std
    
    # Copy the data to avoid changing the original array
    masked_data = np.copy(data)
    
    # Apply the mask
    masked_data[~mask] = np.nan
    
    return masked_data

def remove_outliners_interpolate(data_series, threshold=0.5):
    # Apply outlier detection using Isolation Forest algorithm
    data_series = pd.Series(data_series)
    outlier_detector = IForest(contamination=threshold)
    outlier_detector.fit(data_series.values.reshape(-1, 1))

    # Predict outlier labels for the data
    outlier_labels = outlier_detector.predict(data_series.values.reshape(-1, 1))

    # Create a boolean mask for outliers
    outlier_mask = outlier_labels == 1

    # Remove outliers from the data series
    cleaned_series = data_series.copy()
    cleaned_series[outlier_mask] = pd.NA

    # Interpolate the missing values
    cleaned_series = cleaned_series.interpolate()

    return cleaned_series

def remove_outliners_v_1(dataframe, fraction=0.15):
        """
        Function:
            1. Perform a simple detection of outliers (artifacts of the data / random spikes) which are based on the differences of data points and defined threshold.
            2. Remove the outliers and fill the data points with the same value as the previous data point.
            3. (optional) plot both the original and cleaned data.
            4. (optional) save the plots.
        Params:
            dataframe (df) = that contains the profiles (signal strength) of one channel with uarray.
            fraction (float) = the fraction of max value of profiles (including the outliers) to be used as threshold.
            plot (bool) = False.
            psave (bool) = False.
        Return:
            (modified) dataframe removed of outliers with uarray.
        """
        # dataframe = dataframe[dataframe['altitude'] <= 14000]
        labels = [label for label in dataframe.columns if '_ph' in label or '_an' in label]
        n = 0
        for label in labels:
            channel = dataframe[label]

            # Extract nominal values and standard deviations from the uarray
            nominal_values = unp.nominal_values(channel)
            std_devs = unp.std_devs(channel)
            threshold = nominal_values.max() * fraction

            for i in range(10, len(channel) - 1):
                # diff_5 = (channel[i - 5:i].diff()).mean()
                diff = abs(channel[i] - channel[i + 1])
                if diff >= threshold:
                    # Replace outlier with the value of the previous data point
                    nominal_values[i + 1] = nominal_values[i]

            # Reconstruct the uarray with cleaned nominal values and original standard deviations
            channel_cleaned = unp.uarray(nominal_values, std_devs)
            dataframe[label] = channel_cleaned  # Update dataframe

        return dataframe  # cleaned_series

def remove_outliners_GPU_v_1(dataframe, fraction=0.15):
    """
    Function:
        1. Perform a simple detection of outliers (artifacts of the data / random spikes) which are based on the differences of data points and defined threshold.
        2. Remove the outliers and fill the data points with the same value as the previous data point.
        3. using CUDA
    Params:
        dataframe (df) = that contains the profiles (signal strength) of one channel with uarray.
        fraction (float) = the fraction of max value of profiles (including the outliers) to be used as threshold.
    Return:
        (modified) dataframe removed of outliers with uarray.
    """
    labels = [label for label in dataframe.columns if '_ph' in label or '_an' in label]

    for label in labels:
        channel = dataframe[label]

        # Convert uarray to NumPy arrays
        nominal_values = unp.nominal_values(channel)
        std_devs = unp.std_devs(channel)

        # Convert to cupy arrays for GPU acceleration
        nominal_values_cp = cp.array(nominal_values)
        std_devs_cp = cp.array(std_devs)
        threshold = nominal_values_cp.max() * fraction

        for i in range(10, len(channel) - 1):
            diff = cp.abs(nominal_values_cp[i] - nominal_values_cp[i + 1])
            if diff >= threshold:
                # Replace outlier with the value of the previous data point
                nominal_values_cp[i + 1] = nominal_values_cp[i]

        # Convert back to NumPy arrays
        nominal_values_cleaned = cp.asnumpy(nominal_values_cp)
        std_devs_cleaned = cp.asnumpy(std_devs_cp)

        # Reconstruct the uarray with cleaned nominal values and original standard deviations
        channel_cleaned = unp.uarray(nominal_values_cleaned, std_devs_cleaned)
        dataframe[label] = channel_cleaned  # Update dataframe

    return dataframe  # cleaned DataFrame

# @jit(nopython=True)
def replace_outliners(nominal_values, threshold):
    for i in range(10, len(nominal_values) - 1):
        diff = np.abs(nominal_values[i] - nominal_values[i + 1])
        if diff >= threshold:
            nominal_values[i + 1] = nominal_values[i]
    return nominal_values

def remove_outliers_GPU_v_2(dataframe, fraction=0.15):
    """

    Function:
        1. Perform a simple detection of outliers (artifacts of the data / random spikes) which are based on the differences of data points and defined threshold.
        2. Remove the outliers and fill the data points with the same value as the previous data point.
        3. using CUDA --> numba
    Params:
        dataframe (df) = that contains the profiles (signal strength) of one channel with uarray.
        fraction (float) = the fraction of max value of profiles (including the outliers) to be used as threshold.
    Return:
        (modified) dataframe removed of outliers with uarray.

    """
    labels = [label for label in dataframe.columns if '_ph' in label or '_an' in label]
    sig_out = dataframe.copy()
    for label in labels:
        channel_data = dataframe[label]

        # nominal_values = unp.nominal_values(channel)
        # std_devs = unp.std_devs(channel)

        threshold = np.amax(channel_data) * fraction

        channel_data_cleaned = replace_outliners(channel_data, threshold)

        # Reconstruct the uarray with cleaned nominal values and original standard deviations
        # channel_cleaned = unp.uarray(nominal_values_cleaned, std_devs)
        sig_out[label] = channel_data_cleaned  # Update dataframe

    return sig_out  # cleaned DataFrame

def generate_polynomial_array(start=1, end=10, total_points=1000, transition_point=10, n=2, a=1):
    """
    This function generates a profile array that consists of a polynomial part.

    Parameters:
    start (int, optional): The starting value of the array. Default is 1.
    end (int, optional): The ending value of the array. Default is 10.
    total_points (int, optional): The total number of points in the array. Default is 1000.
    x0 (int, optional): The transition point from flat to rise. Default is 10.
    n (int, optional): The power factor, higher for sharper increase. Default is 2.
    a (float, optional): The scale factor (adjustment may be needed after seeing output). Default is 1.

    Returns:
    x_values (numpy.ndarray): The X values array.
    y_values (numpy.ndarray): The Y values array that represents the polynomial function.

    The function first generates an array of X values using numpy's linspace function.
    Then, it defines a polynomial function using the provided parameters.
    The scale of the polynomial function is adjusted to fit the end value approximately.
    Finally, the function returns the X and Y values arrays.
    """
    # X values
    x_values = np.linspace(start, total_points - 1, total_points)

    # Polynomial function
    y_values = start + a * (np.maximum(x_values - transition_point, 0))**n

    # Adjusting the scale to fit the end value approximately
    y_values = start + (y_values * (end - start) / (max(y_values) - start))

    return x_values, y_values


def normalize_depol(norm_val, depol_array, depol_norm_region):
    ""
    depol_mean = np.array(depol_norm_region).mean()
    normalizer = norm_val/depol_mean
    # print(normalizer, depol_mean)
    update_depo = depol_array * normalizer
    return update_depo

def normalize_depol_v2(norm_val, depol_array, depol_norm_region, method='multiplication'):
    """Normalize a depolarization array using finite scalar reference values.

    ``norm_val`` is the target scalar VDR (for example, the molecular VDR
    averaged over the same altitude interval as ``depol_norm_region``).
    ``depol_norm_region`` is the finite, non-zero scalar mean measured in that
    interval.  Passing an altitude-dependent target is rejected because it
    would reshape the vertical profile rather than apply one normalization.
    """
    norm_array = np.asarray(norm_val)
    region_array = np.asarray(depol_norm_region)
    if norm_array.size != 1 or region_array.size != 1:
        raise ValueError("norm_val and depol_norm_region must both be scalar values.")
    norm_scalar = float(norm_array.reshape(-1)[0])
    depol_mean = float(region_array.reshape(-1)[0])
    if not np.isfinite(norm_scalar):
        raise ValueError("norm_val must be finite.")
    if not np.isfinite(depol_mean) or np.isclose(depol_mean, 0.0):
        raise ValueError("The measured depolarization normalization mean must be finite and non-zero.")

    if method == 'multiplication':
        normalizer = norm_scalar/depol_mean
        update_depo = depol_array * normalizer
    elif method == 'addition':
        normalizer = norm_scalar - depol_mean
        update_depo = depol_array + normalizer
    else:
        raise ValueError("method must be either 'multiplication' or 'addition'.")
    if hasattr(update_depo, 'attrs'):
        update_depo.attrs.update({
            'normalization_method': method,
            'normalization_target': norm_scalar,
            'normalization_measured_mean': depol_mean,
            'normalization_adjustment': normalizer,
        })
    return update_depo
    

def savitzky_golay(y, window_size, order, deriv=0, rate=1):
    """
    Smooths the given data using a Savitzky-Golay filter.

    Parameters:
    y (array-like): The input data to be smoothed.
    window_size (int): The size of the window used for the smoothing.
    order (int): The order of the polynomial used for the smoothing.
    deriv (int): The order of the derivative to be computed. Default is 0.
    rate (float): The rate of the smoothing. Default is 1.

    Returns:
    smoothed_data (array-like): The smoothed data after applying the Savitzky-Golay filter.

    Raises:
    ValueError: If window_size and order are not of type int.
    TypeError: If window_size is not a positive odd number, if window_size is too small for the polynomials order, or if window_size is less than 1.

    Note:
    The function first precomputes the coefficients for the Savitzky-Golay filter. It then pads the input data at the extremes with values taken from the data itself. Finally, it applies the convolution to the data using the precomputed coefficients and the specified window size.
    """
    from math import factorial
    try:
        window_size = np.abs(int(window_size))
        order = np.abs(int(order))
    except ValueError:
        raise ValueError("window_size and order have to be of type int")
    if window_size % 2 != 1 or window_size < 1:
        window_size =+ 1
        # raise TypeError("window_size size must be a positive odd number")
    if window_size < order + 2:
        raise TypeError("window_size is too small for the polynomials order")

    order_range = range(order+1)
    half_window = int((window_size-1)/2)

    # Precompute coefficients:
    b = np.mat([[k**i for i in order_range] for k in range(-half_window, half_window+1)])
    m = np.linalg.pinv(b).A[deriv] * rate**deriv * factorial (deriv)

    # Pad the signal at the extremes with
    # values taken from the signal itself:
    firstvals = y[0] - np.abs(y[1:half_window+1][::-1] - y[0])
    lastvals = y[-1] + np.abs(y[-half_window-1:-1][::-1] - y[-1])
    y = np.concatenate((firstvals, y, lastvals))

    return np.convolve (m[::-1], y, mode='valid')

from emoral_processing._smoothing import dynamic_MA
import collections
from collections import OrderedDict
def get_layers(dataset, varName='backscatter_1064', min_height=300, window_size=211, order=3):
        """
        Find particle layers based on the B1064 channel.
        
        Keywork arguments:
        min_height  -- the minimum height a layer should have in order
                       to be considered
        window_size -- the size of the window used to compute the second
                       derivative for the B1064 channel
        order       -- polynomial order with which to approximate
                       the B1064 signal during computations.
        """
        altitudes = dataset.altitude.values
            
        # Determine the spatial resolution of this measurement
        # and compute the window size in number of bins.
        alt_resolution=altitudes[1]-altitudes[0]
        bin_window_size=int(window_size/alt_resolution)
        if bin_window_size % 2 == 0:
            bin_window_size += 1
            
        # Use Savitzky-Golay two times to smooth out the signal
        # and compute the first and second derivatives.
        y_data = dynamic_MA(dataset.lidar_signal.sel(channel=varName).values)
        d_b1064 = savitzky_golay(y=y_data, window_size=bin_window_size, order=order, deriv=1)
        d2_b1064 = savitzky_golay(y=d_b1064, window_size=bin_window_size, order=order, deriv=1)
        
        del d_b1064
        
        x=altitudes
        y=d2_b1064
        
        layers = []
        layer_start = x[0]
        last_sign = 0
        layer_edges = collections.OrderedDict() # [altitude, 0/1] - 0=bottom, 1=top
    
        # We'll look for sign changes in the second derivative
        # data series, so determine the sign of the first value.
        if y[0] < 0:
            last_sign = -1
        else:
            last_sign = 1
        
        # Find all the layer edges and store if they're
        # bottoms or tops.
        for alt, val in zip(x[1:], y[1:]):
            if last_sign == -1:
                if val>=0:
                    # Positive first derivative -> top
                    layer_edges[alt] = 1
                    last_sign = 1
                elif val<0:
                    last_sign = -1
            if last_sign == 1:
                if val<=0:
                    # Negative first derivative -> bottom
                    layer_edges[alt] = 0
                    last_sign = -1
           
        if len(layer_edges) < 1:
            # We couldn't find any layer edges so there
            # are no layers.
            return []
            
        alt, top = layer_edges.popitem(last=False)
        
        layer_start=0

        if top == 1:
            # We've found the top of the PBL.
            # print "Found PBL layer topping out at %fm" % alt
            layers.append((x[0], alt))
        else:
            layer_start=alt
            
        # Look for pairs of bottoms and tops in the
        # layer edges list. Ignore multiple edges of the
        # same type.
        for alt, top in layer_edges.items():
            if top == 0 and layer_start == 0:
                layer_start = alt
            elif top == 1 and layer_start != 0:
                if alt - layer_start >= min_height:
                    layers.append((layer_start, alt))
                    layer_start = 0
        
        return layers

def get_layers_fromAvg(y_avg, min_height=300, window_size=211, order=3):
        """
        Find particle layers based on the B1064 channel from avg over timeseries dataset.
        y_avg : must be dataset containing altitudes inside
        
        Keywork arguments:
        min_height  -- the minimum height a layer should have in order
                       to be considered
        window_size -- the size of the window used to compute the second
                       derivative for the B1064 channel
        order       -- polynomial order with which to approximate
                       the B1064 signal during computations.
        """
        altitudes = y_avg.altitude.values
            
        # Determine the spatial resolution of this measurement
        # and compute the window size in number of bins.
        alt_resolution=altitudes[1]-altitudes[0]
        bin_window_size=int(window_size/alt_resolution)
        if bin_window_size % 2 == 0:
            bin_window_size += 1
            
        # Use Savitzky-Golay two times to smooth out the signal
        # and compute the first and second derivatives.
        y_data = dynamic_MA(y_avg.values)
        d_b1064 = savitzky_golay(y=y_data, window_size=bin_window_size, order=order, deriv=1)
        d2_b1064 = savitzky_golay(y=d_b1064, window_size=bin_window_size, order=order, deriv=1)
        
        del d_b1064
        
        x=altitudes
        y=d2_b1064
        
        layers = []
        layer_start = x[0]
        last_sign = 0
        layer_edges = collections.OrderedDict() # [altitude, 0/1] - 0=bottom, 1=top
    
        # We'll look for sign changes in the second derivative
        # data series, so determine the sign of the first value.
        if y[0] < 0:
            last_sign = -1
        else:
            last_sign = 1
        
        # Find all the layer edges and store if they're
        # bottoms or tops.
        for alt, val in zip(x[1:], y[1:]):
            if last_sign == -1:
                if val>=0:
                    # Positive first derivative -> top
                    layer_edges[alt] = 1
                    last_sign = 1
                elif val<0:
                    last_sign = -1
            if last_sign == 1:
                if val<=0:
                    # Negative first derivative -> bottom
                    layer_edges[alt] = 0
                    last_sign = -1
           
        if len(layer_edges) < 1:
            # We couldn't find any layer edges so there
            # are no layers.
            return []
            
        alt, top = layer_edges.popitem(last=False)
        
        layer_start=0

        if top == 1:
            # We've found the top of the PBL.
            # print "Found PBL layer topping out at %fm" % alt
            layers.append((x[0], alt))
        else:
            layer_start=alt
            
        # Look for pairs of bottoms and tops in the
        # layer edges list. Ignore multiple edges of the
        # same type.
        for alt, top in layer_edges.items():
            if top == 0 and layer_start == 0:
                layer_start = alt
            elif top == 1 and layer_start != 0:
                if alt - layer_start >= min_height:
                    layers.append((layer_start, alt))
                    layer_start = 0
        
        return layers
def get_layers_fromAvg_v2(y_avg, altitudes, min_height=300, window_size=211, order=3, pplot=False):
    """
    Find particle layers based on the B1064 channel from avg over timeseries dataset.
    y_avg : must be dataset containing altitudes inside
    
    Keywork arguments:
    min_height  -- the minimum height a layer should have in order
                    to be considered
    window_size -- the size of the window used to compute the second
                    derivative for the B1064 channel
    order       -- polynomial order with which to approximate
                    the B1064 signal during computations.
    """
    # altitudes = y_avg.altitude.values
        
    # Determine the spatial resolution of this measurement
    # and compute the window size in number of bins.
    alt_resolution=altitudes[1]-altitudes[0]
    bin_window_size=int(window_size/alt_resolution)
    if bin_window_size % 2 == 0:
        bin_window_size += 1
        
    # Use Savitzky-Golay two times to smooth out the signal
    # and compute the first and second derivatives.
    try: y_data = dynamic_MA(y_avg.values)
    except: y_data = y_avg
    if pplot:
        plt.figure(figsize=(6,2))
        plt.plot(altitudes,y_data,  label='y_data')
        plt.xlim(altitudes[0], altitudes[-1])
        plt.legend()
        plt.show()
    d_b1064 = savitzky_golay(y=y_data, window_size=bin_window_size, order=order, deriv=1)
    d2_b1064 = savitzky_golay(y=d_b1064, window_size=bin_window_size, order=order, deriv=1)
    
    del d_b1064
    
    x=altitudes
    y=d2_b1064
    
    layers = []
    layer_start = x[0]
    last_sign = 0
    layer_edges = collections.OrderedDict() # [altitude, 0/1] - 0=bottom, 1=top

    # We'll look for sign changes in the second derivative
    # data series, so determine the sign of the first value.
    if y[0] < 0:
        last_sign = -1
    else:
        last_sign = 1
    
    # Find all the layer edges and store if they're
    # bottoms or tops.
    for alt, val in zip(x[1:], y[1:]):
        if last_sign == -1:
            if val>=0:
                # Positive first derivative -> top
                layer_edges[alt] = 1
                last_sign = 1
            elif val<0:
                last_sign = -1
        if last_sign == 1:
            if val<=0:
                # Negative first derivative -> bottom
                layer_edges[alt] = 0
                last_sign = -1
        
    if len(layer_edges) < 1:
        # We couldn't find any layer edges so there
        # are no layers.
        return []
        
    alt, top = layer_edges.popitem(last=False)
    
    layer_start=0

    if top == 1:
        # We've found the top of the PBL.
        # print "Found PBL layer topping out at %fm" % alt
        layers.append((x[0], alt))
    else:
        layer_start=alt
        
    # Look for pairs of bottoms and tops in the
    # layer edges list. Ignore multiple edges of the
    # same type.
    for alt, top in layer_edges.items():
        if top == 0 and layer_start == 0:
            layer_start = alt
        elif top == 1 and layer_start != 0:
            if alt - layer_start >= min_height:
                layers.append((layer_start, alt))
                layer_start = 0
    
    return layers

# get unit
def get_unit(data: xr.Dataset, var_name:str):
    var = data.variables[var_name]
    unit = var.attrs['units']
    return unit

def get_volDepolarization(elda_paths, interpolateData=False):
    elda_355 = [path for path in elda_paths if 'rzc_007_0355_' in path][0]#0355_0001405_' in path][0]
    elda_532 = [path for path in elda_paths if 'rzc_007_0532_' in path][0]#0532_0001406_' in path][0]
    # read nc files
    elda_355_data = xr.open_dataset(f"{elda_355}")
    elda_532_data = xr.open_dataset(f"{elda_532 }")
    unit_  = get_unit(elda_355_data, 'volumedepolarization')

    # D355 = get_elda_product('particledepolarization',elda_355_data)
    D532, D532_std, alti_532 = get_elda_product('volumedepolarization',elda_532_data)
    # interpolation to common altitude 
    if interpolateData:
        D532 = calcInterp.interpolate(alti_532,global_altitude,D532)
        D532_std = calcInterp.interpolate(alti_532,global_altitude,D532_std)

    D355, D355_std, alti_355 = get_elda_product('volumedepolarization',elda_355_data)
    # interpolation to common altitude 
    if interpolateData:
        D355 = calcInterp.interpolate(alti_355,global_altitude,D355)
        D355_std = calcInterp.interpolate(alti_355,global_altitude,D355_std)
    return D355, D355_std, alti_355, D532, D532_std, alti_532, unit_

def get_beta_products(elda_paths,interpolateData=False, global_altitude=None):

    elda_355 = [path for path in elda_paths if 'rzc_002_0355_0001416_' in path][0]
    elda_532 = [path for path in elda_paths if 'rzc_002_0532_0001415_' in path][0]
    elda_1064= [path for path in elda_paths if 'rzc_000_1064_0001411_' in path][0]
    # read nc files
    elda_355_data = xr.open_dataset(f"{elda_355}")
    elda_532_data = xr.open_dataset(f"{elda_532 }")
    elda_1064_data= xr.open_dataset(f"{elda_1064}")
    
    unit_beta = get_unit(elda_355_data, 'backscatter')

    B355, B355_std, alti_355 = get_elda_product('backscatter', elda_355_data)
    B532, B532_std, alti_532 = get_elda_product('backscatter', elda_532_data)
    B1064, B1064_std, alti_1064 = get_elda_product('backscatter', elda_1064_data)
    if interpolateData:
        # Interpolate B355_std using the same interpolation function
        B355     = calcInterp.interpolate(alti_355, global_altitude, B355)
        B355_std = calcInterp.interpolate(alti_355, global_altitude, B355_std)    

        # Similarly, interpolate B532_std and B1064_std using the same interpolation function
        B532      = calcInterp.interpolate(alti_532, global_altitude, B532)
        B532_std  = calcInterp.interpolate(alti_532, global_altitude, B532_std)

        B1064     = calcInterp.interpolate(alti_1064, global_altitude, B1064)
        B1064_std = calcInterp.interpolate(alti_1064, global_altitude, B1064_std)
    
    return B355, B355_std, alti_355, B532, B532_std, alti_532, B1064, B1064_std, alti_1064, unit_beta


def get_alpha_products(elda_paths, interpolateData=False, global_altitude=None):

    ext_355 = [path for path in elda_paths if 'rzc_002_0355_0001416_' in path][0]
    ext_532 = [path for path in elda_paths if 'rzc_002_0532_0001415_' in path][0]

    # read nc files
    ext_355_data = xr.open_dataset(ext_355)
    ext_532_data = xr.open_dataset(ext_532)

    unit_ = get_unit(ext_355_data, 'extinction')

    # D355 = get_elda_product('particledepolarization',elda_355_data)
    A532, A532_std, alti_532 = get_elda_product('extinction',ext_532_data)
    # interpolation to common altitude 
    if interpolateData:
        A532 = calcInterp.interpolate(alti_532,global_altitude,A532)
        A532_std = calcInterp.interpolate(alti_532,global_altitude,A532_std)

    A355, A355_std, alti_355 = get_elda_product('extinction',ext_355_data)
    # interpolation to common altitude 
    if interpolateData:
        A355 = calcInterp.interpolate(alti_355,global_altitude,A355)
        A355_std = calcInterp.interpolate(alti_355,global_altitude,A355_std)
    
    return A355, A355_std, alti_355, A532, A532_std, alti_532, unit_

# 
def get_alpha_products_v2(elda_paths, interpolateData=False, global_altitude=None):
    """
    version 2: exclude wavelength there no data available
    """

    try: 
        ext_355 = [path for path in elda_paths if 'rzc_002_0355' in path][0]
        print(f"Found 355 nm data: {ext_355}")
    except Exception as e:
        print(f"Error finding 355 nm data: {e}")
        ext_355 = None
    try: 
        ext_532 = [path for path in elda_paths if 'rzc_002_0532' in path][0]
        print(f"Found 532 nm data: {ext_532}")
    except Exception as e:
        print(f"Error finding 532 nm data: {e}")
        ext_532 = None

    # read nc files
    if ext_355 is not None:        
        ext_355_data = xr.open_dataset(ext_355)
        print(f"Loaded 355 nm data from: {ext_355}")
    else:        ext_355_data = None
    if ext_532 is not None:        ext_532_data = xr.open_dataset(ext_532)
    else:        ext_532_data = None

    try: unit_ = get_unit(ext_355_data, 'extinction')
    except:
        try: unit_ = get_unit(ext_532_data, 'extinction')
        except Exception as e:
            print(f"Error getting unit for 355 nm data: {e}")
            unit_ = 'unknown'

    # D355 = get_elda_product('particledepolarization',elda_355_data)
    if ext_532_data is not None: 
        A532, A532_std, alti_532 = get_elda_product('extinction',ext_532_data)
        if interpolateData:
            A532 = calcInterp.interpolate(alti_532,global_altitude,A532)
            A532_std = calcInterp.interpolate(alti_532,global_altitude,A532_std)
    else:        A532, A532_std, alti_532 = None, None, None
    # interpolation to common altitude 


    if ext_355_data is not None: 
        A355, A355_std, alti_355 = get_elda_product('extinction',ext_355_data)
        print("Retrieved extinction data for 355 nm.")
        # interpolation to common altitude 
        if interpolateData:
            print('interpolating data')
            A355 = calcInterp.interpolate(alti_355,global_altitude,A355)
            A355_std = calcInterp.interpolate(alti_355,global_altitude,A355_std)
    else:        A355, A355_std, alti_355 = None, None, None
    
    return A355, A355_std, alti_355, A532, A532_std, alti_532, unit_

def get_channel_data(data_prepro, channel_name='0355_p_an', rcs=False, avg=False, std=False):
    """
    Retrieve data for a specific channel from the preprocessed data.
    Parameters:
    data_prepro (xarray.Dataset): The preprocessed data containing lidar signals and channel information.
    channel_name (str, optional): The name of the channel to retrieve data for. Default is '0355_p_an'.
    avg (bool, optional): If True, return the mean of the channel data over the 'time' dimension. Default is False.
    std (bool, optional): If True, return both the mean and standard deviation of the channel data over the 'time' dimension. Default is False.
    Returns:
    xarray.DataArray or tuple: 
        - If avg is True, returns the mean of the channel data as an xarray.DataArray.
        - If std is True, returns a tuple containing the mean and standard deviation of the channel data as xarray.DataArrays.
        - Otherwise, returns the channel data as an xarray.DataArray.
    """
    channel_value = int(data_prepro.channel.where(data_prepro.channel_str == channel_name, drop=True).values[0])
    if rcs==False:
        if avg: 
            channel_data  = data_prepro.lidar_signal.sel(channel=channel_value).mean(dim='time')
            return channel_data
        if std: 
            channel_data  = data_prepro.lidar_signal.sel(channel=channel_value).mean(dim='time')
            channel_data_std = data_prepro.lidar_signal.sel(channel=channel_value).std(dim='time')
            return channel_data, channel_data_std
        else: 
            channel_data  = data_prepro.lidar_signal.sel(channel=channel_value)
            return channel_data
    elif rcs:
        if avg: 
            channel_data  = data_prepro.range_corrected_signal.sel(channel=channel_value).mean(dim='time')
            return channel_data
        if std: 
            channel_data  = data_prepro.range_corrected_signal.sel(channel=channel_value).mean(dim='time')
            channel_data_std = data_prepro.range_corrected_signal.sel(channel=channel_value).std(dim='time')
            return channel_data, channel_data_std
        else: 
            channel_data  = data_prepro.range_corrected_signal.sel(channel=channel_value)
            return channel_data


def get_meta_rawPaths_dates(rawFiles, fileType='nrm'):
    """
    Extracts and processes metadata from raw file paths and returns a DataFrame with datetime indices.
    Parameters:
    rawFiles (list or str): A list of file paths or a single directory path containing the raw files.
    fileType (str): The type of files to filter for. Default is 'nrm'.
    Returns:
    pd.DataFrame: A DataFrame with datetime indices and corresponding raw file paths.
    The function performs the following steps:
    1. If rawFiles is not a list or numpy array, it calls get_file_paths to get the list of file paths.
    2. Iterates through the list of file paths and filters out files that do not match the specified fileType or contain 'temp'.
    3. Extracts date and time information from the file path and constructs a datetime object.
    4. Appends the datetime object and file path to lists.
    5. Creates a DataFrame from the lists and sets the datetime objects as the index.
    6. Prints the total number of files, the start of measurement, and the end of measurement.
    Note:
    - The function assumes that the date is located in the fourth-to-last position of the file path when split by '\\'.
    - The time information is extracted from the file name, assuming a specific format.
    Example:
    >>> df = get_meta_rawPaths_dates(['path\\to\\file\\20230101\\subdir\\file.nrm.123456'])
    total files raw: 1
    start of measurement:  2023-01-01 12:34:56
    end of measurement:    2023-01-01 12:34:56
    """
    if not isinstance(rawFiles, (list, np.ndarray)):
        rawFiles = get_file_paths(rawFiles)
    datetimestring, filePath = [], []
    print(rawFiles[0])
    for file in rawFiles:
        if fileType not in file: continue
        if 'temp' in file: continue
        try:
            if fileType == 'pcb' or fileType == 'pcl': dates = file.split('\\')[-5]
            else: dates = file.split('\\')[-4]
            timeString = file.split('\\')[-1].split('.')
            hh, mm, ss = timeString[0][-2:], timeString[1][0:2], timeString[1][2:4]
            datetime_str = f'{dates[0:4]}-{dates[4:6]}-{dates[6:8]} {hh}:{mm}:{ss}'
            datetime_obj = pd.to_datetime(datetime_str, format='%Y-%m-%d %H:%M:%S')
            datetimestring.append(datetime_obj)
            filePath.append(file)
        except Exception as e:
            print(f'error: {e}')
            print(f'file: {file}')
            continue

    # Append to DataFrame
    df = pd.DataFrame({'datetime': datetimestring, 'rawFile': filePath})
    df.set_index('datetime', inplace=True)

    print(f'total files raw: {len(df)}')
    print(f'start of measurement: \t{df.index[0]}')
    print(f'end of measurement: \t{df.index[-1]}')
    return df


### pcl
def get_test_folder(raw_dir, test_type='drk', subfolder_lvl=1):
    """
    Returns the path to the test folder for PCL files.
    parameters:
    
    
    Returns:
        str: The path to the test folder.
    """


    cal_file  = test_type
    cal_paths = set(['\\'.join(path.split('\\')[:-subfolder_lvl]) for path in get_file_paths(raw_dir) if cal_file in path])
    cal_paths = sorted(cal_paths)
    cal_paths = [path for path in cal_paths if cal_file in path]
    return cal_paths


def update_config_file(template_file_path, new_details, new_file_path):
    # Read the content of the template file
    with open(template_file_path, 'r') as file:
        content = file.readlines()

    # Update the parameters in the content
    for key, value in new_details.items():
        for i, line in enumerate(content):
            if key in line:
                if 'Call sign' in key: 
                    print(key)
                    content[i] = f" '{key}': '{value}',\n"
                else: content[i] = f" '{key}': {value},\n"
                break

    # Save the updated content to a new file
    with open(new_file_path, 'w') as new_file:
        new_file.writelines(content)




def dedup_dim(ds: xr.Dataset, dim: str, how: str = "first") -> xr.Dataset:
    """
    Remove duplicate coordinate values along `dim`.
    how: 'first' | 'last' | 'mean'
      - 'first'/'last' keeps first/last occurrence.
      - 'mean' averages numeric vars within duplicate groups; non-numeric
        vars are taken from the first occurrence.
    """
    if dim not in ds.dims:
        return ds

    idx = pd.Index(ds[dim].values)

    if how in ("first", "last"):
        keep_mask = ~idx.duplicated(keep=how)
        return ds.isel({dim: np.nonzero(keep_mask)[0]})

    if how == "mean":
        # numeric vars (aggregate)
        num_vars = [v for v in ds.data_vars if np.issubdtype(ds[v].dtype, np.number)]
        # keep non-numeric from first occurrence
        keep_mask = ~idx.duplicated(keep="first")
        ds_other = ds.drop_vars(num_vars, errors="ignore").isel({dim: np.nonzero(keep_mask)[0]})

        if num_vars:
            ds_num = ds[num_vars].groupby(ds[dim]).mean(dim=dim, skipna=True)
            # merge back (override conflicts with numeric results)
            return xr.merge([ds_other, ds_num], compat="override")
        else:
            return ds_other

    raise ValueError("how must be 'first', 'last', or 'mean'")

def _ensure_wavelength_dim(ds: xr.Dataset, wl: int) -> xr.Dataset:
    """Ensure DS has a 1-length 'wavelength' dim with the given value."""
    if "wavelength" in ds.dims:
        # Force the coord value to the provided wl
        ds = ds.isel(wavelength=0) if ds.sizes.get("wavelength", 1) != 1 else ds
        return ds.assign_coords(wavelength=("wavelength", np.array([wl], dtype=int)))
    else:
        return ds.expand_dims({"wavelength": 1}).assign_coords(
            wavelength=("wavelength", np.array([wl], dtype=int))
        )

def _prep_one(ds: xr.Dataset, wl: int) -> xr.Dataset:
    # sort (if present)
    for d in ("time", "altitude"):
        if d in ds.dims:
            ds = ds.sortby(d)
            ds = dedup_dim(ds, d, how="mean")
    # ensure wavelength dim/coord
    ds = _ensure_wavelength_dim(ds, wl)
    return ds

def _combine_dss_v2(
    optical_data_355: xr.Dataset,
    optical_data_532: xr.Dataset,
    optical_data_1064: xr.Dataset | None = None,
) -> xr.Dataset:
    """
    Combine 2–3 xarray Datasets along 'wavelength' (355, 532, [1064]) with safe coord alignment.
    - Keeps only overlapping {time, altitude}.
    - Avoids duplicating non-wavelength ancillary variables by taking them from the first DS.
    """
    # Build the list of available (wavelength, dataset) pairs
    items = [(355, optical_data_355), (532, optical_data_532)]
    if optical_data_1064 is not None:
        items.append((1064, optical_data_1064))

    # 0) Identify non-wavelength vars in the first DS; drop them from the others to avoid dup conflicts
    first_ds = items[0][1]
    no_wl_vars = [v for v in first_ds.data_vars if "wavelength" not in first_ds[v].dims]

    cleaned = []
    for i, (wl, ds) in enumerate(items):
        if i > 0:
            ds = ds.drop_vars([v for v in no_wl_vars if v in ds.data_vars], errors="ignore")
        cleaned.append((wl, ds))

    # 1) Preprocess each DS (sort, dedup, ensure wavelength)
    prepped = []
    for wl, ds in cleaned:
        prepped.append((wl, _prep_one(ds, wl)))

    # 2) Intersect common coords across ALL provided datasets
    def _common_coord(name: str):
        arrays = [ds[name].values for _, ds in prepped if name in ds.coords]
        if len(arrays) != len(prepped):  # someone is missing this coord -> skip intersect
            return None
        common = arrays[0]
        for arr in arrays[1:]:
            common = np.intersect1d(common, arr)
        return common

    t_common = _common_coord("time")
    z_common = _common_coord("altitude")

    aligned = []
    for wl, ds in prepped:
        if t_common is not None:
            ds = ds.sel(time=t_common)
        if z_common is not None:
            ds = ds.sel(altitude=z_common)
        aligned.append((wl, ds))

    # 3) Concat over wavelength
    aligned_sorted = [ds for wl, ds in sorted(aligned, key=lambda x: x[0])]
    try:
        optical_data = xr.concat(
            aligned_sorted,
            dim="wavelength",
            data_vars="minimal",
            coords="minimal",
            compat="equals",
            combine_attrs="drop_conflicts",
        ).sortby("wavelength")
    except Exception as e:
        print(f"Concat failed with error: {e}. Falling back to pairwise concat.")
        # Fallback: concat step-by-step
        out = aligned_sorted[0]
        for ds in aligned_sorted[1:]:
            out = xr.concat(
                [out, ds],
                dim="wavelength",
                data_vars="minimal",
                coords="minimal",
                compat="equals",
                combine_attrs="drop_conflicts",
            )
        optical_data = out.sortby("wavelength")

    return optical_data

def _combine_dss(optical_data_355, optical_data_532, optical_data_1064=None, name355='optical_data_355', name532='optical_data_532', name1064='optical_data_1064'):
    """
    Combine two xarray Datasets along the 'wavelength' dimension.
    Ensures no duplication of non-wavelength dimensions and aligns coordinates.
    """
    # 0) Drop any variables in optical_data_532 that don't have a wavelength dimension
    no_wl = [v for v in optical_data_355.data_vars if 'wavelength' not in optical_data_355[v].dims]
    to_drop = [v for v in no_wl if v in optical_data_532]

    optical_data_532 = optical_data_532.drop_vars(to_drop)

    # 1) Ensure each DS has wavelength coord set correctly
    optical_data_355 = optical_data_355.assign_coords(
        wavelength=("wavelength", np.array([355], dtype=int))
    )
    optical_data_532 = optical_data_532.assign_coords(
        wavelength=("wavelength", np.array([532], dtype=int))
    )

    # 2) Make sure both are sorted on shared dims (helps deterministic concat)
    for ds_name in (name355, name532):
        ds = locals()[ds_name]
        for d in [d for d in ("time", "altitude") if d in ds.dims]:
            locals()[ds_name] = locals()[ds_name].sortby(d)

    # 3) Align ONLY on non-concat dims so coords match exactly
    #    Use 'inner' to keep only overlapping {time, altitude} (safe).
    #    If you want union instead, use join='outer' (will introduce NaNs).
    # ds355, ds532 = xr.align(optical_data_355, optical_data_532, join="inner")



    try:
        # Original
        t_common = np.intersect1d(optical_data_355['time'],     optical_data_532['time'])
        z_common = np.intersect1d(optical_data_355['altitude'], optical_data_532['altitude'])
        ds355 = optical_data_355.sel(time=t_common, altitude=z_common)
        ds532 = optical_data_532.sel(time=t_common, altitude=z_common)

        # 4) Concat over wavelength.
        #    data_vars='minimal' ensures variables that DON'T have a wavelength dim
        #    (e.g., 'pressure', 'temperature') are taken from the first dataset and
        #    are not duplicated across wavelengths.
        optical_data = xr.concat(
            [ds355, ds532],
            dim="wavelength",
            data_vars="minimal",
            coords="minimal",
            compat="equals",
            combine_attrs="drop_conflicts",
        )
    except Exception as e:
        print(f"Error during alignment and concatenation: {e}")
        try:     
            print("Attempting alternative alignment method...")
            # Alternative method
            # [added in 19/09/2025]
            t_common = np.intersect1d(optical_data_355['time'].values,
                                    optical_data_532['time'].values)
            z_common = np.intersect1d(optical_data_355['altitude'].values,
                                    optical_data_532['altitude'].values)

            ds355 = optical_data_355.where(optical_data_355['time'].isin(t_common), drop=True)
            ds355 = ds355.where(ds355['altitude'].isin(z_common), drop=True)

            ds532 = optical_data_532.where(optical_data_532['time'].isin(t_common), drop=True)
            ds532 = ds532.where(ds532['altitude'].isin(z_common), drop=True)
            # ds355, ds532 already produced via .where(..., drop=True)

            # 2) Deduplicate coords
            for d in ("time", "altitude"):
                ds355 = dedup_dim(ds355, d, how="mean")   # or "first"/"last" if you prefer
                ds532 = dedup_dim(ds532, d, how="mean")

            # 3) Ensure wavelength coords exist and are distinct
            ds355 = ds355.assign_coords(wavelength=("wavelength", [355]))
            ds532 = ds532.assign_coords(wavelength=("wavelength", [532]))

            # 4) (optional) intersect the now-unique coords to be extra safe
            t_common = np.intersect1d(ds355["time"].values, ds532["time"].values)
            z_common = np.intersect1d(ds355["altitude"].values, ds532["altitude"].values)
            ds355 = ds355.sel(time=t_common, altitude=z_common)
            ds532 = ds532.sel(time=t_common, altitude=z_common)

            # 5) Concat over wavelength
            optical_data = xr.concat(
                [ds355, ds532],
                dim="wavelength",
                data_vars="minimal",
                coords="minimal",
                compat="equals",
                combine_attrs="drop_conflicts",
            ).sortby("wavelength")

        except Exception as e2:
            print(f"Alternative method also failed: {e2}")
            print("Falling back to 355nm data only.")
            optical_data = optical_data_355
            # raise e2  # re-raise the exception after logging
    # (optional) Sort wavelength ascending
    # optical_data = optical_data.sortby("wavelength")
    return optical_data

# optical_data = _combine_dss(optical_data_355, optical_data_532)

##
