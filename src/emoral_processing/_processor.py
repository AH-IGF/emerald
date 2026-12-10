"""
Processor
===========

This module provides functionalities for:

- Gluing process (PC + AD)
- Polarization summation (p + s)
- Range correction

- Deadtime Correction

Author: Afwan Hafiz
Created: 21.07.2023
"""

import numpy as np
import pandas as pd
import xarray as xr
import os
import warnings
import matplotlib.pyplot as plt
from scipy.stats import linregress, shapiro
try: import _error, _preprocessingHelper, _main, _smoothing, _preprocessor
except: from emoral_processing import _error, _preprocessingHelper, _main, _smoothing, _preprocessor
try: 
    import cupy as cp
except ImportError:
    print("CuPy is not installed. Falling back to NumPy if available.")
# from numba import cuda
from sklearn.linear_model import LinearRegression
from scipy.integrate import cumulative_trapezoid as cumtrapz
from emoral_processing._preprocessingHelper import InterpData
calcInterp = InterpData()
from emoral_processing._helper_functions import _mask_filter_outliners, _direct_fitting_coeff
from emoral_processing._preprocessor import calc_overlap_function, apply_overlap_correction
from emoral_processing._visualizer import plot_signal_matrix_v2
from emoral_processing._smoothing import smooth_data, dynamic_MA


def _to_alt_time(data):
    """Validate and normalize a signal to ``(altitude, time)`` order."""
    required_dims = {'altitude', 'time'}
    if not required_dims.issubset(data.dims):
        raise ValueError(
            f"Expected dimensions {sorted(required_dims)}, received {data.dims}."
        )
    extra_dims = set(data.dims) - required_dims
    if extra_dims:
        raise ValueError(
            f"Unexpected dimensions {sorted(extra_dims)} after channel selection; "
            "select or reduce them before WVMR calculation."
        )
    return data.transpose('altitude', 'time')

# module: Fluorecence beta calculation
def fluo_beta(rcs_sig,arr_n2,cr_cf=0.7,tr_tf=1,sigma=(2.744*10**(-30))):
    """
    Calculate the fluorescence backscatter coefficient from range–corrected signals.

    This routine follows the formalism used in Venable et al. (2011) to derive the
    fluorescence backscatter coefficient \(\beta_F\) and its uncertainty from a pair
    of Raman (387 nm) and fluorescence (470 nm) range–corrected signals on a
    common altitude grid.

    Parameters
    ----------
    rcs_sig : xarray.Dataset
        Dataset containing at least the variables ``lidar_signal`` and
        ``lidar_signal_std`` with a ``channel`` coordinate. The function expects
        fluorescence and Raman channels with common altitude.
    arr_n2 : array-like
        Number density profile of N\ :sub:`2` at the same altitudes as ``rcs_sig``.
    cr_cf : float, optional
        Ratio of range–independent constants for Raman and fluorescence channels.
    tr_tf : float or array-like, optional
        Ratio of atmospheric transmissions at the fluorescence and Raman wavelengths.
        Can be a scalar or a profile matching ``arr_n2``.
    sigma : float, optional
        Raman differential backscatter cross–section at 355/387 nm.

    Returns
    -------
    beta : pandas.Series
        Fluorescence backscatter coefficient profile.
    error_beta : pandas.Series
        1-\(\sigma\) uncertainty of ``beta`` from standard error propagation.
    """
    nN2 = pd.Series(arr_n2)
    altitude    = pd.Series(rcs_sig.coords['altitude'].values)
    try:
        PF = pd.Series(rcs_sig.lidar_signal.sel(channel='0470_o').values)
        PF_std = pd.Series(rcs_sig.lidar_signal_std.sel(channel='0470_o').values)
        PR = pd.Series(rcs_sig.lidar_signal.sel(channel='0387_o').values)
        PR_std = pd.Series(rcs_sig.lidar_signal_std.sel(channel='0387_o').values)
    except:
        try:
            PF = pd.Series(rcs_sig.lidar_signal.sel(channel='470_o').values)
            PF_std = pd.Series(rcs_sig.lidar_signal_std.sel(channel='470_o').values)
            PR = pd.Series(rcs_sig.lidar_signal.sel(channel='387_o').values)
            PR_std = pd.Series(rcs_sig.lidar_signal_std.sel(channel='387_o').values)
        except:
            PF = pd.Series(rcs_sig.lidar_signal.sel(channel='470_o_analog').values)
            PF_std = pd.Series(rcs_sig.lidar_signal_std.sel(channel='470_o_analog').values)
            PR = pd.Series(rcs_sig.lidar_signal.sel(channel='387_o_analog').values)
            PR_std = pd.Series(rcs_sig.lidar_signal_std.sel(channel='387_o_analog').values)

    multiplier = len(PR) # to get the dimension for list
    C_ratio = pd.Series([cr_cf]*multiplier)
    T_ratio = pd.Series([tr_tf]*multiplier)
    sigma_ = pd.Series([sigma]*multiplier)

    beta =  C_ratio * (PF/PR) * nN2 * sigma_ * T_ratio
    # Error propagation
    error_beta = (beta * np.sqrt((PF_std / PF)**2 + (PR_std / PR)**2))
    error_beta = C_ratio * (error_beta) * nN2 * sigma_ * T_ratio


    return beta, error_beta



def fluo_beta_series(arrayFluo, arrayRaman, arrayFluo_std, arrayRaman_std, altFluo, arr_n2, cr_cf=0.7, tr_tf=1,
                     sigma=(2.744 * 10 ** (-30))):
    '''
    function
        Calculate the fluorescence backscatter coefficient
    params:
        cr_cf (float) = The ratio of range-independent constants for Raman and Fluorescence
        tr_tf (float or int) = default is 1 -> The ratio of atmospheric transmissions
        sigma (float) = The Raman differential backscattering cross-section at 355 nm
        PR (list) = range corrected signal for 387 over altitude
        PF (list) = range corrected signal for 470 over altitude
        nN2 (list) = density of N2 over altitude
    return:
        list of fluorescence backscatter coefficient
    '''
    sigma = sigma * 10**4 #converting to m2
    nN2 = pd.Series(arr_n2)
    altitude = altFluo
    PF = arrayFluo
    PR = arrayRaman

    multiplier = len(PR)  # to get the dimension for list
    C_ratio = pd.Series([cr_cf] * multiplier)
    if tr_tf is float or tr_tf is int:
        T_ratio = pd.Series([tr_tf] * multiplier)
    else: T_ratio = pd.Series(tr_tf)
    sigma_ = pd.Series([sigma] * multiplier)

    beta = C_ratio * (PF / PR) * nN2 * sigma_ * T_ratio
    # Error propagation
    # error_beta = _error.multiply_divide_error(PF_std, PR_std, PF, PR)#(beta * np.sqrt((PF_std / PF) ** 2 + (PR_std / PR) ** 2))
    # error_beta = C_ratio * (error_beta) * nN2 * sigma_ * T_ratio
    
    # alternative method for error calculation
    # Calculate the relative error in beta
    if arrayFluo_std is not None or arrayRaman_std is not None:
        PF_std = arrayFluo_std
        PR_std = arrayRaman_std
        relative_error_beta = np.sqrt((PF_std / PF)**2 + (PR_std / PR)**2)
    else: relative_error_beta = [np.nan] * len(beta)

    # Calculate the absolute error in beta
    error_beta = abs(beta) * relative_error_beta

    return beta, error_beta

    # for (BF, BR) in zip(beta_F, fit_beta):
    #     if BF < 0 or BR < 0:
    #         GF.append(np.nan)
    #         negative = + 1
    #     else:
    #         GF.append(BF / BR)


def get_raman_flo_channel(df,std_from='_ph'):
    """
    Extract fluorescence (470 nm) and Raman (387 nm) channels and their altitude grid.

    The function supports both photon–counting/analog combinations and single–altitude
    layouts that result from the preprocessing pipeline. When two altitude columns are
    present (photon counting and analog), the Raman channel is interpolated onto the
    fluorescence altitude grid.

    Parameters
    ----------
    df : pandas.DataFrame
        Preprocessed lidar dataframe with columns containing ``alti`` and signal
        values for fluorescence (470) and Raman (387) channels.
    std_from : str, optional
        Substring used to select photon–counting or analog channels (e.g. ``'_ph'``
        or ``'_an'``) when only one altitude column is present.

    Returns
    -------
    altitude : pandas.Series
        Altitude grid associated with the returned signals.
    rcs_470 : pandas.Series
        Fluorescence range–corrected signal for the 470 nm channel.
    rcs_387 : pandas.Series
        Raman range–corrected signal for the 387 nm channel, optionally interpolated
        to the fluorescence altitude grid.
    """
    label_alti = sorted(col for col in df.columns if 'alti' in col)
    label_chan = sorted(col for col in df.columns if 'alti' not in col)
    # print(label_chan)
    label_test = sorted(col for col in df.columns if 'alti' not in col)

    if len(label_alti) > 2:
        label_alt_AD, label_alti_PC = [col for col in label_alti if "_an" in col], [col for col in label_alti if "_ph" in col]
        rcs_470 = df[[col for col in label_chan if "470" in col][0]]
        alt_470 = df[[col for col in label_alti if "470" in col][0]]
        rcs_387 = df[[col for col in label_chan if "387" in col][0]]
        alt_387 = df[[col for col in label_alti if "387" in col][0]]
        rcs_387 = calcInterp.interpolate(alt_387,alt_470,rcs_387)
        return alt_470,rcs_470,rcs_387
    elif len(label_alti) ==1:
        if "an_" in ', '.join(label_test) or "_ph" in ', '.join(label_test):
            # print(...)
            label_chan = sorted(col for col in label_chan if std_from in col)
        # else: label_ch = sorted(col for col in df.columns if 'alti' not in col)
        # print(label_chan)
        rcs_470 = df[[col for col in label_chan if "470" in str(col)][0]]
        rcs_387 = df[[col for col in label_chan if "387" in str(col)][0]]
        alt_470 = df[label_alti[0]]
        return alt_470, rcs_470, rcs_387
    else: print('error')

def get_a_channel(df, ch_var:str='408', mode='_ph'):
    """
    Extract a single range–corrected signal channel and its altitude grid.

    Parameters
    ----------
    df : pandas.DataFrame
        Preprocessed lidar dataframe where altitude columns contain ``'alti'`` in
        their name and signal columns do not.
    ch_var : str, optional
        Wavelength or channel identifier used to match the desired signal/altitude
        columns (e.g. ``'408'``).
    mode : str, optional
        When only one altitude column is available, this substring is used to select
        analog or photon–counting channels (e.g. ``'_ph'`` or ``'_an'``).

    Returns
    -------
    altitude : pandas.Series
        Altitude grid associated with the selected channel.
    rcs : pandas.Series
        Range–corrected signal for the requested channel.
    """
    label_alti = sorted(col for col in df.columns if 'alti' in col)
    label_chan = sorted(col for col in df.columns if 'alti' not in col)

    if len(label_alti) > 1:
        rcs = df[[col for col in label_chan if ch_var in col][0]]
        alt = df[[col for col in label_alti if ch_var in col][0]]
        return alt,rcs
    elif len(label_alti) ==1:
        if "an_" in ', '.join(label_chan) or "_ph" in ', '.join(label_chan):
            label_chan = sorted(col for col in label_chan if mode in col)
        else: label_chan = sorted(col for col in df.columns if 'alti' not in col)
        rcs = df[[col for col in label_chan if ch_var in col][0]]
        alt = df[label_alti[0]]
        return alt,rcs
    else: print('error')

def get_elda_product(varName: str, elda_data: xr.Dataset):
    """
    Get an optical variables from nc files (scc product)
    Args:
        varName: string of selected variable
        elda_data: xr array data containing elda products

    Returns:
        3 arrays-like variables correspond to var, var_std, and var_altitude
    """
    alti_beta = pd.Series([float(val) for val in (elda_data.altitude.values.T)])
    beta_data = pd.Series([float(val) for val in (elda_data[f'{varName}'].values.T)])
    beta_data_dts = pd.Series([float(val) for val in (elda_data[f'error_{varName}'].values.T)])
    return beta_data, beta_data_dts, alti_beta


## Get photon counting: 470 and 387
def get_470_387_atlas(preprocessed_nc, fluo='0470xfab', raman='0387xvpn'):
    """
    get channel 470 and 387 from atlas preprocessed data"""
    sig_470 = preprocessed_nc['Range_Corrected_Signals'].sel(channel=fluo).values
    sig_387 = preprocessed_nc['Range_Corrected_Signals'].sel(channel=raman).values
    sig_alt = preprocessed_nc.bins.values*3.75
    return sig_alt, sig_470, sig_387

########################################################################################################################
########################################################################################################################
########################################################################################################################
# Calculation of the optical products: --> from different reference
########################################################################################################################

def calc_depol_caliibration(wavelength, Rp355, Rs355, vdr_prime_p45, vdr_prime_m45):
    """Calculate depolarization calibration constant C based on Engelman 2016"""
    print("Calculating depolarization calibration constant for wavelength:", wavelength)
    C = ((1 + Rp355)/(1 + Rs355)) * (np.sqrt(vdr_prime_m45*vdr_prime_p45))
    return C

def cal_vdr_prime(channel_parallel, channel_cross):
    """Return the measured two-channel signal ratio ``cross / parallel``.

    This helper performs only the detector-signal division; it does not apply a
    polarization gain, NDF transmission, PBS cross-talk correction, or a
    cross/total (Polly-style) transformation.  The caller must verify that the
    two arguments correspond to the optical-path convention required by the
    subsequent VDR equation.  In particular, ``cal_vdr_raymetric_vers_0``
    expects its calibrated ratio to be consistent with ``I_R / I_T`` and with
    the supplied reflected/transmitted PBS coefficients.

    Values with a zero denominator follow NumPy/xarray division semantics and
    are therefore non-finite; downstream VDR QA must reject them.
    """
    return channel_cross / channel_parallel

def cal_vdr(vdr_prime, Rp, Rs, C):
    """Calculate the volume depolarization ratio VDR based on Engelman 2016
    - Original form is VDR = P_cross / (P_total - C*P_cross) (Polly system, which only use s and total channels)
    """
    vdr = (1 - (vdr_prime / C)) / ( (vdr_prime * Rp / C) - Rs )
    return vdr  

def cal_vdr_raymetric_vers_0(
    vdr_prime, Rp, Tp, Rs, Ts, C, *, denominator_tolerance=None,
    qa_physical_max=1.0,
):
    """Compatibility wrapper for the unchanged PBS equation in depolarization.

    See emoral_processing.depolarization.cal_vdr_raymetric_vers_0 for the
    equation, required detector-ratio convention and diagnostic behavior.
    """
    from emoral_processing.depolarization import cal_vdr_raymetric_vers_0 as convert
    return convert(vdr_prime, Rp, Tp, Rs, Ts, C,
                   denominator_tolerance=denominator_tolerance,
                   qa_physical_max=qa_physical_max)

def cal_vdr_raymetric_vers_1(vdr_prime, Rp, Tp, Rs, Ts, C):
    """Calculate the volume depolarization ratio VDR based on Raymetric manual
    """
    nom_term = Rp - ((vdr_prime / C) * Tp)
    den_term = ((vdr_prime / C) * Ts) - Rs
    return nom_term / den_term

def cal_vdr_raymetric_vers_2(vdr_prime, Rp, Tp, Rs, Ts, C, T_filter):
    """Calculate the volume depolarization ratio VDR based on Raymetric manual
    vers 2:
    - including T_filter: transmission of additional filter in the channel (e.g., slide filter)
    """
    Corrected_C = C * T_filter # also in manual
    nom_term = Rp - ((vdr_prime / Corrected_C) * Tp)
    den_term = ((vdr_prime / Corrected_C) * Ts) - Rs
    return nom_term / den_term

def cal_vdr_raymetric_vers_3(vdr_prime, Rp, Tp, Rs, Ts, C, T_filter):
    """Calculate the volume depolarization ratio VDR based on Raymetric manual
    vers 3:
    - including T_filter: transmission of additional filter in the channel (e.g., slide filter)
    - just to make sure the transmitance and reflectance are correct by adding normalization 1 
    """
    print("Calculating VDR using Raymetric vers 3 method")
    # print fluoat inputs
    print("V**: ", C, "NDF:", T_filter)
    Corrected_C = C * T_filter # also in manual
    print("V*: ", Corrected_C)
    nom_term = (1 - Rp) - ((vdr_prime / Corrected_C) * (1 - Tp))
    den_term = ((vdr_prime / Corrected_C) * (1 - Ts)) - (1 - Rs)
    return nom_term / den_term


def calc_depolarization_effect(wavelength):
    if wavelength   == 355/1000  or wavelength == 355: Fk = 1.052
    elif wavelength == 532/1000  or wavelength == 532: Fk = 1.049
    elif wavelength == 1064/1000 or wavelength ==1064: Fk = 1.047
    return Fk

def calc_refractive_index(wavelength):
    """
    Calculate the refractive index of air for a given wavelength using the Sellmeier equation.

    :param wavelength: Wavelength of light in micrometers.
    :return: Refractive index of air at the specified wavelength.
    """
    if wavelength > 100: wavelength_sq = (wavelength / 1000) ** 2  # Convert wavelength to micrometers and square it.
    else: wavelength_sq = (wavelength) ** 2  # Convert wavelength to micrometers and square it.
    ns = 1 + 1e-8 * (5791817 / (238.0185 - wavelength_sq) + 167909 / (57.362 - wavelength_sq))
    return ns

def calc_beta_rayleigh(n:float, wavelength:float, Nref: np.array):
    """
    Calculate Rayleigh scattering coefficient
    Params:
    : n = refractive index
    : wavelength = the wavelength in meters
    : Nref = the number density of reference molecule (Nitrogen or Oxygen) in pascals / (K * 1.380649×10−23J/K)
            1.380649×10−23J/K = KB -> boltzmann constant
    """
    return (8 + np.pi**3 * (n**2 - 1)**2) / (3 * wavelength**4 * Nref)

def calc_ozone_absorption_coeff(sigma, N):
    """
    Calculating the absorption coefficient of Ozone
    Params
    : sigma = ozone absorption cross-section
    : N = Number density of Ozone
    """
    return sigma * N

def calc_alpha_molecular(N_Mol, lambda_, sigma_O3, N_O3, n = 1.0003):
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
        
    # Calculate Rayleigh scattering coefficient for nitrogen
    beta_Rayleigh = (8 * np.pi**3 * (n**2 - 1)**2) / (3 * lambda_**4 * N_Mol)
    
    # For Rayleigh scattering, the extinction coefficient is equal to the scattering coefficient + absorption coefficient (absoprtion for nitrogran is negligible)
    alpha_N2 = beta_Rayleigh #+ (N_Mol*sigma_Mol)
    
    
    # Calculate ozone absorption coefficient
    alpha_O3 = sigma_O3 * N_O3
    
    # Total extinction coefficient is the sum of nitrogen scattering and ozone absorption
    alpha_total = alpha_N2 + alpha_O3
    
    return alpha_total

def calc_alpha_p_ansmann(Nref:np.array, rcs_R:np.array ,alpha_m_L, alpha_m_R, lambda_L, lambda_R, k=1):
    """
    Calculate total extinction for both elastic and raman wavelengths i.e., alpha_355 + alpha_376 (for particle)
    params:
        Nref (array_like): molecular densisty of reference gas (N or O)
        rcs_R (array-like): raman range-corrected-signal
        alpha_m_L (array-like): molecular extinction coefficient for elastic wavelength 
        alpa_p_R (array-like): molecular extinction coefficient for raman wavelength
        lambda_L (int): elastic wavelength
        lambda_R (int): Raman wavelength
        k=1 (int): 1 or 0
    """
    nominator   = (np.diff(np.log(Nref/rcs_R))) - alpha_m_L[1:] - alpha_m_R[1:]
    denominator = 1 + (lambda_L/lambda_R)**k
    alpha_p = nominator / denominator
    return alpha_p

# # Example usage:
# P_example = 101325  # Standard atmospheric pressure in pascals
# T_example = 288.15  # Standard temperature in kelvin
# lambda_example = 532e-9  # Wavelength of 532 nm in meters
# sigma_O3_example = 1e-21  # Example value for ozone absorption cross-section in m^2/molecule
# N_O3_example = 1e12  # Example value for ozone number density in molecules/m^3

# alpha_example = extinction_coefficient(P_example, T_example, lambda_example, sigma_O3_example, N_O3_example)
# print(f"Total molecular extinction coefficient: {alpha_example:.2e} m^-1")



# 
# mol_depol_355 = 0.0055 # constant for now, update later with proper calculation, this value was taken from CARS report
# mol_depol_532 = 0.0087 # constant for now, update later with proper calculation, this value was taken from CARS report
def calc_scatterin_ratio(beta_mol, beta_par):
    """
    Calculate the ratio of backscattering coefficients
    
    """
    return (beta_mol+beta_par)/beta_mol
def calc_par_depol(vol_depol, R, mol_depol):
    """
    Calculate the particle depolarization ratio
    parameters:
        vol_depol (float): volume depolarization ratio
        R (float): ratio of backscattering coefficients
        mol_depol (float): molecular depolarization ratio
    Returns:
        float: particle depolarization ratio
    """
    upper_term = (1+mol_depol)*vol_depol*R - (1+vol_depol)*mol_depol
    lower_term = (1+mol_depol)*R - (1+vol_depol)
    return upper_term/lower_term

def depol_m_355(n_mol, n_std=2.5477 * 1e25, depol_std=0.1554e-2):
    """
    Calculate the depolarization ratio for molecular based on the reference values and interpolate them
    Default values are taken from V. Freounhaler et al 2018, for 355nm

    Parameters
    ----------
    n_mol : float
        Number density of the molecules
    n_std : float
        Standard number density of the molecules

    Returns
    -------
    depol_ratio : float
        Depolarization ratio
    """
    depol_m = n_mol/ n_std * depol_std
    return depol_m



#------------------------------------------------------------------------------------------------------------------------
# Modules to calculate novel products: water vapor mixing ratio and Fluorescence products
#------------------------------------------------------------------------------------------------------------------------

def calc_wvmr_classical(rcs_data):
    """
    Function:
        1. Calculate the watervapor mixing ratio based on (ansmann et al., 1992)
    Params:
        rcs_data (dataframe): dataframe containing the water vapor and raman 387 rcs profiles
    Return:
        (dataframe) of WVMR profile and it corresponding altitude
    """
    #--> defining variables
    WV_channel,WV_altitude = rcs_data['408_o'],rcs_data['408_o_altitude']
    raman_channel,raman_altitude = rcs_data['387_o'],rcs_data['387_o_altitude']
    #--> some constant
    km = 1 # water vapor mixing ratio constant --> assumed as one, but should be obtain from calibration 
    exp_ext = 1 # exponantial component of extiction coefficient of 407 - 387, assumed as 1 for now 
    #--> interpolation on common altitude 
    new_altitude = np.linspace(0,len(rcs_data)*3.75,round(len(rcs_data)*3.75)) # len(rcs_data) is the total of bins in the dataset, where 1 bin = 2.73
    WV_channel = interpolate(WV_altitude,new_altitude,WV_channel)
    raman_channel = interpolate(raman_altitude,new_altitude,raman_channel)
    #--> start of water vapor mixing ratio calculation
    WVMR = WV_channel/raman_channel
    dataframe = pd.DataFrame({"altitude":new_altitude,"wvmr":WVMR})
    return dataframe

def calc_wvmr_classical_series(array_wv, 
                               array_wv_std, 
                               array_raman, 
                               array_raman_std, 
                               k_m=1, 
                               e_ext=1):
    """
    Function:
        1. Calculate the watervapor mixing ratio based on (ansmann et al., 1992)
    Params:
        array_wv (array): array containing the water vapor rcs profile
        array_wv_std (array): array containing the water vapor rcs profile std
        array_raman (array): array containing the raman 387 rcs profile
        array_raman_std (array): array containing the raman 387 rcs profile std 
        k_m (float): water vapor mixing ratio constant --> assumed as one, but should be obtain from calibration
        e_ext (float): exponantial component of extiction coefficient of 407 - 387
    Return:
        (dataframe) of WVMR profile and it corresponding altitude
    """
    #--> defining variables
    WV_channel = array_wv
    raman_channel = array_raman
    #--> some constant
    km = 1 # water vapor mixing ratio constant --> assumed as one, but should be obtain from calibration 
    exp_ext = 1 # exponantial component of extiction coefficient of 407 - 387, assumed as 1 for now (sould be between 1-0.9xx)
    #--> interpolation on common altitude 
    # new_altitude = np.linspace(0,len(rcs_data)*3.75,round(len(rcs_data)*3.75)) # len(rcs_data) is the total of bins in the dataset, where 1 bin = 2.73
    # WV_channel = interpolate(WV_altitude,new_altitude,WV_channel)
    # raman_channel = interpolate(raman_altitude,new_altitude,raman_channel)
    # #--> start of water vapor mixing ratio calculation
    WVMR = k_m * WV_channel/raman_channel * np.exp(e_ext)
    WVMR_std =  k_m *(_error.multiply_divide_error(array_wv_std,array_raman_std,array_wv,array_raman)) * np.exp(e_ext)
    return WVMR, WVMR_std


 # dynamic smoothing flag

def calc_wvmr_classical_v2(array_wv, 
                           array_raman, 
                           array_wv_std=None, 
                           array_raman_std=None, 
                           k_m=1, 
                           transmission_ratio=1,
                           method='std'):
    """
    Function:
        1. Calculate the watervapor mixing ratio based on (ansmann et al., 1992)
    Params:
        array_wv (np.array): water vapor channel
        array_raman (np.array): raman channel
        array_wv_std (np.array, optional): standard deviation of water vapor channel. Default is None.
        array_raman_std (np.array, optional): standard deviation of raman channel. Default is None.
        k_m (float, optional): calibration constant. Default is 1.
        transmission_ratio (float or array-like, optional): Exponent used for
            the differential-transmission correction. Default is 1.
        method ({'std', 'relative_error'}, optional): Return absolute standard
            deviation or relative uncertainty. Default is 'std'.
    Return:
        (dataframe) of WVMR profile and it corresponding altitude
    """
    #--> defining variables
    if method not in {'std', 'relative_error'}:
        raise ValueError("method must be either 'std' or 'relative_error'")

    WV_channel = array_wv
    raman_channel = array_raman

    raman_values = np.asarray(raman_channel)
    invalid_raman = ~np.isfinite(raman_values) | (raman_values == 0)
    if invalid_raman.any():
        warnings.warn(
            f"Raman input contains {invalid_raman.sum()} non-finite or zero "
            "value(s); corresponding WVMR values will be NaN.",
            RuntimeWarning,
            stacklevel=2,
        )
        if isinstance(raman_channel, xr.DataArray):
            raman_channel = raman_channel.where(
                np.isfinite(raman_channel) & (raman_channel != 0)
            )
        else:
            raman_channel = np.where(invalid_raman, np.nan, raman_values)
    
    # if wv and raman channels are dataset xarrays:
    # if isinstance(WV_channel, xr.DataArray):
    #     print("Using xr.DataArray for WV and Raman channels")
    #     print("dimensions of WV channel:", WV_channel.dims)
    #     print("dimensions of Raman channel:", raman_channel.dims)
        
    #     smoothed = np.stack([
    #                         smooth_data(rcs_408_fit[:, i].values, 21)
    #                         for i in range(rcs_408_fit.sizes['time'])
    #                     ], axis=1)
    #                     rcs_408_fit = xr.DataArray(
    #                         smoothed,
    #                         coords=rcs_408_fit.coords,
    #                         dims=rcs_408_fit.dims
    #                 )
    #     raman_channel = xr.DataArray(smooth_data(raman_channel.values, 21),
    #                         # coords=raman_channel.coords,
    #                         dims=raman_channel.dims
    #                     )

    # #--> start of water vapor mixing ratio calculation
    WVMR = k_m * WV_channel / raman_channel * np.exp(transmission_ratio)
    if array_wv_std is not None and array_raman_std is not None:
        relative_error = _error.multiply_divide_error(
            array_wv_std, array_raman_std, WV_channel, raman_channel
        )
        WVMR_std = (
            abs(WVMR) * relative_error
            if method == 'std'
            else relative_error
        )
    else:
        if array_wv_std is not None or array_raman_std is not None:
            warnings.warn(
                "Only one input standard deviation was provided; both are "
                "required, so WVMR uncertainty is set to None.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                "No standard deviations were provided for the water-vapor and "
                "Raman channels; WVMR uncertainty is set to None.",
                RuntimeWarning,
                stacklevel=2,
            )
        WVMR_std = None
    return WVMR, WVMR_std

def proc_watervapor_calculation(data_prepro, 
                                data_prepro_L1b, 
                                calRegions=(500, 1000),
                                calTime_range=None,
                                rcs_inputs=False, 
                                rFIt_flag=False, 
                                dSmoothing = False,
                                outDir='',
                                logScale=False,
                                plot=False,
                                save_plots=False,
                                show_plots=False,
                                ):
    """
    Function:
        1. Process the water vapor mixing ratio calculation from the preprocessed data
    Params:
        data_prepro (xarray.Dataset): preprocessed data at L1a level
        data_prepro_L1b (xarray.Dataset): preprocessed data at L1b level
        rFIt_flag (bool): flag to indicate if Rayleigh fit coefficient is available
    Return:
        wvmr_1_ph_overlap (xarray.DataArray): water vapor mixing ratio for photon counting mode with overlap correction
        wvmr_1_an_overlap (xarray.DataArray): water vapor mixing ratio for analog mode with overlap correction
    """
    if len(calRegions) != 2 or calRegions[0] >= calRegions[1]:
        raise ValueError(
            "calRegions must contain increasing lower and upper altitude bounds."
        )

    ##################################################################################
    # Get required variables
    ##################################################################################
    if rcs_inputs:
            varName = 'range_corrected_signal'
            print("Using range_corrected_signal")
    else:
        varName = 'lidar_signal'
        print("Using lidar_signal")
    if rFIt_flag:    
        print("Rayleigh fit coefficient for 408 channel is available.")
        # 408 nm channels: photon-counting=12, analog=11.
        # 387 nm channels: photon-counting=10, analog=9.
        rcs_387_ph_fit = data_prepro[varName].sel(channel=10) * data_prepro_L1b['ray_fit_coefficient'].sel(channel=10)
        rcs_387_an_fit = data_prepro[varName].sel(channel=9) * data_prepro_L1b['ray_fit_coefficient'].sel(channel=9)
        rcs_408_ph_fit = data_prepro[varName].sel(channel=12) * data_prepro_L1b['ray_fit_coefficient'].sel(channel=12)
        rcs_408_an_fit = data_prepro[varName].sel(channel=11) * data_prepro_L1b['ray_fit_coefficient'].sel(channel=11)
    else:
        rcs_387_ph_fit = data_prepro[varName].sel(channel=10)
        rcs_387_an_fit = data_prepro[varName].sel(channel=9)
        rcs_408_ph_fit = data_prepro[varName].sel(channel=12)
        rcs_408_an_fit = data_prepro[varName].sel(channel=11)
    rcs_408_ph_fit = _to_alt_time(rcs_408_ph_fit)
    rcs_408_an_fit = _to_alt_time(rcs_408_an_fit)
    rcs_387_ph_fit = _to_alt_time(rcs_387_ph_fit)
    rcs_387_an_fit = _to_alt_time(rcs_387_an_fit)
    # rcs_387 = data_prepro_L1b['range_corrected_signal'].sel(channel=10)# * data_prepro_L1b['ray_fit_coefficient'].sel(channel=10)
    transmission_408 = data_prepro['molecular_transmission'].sel(wavelength=408)
    transmission_387 = data_prepro['molecular_transmission'].sel(wavelength=387)

    ##################################################################################
    # Smooth data and calculate WVMR
    ##################################################################################
    if dSmoothing:
    # Smooth rcs_408_fit along the 'altitude' dimension for each time step
        smoothed_ph = np.stack([dynamic_MA(rcs_408_ph_fit.isel(time=i).values, 21, 300, 3) for i in range(rcs_408_ph_fit.sizes['time'])], axis=1)
        rcs_408_smoothed_ph = xr.DataArray(    smoothed_ph,    coords=rcs_408_ph_fit.coords,    dims=rcs_408_ph_fit.dims)
        smoothed_an = np.stack([dynamic_MA(rcs_408_an_fit.isel(time=i).values, 21, 300, 3) for i in range(rcs_408_an_fit.sizes['time'])], axis=1)
        rcs_408_smoothed_an = xr.DataArray(    smoothed_an,    coords=rcs_408_an_fit.coords,    dims=rcs_408_an_fit.dims)

        # Smooth rcs_387_fit along the 'altitude' dimension for each time step
        smoothed_ph = np.stack([dynamic_MA(rcs_387_ph_fit.isel(time=i).values, 21, 300, 3) for i in range(rcs_387_ph_fit.sizes['time'])], axis=1)
        rcs_387_smoothed_ph = xr.DataArray(    smoothed_ph,    coords=rcs_387_ph_fit.coords,    dims=rcs_387_ph_fit.dims)
        smoothed_an = np.stack([dynamic_MA(rcs_387_an_fit.isel(time=i).values, 21, 300, 3) for i in range(rcs_387_an_fit.sizes['time'])], axis=1)
        rcs_387_smoothed_an = xr.DataArray(    smoothed_an,    coords=rcs_387_an_fit.coords,    dims=rcs_387_an_fit.dims)
    else: 
        rcs_408_smoothed_ph = rcs_408_ph_fit.rolling(altitude=21, center=True, min_periods=1).mean()
        rcs_408_smoothed_an = rcs_408_an_fit.rolling(altitude=21, center=True, min_periods=1).mean()
        rcs_387_smoothed_ph = rcs_387_ph_fit.rolling(altitude=21, center=True, min_periods=1).mean()
        rcs_387_smoothed_an = rcs_387_an_fit.rolling(altitude=21, center=True, min_periods=1).mean()
        
    # get vater vapor data
    wvmr_1_ph, wvmr_std_1_ph = calc_wvmr_classical_v2(
        rcs_408_smoothed_ph, rcs_387_smoothed_ph, None, None, k_m=1,
        transmission_ratio=transmission_387 / transmission_408,
    )
    wvmr_1_an, wvmr_std_1_an = calc_wvmr_classical_v2(
        rcs_408_smoothed_an, rcs_387_smoothed_an, None, None, k_m=1,
        transmission_ratio=transmission_387 / transmission_408,
    )
    if calTime_range is not None:
        wvmr_1_ph_mean = wvmr_1_ph.sel(time=slice(calTime_range[0], calTime_range[1])).mean(dim='time')
        wvmr_1_an_mean = wvmr_1_an.sel(time=slice(calTime_range[0], calTime_range[1])).mean(dim='time')
        
        wvmr_1_ph_mean = _mask_filter_outliners(wvmr_1_ph_mean, -20, 20)
        wvmr_1_an_mean = _mask_filter_outliners(wvmr_1_an_mean, -20, 20)
        
        wvmr_1_ph_overlap = calc_overlap_function(wvmr_1_ph_mean, wvmr_1_ph.altitude, 300)
        wvmr_1_an_overlap = calc_overlap_function(wvmr_1_an_mean, wvmr_1_an.altitude, 300)
    else: 
        # mean over time
        wvmr_1_ph_mean = wvmr_1_ph.mean(dim='time')
        wvmr_1_ph_mean = _mask_filter_outliners(wvmr_1_ph_mean, -20, 20)
        wvmr_1_ph_overlap = calc_overlap_function(wvmr_1_ph_mean, wvmr_1_ph.altitude, 300)
        # analog channels
        wvmr_1_an_mean = wvmr_1_an.mean(dim='time')
        wvmr_1_an_mean = _mask_filter_outliners(wvmr_1_an_mean, -20, 20)
        wvmr_1_an_overlap = calc_overlap_function(wvmr_1_an_mean, wvmr_1_an.altitude, 300)

    ##################################################################################
    # Calibration with sonde data when Available
    ##################################################################################
    wvmr_flag = 'uncalibrated'
    mol_calc_source = data_prepro.attrs.get('Mol. Calc. Source')
    if mol_calc_source is None:
        warnings.warn(
            "Dataset attribute 'Mol. Calc. Source' is missing; proceeding "
            "with the uncalibrated WVMR branch.",
            RuntimeWarning,
            stacklevel=2,
        )

    if mol_calc_source == 'sonde':
        sonde_MR = data_prepro['sonde_MR']
        # calRegions  = [500, 1000]
        df_calibration = pd.DataFrame({'altitude': wvmr_1_ph.altitude})
        df_calibration['lidar_MR_ph'] = apply_overlap_correction(wvmr_1_ph_mean, wvmr_1_ph_overlap)
        df_calibration['lidar_MR_an'] = apply_overlap_correction(wvmr_1_an_mean, wvmr_1_an_overlap)
        df_calibration['sonde_MR']    = sonde_MR
        df_calibration = df_calibration[(df_calibration['altitude']>=calRegions[0]) & (df_calibration['altitude']<=calRegions[1])]
        invalid_rows = ~np.isfinite(df_calibration).all(axis=1)
        if invalid_rows.any():
            warnings.warn(
                f"Discarding {invalid_rows.sum()} calibration row(s) containing "
                "NaN or infinite values.",
                RuntimeWarning,
                stacklevel=2,
            )
            df_calibration = df_calibration.loc[~invalid_rows]
        if len(df_calibration) < 2:
            raise ValueError(
                "Sonde calibration requires at least two finite samples inside "
                f"calRegions={calRegions}; found {len(df_calibration)}."
            )
        class _NoOpAxes:
            def plot(self, *args, **kwargs):
                return None

            def set_ylabel(self, *args, **kwargs):
                return None

            def set_xlabel(self, *args, **kwargs):
                return None

            def set_xlim(self, *args, **kwargs):
                return None

            def legend(self, *args, **kwargs):
                return None

        fig = None
        if plot or save_plots or show_plots:
            try:
                fig, axs = plt.subplots(
                    1, 4, figsize=(16, 3), width_ratios=[1, 1, 2, 1]
                )
            except (OSError, TypeError, ValueError, RuntimeError) as exc:
                warnings.warn(
                    f"WVMR calibration succeeded, but plot creation failed: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                axs = [_NoOpAxes() for _ in range(4)]
        else:
            axs = [_NoOpAxes() for _ in range(4)]

        vRes = 1
        # Example data
        x = smooth_data(df_calibration['lidar_MR_ph'], 21)[::vRes]
        x_an = smooth_data(df_calibration['lidar_MR_an'], 21)[::vRes]
        y = df_calibration['sonde_MR'][::vRes]

        # Perform linear regression
        slope_ph, intercept_ph, r_value_ph, p_value_ph, std_err_ph = linregress(x, y)
        fit_coeff_ph = _direct_fitting_coeff(df_calibration['sonde_MR'], df_calibration['lidar_MR_ph'])
        slope_an, intercept_an, r_value_an, p_value_an, std_err_an = linregress(x_an, y)
        fit_coeff_an = _direct_fitting_coeff(df_calibration['sonde_MR'], df_calibration['lidar_MR_an'])


        # Calculate coefficient of determination (R²)
        r_squared_ph = r_value_ph ** 2
        r_squared_an = r_value_an ** 2

        # Display results
        print(slope_ph, std_err_ph, r_squared_ph)
        print(slope_an, std_err_an, r_squared_an)

        pred_y_ph = slope_ph * df_calibration['lidar_MR_ph'] + intercept_ph
        pred_y_an = slope_an * df_calibration['lidar_MR_an'] + intercept_an
        axs[2].plot(df_calibration['lidar_MR_ph'], pred_y_ph, 'r--', label=f'L-fit_ph: R²={r_squared_ph:.2f}')
        axs[2].plot(df_calibration['lidar_MR_an'], pred_y_an, 'k--', label=f'L-fit_an: R²={r_squared_an:.2f}')
        axs[2].legend(title=f'Slope={slope_ph:.2f}±{std_err_ph:.2f}\nIntercept={intercept_ph:.2f}')

        axs[3].plot((df_calibration['lidar_MR_ph']) , df_calibration['altitude'], '-', label='Lidar Signal Ratio')
        axs[3].plot((df_calibration['lidar_MR_ph']*slope_ph) , df_calibration['altitude'], '-', label='Lidar Signal Ratio (corrected + calibrated)')
        axs[3].plot((df_calibration['lidar_MR_ph']*fit_coeff_ph) , df_calibration['altitude'], '-', label='Sig. Ratio (direct fit) -ph')
        axs[3].plot((df_calibration['lidar_MR_an']*fit_coeff_an) , df_calibration['altitude'], '-', label='Sig. Ratio (direct fit) -an')
        axs[3].plot(smooth_data(df_calibration['sonde_MR'], 11), df_calibration['altitude'], '-', label='Sonde MR')
        axs[3].set_ylabel('Altitude (m) a.s.l')
        axs[3].set_xlim(0)
        axs[3].legend(loc='upper left')
        # fig.tight_layout()
        if fig is not None:
            try:
                fig.tight_layout()
                if save_plots:
                    if outDir is None:
                        raise ValueError("outDir is required when save_plots=True")
                    fig.savefig(
                        os.path.join(outDir, "wvmr_calibration.png"),
                        dpi=150,
                        bbox_inches='tight',
                    )
                if show_plots:
                    plt.show()
            except (OSError, TypeError, ValueError, RuntimeError) as exc:
                warnings.warn(
                    f"WVMR calibration succeeded, but diagnostic plotting failed: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            finally:
                plt.close(fig)
        wvmr_flag = 'calibrated'
        # wvmr_1 = slope * wvmr_1 + intercept

        overlap_factor = wvmr_1_ph_overlap
        overlap_factor_an = wvmr_1_an_overlap

        wvmr_1_ph = fit_coeff_ph * apply_overlap_correction(wvmr_1_ph, overlap_factor)
        wvmr_1_an = fit_coeff_an * apply_overlap_correction(wvmr_1_an, overlap_factor_an)
        # propagate the std taking into account the calibration factor
        if wvmr_std_1_ph is None:
            wvmr_std_1_ph = xr.full_like(wvmr_1_ph, np.nan)

        if wvmr_std_1_an is None:
            wvmr_std_1_an = xr.full_like(wvmr_1_an, np.nan)
        wvmr_std_1_ph = fit_coeff_ph * apply_overlap_correction(wvmr_std_1_ph, overlap_factor)
        wvmr_std_1_an = fit_coeff_an * apply_overlap_correction(wvmr_std_1_an, overlap_factor_an)
    else:
        overlap_factor = wvmr_1_ph_overlap
        overlap_factor_an = wvmr_1_an_overlap
        wvmr_1_ph = apply_overlap_correction(wvmr_1_ph, overlap_factor)
        wvmr_1_an = apply_overlap_correction(wvmr_1_an, overlap_factor_an)
        if wvmr_std_1_ph is None:
            wvmr_std_1_ph = xr.full_like(wvmr_1_ph, np.nan)

        if wvmr_std_1_an is None:
            wvmr_std_1_an = xr.full_like(wvmr_1_an, np.nan)
        wvmr_std_1_ph = apply_overlap_correction(wvmr_std_1_ph, overlap_factor)
        wvmr_std_1_an = apply_overlap_correction(wvmr_std_1_an, overlap_factor_an)
    # updatein WVMR
    # df_products['wvmr'] = corrFunc.corr_rcs_overlap(smooth_data(df_products['wvmr']*slope, 11), df_products['altitude'], raman_overlap)
    # plt.plot(corrFunc.corr_rcs_overlap(df_products['wvmr'], df_products['altitude'], raman_overlap))

    ##################################################################################
    # Plotting
    ##################################################################################
    if plot or save_plots or show_plots:
        try:
            dateTime_matrix = [str(dtime).replace('T', ' ')[:-10] for dtime in data_prepro.time.values]
            date_matrix = data_prepro.date
            plot_signal_matrix_v2(
                wvmr_1_ph, dateTime_matrix, wvmr_1_ph.altitude,
                '408_387_ph', date_matrix, logScale=logScale,
                custom_vmax=20, custom_vmin=1e-2, custom_ymax=6000,
                cmap_style='jet', psave=save_plots, outDir=outDir,
                ptitle='WVMR',
            )
            plot_signal_matrix_v2(
                wvmr_1_an, dateTime_matrix, wvmr_1_an.altitude,
                '408_387_an', date_matrix, logScale=logScale,
                custom_vmax=20, custom_vmin=1e-2, custom_ymax=6000,
                cmap_style='jet', psave=save_plots, outDir=outDir,
                ptitle='WVMR',
            )
            if show_plots:
                plt.show()
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            warnings.warn(
                f"WVMR calculation succeeded, but matrix plotting failed: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
        finally:
            plt.close('all')

    ##################################################################################
    # Filling WVMR into the dataset
    ##################################################################################
    # Combine the analog and photon counting fluorescence backscatter coefficients
    modes = xr.DataArray(
        ['analog', 'photon_counting'], dims='mode', name='mode'
    )
    wvmr = xr.concat(
        [_to_alt_time(wvmr_1_an), _to_alt_time(wvmr_1_ph)], dim=modes
    ).transpose('altitude', 'time', 'mode')
    wvmr.name = 'water_vapor_mixing_ratio'
    
    # preparere the std dataarray
    wvmr_std = xr.concat(
        [_to_alt_time(wvmr_std_1_an), _to_alt_time(wvmr_std_1_ph)], dim=modes
    ).transpose('altitude', 'time', 'mode')
    wvmr_std.name = 'water_vapor_mixing_ratio_std'

    # Add attributes to the new variable
    wvmr.attrs['description'] = f'Water Vapor Mixing Ratio for analog and photon counting modes\nStatus: {wvmr_flag}'
    wvmr.attrs['units'] = 'g/kg'
    wvmr_std.attrs['description'] = f'Standard Deviation of Water Vapor Mixing Ratio for analog and photon counting modes\nStatus: {wvmr_flag}'
    wvmr_std.attrs['units'] = 'g/kg'

    # Add the variable to the dataset
    data_prepro_L1b['water_vapor_mixing_ratio'] = wvmr
    data_prepro_L1b['water_vapor_mixing_ratio_std'] = wvmr_std
    # Verify the addition
    return    data_prepro_L1b

def proc_watervapor_calculation_v2(data_prepro,
                                    data_prepro_L1b,
                                    calRegions=(500, 1000),
                                    calTime_range=None,
                                    rcs_inputs=False,
                                    rFIt_flag=False,
                                    dSmoothing=False,
                                    logScale=False,
                                    outDir=None,
):
    if len(calRegions) != 2 or calRegions[0] >= calRegions[1]:
        raise ValueError(
            "calRegions must contain increasing lower and upper altitude bounds."
        )

    def _nan_report(da, name):
        vals = np.asarray(da.values)
        print(f"{name}: dims={da.dims}, shape={da.shape}, nan={np.isnan(vals).sum()}/{vals.size}")

    ##################################################################################
    # Get required variables
    ##################################################################################
    varName = 'range_corrected_signal' if rcs_inputs else 'lidar_signal'
    print(f"Using {varName}")

    # define altitude locally, not from global scope
    altitude = data_prepro["altitude"]

    # 408 nm channels
    if rFIt_flag:
        print("Rayleigh fit coefficient for Raman channels is available.")
        rcs_408_ph_fit = data_prepro[varName].sel(channel=12) * data_prepro_L1b['ray_fit_coefficient'].sel(channel=12)
        rcs_408_an_fit = data_prepro[varName].sel(channel=11) * data_prepro_L1b['ray_fit_coefficient'].sel(channel=11)

        # FIX: define 387 channels too
        rcs_387_ph_fit = data_prepro[varName].sel(channel=10) * data_prepro_L1b['ray_fit_coefficient'].sel(channel=10)
        rcs_387_an_fit = data_prepro[varName].sel(channel=9)  * data_prepro_L1b['ray_fit_coefficient'].sel(channel=9)
    else:
        rcs_408_ph_fit = data_prepro[varName].sel(channel=12)
        rcs_408_an_fit = data_prepro[varName].sel(channel=11)

        # FIX: define 387 channels too
        rcs_387_ph_fit = data_prepro[varName].sel(channel=10)
        rcs_387_an_fit = data_prepro[varName].sel(channel=9)

    # force a consistent order
    rcs_408_ph_fit = _to_alt_time(rcs_408_ph_fit)
    rcs_408_an_fit = _to_alt_time(rcs_408_an_fit)
    rcs_387_ph_fit = _to_alt_time(rcs_387_ph_fit)
    rcs_387_an_fit = _to_alt_time(rcs_387_an_fit)

    transmission_408 = data_prepro['molecular_transmission'].sel(wavelength=408)
    transmission_387 = data_prepro['molecular_transmission'].sel(wavelength=387)

    ##################################################################################
    # Smooth data and calculate WVMR
    ##################################################################################
    if dSmoothing:
        # smooth along altitude, for each time index
        smoothed_ph = np.stack(
            [dynamic_MA(rcs_408_ph_fit.isel(time=i).values, 21, 300, 3)
             for i in range(rcs_408_ph_fit.sizes['time'])],
            axis=1
        )
        rcs_408_smoothed_ph = xr.DataArray(
            smoothed_ph, coords=rcs_408_ph_fit.coords, dims=rcs_408_ph_fit.dims
        )

        smoothed_an = np.stack(
            [dynamic_MA(rcs_408_an_fit.isel(time=i).values, 21, 300, 3)
             for i in range(rcs_408_an_fit.sizes['time'])],
            axis=1
        )
        rcs_408_smoothed_an = xr.DataArray(
            smoothed_an, coords=rcs_408_an_fit.coords, dims=rcs_408_an_fit.dims
        )

        smoothed_ph = np.stack(
            [dynamic_MA(rcs_387_ph_fit.isel(time=i).values, 21, 300, 3)
             for i in range(rcs_387_ph_fit.sizes['time'])],
            axis=1
        )
        rcs_387_smoothed_ph = xr.DataArray(
            smoothed_ph, coords=rcs_387_ph_fit.coords, dims=rcs_387_ph_fit.dims
        )

        smoothed_an = np.stack(
            [dynamic_MA(rcs_387_an_fit.isel(time=i).values, 21, 300, 3)
             for i in range(rcs_387_an_fit.sizes['time'])],
            axis=1
        )
        rcs_387_smoothed_an = xr.DataArray(
            smoothed_an, coords=rcs_387_an_fit.coords, dims=rcs_387_an_fit.dims
        )
    else:
        rcs_408_smoothed_ph = rcs_408_ph_fit.rolling(altitude=21, center=True, min_periods=1).mean()
        rcs_408_smoothed_an = rcs_408_an_fit.rolling(altitude=21, center=True, min_periods=1).mean()
        rcs_387_smoothed_ph = rcs_387_ph_fit.rolling(altitude=21, center=True, min_periods=1).mean()
        rcs_387_smoothed_an = rcs_387_an_fit.rolling(altitude=21, center=True, min_periods=1).mean()

    wvmr_1_ph, wvmr_std_1_ph = calc_wvmr_classical_v2(
        rcs_408_smoothed_ph, rcs_387_smoothed_ph, None, None,
        k_m=1, transmission_ratio=transmission_387 / transmission_408
    )
    wvmr_1_an, wvmr_std_1_an = calc_wvmr_classical_v2(
        rcs_408_smoothed_an, rcs_387_smoothed_an, None, None,
        k_m=1, transmission_ratio=transmission_387 / transmission_408
    )

    wvmr_1_ph = _to_alt_time(wvmr_1_ph)
    wvmr_1_an = _to_alt_time(wvmr_1_an)

    if calTime_range is not None:
        wvmr_1_ph_mean = wvmr_1_ph.sel(time=slice(calTime_range[0], calTime_range[1])).mean(dim='time')
        wvmr_1_an_mean = wvmr_1_an.sel(time=slice(calTime_range[0], calTime_range[1])).mean(dim='time')
    else:
        wvmr_1_ph_mean = wvmr_1_ph.mean(dim='time')
        wvmr_1_an_mean = wvmr_1_an.mean(dim='time')

    wvmr_1_ph_mean = _mask_filter_outliners(wvmr_1_ph_mean, -20, 20)
    wvmr_1_an_mean = _mask_filter_outliners(wvmr_1_an_mean, -20, 20)

    wvmr_1_ph_overlap = calc_overlap_function(wvmr_1_ph_mean, altitude, 300)
    wvmr_1_an_overlap = calc_overlap_function(wvmr_1_an_mean, altitude, 300)

    # make overlap factors as xarray, not bare numpy
    overlap_factor_ph = wvmr_1_ph_overlap
    overlap_factor_an = wvmr_1_an_overlap

    ##################################################################################
    # Calibration with sonde data when available
    ##################################################################################
    wvmr_flag = 'uncalibrated'

    # Apply inverse O(r) correction also in the uncalibrated case.
    wvmr_1_ph = apply_overlap_correction(wvmr_1_ph, overlap_factor_ph)
    wvmr_1_an = apply_overlap_correction(wvmr_1_an, overlap_factor_an)
    # propagate the std taking into account the overlap factor
    if wvmr_std_1_ph is None:
        wvmr_std_1_ph = xr.full_like(wvmr_1_ph, np.nan)

    if wvmr_std_1_an is None:
        wvmr_std_1_an = xr.full_like(wvmr_1_an, np.nan)
    wvmr_std_1_ph = apply_overlap_correction(wvmr_std_1_ph, overlap_factor_ph)
    wvmr_std_1_an = apply_overlap_correction(wvmr_std_1_an, overlap_factor_an)

    if data_prepro.attrs.get('Mol. Calc. Source') == 'sonde':
        sonde_MR = data_prepro['sonde_MR']

        df_calibration = pd.DataFrame({'altitude': altitude.values})
        df_calibration['lidar_MR_ph'] = (wvmr_1_ph.mean('time')).values
        df_calibration['lidar_MR_an'] = (wvmr_1_an.mean('time')).values
        df_calibration['sonde_MR'] = sonde_MR.values

        df_calibration = df_calibration[
            (df_calibration['altitude'] >= calRegions[0]) &
            (df_calibration['altitude'] <= calRegions[1])
        ]

        x_ph = smooth_data(df_calibration['lidar_MR_ph'], 21)
        x_an = smooth_data(df_calibration['lidar_MR_an'], 21)
        y    = df_calibration['sonde_MR']

        slope_ph, intercept_ph, r_value_ph, p_value_ph, std_err_ph = linregress(x_ph, y)
        fit_coeff_ph = _direct_fitting_coeff(df_calibration['sonde_MR'], df_calibration['lidar_MR_ph'])

        slope_an, intercept_an, r_value_an, p_value_an, std_err_an = linregress(x_an, y)
        fit_coeff_an = _direct_fitting_coeff(df_calibration['sonde_MR'], df_calibration['lidar_MR_an'])

        wvmr_1_ph = fit_coeff_ph * wvmr_1_ph
        wvmr_1_an = fit_coeff_an * wvmr_1_an
        # propagate the std taking into account the calibration factor
        if wvmr_std_1_ph is None:
            wvmr_std_1_ph = xr.full_like(wvmr_1_ph, np.nan)

        if wvmr_std_1_an is None:
            wvmr_std_1_an = xr.full_like(wvmr_1_an, np.nan)
        wvmr_std_1_ph = fit_coeff_ph * wvmr_std_1_ph
        wvmr_std_1_an = fit_coeff_an * wvmr_std_1_an
        wvmr_flag = 'calibrated'

    ##################################################################################
    # Debug before storing
    ##################################################################################
    _nan_report(wvmr_1_ph, "wvmr_1_ph before store")
    _nan_report(wvmr_1_an, "wvmr_1_an before store")
    _nan_report(wvmr_std_1_ph, "wvmr_std_1_ph before store")
    _nan_report(wvmr_std_1_an, "wvmr_std_1_an before store")

    print("Time coords equal:",
          np.array_equal(wvmr_1_ph.time.values, data_prepro_L1b.time.values))
    print("Altitude coords equal:",
          np.array_equal(wvmr_1_ph.altitude.values, data_prepro_L1b.altitude.values))

    ##################################################################################
    # Safer combine and store
    ##################################################################################
    modes = xr.DataArray(['analog', 'photon_counting'], dims='mode', name='mode')

    wvmr = xr.concat([wvmr_1_an, wvmr_1_ph], dim=modes).transpose('altitude', 'time', 'mode')
    wvmr.name = 'water_vapor_mixing_ratio'
    wvmr.attrs['description'] = f'Water Vapor Mixing Ratio for analog and photon counting modes. Status: {wvmr_flag}'
    wvmr.attrs['units'] = 'g/kg'
    # prepare the std dataarray
    wvmr_std = xr.concat([wvmr_std_1_an, wvmr_std_1_ph], dim=modes).transpose('altitude', 'time', 'mode')
    wvmr_std.name = 'water_vapor_mixing_ratio_std'
    wvmr_std.attrs['description'] = f'Standard Deviation of Water Vapor Mixing Ratio for analog and photon counting modes. Status: {wvmr_flag}'
    wvmr_std.attrs['units'] = 'g/kg'    

    # If shapes match but coords differ slightly, force coords to dataset coords
    if wvmr.sizes['altitude'] == data_prepro_L1b.sizes['altitude']:
        if not np.array_equal(wvmr.altitude.values, data_prepro_L1b.altitude.values):
            print("WARNING: altitude coords differ, forcing dataset altitude coords")
            wvmr = wvmr.assign_coords(altitude=data_prepro_L1b.altitude.values)

    if wvmr.sizes['time'] == data_prepro_L1b.sizes['time']:
        if not np.array_equal(wvmr.time.values, data_prepro_L1b.time.values):
            print("WARNING: time coords differ, forcing dataset time coords")
            wvmr = wvmr.assign_coords(time=data_prepro_L1b.time.values)

    data_prepro_L1b['water_vapor_mixing_ratio'] = wvmr
    data_prepro_L1b['water_vapor_mixing_ratio_std'] = wvmr_std

    _nan_report(data_prepro_L1b['water_vapor_mixing_ratio'], "stored water_vapor_mixing_ratio")
    _nan_report(data_prepro_L1b['water_vapor_mixing_ratio_std'], "stored water_vapor_mixing_ratio_std")
        
    return data_prepro_L1b

#------------------------------------------------------------------------------------------------------------------------
# Fluorescence products
#------------------------------------------------------------------------------------------------------------------------
def calc_GF_series(arrayBF, arrayBF_std, altiBF, arrayB, arrayB_std, altiB, use_gpu=True):
    if use_gpu:
        use_cupy = True
    else:
        use_cupy = False

    GF = []
    _std = []

    # Calculate fluorescence capacity for the entire dataset
    if use_cupy:
        altiBF = cp.array(altiBF)
        altiB = cp.array(altiB)
        arrayB = cp.array(arrayB)
        arrayB_std = cp.array(arrayB_std)

        # Interpolate using CuPy arrays
        beta = cp.asnumpy(calcInterp.interpolate(altiB, altiBF, arrayB))
        arrayB_std = cp.asnumpy(calcInterp.interpolate(altiB, altiBF, arrayB_std))
    else:
        # Use NumPy arrays and interpolate
        beta = np.array(calcInterp.interpolate(altiB, altiBF, arrayB))
        arrayB_std = np.array(calcInterp.interpolate(altiB, altiBF, arrayB_std))

    # Calculate _std
    # _std = _error.get_std(arrayBF_std, arrayB_std)

    # Calculate GF
    for (BF, BF_std, BR, BR_std) in zip(arrayBF, arrayBF_std, beta, arrayB_std):
        GF_val = (BF / BR)
        std_val = _error.multiply_divide_error(BF_std,BR_std,BF,BR)
        GF.append(GF_val)
        _std.append(std_val)

    # Convert CuPy arrays to NumPy arrays if used
    if use_cupy:
        GF = cp.asnumpy(cp.array(GF))
        _std = cp.asnumpy(cp.array(_std))

    return GF, _std


def calc_overlap(raman_signal: np.array, raman_beta: np.array, altitude: np.array, raman_T: float=1.,elastic_T: float=1.):
    temp_data = pd.DataFrame({"altitude": altitude, "sig_raman":raman_signal, "beta_raman": raman_beta})
    cal_data  = temp_data[(temp_data['altitude'] <= 500) & (temp_data['altitude']>=400)]
    calc_constant = cal_data['sig_raman'].mean() / (cal_data['beta_raman'].mean() * raman_T * elastic_T)

    temp_overlap = temp_data['sig_raman'] / (calc_constant * temp_data['beta_raman'] * raman_T * elastic_T)
    return temp_overlap

def calc_nitrogen_beta(n_density: np.array, sigma_R: float = 2.744 * (1e-30)) -> np.array:
    """
    Calculate the nitrogen Raman backscatter coefficient.
    
    Parameters:
    - n_density (float): Number density of nitrogen molecules in molecules/cm^3.
    - sigma_R (float): Differential cross-section for Raman scattering (usually in cm^2/molecule). 2.744 × 10−30 cm2 sr−1 (Venable et al., 2011)

    Returns:
    - float: Backscatter coefficient (usually in cm^-1/sr).
    """
    return n_density * sigma_R

class calc_intensive_parameters:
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
    

class calibration:
    def calc_transmission(self, arrayAltitude, arrayExtCoeff):
        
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

def calc_att_mol_beta(mol_beta, transmission):
    """
    Calculate the molecular attenuation coefficient and the molecular backscatter coefficient.
    Args:
        mol_beta (array): Molecular backscatter coefficient.
        transmission (array): Transmission coefficient.
        altitude (array): Altitude values.
    Returns:
        molecular attenuated backscatter coefficient (array): Molecular attenuated backscatter coefficient.
    """
    # Calculate the molecular attenuation coefficient
    mol_att_beta = mol_beta * transmission**2
    return mol_att_beta
    
def calc_att_beta_molecular_v1(beta_m_array, alpha_m_array, altitude_n_array):
    """
    Calculate the attenuated molecular backscatter coefficients.
    """
    beta_m = beta_m_array
    alpha_m = alpha_m_array
    # Calculate the cumulative integral of alpha_m
    cum_alpha_m = cumtrapz(alpha_m, x=altitude_n_array, initial=0)
    # Calculate the molecular backscatter coefficient
    att_beta_m = beta_m * np.exp(-2 * cum_alpha_m)
    return att_beta_m


#######################################################################################################################################    
# class rayleigh_fit_chain:
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
#######################################################################################################################################
# fitting function based on the ATLAS algorithm
def crc_check(coef, rerr, mtmp, crc_fac, crc_lim, cross_check_type, cross_check_crit):
    
    mcrc = np.zeros(coef.shape, dtype = bool)

    if not np.isfinite(crc_lim): 
        for i in range(coef.shape[0]):
            for j in range(coef.shape[1]): 
                if mtmp[i,j] == True:
                    if cross_check_type == 'back':
                        slicer = slice(None,j)
                    elif cross_check_type == 'forth':
                        slicer = slice(j,None)
                    elif cross_check_type == 'both':
                        slicer = slice(None,None)
                    else:
                        raise Exception(f"-- Error: The provided cross_check_type {cross_check_type} is wrong. Please select one of: back, forth, both")

                    if cross_check_crit == 'min':
                        crit = (coef[i,slicer] - coef[i,j]) / coef[i,j] <= crc_fac * rerr[i,slicer]
                    elif cross_check_type == 'max':
                        crit = (coef[i,slicer] - coef[i,j]) / coef[i,j] >= crc_fac * rerr[i,slicer]
                    elif cross_check_type == 'both':
                        crit = np.abs((coef[i,slicer] - coef[i,j]) / coef[i,j]) <= crc_fac * rerr[i,slicer]
                    else:
                        raise Exception(f"-- Error: The provided cross_check_crit {cross_check_crit} is wrong. Please select one of: min, max, both")

                    mcrc[i,j] = (crit[mtmp[i,slicer]]).all()

    else:
        for i in range(coef.shape[0]):
            for j in range(coef.shape[1]): 
                if mtmp[i,j] == True:
                    if cross_check_type == 'back':
                        slicer = slice(None,j)
                    elif cross_check_type == 'forth':
                        slicer = slice(j,None)
                    elif cross_check_type == 'both':
                        slicer = slice(None,None)
                    else:
                        raise Exception(f"-- Error: The provided cross_check_type {cross_check_type} is wrong. Please select one of: back, forth, both")

                    if cross_check_crit == 'min':
                        crit = (coef[i,slicer] - coef[i,j]) / coef[i,j] <= crc_lim
                    elif cross_check_type == 'max':
                        crit = (coef[i,slicer] - coef[i,j]) / coef[i,j] >= crc_lim
                    elif cross_check_type == 'both':
                        crit = np.abs((coef[i,slicer] - coef[i,j]) / coef[i,j]) <= np.abs(crc_lim)
                    else:
                        raise Exception(f"-- Error: The provided cross_check_crit {cross_check_crit} is wrong. Please select one of: min, max, both")

                    mcrc[i,j] = (crit[mtmp[i,slicer]]).all()
                    
    return(mcrc)         

def tmp_mask(mder, msec, mshp, msem, cross_check_all_points,
            cancel_sem, cancel_der, cancel_sec,
            cancel_shp):

    if not cancel_sem:
        crit_sem = (msem == True)
    else:
        crit_sem = np.ones(msem.shape, dtype = bool)
        
    if not cancel_der:
        crit_der = (mder == True)
    else:
        crit_der = np.ones(mder.shape, dtype = bool)
        
    if not cancel_sec:
        crit_sec = (msec == True)
    else:
        crit_sec = np.ones(msec.shape, dtype = bool)
        
    if not cancel_shp:
        crit_shp = (mshp == True)
    else:
        crit_shp = np.ones(mshp.shape, dtype = bool)

    if cross_check_all_points:
        mtmp = np.ones(mder.shape, dtype = bool)
    else:
        mtmp = \
            (crit_sem) & (crit_der) & (crit_sec) & (crit_shp)
    
    return(mtmp)

def fit_mask(msem, mder, msec, mshp, mcrc,
            cancel_sem, cancel_der, cancel_sec,
            cancel_shp, cancel_crc):

    if not cancel_sem:
        crit_sem = (msem == True)
    else:
        crit_sem = np.ones(msem.shape, dtype = bool)
        
    if not cancel_der:
        crit_der = (mder == True)
    else:
        crit_der = np.ones(mder.shape, dtype = bool)
        
    if not cancel_sec:
        crit_sec = (msec == True)
    else:
        crit_sec = np.ones(msec.shape, dtype = bool)
        
    if not cancel_shp:
        crit_shp = (mshp == True)
    else:
        crit_shp = np.ones(mshp.shape, dtype = bool)
        
    if not cancel_crc:
        crit_crc = (mcrc == True)
    else:
        crit_crc = np.ones(mcrc.shape, dtype = bool)
        
    mfit = (crit_sem) & (crit_der) & (crit_sec) & (crit_shp) & (crit_crc)
    
    return(mfit)

def scan(mfit, dflt_region, auto_fit, prefered_range = 'far'):
    
    lower_limit = mfit.lower_limit.values
    
    window = mfit.window.values
        
    if auto_fit == True and mfit.any():    
    
        ulim = np.nan * mfit.copy()
    
        if prefered_range == 'far':
            for i in range(ulim.window.size):
                ulim[i,:] = lower_limit + window[i]
            ulim = ulim.where(mfit == True)
            idx = ulim.argmax(dim = ('window', 'lower_limit'))
            
        elif prefered_range == 'near':
            for i in range(ulim.window.size):
                ulim[i,:] = lower_limit - window[i]
            ulim = ulim.where(mfit == True)
            idx = ulim.argmin(dim = ('window', 'lower_limit'))
            
        else:
            raise Exception(f"-- Error: The provided prefered_range {prefered_range} is wrong. Select one of: near, far")
        
        fit = True
        
        norm_region = [lower_limit[idx['lower_limit']], 
                    lower_limit[idx['lower_limit']] + window[idx['window']]] 
        
    else:
        
        if not mfit.any():

            print("-- Warning: The normalization region could not be automatically retrieved")
        
        idx_lower_limit = \
            np.argmin(np.abs(lower_limit - dflt_region[0]))

        idx_window = \
            np.argmin(np.abs(window - dflt_region[1] + dflt_region[0]))
        
        idx = dict(window = idx_window, lower_limit = idx_lower_limit)
        
        fit = False

        norm_region = dflt_region
    
    
    return(norm_region, idx, fit)  

def curve_fit_stats(y1, y2, x, min_win, max_win, step, llim, ulim, 
        cross_check_type = 'back', cross_check_crit = 'min', cross_check_all_points = True, 
        rsem_lim = 0.02, der_fac = 1., shp_lim = 0.05, crc_lim = np.nan, crc_fac = 1., 
        cancel_sem = False, cancel_der = False, cancel_sec = False,
        cancel_shp = False, cancel_crc = False):
    """
    Calculate the statistics for the fit of the lidar signal to the molecular backscatter coefficient.
    coefficients is simple the ratio of the mean of the two signals.
    The function calculates the standard error, derivative, second derivative, Shapiro-Wilkinson test, and CRC check.
    The function also applies masks based on the calculated statistics and the provided limits.
    The function returns the standard error, derivative, second derivative, Shapiro-Wilkinson test, and CRC check masks.
    The function also applies a cross-check based on the provided parameters.
    The function uses the scipy library for linear regression and Shapiro-Wilkinson test.
    Args:       
        y1 (array): lidar signal rcs
        y2 (array): attenuated molecular backscatter coefficient.
        x (array): X-axis data array.
        min_win (float): Minimum window size.
        max_win (float): Maximum window size.
        step (float): Step size for the window.
        llim (float): Lower limit for the x-axis.
        ulim (float): Upper limit for the x-axis.
        cross_check_type (str): Type of cross-check ('back' or 'forward').
        cross_check_crit (str): Criterion for cross-check ('min' or 'max').
        cross_check_all_points (bool): Whether to check all points or not.
        rsem_lim (float): Limit for the standard error mask.
        der_fac (float): Factor for the derivative mask.
        shp_lim (float): Limit for the Shapiro-Wilkinson test.
        crc_lim (float): Limit for the CRC check.
        crc_fac (float): Factor for the CRC check.
        cancel_sem (bool): Whether to cancel SEM or not.
        cancel_der (bool): Whether to cancel DER or not.
        cancel_sec (bool): Whether to cancel SEC or not.
        cancel_shp (bool): Whether to cancel SHP or not.
        cancel_crc (bool): Whether to cancel CRC or not.
    Returns:
        rsem (array): Standard error array.
        nder (array): Derivative array.
        msem (array): Standard error mask.
        mder (array): Derivative mask.
        msec (array): Second derivative mask.
        mshp (array): Shapiro-Wilkinson test mask.
        mcrc (array): CRC check mask.
    """
    
    
    edg = np.arange(llim - step / 2., ulim + step / 2., step)
    
    win = np.arange(min_win, max_win + step, step)
    
    nder = np.nan * np.zeros((win.size,edg.size))
    rerr = np.nan * np.zeros((win.size,edg.size))
    rsem = np.nan * np.zeros((win.size,edg.size))
    mder = np.nan * np.zeros((win.size,edg.size), dtype = bool)
    msec = np.nan * np.zeros((win.size,edg.size), dtype = bool)
    mshp = np.nan * np.zeros((win.size,edg.size), dtype = bool)
    coef = np.nan * np.zeros((win.size,edg.size))
    
    for i in range(win.size):
    
        for j in range(edg.size):
    
            mask_x = (x >= edg[j]) & (x < edg[j] + win[i])
            
            # mask_x_lh = (x >= edg[j]) & (x < edg[j] + win[i] / 2.)

            # mask_x_uh = (x >= edg[j] + win[i] / 2.) & (x < edg[j] + win[i])
            
            y1_sel = y1[mask_x]

            y2_sel = y2[mask_x]
            
            # The normalization coefficient 
            coef[i,j] = np.mean(y2_sel) / np.mean(y1_sel)
            
            # Calculate the residual from the molecular atmosphere
            res_sel = coef[i,j] * y1_sel - y2_sel
            
            x_sel = x[mask_x]
            
            hbin = int(x_sel.size / 2.)
            
            try:
                fit = linregress(x=x_sel, y=res_sel)
                fit_lh = linregress(x=x_sel[:hbin], y=res_sel[:hbin])
                fit_uh = linregress(x=x_sel[hbin:], y=res_sel[hbin:])
            except Exception as e:
                print(f"ValueError: Unable to fit data for window {i}, lower limit {j}\n{e}, x_sel: {x_sel}, y1_sel: {y1_sel}, y2_sel: {y2_sel}")
                continue
            # Calculate the relative signal standar error derivative
            nder[i,j] = fit[0] / fit[4]
            
            # # Calculate the derivative mask (pval < 0.05 means the slope is significant)
            # mder[i,j] = fit[3] > der_lim

            # # Check if the derivatives inside the 2 halves of the window are aslo not significant
            # msec[i,j] = (fit_lh[3] > der_lim) & (fit_uh[3] > der_lim)
            

            # Calculate the derivative mask (pval < 0.05 means the slope is significant)
            mder[i,j] = np.abs(fit[0] / fit[4]) <= der_fac

            # Check if the derivatives inside the 2 halves of the window are aslo not significant
            msec[i,j] = np.abs(fit_lh[0] - fit_uh[0]) / (fit_lh[4] + fit_uh[4]) <= der_fac
            
            # Calculate the standard error
            rsem[i,j] = np.nanstd(res_sel) / np.sqrt(res_sel.size) / np.nanmean(y2_sel)
            
            # Calculate the mean derivative
            rerr[i,j] = np.nanstd(y1_sel) / np.sqrt(res_sel.size) / np.nanmean(y1_sel)

            # Calculate the p value of the Saphiro-Wilkinson test (<0.05 means not normal)
            mshp[i,j] = shapiro(res_sel)[1] > shp_lim

    # Calculate the standard error mask
    msem = (rsem <= rsem_lim)
    
    mtmp = tmp_mask(msem = msem, mder = mder, msec = msec, mshp = mshp,
                    cross_check_all_points = cross_check_all_points,
                    cancel_sem = cancel_sem, 
                    cancel_der = cancel_der, 
                    cancel_sec = cancel_sec,
                    cancel_shp = cancel_shp)
    
    mcrc = crc_check(coef = coef, rerr = rerr, mtmp = mtmp, 
                    crc_fac = crc_fac, crc_lim = crc_lim, 
                    cross_check_type = cross_check_type,
                    cross_check_crit = cross_check_crit)
    
    mfit = fit_mask(msem = msem, mder = mder, msec = msec, mshp = mshp, mcrc = mcrc,
                    cancel_sem = cancel_sem, 
                    cancel_der = cancel_der, 
                    cancel_sec = cancel_sec,
                    cancel_shp = cancel_shp, 
                    cancel_crc = cancel_crc)
        
    rsem = xr.DataArray(rsem, dims = ['window', 'lower_limit'],
                        coords = [win, edg])    
        
    nder = xr.DataArray(nder, dims = ['window', 'lower_limit'],
                        coords = [win, edg])
    
    msem = xr.DataArray(msem, dims = ['window', 'lower_limit'],
                        coords = [win, edg])
        
    mder = xr.DataArray(mder, dims = ['window', 'lower_limit'],
                        coords = [win, edg])

    msec = xr.DataArray(msec, dims = ['window', 'lower_limit'],
                        coords = [win, edg])
    
    mshp = xr.DataArray(mshp, dims = ['window', 'lower_limit'],
                        coords = [win, edg])

    mcrc = xr.DataArray(mcrc, dims = ['window', 'lower_limit'],
                        coords = [win, edg])
    
    mfit = xr.DataArray(mfit, dims = ['window', 'lower_limit'],
                        coords = [win, edg])
    
    coef = xr.DataArray(coef, dims = ['window', 'lower_limit'],
                        coords = [win, edg])
    
    return(rsem, nder, mfit, msem, mder, msec, mshp, mcrc, coef)


def plot_fit_stats(rsem, nder, msem, mder, msec, mshp, mcrc, mfit, llmin = 0.5, ulim = 14.0, min_win=0.5, max_win=4.0):
    """
    Plot the fit statistics.
    Args:
        rsem (array): Standard error array.
        nder (array): Derivative array.
        msem (array): Standard error mask.
        mder (array): Derivative mask.
        msec (array): Second derivative mask.
        mshp (array): Shapiro-Wilkinson test mask.
        mcrc (array): CRC check mask.
        mfit (array): Fit mask.
        llmin (float): Minimum lower limit for the x-axis.
        ulim (float): Upper limit for the x-axis.
    """
    fig, axs = plt.subplots(4, 2, figsize=(12, 10), sharex=True, sharey=True)
    # build a simple green→red cmap
    green_red = LinearSegmentedColormap.from_list(
        'GreenRed', 
        ['green','red']
    )
    red_green = LinearSegmentedColormap.from_list(
        'RedGreen', 
        ['red','green']
    )
    # rsem colormap
    pcm0 = axs[0, 0].pcolormesh(rsem.lower_limit, rsem.window, rsem, shading='auto', cmap=green_red)
    axs[0, 0].set_ylabel('window')
    axs[0, 0].set_title('Standard Error (rsem)')
    fig.colorbar(pcm0, ax=axs[0, 0], label='rsem')

    # nder colormap
    pcm1 = axs[0, 1].pcolormesh(nder.lower_limit, nder.window, nder, shading='auto', cmap=green_red)
    axs[0, 1].set_title('Normalized Derivative (nder)')
    fig.colorbar(pcm1, ax=axs[0, 1], label='nder')

    # msem colormap
    data = msem.astype(int)    # False→0, True→1
    pcm2 = axs[1, 0].pcolormesh(msem.lower_limit, msem.window, data, vmin=0, vmax=1,  shading='auto', cmap=red_green)
    axs[1, 0].set_ylabel('window')
    axs[1, 0].set_title('Standard Error Mask (msem)')
    fig.colorbar(pcm2, ax=axs[1, 0], ticks=[0, 1], label='msem')

    # mder colormap
    pcm3 = axs[1, 1].pcolormesh(mder.lower_limit, mder.window, mder, shading='auto', cmap=red_green)
    axs[1, 1].set_title('Derivative Mask (mder)')
    fig.colorbar(pcm3, ax=axs[1, 1], label='mder')
    # msec colormap
    pcm4 = axs[2, 0].pcolormesh(msec.lower_limit, msec.window, msec, shading='auto', cmap=red_green)
    axs[2, 0].set_title('Second Derivative Mask (msec)')
    fig.colorbar(pcm4, ax=axs[2, 0], label='msec')
    # mshp colormap
    data = mshp.astype(int)    # False→0, True→1
    pcm5 = axs[2, 1].pcolormesh(mshp.lower_limit, mshp.window, data, vmin=0, vmax=1, shading='auto', cmap=red_green)
    axs[2, 1].set_title('Shapiro-Wilkinson Test Mask (mshp)')
    fig.colorbar(pcm5, ax=axs[2, 1], label='mshp')
    # mcrc colormap
    data = mcrc.astype(int)    # False→0, True→1
    pcm6 = axs[3, 0].pcolormesh(mcrc.lower_limit, mcrc.window, data, vmin=0, vmax=1, shading='auto', cmap=red_green)
    axs[3, 0].set_xlabel('lower_limit')
    axs[3, 0].set_ylabel('window')
    axs[3, 0].set_title('CRC Check Mask (mcrc)')
    fig.colorbar(pcm6, ax=axs[3, 0], label='mcrc')
    # mfit colormap
    data = mfit.astype(int)    # False→0, True→1
    pcm7 = axs[3, 1].pcolormesh(mfit.lower_limit, mfit.window, data, vmin=0, vmax=1, shading='auto', cmap=red_green)
    axs[3, 1].set_xlabel('lower_limit')
    axs[3, 1].set_title('Fit Mask (mfit)')
    fig.colorbar(pcm7, ax=axs[3, 1], label='mfit')
    # Set the same color scale for all subplots
    for ax in axs.flat:
        ax.label_outer()
        ax.set_xlim(llmin, ulim)
        if min_win is not None: ax.set_ylim(min_win, max_win)
        else: ax.set_ylim(0, 4)
        # ax.set_aspect('equal')
        ax.grid(True, which='both', linestyle='--', linewidth=0.5)
        ax.minorticks_on()


    plt.tight_layout()
    plt.show()
    plt.close()
    
# create a def main for calculating the cfit_rcs for all channel and save the coefficients into the preprocessed data
def start_rayleigh_cfit(preperocessed_data, ch_idx=0, glued_signal=False, custom_norm_region=None, showPlot=False, debug=False):
        """
        Calculate the cfit_rcs for all channels and save the coefficients into the preprocessed data.
        This function is used to calculate the cfit_rcs for all channels and save the coefficients into the preprocessed data.
        The function uses the curve_fit_stats function to calculate the fit statistics and the scan function to find the best fit.

        Args:
            preperocessed_data (xarray.Dataset): The preprocessed data containing the lidar signal and molecular coefficients.
            ch_idx (int): The index of the channel to be processed.
        """
        # Load the data
        if glued_signal == False:
            ch_name         = preperocessed_data['channel_str'].values[ch_idx]
            print('Processing non-glued signal channel:', ch_name)
            wv = int(ch_name.split('_')[0])
            rcs_sig = preperocessed_data['range_corrected_signal'].sel(channel=ch_idx).mean(dim='time').values
            rcs_sig = dynamic_MA(rcs_sig, 11, 400, 3)
        else:
            ch_name         = preperocessed_data['channel_glued'].values[ch_idx]
            print('Processing glued signal channel:', ch_name)
            wv = int(ch_name.split('_')[0])
            rcs_sig = preperocessed_data['glued_rcs'].sel(channel_glued=ch_name)
            rcs_sig = dynamic_MA(np.array(rcs_sig), 11, 400, 3)
            # rcs_T   = rcs_sig*(mol_tra**2) # rcs corrected by molecular transmission  --> ?
        # sys.exit()
        rcs_alt  = preperocessed_data['altitude'].values
        mol_sca  = preperocessed_data['molecular_scattering_coefficients'].sel(wavelength=wv)
        mol_tra  = preperocessed_data['molecular_transmission'].sel(wavelength=wv)
        att_mol_beta = calc_att_mol_beta(mol_sca, mol_tra)
        y1=np.array(dynamic_MA(rcs_sig, 11, 100, 3)).copy()  # defaulty as exponetial during fitting
        y2=np.array(att_mol_beta).copy()
        # Calculate the fit statistics
        llim = 0.5
        ulim = 14.0
        min_win = 1.0
        max_win = 4.0
        rsem_lim = 0.02

        rsem, nder, mfit, msem, mder, msec, mshp, mcrc, coef = curve_fit_stats(
            y1=y1,
            y2=y2,
            x=rcs_alt.copy() * 1e-3,
            min_win=min_win,
            max_win=max_win,
            step=0.1,
            llim=llim,
            ulim=ulim,
            rsem_lim=rsem_lim
        )

        # Plot the fit statistics
        if debug:    plot_fit_stats(rsem, nder, msem, mder, msec, mshp, mcrc, mfit, llmin=llim, ulim=ulim, min_win=min_win, max_win=max_win)
        

        # Find the best fit
        if custom_norm_region is not None:
            dflt_region = custom_norm_region
        else:
            if 'an' in ch_name: dflt_region = [3.5, 4.5]
            elif 'ph' in ch_name: dflt_region = [8.5, 9.5]
            else: dflt_region = [8.5, 9.5]
        auto_fit = True
        norm_region, idx, fit = scan(mfit, dflt_region, auto_fit)

        # Calculate the cfit_rcs
        cfit_coef = coef[idx['window']][idx['lower_limit']].values
        cfit_rcs =  cfit_coef * y1
        if showPlot:
            # plot the results
            fig = plt.figure(figsize=(8, 3))
            gs = GridSpec(1, 2, width_ratios=[3, 1], figure=fig)
            axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1], sharex=fig.axes[0])]
            axs[0].plot(rcs_alt * 1e-3, cfit_rcs, label='cfit_rcs')
            # slope, intercept = calc_linregress_v2(smooth_data(rcs_sig, 21), att_mol_beta, rcs_alt, calRanges=calRegions)
            # lfit_rcs = slope * rcs_sig + intercept
            # axs[0].plot(rcs_alt*1e-3, lfit_rcs, label='rcs (lin. fit)')
            axs[0].plot(rcs_alt*1e-3, att_mol_beta, label='attenuated molecular backscatter coeff.')
            # axs[0].plot(rcs_alt*1e-3, mol_sca, label='molecular scattering coeff.')
            axs[0].axvline(x=norm_region[0], color='r', linestyle='--')
            axs[0].axvline(x=norm_region[1], color='r', linestyle='--')
            axs[0].set_ylim(np.min(att_mol_beta) / 1.5)
            axs[0].set_xlim(rcs_alt[0]*1e-3, rcs_alt[-1]*1e-3)
            axs[0].grid(True, which='both', linestyle='--', linewidth=0.5)
            axs[0].minorticks_on()
            axs[0].legend()
            axs[0].set_yscale('log')
            axs[0].set_ylabel('Signal [a.u.]')
            axs[0].set_title('Rayleigh Fit channel: ' + ch_name)

            # Difference plot
            axs[1].plot(rcs_alt*1e-3, cfit_rcs - att_mol_beta, label='cfit_rcs - att_mol_beta')
            # axs[1].plot(rcs_alt*1e-3, lfit_rcs - att_mol_beta, label='lfit_rcs - att_mol_beta')
            axs[1].axhline(0, color='k', linestyle='--', linewidth=1)
            axs[1].axvline(x=norm_region[0], color='r', linestyle='--')
            axs[1].axvline(x=norm_region[1], color='r', linestyle='--')
            axs[1].grid(True, which='both', linestyle='--', linewidth=0.5)
            axs[1].minorticks_on()
            axs[1].legend()
            axs[1].set_ylabel('Difference')
            axs[1].set_title('Difference')
            axs[1].set_ylim(-1e-6, 1e-6)

            for ax in axs:
                ax.set_xlabel('Altitude [km]')

            plt.tight_layout()
            plt.show()
            plt.close()
        
        
        return cfit_rcs, cfit_coef, fit
        
        

#######################################################################################################################################

def calc_vol_depol_v0(data_prepro, wv=355, p_channel_id='0355_p_ph', s_channel_id='0355_s_ph', normalize=False, reference_range = [8000, 9000], n_=1, glued=False, correct_with_C_=False, pshow=False):
    """
    Calcaulate the depolarizatin ratio at a given channel, and normalize it at reference range.
    if correct_with_C_ is True, the volume depolarization ratio is calculated with rcs / factor C_.
    if n_ == 1, the module will only calculate real volumne depolarization ratio.
    if n_ is given, the module will calculate the calibrated depolarization ratio.
    """

    
    if glued:
        print('Glued channels are used')
        if len(s_channel_id) > 6:
            s_channel_id = s_channel_id[:-3]
            p_channel_id = p_channel_id[:-3]
        rcs_prepro_s = data_prepro.glued_rcs.sel(channel_glued=s_channel_id)
        rcs_prepro_p = data_prepro.glued_rcs.sel(channel_glued=p_channel_id)
    else:
        p_channel_id = int(data_prepro.channel_str.to_index().get_loc(p_channel_id))
        s_channel_id = int(data_prepro.channel_str.to_index().get_loc(s_channel_id))
        rcs_prepro_s = savgol_filter(data_prepro.range_corrected_signal.sel(channel=s_channel_id).mean(dim='time').values, 42, 2)
        rcs_prepro_p = savgol_filter(data_prepro.range_corrected_signal.sel(channel=p_channel_id).mean(dim='time').values, 42, 2)
    if correct_with_C_: 
        rcs_prepro_s = rcs_prepro_s# / data_prepro.instrumental_factor.sel(channel=s_channel_id).values
        rcs_prepro_p = rcs_prepro_p# / data_prepro.instrumental_factor.sel(channel=p_channel_id).values
    # aslAltitude = data_prepro.altitude.values + data_prepro.Altitude_meter_asl  # correction to the a.s.l
    # get constant depol factor from reference height
    altitude_range = (data_prepro.altitude >= reference_range[0]) & (data_prepro.altitude <= reference_range[1])
    rcs_prepro_s_avg = rcs_prepro_s[altitude_range].mean()
    rcs_prepro_p_avg = rcs_prepro_p[altitude_range].mean()
    
    # equation for calculating volume depolarization ratio        
    # contant_depol = 0.0143 * (rcs_prepro_p_avg + rcs_prepro_s_avg) / rcs_prepro_s_avg   # need to be aupdated with calculated based on the depol calibration 
    contant_depol = 1/n_   # taken from CARS report -->if this is included, then it will be calibrated depolarization
    # --> double check the equation, one reference say P_s/P_p, another says P_R/P_T, which are for reflected and transmitted, which is differenct for emoral
    vol_depol = contant_depol * ((rcs_prepro_s) / (rcs_prepro_p))      
    vol_depol = savgol_filter(vol_depol, 42, 2)  
    # vol_depol = contant_depol * ((rcs_prepro_p) / (rcs_prepro_s))  
    vol_depol[(vol_depol > 100) | (vol_depol < 0)] = np.nan
    # vol_depol[(vol_depol > 1) | (vol_depol < 0)] = np.nan
    vol_depol[:20] = np.nan
    # normalize depolarization ratio
    if normalize:
        if wv == 355: norm_val = 0.8
        elif wv == 532: norm_val = 0.53
        test_signal = vol_depol[altitude_range]
        vol_depol = normalize_depol(norm_val=norm_val,depol_array=vol_depol,depol_norm_region=test_signal)
    if pshow:
        fig, axs = plt.subplots(2, 1, figsize=(15, 5), sharex=True)
        axs[0].plot( data_prepro.altitude.values, savgol_filter(rcs_prepro_s, 21, 3),label='s-channel')
        axs[0].plot( data_prepro.altitude.values, savgol_filter(rcs_prepro_p, 21, 3),label='p-channel')
        axs[0].axvline(x=reference_range[0], color='r', linestyle='--', label='normalization range')
        axs[0].axvline(x=reference_range[1], color='r', linestyle='--')
        axs[1].axhline(y=0, color='black', linestyle='--', label='constant depolarization ratio')
        axs[0].set_ylabel('range-corrected signal [a.u]')
        axs[1].set_xlabel('Altitude (m)')
        axs[0].legend(loc='upper right')
        axs[1].plot(data_prepro.altitude.values, vol_depol)
        # axs[1].set_xlim(0, 0.1)
        axs[1].set_ylabel('Volume depolarization ratio')
        for ax in axs:
            ax.set_ylim(bottom=0)
            ax.set_xlim(left=0, right=data_prepro.altitude.values[-1])
            ax.grid(True)
            # ax.invert_yaxis()
        fig.suptitle('Range-corrected signal and volume depolarization ratio of depolarization channels')
        fig.tight_layout()
        plt.show()
        plt.close()
    return vol_depol
def calc_instrumental_factor_v0(altitudeArray, rcs_array, parBeta, molBeta, overlapFunction, parAlpha, molAlpha):
    C_ = (rcs_array)/((parBeta+molBeta)*overlapFunction) * np.exp(2*calcAtmo.calc_integral(altitudeArray, parAlpha+molAlpha))
    return C_

# Select the range_corrected_signal for channel 0 and average over time
def fill_in_instrumental_factor_all_channels_v0(data_prepro, calibration_range=[6000, 8000], glued=False, debug=False):
    # calculate and fill dataset with instrumental factor values
    if glued:
        print('Glued channels are used')
        for ch_id in data_prepro.channel_glued:
            rcs_355p_ph = data_prepro.glued_rcs.sel(channel_glued=ch_id)
            ch_name = str(ch_id.values)
            if debug: print(ch_name, type(ch_name))
            wv = int(ch_name.split('_')[0])
            rcs_altitude = data_prepro.altitude.values
            # Extract molecular extinction coefficients (molAlpha) and molecular scattering coefficients (molBeta) from the dataset
            molAlpha = data_prepro.molecular_extinction_coefficients.sel(wavelength=wv)
            molBeta = data_prepro.molecular_scattering_coefficients.sel(wavelength=wv)

            O_ = calc_overlap_function(rcs_355p_ph, rcs_altitude)
            C_ = calc_instrumental_factor(rcs_altitude, rcs_355p_ph, 0.02*molBeta, molBeta, O_, 0.02*molAlpha, molAlpha)
            # C_.plot()
            
            # Define the altitude range for averaging
            calibration_range = calibration_range
            altitude_range = (C_.altitude >= calibration_range[0]) & (C_.altitude <= calibration_range[1])

            # Calculate the mean and standard deviation within the specified range
            C_mean = C_.where(altitude_range, drop=True).mean().values
            C_std = C_.where(altitude_range, drop=True).std().values
            # Add C_mean and C_std to data_prepro as new variables
            if 'instrumental_factor_glued' not in data_prepro:
                data_prepro['instrumental_factor_glued'] = (('channel_glued'), np.full(data_prepro.dims['channel_glued'], np.nan))
                data_prepro['instrumental_factor_glued_std'] = (('channel_glued'), np.full(data_prepro.dims['channel_glued'], np.nan))

            data_prepro['instrumental_factor_glued'].loc[{'channel_glued': ch_id}] = C_mean
            data_prepro['instrumental_factor_glued_std'].loc[{'channel_glued': ch_id}] = C_std

            # Add descriptions to the new variables            
            data_prepro[f'instrumental_factor_glued'].attrs['description'] = f'Calculated instrumental factor based on the calc_instrumental_factor function, averaged over {calibration_range[0]}-{calibration_range[1]}m calibration range'
            data_prepro[f'instrumental_factor_glued_std'].attrs['description'] = f'Standard deviation of the calculated instrumental factor, averaged over {calibration_range[0]}-{calibration_range[1]}m calibration range'
    else:
        for ch_id in data_prepro.channel:
            rcs_355p_ph = data_prepro.range_corrected_signal.sel(channel=ch_id).mean(dim='time')
            ch_name = str(data_prepro.channel_str.sel(channel=ch_id).values)
            wv = int(ch_name.split('_')[0])
            rcs_altitude = data_prepro.altitude.values
            # Extract molecular extinction coefficients (molAlpha) and molecular scattering coefficients (molBeta) from the dataset
            molAlpha = data_prepro.molecular_extinction_coefficients.sel(wavelength=wv)
            molBeta = data_prepro.molecular_scattering_coefficients.sel(wavelength=wv)

            O_ = calc_overlap_function(rcs_355p_ph, rcs_altitude)
            C_ = calc_instrumental_factor(rcs_altitude, rcs_355p_ph, 0.02*molBeta, molBeta, O_, 0.02*molAlpha, molAlpha)
            # C_.plot()
            
            # Define the altitude range for averaging
            calibration_range = calibration_range
            altitude_range = (C_.altitude >= calibration_range[0]) & (C_.altitude <= calibration_range[1])

            # Calculate the mean and standard deviation within the specified range
            C_mean = C_.where(altitude_range, drop=True).mean().values
            C_std = C_.where(altitude_range, drop=True).std().values
            # Add C_mean and C_std to data_prepro as new variables
            if 'instrumental_factor' not in data_prepro:
                data_prepro['instrumental_factor'] = (('channel'), np.full(data_prepro.dims['channel'], np.nan))
                data_prepro['instrumental_factor_std'] = (('channel'), np.full(data_prepro.dims['channel'], np.nan))

            data_prepro['instrumental_factor'].loc[{'channel': ch_id}] = C_mean
            data_prepro['instrumental_factor_std'].loc[{'channel': ch_id}] = C_std

            # Add descriptions to the new variables
            
            data_prepro[f'instrumental_factor'].attrs['description'] = f'Calculated instrumental factor based on the calc_instrumental_factor function, averaged over {calibration_range[0]}-{calibration_range[1]}m calibration range'
            data_prepro[f'instrumental_factor_std'].attrs['description'] = f'Standard deviation of the calculated instrumental factor, averaged over {calibration_range[0]}-{calibration_range[1]}m calibration range'
            # print(ch_name)
            # print(f"Mean C_ value between 6000-8000m: {C_mean}")
            # print(f"Standard deviation of C_ value between 6000-8000m: {C_std}")
    return data_prepro


def calc_lidar_constant(wavelength, rcs, beta_mol, beta_part, alpha_mol, alpha_part, altitude, overlap_fuction=1):
    """
    Calculate the Lidar constant. based on wang et al., 2020 and Engelmann et al., 2016.

    Parameters:
    wavelength : float
        Wavelength in nm.
    rcs : float
        Range-corrected signal (RCS).
    beta_mol : float
        Molecular backscatter coefficient.
    beta_part : float
        Particle backscatter coefficient.
    alpha_mol : float
        Molecular extinction coefficient.
    alpha_part : float
        Particle extinction coefficient.
    altitude : float
        Altitude in meters.

    Returns:
    Lidar constant : float
        The calculated Lidar constant.
    """
    # term 1
    numerator_term = rcs
    denominator_term = (beta_mol + beta_part) * overlap_fuction
    term_1 = numerator_term / denominator_term
    # term 2
    term_2 = np.exp(2 * np.cumsum((alpha_mol + alpha_part) * np.gradient(altitude)))
    
    lidar_constant = term_1 * term_2

    return lidar_constant    

def calc_quasi_beta_part_star_v1(att_beta_part, alpha_mol, beta_mol, altitude):
    """
    Calculate the quasi_star-particle backscatter coefficient.
    based on  H.Baarset.al:Aerosoltypingbylidar and wang et al. 2020
    https://amt.copernicus.org/articles/10/3175/2017/amt-10-3175-2017.pdf

    Parameters:
    att_beta_part : float
        Attenuated particle backscatter coefficient.
    alpha_mol : float
        Molecular extinction coefficient.
    beta_mol : float
        Molecular backscatter coefficient.
    altitude : float
        Altitude in meters.

    Returns:
    Quasi-particle backscatter coefficient : float
        The calculated quasi-particle backscatter coefficient.
    """
    exp_term = np.exp(2 * np.cumsum(alpha_mol * np.gradient(altitude)))
    quasi_beta_part = (att_beta_part * exp_term) - beta_mol
    return quasi_beta_part

def calc_quasi_alpha_part_v0(quasi_beta_star, lidar_ratio = 55):
    """
    Calculate the quasi-particle extinction coefficient.
    Parameters:
    quasi_beta_star : float
        Quasi-particle backscatter coefficient.
    lidar_ratio : float
        Lidar ratio in sr (55 for 532nm).
        
    """
    quasi_alpha_part = quasi_beta_star * lidar_ratio
    return quasi_alpha_part

def calc_quasi_beta_v0(att_beta_part, alpha_mol, quasi_alpha_part, beta_mol, altitude):
    """
    Calculate the quasi-particle backscatter coefficient.
    based on  H.Baarset.al:Aerosoltypingbylidar
    https://amt.copernicus.org/articles/10/3175/2017/amt-10-3175-2017.pdf

    Parameters:
    att_beta_part : float
        Attenuated particle backscatter coefficient.
    alpha_mol : float
        Molecular extinction coefficient.
    quasi_alpha_part : float
        Quasi-particle extinction coefficient.
    beta_mol : float
        Molecular backscatter coefficient.
    altitude : float
        Altitude in meters.

    Returns:
    Quasi-particle backscatter coefficient : float
        The calculated quasi-particle backscatter coefficient.
    """
    #print all input types and shapes
    print("Input types and shapes:")
    print(f"att_beta_part: {type(att_beta_part)}, shape: {att_beta_part.shape}")
    print(f"alpha_mol: {type(alpha_mol)}, shape: {alpha_mol.shape}")
    print(f"quasi_alpha_part: {type(quasi_alpha_part)}, shape: {quasi_alpha_part.shape}")
    print(f"beta_mol: {type(beta_mol)}, shape: {beta_mol.shape}")   
    first_term = att_beta_part
    exp_term = np.exp(2 * np.cumsum((alpha_mol + quasi_alpha_part) * np.gradient(altitude)))
    quasi_beta_part = (first_term * exp_term) - beta_mol
    return quasi_beta_part

def calc_quasi_beta_v1(att_beta_part: xr.DataArray,
                       alpha_mol: xr.DataArray,
                       quasi_alpha_part: xr.DataArray,
                       beta_mol: xr.DataArray,
                       altitude: xr.DataArray | np.ndarray | None = None,
                       z_dim: str = "altitude") -> xr.DataArray:
    """
    Vectorized xarray version that supports:
      att_beta_part, quasi_alpha_part : (Z, ...extra...)  e.g. (altitude, wavelength/time)
      alpha_mol, beta_mol             : (Z,)
    Returns a DataArray with the same dims as att_beta_part.

    Formula:
      quasi_beta = att_beta_part * exp( 2 * cumsum( (alpha_mol + quasi_alpha_part) * Δz ) ) - beta_mol
    """
    # Ensure DataArrays
    if not all(isinstance(x, xr.DataArray) for x in [att_beta_part, alpha_mol, quasi_alpha_part, beta_mol]):
        raise TypeError("All inputs must be xarray.DataArray.")

    # Infer vertical dimension if needed
    if z_dim not in att_beta_part.dims:
        for d in att_beta_part.dims:
            if d in alpha_mol.dims and d in beta_mol.dims:
                z_dim = d
                break
        else:
            raise ValueError(f"Could not find vertical dim; '{z_dim}' not in att_beta_part.dims={att_beta_part.dims}")

    # Get altitude coordinate
    if altitude is None:
        if z_dim in att_beta_part.coords:
            z = att_beta_part.coords[z_dim]
        else:
            raise ValueError("Provide `altitude` or attach the vertical coordinate to att_beta_part.")
    else:
        z = altitude if isinstance(altitude, xr.DataArray) else xr.DataArray(altitude, dims=(z_dim,), name=z_dim)

    # Sort by altitude if not strictly increasing
    if not np.all(np.diff(z.values) > 0):
        att_beta_part    = att_beta_part.sortby(z_dim)
        alpha_mol        = alpha_mol.sortby(z_dim)
        quasi_alpha_part = quasi_alpha_part.sortby(z_dim)
        beta_mol         = beta_mol.sortby(z_dim)
        z                = z.sortby(z_dim)

    # Δz from altitude grid (same length as Z)
    dz = xr.DataArray(np.gradient(z.values), coords={z_dim: z.values}, dims=(z_dim,))

    # Broadcast 1D fields to match the ND shape of the 2D fields
    alpha_b = alpha_mol.broadcast_like(att_beta_part)
    beta_b  = beta_mol.broadcast_like(att_beta_part)
    dz_b    = dz.broadcast_like(att_beta_part)

    # Exponent term: 2 * ∫(alpha_mol + quasi_alpha_part) dz  ≈ 2 * cumsum((...) * Δz)
    integrand = (alpha_b + quasi_alpha_part) * dz_b
    exp_term = np.exp(2.0 * integrand.cumsum(dim=z_dim, skipna=True))

    # Quasi-particle backscatter
    quasi_beta_part = att_beta_part * exp_term - beta_b
    quasi_beta_part.name = "quasi_particle_backscatter_coefficient"
    quasi_beta_part.attrs.update({
        "long_name": "Quasi-particle backscatter coefficient",
        "units": getattr(att_beta_part, "units", None)
    })
    return quasi_beta_part

def calc_quasi_depol_part(vdr, beta_mol, mdr, quasi_beta_part):
    """
    Calcualte quasi particle depolarization ratio based on https://amt.copernicus.org/articles/10/3175/2017/amt-10-3175-2017.pdf
    Eq. 10
    Parameters:
    vdr: Volume depolarization ratio
    ...
    ..
    
    """
    # print all input types and shapes
    print("Input types and shapes:")
    print(f"vdr: {type(vdr)}, shape: {vdr.shape}")
    print(f"beta_mol: {type(beta_mol)}, shape: {beta_mol.shape}")
    print(f"mdr: {type(mdr)}, shape: {mdr.shape}")
    print(f"quasi_beta_part: {type(quasi_beta_part)}, shape: {quasi_beta_part.shape}")
    term_1 = vdr
    term_2_nume = beta_mol * (mdr - vdr)
    term_2_deno = quasi_beta_part + (1 + vdr)
    term_2 = 1 / ((term_2_nume/term_2_deno) - 1)
    quasi_pdr = (term_1 * term_2) - 1
    return quasi_pdr


def calc_quasi_depol_part_ver2(
    vdr: xr.DataArray,              # (Z, extra) e.g. (altitude, 89)
    beta_mol: xr.DataArray,         # (Z,)
    mdr: xr.DataArray,              # (Z,)
    quasi_beta_part: xr.DataArray,  # (Z, extra)
    z_dim: str = "altitude"
) -> xr.DataArray:
    """
    Quasi-particle depolarization ratio (Eq. 10 in Baar et al., 2017 AMT):
      delta_p^q = [ vdr * (beta_m + beta_p^q) - mdr * beta_m ] / beta_p^q

    Shapes:
      vdr, quasi_beta_part: (Z, extra)            (e.g., Z=altitude, extra=wavelength)
      beta_mol, mdr:       (Z,)                   broadcast over 'extra'
    Returns:
      DataArray shaped like quasi_beta_part.
    """
    # Basic checks
    # print all input types and shapes
    print("Input types and shapes:")
    print(f"vdr: {type(vdr)}, shape: {vdr.shape}")
    print(f"beta_mol: {type(beta_mol)}, shape: {beta_mol.shape}")
    print(f"mdr: {type(mdr)}, shape: {mdr.shape}")
    print(f"quasi_beta_part: {type(quasi_beta_part)}, shape: {quasi_beta_part.shape}")
    
    for da, nm in [(vdr, "vdr"), (beta_mol, "beta_mol"),
                   (mdr, "mdr"), (quasi_beta_part, "quasi_beta_part")]:
        if not isinstance(da, xr.DataArray):
          # try to convert to DataArray
          da = xr.DataArray(da)
          print(f"Converted {nm} to xarray.DataArray")
        if not isinstance(da, xr.DataArray):
          raise TypeError(f"{nm} must be an xarray.DataArray")

    if z_dim not in quasi_beta_part.dims:
        raise ValueError(f"z_dim '{z_dim}' not found in quasi_beta_part.dims={quasi_beta_part.dims}")

    # Broadcast 1D (Z,) arrays to match (Z, extra)
    try: 
      beta_m_b = beta_mol.broadcast_like(quasi_beta_part)
      mdr_b    = mdr.broadcast_like(quasi_beta_part)
      # Numerator & denominator
      numer = beta_m_b * (mdr_b.mean().values - vdr)
      denom = (quasi_beta_part + (1 + mdr_b.mean().values))
    except Exception as e:
      beta_m_b = beta_mol
      mdr_b    = mdr
      # Numerator & denominator
      numer = beta_m_b * (mdr_b.mean() - vdr)
      denom = (quasi_beta_part + (1 + mdr_b.mean()))
    # beta ratios R = beta_m
    
    term1 = (vdr + 1)
    
    

    # Safe division (avoid /0)
    # term2 = (1 / (xr.where(denom != 0, numer / denom, np.nan)))
    term2 = (1 / ((numer / denom) + 1))
    
    quasi_pdr = (term1 * term2) - 1

    quasi_pdr.name = "quasi_particle_depolarization_ratio"
    quasi_pdr.attrs.update({
        "long_name": "Quasi-particle depolarization ratio",
        "source": "Baar et al. 2017 (AMT), Eq. 10"
    })
    return quasi_pdr
  
  
def calc_quasi_depol_part_ver3(
    vdr: xr.DataArray,              # (Z, extra) e.g. (altitude, 89)
    beta_mol: xr.DataArray,         # (Z,)
    mdr: xr.DataArray,              # (Z,)
    quasi_beta_part: xr.DataArray,  # (Z, extra)
    z_dim: str = "altitude"
) -> xr.DataArray:
    """
    Quasi-particle depolarization ratio (Eq. 10 in Baar et al., 2017 AMT):
      delta_p^q = [ vdr * (beta_m + beta_p^q) - mdr * beta_m ] / beta_p^q
      based on lidar analysis - Raymetric
      Created: 23.10.2025

    Shapes:
      vdr, quasi_beta_part: (Z, extra)            (e.g., Z=altitude, extra=wavelength)
      beta_mol, mdr:       (Z,)                   broadcast over 'extra'
    Returns:
      DataArray shaped like quasi_beta_part.
    """
    # Basic checks
    # print all input types and shapes
    print("Input types and shapes:")
    print(f"vdr: {type(vdr)}, shape: {vdr.shape}")
    print(f"beta_mol: {type(beta_mol)}, shape: {beta_mol.shape}")
    print(f"mdr: {type(mdr)}, shape: {mdr.shape}")
    print(f"quasi_beta_part: {type(quasi_beta_part)}, shape: {quasi_beta_part.shape}")
    
    for da, nm in [(vdr, "vdr"), (beta_mol, "beta_mol"),
                   (mdr, "mdr"), (quasi_beta_part, "quasi_beta_part")]:
        if not isinstance(da, xr.DataArray):
          # try to convert to DataArray
          da = xr.DataArray(da)
        if not isinstance(da, xr.DataArray):
          raise TypeError(f"{nm} must be an xarray.DataArray")

    if z_dim not in quasi_beta_part.dims:
        raise ValueError(f"z_dim '{z_dim}' not found in quasi_beta_part.dims={quasi_beta_part.dims}")

    # Broadcast 1D (Z,) arrays to match (Z, extra)
    try: 
      beta_m_b = beta_mol.broadcast_like(quasi_beta_part)
      mdr_b    = mdr.broadcast_like(quasi_beta_part)
    except Exception as e:
      beta_m_b = beta_mol
      mdr_b    = mdr

    # beta ratios R = (beta_m + beta_p) / beta_m
    beta_ratios = (beta_m_b + quasi_beta_part) / beta_m_b
    
    # Numerator & denominator  
    numer = ((1+mdr) * vdr * beta_ratios) - ((1 + vdr) * mdr_b)
    denom = ((1+mdr) * beta_ratios) - (1 + vdr)
    quasi_pdr = (numer / denom) #- 1

    quasi_pdr.name = "quasi_particle_depolarization_ratio"
    quasi_pdr.attrs.update({
        "long_name": "Quasi-particle depolarization ratio",
        "reference": "Lidar Analysis - Raymetric,"
    })
    return quasi_pdr

def calc_quasi_depol_part_ver4(
    vdr: xr.DataArray,              # (Z, extra) e.g. (altitude, 89)
    beta_mol: xr.DataArray,         # (Z,)
    mdr: xr.DataArray,              # (Z,)
    quasi_beta_part: xr.DataArray,  # (Z, extra)
    z_dim: str = "altitude"
) -> xr.DataArray:
    """
    Quasi-particle depolarization ratio (Eq. 8 in Wang et al., 2020 Optic Express):
      delta_p^q = [ vdr * (beta_m + beta_p^q) - mdr * beta_m ] / beta_p^q

    Shapes:
      vdr, quasi_beta_part: (Z, extra)            (e.g., Z=altitude, extra=wavelength)
      beta_mol, mdr:       (Z,)                   broadcast over 'extra'
    Returns:
      DataArray shaped like quasi_beta_part.
    """
    # Basic checks
    # print all input types and shapes
    print("Input types and shapes:")
    print(f"vdr: {type(vdr)}, shape: {vdr.shape}")
    print(f"beta_mol: {type(beta_mol)}, shape: {beta_mol.shape}")
    print(f"mdr: {type(mdr)}, shape: {mdr.shape}")
    print(f"quasi_beta_part: {type(quasi_beta_part)}, shape: {quasi_beta_part.shape}")
    
    for da, nm in [(vdr, "vdr"), (beta_mol, "beta_mol"),
                   (mdr, "mdr"), (quasi_beta_part, "quasi_beta_part")]:
        if not isinstance(da, xr.DataArray):
          # try to convert to DataArray
          da = xr.DataArray(da)
        if not isinstance(da, xr.DataArray):
          raise TypeError(f"{nm} must be an xarray.DataArray")

    if z_dim not in quasi_beta_part.dims:
        raise ValueError(f"z_dim '{z_dim}' not found in quasi_beta_part.dims={quasi_beta_part.dims}")

    # Broadcast 1D (Z,) arrays to match (Z, extra)
    
    try: 
      beta_m_b = beta_mol.broadcast_like(quasi_beta_part)
      mdr_b    = mdr.broadcast_like(quasi_beta_part)
    except Exception as e:
      beta_m_b = beta_mol
      mdr_b    = mdr
    # print(mdr_b.mean().values)
    # beta ratios R = beta_m
    
    R = (quasi_beta_part )/beta_m_b
    # R = (quasi_beta_part + beta_m_b)/beta_m_b
    # Numerator & denominator
    numer = ((1 + mdr_b) * vdr * (1 + (R) )) - ((1+vdr)*mdr_b) 
    denom = (1 + mdr_b) * (1 + (R)) - (1 + vdr)

    # Safe division (avoid /0)
    # term2 = (1 / (xr.where(denom != 0, numer / denom, np.nan)))
    
    quasi_pdr = (numer * denom)

    quasi_pdr.name = "quasi_particle_depolarization_ratio"
    quasi_pdr.attrs.update({
        "long_name": "Quasi-particle depolarization ratio",
        "source": "Eq. 8 in Wang et al., 2020 Optic Express"
    })
    return quasi_pdr

#######################################################################################################################################
