"""
Preprocessing helper
===========

This module provides dependencies for:
- calculation of inversion method
- calculation of fluroescence product

Author: Afwan Hafiz
Created: 01.08.2023
"""

# import sys, math
# import _main
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from emoral_processing.constants import k_b
from scipy.interpolate import interp1d
# import uncertainties as unc
# import uncertainties.unumpy as unp
# import cupy as cp
# from scipy import interpolate
# from numba import jit


def celsius_to_kelvin(celsius):
    """
    Convert temperature from degrees Celsius to Kelvin.

    Parameters
    ----------
    celsius : float or array-like
        Temperature in degrees Celsius.

    Returns
    -------
    float or np.ndarray
        Temperature in Kelvin.
    """
    return celsius + 273.15

def kelvin_to_celsius(kelvin):
    """
    Convert temperature from Kelvin to degrees Celsius.

    Parameters
    ----------
    kelvin : float or array-like
        Temperature in Kelvin.

    Returns
    -------
    float or np.ndarray
        Temperature in degrees Celsius.
    """
    return kelvin - 273.15

def hpa_to_pa(hpa):
    """
    Convert pressure from hectopascal (hPa) to pascal (Pa).

    Parameters
    ----------
    hpa : float or array-like
        Pressure in hPa.

    Returns
    -------
    float or np.ndarray
        Pressure in Pa.
    """
    return hpa * 100

def create_n2_dict(dict_meta,campaign,df_rcs,key):
    """
    Build a dictionary containing an N\ :sub:`2` number-density profile for one case.

    The altitude is taken from the Raman 387 nm channel, shifted to a.s.l.
    using station elevation from ``dict_meta``, and limited to 14 km.

    Parameters
    ----------
    dict_meta : dict
        Metadata dictionary containing at least ``f"{campaign}_alti"`` (station height).
    campaign : str
        Campaign identifier used to access metadata.
    df_rcs : pandas.DataFrame
        Preprocessed Raman/fluorescence dataframe with altitude column
        ``'387_o_altitude'`` or ``'387_o_analog_altitude'``.
    key : str
        Dictionary key under which the N\ :sub:`2` profile will be stored.

    Returns
    -------
    dict
        Dictionary with one entry ``{key: n2_profile}``, where ``n2_profile`` is
        a list of number densities up to 14 km.
    """
    N2_dens = {} # number of N2, assumed V as 1 ---> the correct one
    try: altitude = df_rcs['387_o_altitude']
    except: altitude = df_rcs['387_o_analog_altitude']
    n2_ = []
    altitude = (altitude + dict_meta[f'{campaign}_alti']) # convert to above the sea level
    for alti_val in [alt for alt in altitude if alt < 14000]: # limit only until 14km 
        # print(alti_val)
        n2_.append(n2_number(alti_val))
    N2_dens[f'{key}'] = n2_
    return N2_dens

def integration(array_to_integrate, array_to_integrate_over):
    """
    Cumulative integral of a profile with respect to an altitude (or range) grid.

    Parameters
    ----------
    array_to_integrate : array-like
        Profile values to be integrated.
    array_to_integrate_over : array-like
        Monotonic coordinate over which the integration is performed.

    Returns
    -------
    np.ndarray
        Array of the same length as ``array_to_integrate`` containing the
        cumulative integral (last element filled with ``NaN`` to preserve size).
    """
    integrated  = np.array([np.nan] * (len(array_to_integrate)))
    integration = np.cumsum(np.array(array_to_integrate)[:-1] * np.diff(array_to_integrate_over))
    for i in range(0,len(integration)): # to keep the dimensiton of of integration of the same with the orifinal array (the last bin will be filled with nan)
        integrated[i] = integration[i]
    return integrated

def calc_xrange(profile,yrange=[0,14000]):
    """
    Compute plotting x‑axis limits for a profile within a given altitude range.

    Parameters
    ----------
    profile : array-like
        1‑D profile sampled on a 3.75 m grid.
    yrange : list[int, int], optional
        Lower and upper altitude bounds in metres used to define the subset.

    Returns
    -------
    tuple[float, float]
        Suggested (xmin, xmax) for plotting with small safety margins.
    """
    ymin,ymax = yrange[0], yrange[1]
    xmin = np.nanmin(profile[int(ymin/3.75):int(ymax/3.75)]) * 0.9
    xmax = np.nanmax(profile[int(ymin/3.75):int(ymax/3.75)]) * 1.1
    return xmin, xmax

def drop_unnamed(df):
    """
    Drop auto-generated ``'Unnamed'`` columns from a dataframe.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe.

    Returns
    -------
    pandas.DataFrame
        Dataframe without columns whose name contains ``'Unnamed'``.
    """
    return df.drop(columns=[col for col in df.columns if 'Unnamed' in col])

class CalcN2:
    """
    Utilities to compute atmospheric or N\ :sub:`2` number density profiles.

    Methods provide simple model-based estimates and radiosonde-based
    calculations on both native and lidar altitude grids.
    """

    def model(self, altitude: list, volume: int = 1):
        """
        Function:
            Calculate number density of N2 molecules (per unit volume) at given altitude based on atmospheric model
        Params:
            altitude (list) = list of altitudes at which to calculate the number density
            volume (int) = volume to be used in the calculation
        Return:
            number of N2 based on density function (n2)
            density of N2 if volume set at 1
        Note:
            try using temperature from radiosounding
        """
        # import math
        # Constants
        NA = 6.02214076e23  # Avogadro constant (mol^-1)
        R = 8.314          # Universal gas constant (J/mol-K)
        M = 0.028          # Molar mass of N2 (kg/mol)
        g = 9.81           # Acceleration due to gravity (m/s^2)
        T0 = 288           # Standard temperature at sea level (K)
        P0 = 101325        # Standard pressure at sea level (Pa)
        h0 = 0             # Altitude at sea level (m)
        
        # Calculate temperature and pressure at given altitudes
        T = T0 - 0.0065 * altitude  # update to T from Radiosonde data
        P = P0 * np.exp(-M * g * (altitude - h0) / (R * T))  # update to T from Radiosonde data
        
        # Calculate number density of N2
        n2_density = P / (R * T)
        
        # Calculate number of N2 molecules
        n2_number = n2_density * volume * NA
        df_n2 = pd.DataFrame({"altitude (m)": altitude, "N2 number density (m^-3)":n2_number, "temperature (K)": T, "pressure (Pa)": P})

        return df_n2

    def model_v2(self, altitude, volume=1.0):
        """
        Calculate N2 molecular number density and number of N2 molecules.

        Parameters
        ----------
        altitude : array-like
            Altitude above sea level [m].
        volume : float
            Volume [m^3]. Default = 1 m^3.

        Returns
        -------
        pd.DataFrame
            Altitude, temperature, pressure, N2 number density,
            and number of N2 molecules in the specified volume.
        """

        altitude = np.asarray(altitude, dtype=float)

        # Constants
        NA = 6.02214076e23       # mol^-1
        R = 8.314462618          # J mol^-1 K^-1
        g = 9.80665              # m s^-2

        M_air = 0.0289644        # kg mol^-1
        X_N2 = 0.78084           # N2 mole fraction in dry air

        T0 = 288.15              # K
        P0 = 101325.0            # Pa
        L = 0.0065               # K m^-1

        # Standard-atmosphere temperature
        T = T0 - L * altitude

        # Barometric equation with constant lapse rate
        P = P0 * (T / T0) ** (g * M_air / (R * L))

        # Total air molar density [mol m^-3]
        air_molar_density = P / (R * T)

        # N2 molecular number density [molecules m^-3]
        n2_number_density = X_N2 * air_molar_density * NA

        # Number of N2 molecules in specified volume
        n2_number = n2_number_density * volume

        return pd.DataFrame({
            "altitude (m)": altitude,
            "temperature (K)": T,
            "pressure (Pa)": P,
            "N2 number density (m^-3)": n2_number_density,
            "N2 molecules": n2_number
        })
    def sonde(self, df_sonde, volume=1, station_height = 0):
        """
        Function:
            Calculate number density of N2 molecules (per unit volume) at given altitude
        Params:
            df_sonde (dataframe) = the dataframe of radiosonde data
            volume (int) = volume to be used in the calculation
        Return:
            number of N2 based on density function (n2)
            density of N2 if volume set at 1
        Note:
            try using temperature from radiosounding
        """
        # Constants
        NA = 6.02214076e23  # Avogadro constant (mol^-1)
        R = 8.314          # Universal gas constant (J/mol-K)
        M = 0.028          # Molar mass of N2 (kg/mol)
        g = 9.81           # Acceleration due to gravity (m/s^2)
        T0 = 288           # Standard temperature at sea level (K)
        P0 = 101325        # Standard pressure at sea level (Pa)
        h0 = 0             # Altitude at sea level (m)
        
        # Calculate temperature and pressure from dataframe
        T = np.insert(celsius_to_kelvin(df_sonde["TEMP"]), 0, T0)
        P = np.insert(hpa_to_pa(df_sonde["PRES"]), 0, P0)
        altitude = np.insert(df_sonde["HGHT"], 0, h0) - station_height
        
        # Calculate number density of N2
        n2_density = P / (R * T)
        
        # Calculate number of N2 molecules
        n2_number = n2_density * volume * NA
        df_n2 = pd.DataFrame({"altitude (m)": altitude, "N2 number density (m^-3)":n2_number, "temperature (K)": T, "pressure (Pa)": P})
        
        return df_n2
        
        
    def sonde_v2(self, df_sonde, station_height, lidar_alt_arr:np.array) -> np.ndarray:
        """
        This function calculates the number density of the atmosphere at different altitudes
        using the provided sonde data and lidar altitude array. It first interpolates the
        sonde pressure, temperature, and relative humidity to the lidar altitude array.
        Then, it uses the 'number_density_at_pt' function to calculate the number density at
        each altitude in the lidar altitude array.

        Parameters:
        df_sonde (pd.DataFrame): DataFrame containing sonde pressure, temperature,
                                    height, and relative humidity.
        station_height (float): Altitude of the station where the sonde was launched.
        lidar_alt_arr (np.ndarray): Array of altitudes at which the number density
                                        should be calculated.

        Returns:
        np.ndarray: Array of number densities at the altitudes specified in 'lidar_alt_arr'.

        Raises:
        ValueError: If the first sonde altitude is above the lidar ground altitude,
                        the function will raise a ValueError.
        """
        P   = df_sonde.PRES.values  # sonde pressure
        T   = celsius_to_kelvin(df_sonde.TEMP.values)  # sonde temperature
        H   = df_sonde.HGHT.values  # sonde height
        RH  = df_sonde.RELH.values  # sonde relative humidity

        elevation = station_height
        height_arr = lidar_alt_arr + elevation

        # Extrapolate near ground if the first radiosonde altitude is above the lidar ground altitude
        if H[0] > height_arr[0]:
            H = np.insert(H, 0, height_arr[0])
            P = np.insert(P, 0, P[0])
            T = np.insert(T, 0, T[0])
            RH = np.insert(RH, 0, RH[0])

        P_f = interp1d(H, P, bounds_error=False, fill_value=np.nan)
        T_f = interp1d(H, T, bounds_error=False, fill_value=np.nan)
        RH_f = interp1d(H, RH, bounds_error=False, fill_value=np.nan)

        P_i = P_f(height_arr)
        T_i = T_f(height_arr)
        RH_i = RH_f(height_arr)

        N_i = number_density_at_pt(pressure=P_i,
                                    temperature=T_i,
                                    relative_humidity=RH_i,
                                    ideal=True)

        return N_i


    

## Calculation of number density of N2 molecules from atlas, giving the same results as above functions
def number_density_at_pt(pressure, temperature, relative_humidity, ideal=False):
    """ Calculate the number density for a given temperature and pressure,
    taking into account the compressibility of air.

    Parameters
    ----------
    pressure: float or array
        Pressure in hPa
    temperature: float or array
        Temperature in K
    relative_humidity: float or array (?)
        ? The relative humidity of air (Check)
    ideal: boolean
        If False, the compressibility of air is considered. If True, the 
        compressibility is set to 1.

    Returns
    -------
    n: array or array
        Number density of the atmosphere [m-3]   
    """
    Xw = molar_fraction_water_vapour(pressure, temperature, relative_humidity)
        
    if ideal:
        Z = 1
    else:    
        Z = compressibility_of_moist_air(pressure, temperature, Xw)

    p_pa = pressure * 100.  # Pressure in pascal

    n = p_pa / (Z * temperature * k_b)

    return n

def molar_fraction_water_vapour(pressure, temperature, relative_humidity):
    """ Molar fraction of water vapor. 

    Parameters
    ----------
    pressure: float
        Total pressure [hPa]
    temperature: float
        Atmospehric temperature [K] 
    relative_humidity:
        Relative humidity from 0 to 100 [%]
    """
    # Convert units
    p = pressure  # In hPa
    h = relative_humidity / 100.  # From 0 to 1

    # Calculate water vapor pressure
    f = enhancement_factor_f(pressure, temperature)
    svp = saturation_vapor_pressure(temperature)

    p_wv = h * f * svp  # Water vapor pressure

    Xw = p_wv / p

    return Xw


def compressibility_of_moist_air(pressure, temperature, molar_fraction):
    """ Compressibility of moist air.
    
    Parameters
    ----------
    pressure: float
       Atmospheric pressure [hPa]
    temperature: float
       Atmospehric temperature [K]   
    molar_fraction: float
       Molar fraction.
       
    Note
    ----
    Eg. 16 of Tomasi et al. is missing a bracket. The formula of Ciddor 1996
    was used instead.
    """
    a0 = 1.58123e-6  # K Pa-1
    a1 = -2.9331e-8  # Pa-1
    a2 = 1.1043e-10  # K Pa-1
    b0 = 5.707e-6  # K Pa-1
    b1 = -2.051e-8  # Pa-1
    c0 = 1.9898e-4  # Pa-1
    c1 = -2.376e-6  # Pa-1
    d0 = 1.83e-11  # K2 Pa-2
    d1 = -7.65e-9  # K2 Pa-2

    p = pressure * 100.  # in Pa
    T = np.array(temperature, dtype=float)
    Tc = temperature - 273.15  # in C

    Xw = molar_fraction

    Z = 1 - (p / T) * (a0 + a1 * Tc + a2 * Tc ** 2 + (b0 + b1 * Tc) * Xw + \
                       (c0 + c1 * Tc) * Xw ** 2) + (p / T) ** 2 * (d0 + d1 * Xw ** 2)
    return Z

def enhancement_factor_f(pressure, temperature):
    """ Enhancement factor.

    Parameters
    ----------
    pressure: float
        Atmospheric pressure [hPa]
    temperature: float
        Atmospehric temperature [K]    
    """
    T = temperature
    p = pressure * 100.  # In Pa

    f = 1.00062 + 3.14e-8 * p + 5.6e-7 * (T - 273.15) ** 2

    return f

def saturation_vapor_pressure(temperature):
    """ Saturation vapor pressure of water of moist air.

    Note: In original documentation, this was specified as the saturation pressure of 
    pure water vapour. This seems wrong. 


    Parameters
    ----------
    temperature: float
        Atmospheric temperature [K] 

    Returns
    -------
    E: float
        Saturation vapor pressure [hPa]
                
    References
    ----------
    Ciddor, P. E.: Refractive index of air: new equations for the visible and near 
    infrared, Appl. Opt., 35(9), 1566-1573, doi:10.1364/AO.35.001566, 1996.

    Davis, R. S.: Equation for the Determination of the Density of 
    Moist Air (1981/91), Metrologia, 29(1), 67, doi:10.1088/0026-1394/29/1/008, 1992.
    """
    T = temperature
    E = np.exp(1.2378847e-5 * T ** 2 - 1.9121316e-2 * T +
                33.93711047 - 6343.1645 / T)
    return E / 100.  # In hPa

class InterpData:
    def extrapoalte_poli(self,df,var='backscatter',deg=7):
        '''
        return
        extrapolated pd series
        '''


        # create sample data
        x = df['altitude']
        y = df[var]

        # create a polynomial interpolation function
        p = np.polyfit(x, y, deg)
        f = np.poly1d(p)

        # extrapolate y for x values less than 5
        min_altitude=min(x)
        x_extrap = pd.Series(np.linspace(0,min_altitude))
        y_extrap = pd.Series(f(x_extrap))

        ycombined= pd.concat([y_extrap, y])
        xcombined= pd.concat([x_extrap, x])
        return ycombined,xcombined

    def extrapoalte_poli_v2(self,alti_values,beta_values,deg=7):
        '''
        return
        extrapolated pd series
        '''
        import numpy as np
        from scipy import interpolate

        # create sample data
        x = alti_values
        y = beta_values

        # create a polynomial interpolation function
        p = np.polyfit(x, y, deg)
        f = np.poly1d(p)

        # extrapolate y for x values less than 5
        min_altitude=min(x)
        x_extrap = pd.Series(np.linspace(0,min_altitude))
        y_extrap = pd.Series(f(x_extrap))

        ycombined= pd.concat([y_extrap, y])
        xcombined= pd.concat([x_extrap, x])
        return ycombined,xcombined

    def add_row(self,df):
        '''
        Function:
        add nan values at the first row of gios data:

        Parameters:
        df (data frame): input data frame to be added nan valued row

        return:
        modified data frame with nan valued row

        note:
        created for gios data (bosth PM2.5 and SO2) because the difference of start of measurement time.
        in gios it the hour started at 01:00 but in meteo it started at 00:00 but both end at 23:00.
        this fuction change the index of gios data to make propert merge later between gios and meteo data
        '''
        import numpy as np
        min_altitude=min(df['altitude'])
        filler_altitude = np.linspace(0,min_altitude)
        filler_df=pd.DataFrame(columns=df.columns)
        filler_df=filler_df.assign(altitude=filler_altitude)
        # filler_df
        df = df.reset_index(drop=True)
        result = pd.concat([filler_df, df], axis=0)
        result = result.reset_index()
        return result

    def interpolate(self,x,xnew,y):# Example data
        # Interpolate y on new_x
        new_y = np.interp(xnew, x, y)

        return(new_y)  # Output: [3.  2.5 3. ]
    
    def interp_nan(self,data_array:np.array, debug=False):
        if np.isnan(data_array).any():
            if debug: print("Input array contains NaN values.\nProceed with interpolation of nan")
            # raise ValueError("Input array contains NaN values.")
            data_array = np.interp(np.arange(len(data_array)), 
                        np.arange(len(data_array))[~np.isnan(data_array)], 
                        data_array[~np.isnan(data_array)])
        return (data_array)


class matchingFiles:
    def matching_sonde_rcs(dict_sonde,dict_rcs):
        """
        Function:
            Match the keys of radiosonde dictionaries and rcs dictionaries based on the date and time of measurment
        Params:
            (dict)    
            (dict)
        Return:
            list of dict keys: "keys_sonde" in one column and the corresponding "keys_rcs" in another column
        """  
        sonde_keys = dict_sonde.keys()
        keys_rcs = [key for key in dict_rcs.keys()]
        # print(sonde_keys,keys_rcs)
        # matching the sonde and lidar data absed on the keys
        sel_rcs,sel_sonde = [],[]
        for rcs_key in keys_rcs:
            if 'cleaned' in rcs_key: 
                rcs_date = rcs_key.split("_")[-3]
                try: rcs_time = int(rcs_key.split("_")[-1])
                except: rcs_time = int(rcs_key.split("_")[-2])
            else: 
                rcs_date = rcs_key.split("_")[3]
                # print(rcs_key)
                try: rcs_time = int(rcs_key.split("_")[-2])
                except: rcs_time = int(rcs_key.split("_")[-3])
            
            # print(rcs_date,rcs_time)
            # match sonde and rcs
            if rcs_time >= 1800:
                filter_sonde_keys = [key for key in sonde_keys if "_00" not in key]
            elif rcs_time < 1800:
                filter_sonde_keys = [key for key in sonde_keys if "_00" in key]
            
            for sonde_key in filter_sonde_keys:
                sonde_date = sonde_key.split("_")[-2]
                sonde_time = int(sonde_key.split("_")[-1]) * 100
                
                if rcs_date == sonde_date:
                    sel_rcs.append(rcs_key)
                    sel_sonde.append(sonde_key)
        return pd.DataFrame({"keys_sonde":sel_sonde,"keys_rcs":sel_rcs})



def contains_bad_values(arr):
    """
    Check if the input array-like contains any zeros, NaNs, or infinite values.

    Parameters
    ----------
    arr : array-like
        Input data (e.g., list, tuple, or NumPy array).

    Returns
    -------
    has_zero : bool
        True if there is at least one element equal to zero.
    has_nan : bool
        True if there is at least one NaN.
    has_inf : bool
        True if there is at least one +/- infinity.
    """
    a = np.asarray(arr)
    has_zero = np.any(a == 0)
    has_nan  = np.any(np.isnan(a))
    has_inf  = np.any(np.isinf(a))
    return has_zero, has_nan, has_inf


def fill_time_gaps_preserve_original(ds, time_dim='time'):
    ds = ds.sortby(time_dim)
    time_values = ds[time_dim].values

    if len(time_values) < 2:
        print("Not enough time points to check gaps.")
        return ds

    time_diffs = np.diff(time_values)
    positive_diffs = time_diffs[time_diffs > np.timedelta64(0, 'ns')]

    if len(positive_diffs) == 0:
        print("Could not determine a valid expected time step.")
        return ds

    # infer one expected time step for this dataset
    unique_diffs, counts = np.unique(positive_diffs, return_counts=True)
    expected_diff = unique_diffs[np.argmax(counts)]

    print(f"Expected time step inferred from dataset: {expected_diff}")

    gap_indices = np.where(time_diffs > expected_diff)[0]

    if len(gap_indices) == 0:
        print("No gaps found in time dimension")
        return ds

    print(f"Found {len(gap_indices)} gaps in time dimension")

    missing_times_all = []
    for idx in gap_indices:
        start_time = time_values[idx]
        end_time = time_values[idx + 1]

def fill_time_gaps_preserve_original_v2(ds, time_dim='time', keep_original_time_dtype=True):
    if time_dim not in ds.coords and time_dim not in ds.dims:
        raise ValueError(f"'{time_dim}' not found in dataset")

    raw_time = np.asarray(ds[time_dim].values)
    original_dtype = raw_time.dtype

    # ---------------------------------------------------------
    # Convert time coordinate to datetime64[ns] for processing
    # ---------------------------------------------------------
    if np.issubdtype(raw_time.dtype, np.datetime64):
        time_dt = raw_time.astype('datetime64[ns]')
        input_was_string = False

    elif raw_time.dtype.kind in {'U', 'S', 'O'}:
        parsed = pd.to_datetime(raw_time, errors='coerce')

        if pd.isna(parsed).any():
            bad_vals = raw_time[pd.isna(parsed)]
            raise ValueError(
                f"Could not parse some time values in '{time_dim}': {bad_vals[:5]}"
            )

        time_dt = parsed.to_numpy(dtype='datetime64[ns]')
        input_was_string = raw_time.dtype.kind in {'U', 'S'}

    else:
        raise TypeError(
            f"Unsupported dtype for '{time_dim}': {raw_time.dtype}. "
            "Use datetime64 or string-like time values."
        )

    # Work on a datetime-based copy
    ds_work = ds.assign_coords({time_dim: time_dt}).sortby(time_dim)
    time_values = ds_work[time_dim].values

    if len(time_values) < 2:
        print("Not enough time points to check gaps.")
        return ds_work

    time_diffs = np.diff(time_values)
    positive_diffs = time_diffs[time_diffs > np.timedelta64(0, 'ns')]

    if len(positive_diffs) == 0:
        print("Could not determine a valid expected time step.")
        return ds_work

    # Infer one expected time step for this dataset
    unique_diffs, counts = np.unique(positive_diffs, return_counts=True)
    expected_diff = unique_diffs[np.argmax(counts)]

    print(f"Expected time step inferred from dataset: {expected_diff}")

    gap_indices = np.where(time_diffs > expected_diff)[0]

    if len(gap_indices) == 0:
        print("No gaps found in time dimension")
        return ds_work

    print(f"Found {len(gap_indices)} gaps in time dimension")

    missing_times_all = []
    for idx in gap_indices:
        start_time = time_values[idx]
        end_time = time_values[idx + 1]

        print(f"  Gap from {start_time} to {end_time} (duration: {time_diffs[idx]})")

        # Generate only missing timestamps inside the gap
        missing_times = np.arange(
            start_time + expected_diff,
            end_time,
            expected_diff,
            dtype='datetime64[ns]'
        )

        print(f"  Filling with {len(missing_times)} missing time steps")

        if len(missing_times) > 0:
            missing_times_all.append(missing_times)

    if len(missing_times_all) == 0:
        print("No intermediate missing timestamps generated.")
        return ds_work

    missing_times_all = np.concatenate(missing_times_all)

    # Keep original timestamps exactly, only add missing ones
    full_time = np.sort(np.unique(np.concatenate([time_values, missing_times_all])))

    old_n = ds_work.sizes[time_dim]
    ds_filled = ds_work.reindex({time_dim: full_time})
    ds_filled['time_gap_fill_flag'] = (
        time_dim,
        np.where(np.isin(full_time, time_values), 0, 1).astype(np.int8),
    )
    ds_filled['time_gap_fill_flag'].attrs.update({
        'long_name': 'time-gap fill status',
        'flag_values': np.asarray([0, 1], dtype=np.int8),
        'flag_meanings': 'measured short_gap_inserted',
    })
    new_n = ds_filled.sizes[time_dim]

    print(f"Original number of time steps: {old_n}")
    print(f"New number of time steps after filling gaps: {new_n}")
    print(f"Added {new_n - old_n} missing time steps")

    # ---------------------------------------------------------
    # Optionally convert back to original string dtype
    # ---------------------------------------------------------
    if keep_original_time_dtype and input_was_string:
        # Try to preserve the original separator style
        sample = str(raw_time[0]) if len(raw_time) > 0 else "2000-01-01T00:00:00"
        string_times = np.datetime_as_string(
            ds_filled[time_dim].values.astype('datetime64[s]'),
            unit='s'
        )

        if 'T' not in sample and ' ' in sample:
            string_times = np.char.replace(string_times, 'T', ' ')

        ds_filled = ds_filled.assign_coords({time_dim: string_times.astype(original_dtype)})

        return ds_filled
    print(f"  Gap from {start_time} to {end_time} (duration: {time_diffs[idx]})")

    # generate ONLY the missing timestamps inside the gap
    missing_times = np.arange(
        start_time + expected_diff,
        end_time,
        expected_diff,
        dtype='datetime64[ns]'
    )

    print(f"  Filling with {len(missing_times)} missing time steps")

    if len(missing_times) > 0:
        missing_times_all.append(missing_times)

    if len(missing_times_all) == 0:
        print("No intermediate missing timestamps generated.")
        return ds

    missing_times_all = np.concatenate(missing_times_all)

    # keep original timestamps exactly, only add missing ones
    full_time = np.sort(np.unique(np.concatenate([time_values, missing_times_all])))

    old_n = ds.sizes[time_dim]
    ds_filled = ds.reindex({time_dim: full_time})
    new_n = ds_filled.sizes[time_dim]

    print(f"Original number of time steps: {old_n}")
    print(f"New number of time steps after filling gaps: {new_n}")
    print(f"Added {new_n - old_n} missing time steps")

    return ds_filled

def fill_time_gaps_preserve_original_v3(
    ds,
    time_dim='time',
    keep_original_time_dtype=True,
    input_time_format='%d/%m/%Y %H:%M:%S',
    dayfirst=True,
    maximum_fill_cycles=10,
):
    """Fill short, complete acquisition gaps while preserving long outages.

    A timestamp is inserted only when at least one full expected acquisition
    cycle is absent. Gaps larger than ``maximum_fill_cycles`` expected steps
    are kept as operational discontinuities. Set the limit to ``None`` to fill
    gaps of any duration.
    """
    if time_dim not in ds.coords and time_dim not in ds.dims:
        raise ValueError(f"'{time_dim}' not found in dataset")

    raw_time = np.asarray(ds[time_dim].values)
    original_dtype = raw_time.dtype

    input_was_string = False

    # ---------------------------------------------------------
    # Convert time coordinate to datetime64[ns] for processing
    # ---------------------------------------------------------
    if np.issubdtype(raw_time.dtype, np.datetime64):
        time_dt = raw_time.astype('datetime64[ns]')

    elif raw_time.dtype.kind in {'U', 'S', 'O'}:
        input_was_string = True

        # Best: use explicit format if known
        if input_time_format is not None:
            parsed = pd.to_datetime(raw_time, format=input_time_format, errors='coerce')
        else:
            parsed = pd.to_datetime(raw_time, dayfirst=dayfirst, errors='coerce')

        if pd.isna(parsed).any():
            bad_vals = raw_time[pd.isna(parsed)]
            raise ValueError(
                f"Could not parse some time values in '{time_dim}': {bad_vals[:5]}"
            )

        time_dt = parsed.to_numpy(dtype='datetime64[ns]')

    else:
        raise TypeError(
            f"Unsupported dtype for '{time_dim}': {raw_time.dtype}. "
            "Use datetime64 or string-like time values."
        )

    # work on datetime copy
    ds_work = ds.assign_coords({time_dim: time_dt}).sortby(time_dim)
    time_values = ds_work[time_dim].values

    def _restore_original_time_format(ds_out):
        if keep_original_time_dtype and input_was_string:
            restored = pd.to_datetime(ds_out[time_dim].values)

            if input_time_format is not None:
                string_times = restored.strftime(input_time_format)
            else:
                # fallback, still day-first style
                string_times = restored.strftime('%d/%m/%Y %H:%M:%S')

            ds_out = ds_out.assign_coords(
                {time_dim: np.asarray(string_times, dtype=original_dtype)}
            )
        return ds_out

    if len(time_values) < 2:
        print("Not enough time points to check gaps.")
        return _restore_original_time_format(ds_work)

    time_diffs = np.diff(time_values)
    positive_diffs = time_diffs[time_diffs > np.timedelta64(0, 'ns')]

    if len(positive_diffs) == 0:
        print("Could not determine a valid expected time step.")
        return _restore_original_time_format(ds_work)

    # infer expected timestep from most frequent positive difference
    unique_diffs, counts = np.unique(positive_diffs, return_counts=True)
    expected_diff = unique_diffs[np.argmax(counts)]


    print(f"Expected time step inferred from dataset: {expected_diff}")

    # Do not manufacture profiles for ordinary timing jitter. A gap is filled
    # only after at least one complete expected acquisition cycle is absent.
    # Example: for 60 s cadence, 61-119 s is ignored and 120 s adds one time.
    full_missing_cycle_threshold = 2 * expected_diff
    gap_indices = np.where(time_diffs >= full_missing_cycle_threshold)[0]

    if len(gap_indices) == 0:
        print("No gaps found in time dimension")
        return _restore_original_time_format(ds_work)

    print(f"Found {len(gap_indices)} gaps in time dimension")

    missing_times_all = []
    for idx in gap_indices:
        start_time = time_values[idx]
        end_time = time_values[idx + 1]

        if maximum_fill_cycles is not None:
            if maximum_fill_cycles < 2:
                raise ValueError("maximum_fill_cycles must be at least 2 or None")
            if time_diffs[idx] > maximum_fill_cycles * expected_diff:
                print(
                    f"  Preserving long operational gap from {start_time} to {end_time} "
                    f"(duration: {time_diffs[idx]})"
                )
                continue

        print(f"  Gap from {start_time} to {end_time} (duration: {time_diffs[idx]})")

        missing_times = np.arange(
            start_time + expected_diff,
            end_time,
            expected_diff,
            dtype='datetime64[ns]'
        )

        print(f"  Filling with {len(missing_times)} missing time steps")

        if len(missing_times) > 0:
            missing_times_all.append(missing_times)

    if len(missing_times_all) == 0:
        print("No intermediate missing timestamps generated.")
        return _restore_original_time_format(ds_work)

    missing_times_all = np.concatenate(missing_times_all)

    # keep original timestamps, only add the missing ones
    full_time = np.sort(np.unique(np.concatenate([time_values, missing_times_all])))

    old_n = ds_work.sizes[time_dim]
    ds_filled = ds_work.reindex({time_dim: full_time})
    new_n = ds_filled.sizes[time_dim]

    print(f"Original number of time steps: {old_n}")
    print(f"New number of time steps after filling gaps: {new_n}")
    print(f"Added {new_n - old_n} missing time steps")

    return _restore_original_time_format(ds_filled)

def correct_polarization_channel_shape(
    rcs_p,
    rcs_s,
    channel_to_correct="s",
    affected_region=(500.0, 2000.0),
    reference_region=(2200.0, 2700.0),
    correction_stop_region=(5000.0, 6000.0),
    smoothing_bins=31,
    signal_threshold_fraction=1e-4,
    factor_limits=(0.5, 2.0),
    wavelength=None,
    time_dim="time",
    altitude_dim="altitude",
    plot=True,
    verbose=True,
):
    """
    Correct an altitude-dependent relative shape distortion between
    parallel (P) and perpendicular (S) lidar channels.

    The function is intended for cases where one polarization channel
    shows an instrumental near-range distortion relative to the other.

    Correction strategy
    -------------------
    1. Estimate the ratio between the channel to be corrected and the
       reference channel.

    2. Estimate the shape correction mainly from ``affected_region``.

    3. Use ``reference_region`` to determine the expected relative
       scaling between the two channels.

    4. Between the end of ``affected_region`` and the beginning of
       ``correction_stop_region``, smoothly taper the correction factor
       toward 1 using a cosine transition.

    5. At and above the lower boundary of ``correction_stop_region``,
       the correction factor is exactly 1.

    6. Soft bounds are applied using a tanh transformation instead of
       hard clipping, avoiding artificial rectangular plateaus.

    Parameters
    ----------
    rcs_p : xarray.DataArray
        Parallel-channel lidar signal. Expected dimensions include
        ``time_dim`` and ``altitude_dim``.

    rcs_s : xarray.DataArray
        Perpendicular-channel lidar signal. Expected dimensions include
        ``time_dim`` and ``altitude_dim``.

    channel_to_correct : {"s", "p"}, default "s"
        Channel affected by the vertical shape distortion.

        - "s": correct S relative to P
        - "p": correct P relative to S

    affected_region : tuple of float, default (500, 2000)
        Altitude range in metres where the instrumental shape distortion
        is expected to be strongest.

    reference_region : tuple of float, default (2200, 2700)
        Altitude range used to estimate the normal relative scaling
        between the two polarization channels.

        This region should contain useful signal and preferably avoid
        strong cloud/aerosol structures.

    correction_stop_region : tuple of float, default (5000, 6000)
        Region where the correction must already be switched off.

        The correction factor reaches exactly 1 at the lower boundary
        and remains 1 above it.

    smoothing_bins : int, default 31
        Rolling-window size, in altitude bins, used to smooth the
        channel ratio and correction factor.

    signal_threshold_fraction : float, default 1e-4
        Fraction of the maximum reference-channel signal below which
        ratio values are considered unreliable.

    factor_limits : tuple of float, default (0.5, 2.0)
        Soft lower and upper bounds for the correction factor.

    wavelength : int, float, str, or None, optional
        Wavelength used only for labels and diagnostics, e.g. 355 or 532.

    time_dim : str, default "time"
        Name of the time dimension.

    altitude_dim : str, default "altitude"
        Name of the altitude dimension.o

    plot : bool, default True
        Produce QA plots showing the original/corrected profiles and
        estimated correction factors.

    verbose : bool, default True
        Print correction diagnostics.

    Returns
    -------
    result : dict
        Dictionary containing:

        ``"rcs_p"``
            Parallel signal, corrected if P was selected.

        ``"rcs_s"``
            Perpendicular signal, corrected if S was selected.

        ``"corrected_channel"``
            Corrected signal for the selected channel.

        ``"shape_factor"``
            Final correction factor actually applied.

        ``"shape_factor_raw"``
            Raw estimated correction factor before tapering and
            soft limiting.

        ``"ratio"``
            Raw channel ratio.

        ``"ratio_smooth"``
            Smoothed channel ratio.

        ``"ratio_reference"``
            Reference channel-ratio value.

    Notes
    -----
    The correction factor is altitude-dependent only and is broadcast
    automatically over the time dimension.

    The input DataArrays are not modified in place.
    """

    # ========================================================
    # 0. Validation
    # ========================================================

    channel_to_correct = channel_to_correct.lower()

    if channel_to_correct not in ("s", "p"):
        raise ValueError(
            "channel_to_correct must be either 's' or 'p'."
        )

    if altitude_dim not in rcs_p.dims:
        raise ValueError(
            f"'{altitude_dim}' not found in rcs_p dimensions."
        )

    if altitude_dim not in rcs_s.dims:
        raise ValueError(
            f"'{altitude_dim}' not found in rcs_s dimensions."
        )

    if time_dim not in rcs_p.dims:
        raise ValueError(
            f"'{time_dim}' not found in rcs_p dimensions."
        )

    if time_dim not in rcs_s.dims:
        raise ValueError(
            f"'{time_dim}' not found in rcs_s dimensions."
        )

    affected_min, affected_max = affected_region
    reference_min, reference_max = reference_region
    stop_min, stop_max = correction_stop_region

    if affected_max >= stop_min:
        raise ValueError(
            "The affected region must end below the beginning "
            "of correction_stop_region."
        )

    if smoothing_bins < 3:
        raise ValueError(
            "smoothing_bins should be at least 3."
        )

    factor_min, factor_max = factor_limits

    if not factor_min < 1.0 < factor_max:
        raise ValueError(
            "factor_limits must contain 1.0, for example (0.5, 2.0)."
        )


    # ========================================================
    # Helper: altitude selection that also works if altitude
    # is stored in descending order
    # ========================================================

    altitude = rcs_p[altitude_dim]

    altitude_values = altitude.values

    ascending_altitude = (
        altitude_values[-1] >= altitude_values[0]
    )

    def _select_altitude(data, zmin, zmax):

        if ascending_altitude:
            return data.sel(
                {altitude_dim: slice(zmin, zmax)}
            )

        return data.sel(
            {altitude_dim: slice(zmax, zmin)}
        )


    # ========================================================
    # 1. Time-mean profiles
    # ========================================================

    p_profile = rcs_p.mean(
        dim=time_dim,
        skipna=True,
    )

    s_profile = rcs_s.mean(
        dim=time_dim,
        skipna=True,
    )


    # ========================================================
    # 2. Define corrected/reference channels
    #
    # ratio is always defined as:
    #
    #     channel_to_correct / reference_channel
    #
    # Therefore the same correction equation can be used for
    # both P and S.
    # ========================================================

    if channel_to_correct == "s":

        correction_profile = s_profile
        reference_profile = p_profile

        original_channel = rcs_s

        label_reference = "P"
        label_uncorrected = "S (uncorrected)"
        label_corrected = "S (corrected)"

    else:

        correction_profile = p_profile
        reference_profile = s_profile

        original_channel = rcs_p

        label_reference = "S"
        label_uncorrected = "P (uncorrected)"
        label_corrected = "P (corrected)"


    # ========================================================
    # 3. Remove unreliable denominator values
    # ========================================================

    reference_max_signal = float(
        np.abs(reference_profile)
        .max(skipna=True)
        .values
    )

    if not np.isfinite(reference_max_signal):
        raise ValueError(
            "Reference-channel profile contains no valid values."
        )

    reference_threshold = (
        signal_threshold_fraction
        * reference_max_signal
    )

    valid_ratio = (
        np.isfinite(correction_profile)
        &
        np.isfinite(reference_profile)
        &
        (
            np.abs(reference_profile)
            > reference_threshold
        )
    )


    # ========================================================
    # 4. Relative channel ratio
    # ========================================================

    ratio = (
        correction_profile
        / reference_profile
    ).where(valid_ratio)


    # ========================================================
    # 5. Robust ratio smoothing
    #
    # Median first:
    # reduces influence from narrow atmospheric structures.
    #
    # Light mean smoothing afterwards:
    # produces a smoother instrumental-shape estimate.
    # ========================================================

    min_periods = max(
        3,
        smoothing_bins // 4,
    )

    ratio_smooth = (
        ratio
        .rolling(
            {
                altitude_dim: smoothing_bins
            },
            center=True,
            min_periods=min_periods,
        )
        .median()
    )

    ratio_smooth = (
        ratio_smooth
        .rolling(
            {
                altitude_dim: 11
            },
            center=True,
            min_periods=3,
        )
        .mean()
    )


    # ========================================================
    # 6. Reference channel ratio
    # ========================================================

    reference_ratio_data = _select_altitude(
        ratio_smooth,
        reference_min,
        reference_max,
    )

    ratio_reference = (
        reference_ratio_data
        .median(
            dim=altitude_dim,
            skipna=True,
        )
    )

    ratio_reference_value = float(
        ratio_reference.values
    )

    if not np.isfinite(ratio_reference_value):

        n_valid = int(
            np.isfinite(
                reference_ratio_data
            )
            .sum()
            .values
        )

        raise ValueError(
            "No valid polarization-channel ratio was found in "
            f"reference_region={reference_region}. "
            f"Valid altitude bins: {n_valid}. "
            "Move reference_region to an altitude range where "
            "both channels have sufficient signal."
        )


    # ========================================================
    # 7. Raw shape correction
    #
    # Desired:
    #
    # corrected / reference = reference_ratio
    #
    # Since:
    #
    # corrected = original * factor
    #
    # factor becomes:
    #
    # reference_ratio / observed_ratio
    # ========================================================

    shape_factor_raw = (
        ratio_reference
        / ratio_smooth
    )


    # ========================================================
    # 8. Smooth raw factor
    # ========================================================

    shape_factor_smooth = (
        shape_factor_raw
        .rolling(
            {
                altitude_dim: smoothing_bins
            },
            center=True,
            min_periods=min_periods,
        )
        .median()
    )


    # ========================================================
    # 9. Apply soft bounds
    #
    # tanh is used instead of .clip(), because hard clipping
    # creates flat rectangular sections.
    # ========================================================

    factor_above_one = (
        1.0
        +
        (factor_max - 1.0)
        * np.tanh(
            (
                shape_factor_smooth - 1.0
            )
            /
            (factor_max - 1.0)
        )
    )

    factor_below_one = (
        1.0
        -
        (1.0 - factor_min)
        * np.tanh(
            (
                1.0 - shape_factor_smooth
            )
            /
            (1.0 - factor_min)
        )
    )

    shape_factor_soft = xr.where(
        shape_factor_smooth >= 1.0,
        factor_above_one,
        factor_below_one,
    )


    # ========================================================
    # 10. Fill occasional internal gaps
    # ========================================================

    shape_factor_core = (
        shape_factor_soft
        .interpolate_na(
            dim=altitude_dim,
            method="linear",
        )
    )


    # ========================================================
    # 11. Factors at boundaries of main affected region
    # ========================================================

    lower_boundary_factor = (
        shape_factor_core.sel(
            {
                altitude_dim: affected_min
            },
            method="nearest",
        )
    )

    upper_boundary_factor = (
        shape_factor_core.sel(
            {
                altitude_dim: affected_max
            },
            method="nearest",
        )
    )

    lower_boundary_value = float(
        lower_boundary_factor.values
    )

    upper_boundary_value = float(
        upper_boundary_factor.values
    )

    if not np.isfinite(lower_boundary_value):
        lower_boundary_value = 1.0

    if not np.isfinite(upper_boundary_value):
        upper_boundary_value = 1.0


    # ========================================================
    # 12. Smooth cosine taper:
    #
    # affected_max ---------> stop_min
    #
    # factor at affected_max -> 1.0
    #
    # The cosine taper has zero slope at both ends, reducing
    # artificial transitions.
    # ========================================================

    taper_position = (
        (
            altitude - affected_max
        )
        /
        (
            stop_min - affected_max
        )
    )

    taper_position = taper_position.clip(
        min=0.0,
        max=1.0,
    )

    taper_weight = (
        0.5
        *
        (
            1.0
            +
            np.cos(
                np.pi * taper_position
            )
        )
    )

    taper_factor = (
        1.0
        +
        (
            upper_boundary_value - 1.0
        )
        *
        taper_weight
    )


    # ========================================================
    # 13. Construct final correction
    #
    # altitude < affected_min:
    #     constant correction
    #
    # affected_min -> affected_max:
    #     estimated shape correction
    #
    # affected_max -> stop_min:
    #     cosine taper toward 1
    #
    # altitude >= stop_min:
    #     exactly 1
    # ========================================================

    shape_factor = xr.where(
        altitude < affected_min,

        lower_boundary_value,

        xr.where(
            altitude <= affected_max,

            shape_factor_core,

            xr.where(
                altitude < stop_min,

                taper_factor,

                1.0,
            ),
        ),
    )

    shape_factor = shape_factor.where(
        np.isfinite(shape_factor),
        1.0,
    )


    # ========================================================
    # 14. Apply correction
    #
    # shape_factor is altitude-only, so xarray broadcasts it
    # automatically over time.
    # ========================================================

    corrected_channel = (
        original_channel
        * shape_factor
    )


    # ========================================================
    # 15. Build output P and S arrays
    # ========================================================

    if channel_to_correct == "s":

        rcs_p_out = rcs_p.copy()
        rcs_s_out = corrected_channel

        reference_plot = p_profile

    else:

        rcs_p_out = corrected_channel
        rcs_s_out = rcs_s.copy()

        reference_plot = s_profile


    uncorrected_plot = (
        original_channel.mean(
            dim=time_dim,
            skipna=True,
        )
    )

    corrected_plot = (
        corrected_channel.mean(
            dim=time_dim,
            skipna=True,
        )
    )


    # ========================================================
    # 16. Labels
    # ========================================================

    wavelength_label = (
        f"{wavelength} nm "
        if wavelength is not None
        else ""
    )


    # ========================================================
    # 17. QA plot
    # ========================================================

    if plot:

        fig, axs = plt.subplots(
            1,
            2,
            figsize=(13, 4),
            sharex=True,
        )

        # ----------------------------------------------------
        # Profiles
        # ----------------------------------------------------

        axs[0].plot(
            reference_plot[altitude_dim],
            reference_plot,
            label=(
                f"{wavelength_label}"
                f"{label_reference}"
            ),
        )

        axs[0].plot(
            uncorrected_plot[altitude_dim],
            uncorrected_plot,
            label=(
                f"{wavelength_label}"
                f"{label_uncorrected}"
            ),
        )

        axs[0].plot(
            corrected_plot[altitude_dim],
            corrected_plot,
            label=(
                f"{wavelength_label}"
                f"{label_corrected}"
            ),
        )

        axs[0].axvspan(
            affected_min,
            affected_max,
            alpha=0.12,
            label="Main correction region",
        )

        axs[0].axvspan(
            stop_min,
            stop_max,
            alpha=0.12,
            label="Correction-stop region",
        )

        axs[0].set(
            title=(
                f"{wavelength_label}"
                "photon-counting profiles"
            ),
            xlabel="Altitude (m)",
            ylabel="Lidar signal",
        )

        axs[0].legend()


        # ----------------------------------------------------
        # Correction factor
        # ----------------------------------------------------

        axs[1].plot(
            shape_factor_raw[altitude_dim],
            shape_factor_raw,
            alpha=0.35,
            label="Raw estimated factor",
        )

        axs[1].plot(
            shape_factor[altitude_dim],
            shape_factor,
            linewidth=2,
            label=(
                f"{channel_to_correct.upper()} "
                "applied factor"
            ),
        )

        axs[1].axhline(
            1.0,
            linestyle="--",
            linewidth=1,
            label="No correction",
        )

        axs[1].axvspan(
            affected_min,
            affected_max,
            alpha=0.12,
            label="Main correction region",
        )

        axs[1].axvspan(
            stop_min,
            stop_max,
            alpha=0.12,
            label="Correction-stop region",
        )

        axs[1].axvline(
            affected_max,
            linestyle=":",
            linewidth=1,
        )

        axs[1].axvline(
            stop_min,
            linestyle=":",
            linewidth=1,
        )

        axs[1].set(
            title=(
                f"{wavelength_label}"
                "shape correction"
            ),
            xlabel="Altitude (m)",
            ylabel="Multiplication factor",
        )

        axs[1].legend()


        for ax in axs:

            ax.grid(
                alpha=0.25,
            )

        plt.tight_layout()
        plt.show()
        plt.close()


    # ========================================================
    # 18. Diagnostics
    # ========================================================

    if verbose:

        print(
            f"\n{wavelength_label}"
            "polarization shape correction"
        )

        print(
            "-" * 45
        )

        print(
            f"Corrected channel       : "
            f"{channel_to_correct.upper()}"
        )

        print(
            f"Main correction region  : "
            f"{affected_min:.0f}-"
            f"{affected_max:.0f} m"
        )

        print(
            f"Reference-ratio region  : "
            f"{reference_min:.0f}-"
            f"{reference_max:.0f} m"
        )

        print(
            f"Reference ratio         : "
            f"{ratio_reference_value:.6g}"
        )

        print(
            f"Taper region            : "
            f"{affected_max:.0f}-"
            f"{stop_min:.0f} m"
        )

        print(
            f"Factor at "
            f"{affected_max:.0f} m       : "
            f"{upper_boundary_value:.4f}"
        )

        print(
            f"Factor at >= "
            f"{stop_min:.0f} m      : "
            f"1.0000"
        )


    # ========================================================
    # 19. Return results
    # ========================================================

    return {
        "rcs_p": rcs_p_out,
        "rcs_s": rcs_s_out,
        "corrected_channel": corrected_channel,
        "shape_factor": shape_factor,
        "shape_factor_raw": shape_factor_raw,
        "ratio": ratio,
        "ratio_smooth": ratio_smooth,
        "ratio_reference": ratio_reference_value,
    }


# Source-preserving helpers extracted from the raw preprocessing notebook.

def raw_notebook_time_difference_hours(value):
    import numpy as np
    import pandas as pd
    from datetime import timedelta
    'Convert a numeric/timedelta/human-readable separation to hours.'
    if isinstance(value, (pd.Timedelta, np.timedelta64, timedelta)):
        return pd.to_timedelta(value).total_seconds() / 3600
    if isinstance(value, (int, float, np.number)):
        return float(value)
    text = str(value).strip().lower()
    parts = text.split()
    if len(parts) < 2:
        raise ValueError(f'Unsupported sonde time difference: {value!r}')
    amount = float(parts[0])
    unit = parts[1].rstrip('s')
    factors = {'second': 1 / 3600, 'minute': 1 / 60, 'hour': 1, 'day': 24}
    if unit not in factors:
        raise ValueError(f'Unsupported sonde time unit: {parts[1]!r}')
    return amount * factors[unit]


def raw_notebook_calc_att_beta_molecular(beta_m_array, alpha_m_array, altitude_n_array, *, cumtrapz):
    import numpy as np
    '\n    Calculate the attenuated molecular backscatter coefficients.\n    '
    beta_m = beta_m_array
    alpha_m = alpha_m_array
    cum_alpha_m = cumtrapz(alpha_m, x=altitude_n_array, initial=0)
    att_beta_m = beta_m * np.exp(-2 * cum_alpha_m)
    return att_beta_m


def raw_notebook_fill_time_gaps_preserve_original(ds, time_dim='time'):
    import numpy as np
    ds = ds.sortby(time_dim)
    time_values = ds[time_dim].values
    if len(time_values) < 2:
        print('Not enough time points to check gaps.')
        return ds
    time_diffs = np.diff(time_values)
    positive_diffs = time_diffs[time_diffs > np.timedelta64(0, 'ns')]
    if len(positive_diffs) == 0:
        print('Could not determine a valid expected time step.')
        return ds
    unique_diffs, counts = np.unique(positive_diffs, return_counts=True)
    expected_diff = unique_diffs[np.argmax(counts)]
    print(f'Expected time step inferred from dataset: {expected_diff}')
    gap_indices = np.where(time_diffs > expected_diff)[0]
    if len(gap_indices) == 0:
        print('No gaps found in time dimension')
        return ds
    print(f'Found {len(gap_indices)} gaps in time dimension')
    missing_times_all = []
    for idx in gap_indices:
        start_time = time_values[idx]
        end_time = time_values[idx + 1]
        print(f'  Gap from {start_time} to {end_time} (duration: {time_diffs[idx]})')
        missing_times = np.arange(start_time + expected_diff, end_time, expected_diff, dtype='datetime64[ns]')
        print(f'  Filling with {len(missing_times)} missing time steps')
        if len(missing_times) > 0:
            missing_times_all.append(missing_times)
    if len(missing_times_all) == 0:
        print('No intermediate missing timestamps generated.')
        return ds
    missing_times_all = np.concatenate(missing_times_all)
    full_time = np.sort(np.unique(np.concatenate([time_values, missing_times_all])))
    old_n = ds.sizes[time_dim]
    ds_filled = ds.reindex({time_dim: full_time})
    new_n = ds_filled.sizes[time_dim]
    print(f'Original number of time steps: {old_n}')
    print(f'New number of time steps after filling gaps: {new_n}')
    print(f'Added {new_n - old_n} missing time steps')
    return ds_filled

