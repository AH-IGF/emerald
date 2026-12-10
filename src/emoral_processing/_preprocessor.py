"""
Preprocessor
===========

This module provides functionalities for:
- Average both raw and dark signals
- Dark substraction
- BG substraction

- Deadtime Correction

Author: Afwan Hafiz
Created: 21.07.2023
"""
import os
import sys
try: import _main, _error
except: from emoral_processing import _main, _error
from emoral_processing._smoothing import smooth_data_2D, dynamic_MA, dynamic_MA_SA, dynamic_savgol_filter, savgol_filter # options are dynamic_MA and dynamic_MA_SA
from emoral_processing._main import get_file_paths
import xarray as xr
import numpy as np
import pandas as pd
import uncertainties as unc
import uncertainties.unumpy as unp
from datetime import datetime, timedelta
from emoral_processing._preprocessingHelper import InterpData
from emoral_processing._helper_functions import absolute_uncertainty, relative_uncertainty
from emoral_processing._main import readerFunctions
readers = readerFunctions()
calcInterp = InterpData()
# from numba import jit
# optional 
try: import cupy as cp
except ImportError:
    print("CuPy is not installed. Falling back to NumPy if available.")


def save_signal_matrix_to_xarray(signal_matrix, altitude_update, date_matrix, acquisition_time_matrix, 
                                 dateTime_matrix, ch_name, ch_id, saveFile, campaign_name, file_path,
                                 smoothSig=False, smoothMethod=None, rangeCorrectedTag=True, 
                                 normalizeTag=False):
    """
    Create an `xarray.Dataset` from a 2‑D signal matrix and optionally save it to NetCDF.

    Parameters
    ----------
    signal_matrix : np.ndarray
        2‑D signal array with shape ``(altitude, time)``.
    altitude_update : array-like
        Altitude coordinate corresponding to the first axis of ``signal_matrix``.
    date_matrix : sequence
        Per-profile date information (kept as a global attribute).
    acquisition_time_matrix : sequence
        Acquisition time for each profile, stored as a ``time`` coordinate
        named ``acquisition_time``.
    dateTime_matrix : sequence of datetime-like
        Full datetime stamps used as the ``time`` coordinate.
    ch_name : str
        Human-readable channel name, stored as a global attribute.
    ch_id : str or int
        Channel identifier, stored as a global attribute.
    saveFile : bool
        If ``True``, the dataset is written to NetCDF on disk.
    campaign_name : str
        Campaign identifier used in the output filename.
    file_path : str
        Directory where the NetCDF file will be written.
    smoothSig : bool, optional
        If ``True``, indicates that the signal has been smoothed.
    smoothMethod : str or None, optional
        Name of the smoothing method used (stored in attributes).
    rangeCorrectedTag : bool, optional
        Flag indicating whether the signal is range–corrected.
    normalizeTag : bool, optional
        Flag indicating whether the signal has been normalized.

    Returns
    -------
    xarray.Dataset
        Dataset containing the ``lidar_signal`` variable and associated
        coordinates and metadata.
    """
    # Create an xarray Dataset
    if smoothSig:
        smoothing = smoothMethod
    else:
        smoothing = 'None'
        
    if rangeCorrectedTag:
        rangeCorrected = 'True'
    else:
        rangeCorrected = 'False'
        
    if normalizeTag:
        normalized = 'True'
    else:
        normalized = 'False'
        
    ds = xr.Dataset(
        {
            "lidar_signal": (["altitude", "time"], signal_matrix),
            
        },
        coords={
            "altitude": altitude_update,
            "time": dateTime_matrix,      
            "acquisition_time": ('time', acquisition_time_matrix)      
        },
        attrs={
            "channel_name": ch_name,
            "channel_id": ch_id,
            "date": list(date_matrix),
            "range_corrected": rangeCorrected,
            "normalized": normalized,
            "smoothing": smoothing,
        }
    )
    
    if saveFile:
        # Save the Dataset to a NetCDF file
        ds.to_netcdf(f'{file_path}\\{campaign_name}_{ch_name}.nc')
        print(f"Signal matrix saved to {file_path}")
        
    return ds


def save_signal_matrix_to_xarray_v0(signal_matrix, altitude_update, date_matrix, acquisition_time_matrix, dateTime_matrix, ch_name, saveFile, campaign_name, file_path):
    """
    Save the signal matrix to an xarray Dataset and store it in a NetCDF file.

    Parameters:
    signal_matrix (np.array): The signal matrix to be saved.
    altitude_update (np.array): The altitude dimension.
    date_matrix (list): The dates dimension.
    acquisition_time_matrix (list): The time dimension.
    dateTime_matrix (list): The datetime dimension.
    ch_name (str): The channel name to be saved as a global attribute.
    saveFile (bool): Flag to save the file.
    campaign_name (str): The campaign name to be used in the file name.
    file_path (str): The path where the NetCDF file will be saved.
    """
    # Create an xarray Dataset
    if smoothSig:
        smoothing = smoothMethod
    else:
        smoothing = 'None'
        
    if rangeCorrectedTag:
        rangeCorrected = 'True'
    else:
        rangeCorrected = 'False'
        
    if normalizeTag:
        normalized = 'True'
    else:
        normalized = 'False'
        
    ds = xr.Dataset(
        {
            "signal_matrix": (["altitude", "time"], signal_matrix),
            
        },
        coords={
            "altitude": altitude_update,
            "time": dateTime_matrix,      
            "acquisition_time": ('time', acquisition_time_matrix)      
        },
        attrs={
            "channel_name": ch_name,
            "date": list(date_matrix),
            "range_corrected": rangeCorrected,
            "normalized": normalized,
            "smoothing": smoothing,
        }
    )
    
    if saveFile:
        # Save the Dataset to a NetCDF file
        ds.to_netcdf(f'{file_path}\\{campaign_name}_{ch_name}.nc')
        print(f"Signal matrix saved to {file_path}")
        
    return ds


def save_signal_matrix_to_xarray_v1(signal_matrix, altitude_update, date_matrix, acquisition_time_matrix, 
                                 dateTime_matrix, ch_name, ch_id, saveFile, campaign_name, file_path,
                                 smoothSig=False, smoothMethod=None, rangeCorrectedTag=True, normalizeTag=False):
    """
    Save the signal matrix to an xarray Dataset and store it in a NetCDF file.

    Parameters:
    signal_matrix (np.array): The signal matrix to be saved.
    altitude_update (np.array): The altitude dimension.
    date_matrix (list): The dates dimension.
    acquisition_time_matrix (list): The time dimension.
    dateTime_matrix (list): The datetime dimension.
    ch_name (str): The channel name to be saved as a global attribute.
    saveFile (bool): Flag to save the file.
    campaign_name (str): The campaign name to be used in the file name.
    file_path (str): The path where the NetCDF file will be saved.
    """
    # Create an xarray Dataset
    if smoothSig:
        smoothing = smoothMethod
    else:
        smoothing = 'None'
        
    if rangeCorrectedTag:
        rangeCorrected = 'True'
    else:
        rangeCorrected = 'False'
        
    if normalizeTag:
        normalized = 'True'
    else:
        normalized = 'False'
        
    ds = xr.Dataset(
        {
            "lidar_signal": (["altitude", "time"], signal_matrix),
            
        },
        coords={
            "altitude": altitude_update,
            "time": dateTime_matrix,      
            "acquisition_time": ('time', acquisition_time_matrix)      
        },
        attrs={
            "channel_name": ch_name,
            "channel_id": ch_id,
            "date": list(date_matrix),
            "range_corrected": rangeCorrected,
            "normalized": normalized,
            "smoothing": smoothing,
        }
    )
    
    if saveFile:
        # Save the Dataset to a NetCDF file
        ds.to_netcdf(f'{file_path}\\{campaign_name}_{ch_name}.nc')
        print(f"Signal matrix saved to {file_path}")
        
    return ds



class FilesAveraging:
    """
    Helper routines to build averaged raw and dark-signal collections for a campaign.

    The methods in this class operate on directories of converted lidar files
    (text or NetCDF) and produce dictionaries of paths, dates and averaged
    data frames that are then consumed by later preprocessing steps.
    """

    @staticmethod
    def create_dict_data(converted_dir, dark_dir, meta_dict, file_format, campaign, selection=False, duration=30):
        """
        Build file-path dictionaries for raw and dark signals for a given campaign.

        Parameters
        ----------
        converted_dir : str
            Directory containing converted lidar files (e.g. text or NetCDF).
        dark_dir : str
            Directory containing converted dark files.
        meta_dict : dict
            Campaign metadata including selected dates and time windows, e.g.
            keys like ``f"{campaign}_date"`` and ``f"{campaign}_time"``.
        file_format : str
            Glob pattern for file selection (e.g. ``"*.txt"``).
        campaign : str
            Campaign identifier used to filter file names.
        selection : bool, optional
            If ``True``, restricts raw files to the dates/times defined in
            ``meta_dict``; if ``False`` all available files are used.
        duration : int, optional
            Length of the measurement window in minutes used when
            ``selection=True``.

        Returns
        -------
        raw_dict : dict
            Dictionary with one key ``f"{campaign}_paths"`` listing raw file paths.
        drk_dict : dict
            Dictionary with one key ``f"{campaign}_paths"`` listing dark file paths.
        """
        raw_dict, drk_dict, raw_dict_date, drk_dict_date = {}, {}, {}, {}  # empty dictionaries
        print(f'\n\nAll raw data for {campaign}')
        list_paths = _main.getfilespath(converted_dir, file_format, campaign=campaign)
        files, dates, meta_data = [], [], []
        for path in list_paths:
            date = path.split('\\')[-2]  # change back to 4 while running this program from personal laptop

            # --> Filter Data based on the selected dates and measurement time
            # --> modification of the previous function, where the seelction were perfome in the averaging modules
            if selection:
                if any(set_date in date for set_date in meta_dict[f'{campaign}_date']):
                    dates.append(date)
                    # datetime = path.split('\\')[-1]
                    mea_time = int(f'{path[-13:-11]}{path[-10:-8]}')  # --measurement time
                    startimes = meta_dict[f'{campaign}_time']
                    for startime in startimes:
                        # print(startime, mea_time)
                        if mea_time >= startime and mea_time <= (startime + duration):
                            with open(path,
                                      'r') as file:  # --> additional selection, to avoid test data selected in the process
                                meta = file.readlines()[1].split()
                                if len(meta[0]) > 1 and meta[
                                    0].lower() in campaign:  # filter data based on the meta data information, only select measurement data with the same campaign name (string) in the
                                    # printselection
                                    dates.append(date)
                                    files.append(path)
                                    meta_data.append(meta)
                                    # print(meta)
            elif selection == False:
                files = list_paths  # --> no filteration was perform
        print(f'Selected files: {len(files)}')
        raw_dict[f'{campaign}_paths'] = files  # files # initially list_paths
        raw_dict_date[f'{campaign}_dates'] = list(set(dates))
        raw_dict_date[f'{campaign}_meta'] = meta_data

        # ===> Dark files part:
        print(f'\nDark data for {campaign}')
        list_paths = _main.getfilespath(dark_dir, file_format, campaign=campaign)
        dates = []
        for path in list_paths:
            date = path.split('\\')[-2]
            dates.append(date)
        drk_dict[f'{campaign}_paths'] = list_paths
        drk_dict_date[f'{campaign}_dates'] = list(set(dates))
        return raw_dict, drk_dict

    @staticmethod
    def avg_files(_dict, campaign, date, startime=None, stoptime=None, error=False):
        """
        Average a set of raw or dark files over a given time interval.

        Parameters
        ----------
        _dict : dict
            Dictionary created by `create_dict_data` containing a
            ``f"{campaign}_paths"`` key with full file paths.
        campaign : str
            Campaign name used as key prefix in ``_dict``.
        date : str
            Date string used to select files (e.g. ``"20220923_bucharest"``).
        startime : int or None, optional
            Start time in HHMM (e.g. 1900) used to further restrict selected
            files; if ``None``, all times for that date are used.
        stoptime : int or None, optional
            End time in HHMM; only used when ``startime`` is provided.
        error : bool, optional
            If ``True``, return both mean and standard deviation data frames;
            if ``False``, only the mean is returned.

        Returns
        -------
        pandas.DataFrame or tuple[pandas.DataFrame, pandas.DataFrame] or None
            Averaged data frame (and optional standard deviation) for the
            selected files. Returns ``None`` if no files match the criteria.
        """
        filenames = [filename for filename in _dict[f"{campaign}_paths"] if
                     f'{date}' in filename]  # filter path based in the given criteria
        # print(filenames)
        if startime != None and stoptime != None:  # only if startime and stop time are specified -> for raw data
            filter_files = []
            for file in filenames:
                mea_time = int(f'{file[-13:-11]}{file[-10:-8]}')  # --measurement time
                # print(mea_time)
                if mea_time >= startime and mea_time <= stoptime:
                    # print(file)
                    filter_files.append(file)
            filenames = filter_files
        # else:
        if error == True:
            if len(filenames) > 1:
                col, row = get_header_rows('empty', filenames, 0)
                df_avg, df_std = average_dataframes('empty', filenames, 0, row)
                df_avg, df_std = col_correct(df_avg), col_correct(df_std)
                return df_avg, df_std
            else:
                print(f"no file in {date} between {startime} - {stoptime}")

        else:
            if len(filenames) > 1:
                col, row = get_header_rows('empty', filenames, 0)
                df_avg = average_files('empty', filenames, 0, row)
                df_avg = col_correct(df_avg)
                return df_avg
            else:
                print(f"no drk file in {date} between {startime} - {stoptime}")

    @staticmethod
    # Calculate average and standard deviation over time dimension for Raw_Lidar_Data
    def average_data_from_nc(ds: xr.Dataset):
        """
        Average lidar and background signals over time from an SCC‑converted NetCDF.

        Parameters
        ----------
        ds : xarray.Dataset
            Dataset containing at least ``Raw_Lidar_Data`` and
            ``Background_Profile`` variables and a ``channel_str`` coordinate.

        Returns
        -------
        avg_raw_lidar_data_df : pandas.DataFrame
            Mean of ``Raw_Lidar_Data`` over time, one column per channel.
        std_raw_lidar_data_df : pandas.DataFrame
            Standard deviation of ``Raw_Lidar_Data`` over time.
        avg_background_profile_df : pandas.DataFrame
            Mean of ``Background_Profile`` over ``time_bck``.
        std_background_profile_df : pandas.DataFrame
            Standard deviation of ``Background_Profile`` over ``time_bck``.
        """
        ds = generate_ch_names(ds)  # introduce the channel names
        avg_raw_lidar_data = ds['Raw_Lidar_Data'].mean(dim='time')  # .values.transpose()
        std_raw_lidar_data = ds['Raw_Lidar_Data'].std(dim='time')  # .values.transpose()

        # Calculate average and standard deviation over time_bck dimension for Background_Profile
        avg_background_profile = ds['Background_Profile'].mean(dim='time_bck')  # .values.transpose()
        std_background_profile = ds['Background_Profile'].std(dim='time_bck')  # .values.transpose()

        # Convert the xarray DataArrays to pandas DataFrames
        avg_raw_lidar_data_df = avg_raw_lidar_data.to_pandas().T
        std_raw_lidar_data_df = std_raw_lidar_data.to_pandas().T
        avg_background_profile_df = avg_background_profile.to_pandas().T
        std_background_profile_df = std_background_profile.to_pandas().T

        # Extracting channel_ID values for column naming
        # channel_ids = ds['channel_ID'].values
        channel_ids = ds['channel_str'].values
        # Rename the columns with channel_ID
        avg_raw_lidar_data_df.columns = [f"{str(cid)}" for cid in channel_ids]
        std_raw_lidar_data_df.columns = [f"{str(cid)}" for cid in channel_ids]
        avg_background_profile_df.columns = [f"{str(cid)}" for cid in channel_ids]
        std_background_profile_df.columns = [f"{str(cid)}" for cid in channel_ids]

        return avg_raw_lidar_data_df, std_raw_lidar_data_df, avg_background_profile_df, std_background_profile_df

    @staticmethod
    def create_avg_dict(meta_dict, raw_dict, raw_dict_date, drk_dict, drk_dict_date, campaign, duration, error=False):
        """
        Build dictionaries of averaged raw and dark signals for all selected dates.

        Parameters
        ----------
        meta_dict : dict
            Campaign metadata containing selected dates and start times
            (e.g. ``f"{campaign}_date"`` and ``f"{campaign}_time"``).
        raw_dict : dict
            Raw file-path dictionary returned by `create_dict_data`.
        raw_dict_date : dict
            Additional raw-file metadata (dates, meta information).
        drk_dict : dict
            Dark file-path dictionary returned by `create_dict_data`.
        drk_dict_date : dict
            Additional dark-file metadata (dates).
        campaign : str
            Campaign identifier.
        duration : int
            Duration of the averaging window in minutes (e.g. 30, 45, 59).
        error : bool, optional
            If ``True``, store both means and standard deviations; otherwise
            only means are stored.

        Returns
        -------
        tuple
            If ``error=True``:
                ``(avg_raw_dict, std_raw_dict, avg_drk_dict, std_drk_dict)``.
            Otherwise:
                ``(avg_raw_dict, avg_drk_dict)``.
        """
        avg_drk_dict = {}
        std_drk_dict = {}
        # --- dark data part
        print(f"\nFilling dictionaries with {campaign} data")
        for date in drk_dict_date[f"{campaign}_dates"]:
            if error == True:
                avg_drk, std_drk = avg_files(drk_dict, campaign=campaign, date=date,
                                             error=error)  # dictionary containing the averaged dark signal of each day store in the form of dataframe
                avg_drk_dict[f'drk_{campaign}_{date}'] = avg_drk
                std_drk_dict[f'drk_{campaign}_{date}_std'] = std_drk  # string errors data
                print(f"\nDictionaries Filled with {campaign} data")
            else:
                avg_drk_dict[f'drk_{campaign}_{date}'] = avg_files(drk_dict, campaign=campaign, date=date,
                                                                   error=error)  # dictionary containing the averaged dark signal of each day store in the form of dataframe
                print(f"\nDictionaries Filled with {campaign} data")

        # --- raw data part
        avg_raw_dict, std_raw_dict = {}, {}
        for date in meta_dict[f'{campaign}_date']:
            for date_file in raw_dict_date[f'{campaign}_dates']:
                if date in date_file:
                    for startime in meta_dict[f'{campaign}_time']:
                        print(f"selected Datetime: {date} at {startime}\tData Date: {date_file}")
                        try:
                            # mea_time = int(f'{file[-13:-11]}{file[-10:-8]}')#--
                            if error == True:
                                avg_raw, std_raw = avg_files(raw_dict, campaign=campaign, date=date, startime=startime,
                                                             stoptime=(startime + duration),
                                                             error=error)  # dictionary containing the averaged dark signal of each day store in the form of dataframe
                                avg_raw_dict[f'nrm_{campaign}_{date_file}_{startime}'] = avg_raw
                                std_raw_dict[f'nrm_{campaign}_{date_file}_{startime}_std'] = std_raw
                            else:
                                avg_raw_dict[f'nrm_{campaign}_{date_file}_{startime}'] = avg_files(raw_dict,
                                                                                                   campaign=campaign,
                                                                                                   date=date,
                                                                                                   startime=startime,
                                                                                                   stoptime=(
                                                                                                           startime + duration),
                                                                                                   error=error)  # dictionary containing the averaged dark signal of each day store in the form of dataframe

                        except Exception as e:
                            print(f'\t---> {e}\nno data after {startime} for {campaign}')
        if error == True:
            return avg_raw_dict, std_raw_dict, avg_drk_dict, std_drk_dict
        else:
            return avg_raw_dict, avg_drk_dict

def dataLabel(dataframe):
    labelPC = [label for label in dataframe.columns if '_ph' in label and 'Unnamed' not in label and 'alt' not in label]
    labelAD = [label for label in dataframe.columns if '_an' in label and 'Unnamed' not in label and 'alt' not in label]
    labelAL = [label for label in dataframe.columns if 'Unnamed' not in label and 'alt' not in label]
    return labelAL, labelAD, labelPC

def calc_overlap_function(lidar_rcs, 
                          lidar_ranges, 
                          full_overlap_range=550):
    """Return the dimensionless geometrical overlap fraction ``O(r)``.

    The returned values describe the fraction of the receiver field of view
    overlapped by the laser beam.  They are *not* an inverse correction.
    Correct a signal with :func:`apply_overlap_correction` rather than
    multiplying by this function's output.
    """
    overlap_function = [0.0 ,
                        3.5303934199426066e-05 ,
                        0.00013260009830349625 ,
                        0.0002859435889728007 ,
                        0.0004904984224957083 ,
                        0.0007566256589622588 ,
                        0.0010577522493043492 ,
                        0.0014189451769134045 ,
                        0.001848693333980949 ,
                        0.0023489725572889606 ,
                        0.0033021718083251148 ,
                        0.004933017051235712 ,
                        0.006897286593264181 ,
                        0.009502163894195224 ,
                        0.012978016038314374 ,
                        0.01741906375981332 ,
                        0.023339382652511415 ,
                        0.030744763083999933 ,
                        0.039824530695996126 ,
                        0.05082580035808928 ,
                        0.06375116990438232 ,
                        0.07867800185603513 ,
                        0.09560561711730092 ,
                        0.11435594910423717 ,
                        0.13469920538661467 ,
                        0.15650420238211954 ,
                        0.17962421786836558 ,
                        0.2038115225375539 ,
                        0.22888920252775297 ,
                        0.2547490465588534 ,
                        0.28115461426346366 ,
                        0.30802390726284495 ,
                        0.3351988279894215 ,
                        0.3626750396823484 ,
                        0.3904435279032047 ,
                        0.4182852237525403 ,
                        0.4463502973590289 ,
                        0.4747386813374166 ,
                        0.5033191335244875 ,
                        0.5319957910481035 ,
                        0.5607350360718412 ,
                        0.5893659287288349 ,
                        0.6179633627324136 ,
                        0.6462108648839161 ,
                        0.6739690192445831 ,
                        0.7012032646228952 ,
                        0.7275417160944185 ,
                        0.752800531241074 ,
                        0.7768443445336644 ,
                        0.7995667709906736 ,
                        0.8208609725658135 ,
                        0.8408831234976775 ,
                        0.8591527779999035 ,
                        0.8756787542174748 ,
                        0.8908988539408003 ,
                        0.9048901624113208 ,
                        0.9173557121114654 ,
                        0.9286024722425253 ,
                        0.9389243081560583 ,
                        0.9479604889553507 ,
                        0.9562789572613423 ,
                        0.963485259738838 ,
                        0.9697530685422567 ,
                        0.9756283771466522 ,
                        0.9803091083676769 ,
                        0.9843843314412979 ,
                        0.9883051593890635 ,
                        0.9913713611736636 ,
                        0.9939573358542841 ,
                        0.9960929038826832 ,
                        0.9974015605199152 ,
                        0.9985495874486845 ,
                        0.9994812655798857 ,
                        0.9996881103923307 ,
                        1.0]
    range_values = np.asarray(lidar_ranges, dtype=float)
    if range_values.ndim != 1 or range_values.size == 0:
        raise ValueError("lidar_ranges must be a non-empty one-dimensional array.")
    if len(lidar_rcs) != range_values.size:
        raise ValueError(
            "lidar_rcs and lidar_ranges must contain the same number of samples."
        )
    if not np.all(np.isfinite(range_values)):
        raise ValueError("lidar_ranges contains NaN or infinite values.")
    if np.any(np.diff(range_values) <= 0):
        raise ValueError("lidar_ranges must be strictly increasing.")
    if not np.isfinite(full_overlap_range) or full_overlap_range <= 0:
        raise ValueError("full_overlap_range must be a positive finite value.")

    overlap_range = np.linspace(0, full_overlap_range, len(overlap_function))
    corrected_overlap = np.interp(
        range_values,
        overlap_range,
        np.asarray(overlap_function),
        left=overlap_function[0],
        right=1.0,
    )
    corrected_overlap = np.clip(corrected_overlap, 0.0, 1.0)

    if isinstance(lidar_ranges, xr.DataArray):
        dim = lidar_ranges.dims[0]
        overlap = xr.DataArray(
            corrected_overlap,
            dims=(dim,),
            coords={dim: lidar_ranges.values},
            name='overlap_function',
        )
        overlap.attrs.update({
            'long_name': 'geometrical overlap function O(r)',
            'units': '1',
            'representation': 'O(r)',
            'correction_equation': 'signal_corrected = signal_measured / O(r)',
            'full_overlap_range_m': float(full_overlap_range),
        })
        return overlap
    if isinstance(lidar_rcs, xr.DataArray) and 'altitude' in lidar_rcs.coords:
        overlap = xr.DataArray(
            corrected_overlap,
            dims=('altitude',),
            coords={'altitude': range_values},
            name='overlap_function',
        )
        overlap.attrs.update({
            'long_name': 'geometrical overlap function O(r)',
            'units': '1',
            'representation': 'O(r)',
            'correction_equation': 'signal_corrected = signal_measured / O(r)',
            'full_overlap_range_m': float(full_overlap_range),
        })
        return overlap
    return corrected_overlap


def apply_overlap_correction(signal, overlap_function, min_overlap=0.05):
    """Correct a measured lidar quantity by dividing by ``O(r)`` safely.

    Values for which the overlap fraction is non-finite or smaller than
    ``min_overlap`` are masked because inverse correction would amplify noise
    without a defensible bound.  Xarray inputs retain labelled broadcasting.
    """
    if not np.isfinite(min_overlap) or not 0.0 < min_overlap <= 1.0:
        raise ValueError("min_overlap must be finite and in the interval (0, 1].")

    overlap = overlap_function
    overlap_values = np.asarray(overlap, dtype=float)
    finite_overlap = overlap_values[np.isfinite(overlap_values)]
    if finite_overlap.size == 0:
        raise ValueError("overlap_function contains no finite values.")
    if np.any((finite_overlap < 0.0) | (finite_overlap > 1.0)):
        raise ValueError(
            "overlap_function must contain O(r) fractions in the interval [0, 1]."
        )

    if isinstance(overlap, xr.DataArray):
        safe_overlap = overlap.where(np.isfinite(overlap) & (overlap >= min_overlap))
        corrected = signal / safe_overlap
        corrected.attrs = getattr(signal, 'attrs', {}).copy()
        corrected.attrs.update({
            'overlap_correction': 'divided by geometrical overlap function O(r)',
            'minimum_applied_overlap': float(min_overlap),
        })
        return corrected

    safe_overlap = np.where(
        np.isfinite(overlap_values) & (overlap_values >= min_overlap),
        overlap_values,
        np.nan,
    )
    return np.asarray(signal) / safe_overlap
import scipy
class Correction():
    """
    Descrition: Class contains modules for correction performed during preprocessing
    """

    def __init__(self):
        self.columns = None

    def unit_conv_counts_to_MHz(self, photon_data, shots=100, resol=3.75, sampling_rate=150.0):
        
        """
        General:
            Converts photon units from summed counts (licel default) to MHz
            Should be applied before deadtime correction
            
        Input:
            sig: 
                A 2D or 3D xarray with the photon counting lidar data. The units of the photon 
                channels must be raw counts
                
            shots: 
                An integer value gor number of shots used during the measurements            

            resol: 
                A flot number representing the spatial resolution of detector (in meters)            .
                
        Returns:
            
            sig_out: 
                An xarray in the same shape as sig. The units of the photon 
                channels are converted from raw counts to MHz
                
        """
        sig_out = np.nan * photon_data.copy()            
        c_val, c_units, c_error  = scipy.constants.physical_constants["speed of light in vacuum"]
        resol_t = resol / c_val # in second
        resol_t_us = resol_t * 1e-6 # in microsecond
        # equation 1            
        sampl_rate = sampling_rate / resol #===???  cant remember why this was 150
        sig_out = photon_data * sampl_rate / shots  # --> this where it stop in ATLAS
        # equation 2 (from licel programmingManual.pdf)
        # MHz = photon_data * (1/resol_t_us)
        return(sig_out)

    def corr_dead_time(self, photon_data, photon_data_std, dt, unit=1e-3):
        '''
        deadtime correction for photon counting data for nonparallelizable system
        param:
            photon_data (array-like or pandas Series)
            photon_data_std (array-like or pandas Series): uncertainties of photon_data
            dt (float)
        return:
            corrected photon counting (array-like or pandas Series)
        '''
        # Convert photon_data and its uncertainties to uncertain numbers

        # unit_correction = 10 ** -9  # convert nanosecond to second
        unit_correction = unit  # convert nanosecond to second
        correct = photon_data / (1 - (photon_data * (dt * unit_correction)))

        # Extract the nominal values and standard deviations from the uncertain numbers
        correct_err = photon_data_std / (1 - (photon_data * (dt * unit_correction)))

        return correct, correct_err

    def corr_dead_time_v2(self, photon_data, dt=3.06, unit=1e-3):
        '''
        deadtime correction for photon counting data (error propagation was done using uncertainties packages) for nonparallelizable system
        the inpur photon data is uarray (nominal values + uncertainties
        param:
            photon_data (array-like or pandas Series)
            photon_data_std (array-like or pandas Series): uncertainties of photon_data
            dt (float)
        return:
            corrected photon counting (array-like or pandas Series)
        '''
        # Convert photon_data and its uncertainties to uncertain numbers

        # unit_correction = 10 ** -9  # convert nanosecond microsecond
        unit_correction = unit  # convert nanosecond to microsecond
        correctPC = photon_data / (1 - (photon_data * (dt * unit_correction)))

        return correctPC

    def remove_outliners_v_1(self, dataframe, fraction=0.15):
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

    def remove_outliners_GPU_v_1(self, dataframe, fraction=0.15):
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
    def replace_outliers(self, nominal_values, threshold):
        for i in range(10, len(nominal_values) - 1):
            diff = np.abs(nominal_values[i] - nominal_values[i + 1])
            if diff >= threshold:
                nominal_values[i + 1] = nominal_values[i]
        return nominal_values

    def remove_outliers_GPU_v_2(self, dataframe, fraction=0.15):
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

            channel_data_cleaned = Correction.replace_outliers(channel_data, threshold)

            # Reconstruct the uarray with cleaned nominal values and original standard deviations
            # channel_cleaned = unp.uarray(nominal_values_cleaned, std_devs)
            sig_out[label] = channel_data_cleaned  # Update dataframe

        return sig_out  # cleaned DataFrame

    def correct_1st_bin(self, df_sig, dict_first_bin='default'):
        """
        Function:
            First bin (zero bin) correction for analog channels
        Params: 
            df_sig (df) = dataframe of preprocessed signal
            dict_first_bin  (dict)  = dictionary containing the values of first bin
        return:
            (df) corrected first bin for analog
        Note:
            Consult for the correction 
        """
        if dict_first_bin == 'default':
            dict_first_bin = {}  # list of altitude of corrected first bins
            dict_first_bin['355_p'] = 8 #(10)  # * 3.75)
            dict_first_bin['355_s'] = 8#(12)  # * 3.75)
            dict_first_bin['387_o'] = 7#(8)  # * 3.75)
            dict_first_bin['408_o'] = 5#(8)  # * 3.75)
            dict_first_bin['470_o'] = 25
            dict_first_bin['607_o'] = 6
            dict_first_bin['532_p'] = 7
            dict_first_bin['532_s'] = 7#(12)  # * 3.75)
            dict_first_bin['1064']  = 8

        else:
            print('custom bins')
            dict_first_bin = dict_first_bin

        # AD_channel = [col for col in df_sig.columns if '_an' in col] # original
        AD_channel = [col for col in df_sig.columns] # modofied
        df_sig_mod = df_sig.copy()
        df_sig_mod = df_sig_mod.drop(columns=AD_channel)

        for AD_ch in AD_channel:
            for key_1st in dict_first_bin.keys():
                if key_1st in AD_ch:
                    ori_AD_data = np.array(df_sig[AD_ch])
                    mod_AD_data = np.array(ori_AD_data[dict_first_bin[key_1st]:])
                    # mod_altitude =
                    # print(mod_AD_data)
                    nan_filler = [np.nan] * dict_first_bin[key_1st]
                    # # print(nan_filler)
                    mod_AD_data = np.concatenate((mod_AD_data, nan_filler))
                    # print(key_1st, AD_ch)
                    # udpate df 
                    df_sig_mod[AD_ch] = mod_AD_data
                    print(f'bin shifted for {AD_ch} at {dict_first_bin[key_1st]}')
        return df_sig_mod

    def correct_1st_bin_v1(self, df_sig: pd.DataFrame, dict_first_bin=None, onlyAD=False, debug=False) -> pd.DataFrame:
        """
        Function:
            First bin (zero bin) correction for analog channels  -> manual with np.arrays
        Params:
            df_sig (df) : dataframe of preprocessed signal
            dict_first_bin (dict) : dictionary containing the values of first bin
            onlyAD (str): only analog channel options
        return:
            pd.DataFrame: corrected first bin for analog
        Note:
            Consult for the correction
        """
        if dict_first_bin is None:
            dict_first_bin = {
                '355_p': 10, '355_s': 12, '387_o': 8, '408_o': 8, '470_o': 9,
                '607_o': 9, '532_p': 9, '532_s': 12, '1064': 10
            }
        else: 
            if debug: print('custom bins')
            dict_first_bin = dict_first_bin

        df_sig_mod = pd.DataFrame()
        df_sig_mod['altitude'] = np.linspace(0,len(df_sig),len(df_sig)) * 3.75

        for column in [col for col in df_sig.columns if 'alti' not in col]:
            # if '_an' in column:
            ignore = 'none' # default
            if onlyAD: ignore = '_ph'
            if ignore in column:
                df_sig_mod[column] = df_sig[column]
            else:
                # Check if the column matches a key in the dictionary
                for key_1st in dict_first_bin.keys():
                    if key_1st in column:
                        shift_value = dict_first_bin[f'{key_1st}']
                        if debug: print(f"Correcting {column} first bin with", shift_value)
                        col_data = df_sig[column][shift_value:]
                        col_data_mod = np.concatenate((col_data, [np.nan] * shift_value))
                        df_sig_mod[column] = col_data_mod
        return df_sig_mod
    
    def correct_1st_bin_v2(self, df_sig: pd.DataFrame, dict_first_bin=None) -> pd.DataFrame:
        """
        Function:
            First bin (zero bin) correction for analog channels
        Params:
            df_sig (df) : dataframe of preprocessed signal
            dict_first_bin (dict) : dictionary containing the values of first bin
        return:
            pd.DataFrame: corrected first bin for analog
        Note:
            Consult for the correction
        """
        if dict_first_bin is None:
            dict_first_bin = {
                '355_p': 10, '355_s': 12, '387_o': 8, '408_o': 8, '470_o': 9,
                '607_o': 9, '532_p': 9, '532_s': 12, '1064': 10
            }
        else: 
            print('custom bins')
            dict_first_bin = dict_first_bin

        df_sig_mod = df_sig.copy()

        for column in df_sig_mod.columns:
            if '_an' in column:
                # Check if the column matches a key in the dictionary
                shift_value = dict_first_bin.get(column)
                if shift_value:
                    # Shift data upwards and fill the last values with nan
                    df_sig_mod[column] = np.concatenate(
                        (df_sig_mod[column].values[shift_value:], [np.nan] * shift_value))

        return df_sig_mod

    def rangeCorrection(self, dataframe_data):
        """
        Perform range correction on preprocessed data (e.g., preprocessed, fitted, or glued)
        :params dataframe :
        :
        :
        """
        df_rcs = pd.DataFrame({'altitude': dataframe_data['altitude']})
        altitudes = np.array(dataframe_data['altitude'])
        for channel in [col for col in dataframe_data.columns if 'alti' not in col]:
            signals = np.array(dataframe_data[channel])
            rcs = []
            if 'alti' not in channel:
                for i in range(0, len(altitudes)):
                    signal = signals[i]
                    alti = altitudes[i] ** 2
                    rcs.append(signal * (alti))
                    # rcs.append(np.log(signal * (alti)))
            df_rcs[channel] = rcs
        return df_rcs



    def corr_rcs_overlap(self, lidar_rcs, lidar_ranges, full_overlap_range=550):
        '''
        perform overlap correction on lidar rcs given the full overlap value (in meters)
        '''
        overlap_function = calc_overlap_function(lidar_rcs, lidar_ranges, full_overlap_range)
        corrected_rcs = apply_overlap_correction(lidar_rcs, overlap_function)
        return corrected_rcs


def polyfit_gpu(altitude, sig_array, porder=3, start=2000, stop=-1):
    # Fit a polynomial to the data
    # Check if the input is a CuPy array, if not, convert
    if not isinstance(altitude, cp.ndarray):
        altitude = cp.array(altitude)
    if not isinstance(sig_array, cp.ndarray):
        sig_array = cp.array(sig_array)

    fitting_altitude = altitude[start:stop]
    fitting_sig_array = sig_array[start:stop]
    coefs = cp.polyfit(fitting_altitude, fitting_sig_array, porder)
    # Create a polynomial object
    p = cp.poly1d(coefs)

    y_fit = p(fitting_altitude)
    sig_array[start:stop] = y_fit
    return sig_array


def clean_signal(df_nrm, df_nrm_err, df_drk, df_drk_err, deadtime_correction=True, bin_correction=True,
                 outline_correction=False, dsave=False, path=''):
    """
    function:
        1. Subtract dark
        2. Subtract background
        3. dead-time correction for photon data
        4. remove artifacts (outliners) from the data
    params:
        df_nrm (df) : contains nrm dataset (averaged)
        df_drk (df) : contains drk dataset (averaged)
    return:
        (df) of signals (noses removed and signal corrected)
    Note:
        The complex number (values + errors) is introduced here
    """
    sample_nrm, sample_drk = df_nrm, df_drk
    nrm_err, drk_err = df_nrm_err, df_drk_err
    ch_label = dataLabel(sample_nrm)
    # ch_label = [label for label in sample_nrm.columns if 'photon' in label or 'analog' in label]
    # if len(ch_label)==0: ch_label = [label for label in sample_nrm.columns if 'ph' in label or 'an' in label]
    altitude = np.linspace(0, len(sample_nrm), len(sample_nrm)) * 3.75
    df_sig = pd.DataFrame({'altitude': altitude})
    df_std = pd.DataFrame({'altitude': altitude})
    for (channel) in ch_label:
        channel_nrm = unp.uarray(sample_nrm[channel], nrm_err[channel])  # error implementation
        channel_drk = unp.uarray(sample_drk[channel], drk_err[channel])  # error implementation

        channel_data = channel_nrm - channel_drk

        altitude = np.linspace(0, len(channel_nrm), len(channel_nrm)) * 3.75

        try:
            channel_bkg = channel_data.tail(1500).mean()  # if it is in pd.series
        except:
            channel_bkg = channel_data[-1500:].mean()  # if it is in np.array

        channel_data = channel_data - channel_bkg
        # Performing deadtime correction for photon counting channel
        if deadtime_correction:
            if 'photon' in channel:
                try:
                    channel_data = Correction.corr_dead_time(channel_data, channel_data_std, 3.06)
                except:
                    channel_data = Correction.corr_dead_time_v2(channel_data, 3.06)

        df_sig[channel] = channel_data
    if bin_correction:
        df_sig = Correction.correct_1st_bin_v2(df_sig)
    else:
        print('No bin correction performed')
    if outline_correction:
        df_sig = Correction.remove_outliers_GPU_v_2(df_sig)
    else:
        print('no outline removal performed')
    if dsave: df_sig.to_csv(os.path.join(path, 'preprocessed.csv'))
    return df_sig

def clean_signal_gpu(df_nrm, df_nrm_err, df_drk, df_drk_err, dark_correct=True, bkg_correction=True, 
                     mhz_correction=True, shots=100 ,resol=3.75, deadtime_correction=True, dt_unit=1e-3, 
                     bin_correction=True,first_bin='default', first_bin_corr_mode=False, 
                     outline_correction=False, dsave=False, oname='FileName',fitting=False, fitting_order=3, path='',debug=False):
    """
    function:
        1. Subtract dark
        2. Subtract background
        3. dead-time correction for photon data
        4. remove artifacts (outliners) from the data
    params:
        df_nrm (df) : contains nrm dataset (averaged)
        df_drk (df) : contains drk dataset (averaged)
    return:
        (df) of signals (noses removed and signal corrected)
    Note:
        The complex number (values + errors) is introduced here
    """
    sample_nrm, sample_drk = df_nrm, df_drk
    nrm_err, drk_err = df_nrm_err, df_drk_err

    try: ch_label = sorted(dataLabel(sample_nrm)[0])
    except: ch_label = sorted(_preprocessor.dataLabel(sample_nrm)[0])

    altitude = np.linspace(0, len(sample_nrm), len(sample_nrm)) * 3.75
    df_sig = pd.DataFrame()
    df_std = pd.DataFrame()
    if debug: print("detected channels", ", ".join(ch_label))
    for channel in ch_label:
        channel_nrm = cp.array(sample_nrm[channel])  # moving to cuda
        channel_drk = cp.array(sample_drk[channel])  # moving to cuda
        channel_nrm_std = cp.array(nrm_err[channel])  # error implementation
        channel_drk_std = cp.array(drk_err[channel])  # error implementation

        # dark correction
        if dark_correct:
            if debug: print(f'dark correction for {channel}')
            channel_data = []
            for (nrm_val,drk_val) in zip(channel_nrm,channel_drk):
                channel_data.append(nrm_val-drk_val)
            channel_std = _error.get_std(channel_nrm_std,channel_drk_std,debug=debug) # update std
            channel_data = cp.array(channel_data) # convert again to array
        else:
            if debug: print('no dark correction')
            channel_data = channel_nrm
            channel_std = channel_nrm_std# update std
        # altitude = np.linspace(0, len(channel_nrm), len(channel_nrm)) * 3.75

        # background correction
        # try:
        #     channel_bkg = channel_data.tail(1500).mean()  # if it is in pd.series
        #     channel_bkg_std = channel_data.tail(1500).std()  # if it is in pd.series
        # except:
        channel_bkg = channel_data[4000:5000].mean()  # if it is in np.array
        # channel_bkg_max = channel_data[4000:5000].max()
        channel_bkg_std = channel_data[4000:5000].std()  # if it is in np.array
        if bkg_correction:
            if debug: print(f"Correction of molecular background of {channel}")
            sig_data = []
            # if '470' in channel: channel_bkg = channel_bkg * 2
            for sig_val in channel_data:
                sig_data.append(sig_val - channel_bkg)
            channel_data = cp.array(sig_data)
            try: channel_std = _error.get_std(channel_std,channel_bkg_std) # update std
            except: channel_std = channel_std
        # print(channel_std)
        # print((channel_bkg_std.get()))
        # channel_std  = _error.get_std(channel_std, channel_bkg_std) # update std --> there was a problem in this line, com back to this later
        
        # Sequence of correction for photon counting data
        if 'ph' in channel:
            if mhz_correction:
                # converting raw count to MHz
                if debug: print("Converting raw counts to MHz for photon counting data")
                correction_instance = Correction()
                channel_data = correction_instance.unit_conv_counts_to_MHz(channel_data,shots=shots,resol=resol)
        
            # Performing deadtime correction for photon counting channel
            if deadtime_correction:
                    try: channel_data, channel_std = Correction.corr_dead_time(channel_data, channel_std, dt=3.06,  unit=dt_unit)
                    except:
                        if debug: print("no error propagation for deadtime correction")
                        correction_instance = Correction()
                        channel_data = correction_instance.corr_dead_time_v2(channel_data, dt=3.06,  unit=dt_unit)
        # apply polyfitting if set true
        if fitting:
            channel_data = polyfit_gpu(altitude,  channel_data, fitting_order)

        df_sig[channel] = channel_data.get()
        df_std[channel] = channel_std.get()
        # print(df_sig.columns)
    
    # first bin correction
    if bin_correction:
        correction_instance = Correction()
        df_sig = correction_instance.correct_1st_bin_v1(df_sig, dict_first_bin=first_bin, onlyAD=first_bin_corr_mode, debug=debug)
        df_std = correction_instance.correct_1st_bin_v1(df_std, dict_first_bin=first_bin, onlyAD=first_bin_corr_mode, debug=debug)
    else:
        if debug: print('No bin correction performed')

    # remove outlines --> under developments
    if outline_correction: # optional for now
        correction_instance = Correction()
        df_sig = correction_instance.remove_outliers_GPU_v_2(df_sig)
    else:
        print('no outline removal performed')
    
    # make sure altitude is stored
    df_sig['altitude'] = altitude
    df_std['altitude'] = altitude
    # save files
    if dsave:
        df_sig.to_csv(os.path.join(path, f'preprocessed_{oname}.csv'))
        df_std.to_csv(os.path.join(path, f'preprocessed_{oname}.csv'))
    # df_sig = pd.DataFrame(df_sig)
    del sample_nrm, sample_drk, nrm_err, drk_err
    cp._default_memory_pool.free_all_blocks()

    return df_sig, df_std


# def generate_datetime(xarray: xr.DataArray):
#     date = fileInput.RawData_Start_Date
#     time = fileInput.RawData_Start_Time_UT 
#     combined_str = date + time  # Combine date and time strings
#     combined_dt = datetime.strptime(combined_str, '%Y%m%d%H%M%S')

#     new_datetime = combined_dt + time_to_add
#     print(combined_dt)
#     print(new_datetime)

#     deltatime = fileInput.Raw_Data_Start_Time.values

#     array_dt = [combined_dt]*len(fileInput.time)
#     int(deltatime[0])
#     starttime = []
#     for i in range(0,len(deltatime)):
#         starttime.append(array_dt[i] + timedelta(seconds=int(deltatime[i])))
#     return np.array(starttime)

# Modules for preprocessing nc files
# assign channel names, alititude, and proper time to dataset
def generate_ch_names(dataset: xr.Dataset):
    """
    Function: Generate a proper channel names based on the names in the config files (files used in converting raw data to netcdf files)
        - Updates the channel info when necessary
    """
    fileInput = dataset
    channel_ID = list(fileInput.channel_ID.values)
    # print(len(channel_ID))
    #[1161, 1170, 1167, 2030, 1441, 1168, 1169, 1440, 1172, 2031, 1163, 1166, 1171, 1164, 1160, 1165, 1162]
    channel_info = {'0355_s_an': 1162,
                    '0355_s_ph': 1163,
                    '0355_p_an': 1160,
                    '0355_p_ph': 1161,
                    '1064_s_an': 1168,
                    '0532_p_an': 1164,
                    '0532_p_ph': 1165,
                    '0532_s_an': 1166,
                    '0532_s_ph': 1167,
                    '0387_o_an': 1169,
                    '0387_o_ph': 1170,
                    '0408_o_an': 1440,
                    '0408_o_ph': 1441,
                    '0607_o_an': 1171,
                    '0607_o_ph': 1172,
                    '0470_o_an': 2030,
                    '0470_o_ph': 2031
    }

    # Create a list of channel names in the order of channel_ID
    channel_names = [name for name, _ in sorted(channel_info.items(), key=lambda x: channel_ID.index(x[1]))]

    # print(channel_names)
    try: altitude_m = (fileInput.points*3.75)
    except: altitude_m = (fileInput.bins*3.75)
    fileInput = fileInput.assign_coords(altitude=altitude_m)
    try: fileInput['altitude'] = xr.DataArray(list(altitude_m.values), dims='points') #++++++++++++++++++++++++++?????????
    except: fileInput['altitude'] = xr.DataArray(list(altitude_m.values), dims='bins') #++++++++++++++++++++++++++?????????
    fileInput = fileInput.assign_coords(channel_str=channel_names)
    fileInput['channel_str'] = xr.DataArray(list(channel_names), dims='channels') #++++++++++++++++++++++++++?????????
    return fileInput

def generate_datetime(dataset: xr.Dataset):
    """
    Function: Generate and add a proper datetime coordinates in the dataset
    """
    fileInput = dataset
    date = fileInput.RawData_Start_Date
    time = fileInput.RawData_Start_Time_UT 
    combined_str = date + time  # Combine date and time strings
    combined_dt = datetime.strptime(combined_str, '%Y%m%d%H%M%S')

    # print(combined_dt)
    # print(new_datetime)

    deltatime = fileInput.Raw_Data_Start_Time.values # list of seconds passed after the start of measurement
    array_dt = [combined_dt]*len(fileInput.time) # create an array containing the list of start measurement time --> as initial array

    starttime = []
    for i in range(0,len(deltatime)):  starttime.append(array_dt[i] + timedelta(seconds=int(deltatime[i]))) # correct the array of start of each acquisition time
    starttime = np.array(starttime)
    fileInput = fileInput.assign_coords(acquisition_time=starttime)
    fileInput['acquisition_time'] = xr.DataArray(list(starttime), dims='time') #++++++++++++++++++++++++++?????????
    return fileInput

# preprocessing modules
def preprocess_signal_data(dataset: xr.Dataset, smoothing=False, smooth_win=10) -> xr.DataArray:
    """
    Function: perform basic preprocessing for quiklook
    :Param = dataset -> nc files 
    """
    altitude = dataset["points"] * 3.75
    altitude_squared = altitude ** 2
    
    # Compute signal_data without altitude squared multiplication
    signal_data = dataset["Raw_Lidar_Data"] - dataset["Background_Profile"].mean(dim="time_bck")
    
    for channel in range(len(dataset["channels"])):
        low_bin = int(dataset["Background_Low"].isel(channels=channel) / 3.75)
        high_bin = int(dataset["Background_High"].isel(channels=channel) / 3.75)
        
        avg_value = signal_data.isel(channels=channel)[:, low_bin:high_bin].mean(dim="points")
        signal_data[:, channel, :] -= avg_value
        if smoothing:
            # Smooth the data along the last axis for a specific channel
            smoothed_signal = smooth_data_2D(signal_data[:, channel, :], smooth_win)

            # Assign the smoothed data back into the original array
            signal_data[:, channel, :] = smoothed_signal
        
    # Multiply by squared altitude
    signal_data *= altitude_squared
    
    return signal_data

def preprocess_signal_data_complete(dataset: xr.Dataset, rcs:bool=False) -> xr.DataArray:
    """
    Function: perform complete preprocessing 
    :Param = dataset -> nc files 
    """
    altitude = dataset["points"] * 3.75
    altitude_squared = altitude ** 2
    
    # dark substraction
    signal_data = dataset["Raw_Lidar_Data"] - dataset["Background_Profile"].mean(dim="time_bck") # avg
    signal_std = dataset["Raw_Lidar_Data"] - dataset["Background_Profile"].std(dim="time_bck")  # std
    
    for channel in range(len(dataset["channels"])):
        # background substraction
        low_bin  = int(dataset["Background_Low"].isel(channels=channel) / 3.75)
        high_bin = int(dataset["Background_High"].isel(channels=channel) / 3.75)
        
        avg_value = signal_data.isel(channels=channel)[:, low_bin:high_bin].mean(dim="points")
        avg_std   = signal_data.isel(channels=channel)[:, low_bin:high_bin].std(dim="points")
        
        signal_data[:, channel, :] -= avg_value
        signal_std[:, channel, :] = _error.get_std(signal_std[:, channel, :],avg_std)
        
    # Multiply by squared altitude
    if rcs:
        signal_data *= altitude_squared
        signal_std  *= altitude_squared
    
    return signal_data, signal_std

# Sample definition for GPU function with updated steps (for reference)
def preprocess_signal_data_gpu(dataset: xr.Dataset, smoothing=False, smooth_win=10) -> xr.DataArray:
    """
    Function: perform basic preprocessing for quiklook (laternative option to use GPU accelaeration in the computation)
    :Param = dataset -> nc files 
    """
    
    # Convert the data to CuPy arrays
    raw_lidar_data_gpu = cp.array(dataset["Raw_Lidar_Data"].values)
    background_profile_gpu = cp.array(dataset["Background_Profile"].mean(dim="time_bck").values)
    
    # Calculate altitude values based on data points dimension
    altitude_gpu = cp.array(dataset["points"].values) * 3.75
    altitude_squared_gpu = altitude_gpu ** 2
    
    # Compute signal_data without altitude squared multiplication using GPU
    signal_data_gpu = raw_lidar_data_gpu - background_profile_gpu
    
    for channel in range(len(dataset["channels"])):
        low_bin = int(dataset["Background_Low"].isel(channels=channel) / 3.75)
        high_bin = int(dataset["Background_High"].isel(channels=channel) / 3.75)
        
        avg_value_gpu = cp.mean(signal_data_gpu[:, channel, low_bin:high_bin], axis=1, keepdims=True)
        signal_data_gpu[:, channel, :] -= avg_value_gpu
        # if smoothing:
        #     # Smooth the data along the last axis for a specific channel
        #     smoothed_signal = smooth_data_2D(signal_data[:, channel, :], smooth_win)

        #     # Assign the smoothed data back into the original array
        #     signal_data[:, channel, :] = smoothed_signal
    # Multiply by squared altitude
    signal_data_gpu *= altitude_squared_gpu
    
    # Convert the result back to an xarray DataArray
    signal_data = xr.DataArray(cp.asnumpy(signal_data_gpu), dims=dataset["Raw_Lidar_Data"].dims, coords=dataset["Raw_Lidar_Data"].coords)
    
    return signal_data

def preprocess_signal_data_gpu_rev_1(dataset: xr.Dataset, smoothing=False, smooth_win=10) -> xr.DataArray:
    """
    Perform basic preprocessing for quiklook with an option to use GPU acceleration in the computation.
    
    :param dataset: nc files
    :param smoothing: boolean flag to apply smoothing
    :param smooth_win: window size for smoothing
    :return: Preprocessed signal data as an xarray DataArray
    """
    
    # Utilize GPU arrays from the start and avoid unnecessary host-device transfer
    raw_lidar_data_gpu = cp.asarray(dataset["Raw_Lidar_Data"].values)
    background_profile_gpu = cp.asarray(dataset["Background_Profile"].mean(dim="time_bck").values)
    
    # Perform operations in-place where possible and use GPU-optimized functions
    signal_data_gpu = raw_lidar_data_gpu - background_profile_gpu[:, None]
    
    # Assuming channels can be batch-processed, otherwise a loop may be required
    low_bins = cp.asarray(dataset["Background_Low"].values / 3.75, dtype=cp.int32)
    high_bins = cp.asarray(dataset["Background_High"].values / 3.75, dtype=cp.int32)
    
    # Process all channels in parallel if possible
    for channel in range(signal_data_gpu.shape[1]):
        avg_value_gpu = cp.mean(signal_data_gpu[:, channel, low_bins[channel]:high_bins[channel]], axis=1, keepdims=True)
        signal_data_gpu[:, channel, :] -= avg_value_gpu
    
    # Use GPU to perform element-wise operations directly
    altitude_gpu = cp.asarray(dataset["points"].values) * 3.75
    altitude_squared_gpu = altitude_gpu ** 2
    signal_data_gpu *= altitude_squared_gpu[:, None, None]
    
    # Convert the result back to an xarray DataArray only at the end
    signal_data = xr.DataArray(cp.asnumpy(signal_data_gpu), dims=dataset["Raw_Lidar_Data"].dims, coords=dataset["Raw_Lidar_Data"].coords)
    
    return signal_data


def add_lidar_signal_to_dataset(dataset: xr.Dataset, signal_data: xr.DataArray) -> xr.Dataset:
    """
    Adds the signal_data (range corrected signal) to the dataset as another variable named 'lidar_signal'.
    
    Parameters:
    - dataset (xr.Dataset): Input xarray dataset.
    - signal_data (xr.DataArray): Preprocessed signal_data.
    
    Returns:
    - xr.Dataset: Dataset with the added 'lidar_signal' variable.
    """
    
    # Add the signal_data as 'lidar_signal' variable
    dataset["lidar_signal"] = signal_data
    
    return dataset
from emoral_processing._preprocessor import Correction, polyfit_gpu
callCorrect = Correction()
from emoral_processing.LicelReader.LicelReader import *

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

def avg_over_time(directory_path,
                  ch_idx:int=4):
    try:
        # Get a list of all files in the directory
        files = os.listdir(directory_path)
        if len(files) >1:
            # Filter out directories from the list
            file_names = [file for file in files if os.path.isfile(os.path.join(directory_path, file))]
            avg_profile, counter = 0, 0
            
            for file_name in file_names:
                data = LicelFileReader(f'{directory_path}\\{file_name}') 
                avg_profile += data.dataSet[ch_idx].physData 
                counter += 1
            # print('Process Done')
            return avg_profile/counter
        elif len(files)==1: 
            print('Single file found',files)
            data = LicelFileReader(f'{directory_path}\\{files[0]}') 
            avg_profile = data.dataSet[ch_idx].physData 
            return avg_profile

    except Exception as e:
        print(f"Error: {e}")
        return []
    


def avg_over_time_v1(directory_path,ch_idx:int=4,
                     ch_name=None, 
                     nshots=100,
                     resol=3.75,
                     convertMHz=False, 
                     correct_dt=False,
                     fft_filter=False,
                     debug=False):
    """_summary_

    Args:
        directory_path (_type_): _description_
        ch_idx (int, optional): _description_. Defaults to 4.
        ch_name (_type_, optional): _description_. Defaults to None.
        nshots (int, optional): _description_. Defaults to 100.
        resol (float, optional): _description_. Defaults to 3.75.
        convertMHz (bool, optional): _description_. Defaults to False.
        correct_dt (bool, optional): _description_. Defaults to False.
        debug (bool, optional): _description_. Defaults to False.
        fft_filter (bool, optional): perform fourir filtering for channel, developed by Tycyan for supressing zimmer noise observed at ~1km - >2km. Defaults to False.

    Returns:
        _type_: _description_
    """
    # if ch_names == None: ch_names    = ['0355_s_an','0355_s_ph','0355_p_an','0355_p_ph','1064_s_an','0532_p_an','0532_p_ph','0532_s_an','0532_s_ph','0387_o_an','0387_o_ph','0408_o_an','0408_o_ph','0607_o_an','0607_o_ph','0470_o_an','0470_o_ph']
    if fft_filter: 
        print('fft filter for zimmer noise suppression is set to true')
        import sys
        from fft_filtering import filter_profile_fft      
        # reset the path after importing the module        
        sys.path.pop(0)        

    try:
        # Get a list of all files in the directory
        # files = os.listdir(directory_path)
        files = sorted(get_file_paths(directory_path))
        files = [file for file in files if '.dat' not in file]        
        startTime, stopTime = LicelFileReader(files[0]).GlobalInfo.StartTime, LicelFileReader(files[-1]).GlobalInfo.StopTime
        ph_correction_flag = False
        if 'ph' in ch_name: 
            ch_mode = 'photon counting'
            if convertMHz and correct_dt: 
                ph_correction_flag = True
                if debug: print('ph channel correction: MHz convertion and dead time correction')
        else: ch_mode = 'analog'
        sum_profile, counter = None, 0
        if len(files)>1:
            if debug: print('Files found: ',len(files))   
            # Filter out directories from the list
            # first_data = LicelFileReader(files[0])
            # last_data  = LicelFileReader(files[-1])
            print(files[0], files[-1])
            # ch_name= ch_names[ch_idx]
            # file_names = [file for file in files if os.path.isfile(os.path.join(directory_path, file))]
            
            for file_name in files:
                data = LicelFileReader(file_name) 
                # print(f"Reading file: {file_name} using LicelReader")
                channel_data = np.array(data.dataSet[ch_idx].physData)
                if ch_mode == 'analog' and fft_filter:
                    channel_data = filter_profile_fft(channel_data)
                    if debug: print(f"FFT filtering applied for {ch_name} in file {file_name}")
                # print(f"Reading file: {file_name} using LicelReader Success")
                # print(channel_data)
                if ph_correction_flag:                     
                    # channel_data = callCorrect.unit_conv_counts_to_MHz(channel_data,nshots,resol) # using LicelReader already convert the raw count to MHz, so no need to apply this correction again
                    channel_data = callCorrect.corr_dead_time_v2(channel_data, dt=3.06,  unit=1e-3)
                if sum_profile is None: sum_profile = channel_data.copy()
                else: sum_profile = sum_profile + channel_data
                counter = counter + 1
            avg_profile = sum_profile/counter
            return avg_profile, ch_name, startTime, stopTime
        else: 
            print('Single file found',files)
            # continue
            data = LicelFileReader(files[0]) 
            avg_profile = data.dataSet[ch_idx].physData 
            ch_name, startTime, stopTime = ch_name, data.GlobalInfo.StartTime, data.GlobalInfo.StopTime
            return avg_profile, ch_name, startTime, stopTime
        
    except Exception as e:
        print(f"Error: {e}")
        return None, None, None, None, None

def avg_over_time_v2(directory_path,
                     ch_idx:int=4,
                     ch_name=None, 
                     nshots=100,
                     resol=3.75,
                     convertMHz=False, 
                     correct_dt=False, 
                     get_std=False, 
                     debug=False):
    """
    get a single channel from the raw binary file (read a single raw file)
    with option of getting the standard deviation of the profile

    Args:
        directory_path (_type_): _description_
        ch_idx (int, optional): _description_. Defaults to 4.
        ch_name (_type_, optional): _description_. Defaults to None.
        nshots (int, optional): _description_. Defaults to 100.
        resol (float, optional): _description_. Defaults to 3.75.
        convertMHz (bool, optional): _description_. Defaults to False.
        correct_dt (bool, optional): _description_. Defaults to False.
        get_std (bool, optional): _description_. Defaults to False.
        debug (bool, optional): _description_. Defaults to False.

    Returns:
        _type_: _description_
    """
    if ch_name is None: 
        ch_names    = ['0355_s_an','0355_s_ph','0355_p_an','0355_p_ph','1064_s_an','0532_p_an','0532_p_ph','0532_s_an','0532_s_ph','0387_o_an','0387_o_ph','0408_o_an','0408_o_ph','0607_o_an','0607_o_ph','0470_o_an','0470_o_ph']
        ch_name = ch_names[ch_idx]
    try:
        # Get a list of all files in the directory
        # files = os.listdir(directory_path)
        files = sorted(get_file_paths(directory_path))
        files = [file for file in files if '.dat' not in file]        
        if debug: print('Files found: ',len(files))
        if debug: print('last file: ',files[-1])
        startTime, stopTime = LicelFileReader(files[0]).GlobalInfo.StartTime, LicelFileReader(files[-1]).GlobalInfo.StopTime
        if debug: print('Reading Measurement TIme;\nStart time:', startTime)
        if debug: print('Stop time:', stopTime)
        ph_correction_flag = False
        if '_ph' in ch_name and convertMHz and correct_dt: 
            ph_correction_flag = True
            if debug: print('ph channel correction: MHc convertion and dead time correction')
        sum_profile, counter = None, 0
        if debug: print('Start Reading all Files')
        if len(files)>1:
            if debug: print('Files found: ',len(files))   
            # Filter out directories from the list
            # first_data = LicelFileReader(files[0])
            # last_data  = LicelFileReader(files[-1])
            print(files[0], files[-1])
            # ch_name= ch_names[ch_idx]
            # file_names = [file for file in files if os.path.isfile(os.path.join(directory_path, file))]
            
            std_profile = None
            for file_name in files:
                data = LicelFileReader(file_name) 
                channel_data = np.array(data.dataSet[ch_idx].physData)
                if ph_correction_flag:                     
                    channel_data = callCorrect.unit_conv_counts_to_MHz(channel_data, nshots, resol)
                    channel_data = callCorrect.corr_dead_time_v2(channel_data, dt=3.06, unit=1e-3)
                if sum_profile is None: 
                    sum_profile = channel_data.copy()
                    if get_std:
                        sum_squared = channel_data**2
                else: 
                    sum_profile += channel_data
                    if get_std:
                        sum_squared += channel_data**2
                counter += 1
            avg_profile = sum_profile / counter
            if get_std:
                std_profile = np.sqrt((sum_squared / counter) - (avg_profile**2))
                return avg_profile, std_profile, ch_name, startTime, stopTime
            else: return avg_profile, ch_name, startTime, stopTime
        else: 
            print('Single file found',files)
            # continue
            data = LicelFileReader(files[0]) 
            avg_profile = data.dataSet[ch_idx].physData 
            ch_name, startTime, stopTime = ch_name, data.GlobalInfo.StartTime, data.GlobalInfo.StopTime
            return avg_profile, ch_name, startTime, stopTime
    except Exception as e:
        print(f"Error: {e}")
        return None, None, None, None, None

def avg_over_time_v3(directory_path,
                     ch_idx:int=4,
                     ch_name=None, 
                     nshots=100,
                     resol=3.75,
                     convertMHz=False, 
                     correct_dt=False, 
                     get_std=False, 
                     debug=False):
    """
    get a single channel from the raw binary file (read a single raw file)
    with option of getting the standard deviation of the profile
    version 3: with the iption to use list of files or directory path

    Args:
        directory_path (_type_): _description_
        ch_idx (int, optional): _description_. Defaults to 4.
        ch_name (_type_, optional): _description_. Defaults to None.
        nshots (int, optional): _description_. Defaults to 100.
        resol (float, optional): _description_. Defaults to 3.75.
        convertMHz (bool, optional): _description_. Defaults to False. 
        # becasuse of using LicelReader.physData, the raw count is already converted to MHz, so no need to apply this correction again
        correct_dt (bool, optional): _description_. Defaults to False.
        get_std (bool, optional): _description_. Defaults to False.
        debug (bool, optional): _description_. Defaults to False.

    Returns:
        _type_: _description_
    """
    if ch_name is None: 
        ch_names    = ['0355_s_an','0355_s_ph','0355_p_an','0355_p_ph','1064_s_an','0532_p_an','0532_p_ph','0532_s_an','0532_s_ph','0387_o_an','0387_o_ph','0408_o_an','0408_o_ph','0607_o_an','0607_o_ph','0470_o_an','0470_o_ph']
        ch_name = ch_names[ch_idx]
    try:
        # Get a list of all files in the directory
        # files = os.listdir(directory_path)
        # if directory_path is any type of list or array, then files = directory_path, else: files = sorted(get_file_paths(directory_path))
        if isinstance(directory_path, (list, np.ndarray)):
            files = directory_path
        else:
            files = sorted(get_file_paths(directory_path))
        
        
        files = sorted(files)
        files = [file for file in files if '.dat' not in file]        
        if debug: print('Files found: ',len(files))
        if debug: print('last file: ',files[-1])
        startTime, stopTime = LicelFileReader(files[0]).GlobalInfo.StartTime, LicelFileReader(files[-1]).GlobalInfo.StopTime
        if debug: print('Reading Measurement TIme;\nStart time:', startTime)
        if debug: print('Stop time:', stopTime)
        ph_correction_flag = False
        if '_ph' in ch_name and convertMHz and correct_dt: 
            ph_correction_flag = True
            if debug: print('ph channel correction: MHc convertion and dead time correction')
        sum_profile, counter = None, 0
        if debug: print('Start Reading all Files')
        if len(files)>1:
            if debug: print('Files found: ',len(files))   
            # Filter out directories from the list
            # first_data = LicelFileReader(files[0])
            # last_data  = LicelFileReader(files[-1])
            print(files[0], files[-1])
            # ch_name= ch_names[ch_idx]
            # file_names = [file for file in files if os.path.isfile(os.path.join(directory_path, file))]
            
            std_profile = None
            for file_name in files:
                data = LicelFileReader(file_name) 
                channel_data = np.array(data.dataSet[ch_idx].physData)
                if ph_correction_flag:                     
                    channel_data = callCorrect.unit_conv_counts_to_MHz(channel_data, nshots, resol)
                    channel_data = callCorrect.corr_dead_time_v2(channel_data, dt=3.06, unit=1e-3)
                if sum_profile is None: 
                    sum_profile = channel_data.copy()
                    if get_std:
                        sum_squared = channel_data**2
                else: 
                    sum_profile += channel_data
                    if get_std:
                        sum_squared += channel_data**2
                counter += 1
            avg_profile = sum_profile / counter
            if get_std:
                std_profile = np.sqrt((sum_squared / counter) - (avg_profile**2))
                return avg_profile, std_profile, ch_name, startTime, stopTime
            else: return avg_profile, ch_name, startTime, stopTime
        else: 
            print('Single file found',files)
            # continue
            data = LicelFileReader(files[0]) 
            avg_profile = data.dataSet[ch_idx].physData 
            ch_name, startTime, stopTime = ch_name, data.GlobalInfo.StartTime, data.GlobalInfo.StopTime
            return avg_profile, ch_name, startTime, stopTime
    except Exception as e:
        print(f"Error: {e}")
        return None, None, None, None, None


def get_profile(filePath, 
                drkProfile=None, 
                ch_idx:int=4, 
                firstbin=21, 
                maxbins=3000, 
                debug=False):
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

def get_profile_v2(filePath, 
                   drkProfile=None, 
                   smoothDrk=False, 
                   ch_idx:int=4, 
                   firstbin=21, 
                   maxbins=3000, 
                   substract_atm_bkg= False,
                   get_raw=False, # to get the raw data fronm licel (PC= PE counts, AD= mV) instead of physical data
                   debug=True, 
                   correctDt=True, 
                   dead_time=3.06,
                   update_ph_dt=True,
                   convertMHz=False, 
                   resol=3.75, 
                   nshots=100, 
                   system_file=None, 
                   fft_filter=False):
    """Read one Licel channel and apply detector/background corrections.

    The returned profile remains on its original range-bin grid. In particular,
    ``firstbin`` is accepted for API compatibility but is *not* applied here;
    :func:`generate_signal_matrix_v2` performs trigger-delay correction exactly
    once. Photon-counting data may be dead-time corrected when ``correctDt`` is
    true. ``dead_time`` supplies the channel-specific non-paralyzable dead-time
    value. When ``update_ph_dt=True`` (default), the corrected photon signal
    replaces the measured profile. Set it to False only for controlled
    regression comparisons with the previous, uncorrected behavior. Analog
    data and its optional dark profile are converted to mV.

    ``get_raw=True`` selects Licel ``rawData`` instead of ``physData``. Callers
    must therefore verify detector units before enabling dead-time correction.
    ``substract_atm_bkg=True`` subtracts the mean of the last 6000 samples; this
    legacy interval remains unchanged and should be replaced by a configurable
    physical range in a future revision.

    Returns
    -------
    tuple
        ``(profile, channel_name, start_time, stop_time, station_height)``.
        ``profile`` contains at most ``maxbins`` samples and has not been
        trigger-delay shifted or range corrected.
    """
    debug_plot = 0
    if debug: print(f"Reading file: {filePath} using LicelReader")
    data = LicelFileReader(filePath)
    if debug: print(f"\t--> Reading Successful!")
    # channel string name in new system (after september 2022 upgrade)
    if debug: print('Getting channel information')
    if fft_filter:
        from fft_filtering import filter_profile_fft      
        # reset the path after importing the module        
        sys.path.pop(0)  
    try: 
        ch_names = system_file['channel_str']
        if debug: print('\t--> Using system file to get channel information')
    except:
        if debug: print('\t--> Using default values to get channel information')
        ch_names    = ['0355_s_an','0355_s_ph','0355_p_an','0355_p_ph','1064_s_an','0532_p_an','0532_p_ph','0532_s_an','0532_s_ph','0387_o_an','0387_o_ph','0408_o_an','0408_o_ph','0607_o_an','0607_o_ph','0470_o_an','0470_o_ph']
    if debug: 
        print('Getting channel information --> Successful!')
    try: 
        ch_name, startTime, stopTime, s_height = ch_names[ch_idx], data.GlobalInfo.StartTime, data.GlobalInfo.StopTime, data.GlobalInfo.Height
    except Exception as e:
        print(f"Error retrieving channel information and measurement metadata: {e}")
        raise ValueError(f"Channel index {ch_idx} is out of range for the provided channel names: {ch_names}")
    ##============================================================================
    # Read file from LicelReader 
    ##============================================================================
    if debug: 
        print(f"--> Reading Physical Data for channel {ch_name} (index {ch_idx})")
    if get_raw:
        profile = data.dataSet[ch_idx].rawData
    else:
        profile = data.dataSet[ch_idx].physData
    ch_name = ch_names[ch_idx]
    if debug: 
        print(f"--> Retrieved Physical Data for channel {ch_name} (index {ch_idx})")
    #----------------------------------------------------------------
    # dead time correction for photon counting channel
    #----------------------------------------------------------------
    if '_an' in ch_name:
        if debug: print("--> analog channel!")
        if fft_filter:            
            profile = filter_profile_fft(profile)
            if debug: print(f"FFT filtering applied for {ch_name}")
        profile = profile * 1000 # convert to mV
        drkProfile = drkProfile * 1000 if drkProfile is not None else None # convert to mV if provided
        if debug: print("unit conversion from counts to mV ==> Done")
        ch_mode = 'analog'
    elif '_ph' in ch_name: 
        ch_mode = 'photon counting'
        if debug: print("--> photon counting channel!")
        dt_unit  = 1e-3
        if convertMHz: # set to false at the moment, since it seems that with LicelReader the data are already in MHz
            if debug: print("unit conversion from counts to MHz ==> nrm file")
            profile = callCorrect.unit_conv_counts_to_MHz(profile,nshots,resol) # module need to be updated
            # if debug: print("unit conversion from counts to MHz ==> drk")
            # drkProfile = callCorrect.unit_conv_counts_to_MHz(drkProfile,nshots,resol) # module need to be updated
            if debug: print("unit conversion from counts to MHz ==> Done")
        if correctDt:
            if dead_time is None or not np.isfinite(dead_time) or dead_time <= 0:
                raise ValueError(
                    f"Photon-counting channel {ch_name} requires a positive finite dead_time; "
                    f"received {dead_time!r}."
                )
            profile_before_dead_time = np.asarray(profile, dtype=float)
            denominator = 1.0 - profile_before_dead_time * (float(dead_time) * dt_unit)
            invalid_denominator = np.isfinite(profile_before_dead_time) & (denominator <= 0)
            if np.any(invalid_denominator):
                raise ValueError(
                    f"Dead-time correction is undefined for {np.count_nonzero(invalid_denominator)} "
                    f"bin(s) in photon-counting channel {ch_name}: denominator <= 0."
                )
            try: 
                channel_data, channel_std = callCorrect.corr_dead_time(
                    profile_before_dead_time,
                    profile_before_dead_time * 1e-2,
                    dt=float(dead_time),
                    unit=dt_unit,
                )
                # drkProfile, drkProfil_std = callCorrect.corr_dead_time(drkProfile, drkProfile*1e-2, dt=3.06,  unit=dt_unit)
                if debug:
                    print("--> deadtime correction: Done with std (simulated), td propagatio need to be updated ")
                corrected_profile = np.asarray(channel_data, dtype=float)
            except (TypeError, ValueError, FloatingPointError) as exc:
                if debug:
                    print(
                        "--> deadtime correction: uncertainty propagation failed; "
                        f"falling back to nominal values ({exc})"
                    )
                # Use the original signal here. ``channel_data`` is assigned only
                # when corr_dead_time() succeeds and is therefore unavailable in
                # precisely the failure case handled by this block.
                corrected_profile = np.asarray(
                    callCorrect.corr_dead_time_v2(
                        profile_before_dead_time, dt=float(dead_time), unit=dt_unit
                    ),
                    dtype=float,
                )
                # drkProfile = callCorrect.corr_dead_time_v2(drkProfile, dt=3.06,  unit=dt_unit)

            if corrected_profile.shape != profile_before_dead_time.shape:
                raise ValueError(
                    f"Dead-time correction changed profile shape for {ch_name}: "
                    f"{profile_before_dead_time.shape} -> {corrected_profile.shape}."
                )
            new_nonfinite = np.isfinite(profile_before_dead_time) & ~np.isfinite(corrected_profile)
            if np.any(new_nonfinite):
                raise ValueError(
                    f"Dead-time correction introduced {np.count_nonzero(new_nonfinite)} "
                    f"non-finite bin(s) in photon-counting channel {ch_name}."
                )
            if update_ph_dt:
                profile = corrected_profile
            elif debug:
                print("--> update_ph_dt=False: retaining the measured photon profile for regression comparison")
    
    ##============================================================================
    # perform dark & backsground correction
    ##============================================================================
    length_test_passed = False
    max_bin_adjusted   = None
    if drkProfile is not None:
        if debug: print(f"--> Dark profile provided, performing dark and background correction")
        #============================================================================
        # Checking the length of dark and normal files --> important for innsbruck chase where dark files are shorter than normal files
        #============================================================================
        if length_test_passed == False:
            drk_len = len(drkProfile)
            nrm_len = len(profile)
            if drk_len != nrm_len:
                max_bin_adjusted = min(drk_len, nrm_len)
            length_test_passed = True
            if debug: print("--> Length test for dark and normal profiles: max_bin_adjusted =", max_bin_adjusted)
            
        if debug: print("--> Background correction! Steps:\n\t 1) substracting dark\n\t 2) subsctration atm. background")
        if smoothDrk: # to add additional smoothing to the dark profile at far range, due to decreaseing snr at far range (to avoid distortion and artifgact)
            if '_an' in ch_name: drkProfile[1000:] = dynamic_MA(drkProfile[1000:], 3, 500, 3)
        if max_bin_adjusted is not None:
            if len( drkProfile ) > max_bin_adjusted:
                drkProfile = drkProfile[:max_bin_adjusted]
            if len( profile ) > max_bin_adjusted:
                profile    = profile[:max_bin_adjusted]
            if debug: print(f"Adjusted profiles to max_bin_adjusted: {max_bin_adjusted}")

        if debug:
            # check the shape of the profiles
            print(f"Profile shape: {profile.shape}, Dark profile shape: {drkProfile.shape}")
        
        profile_drk = profile - drkProfile
        if debug: print("\t 1) Dark substraction ==> Done")
        if substract_atm_bkg:
            
            if firstbin > 0:            bkgVal = np.nanmean(profile_drk[-6000:])
            else:            bkgVal = np.nanmean(profile_drk[-6000:])
            profile_bkg = profile_drk - bkgVal
            # Trigger-delay correction is deliberately not performed here.
            # get_profile_v2() is responsible only for reading and detector/
            # background corrections; generate_signal_matrix_v2() applies the
            # configured delay exactly once after the profile is validated.
            profile_array = np.asarray(profile_bkg[:maxbins]).copy()
            if debug: print("\t 2) Background substraction ==> Done")
        else: 
            profile_array = profile[:maxbins]
            if debug: print("\t 2) Background substraction ==> Skipped")
        # if debug:
        #     fig, axs = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
        #     axs[0].plot(profile[1000:], label='raw')
        #     axs[1].plot(drkProfile[1000:], label='dark')
        #     axs[0].plot(savgol_filter(profile[1000:],21,2), label='raw')      
        #     axs[1].plot(savgol_filter(drkProfile[1000:],21,2), label='dark')
        #     # axs[0].axhline(y=0, color='r', linestyle='--', label='zero line')
        #     # axs[0].axhline(y=bkgVal, color='g', linestyle='--', label='background value')
        #     axs[2].plot(profile_drk[1000:], label='dark corrected')
        #     axs[2].plot(savgol_filter(profile_drk[1000:],21,2), label='dark corrected')            
        #     axs[2].axhline(y=0, color='r', linestyle='--', label='zero line')
        #     axs[2].axhline(y=bkgVal, color='g', linestyle='--', label='background value')
        #     axs[2].set_yscale('log')
        #     axs[3].plot(profile_bkg[1000:], label='background corrected')
        #     axs[3].plot(savgol_filter(profile_bkg[1000:], 21, 2), label='background corrected')
        #     axs[3].axhline(y=0, color='r', linestyle='--', label='zero line')
            
        #     for ax in axs:
        #         ax.legend()
        #     # plt.title('Dark Corrected Profile')
        #     # plt.xlabel('Bins')  
        #     # plt.ylabel('Signal (mV)')
        #     fig.tight_layout   ()
        #     plt.show()
        #     plt.close(fig)
        

    ##============================================================================
    # perform backsground correction for when dark not available
    ##================================================================
    else:
        if debug: print("--> Background correction! Steps:\n\t 1) subsctration atm. background (no dark)")
        # print(len(profile), maxbins, firstbin)
        # plt.plot(profile)
        bkgVal = np.nanmean(profile[-6000:]) # averaged value to ingnore nan
        bkgValMin = np.nanmin(profile[-6000:])
        bkgValMax = np.nanmax(profile[-6000:])
        if substract_atm_bkg:
            if debug: 
                print(f"bkgVal: {bkgVal}", bkgValMin, bkgValMax)
                print("Atm. background substraction ==> Done")
            profile = profile - bkgVal
        
            # Keep the range grid intact. Trigger-delay correction is applied by
            # the orchestration layer exactly once.
            profile_array = np.asarray(profile[:maxbins]).copy()
        else: profile_array = profile[:maxbins]
    # background = data.dataSet[ch_idx].physData[-10000:]
    if debug:
        print('channel informatoin: ',ch_names[ch_idx])
        print(f'\tprofile shape: {profile_array.shape}\n\tProfile Type: {type(profile_array)}')
        print(f'\tStart Time: {startTime}\n\tStop Time: {stopTime}')
        print(f'\tAltitude: {s_height}')
        print(f'\tChannel Name: {ch_name}')
        print(f'\tChannel ID: {ch_idx}')
    return profile_array, ch_name, startTime, stopTime, s_height

def get_profile_v3(filePath, 
                   drkProfile=None, 
                   ch_idx:int=4, 
                   firstbin=21,
                   maxbins=3000, 
                   debug=False):
    """
    get a single channel from the raw binary file (read a single raw file)
    filePath = the path to the raw file
    ch_idx   = the channel idx (int)
    maxbins  = the maximum number of bins to be included in the profile (int)
    debug    = a boolean flag to enable debugging (bool)
    Version 3: 
        this version is a bit more simple since all preprocessing is done in the get_profile function, and the function is not using the LicelReader anymore.
        For intial setup for ARTE lidar
        No fully preprocess
    
    This function retrieves a single channel from the raw binary file specified by 'filePath'.
    The 'ch_idx' parameter specifies the index of the desired channel.
    The 'maxbins' parameter sets the maximum number of bins to be included in the profile.
    The 'debug' parameter, when set to True, will print the channel name to the console.

    The function returns a tuple containing the profile data, the channel name, the start time, and the stop time.
    """
    data = LicelFileReader(filePath)
    # channel string name in new system (after september 2022 upgrade)
    ch_names    = ['0355_s_an','0355_s_ph','0355_p_an','0355_p_ph','1064_s_an','0532_p_an','0532_p_ph','0532_s_an','0532_s_ph','0387_o_an','0387_o_ph','0408_o_an','0408_o_ph','0607_o_an','0607_o_ph','0470_o_an','0470_o_ph',
                   '0355_s_an','0355_s_ph','0355_p_an','0355_p_ph','1064_s_an','0532_p_an','0532_p_ph','0532_s_an','0532_s_ph','0387_o_an','0387_o_ph','0408_o_an','0408_o_ph','0607_o_an','0607_o_ph','0470_o_an','0470_o_ph']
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
# Define the fuctions
def generate_signal_matrix(dirDrk, dirNrm, ch_idx=1, firstBin=21,  binLimit = 5000, dayHour = [8,8.1], 
                           rangeCorrected=True, normalize = True, acquisition_time=60, nightTime=False, 
                           smoothSig = False, smoothMethod='dMA', preprocessFlag=False):
    """
    Generate a signal matrix for quicklook plotting.

    Parameters:
    list_files (list): A list of file paths containing raw binary data.
    dirDrk (str): The directory path for dark reference files.
    dirNrm (str): The directory path for normal reference files.
    ch_idx (int): The channel index for the signal profile. Default is 1.
    binLimit (int): The maximum number of bins to be included in the plot. Default is 4000.
    dayHour = None or list of int/float: The start hour of the daytime. Default is None. which will not cut the data
        if set to any int value (correpond to hour): the value will be used as the start hour of the daytime, and filter out the data within this time period
    acquisition_time (int): The acquisition time in seconds. Default is 60.
    nightTime (bool): A boolean flag to filter out the daytime data. Default is False.
    smoothSig (bool): A boolean flag to enable vertical (range) signal smoothing. Default is False.
    preprocessFlag (bool): A boolean flag to enable preprocessing (the standard lidar preprocessing). Default is False.
    
    Returns:
    tuple: A tuple containing the signal matrix (2D numpy array), altitude array (1D numpy array), and date string.
    """

    # system parameters
    # acquisition_time = 60 # in seconds, can be found in the config file / the header of the raw file / operational log (protocol)

    # Initialize an empty list to store the signal profiles
    signal_matrix = []
    acquisition_time_matrix = []
    date_matrix = []
    dateTime_matrix = []
    # Simulate a loop that generates a new signal profile for each time step
    # ch_idx = 1
    # binLimit = 4000 # maximum number of bins to be included in the plot, 1 bin = 3.75 meters
    try: drk_profile, ch_drk_name, startTime, stopTime = avg_over_time(dirDrk, ch_idx)
    except: 
        print('failed to read the dark profile or not dark files found in the directory')
        drk_profile = None
    altitude    = np.linspace(0,len(drk_profile[:binLimit]),len(drk_profile[:binLimit])) * 3.75
    # get the datetime from the file names    
    list_files = sorted([file for file in get_file_paths(dirNrm) if 'nrm' in file and '.dat' not in file])
    # if nightTime: list_files = sorted([file for file in get_file_paths(dirNrm) if 'nrm' in file and "\\02\\" not in file])
    # else: list_files = [file for file in get_file_paths(dirNrm) if 'nrm' in file]
    print(f'total nrm files {len(list_files)}')
    if len(list_files) == 0:
        print('no files in the directory')
        SystemExit()
    inelastic_idx = [9,10,11,12,15,16] # update later for other inelastic channels
    maxRep = 0
    for ifile, file in enumerate(list_files):  
        # print(file)
        try: profile = get_profile(file,drk_profile,ch_idx,firstbin=firstBin, maxbins=binLimit) 
        except Exception as e: 
            print(file, ' failed to read\n', e) 
            continue
        # plt.plot((remove_outliers_interpolate((profile[0]))))
        # if ifile > 1: continue 
        altitude_update = np.array(altitude[:binLimit])[:-firstBin]  # altitude dimension
        ch_name = profile[1] # 
        dateTime   = profile[2]## data.GlobalInfo.StartTime#
        startDate  = dateTime.split(' ')[0]
        startTime  = dateTime.split(' ')[1]
        # dateTime   = f'{dateTime}'
        startHour  = float(startTime.split(':')[0])
        if ifile==0: prevTime = dateTime
        # Filing in the time gap with nan values
        if ch_idx in inelastic_idx and '\\02' in file:
            # print("Skipping inelastic channel data")
            # print(prevTime, dateTime)
            continue
        if ifile != 0 :
            # dateTime =  convert to datetime
            nextTime = datetime.strptime(dateTime, '%d/%m/%Y %H:%M:%S')
            prevTime = datetime.strptime(prevTime, '%d/%m/%Y %H:%M:%S')
            if (nextTime - prevTime).total_seconds() > 61:
                # print("filling time gap")
                timeDiff = (nextTime - prevTime).total_seconds() # in seconds
                rep = int(timeDiff/(acquisition_time*60))
                if rep < 1: rep = 1
                if maxRep < rep: maxRep = rep
                stepSeconds = int(timeDiff / (rep+1))
                for i in range(0,rep):
                    datetimeString = (prevTime + (timedelta(seconds=stepSeconds*(i+1))))
                    dateTime_matrix.append(f'{datetimeString}')
                    timeString = f'{datetimeString}'.split(' ')[1]
                    # print(datetimeString)#, prevTime, stepSeconds)
                    # datetime.timedelta(seconds=6000)
                    signal_matrix.append([np.nan]*len(altitude_update))
                    date_matrix.append(startDate)
                    acquisition_time_matrix.append(timeString)
                    
        
        if startHour > dayHour[0] and startHour < dayHour[1]: continue
        
        # ch_name = profile[1]
        # dateTime   = profile[2]## data.GlobalInfo.StartTime#
        # startDate  = dateTime.split(' ')[0]
        # startTime  = dateTime.split(' ')[1]
        # startHour  = float(startTime.split(':')[0])
        # if startHour > dayHour[0] and startHour < dayHour[1]: continue
        

        # smooth the profile
        # profile = dynamic_MA_SA(profile) 
        
        # profile = dynamic_MA(profile) # apply dynamic moving average when needed
        profile = profile[0]
        if normalize: profile = norm_to_unity(profile) # normalize the profile to unity
      
        # retrieve the acquisition time        
        # print("Start time: ", startTime)

        # Basic processing chains
        if preprocessFlag: 
            # print("Preprocessing the data")
            correctDt = True
            debug = False
            nshots = 600
            resol = 3.75
            fitting = True
            fitting_order = 3
            dt_unit  = 1e-3
            if '_ph' in ch_name: 
                profile = callCorrect.unit_conv_counts_to_MHz(profile, nshots,resol)
                if correctDt:
                    try: channel_data, channel_std = callCorrect.corr_dead_time(profile, profile*1e-2, dt=3.06,  unit=dt_unit)
                    except:
                        if debug: print("no error propagation for deadtime correction")
                        profile = callCorrect.corr_dead_time_v2(channel_data, dt=3.06,  unit=dt_unit)
            if fitting: 
                try: profile = polyfit_gpu(altitude,  profile, fitting_order)
                except Exception as e: 
                    if debug: print(e)
            
            profile = corrFunc.corr_rcs_overlap(profile, altitude, 300) # updates the values when necessary
        
        
        if smoothSig: 
            if smoothMethod=='dMASA': profile[int(2000/3.73):] = np.array(dynamic_MA_SA(profile[int(2000/3.73):], 5, 50, 21)) # dynamic MA then SA
            elif smoothMethod=='dMA': profile = np.array(dynamic_MA(profile, 3, 100, 5)) # dynamic MA
            elif smoothMethod=='savgol': profile = np.array(savgol_filter(profile, 3, 2)) # savgol filter
            elif smoothMethod=='dSA': profile = np.array(dynamic_savgol_filter(profile, 3, 100, 5)) # dynamic savgol filter
            
        if rangeCorrected: profile = profile * altitude_update**2 # calculating the RCS --> this is an np.array
        #profile = (profile[0] - drk_profile[firstBin:]) * altitude[:-firstBin]**2 # calculating the RCS --> this is an np.array
        
        ## after preprocessing
        if ch_idx in inelastic_idx and '\\02' in file: profile = profile * np.nan
        signal_matrix.append(profile) # the profiles with altitude dimension and time dimentsion
        date_matrix.append(startDate) # the time dimenstion
        acquisition_time_matrix.append(startTime)
        dateTime_matrix.append(dateTime)
        prevTime = dateTime
    print("maxRep: ", maxRep)
    # Convert the list of profiles into a 2D NumPy array
    signal_matrix = np.array(signal_matrix).T  # Transpose so that each column is a time step
    date_matrix = set(date_matrix)
    # Debugging print statements
    print("signal_matrix shape:", signal_matrix.shape)
    print("altitude length:", len(altitude*3.75))
    print("date_matrix length:", len(date_matrix))
    print("ch_name:", ch_name)



    return signal_matrix, altitude_update, date_matrix, acquisition_time_matrix, dateTime_matrix, ch_name


def generate_signal_matrix_gpu(dirDrk, dirNrm, ch_idx=1, firstBin=21, binLimit=5000, dayHour=[8,8.1],
                           rangeCorrected=True, normalize=True, acquisition_time=60, nightTime=False, 
                           smoothSig=False, smoothMethod='dMA', preprocessFlag=False, debugFlag=False):
    """
    Generate a signal matrix for quicklook plotting.
    """
    
    # Detect whether to use GPU (CuPy) or CPU (NumPy)
    xp = cp if cp.is_available() else np
    print(f"Using {'GPU (CuPy)' if xp == cp else 'CPU (NumPy)'} for computations.")

    # Initialize an empty list to store the signal profiles
    signal_matrix = []
    acquisition_time_matrix = []
    date_matrix = []
    dateTime_matrix = []

    drk_profile, ch_drk_name, startTime, stopTime = avg_over_time(dirDrk, ch_idx)
    altitude = xp.linspace(0, len(drk_profile[:binLimit]), len(drk_profile[:binLimit])) * 3.75
    
    list_files = sorted([file for file in get_file_paths(dirNrm) if 'nrm' in file and '.dat' not in file])
    print(f'total nrm files {len(list_files)}')
    
    if len(list_files) == 0:
        print('No files in the directory')
        return

    inelastic_idx = [9, 10, 11, 12, 15, 16]

    for ifile, file in enumerate(list_files):
        try:
            profile = get_profile(file, drk_profile, ch_idx, firstbin=firstBin, maxbins=binLimit)
        except Exception as e:
            print(file, ' failed to read\n', e)
            continue

        if ifile==0: 
            altitude_update = xp.array(altitude[:binLimit])[:-firstBin]
            altitude_update_correction = cp.asnumpy(altitude_update) # the same as above but use np instead for correction process
        ch_name = profile[1]
        dateTime = profile[2]
        startDate = dateTime.split(' ')[0]
        startTime = dateTime.split(' ')[1]
        startHour = float(startTime.split(':')[0])

        # Fill in the time gap with nan values
        if ifile != 0:
            nextTime = datetime.strptime(dateTime, '%d/%m/%Y %H:%M:%S')
            prevTime = datetime.strptime(prevTime, '%d/%m/%Y %H:%M:%S')
            if (nextTime - prevTime).total_seconds() > 61:
                timeDiff = (nextTime - prevTime).total_seconds()
                rep = int(timeDiff / (acquisition_time * 60))
                if rep < 1:
                    rep = 1
                stepSeconds = int(timeDiff / (rep + 1))
                for i in range(rep):
                    datetimeString = prevTime + timedelta(seconds=stepSeconds * (i + 1))
                    dateTime_matrix.append(f'{datetimeString}')
                    signal_matrix.append([xp.nan] * len(altitude_update))
                    date_matrix.append(startDate)
                    acquisition_time_matrix.append(datetimeString.strftime('%H:%M:%S'))

        prevTime = dateTime
        if dayHour[0] <= startHour <= dayHour[1]:
            continue

        profile = profile[0]
        if normalize:
            profile = norm_to_unity(profile)  # Normalize the profile to unity

        # Preprocessing
        if preprocessFlag:
            # Add preprocessing logic here, using xp for computations
            if '_ph' in ch_name:
                profile = callCorrect.unit_conv_counts_to_MHz(profile, 600, 3.75)
                profile = callCorrect.corr_dead_time_v2(profile, dt=3.06, unit=1e-3)
            # Print the type of 'profile' and 'altitude_update'
            if debugFlag:
                print(f"Type of profile: {type(profile)}")
                print(f"Type of altitude_update: {type(altitude_update)}")
            profile = corrFunc.corr_rcs_overlap(profile, altitude_update_correction, 300)

        # Smoothing
        if smoothSig:
            if smoothMethod == 'dMASA':
                profile[int(2000 / 3.73):] = dynamic_MA_SA(profile[int(2000 / 3.73):], 5, 50, 21)
            elif smoothMethod == 'dMA':
                profile = dynamic_MA(profile, 3, 100, 5)
            elif smoothMethod == 'savgol':
                profile = savgol_filter(profile, 3, 2)
            elif smoothMethod == 'dSA':
                profile = dynamic_savgol_filter(profile, 3, 100, 5)
        profile = xp.array(profile)
        # Range correction
        if rangeCorrected:
            profile = profile * altitude_update**2  # Range corrected signal (RCS)

        if ch_idx in inelastic_idx and '\\02' in file:
            profile = xp.nan  # Handle inelastic channels

        signal_matrix.append(profile)
        date_matrix.append(startDate)
        acquisition_time_matrix.append(startTime)
        dateTime_matrix.append(dateTime)

    # Convert the list of profiles into a 2D NumPy or CuPy array
    if xp == cp:
        # If using CuPy, transfer the array from GPU to CPU and then transpose
        signal_matrix = cp.asnumpy(signal_matrix).T  # Convert CuPy array to NumPy and transpose
    else:
        # If using NumPy, just transpose
        signal_matrix = np.array(signal_matrix).T
    date_matrix = set(date_matrix)

    # Debugging print statements
    print("signal_matrix shape:", signal_matrix.shape)
    print("altitude length:", len(altitude * 3.75))
    print("date_matrix length:", len(date_matrix))
    print("ch_name:", ch_name)

    # Convert the final signal_matrix back to CPU memory if using GPU
    if xp == cp:
        signal_matrix = cp.asnumpy(signal_matrix)
        # altitude_update = cp.asnumpy(altitude_update)

    def check_and_convert_to_array(variable, var_name):
        if isinstance(variable, (np.ndarray, cp.ndarray)):
            print(f"{var_name} is a {type(variable)} with shape {variable.shape}")
            return variable  # Already an array, no need to convert
        elif isinstance(variable, list):
            print(f"{var_name} is a list, converting to NumPy array.")
            return np.array(variable)  # Convert list to NumPy array
        else:
            print(f"{var_name} is of type {type(variable)}, converting to NumPy array.")
            return np.array(variable)  # Convert other types (like tuples) to NumPy array

    # Check all variables
    signal_matrix = check_and_convert_to_array(signal_matrix, 'signal_matrix')
    altitude_update = check_and_convert_to_array(altitude_update, 'altitude_update')
    date_matrix = check_and_convert_to_array(date_matrix, 'date_matrix')
    acquisition_time_matrix = check_and_convert_to_array(acquisition_time_matrix, 'acquisition_time_matrix')
    dateTime_matrix = check_and_convert_to_array(dateTime_matrix, 'dateTime_matrix')
    # ch_name is likely a string, check if it's a string, and print it.
    if isinstance(ch_name, str):
        print(f"ch_name is a string: {ch_name}")
    else:
        print(f"ch_name is of type {type(ch_name)}, it should be a string.")
    
    return signal_matrix, altitude_update, date_matrix, acquisition_time_matrix, dateTime_matrix, ch_name


##################################################
# Modification for signal_matrix_v2_backup:
import logging
import sys
from datetime import datetime, timedelta

import numpy as np


# -----------------------------------------------------------------------------
# Logging helpers
# -----------------------------------------------------------------------------

def _build_lidar_logger(name="lidar.signal_matrix", debug=False, logger=None):
    """
    Build or reuse a logger for lidar signal-matrix generation.

    Parameters
    ----------
    name : str
        Logger name.
    debug : bool
        If True, use DEBUG level. Otherwise use INFO level.
    logger : logging.Logger or None
        Existing logger to reuse.

    Returns
    -------
    logging.Logger
    """
    if logger is not None:
        logger.setLevel(logging.DEBUG if debug else logger.level)
        return logger

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG if debug else logging.INFO)

    # Avoid duplicate handlers when the function is called repeatedly in notebooks.
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.propagate = False
    return logger


def _profile_diagnostics(profile):
    """
    Return compact diagnostics for a 1D lidar profile.
    """
    arr = np.asarray(profile).squeeze()

    info = {
        "shape": arr.shape,
        "ndim": arr.ndim,
        "dtype": arr.dtype,
        "size": arr.size,
        "nan_count": int(np.isnan(arr).sum()) if np.issubdtype(arr.dtype, np.number) else None,
        "zero_count": int((arr == 0).sum()) if arr.size > 0 else 0,
        "all_nan": bool(np.all(np.isnan(arr))) if arr.size > 0 and np.issubdtype(arr.dtype, np.number) else False,
        "all_zero": bool(np.all(arr == 0)) if arr.size > 0 else False,
    }

    if arr.size > 0 and np.issubdtype(arr.dtype, np.number):
        with np.errstate(all="ignore"):
            info["finite_count"] = int(np.isfinite(arr).sum())
            info["min"] = float(np.nanmin(arr)) if not info["all_nan"] else np.nan
            info["max"] = float(np.nanmax(arr)) if not info["all_nan"] else np.nan
            info["mean"] = float(np.nanmean(arr)) if not info["all_nan"] else np.nan
    else:
        info["finite_count"] = 0
        info["min"] = None
        info["max"] = None
        info["mean"] = None

    return info


def _validate_profile(
    profile,
    file=None,
    ch_idx=None,
    ch_name=None,
    keep_invalid_profiles=False,
    logger=None,
):
    """
    Validate and return a squeezed 1D profile.

    Empty arrays and non-1D arrays are always rejected because they cannot be
    stored consistently in the signal matrix.

    All-NaN and all-zero profiles are rejected by default. If
    keep_invalid_profiles=True, they are retained and returned unchanged so the
    output matrix preserves the original file content.

    Raises
    ------
    ValueError
        If the profile is empty, non-1D, or if the profile is all NaN/all zero
        while keep_invalid_profiles is False.
    """
    arr = np.asarray(profile).squeeze()
    diag = _profile_diagnostics(arr)

    context = f"file={file}, ch_idx={ch_idx}, ch_name={ch_name}"

    if arr.ndim != 1:
        raise ValueError(f"Expected 1D profile, got shape={arr.shape}. Context: {context}")
    if arr.size == 0:
        raise ValueError(f"Profile is empty. Context: {context}")

    if diag["all_nan"] or diag["all_zero"]:
        reason = "only NaN values" if diag["all_nan"] else "only zeros"
        message = f"Profile contains {reason}. Diagnostics={diag}. Context: {context}"

        if keep_invalid_profiles:
            if logger is not None:
                logger.warning("%s. Keeping profile because keep_invalid_profiles=True.", message)
            return arr

        raise ValueError(message)

    return arr


def _decimal_hour_from_datetime_string(date_time_string):
    """
    Convert 'dd/mm/YYYY HH:MM:SS' to decimal hour.
    """
    time_string = date_time_string.split(" ")[1]
    hour, minute, second = [int(x) for x in time_string.split(":")]
    return hour + minute / 60.0 + second / 3600.0


def _parse_lidar_datetime(date_time_string):
    """
    Parse lidar datetime string used by the existing code.
    """
    return datetime.strptime(date_time_string, "%d/%m/%Y %H:%M:%S")


def _should_skip_daytime(date_time_string, dayHour):
    """
    Return True when a profile should be skipped because its time lies inside dayHour.

    dayHour should be None or a 2-element sequence: [start_hour, end_hour].
    Example: [8, 8.1] skips from 08:00:00 to 08:06:00 approximately.
    """
    if dayHour is None:
        return False

    if len(dayHour) != 2:
        raise ValueError("dayHour must be None or a 2-element list/tuple: [start_hour, end_hour].")

    start_hour = _decimal_hour_from_datetime_string(date_time_string)
    return dayHour[0] < start_hour < dayHour[1]


def _trim_profile_and_altitude(profile, altitude_init, binLimit, resol):
    """
    Ensure profile and altitude arrays have the same length.
    """
    profile = np.asarray(profile).squeeze()
    n_bins = min(profile.size, int(binLimit))
    profile = profile[:n_bins]

    if altitude_init is not None:
        altitude = np.asarray(altitude_init).squeeze()[:n_bins]
        if altitude.size != n_bins:
            altitude = np.arange(n_bins, dtype=float) * resol
    else:
        altitude = np.arange(n_bins, dtype=float) * resol

    altitude_update = altitude + resol
    return profile, altitude_update


def _apply_integer_trigger_delay(profile, delay_bins, fill_value=np.nan):
    """Shift a profile once to correct an integer trigger delay.

    Parameters
    ----------
    profile : array-like
        One-dimensional signal on the original range-bin grid. Detector and
        background corrections may already have been applied, but the profile
        must not already be trigger-delay corrected.
    delay_bins : int
        Number of leading bins to remove. A value of zero leaves the signal
        unchanged. Fractional-bin delays require a separate interpolation
        implementation and are intentionally rejected here.
    fill_value : float, default numpy.nan
        Value assigned to bins at the far end for which no measurement exists
        after the shift. NaN prevents fabricated signal from being interpreted
        as a valid far-range measurement.

    Returns
    -------
    numpy.ndarray
        Shifted profile with the same shape as the input.

    Raises
    ------
    ValueError
        If the profile is not one-dimensional or ``delay_bins`` is invalid.
    """
    profile = np.asarray(profile)
    if profile.ndim != 1:
        raise ValueError(f"Trigger-delay correction expects a 1-D profile; got shape {profile.shape}.")
    if not isinstance(delay_bins, (int, np.integer)):
        raise ValueError("delay_bins must be an integer number of range bins.")
    if delay_bins < 0 or delay_bins >= profile.size:
        raise ValueError(
            f"delay_bins={delay_bins} must be between 0 and profile length - 1 ({profile.size - 1})."
        )
    if delay_bins == 0:
        return profile.copy()

    # Convert integer arrays to floating point so NaN remains a real invalid
    # marker rather than being coerced to an integer sentinel.
    result_dtype = np.result_type(profile.dtype, np.asarray(fill_value).dtype, np.float64)
    corrected = np.full(profile.shape, fill_value, dtype=result_dtype)
    corrected[:-delay_bins] = profile[delay_bins:]
    return corrected


def _append_missing_profiles(
    signal_matrix,
    date_matrix,
    acquisition_time_matrix,
    dateTime_matrix,
    prev_datetime,
    current_datetime,
    profile_length,
    acquisition_time,
    logger,
    absolute_uncertainty_matrix=None,
    relative_uncertainty_matrix=None,
):
    """
    Fill temporal gaps with NaN profiles.

    acquisition_time is expected to be in seconds.
    """
    if prev_datetime is None:
        return

    time_diff = (current_datetime - prev_datetime).total_seconds()
    expected_step = float(acquisition_time)

    if time_diff < 2 * expected_step:
        return

    n_missing = max(int(np.floor(time_diff / expected_step)) - 1, 1)

    logger.warning(
        "Detected time gap: prev=%s current=%s diff=%.1fs expected_step=%.1fs missing_profiles=%d",
        prev_datetime,
        current_datetime,
        time_diff,
        expected_step,
        n_missing,
    )

    for i in range(n_missing):
        missing_datetime = prev_datetime + timedelta(seconds=expected_step * (i + 1))
        signal_matrix.append(np.full(profile_length, np.nan, dtype=float))
        if absolute_uncertainty_matrix is not None:
            absolute_uncertainty_matrix.append(np.full(profile_length, np.nan, dtype=float))
        if relative_uncertainty_matrix is not None:
            relative_uncertainty_matrix.append(np.full(profile_length, np.nan, dtype=float))
        date_matrix.append(missing_datetime.strftime("%d/%m/%Y"))
        acquisition_time_matrix.append(missing_datetime.strftime("%H:%M:%S"))
        dateTime_matrix.append(missing_datetime.strftime("%d/%m/%Y %H:%M:%S"))


# -----------------------------------------------------------------------------
# Main function
# -----------------------------------------------------------------------------

def _coerce_first_bin(first_bin):
    """Return an integer trigger-delay bin read from configuration data.

    Integer-like numeric values and strings are accepted. Fractional,
    non-finite, Boolean, blank, and non-numeric values are rejected before the
    value is used for comparisons, slicing, or trigger-delay correction.
    """
    if isinstance(first_bin, (bool, np.bool_)):
        raise ValueError(
            f"firstBin must be an integer bin index; received {first_bin!r}"
        )
    try:
        numeric_value = float(first_bin)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"firstBin must be an integer bin index; received {first_bin!r}"
        ) from error
    if not np.isfinite(numeric_value) or not numeric_value.is_integer():
        raise ValueError(
            f"firstBin must be a finite whole-number bin index; received {first_bin!r}"
        )
    return int(numeric_value)

def generate_signal_matrix_v2(
    dirDrk,
    dirNrm,
    fileType="nrm",
    ch_idx=1,
    ch_name="_",
    firstBin=21,
    system_file=None,
    binLimit=5000,
    dayHour=(8, 8.1),
    stat_error=False,
    atm_bkg_correction=False,
    get_raw=False,
    convert_MHz=False,
    correctDt=False,
    dead_time=3.06,
    update_ph_dt=True,
    rangeCorrected=True,
    normalize=True,
    acquisition_time=60,
    nshots=100,
    nshots_mode="universal",
    smoothSig=False,
    smoothMethod="dMA",
    preprocessFlag=False,
    fft_filter=False,
    debug=False,
    logger=None,
    fail_fast=False,
    keep_invalid_profiles=True,
    fill_time_gaps=True,
):
    """
    Generate a lidar signal matrix for quicklook plotting or L1a export.

    This version keeps the original processing chain but improves:
    - logging and diagnostics;
    - profile validation, with optional retention of all-NaN/all-zero profiles;
    - altitude/profile shape handling;
    - time-gap filling;
    - exception traceability;
    - behavior when individual files fail.

    Processing contract
    -------------------
    For each profile the active order is: read/validate raw detector data,
    optional dead-time correction, optional dark and atmospheric-background
    subtraction, one integer-bin trigger-delay correction, optional vertical
    smoothing, optional range correction, and uncertainty estimation when
    requested. Gluing, overlap correction, temporal integration, molecular
    calculations, and final NetCDF assembly remain notebook-level or future
    operations. The profile reader must not apply ``firstBin`` itself.

    Parameters
    ----------
    dirDrk : str, list, ndarray, or None
        Directory or file-list for dark-reference files. If None, no dark profile is used.
    dirNrm : str, list, or ndarray
        Directory or file-list for normal measurement files.
    fileType : str, default 'nrm'
        File-name filter used when dirNrm is a directory.
    ch_idx : int, default 1
        Channel index.
    ch_name : str, default '_'
        Channel name or channel-name filter used by downstream readers.
    firstBin : int, default 21
        Integer trigger-delay correction in range bins. Leading bins are
        removed once and unavailable far-range bins are filled with NaN.
    system_file : str or None
        Optional system configuration file used by get_profile_v2().
    binLimit : int, default 5000
        Maximum number of bins retained in the output matrix.
    dayHour : None or sequence of two floats, default (8, 8.1)
        Time window to exclude, expressed in decimal hours. Set to None to disable.
    stat_error : bool, default False
        If True, calculate absolute and relative uncertainty matrices.
    atm_bkg_correction : bool, default False
        If True, ask get_profile_v2() to subtract atmospheric/background signal.
    get_raw : bool, default False
        If True, request raw Licel data instead of physical units.
    convert_MHz : bool, default False
        If True, convert photon-counting signal to MHz where applicable.
    correctDt : bool, default False
        If True, apply dead-time correction in downstream readers where applicable.
        This function no longer overrides this value internally.
    dead_time : float, default 3.06
        Channel-specific photon-counter dead time. It must be positive and
        finite when dead-time correction is enabled for a photon channel.
    update_ph_dt : bool, default True
        If True, replace photon data with the validated dead-time-corrected
        profile. Set False only to compare against the previous behavior.
    rangeCorrected : bool, default True
        If True and preprocessFlag=True, multiply profile by range squared.
    normalize : bool, default True
        Preserved for API compatibility. Normalization is not currently applied.
    acquisition_time : int or float, default 60
        Expected acquisition time in seconds.
    nshots : int, default 100
        Corrected number of shots used by downstream readers in universal mode.
    nshots_mode : {'universal', 'per_file'}, default 'universal'
        ``universal`` reuses ``nshots`` for every profile. ``per_file`` reads
        each file header and applies the acquisition-software ``-1`` correction.
    smoothSig : bool, default False
        If True and preprocessFlag=True, apply vertical smoothing.
    smoothMethod : {'dMASA', 'dMA', 'savgol', 'dSA'}, default 'dMA'
        Smoothing method.
    preprocessFlag : bool, default False
        If True, apply additional preprocessing in this function.
    fft_filter : bool, default False
        If True, import and use FFT filter in downstream routines.
    debug : bool, default False
        If True, set logger to DEBUG and emit detailed diagnostics.
    logger : logging.Logger or None
        Optional external logger. If None, a default logger is created.
    fail_fast : bool, default False
        If True, raise immediately when a file fails. If False, log and continue.
    keep_invalid_profiles : bool, default False
        If True, all-NaN and all-zero profiles are kept and inserted into the
        signal matrix instead of being rejected. Empty profiles and non-1D
        profiles are still rejected.
    fill_time_gaps : bool, default True
        If True, insert NaN profiles when temporal gaps are detected.

    Returns
    -------
    tuple
        If stat_error is False:
            signal_matrix, altitude_update, date_matrix, acquisition_time_matrix,
            dateTime_matrix, ch_name, station_height

        If stat_error is True:
            signal_matrix, absolute_uncertainty_matrix, relative_uncertainty_matrix,
            altitude_update, date_matrix, acquisition_time_matrix, dateTime_matrix,
            ch_name, station_height
    """
    firstBin = _coerce_first_bin(firstBin)

    # --> 
    # define the vertical resolution (in meters) for altitude calculation
    resol = 3.75

    # --> 
    # Build or reuse logger
    logger = _build_lidar_logger(debug=debug, logger=logger)  

    logger.info(
        "Starting signal-matrix generation | ch_idx=%s ch_name=%s binLimit=%s firstBin=%s preprocess=%s",
        ch_idx,
        ch_name,
        binLimit,
        firstBin,
        preprocessFlag,
    )
    logger.debug(
        "Options | stat_error=%s atm_bkg_correction=%s get_raw=%s convert_MHz=%s correctDt=%s "
        "rangeCorrected=%s smoothSig=%s smoothMethod=%s fft_filter=%s dayHour=%s "
        "acquisition_time=%s keep_invalid_profiles=%s",
        stat_error,
        atm_bkg_correction,
        get_raw,
        convert_MHz,
        correctDt,
        rangeCorrected,
        smoothSig,
        smoothMethod,
        fft_filter,
        dayHour,
        acquisition_time,
        keep_invalid_profiles,
    )

    # -->
    # Validate critical parameters early to avoid unnecessary processing when they are invalid.
    if binLimit <= 0:
        raise ValueError("binLimit must be positive.")
    if acquisition_time <= 0:
        raise ValueError("acquisition_time must be positive and expressed in seconds.")
    if nshots_mode not in {"universal", "per_file"}:
        raise ValueError("nshots_mode must be 'universal' or 'per_file'.")

    # -->
    # Apply FFT filter if enabled
    if fft_filter:
        logger.info("FFT filter for Zimmer-noise suppression is enabled.")
        try:
            from fft_filtering import filter_profile_fft  # noqa: F401
        finally:
            sys.path.pop(0)

    # -->
    # Initialize matrices and variables
    signal_matrix = []
    absolute_uncertainty_matrix = []
    relative_uncertainty_matrix = []
    acquisition_time_matrix = []
    date_matrix = []
    dateTime_matrix = []

    # -->
    # Initialize station_height to NaN. It will be updated by get_profile_v2() if available.
    station_height = np.nan
    altitude_update = None
    altitude_init = None

    # -------------------------------------------------------------------------
    # Dark profile
    # -------------------------------------------------------------------------
    drk_profile = None

    if dirDrk is not None:
        try:
            logger.info("Reading dark profile for channel %s / %s", ch_idx, ch_name)
            drk_profile, ch_drk_name, drk_start_time, drk_stop_time = avg_over_time_v1(
                dirDrk,
                ch_idx=ch_idx,
                ch_name=ch_name,
                nshots=nshots,
                resol=resol,
                convertMHz=convert_MHz,
                correct_dt=correctDt,
                fft_filter=fft_filter,
                debug=debug,
            )

            # drk_profile = np.asarray(drk_profile)#.squeeze()
            if debug:
                import matplotlib.pyplot as plt
                plt.plot(drk_profile)
                plt.title(f"Dark profile: {ch_name}")
                plt.show()
                plt.close()
            n_dark_bins = min(drk_profile.size, int(binLimit))
            altitude_init = np.arange(n_dark_bins, dtype=float) * resol

            logger.debug(
                "Dark profile loaded | ch=%s start=%s stop=%s diagnostics=%s",
                ch_drk_name,
                drk_start_time,
                drk_stop_time,
                _profile_diagnostics(drk_profile),
            )
        except Exception:
            logger.exception(
                "WARNING: dark correction was requested for channel %s, but the dark profile "
                "could not be read. Processing will continue without dark correction.",
                ch_name,
            )
            drk_profile = None
            altitude_init = None
    else:
        logger.warning(
            "WARNING: no dark directory/list was found for channel %s. "
            "Processing will continue without dark correction.",
            ch_name,
        )

    # -------------------------------------------------------------------------
    # Normal files
    # -------------------------------------------------------------------------
    if not isinstance(dirNrm, (list, tuple, np.ndarray)):
        logger.info("Normal input is a directory. Collecting files from: %s", dirNrm)
        list_files = sorted(
            file for file in get_file_paths(dirNrm)
            if fileType in file and ".dat" not in file
        )
    else:
        logger.info("Normal input is an explicit file list.")
        list_files = list(dirNrm)

    logger.info("Found %d normal files.", len(list_files))

    if len(list_files) == 0:
        raise FileNotFoundError("No normal files found in the provided directory/list.")

    inelastic_idx = {9, 10, 11, 12, 15, 16}
    correctOverlap = False
    fitting = False
    fitting_order = 3
    correct0Bin = firstBin > 0
    prev_datetime = None
    last_valid_file = None

    # -------------------------------------------------------------------------
    # File-processing loop
    # -------------------------------------------------------------------------
    for ifile, file in enumerate(list_files, start=1):
        logger.info("Processing file %d/%d | %s", ifile, len(list_files), file)

        # Photon-counting channels do not need dark correction in your current logic.
        active_dark_profile = drk_profile
        if "ph" in str(ch_name).lower():
            active_dark_profile = None
            logger.debug("Photon-counting channel detected. Dark profile set to None for this file.")

        try:
            profile_nshots = nshots
            if nshots_mode == "per_file":
                profile_nshots = LicelFileReader(file).GlobalInfo.numShotsL0 - 1
                if profile_nshots <= 0:
                    raise ValueError(
                        f"Invalid corrected shot count {profile_nshots} in {file}."
                    )
            logger.debug("Calling get_profile_v2()")
            profile, ch_name_from_file, dateTime, stopTime, station_height = get_profile_v2(
                file,
                active_dark_profile,
                smoothDrk=False,
                ch_idx=ch_idx,
                firstbin=firstBin,
                maxbins=binLimit,
                substract_atm_bkg=atm_bkg_correction,
                get_raw=get_raw,
                debug=debug,
                correctDt=correctDt,
                dead_time=dead_time,
                update_ph_dt=update_ph_dt,
                convertMHz=convert_MHz,
                resol=resol,
                nshots=profile_nshots,
                system_file=system_file,
                fft_filter=fft_filter,
            )

            ch_name = ch_name_from_file
            logger.debug(
                "get_profile_v2() returned | dateTime=%s stopTime=%s station_height=%s diagnostics=%s",
                dateTime,
                stopTime,
                station_height,
                _profile_diagnostics(profile),
            )

            profile = _validate_profile(profile, file=file, ch_idx=ch_idx, ch_name=ch_name, keep_invalid_profiles=keep_invalid_profiles, logger=logger)
            profile, altitude_update = _trim_profile_and_altitude(profile, altitude_init, binLimit, resol)

            logger.debug(
                "After trim | profile diagnostics=%s altitude_shape=%s altitude_min=%s altitude_max=%s",
                _profile_diagnostics(profile),
                altitude_update.shape,
                float(np.nanmin(altitude_update)) if altitude_update.size else None,
                float(np.nanmax(altitude_update)) if altitude_update.size else None,
            )

            current_datetime = _parse_lidar_datetime(dateTime)
            startDate = current_datetime.strftime("%d/%m/%Y")
            startTime = current_datetime.strftime("%H:%M:%S")

            if fill_time_gaps:
                _append_missing_profiles(
                    signal_matrix=signal_matrix,
                    date_matrix=date_matrix,
                    acquisition_time_matrix=acquisition_time_matrix,
                    dateTime_matrix=dateTime_matrix,
                    prev_datetime=prev_datetime,
                    current_datetime=current_datetime,
                    profile_length=profile.size,
                    acquisition_time=acquisition_time,
                    logger=logger,
                    absolute_uncertainty_matrix=absolute_uncertainty_matrix if stat_error else None,
                    relative_uncertainty_matrix=relative_uncertainty_matrix if stat_error else None,
                )

            prev_datetime = current_datetime

            if _should_skip_daytime(dateTime, dayHour):
                logger.info("Skipping file inside excluded dayHour window | dateTime=%s dayHour=%s", dateTime, dayHour)
                continue

            # -----------------------------------------------------------------
            # Optional preprocessing chain
            # -----------------------------------------------------------------
            if preprocessFlag:
                logger.debug("Starting additional preprocessing chain.")

                # Trigger delay / first-bin correction. get_profile_v2() keeps
                # the original range grid, so this is the single authoritative
                # location for applying an integer-bin trigger delay.
                logger.debug("Trigger-delay correction | enabled=%s firstBin=%s", correct0Bin, firstBin)
                if correct0Bin:
                    profile = _apply_integer_trigger_delay(profile, firstBin)
                    profile = _validate_profile(profile, file=file, ch_idx=ch_idx, ch_name=ch_name, keep_invalid_profiles=keep_invalid_profiles, logger=logger)

                logger.debug("Normalization flag is %s. No normalization is currently applied.", normalize)

                logger.debug("Polynomial fitting | enabled=%s order=%s", fitting, fitting_order)
                if fitting:
                    profile = polyfit_gpu(altitude_update, profile, fitting_order)
                    profile = _validate_profile(profile, file=file, ch_idx=ch_idx, ch_name=ch_name, keep_invalid_profiles=keep_invalid_profiles, logger=logger)

                logger.debug("Vertical smoothing | enabled=%s method=%s", smoothSig, smoothMethod)
                if smoothSig:
                    if smoothMethod == "dMASA":
                        start_idx = int(2000 / resol)
                        profile[start_idx:] = np.asarray(dynamic_MA_SA(profile[start_idx:], 5, 50, 21))
                    elif smoothMethod == "dMA":
                        profile = np.asarray(dynamic_MA(profile, 3, 100, 5))
                    elif smoothMethod == "savgol":
                        if debug:
                            if is_array_safe_for_svd(profile, condition_threshold=1e12):
                                logger.debug("SVD safety check passed before Savitzky-Golay smoothing.")
                            else:
                                raise ValueError("SVD safety check failed before Savitzky-Golay smoothing.")
                        profile = np.asarray(savgol_filter(profile, 21, 2))
                    elif smoothMethod == "dSA":
                        profile = np.asarray(dynamic_savgol_filter(profile, 3, 100, 5))
                    else:
                        raise ValueError(
                            "Unsupported smoothMethod. Expected one of: 'dMASA', 'dMA', 'savgol', 'dSA'."
                        )

                    profile = _validate_profile(profile, file=file, ch_idx=ch_idx, ch_name=ch_name, keep_invalid_profiles=keep_invalid_profiles, logger=logger)

                logger.debug("Overlap correction | enabled=%s", correctOverlap)
                if correctOverlap:
                    profile = callCorrect.corr_rcs_overlap(profile, altitude_update, 300)
                    profile = _validate_profile(profile, file=file, ch_idx=ch_idx, ch_name=ch_name, keep_invalid_profiles=keep_invalid_profiles, logger=logger)

                logger.debug("Range correction | enabled=%s", rangeCorrected)
                if rangeCorrected:
                    if profile.size != altitude_update.size:
                        raise ValueError(
                            f"Profile/altitude length mismatch before range correction: "
                            f"profile={profile.size}, altitude={altitude_update.size}."
                        )
                    profile = profile * altitude_update**2
                    profile = _validate_profile(profile, file=file, ch_idx=ch_idx, ch_name=ch_name, keep_invalid_profiles=keep_invalid_profiles, logger=logger)

                # Remove residual daytime inelastic channels.
                # Kept from your original logic, but path matching is made more explicit.
                if ch_idx in inelastic_idx and "\\02" in str(file):
                    logger.warning(
                        "Setting inelastic daytime profile to NaN | ch_idx=%s file=%s",
                        ch_idx,
                        file,
                    )
                    profile = np.full_like(profile, np.nan, dtype=float)

            # -----------------------------------------------------------------
            # Statistical errors
            # -----------------------------------------------------------------
            if stat_error:
                absolute_unc_array = absolute_uncertainty(profile)
                relative_unc_array = relative_uncertainty(profile)
                absolute_uncertainty_matrix.append(absolute_unc_array)
                relative_uncertainty_matrix.append(relative_unc_array)

            signal_matrix.append(profile)
            date_matrix.append(startDate)
            acquisition_time_matrix.append(startTime)
            dateTime_matrix.append(dateTime)
            last_valid_file = file

            logger.debug(
                "Stored profile | matrix_profiles=%d profile_diagnostics=%s",
                len(signal_matrix),
                _profile_diagnostics(profile),
            )

        except Exception:
            logger.exception(
                "Failed while processing file %d/%d | file=%s | ch_idx=%s ch_name=%s",
                ifile,
                len(list_files),
                file,
                ch_idx,
                ch_name,
            )
            if fail_fast:
                raise
            continue

    # -------------------------------------------------------------------------
    # Final matrix assembly
    # -------------------------------------------------------------------------
    if len(signal_matrix) == 0:
        raise RuntimeError(
            f"No valid profiles were processed for channel {ch_idx} / {ch_name}. "
            "Check earlier log messages for get_profile_v2(), background correction, dead-time correction, "
            "and profile validation failures."
        )

    signal_matrix = np.asarray(signal_matrix, dtype=float).T

    if stat_error:
        absolute_uncertainty_matrix = np.asarray(absolute_uncertainty_matrix, dtype=float).T
        relative_uncertainty_matrix = np.asarray(relative_uncertainty_matrix, dtype=float).T

    date_matrix = set(date_matrix)

    if altitude_update is None:
        raise RuntimeError("altitude_update was not created. This indicates that no valid profile was trimmed.")

    altitude_asl = altitude_update + station_height

    logger.info("Signal-matrix generation completed.")
    logger.info("Signal matrix shape: %s", signal_matrix.shape)
    logger.info("Altitude shape: %s", altitude_update.shape)
    logger.info("Altitude ASL shape: %s", altitude_asl.shape)
    logger.info("Unique dates: %d", len(date_matrix))
    logger.info("Time entries: %d", len(acquisition_time_matrix))
    logger.info("DateTime entries: %d", len(dateTime_matrix))
    logger.info("Channel name: %s", ch_name)
    logger.info("Station height: %s", station_height)
    logger.info("Last valid file: %s", last_valid_file)

    if stat_error:
        return (
            signal_matrix,
            absolute_uncertainty_matrix,
            relative_uncertainty_matrix,
            altitude_update,
            date_matrix,
            acquisition_time_matrix,
            dateTime_matrix,
            ch_name,
            station_height,
        )

    return (
        signal_matrix,
        altitude_update,
        date_matrix,
        acquisition_time_matrix,
        dateTime_matrix,
        ch_name,
        station_height,
    )


######################################################################################################################


def generate_signal_matrix_v2_backup(dirDrk, 
                                     dirNrm, 
                                     fileType='nrm', 
                                     ch_idx=1, 
                                     ch_name='_', 
                                     firstBin=21, 
                                     system_file=None,  
                                     binLimit = 5000,
                                     dayHour = [8,8.1], 
                                     stat_error=False, 
                                     atm_bkg_correction=False,
                                     get_raw=False, # to get the raw data fronm licel (PC= PE counts, AD= mV) instead of physical data
                                     convert_MHz=False, 
                                     correctDt=False, 
                                     rangeCorrected=True, 
                                     normalize = True, 
                                     acquisition_time=60, 
                                     nshots=100, 
                                     smoothSig = False, 
                                     smoothMethod='dMA', 
                                     preprocessFlag=False, 
                                     fft_filter=False,
                                     debug=False):
    """
    Generate a signal matrix for quicklook plotting.
    Version 2 backup: This version is a backup (15/05/2026) for original 2 that undergoes significant changes, and this version is more similar to the original version but with some updates and improvements. The main difference is that this version is not using the GPU for computations, and the preprocessing steps are included in the get_profile function, which makes the code more modular and easier to debug. This version also includes additional parameters for statistical error calculation, atmospheric and background correction, and FFT filtering for zimmer noise suppression.
    Parameters:
    list_files (list): A list of file paths containing raw binary data.
    dirDrk (str): The directory path for dark reference files.
    dirNrm (str): The directory path for normal reference files.
                    (option 2): Input can also be list of paths to files
    ch_idx (int): The channel index for the signal profile. Default is 1.
    binLimit (int): The maximum number of bins to be included in the plot. Default is 4000.
    dayHour = None or list of int/float: The start hour of the daytime. Default is None. which will not cut the data
        if set to any int value (correpond to hour): the value will be used as the start hour of the daytime, and filter out the data within this time period
    acquisition_time (int): The acquisition time in seconds. Default is 60.
    
    stat_error (bool): A boolean flag to enable statistical error calculation. Default is False.
    smoothSig (bool): A boolean flag to enable vertical (range) signal smoothing. Default is False.
    preprocessFlag (bool): A boolean flag to enable preprocessing (the standard lidar preprocessing). Default is False.
    fft_filter (bool): A boolean flag to enable FFT filtering to suppress zimmer noise. Default is False.
    atm_bkg_correction (bool): A boolean flag to enable atmospheric and background correction during preprocessing. Default is True.
    
    Returns:
    tuple: A tuple containing the signal matrix (2D numpy array), altitude array (1D numpy array), and date string.
    """
    firstBin = _coerce_first_bin(firstBin)

    # system parameters
    # acquisition_time = 60 # in seconds, can be found in the config file / the header of the raw file / operational log (protocol)
    correctDt = True
    if fft_filter: 
        print('fft filter for zimmer noise suppression is set to true')
        from fft_filtering import filter_profile_fft      
        # reset the path after importing the module        
        sys.path.pop(0)  
    #============================================================================
    # Prepartion before preprocessing
    #============================================================================
    signal_matrix = []
    absolute_uncertainty_matrix = []
    relative_uncertainty_matrix = []
    acquisition_time_matrix = []
    date_matrix = []
    dateTime_matrix = []
    # Simulate a loop that generates a new signal profile for each time step
    # ch_idx = 1
    # binLimit = 4000 # maximum number of bins to be included in the plot, 1 bin = 3.75 meters
    # altitude_asl = []
    if dirDrk is not None:
        try: 
            # drk_profile, ch_drk_name, startTime, stopTime = avg_over_time(dirDrk, ch_idx,ch_names=None, nshots=nshots,resol=3.75,convertMHz=convert_MHz, correct_dt=correctDt,debug=debug)
            drk_profile, ch_drk_name, startTime, stopTime = avg_over_time_v1(dirDrk, 
                                                                             ch_idx=ch_idx, 
                                                                             ch_name=ch_name, 
                                                                             nshots=nshots, 
                                                                             resol=3.75, 
                                                                             convertMHz=convert_MHz, 
                                                                             correct_dt=correctDt,
                                                                             fft_filter=fft_filter,
                                                                             debug=debug) # get the dark profile
            altitude_init    = np.linspace(0,len(drk_profile[:binLimit]),len(drk_profile[:binLimit])) * 3.75
            if debug: print(f'--> Dark profile shape: {drk_profile.shape} and have {np.sum(np.isnan(drk_profile))} NaN values or {np.sum(drk_profile == 0)} zeros')
        except: 
            print('failed to read the dark profile or not dark files found in the directory')
            drk_profile = None
            altitude_init    = None
    else: 
        drk_profile = None
        altitude_init    = None
    # get the datetime from the file names 
    
    if not isinstance(dirNrm, (list, np.ndarray)):
        print('directory of files is provided')
        list_files = sorted([file for file in get_file_paths(dirNrm) if fileType in file and '.dat' not in file])  
    else: 
        print('List of files is provided')
        list_files = dirNrm
    # if nightTime: list_files = sorted([file for file in get_file_paths(dirNrm) if 'nrm' in file and "\\02\\" not in file])
    # else: list_files = [file for file in get_file_paths(dirNrm) if 'nrm' in file]
    print(f'total nrm files {len(list_files)}')
    if len(list_files) == 0:
        print('no files in the directory')
        SystemExit()
    inelastic_idx = [9,10,11,12,15,16] # update later for other inelastic channels\
    correctOverlap = False
    fitting = False
    resol = 3.75 # in meters
    # firstBin = 1
    if firstBin > 0:        correct0Bin = True
    else:                  correct0Bin = False
    if debug: 
        print("==> Preprocessing the data, Stage I")
        print(f'start processing {len(list_files)} files')
        
    
    #============================================================================
    # Start of the processing vchain
    #============================================================================
    for ifile, file in enumerate(list_files):  
        #============================================================================
        # Read the profile from the raw binary file
        # -> dark and background corrected
        #============================================================================
        if 'ph' in ch_name: 
            drk_profile = None # set to None, since the dark profile is not needed for photon counting channels
            if debug: print(f'ph channel {ch_name}: No Dark Correction needed')
        try: 
            if debug: 
                print(f'(!) ==> Extracting profile data and metadata from file file: {file}')            
            profile,ch_name,dateTime, stopTime, station_height = \
                get_profile_v2(file,drk_profile,smoothDrk=False, ch_idx=ch_idx, firstbin=firstBin, maxbins=binLimit, 
                               substract_atm_bkg=atm_bkg_correction, get_raw=get_raw,debug=debug, 
                               correctDt=correctDt, convertMHz=convert_MHz, resol=3.75, nshots=nshots, 
                               system_file=system_file, fft_filter=fft_filter) 
            if debug: print(f'(!) ==> Extracting profile data and metadata from file file: {file} Done!')
            if debug:
                if profile.size == 0 or np.all(np.isnan(profile)) or np.all(profile == 0):
                    # print("(?) Last check befor submitting Array to the matrix")
                    # raise ValueError("The profile array is empty, contains only NaN values, or contains only zeros.")                                               
                    print("---> (WARNING!) The profile array is empty, contains only NaN values, or contains only zeros.")                                               
                else: 
                    print(f'--> Profile shape: {profile.shape} and have {np.sum(np.isnan(profile))} NaN values or {np.sum(profile == 0)} zeros')
        except Exception as e: 
            print(file, ' failed to read\n', e) 
            continue
        
        # plt.plot((remove_outliers_interpolate((profile[0]))))
        #----------------------------------------------------------------
        # Extract the profile data and metadata
        #----------------------------------------------------------------
        if altitude_init is not None:
            altitude = altitude_init.copy()       
        else:
            try: altitude = np.linspace(0,len(profile[0]),len(profile[0])) * 3.75
            except Exception as e: 
                altitude = np.linspace(0,binLimit,binLimit) * 3.75
                if debug: 
                    print(e)
                    print(f"Failed to create altitude array based on profile length, using binLimit instead. Error: {e}")
            
        altitude_update = np.array(altitude[:binLimit]) + resol#[:-firstBin]  # altitude dimension
        if debug: 
            print(f'--> Altitude shape: {altitude.shape} and have {np.sum(np.isnan(altitude))} NaN values or {np.sum(altitude == 0)} zeros')
            print(f'--> Altitude update shape: {altitude_update.shape} and have {np.sum(np.isnan(altitude_update))} NaN values or {np.sum(altitude_update == 0)} zeros')
        startDate  = dateTime.split(' ')[0]
        startTime  = dateTime.split(' ')[1]
        # dateTime   = f'{dateTime}'
        startHour  = float(startTime.split(':')[0])
        prevTime = dateTime
        if debug:
            print(f'---> obtained date information from the file name: {dateTime}')
            print(f'--> Start date: {startDate}, Start time: {startTime}, Start hour: {startHour}')
        
        # print(f'Altitude ASL: {altitude_asl}')
        # print(f'Altitude: {altitude_update}')
        # plt.plot(altitude_update,profile, label=ch_name)
        # plt.legend()
        # plt.show()
        # plt.close()
        # if ifile > 2: break
        #----------------------------------------------------------------
        # Filing in the time gap with nan values (when no measurement is done)
        #----------------------------------------------------------------
        if ifile != 0 :
            # dateTime =  convert to datetime
            nextTime = datetime.strptime(dateTime, '%d/%m/%Y %H:%M:%S')
            prevTime = datetime.strptime(prevTime, '%d/%m/%Y %H:%M:%S')
            if (nextTime - prevTime).total_seconds() > 61:
                # print("filling time gap")
                timeDiff = (nextTime - prevTime).total_seconds() # in seconds
                rep = int(timeDiff/(acquisition_time*60))
                if rep < 1: rep = 1
                stepSeconds = int(timeDiff / (rep+1))
                for i in range(0,rep):
                    datetimeString = (prevTime + (timedelta(seconds=stepSeconds*(i+1))))
                    dateTime_matrix.append(f'{datetimeString}')
                    timeString = f'{datetimeString}'.split(' ')[1]
                    # print(datetimeString)#, prevTime, stepSeconds)
                    # datetime.timedelta(seconds=6000)
                    signal_matrix.append([np.nan]*len(altitude_update))
                    date_matrix.append(startDate)
                    acquisition_time_matrix.append(timeString)
            if debug:
                print(f'-->> Filled the gaps in the data with nan values')
                # print(f'---> Previous time: {prevTime}, Next time: {nextTime}, Time difference: {timeDiff} seconds, Number of repetitions: {rep}, Step seconds: {stepSeconds}')
                    
        
        if startHour > dayHour[0] and startHour < dayHour[1]: continue

        #============================================================================
        # Start of preprocessing chains
        #============================================================================
        if preprocessFlag: 
            if debug: print("==> Preprocessing the data, Stage II")
            #----------------------------------------------------------------
            # Trigger Delay / first bin correction
            #----------------------------------------------------------------
            if debug: print(f"----> Trigger Delay correction ==> {correct0Bin} \tset 0bin = {firstBin}")
            if firstBin > 0: 
                # update the array to have the given bin as first bin (index 0), and keep the original size/length of the array, if the firsBin=10, make index 10 as 0 index, and move the rest of the array accordingly, and fill in the gap at the end with the last value of the original array
                profile = np.concatenate((profile[firstBin:], profile[-firstBin:])) # move the first bins to the end of the array
                # profile = profile[firstBin:] # remove the first bins
                if debug:
                    if profile.size == 0 or np.all(np.isnan(profile)) or np.all(profile == 0):
                        # print("(?) Last check befor submitting Array to the matrix")
                        raise ValueError("The profile array is empty, contains only NaN values, or contains only zeros.")                                               
            #----------------------------------------------------------------
            # Normalization to unity --> for some testing in the past
            #----------------------------------------------------------------
            if debug: print(f"----> normalization flag ==> {normalize}")
            # if normalize: 
            #     profile = norm_to_unity(profile) # normalize the profile to unity
            #     if debug:
            #         if profile.size == 0 or np.all(np.isnan(profile)) or np.all(profile == 0):
            #             # print("(?) Last check befor submitting Array to the matrix")
            #             raise ValueError("The profile array is empty, contains only NaN values, or contains only zeros.")                                               
            resol = 3.75
            # resol_t = resol / 3e8
            fitting = False ## set true for additional smoothing ???
            fitting_order = 3
            if debug: print(f"----> Polyfit for additional Smoothing ==> {fitting}")            
            #----------------------------------------------------------------
            # fitting ??
            #----------------------------------------------------------------
            if fitting: 
                try: 
                    profile = polyfit_gpu(altitude,  profile, fitting_order)
                    if debug:
                        if profile.size == 0 or np.all(np.isnan(profile)) or np.all(profile == 0):
                            # print("(?) Last check befor submitting Array to the matrix")
                            raise ValueError("The profile array is empty, contains only NaN values, or contains only zeros.")                                                   
                except Exception as e: 
                    if debug: print(e)
            #----------------------------------------------------------------
            # (additional) Vertical smoothing process
            #----------------------------------------------------------------
            
            if smoothSig: 
                if debug: print(f"(+) --> Apply vertical Smoothing ==> {smoothSig}")
                if debug: print(f"\t--> Smoothing method ==> {smoothMethod}")
                if smoothMethod     =='dMASA': profile[int(2000/3.73):] = np.array(dynamic_MA_SA(profile[int(2000/3.73):], 5, 50, 21)) # dynamic MA then SA
                elif smoothMethod   =='dMA': profile = np.array(dynamic_MA(profile, 3, 100, 5)) # dynamic MA
                elif smoothMethod   =='savgol': 
                    if debug: 
                        if is_array_safe_for_svd(profile, condition_threshold=1e12):
                            print("SVD is safe")
                        else:
                            print("SVD is not safe") 
                            raise ValueError("SVD is not safe for this array.")
                    # plt.plot(profile, label='savgol')
                    # plt.legend()
                    # plt.show()
                    # plt.close()
                    profile = np.array(savgol_filter(profile, 21, 2)) # savgol filter
                    if debug:
                        if profile.size == 0 or np.all(np.isnan(profile)) or np.all(profile == 0):
                            # print("(?) Last check befor submitting Array to the matrix")
                            raise ValueError("The profile array is empty, contains only NaN values, or contains only zeros.")                                                   
                    
                elif smoothMethod   =='dSA': profile = np.array(dynamic_savgol_filter(profile, 3, 100, 5)) # dynamic savgol filter
            #----------------------------------------------------------------
            # Cerrection of overlap function
            #----------------------------------------------------------------            
            if debug: print(f"(+) --> overlap correction ==> {correctOverlap}")
            if correctOverlap:
                profile = callCorrect.corr_rcs_overlap(profile, altitude, 300) # updates the values when necessary 
                if debug:
                    if profile.size == 0 or np.all(np.isnan(profile)) or np.all(profile == 0):
                        # print("(?) Last check befor submitting Array to the matrix")
                        raise ValueError("The profile array is empty, contains only NaN values, or contains only zeros.")                               
        
            #----------------------------------------------------------------
            # (additional) range correction functions
            #----------------------------------------------------------------    
            if debug: print(f"(+) --> range correction ==> {rangeCorrected}")
            if rangeCorrected: 
                if debug: print('\t(!) -->', len(profile), len(altitude_update), len(altitude_update[:binLimit]))
                profile = profile * altitude_update**2 # calculating the RCS --> this is an np.array
                if debug:
                    if profile.size == 0 or np.all(np.isnan(profile)) or np.all(profile == 0):
                        # print("(?) Last check befor submitting Array to the matrix")
                        raise ValueError("The profile array is empty, contains only NaN values, or contains only zeros.")
            #profile = (profile[0] - drk_profile[firstBin:]) * altitude[:-firstBin]**2 # calculating the RCS --> this is an np.array
        
            #----------------------------------------------------------------
            # (additional) filter remove any residual signal from daytime inelastic channels
            
            #----------------------------------------------------------------
            if ch_idx in inelastic_idx and '\\02' in file: 
                if debug: print(f"(+) --> remove daytime inelastic channels ==> {ch_idx}")
                profile = profile * np.nan
                if debug:
                    if profile.size == 0 or np.all(np.isnan(profile)) or np.all(profile == 0):
                        # print("(?) Last check befor submitting Array to the matrix")
                        raise ValueError("The profile array is empty, contains only NaN values, or contains only zeros.")
        #------------------------------------------------------------------------------------------------------------------
        # (additional) correction of atmospheric transmission and lidar-constant factor
        #------------------------------------------------------------------------------------------------------------------
        if stat_error:
            absolute_unc_array = absolute_uncertainty(profile)
            relative_unc_array = relative_uncertainty(profile)
            absolute_uncertainty_matrix.append(absolute_unc_array)
            relative_uncertainty_matrix.append(relative_unc_array)
            
        # if debug:      
        #     print('###########################################')   
        #     print("altitude shape: ", altitude.shape, 'altitude type: ', type(altitude))
        #     print("profile shape: ", profile.shape, 'profile type: ', type(profile))
        #     print("station height: ", station_height)
        #     print('###########################################')                   
        #----------------------------------------------------------------
        # Storing a single profile preprocessing signal into array, aling with:
        # > date, time, and acquisition time
        #----------------------------------------------------------------
        if debug:
            if profile.size == 0 or np.all(np.isnan(profile)) or np.all(profile == 0):
                # print("(?) Last check befor submitting Array to the matrix")
                raise ValueError("The profile array is empty, contains only NaN values, or contains only zeros.")
        signal_matrix.append(profile) # the profiles with altitude dimension and time dimentsion
        date_matrix.append(startDate) # the time dimenstion
        acquisition_time_matrix.append(startTime)
        dateTime_matrix.append(dateTime)

    #============================================================================
    # Storing preprocessed signals into matrix of signals, with metadata
    #============================================================================
    # Convert the list of profiles into a 2D NumPy array
    signal_matrix = np.array(signal_matrix).T  # Transpose so that each column is a time step
    if stat_error:
        absolute_uncertainty_matrix = np.array(absolute_uncertainty_matrix).T
        relative_uncertainty_matrix = np.array(relative_uncertainty_matrix).T
    date_matrix = set(date_matrix)
    # Debugging print statements
    # altitude_asl = altitude_update + station_height # convert altitude to a.s.l
    altitude_asl = altitude_update + station_height # convert altitude to a.s.l updateing the altitude to be a.s.l
    if debug:
        print('=================================================')
        print("=\t\tData information:\t\t=")
        print('=================================================')
        print("Signal matrix shape:", signal_matrix.shape)
        print("Altitude asl shape:", altitude_asl.shape)
        print("Date matrix length:", len(date_matrix))
        print("Acquisition time matrix length:", len(acquisition_time_matrix))
        print("DateTime matrix length:", len(dateTime_matrix))
        print("Channel name:", ch_name)
        print("Statistical Error: ", stat_error)
    # print("signal_matrix shape:", signal_matrix.shape)
    # print("altitude length:", len(altitude*3.75))
    # print("date_matrix length:", len(date_matrix))
    # print("ch_name:", ch_name)   
    print('\n===========================\n(!) ==> Simple PreProcessing Done!')
    if stat_error: return signal_matrix, absolute_uncertainty_matrix, relative_uncertainty_matrix, altitude_update, date_matrix, acquisition_time_matrix, dateTime_matrix, ch_name, station_height
    else: return signal_matrix, altitude_update, date_matrix, acquisition_time_matrix, dateTime_matrix, ch_name, station_height



def combine_xarray_datasets(ds1, ds2, saveFile=False, campaign_name=None, file_path=None):
    """
    Combine two xarray Datasets of the same structure, using the attribute 'channel_name' as a new dimension.

    Parameters:
    ds1 (xr.Dataset): The first xarray Dataset.
    ds2 (xr.Dataset): The second xarray Dataset.

    Returns:
    xr.Dataset: The combined xarray Dataset.
    """
    if 'channel' in ds1.dims:
        combined_ds = xr.concat([ds1, ds2.expand_dims({'channel': [ds2.attrs['channel_name']]})], dim='channel')
    else: # Extract the channel names from the attributes
        ch_name1 = ds1.attrs['channel_name']
        ch_name2 = ds2.attrs['channel_name']

        # Add a new dimension 'channel' to each dataset
        ds1 = ds1.expand_dims({'channel': [ch_name1]})
        ds2 = ds2.expand_dims({'channel': [ch_name2]})

        # Combine the datasets along the new 'channel' dimension
        combined_ds = xr.concat([ds1, ds2], dim='channel')
        # Add script to remove repetition in acquisition_time variable,
        # since all channels have the same acquisition time, so this variable does not need channel dimensions
        

    # Remove the 'channel_name' attribute
    combined_ds.attrs.pop('channel_name', None)
    
    if saveFile:
        # Save the Dataset to a NetCDF file
        combined_ds.to_netcdf(f'{file_path}\\{campaign_name}.nc')
        print(f"Signal matrix saved to {file_path}")

    return combined_ds


def process_channel(channel_id, debugFlag=False, first_bin_file=None):
    # Optional debugging with pdb/ipdb
    if debugFlag:
        import pdb
        pdb.set_trace()  # This will trigger a debugger if debugFlag is True.
    # signal_matrix, altitude_update, date_matrix, acquisition_time_matrix, dateTime_matrix, ch_name = generate_signal_matrix(
    #     dirDrk, dirNrm, ch_idx=channel_id, firstBin=8, binLimit=maxBin, dayHour=[0, 0.1],
    #     rangeCorrected=rangeCorrectedTag, normalize=normalizeTag, acquisition_time=dT,
    #     smoothSig=smoothSig, smoothMethod=smoothMethod, preprocessFlag=preprocessFlag
    # )
    
    ch_names    = ['0355_s_an','0355_s_ph','0355_p_an','0355_p_ph','1064_s_an','0532_p_an','0532_p_ph','0532_s_an','0532_s_ph','0387_o_an','0387_o_ph','0408_o_an','0408_o_ph','0607_o_an','0607_o_ph','0470_o_an','0470_o_ph']
    if first_bin_file is not None:
        ch_str = first_bin_file["channel_str"][channel_id]
        ch_firstBin = first_bin_file['first_bin'][channel_id]
    else:
        ch_str = ch_names[channel_id]
        ch_firstBin = 8
    preprocessFlag      = True  # flag for preprocessing
    rangeCorrectedTag   = True  # flag for range corrected signal
    smoothVertical      = False # flag for smoothing the signal
    errors_flag         = False
    convert_MHz_flag    = False # convert the signal to MHz 
    correctdT_flag      = True # correct the time delay in the signal
    smoothMethod        = 'savgol'   # flag for smoothing method, only used when smooth is True
    
    signal_matrix, altitude_update, date_matrix, acquisition_time_matrix, dateTime_matrix, ch_name, station_height = generate_signal_matrix_v2(dirDrk, nrmPaths, ch_idx=channel_id, ch_name=ch_str, firstBin=ch_firstBin, system_file=first_bin_file, binLimit=maxBin, dayHour=[0, 0.1],
                stat_error=errors_flag, convert_MHz=convert_MHz_flag, correctDt=correctdT_flag, rangeCorrected=rangeCorrectedTag, normalize=normalizeTag, acquisition_time=dT,
                smoothSig=smoothVertical, smoothMethod=smoothMethod, preprocessFlag=preprocessFlag, debug=False)
    
    
    ds = save_signal_matrix_to_xarray(
        signal_matrix, altitude_update, date_matrix, acquisition_time_matrix, dateTime_matrix,
        ch_name, saveFile=False, campaign_name=campaign_name, file_path=dir_preprocess
    )
    return ds

def grab_measurement_data(
    from_iFile,
    irow,
    campaign_name,
    raw_directory,
    selectFolder,
    autoDark,
    drk_manual,
    inputfile_data,
    selectDate=None,
    oldSystem_flag=False,
):
    """Resolve normal and dark input folders under the supplied raw-data root."""
    if from_iFile:
        print('!! Reading from input file: ')
        row = inputfile_data.iloc[irow]
        campaign_name = row['campaign_name']
        dirDrk = row['drk_path']
        missing_dark = pd.isna(dirDrk) or str(dirDrk).strip().lower() in {'', 'none', 'nan'}
        dirNrm = os.path.join(raw_directory, campaign_name)
    else:
        print('!! Reading from manual input')
        dirNrm = selectFolder or os.path.join(raw_directory, campaign_name)
        dirDrk = drk_manual
        missing_dark = False

    if autoDark or missing_dark:
        dark_paths = {
            os.path.dirname(path)
            for path in get_file_paths(dirNrm)
            if 'drk' in path
        }
        exclusions = ('drk_', 'test') if autoDark else ('drk_', 'dark', 'test')
        dirDrk = max(
            (path for path in dark_paths if not any(token in path for token in exclusions)),
            default=None,
        )

    print("selected campaign: ", campaign_name, "\nNrm path: ", dirNrm, "\nDrk path: ", dirDrk)
    df_nrmPaths_all = readers.get_meta_rawPaths_dates(
        dirNrm, "nrm", oldSystem=oldSystem_flag, debug=False
    )
    return dirNrm, dirDrk, df_nrmPaths_all


import warnings
def filter_measurement_time(manualSelection=False, 
                            start_date='2026-03-19 06:00:00', 
                            end_date='2026-03-19 20:00:00', 
                            df_nrmPaths_all=None):
    if manualSelection:
    # Select a specific date range
        start_date = start_date 
        end_date   = end_date   
    else: # include all the data
        datetimelist = sorted(df_nrmPaths_all.index)
        start_date = str(datetimelist[0])
        end_date   = str(datetimelist[-1])
    # start_date = '2024-12-13 21:00:00'
    # end_date   = '2024-12-14 03:00:00'
    print(f'selected date: {start_date} - {end_date}')
    df_nrmPaths = df_nrmPaths_all[(df_nrmPaths_all.index >= start_date) & (df_nrmPaths_all.index <= end_date)]
    nrmDates, nrmPaths = df_nrmPaths.index, df_nrmPaths['rawFile'].values
    print(f'selected files: {len(nrmPaths)}')
    if len(nrmPaths) == 0:
        warnings.warn('no files selected')
        raise SystemExit('Program stopped: no files selected')
    str_date = start_date.replace(':', '')
    stp_date = end_date.replace(':', '')
    return nrmDates, nrmPaths, str_date, stp_date

def __main__():
    return
