"""
_main
===========

This module provides functionalities for:
1. prerequisites modules required for running the rest of the module:
    Togother with smoothing modules

Author: Afwan Hafiz
Created: 21.07.2023
"""

from glob import glob
import os, warnings
import numpy as np
import pandas as pd


def __init__(self, world_name):
    self.name = world_name

import os


import os


def get_file_paths(directory, file_format=None, max_depth=5, _level=0):
    """
    Find files within a directory tree, optionally filtered by file extension.

    The function recursively searches `directory` and its subdirectories
    for files. If `file_format` is specified, only files whose names end
    with the given extension are returned. If `file_format` is ``None``,
    all files are included regardless of their extension.

    The recursion depth is limited by `max_depth`.

    Parameters
    ----------
    directory : str or os.PathLike
        Path to the root directory to search.

    file_format : str or None, optional
        File extension or filename suffix used to filter the files.

        If ``None`` (default), all files are included regardless of
        their file extension.

        Examples:

        - ``None`` : include all files.
        - ``'.nc'`` : include only NetCDF files.
        - ``'.csv'`` : include only CSV files.
        - ``'.txt'`` : include only text files.

    max_depth : int, optional
        Maximum number of subdirectory levels to search below `directory`.
        Default is ``5``.

        Depth is interpreted as:

        - ``0`` : search only the root directory.
        - ``1`` : include direct subdirectories.
        - ``2`` : include subdirectories two levels below the root.
        - etc.

    _level : int, optional
        Current recursion depth. Used internally by the recursive search.
        This argument should normally not be provided by the user.
        Default is ``0``.

    Returns
    -------
    list of str
        List containing the full paths of all matching files.

        If `file_format` is ``None``, all files found within the specified
        directory depth are returned.

        If no matching files are found, an empty list is returned.

    Notes
    -----
    File extension matching is case-sensitive. For example, ``'.nc'``
    does not match a file ending in ``'.NC'``.

    The search stops descending into subdirectories once `max_depth`
    is exceeded.

    Examples
    --------
    Find all files up to five directory levels deep:

    >>> files = get_file_paths("local/measurements")

    Find only NetCDF files:

    >>> files = get_file_paths(
    ...     "local/measurements",
    ...     file_format=".nc"
    ... )

    Find only CSV files up to two subdirectory levels deep:

    >>> files = get_file_paths(
    ...     "local/measurements",
    ...     file_format=".csv",
    ...     max_depth=2
    ... )

    Find all files only in the root directory:

    >>> files = get_file_paths(
    ...     "local/measurements",
    ...     max_depth=0
    ... )
    """

    if _level > max_depth:
        return []

    file_paths = []

    for entry in os.scandir(directory):

        if entry.is_dir():
            file_paths.extend(
                get_file_paths(
                    entry.path,
                    file_format=file_format,
                    max_depth=max_depth,
                    _level=_level + 1,
                )
            )

        elif entry.is_file():
            if file_format is None or entry.name.endswith(file_format):
                file_paths.append(entry.path)

    return file_paths

def getfilespath(root_dir, file_extension='*', exclude_extension='.dat', campaign='all', start_time=None, stop_time=None):
    '''
    Function: 
        get full path to each files in the given directory and subdirectories
    Params:
        root_dir (str) = directory containing the measurement files
        file_extension (str) = the extension (format) of measurement files (default '*')
        exclude_extension (str) = the extension to exclude from the list (default '.dat')
        campaign (str) = the campaign name, default set to 'all'
        start_time (int) = the start of measurement time to be included in the processing (format: 231344 as ddhhmm) 
        stop_time (int) = the end of measurement time to be included in the processing (format: 231344 as ddhhmm) 
    Return:
        List of full file paths
    '''
   
    # Get a list of all subdirectories in the root directory
    all_subdirectories = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]

    # Create a list to store the path of all files with the specified extension
    txt_files = glob(os.path.join(root_dir, f"*.{file_extension}"))

    # Loop through all subdirectories
    for subdir in all_subdirectories:
        # Get the full path of the subdirectory
        subdir_path = os.path.join(root_dir, subdir)
        # Use glob to search for all files with the specified extension in the subdirectory
        txt_files_in_subdir = glob(os.path.join(subdir_path, f"*.{file_extension}"))
        # Add the found files to the list of all files
        txt_files.extend(txt_files_in_subdir)
    
    # Filter out files with the excluded extension
    txt_files = [file for file in txt_files if not file.endswith(exclude_extension)]

    # Filter based on the campaign names
    if campaign != 'all':
        # Filter based on the measurement time
        if start_time is not None and stop_time is not None:
            txt_files = [file for file in txt_files if campaign in file]
            filter_files = []
            for file in txt_files:
                mea_time = int(f'{file[-15:-13]}{file[-13:-11]}{file[-10:-8]}')  # Measurement time
                if mea_time >= start_time and mea_time <= stop_time:
                    filter_files.append(file)
            txt_files = filter_files  # Updating list of data
        else:
            txt_files = [file for file in txt_files if campaign in file]      

    return txt_files

def get_folder_paths(directory):
    '''
    Function:
    to get the full path of all folder the the given directoty

    Parameters:
    directory (str): The path of the directory

    Return:
    folders (list of string): list of folder path 
    '''
    import os

    # Get a list of all items in the directory
    items = os.listdir(directory)

    # Filter the list to include only directories
    folders = [os.path.join(directory, item) for item in items if os.path.isdir(os.path.join(directory, item))]

    # Print the list of folder paths
    return folders

# selec from file list
def get_folders_with_no_subfolders(directory, exclude_empty=False):
    # List to store paths of folders with no subfolders
    no_subfolder_paths = []
    
    # Walk through the directory
    for root, dirs, files in os.walk(directory):
        # If there are no subdirectories in 'dirs'
        if not dirs:
            # Check if the folder is empty and exclude if necessary
            if exclude_empty:
                # Check if the folder has no files or non-empty subfolders
                if not files:
                    continue  # Skip the folder if it's empty (no files)
            
            # Add the folder to the result list
            no_subfolder_paths.append(root)
    
    return no_subfolder_paths

def filter_files(files_paths,search_string='mddhh'):
    '''
    param:
    files (list of string): containing the paths to files
    search_string(string):

    return:
    list of selected file paths based on the selection string criteria
    '''
    files_paths = [file for file in files_paths if search_string in file]
    return files_paths


def dict_file_paths(self, directory, file_format, campaign):
    """s
    funciton:
        get all averaged files path if the given campaign in the given directory
    params: 
        dir (str) of directory contains the averaged files
        camapaign (str) of the campaign name, i.e., 'krakow' or 'bucharest'
    """
    list_paths = [path for path in getfilespath(directory, file_format, campaign=campaign)]

    def _create_dict(avg_paths):
        temp_dict = {}
        for path in avg_paths:
            names = (path.split('\\'))[-1]
            name = names[:-4]
            temp_dict[f'{name}'] = path
        return dict

    _path = [data for data in list_paths if
             'nrm' in data and 'std' not in data and 'test' not in data and 'signal' not in data]
    dict_glue_path = _create_dict(list_paths)

    return dict_glue_path


def matching_dark_raw(campaign, avg_raw_dict, avg_drk_dict, print=False):
    """
    params:
        campaign (str) = 
        avg_raw_dict (dict or list of str) = if list of str, it must be list of full path to avg files 
        avg_drk_dict (dict or list of str) = 
    return:
        (dict) of file names of nrm and drk files that match the dates
    """
    # --- fitting raw data and dark based on the neaserst date
    matching_keys = {}  #

    raw_list, drk_list_sel = [], []
    nrm_list, drk_list = avg_raw_dict.keys(), avg_drk_dict.keys()
    # nrm_list = [nrm_data for nrm_data in nrm_keys if campaign in nrm_data]
    # drk_list = [drk_data for drk_data in drk_keys if campaign in drk_data]
    # try: 
    #     nrm_list = [nrm_data for nrm_data in avg_raw_dict.keys() if campaign in nrm_data]
    #     drk_list = [drk_data for drk_data in avg_drk_dict.keys() if campaign in drk_data]
    #     print(nrm_list)
    # except: 
    #     nrm_list = [(nrm_data.split('\\'))[-1] for nrm_data in avg_raw_dict if campaign in nrm_data]
    #     drk_list = [(drk_data.split('\\'))[-1] for drk_data in avg_drk_dict if campaign in drk_data]
    #     # nrm_list = nrm_list
    #     # drk_list = drk_list.split('\\')[-1]
    #     # print(len(drk_list),len(nrm_list))
    # print(nrm_list)
    for nrm_data in nrm_list:
        print(type(nrm_data))
        if len(drk_list) > 1:  # loop for campaign that has more that one dark signal tests
            idx = 0  # index of dark data to be selected in the calculation (default = 0)
            compare_0 = 999  # 0 the different of time between time of measurement of raw and dark signals
            sel_drk = 0
            for drk in drk_list:
                compare = abs((int(nrm_data.split('_')[1])) - (int(drk.split('_')[1])))
                print(compare)
                if compare < compare_0:
                    sel_drk_data = drk
                    compare_0 = compare
            if print == True: print(f'selected raw data: {nrm_data}\t -> selelected dark data: {sel_drk_data}')
            raw_list.append(nrm_data)
            drk_list_sel.append(sel_drk_data)
        else:
            for drk in drk_list:
                raw_list.append(nrm_data)
                drk_list_sel.append(sel_drk_data)
                if print == True: print(f'selected raw data: {nrm_data}\t -> selelected dark data: {drk}')

    df_matching = pd.DataFrame({"nrm_keys": raw_list, "drk_keys": drk_list_sel})
    matching_keys[f'{campaign}'] = df_matching
    return matching_keys


def matching_dark_raw_v2(campaign, dict_avg_nrm, dict_avg_drk):
    """
    params:
        campaign (str) = 
        avg_raw_dict (dict or list of str) = if list of str, it must be list of full path to avg files 
        avg_drk_dict (dict or list of str) = 
    return:
        (dict) of file names of nrm and drk files that match the dates
    """
    # --- fitting raw data and dark based on the neaserst date
    matching_keys = {}  #

    raw_list, drk_list_sel = [], []
    # nrm_list,drk_list = dict_avg_nrm.keys(),dict_avg_drk.keys()
    for nrm_data in dict_avg_nrm.keys():
        # print((nrm_data))           
        if len(dict_avg_drk.keys()) > 1:  # loop for campaign that has more that one dark signal tests
            idx = 0  # index of dark data to be selected in the calculation (default = 0)
            compare_0 = 999  # 0 the different of time between time of measurement of raw and dark signals
            sel_drk = 0
            for drk in dict_avg_drk.keys():
                compare = abs((int(nrm_data.split('_')[1])) - (int(drk.split('_')[1])))
                # print(compare)
                if compare < compare_0:
                    sel_drk_data = drk
                    compare_0 = compare
            if print == True: print(f'selected raw data: {nrm_data}\t -> selelected dark data: {sel_drk_data}')
            raw_list.append(nrm_data)
            drk_list_sel.append(sel_drk_data)
        else:
            for drk in dict_avg_drk.keys():
                raw_list.append(nrm_data)
                drk_list_sel.append(drk)
                if print == True: print(f'selected raw data: {nrm_data}\t -> selelected dark data: {drk}')

    df_matching = pd.DataFrame({"nrm_keys": raw_list, "drk_keys": drk_list_sel})
    matching_keys[f'{campaign}'] = df_matching
    return matching_keys


def dataLabel(dataframe):
    labelPC = [label for label in dataframe.columns if '_ph' in label and 'Unnamed' not in label]
    labelAD = [label for label in dataframe.columns if '_an' in label and 'Unnamed' not in label]
    labelAL = [label for label in dataframe.columns if 'Unnamed' not in label]
    return labelAL, labelAD, labelPC


def propagateSTD(std1, std2):
    """
    Propagate the error or std of two inputs in the calculations
    :param std1: scalar or array-like
    :param std2: scalar or array-like --> containing the errors or std
    :return: propagated std
    """
    return np.sqrt(std1 ** 2 + std2 ** 2)




class readerFunctions:
    def get_meta_rawPaths_dates(self, rawFiles, fileType='nrm', oldSystem=False, debug=False):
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
        
        for file in rawFiles:
            if '.dat' in file or '.txt' in file: continue
            if fileType not in file: 
                if oldSystem==False: continue
                elif oldSystem==True: 
                    if debug: print('Warning: old system, fileType not in folder name')
            if 'temp' in file: continue
            try:
                if fileType == 'pcb' or fileType == 'pcl': dates = file.split('\\')[-5]
                else: 
                    if oldSystem: dates = file.split('\\')[-2]
                    else: dates = file.split('\\')[-4]
                timeString = file.split('\\')[-1].split('.')
                if 'a' in timeString:
                    replace_a = timeString[0].replace('a', '20')
                    timeString[0] = replace_a
                    dates = file.split('\\')[-3]
                if debug: 
                    print('date: ', dates)
                    print('timeString: ', timeString)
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
        # print(df['rawFile'].iloc[0])
        print(f'total files raw: {len(df)}')
        print(f'start of measurement: \t{df.index[0]}')
        print(f'end of measurement: \t{df.index[-1]}')
        return df
    def filter_nrm_paths_from_dfList(self, df_nrmPaths_all: pd.DataFrame, manualSelection: bool = False, start_date:str = '2025-06-10 00:00:00', end_date:str   = '2025-06-11 00:00:00'):
        """Filter out paths that do not contain 'nrm'."""
        if manualSelection is None:
            start_date = str(df_nrmPaths_all.index[0])
            end_date   = str(df_nrmPaths_all.index[-1])
        # start_date = '2024-12-13 21:00:00'
        # end_date   = '2024-12-14 03:00:00'
        print(f'selected date: {start_date} - {end_date}')
        df_nrmPaths = df_nrmPaths_all[(df_nrmPaths_all.index >= start_date) & (df_nrmPaths_all.index <= end_date)]
        nrmDates, nrmPaths = df_nrmPaths.index, df_nrmPaths['rawFile'].values
        print(f'selected files: {len(nrmPaths)}')
        if len(nrmPaths) == 0:
            warnings.warn('no files selected')
            raise SystemExit('Program stopped: no files selected')
        return nrmDates, nrmPaths
import math
class uncertainty_calculations:
    @staticmethod
    def absolute_uncertainty(counts):
        """
        Calculate absolute uncertainty for photon counting assuming Poisson statistics.
        
        Parameters:
            counts (float/array-like): Measured photon counts.
            
        Returns:
            float: Absolute uncertainty (sqrt(counts)).
        """
        if isinstance(counts, (int, float)):
            return math.sqrt(counts)
        else:
            return np.sqrt(counts)

    @staticmethod
    def relative_uncertainty(counts):
        """
        Calculate relative uncertainty for photon counting.
        Multiply by 100 to get percentage.
        
        Parameters:
            counts (float/array-like): Measured photon counts.
            
        Returns:
            float: Relative uncertainty as a fraction.
        """
        abs_unc = uncertainty_calculations.absolute_uncertainty(counts)
        if isinstance(counts, (int, float)):
            return abs_unc / counts if counts != 0 else float('inf')
        else:
            return np.divide(abs_unc, counts, out=np.full_like(abs_unc, float('inf')), where=counts != 0)


