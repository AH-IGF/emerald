"""Convert tabular lidar profiles to :mod:`xarray` and NetCDF.

The conversion functions in this module accept profile data arranged by
altitude and channel and return an :class:`xarray.Dataset` containing:

``lidar_signal``
    Nominal signal values with dimensions ``("channel", "altitude")``.
``lidar_signal_std``
    Signal standard deviations with the same dimensions and coordinates.

Three input layouts are supported:

* :func:`convert_to_netcdf` accepts uncertainty-aware channel values.
* :func:`convert_to_netcdf_v2` accepts nominal values and uncertainties in
  separate dataframes.
* :func:`convert_to_netcdf_v3` accepts nominal and ``std`` columns in one
  dataframe and can optionally write the result.

All input dataframes must contain an ``altitude`` column. An optional
``Unnamed: 0`` column, commonly produced by CSV serialization, is ignored.

Notes
-----
The ``v2`` and ``v3`` names are retained for compatibility with existing
notebooks. These functions convert already prepared profiles; raw-file
reading, signal correction, and analogue/photon-counting gluing are handled
by other package modules.

Author: Afwan Hafiz
Created: 01.08.2023
"""

from pathlib import Path

import uncertainties.unumpy as unp
import xarray as xr

__all__ = [
    "convert_to_netcdf",
    "convert_to_netcdf_v2",
    "convert_to_netcdf_v3",
]

_METADATA_COLUMNS = {"altitude", "Unnamed: 0"}


def _create_lidar_dataset(
    nominal_values,
    std_values,
    altitude,
    nominal_name,
    std_name,
):
    """Create a channel-by-altitude dataset from signal dictionaries."""
    signal = xr.DataArray(
        list(nominal_values.values()),
        dims=["channel", "altitude"],
        coords={
            "channel": list(nominal_values.keys()),
            "altitude": altitude,
        },
        name=nominal_name,
    )
    signal_std = xr.DataArray(
        list(std_values.values()),
        dims=["channel", "altitude"],
        coords={
            "channel": list(std_values.keys()),
            "altitude": altitude,
        },
        name=std_name,
    )

    return xr.Dataset(
        {
            "lidar_signal": signal,
            "lidar_signal_std": signal_std,
        }
    )


def _save_dataset(dataset, output_path, output_name, announce_before=False):
    """Write a dataset and report its output filename."""
    output_file = Path(output_path) / output_name
    message = f"{output_name} saved"

    if announce_before:
        print(message)

    dataset.to_netcdf(output_file)

    if not announce_before:
        print(message)


def convert_to_netcdf(dataframe, output_path, filename):
    """Convert uncertainty-aware channel data and write it to NetCDF.

    Parameters
    ----------
    dataframe : pandas.DataFrame
        Profile table containing ``altitude`` and one or more channel columns.
        Channel values must be compatible with
        :mod:`uncertainties.unumpy`, so their nominal values and standard
        deviations can be extracted.
    output_path : str or path-like
        Existing destination directory.
    filename : str
        Output stem. The file is written as ``<filename>.nc``.

    Returns
    -------
    xarray.Dataset
        Dataset containing ``lidar_signal`` and ``lidar_signal_std``.

    Notes
    -----
    This function always writes a NetCDF file. It does not modify the input
    dataframe.
    """
    profile_data = dataframe
    altitude = profile_data["altitude"].values
    channels = [
        column
        for column in profile_data.columns
        if column not in _METADATA_COLUMNS
    ]
    nominal_values = {}
    std_values = {}

    for channel in channels:
        nominal_values[channel] = unp.nominal_values(profile_data[channel])
        std_values[channel] = unp.std_devs(profile_data[channel])

    dataset = _create_lidar_dataset(
        nominal_values,
        std_values,
        altitude,
        nominal_name="nominal_values",
        std_name="std_values",
    )
    _save_dataset(
        dataset,
        output_path,
        f"{filename}.nc",
        announce_before=True,
    )

    return dataset


def convert_to_netcdf_v2(
    dataframe_sig,
    dataframe_std,
    output_path,
    filename,
):
    """Convert separate signal and uncertainty tables and write NetCDF.

    Parameters
    ----------
    dataframe_sig : pandas.DataFrame
        Nominal signal values. Must contain ``altitude`` plus channel columns.
    dataframe_std : pandas.DataFrame
        Standard deviations for the channels in ``dataframe_sig``. Channel
        names must match those in ``dataframe_sig``.
    output_path : str or path-like
        Existing destination directory.
    filename : str
        Output stem. The file is written as
        ``preprocessed_<filename>.nc``.

    Returns
    -------
    xarray.Dataset
        Dataset containing ``lidar_signal`` and ``lidar_signal_std``.

    Notes
    -----
    Altitude coordinates are taken from ``dataframe_sig``. This function
    always writes a NetCDF file.
    """
    altitude = dataframe_sig["altitude"]
    channels = [
        column
        for column in dataframe_sig.columns
        if column not in _METADATA_COLUMNS
    ]
    nominal_values = {}
    std_values = {}

    for channel in channels:
        nominal_values[channel] = dataframe_sig[channel]
        std_values[channel] = dataframe_std[channel]

    dataset = _create_lidar_dataset(
        nominal_values,
        std_values,
        altitude,
        nominal_name="sig_data",
        std_name="std_data",
    )
    _save_dataset(
        dataset,
        output_path,
        f"preprocessed_{filename}.nc",
        announce_before=True,
    )

    return dataset


def convert_to_netcdf_v3(
    dataframe,
    osave=False,
    output_path="D:",
    filename="Title",
):
    """Convert adjacent nominal and standard-deviation columns to a dataset.

    Parameters
    ----------
    dataframe : pandas.DataFrame
        Profile table containing ``altitude``, nominal channel columns, and
        standard-deviation columns whose names contain ``"std"``.
    osave : bool, default False
        Write the dataset to NetCDF when true. By default, only the in-memory
        dataset is returned.
    output_path : str or path-like, default "D:"
        Destination directory used when ``osave`` is true.
    filename : str, default "Title"
        Output stem. The file is written as ``<filename>.nc``.

    Returns
    -------
    xarray.Dataset
        Dataset containing ``lidar_signal`` and ``lidar_signal_std``.

    Notes
    -----
    Nominal columns and columns containing ``"std"`` are paired by dataframe
    column order. Pairing stops at the end of the shorter group, as defined by
    :func:`zip`.
    """
    profile_data = dataframe
    altitude = profile_data["altitude"].values
    channels = [
        column
        for column in profile_data.columns
        if column not in _METADATA_COLUMNS and "std" not in column
    ]
    std_channels = [
        column
        for column in profile_data.columns
        if column not in _METADATA_COLUMNS and "std" in column
    ]
    nominal_values = {}
    std_values = {}

    # Preserve the existing positional pairing and truncation behavior.
    for channel, std_channel in zip(channels, std_channels):
        nominal_values[channel] = profile_data[channel]
        std_values[channel] = profile_data[std_channel]

    dataset = _create_lidar_dataset(
        nominal_values,
        std_values,
        altitude,
        nominal_name="nominal_values",
        std_name="std_values",
    )

    if osave:
        _save_dataset(dataset, output_path, f"{filename}.nc")

    return dataset


# Source-preserving helpers extracted from the raw preprocessing notebook.

def raw_notebook_save_signal_matrix_to_xarray(signal_matrix, altitude_update, date_matrix, acquisition_time_matrix, dateTime_matrix, ch_name, ch_id, saveFile, campaign_name, file_path, smoothSig=False, smoothMethod=None, rangeCorrectedTag=True, normalizeTag=False):
    import xarray as xr
    '\n    Save the signal matrix to an xarray Dataset and store it in a NetCDF file.\n\n    Parameters:\n    signal_matrix (np.array): The signal matrix to be saved.\n    altitude_update (np.array): The altitude dimension.\n    date_matrix (list): The dates dimension.\n    acquisition_time_matrix (list): The time dimension.\n    dateTime_matrix (list): The datetime dimension.\n    ch_name (str): The channel name to be saved as a global attribute.\n    saveFile (bool): Flag to save the file.\n    campaign_name (str): The campaign name to be used in the file name.\n    file_path (str): The path where the NetCDF file will be saved.\n    '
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
    ds = xr.Dataset({'lidar_signal': (['altitude', 'time'], signal_matrix)}, coords={'altitude': altitude_update, 'time': dateTime_matrix, 'acquisition_time': ('time', acquisition_time_matrix)}, attrs={'channel_name': ch_name, 'channel_id': ch_id, 'date': list(date_matrix), 'range_corrected': rangeCorrected, 'normalized': normalized, 'smoothing': smoothing})
    if saveFile:
        ds.to_netcdf(f'{file_path}\\{campaign_name}_{ch_name}.nc')
        print(f'Signal matrix saved to {file_path}')
    return ds

