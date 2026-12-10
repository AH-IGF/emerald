"""EMORAL quicklook processing engine.

This module is mechanically derived from the optional interactive notebook.
Streamlit executes it with its own Python interpreter; Jupyter is not involved.
"""

# %% [notebook cell 3]
from datetime import datetime
from pathlib import Path
import sys
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from emoral_processing._main import get_file_paths, readerFunctions
from emoral_processing._preprocessingHelper import fill_time_gaps_preserve_original_v3
from emoral_processing._preprocessor import (
    generate_signal_matrix_v2_backup,
    save_signal_matrix_to_xarray,
)
from emoral_processing._visualizer import plot_signal_matrix_v2 as _plot_signal_matrix_v2
from quicklook_time_gaps import (
    fill_time_gaps_with_compact_outages,
    filter_multiday_inelastic_daytime_files,
    validate_unique_generated_times,
)

readers = readerFunctions()


def plot_signal_matrix_v2(*args, **kwargs):
    """Plot a signal matrix with whole-kilometre altitude tick labels.

    This QCK_MAKER-local adapter preserves the shared plotting routine while
    replacing its approximately ten evenly spaced y-ticks with 0, 1, 2, ...
    kilometre ticks over the configured display-altitude interval.

    Parameters
    ----------
    *args, **kwargs
        Arguments accepted by
        :func:`emoral_processing._visualizer.plot_signal_matrix_v2`.

    Returns
    -------
    Any
        Return value from the shared plotting routine (normally ``None``).

    Raises
    ------
    ValueError
        If the altitude input is empty or contains no finite values.
    """
    altitude = np.asarray(
        args[2] if len(args) > 2 else kwargs["altitude"], dtype=float
    ).reshape(-1)
    finite_altitude = altitude[np.isfinite(altitude)]
    if finite_altitude.size == 0:
        raise ValueError("altitude must contain at least one finite value")

    axis_min_m = float(kwargs.get("custom_ymin") or 0.0)
    axis_max_m = kwargs.get("custom_ymax")
    if axis_max_m is None:
        axis_max_m = float(np.nanmax(finite_altitude))
    else:
        axis_max_m = float(axis_max_m)

    alt_res_m = float(kwargs.get("altRes", 3.75))
    start_index = max(0, int(axis_min_m / alt_res_m))
    stop_index = min(len(altitude), int(axis_max_m / alt_res_m))
    displayed_altitude = altitude[start_index:stop_index]
    if displayed_altitude.size == 0:
        displayed_altitude = finite_altitude

    first_tick_km = int(np.ceil(axis_min_m / 1000.0))
    last_tick_km = int(np.floor(axis_max_m / 1000.0))
    tick_labels_km = np.arange(first_tick_km, last_tick_km + 1, dtype=int)
    tick_positions = np.array(
        [
            int(np.nanargmin(np.abs(displayed_altitude - tick_km * 1000.0)))
            for tick_km in tick_labels_km
        ],
        dtype=int,
    )

    original_yticks = plt.yticks

    def _whole_kilometre_yticks(*_args, **_kwargs):
        return original_yticks(
            ticks=tick_positions,
            labels=tick_labels_km,
            ha=_kwargs.get("ha", "right"),
        )

    with patch("matplotlib.pyplot.yticks", side_effect=_whole_kilometre_yticks):
        return _plot_signal_matrix_v2(*args, **kwargs)


# %% [notebook cell 4]
def grab_measurement_data(from_iFile, 
                          irow, 
                          campaign_name, 
                          selectFolder, 
                          autoDark, 
                          drk_manual, 
                          inputfile_data,
                          raw_data_root,
                          oldSystem_flag=False):
        """Resolve measurement paths and index normal raw files.

        Parameters
        ----------
        from_iFile : bool
            Read campaign and dark-path values from ``inputfile_data``.
        irow : int or None
            Configuration-row position used when ``from_iFile`` is true.
        campaign_name : str
            Campaign directory name used for manual path construction.
        selectFolder : str or None
            Explicit normal-data directory in manual mode.
        autoDark : bool
            Discover the last eligible dark directory automatically.
        drk_manual : str or None
            Dark directory used in manual mode when ``autoDark`` is false.
        inputfile_data : pandas.DataFrame
            Configuration table with at least ``campaign_name`` and ``drk_path``.
        raw_data_root : str
            Root containing campaign directories in Excel-selection mode.
        oldSystem_flag : bool, default=False
            Forward legacy-system parsing to the raw-path reader.

        Returns
        -------
        dirNrm : str
            Selected normal-measurement directory.
        dirDrk : str or None
            Selected dark-measurement directory.
        df_nrmPaths_all : pandas.DataFrame
            Datetime-indexed normal-file metadata with a ``rawFile`` column.

        Notes
        -----
        Prints selected paths and scans the filesystem. Automatic selection
        assumes at least one eligible dark directory; missing paths, columns, or
        compatible raw files may raise reader, indexing, or filesystem errors.
        """
        if from_iFile:
                print('!! Reading from input file: ')
                campaign_name = inputfile_data.iloc[irow]['campaign_name']
        # print(irow, campaign_name)
                dirDrk = inputfile_data.iloc[irow]['drk_path']
                dirNrm = str(Path(raw_data_root) / str(campaign_name))
                if dirDrk is None or str(dirDrk).lower() in {"none", "nan"}:
                        dirDrk = None
                if autoDark:
                        dark_paths = set(['\\'.join(path.split('\\')[:-1]) for path in get_file_paths(dirNrm) if 'drk' in path and 'test' not in path])
                        dark_paths = sorted(dark_paths)
                        dark_paths = [path for path in dark_paths if 'drk' in path and 'drk_' not in path]
                        dirDrk = dark_paths[-1] if len(dark_paths) > 0 else None
        # the location to store the plots

                
        else:
                print('!! Reading from manual input')

                dirNrm = selectFolder

                if autoDark:
                        dark_paths = set(['\\'.join(path.split('\\')[:-1]) for path in get_file_paths(dirNrm) if 'drk' in path and 'test' not in path])
                        dark_paths = sorted(dark_paths)
                        dark_paths = [path for path in dark_paths if 'drk' in path and 'drk_' not in path]
                        dirDrk = dark_paths[-1] if len(dark_paths) > 0 else None
                else: dirDrk = drk_manual
        print("selected campaign: ",campaign_name
                ,"\nNrm path: ",dirNrm
                ,"\nDrk path: ",dirDrk
                # ,"\nSonde path: ",sondeFilePath
                # ,"\nPlot path: ",dirPlot
                )
        # Raw files may use either PCB- or PCL-style naming.
        fileType = "nrm"
        df_nrmPaths_all = readers.get_meta_rawPaths_dates(dirNrm, fileType, oldSystem=oldSystem_flag, debug=False)
        return dirNrm, dirDrk, df_nrmPaths_all

def filter_measurement_time(manualSelection=False, 
                            start_date=None,
                            end_date=None, 
                            df_nrmPaths_all=None):
    """Select normal files within an inclusive measurement interval.

    Parameters
    ----------
    manualSelection : bool, default=False
        Use the supplied bounds instead of the full indexed interval.
    start_date, end_date : str
        Inclusive datetime bounds in a pandas-comparable format.
    df_nrmPaths_all : pandas.DataFrame
        Datetime-indexed metadata containing a ``rawFile`` column.

    Returns
    -------
    nrmDates : pandas.Index
        Selected measurement datetimes.
    nrmPaths : numpy.ndarray
        Selected raw-file paths.
    str_date, stp_date : str
        Start and end strings with colon characters removed.

    Raises
    ------
    ValueError
        If required bounds are missing or the interval contains no files.

    Notes
    -----
    Prints the chosen interval and file count. Empty or malformed metadata can
    also raise indexing, comparison, or key errors.
    """
    if manualSelection and (start_date is None or end_date is None):
        raise ValueError(
            "run.time.start/end: timestamps are required when run.time.enabled=true"
        )
    if not manualSelection:
        datetimelist = sorted(df_nrmPaths_all.index)
        start_date = str(datetimelist[0])
        end_date   = str(datetimelist[-1])
    print(f'selected date: {start_date} - {end_date}')
    df_nrmPaths = df_nrmPaths_all[(df_nrmPaths_all.index >= start_date) & (df_nrmPaths_all.index <= end_date)]
    nrmDates, nrmPaths = df_nrmPaths.index, df_nrmPaths['rawFile'].values
    print(f'selected files: {len(nrmPaths)}')
    if len(nrmPaths) == 0:
        raise ValueError('run.time: selected interval contains no normal files')
    str_date = start_date.replace(':', '')
    stp_date = end_date.replace(':', '')
    return nrmDates, nrmPaths, str_date, stp_date

def __main(channel_list, 
           dirDrk, 
           nrmPaths, 
           maxAltitude,
           system_settings,
           system_settings_sheet,
           range_bin_resolution_m,
           processing_dayHour,
           output_dir,
           get_raw=False,
           rangeCorrectedTag=False,
           errors_flag=False,
           preproc_atm_bkg=False,
           convert_MHz_flag=False,
           correctdT_flag=False,
           normalizeTag=False,
           dT=None,
           smoothVertical=False,
           smoothMethod=None,
           preprocessFlag=False,
           fft_filter_flag=False,
           debug_flag=False,
           campaign_name=None):
    """Build and combine signal datasets for the selected channels.

    Parameters
    ----------
    channel_list : sequence of int
        Channel IDs to process in output order.
    dirDrk : str or None
        Dark-measurement directory.
    nrmPaths : sequence of str
        Normal raw-file paths; normalized to a Python list before use.
    maxAltitude : float
        Maximum processing altitude in metres.
    system_settings : str
        Excel workbook containing the selected channel-configuration sheet.
    system_settings_sheet : str
        Worksheet containing ``first_bin`` and ``channel_str`` columns.
    range_bin_resolution_m : float
        Native vertical range-bin resolution in metres.
    processing_dayHour : sequence of float
        Decimal-hour interval forwarded to the signal generator.
    output_dir : str
        Configured output directory passed to dataset packaging.
    get_raw : bool
        Request reader-native raw signal without preprocessing.
    rangeCorrectedTag, errors_flag, preproc_atm_bkg : bool
        Enable range-corrected output, uncertainty calculation, and atmospheric
        background correction, respectively.
    convert_MHz_flag, correctdT_flag, normalizeTag : bool
        Forward unit conversion, acquisition-time correction, and normalization.
    dT : float or None
        Acquisition time in seconds when required by the processor.
    smoothVertical : bool
        Apply the selected vertical smoothing method.
    smoothMethod : str or None
        Smoothing method forwarded to the signal generator.
    preprocessFlag, fft_filter_flag, debug_flag : bool
        Enable preprocessing, FFT filtering, and diagnostic output.
    campaign_name : str or None
        Campaign label stored in generated dataset metadata.

    Returns
    -------
    xarray.Dataset
        Channel-concatenated signal dataset. ``range_corrected_signal`` is present
        only when ``rangeCorrectedTag`` is true.

    Notes
    -----
    Reads the system workbook and raw/dark files and prints progress. The helper requests no NetCDF writes
    (``saveFile=False``). Invalid channel rows, unreadable files, incompatible
    metadata, or an empty channel list may raise errors.
    """
    maxBin = int(maxAltitude / range_bin_resolution_m)
    # The legacy generator distinguishes explicit file collections using isinstance(..., list).
    # Normalize pandas/NumPy path arrays before forwarding them.
    nrmPaths = list(nrmPaths)
    first_bin_file = pd.read_excel(system_settings, sheet_name=system_settings_sheet)

    allChannel_dataset = None
    for ch_id in channel_list:
        ch_firstBin = first_bin_file['first_bin'][ch_id]
        ch_str = first_bin_file["channel_str"][ch_id]
        # Note: altitude_update is in meters, above the lidar (ground)

        if rangeCorrectedTag:
            print('Processsing channel ', ch_id, 'with first bin: ', ch_firstBin, 'and channel name: ', ch_str)
            signal_matrix, altitude_update, date_matrix, acquisition_time_matrix, dateTime_matrix, ch_name, _station_height = generate_signal_matrix_v2_backup(
                dirDrk, nrmPaths, ch_idx=ch_id, ch_name=ch_str, firstBin=ch_firstBin, system_file=first_bin_file,
                binLimit=maxBin, dayHour=processing_dayHour, stat_error=errors_flag, atm_bkg_correction=preproc_atm_bkg,
                convert_MHz=convert_MHz_flag, correctDt=correctdT_flag, rangeCorrected=rangeCorrectedTag,
                normalize=normalizeTag, acquisition_time=dT, smoothSig=smoothVertical, smoothMethod=smoothMethod,
                preprocessFlag=preprocessFlag, fft_filter=fft_filter_flag, debug=debug_flag
            )
            validate_unique_generated_times(
                dateTime_matrix,
                channel_id=ch_id,
                signal_kind="range-corrected",
            )
            print('Saving matrix to xarray')
            dataset_rcs = save_signal_matrix_to_xarray(
                signal_matrix, altitude_update, date_matrix, acquisition_time_matrix, dateTime_matrix, ch_name, ch_id,
                saveFile=False, campaign_name=campaign_name, file_path=output_dir, smoothSig=False, smoothMethod=None,
                rangeCorrectedTag=True, normalizeTag=False
            )
            dataset_rcs = dataset_rcs.rename({'lidar_signal': 'range_corrected_signal'})

        print('Processsing channel ', ch_id, 'with first bin: ', ch_firstBin, 'and channel name: ', ch_str)
        signal_matrix, altitude_update, date_matrix, acquisition_time_matrix, dateTime_matrix, ch_name, _station_height = generate_signal_matrix_v2_backup(
            dirDrk, nrmPaths, ch_idx=ch_id, ch_name=ch_str, firstBin=ch_firstBin, system_file=first_bin_file,
            binLimit=maxBin, dayHour=processing_dayHour, stat_error=errors_flag, atm_bkg_correction=preproc_atm_bkg,
            get_raw=get_raw, convert_MHz=convert_MHz_flag, correctDt=correctdT_flag, rangeCorrected=False,
            normalize=normalizeTag, acquisition_time=dT, smoothSig=smoothVertical, smoothMethod=smoothMethod,
            preprocessFlag=preprocessFlag, fft_filter=fft_filter_flag, debug=debug_flag
        )
        validate_unique_generated_times(
            dateTime_matrix,
            channel_id=ch_id,
            signal_kind="non-range-corrected",
        )
        print('Saving matrix to xarray')
        dataset_nonrcs = save_signal_matrix_to_xarray(
            signal_matrix, altitude_update, date_matrix, acquisition_time_matrix, dateTime_matrix, ch_name, ch_id,
            saveFile=False, campaign_name=campaign_name, file_path=output_dir, smoothSig=False, smoothMethod=None,
            rangeCorrectedTag=False, normalizeTag=False
        )

        if rangeCorrectedTag:
            combined_dataset = xr.merge([dataset_rcs, dataset_nonrcs])
            combined_dataset = combined_dataset.expand_dims({'channel': [ch_id]})
            combined_dataset = combined_dataset.assign_coords(channel_str=("channel", [ch_name]))
            combined_dataset.attrs.pop('channel_name', None)
            combined_dataset.attrs.pop('channel_id', None)
            del dataset_rcs, dataset_nonrcs
        else:
            combined_dataset = dataset_nonrcs.expand_dims({'channel': [ch_id]})
            combined_dataset = combined_dataset.assign_coords(channel_str=("channel", [ch_name]))
            combined_dataset.attrs.pop('channel_name', None)
            combined_dataset.attrs.pop('channel_id', None)
            del dataset_nonrcs

        if allChannel_dataset is None:
            allChannel_dataset = combined_dataset
        else:
            allChannel_dataset = xr.concat([allChannel_dataset, combined_dataset], dim='channel')

    del combined_dataset
    return allChannel_dataset

def __main_plotter(allChannel_dataset, custom_vrange=False, custom_vmin=None, custom_vmax=None, vmin_zero=False, search_vrange=[450, 1000]):
    """Plot one range-corrected time-altitude quicklook per channel.

    Parameters
    ----------
    allChannel_dataset : xarray.Dataset
        Dataset containing ``range_corrected_signal``, ``altitude``, ``date``,
        ``channel``, and ``channel_str``.
    custom_vrange : bool, default=False
        Use supplied color limits instead of estimating them.
    custom_vmin, custom_vmax : float or None
        Color limits in the signal's native units.
    vmin_zero : bool, default=False
        Force the automatically estimated lower limit to zero.
    search_vrange : sequence of float, default=(450, 1000)
        Altitude interval in metres used to estimate automatic limits.

    Returns
    -------
    None
        Figures are displayed and may be saved by the plotting helper.

    Notes
    -----
    Uses global plotting settings including ``figSizeParams``, ``normalize``,
    ``custom_ymin``, ``custom_ymax``, ``cmap_style``, ``ptitle``, ``psave``,
    ``outDir``, and ``scalebin``. Missing variables or dataset fields can raise
    errors; automatic-limit failures fall back to fixed limits.
    """
    # Derived/runtime values
    for ch_idx in allChannel_dataset.channel.values:
        signal_variable = (
            "range_corrected_signal"
            if "range_corrected_signal" in allChannel_dataset
            else "lidar_signal"
        )
        signal_matrix = allChannel_dataset[signal_variable].sel(channel=ch_idx)
        dtimes           = signal_matrix.time.values
        if "T" in str(dtimes[0]):
            dateTime_matrix = [str(dtime).replace('T', ' ') [:-10] for dtime in dtimes]
        else:
            dateTime_matrix = [str(dtime) for dtime in dtimes]
        altitude        = allChannel_dataset['altitude'].values
        date_matrix     = allChannel_dataset.date
        xTicksParams = figSizeParams[0] * x_tick_multiplier
        ch_name = allChannel_dataset['channel_str'].sel(channel=ch_idx).item()

        plt.figure(figsize=autoscale_profile_figure_size_in)
        signal_matrix.sel(altitude=slice(search_vrange[0], search_vrange[1])).mean(dim='time').plot()
        plt.ticklabel_format(axis='y', style='scientific', scilimits=(0, 0))
        if autoscale_profile_log_y:
            plt.yscale("log")
        if custom_vrange is False:
            try: 
                vmax_val = np.nanmax(signal_matrix.sel(altitude=slice(search_vrange[0], search_vrange[1])).mean(dim='time').values)
                vmin_val = np.nanmin(abs(signal_matrix.sel(altitude=slice(search_vrange[0], search_vrange[1])).mean(dim='time').values))
                custom_vmin = vmin_val
                custom_vmax = vmax_val * auto_scale_multiplier
            except Exception as e:
                print(f"Error calculating vmin and vmax: {e}")
                custom_vmin, custom_vmax = fallback_color_min, fallback_color_max
            if vmin_zero:
                custom_vmin = 0
        plot_signal_matrix_v2(signal_matrix, dateTime_matrix, altitude, ch_name, date_matrix, logScale=logScale, normalize=normalize, 
                        custom_vmin=custom_vmin, custom_vmax=custom_vmax, custom_ymax=custom_ymax, custom_ymin=custom_ymin, cmap_style=cmap_style,
                        ptitle=ptitle, psave=psave, outDir=outDir, scalebin=scalebin, figSize=figSizeParams, Xticks=xTicksParams)

        # plot_signal_matrix_v3(signal_matrix_L, dateTime_matrix, altitude, ch_name, date_matrix, logScale=logScale, closest_point=closest_point_emo, custom_vmin=custom_vmin, custom_vmax=custom_vmax, custom_ymax=custom_ymax, ptitle=ptitle, psave=psave, outDir=outDir, scalebin=scalebin)


def plot_channel_ratios(all_channel_dataset, ratio_config):
    """Plot configured wavelength ratios from selected EMORAL channels.

    Parameters
    ----------
    all_channel_dataset : xarray.Dataset
        Processed dataset containing the selected channel dimension and either
        ``range_corrected_signal`` or ``lidar_signal``.
    ratio_config : mapping
        Validated mode arrays under ``ratio_470_387_modes`` and
        ``ratio_408_387_modes``. Supported modes are ``photon_counting`` and
        ``analog``.

    Returns
    -------
    None
        Ratio figures are displayed and saved according to the main plot
        settings.

    Raises
    ------
    ValueError
        If a required channel is absent or a ratio contains no finite values.

    Notes
    -----
    Ratios are dimensionless. Zero denominator values are masked, ``vmin`` is
    fixed at zero, and the 98th finite percentile inside the configured
    altitude search interval sets ``vmax``.
    """
    definitions = {
        "ratio_470_387_modes": {
            "label": "470-to-387 nm",
            "photon_counting": (16, 10),
            "analog": (15, 9),
        },
        "ratio_408_387_modes": {
            "label": "408-to-387 nm",
            "photon_counting": (12, 10),
            "analog": (11, 9),
        },
    }
    signal_variable = (
        "range_corrected_signal"
        if "range_corrected_signal" in all_channel_dataset
        else "lidar_signal"
    )
    available_channels = set(int(value) for value in all_channel_dataset.channel.values)
    altitude = all_channel_dataset["altitude"].values
    date_matrix = all_channel_dataset.date
    x_ticks = figSizeParams[0] * x_tick_multiplier

    for config_key, definition in definitions.items():
        for mode in ratio_config[config_key]:
            numerator_id, denominator_id = definition[mode]
            missing = sorted(
                {numerator_id, denominator_id} - available_channels
            )
            if missing:
                raise ValueError(
                    f"ratio_plots.{config_key}: required channel IDs are absent; "
                    f"problematic value={missing!r}"
                )
            numerator = all_channel_dataset[signal_variable].sel(
                channel=numerator_id
            )
            denominator = all_channel_dataset[signal_variable].sel(
                channel=denominator_id
            )
            ratio_matrix = numerator / denominator.where(denominator != 0)
            ratio_matrix = ratio_matrix.where(np.isfinite(ratio_matrix))
            search_min_m, search_max_m = ratio_config[
                "vmax_search_altitude_m"
            ]
            search_values = np.asarray(
                ratio_matrix.sel(
                    altitude=slice(search_min_m, search_max_m)
                ).values
            )
            finite_search_values = search_values[np.isfinite(search_values)]
            if finite_search_values.size == 0:
                raise ValueError(
                    f"ratio_plots.vmax_search_altitude_m: ratio has no finite "
                    f"values in the configured interval; "
                    f"problematic value={{'mode': {mode!r}, "
                    f"'channels': [{numerator_id}, {denominator_id}], "
                    f"'altitude_m': [{search_min_m}, {search_max_m}]}}"
                )
            color_min = 0.0
            color_max = float(
                np.nanpercentile(finite_search_values, 98.0)
            )
            if color_max <= color_min:
                raise ValueError(
                    f"ratio_plots.vmax_search_altitude_m: automatic vmax must "
                    f"be greater than 0; problematic value={color_max!r}"
                )

            dtimes = ratio_matrix.time.values
            if "T" in str(dtimes[0]):
                date_time_matrix = [
                    str(dtime).replace("T", " ")[:-10] for dtime in dtimes
                ]
            else:
                date_time_matrix = [str(dtime) for dtime in dtimes]
            mode_label = mode.replace("_", " ")
            channel_label = (
                f"{mode_label}; ch {numerator_id} divided by ch {denominator_id}"
            )
            print(
                f"Plotting ratio {definition['label']} ({mode_label}) from "
                f"channels {numerator_id}/{denominator_id}"
            )
            plot_signal_matrix_v2(
                ratio_matrix,
                date_time_matrix,
                altitude,
                channel_label,
                date_matrix,
                logScale=False,
                normalize=False,
                custom_vmin=float(color_min),
                custom_vmax=float(color_max),
                custom_ymax=custom_ymax,
                custom_ymin=custom_ymin,
                cmap_style=cmap_style,
                ptitle=f"Signal Ratio {definition['label']}",
                psave=psave,
                outDir=outDir,
                scalebin=scalebin,
                figSize=figSizeParams,
                Xticks=x_ticks,
            )


# %% [notebook cell 6]
# Load the validated runtime configuration supplied by quicklook_runtime.py.
import argparse
from pathlib import Path
import sys

code_dir = Path(__file__).resolve().parent
if str(code_dir) not in sys.path:
    sys.path.insert(0, str(code_dir))

from quicklook_config import load_config

argument_parser = argparse.ArgumentParser(description="Run the EMORAL quicklook engine.")
argument_parser.add_argument("runtime_config", type=Path)
argument_parser.add_argument(
    "--workflow",
    choices=("main", "ratios"),
    default="main",
    help="Generate standard channel quicklooks or ratio quicklooks only.",
)
arguments = argument_parser.parse_args()
configuration = load_config(arguments.runtime_config.resolve())
globals().update(configuration.legacy_variables())
configuration.print_summary()


# %% [notebook cell 8]
if from_iFile:
    inputfile_data = pd.read_excel(inputfile_path, sheet_name=0)
    if irow >= len(inputfile_data):
        raise ValueError(
            f"run.dataset.excel_row: row does not exist; "
            f"problematic value={irow!r}, available rows=0..{len(inputfile_data) - 1}"
        )
else:
    inputfile_data = pd.DataFrame(columns=["campaign_name", "drk_path"])


# %% [notebook cell 10]
dirNrm, dirDrk, df_nrmPaths_all = grab_measurement_data(from_iFile, irow, campaign_name, selectFolder, autoDark, drk_manual, inputfile_data, raw_data_root, oldSystem_flag=oldSystem_flag)


# %% [notebook cell 12]
nrmDates, nrmPaths, str_date, stp_date = filter_measurement_time(manualSelection=setTimeSelection, 
                                                                 start_date=set_start_date, 
                                                                 end_date=set_end_date,
                                                                 df_nrmPaths_all=df_nrmPaths_all)
channel_table = pd.read_excel(system_settings, sheet_name=system_settings_sheet)
channel_names = {
    int(index): str(value)
    for index, value in channel_table["channel_str"].items()
    if pd.notna(value)
}
nrmDates, nrmPaths, compact_daytime_active = (
    filter_multiday_inelastic_daytime_files(
        nrmDates,
        nrmPaths,
        channel_list,
        channel_names,
        enabled=exclude_daytime_multiday_inelastic,
        daytime_folder=daytime_folder_name,
    )
)
# update set_start_date and set_end_date based format to dd/mm/yyyy hh:mm:ss for some dataset this is needed to avoid error in the ploting function
if setTimeSelection:
    print(f"Updated start date: {set_start_date}, Updated end date: {set_end_date}")
    try: 
        set_start_date = datetime.strptime(set_start_date, '%Y-%m-%d %H:%M:%S').strftime('%d/%m/%Y %H:%M:%S')
        set_end_date = datetime.strptime(set_end_date, '%Y-%m-%d %H:%M:%S').strftime('%d/%m/%Y %H:%M:%S')
    except Exception as e:
        print(f"Error in date format conversion: {e}")
        set_start_date = datetime.strptime(set_start_date, '%d/%m/%Y %H:%M:%S').strftime('%d/%m/%Y %H:%M:%S')
        set_end_date = datetime.strptime(set_end_date, '%d/%m/%Y %H:%M:%S').strftime('%d/%m/%Y %H:%M:%S')
    print(f"Updated start date: {set_start_date}, Updated end date: {set_end_date}")


# %% [notebook cell 14]
ptitle = (
    "Raw-Signal"
    if get_raw_flag
    else (
        "Range-Corrected-Signal_fft_filtered"
        if fft_filter_flag
        else f"Range-Corrected-Signal - {maxAltitude:g}m"
    )
)


# %% [notebook cell 15]
# Read/process each selected channel and combine the results in memory.
allChannel_dataset = __main(channel_list, 
                            dirDrk, 
                            nrmPaths, 
                            maxAltitude, 
                            system_settings,
                            system_settings_sheet,
                            range_bin_resolution_m,
                            dayHour,
                            str(Path(quicklook_output_root) / campaign_name),
                            get_raw=get_raw_flag,
                            rangeCorrectedTag=rangeCorrectedTag, 
                            errors_flag=errors_flag, 
                            preproc_atm_bkg=preproc_atm_bkg, 
                            convert_MHz_flag=convert_MHz_flag, 
                            correctdT_flag=correctdT_flag, 
                            normalizeTag=normalizeTag, 
                            dT=dT, 
                            smoothVertical=smoothVertical, 
                            smoothMethod=smoothMethod, 
                            preprocessFlag=preprocessFlag, 
                            fft_filter_flag=fft_filter_flag, 
                            debug_flag=debug_flag, 
                            campaign_name=campaign_name)
# Optionally repair the time grid while preserving original observations.
if recheck_time_gaps:
    if compact_daytime_active:
        allChannel_dataset = fill_time_gaps_with_compact_outages(
            allChannel_dataset,
            placeholder_columns=compact_daytime_gap_columns,
        )
    else:
        allChannel_dataset = fill_time_gaps_preserve_original_v3(allChannel_dataset)


# %% [notebook cell 16]
if setTimeSelection:
    allChannel_dataset = allChannel_dataset.sel(time=slice(set_start_date, set_end_date))


# %% [notebook cell 17]
# The loader guarantees plotting altitude does not exceed processed altitude.
outDir = str(Path(quicklook_output_root) / campaign_name)
if psave:
    Path(outDir).mkdir(parents=True, exist_ok=True)
if arguments.workflow == "main":
    __main_plotter(
        allChannel_dataset,
        custom_vrange   = custom_vrange,
        custom_vmin     = custom_vmin,
        custom_vmax     = custom_vmax,
        vmin_zero       = vmin_zero,
        search_vrange   = search_vrange,
    )
else:
    plot_channel_ratios(allChannel_dataset, ratio_plot_cfg)


# %% [notebook cell 20]
if fluorescence_cfg["enabled"]:
    fluo_channel_id = fluorescence_cfg["channel_id"]
    time_range = slice(fluorescence_cfg["start"], fluorescence_cfg["end"])
    if fluo_channel_id not in allChannel_dataset.channel.values:
        raise ValueError(f"Fluorescence channel ID {fluo_channel_id} not found in the dataset. Available channels: {allChannel_dataset.channel.values}")
    fluo_dataset = allChannel_dataset.sel(channel=[fluo_channel_id], time=time_range)
    fluo_dataset = fluo_dataset.rolling(
        altitude=fluorescence_cfg["altitude_window_bins"],
        center=True,
        min_periods=fluorescence_cfg["altitude_min_periods"],
    ).mean().rolling(
        time=fluorescence_cfg["time_window_samples"],
        center=True,
        min_periods=fluorescence_cfg["time_min_periods"],
    ).mean()


# %% [notebook cell 21]
if fluorescence_cfg["enabled"]:
    # -----------------------------
    # 1. Select and smooth dataset
    # -----------------------------
    fluo_dataset['altitude'] = fluo_dataset['altitude'] * 1e-3  # convert to altitude above ground level if needed
    sig_470_an = fluo_dataset["range_corrected_signal"]

    # -----------------------------
    # 2. Define thresholds
    # -----------------------------
    thr_weak = fluorescence_cfg["weak_threshold"]
    thr_strong = fluorescence_cfg["strong_threshold"]

    # Classes:
    # NaN = below threshold / no feature
    # 1   = weak feature
    # 2   = strong feature
    mask_classes = xr.full_like(sig_470_an, np.nan, dtype=float)

    mask_classes = xr.where(
        (sig_470_an > thr_weak) & (sig_470_an <= thr_strong),
        1,
        mask_classes
    )

    mask_classes = xr.where(
        sig_470_an > thr_strong,
        2,
        mask_classes
    )

    # Example: remove isolated detections
    valid = ~np.isnan(mask_classes)

    support_alt = valid.rolling(altitude=fluorescence_cfg["support_altitude_bins"], center=True, min_periods=1).sum() >= fluorescence_cfg["support_altitude_min_count"]
    support_time = valid.rolling(time=fluorescence_cfg["support_time_samples"], center=True, min_periods=1).sum() >= fluorescence_cfg["support_time_min_count"]

    mask_classes_clean = mask_classes.where(support_alt & support_time)


    # -----------------------------
    # 3. Plot with discrete colors
    # -----------------------------
    from matplotlib import colors as mcolors
    cmap = mcolors.ListedColormap(
        [fluorescence_cfg["weak_color"], fluorescence_cfg["strong_color"]]
    )
    cmap.set_bad((1, 1, 1, 0))  # transparent NaN

    norm = mcolors.BoundaryNorm([0.5, 1.5, 2.5], cmap.N)

    fig, ax = plt.subplots(figsize=fluorescence_cfg["plot_figure_size_in"])

    im = mask_classes_clean.plot(
        ax=ax,
        cmap=cmap,
        norm=norm,
        add_colorbar=False
    )

    cbar = fig.colorbar(im, ax=ax, ticks=[1, 2], pad=0.02)
    cbar.ax.set_yticklabels(["F1", "F2"])

    ax.set_title("Fluorescence channel - Feature Masks")
    ax.set_xlabel("Time")


    ax.set_ylabel("Altitude (km a.g.l.)")

    dateTime_matrix = [str(dtime).split(' ')[1] for dtime in fluo_dataset.time.values]
    date_matrix     = fluo_dataset.date
    dateTime_matrix = pd.to_datetime(dateTime_matrix,  dayfirst=True)
    dateTime_only_matrix = [dt.strftime('%H:%M') for dt in dateTime_matrix]
    dateDate_only_matrix = [dt.strftime('%Y-%m-%dT%H:%M:%S') for dt in dateTime_matrix]

    step_size_x = max(
        1, int(len(dateTime_matrix) / fluorescence_cfg["plot_time_tick_count"])
    )
    tick_positions_x = np.arange(0, len(dateTime_matrix), step_size_x)
    tick_labels_x = np.array(dateDate_only_matrix)[tick_positions_x]
    tick_labels_x = [label.replace('T', '\n') for label in tick_labels_x]
    tick_labels_x = [label.replace('-', '/') for label in tick_labels_x]

    plt.xticks(ticks=tick_positions_x, labels=tick_labels_x, rotation=90, ha='center')   



    plt.tight_layout()
    plt.show()


# %% [notebook cell 23]
if fft_diagnostic_cfg["enabled"]:
    from tool_aux.fft_filtering_V2_1 import (
        filter_profile_fft as filter_profile_fft_V2_1,
    )
    required_names = {"ds", "ch", "ch_name", "itime"}
    missing_names = sorted(required_names - globals().keys())
    if missing_names:
        raise RuntimeError(
            "optional.fft_diagnostic.enabled: missing runtime variables "
            f"{missing_names!r}; problematic value=True"
        )


# %% [notebook cell 24]
if fft_diagnostic_cfg["enabled"]:
    channel_id  = 4
    ch_name    = allChannel_dataset['channel_str'].sel(channel=channel_id).item()
    ds = allChannel_dataset.sel(channel=channel_id)
    if '_an' in ch_name:
        print(f"{channel_id}:  {ch_name} -> This is an analog channel.")
        plt.figure(figsize=fft_diagnostic_cfg["plot_figure_size_in"])
        ds.range_corrected_signal.sel(altitude=slice(500,4000)).mean(dim='time').plot(label='Original')
        for i, itime in enumerate(ds.time):
            profile = ds.range_corrected_signal.sel(time=itime)
            filtered_profile = filter_profile_fft_V2_1(
                profile,
                auto_detect_filters=fft_diagnostic_cfg["auto_detect_filters"],
                use_forced_filters=fft_diagnostic_cfg["use_forced_filters"],
                forced_filters=[tuple(item) for item in fft_diagnostic_cfg["forced_filters"]],
                apply_smoothing=fft_diagnostic_cfg["apply_smoothing"],
                smoothing_window_bins=fft_diagnostic_cfg["smoothing_window_bins"],
                smooth_full_profile=fft_diagnostic_cfg["smooth_full_profile"],
                filter_range_m=tuple(fft_diagnostic_cfg["filter_range_m"]),
            )
            ds['range_corrected_signal'].loc[dict(time=itime)] = filtered_profile
            del profile, filtered_profile
        ds.range_corrected_signal.sel(altitude=slice(500,4000)).mean(dim='time').plot(label='After FFT Filtering')
        plt.show()
        plt.close()


# %% [notebook cell 25]
if fft_diagnostic_cfg["enabled"]:
    profile = ds["Background_Profile"].sel(channels=ch, time_bck=itime)
    filtered_profile = filter_profile_fft_V2_1(
        profile,
        auto_detect_filters=fft_diagnostic_cfg["auto_detect_filters"],
        use_forced_filters=fft_diagnostic_cfg["use_forced_filters"],
        forced_filters=[tuple(item) for item in fft_diagnostic_cfg["forced_filters"]],
        apply_smoothing=fft_diagnostic_cfg["apply_smoothing"],
        smoothing_window_bins=fft_diagnostic_cfg["smoothing_window_bins"],
        smooth_full_profile=fft_diagnostic_cfg["smooth_full_profile"],
    )


# %% [notebook cell 27]
if qck_vdr:
    from emoral_processing._processor import (
        cal_vdr_prime,
        cal_vdr_raymetric_vers_0,
    )


# %% [notebook cell 28]
if qck_vdr:
    cal_file_flag = vdr_cfg["calibration_source"]
    cal_sheet_name = vdr_cfg["calibration_sheet"]
    cal_file_flag_exist = False
    cal_file = None
    selection_mode = vdr_cfg["calibration_selection"]
    cpg_name = campaign_name
    dir_processed = str(Path(vdr_processed_root) / cpg_name)
    file_path = vdr_calibration_workbook
    if vdr_cfg["save_plots"]:
        Path(dir_processed).mkdir(parents=True, exist_ok=True)
        Path(outDir).mkdir(parents=True, exist_ok=True)


# %% [notebook cell 29]
if qck_vdr:
    # get calibration depol cal values
    if cal_file_flag == 'scc': 
        F_355_pth = vdr_cfg["scc_primary_355_file"]
        F_532_pth = vdr_cfg["scc_primary_532_file"]
        F_355_data = xr.open_dataset(F_355_pth)
        F_532_data = xr.open_dataset(F_532_pth)
        F_355_avg = F_355_data.polarization_gain_factor.mean(dim='time').values
        F_532_avg = F_532_data.polarization_gain_factor.mean(dim='time').values
    
        F_355_pth = vdr_cfg["scc_new_355_file"]
        F_532_pth = vdr_cfg["scc_new_532_file"]
        F_355_data1 = xr.open_dataset(F_355_pth)
        F_532_data1 = xr.open_dataset(F_532_pth)
    
        F_355_pth = vdr_cfg["scc_reference_355_file"]
        F_532_pth = vdr_cfg["scc_reference_532_file"]
        F_355_data2 = xr.open_dataset(F_355_pth)
        F_532_data2 = xr.open_dataset(F_532_pth)
    
        plt.figure(figsize=vdr_cfg["diagnostic_figure_size_in"])
        F_355_data.polarization_gain_factor.plot(label='355 nm')
        F_355_data1.polarization_gain_factor.plot(label='355 nm (new)', linestyle='--')
        plt.tight_layout()
        plt.show()
        plt.figure(figsize=vdr_cfg["diagnostic_figure_size_in"])
        F_355_data2.polarization_gain_factor.plot(label='355 nm (elic)', linestyle=':')
        plt.tight_layout()
        plt.show()
        plt.figure(figsize=vdr_cfg["diagnostic_figure_size_in"])
        F_532_data.polarization_gain_factor.plot(label='532 nm')
        F_532_data1.polarization_gain_factor.plot(label='532 nm (new)', linestyle='--')
        plt.tight_layout()
        plt.show()
        plt.figure(figsize=vdr_cfg["diagnostic_figure_size_in"])
        F_532_data2.polarization_gain_factor.plot(label='532 nm (elic)', linestyle=':')
        plt.tight_layout()
        plt.show()
    
    if cal_file_flag == 'emerald':
        file_path = vdr_calibration_workbook
        try: 
            cal_file = pd.read_excel(file_path, sheet_name=cal_sheet_name)
            cal_file = cal_file[cal_file['cpg_name'] == cpg_name]
            cal_file = cal_file.sort_values(by='Time')
            print(f"Calibration file read successfully. for {cpg_name}")
            if selection_mode == 'mean':
                F_355_avg = cal_file['val_355'].mean()
                F_532_avg = cal_file['val_532'].mean()
            else:
                F_355_avg = cal_file['val_355'].iloc[selection_mode]
                F_532_avg = cal_file['val_532'].iloc[selection_mode]
        
            if pd.isna(F_355_avg) or pd.isna(F_532_avg):
                cal_file = None
                raise ValueError("Calibration factors could not be read from the file.")
            plt.figure(figsize=vdr_cfg["diagnostic_figure_size_in"])
            if len(cal_file['val_355']) > 1:
                fig, axs = plt.subplots(2, 1, figsize=vdr_cfg["diagnostic_figure_size_in"], sharex=True)
                axs[0].plot(cal_file['Time'], cal_file['val_355'], '-o', label='355 nm', color='blue')
                axs[1].plot(cal_file['Time'], cal_file['val_532'], '-o', label='532 nm', color='green')
                axs[1].tick_params(axis='x', rotation=45)
                axs[0].legend(loc='upper right')
                axs[1].legend(loc='upper right')
                fig.suptitle(f"Depolarization Calibration Factors for {cpg_name}")
                plt.tight_layout()
                plt.savefig(rf"{dir_processed}\emerald_Depolarization Calibration Values_{cpg_name}.png", dpi=300, bbox_inches='tight')

            print(f"Average Depolarization Calibration Factors - 355 nm: {type(F_355_avg)}, 532 nm: {type(F_532_avg)}")
            cal_file_flag_exist = True
        except Exception as e:
            print(f"Error reading calibration file: {e}")
            cal_file = None
    
    # get sheet names from excel file (uses pandas.ExcelFile; pandas is already imported in the notebook)
    if cal_file_flag == "emerald" and cal_file is None:
        try:
            xls = pd.ExcelFile(file_path)
            print("Sheet names:", xls.sheet_names)
        except Exception as e:
            print(f"Error reading Excel file '{file_path}': {e}")

    #  choose the closest campaign sheet name
    sel_cpg_name = vdr_cfg["fallback_campaign_sheet"]
    # alternative if using emerald calibration files and no calibration file is found
    if cal_file_flag == "emerald" and cal_file is None:
        cal_file = pd.read_excel(file_path, sheet_name=sel_cpg_name) # the closest to current campaign
        F_355_avg = cal_file['val_355'].mean()
        F_532_avg = cal_file['val_532'].mean()
        if pd.isna(F_355_avg) or pd.isna(F_532_avg):
            cal_file = None
            raise ValueError("Calibration factors could not be read from the file.")
        print(f"Using default calibration factors from {sel_cpg_name} - 355 nm: {F_355_avg}, 532 nm: {F_532_avg}")
    print(f"Depol. Calibration values source: {cal_file_flag}")
    print(f"Calibration Factors - 355 nm: {F_355_avg}, 532 nm: {F_532_avg}")


# %% [notebook cell 30]
if qck_vdr:
    # Dimensionless neutral-density-filter values; source documented in TOML.
    ND_filter_355 = vdr_cfg["nd_filter_355"]
    ND_filter_532 = vdr_cfg["nd_filter_532"]


# %% [notebook cell 31]
if qck_vdr:
    rcs_inputs = vdr_cfg["use_range_corrected_input"]
    rFIt_flag = vdr_cfg["apply_ray_fit_coefficient"]

    varName = "range_corrected_signal" if rcs_inputs else "lidar_signal"

    if cal_file_flag_exist:
        # sel_355s_idx = cal_file['355_s_idx'].iloc[0]
        # sel_355p_idx = cal_file['355_p_idx'].iloc[0]
        sel_355s_idx = cal_file['355_p_idx'].iloc[0]
        sel_355p_idx = cal_file['355_s_idx'].iloc[0]
        sel_532s_idx = cal_file['532_s_idx'].iloc[0]
        sel_532p_idx = cal_file['532_p_idx'].iloc[0]

        ch_id_355_s, ch_id_355_p = sel_355s_idx, sel_355p_idx
        # ch_id_355_s, ch_id_355_p = 1, 3
        ch_id_532_s, ch_id_532_p = sel_532s_idx, sel_532p_idx
        ch = [ch_id_355_s, ch_id_355_p, ch_id_532_p, ch_id_532_s]
    else:
        ch_id_355_s = vdr_cfg["channel_355_s"]
        ch_id_355_p = vdr_cfg["channel_355_p"]
        ch_id_532_s = vdr_cfg["channel_532_s"]
        ch_id_532_p = vdr_cfg["channel_532_p"]
        ch = [ch_id_355_s, ch_id_355_p, ch_id_532_p, ch_id_532_s]

    sig = allChannel_dataset[varName].sel(channel=ch)

    if rFIt_flag:
        coef = allChannel_dataset["ray_fit_coefficient"].sel(channel=ch)
        sig = sig * coef

    sig = sig.rolling(altitude=vdr_cfg["smoothing_window_bins"], center=True).mean()

    rcs_355_s, rcs_355_p, rcs_532_p, rcs_532_s = (sig.sel(channel=c) for c in ch)

    # checking if P and S signals are swapped
    # S is expected to be lower than P, but higher on certain conditions (i.e. high depol, clouds)
    fig, axs = plt.subplots(1, 2, figsize=vdr_cfg["diagnostic_figure_size_in"])
    ax = axs[0]
    ax.plot( rcs_355_p.altitude, rcs_355_p.mean(dim='time'),label=f'(ID:{ch_id_355_p}) 355 nm - P')
    ax.plot( rcs_355_s.altitude, rcs_355_s.mean(dim='time'),label=f'(ID:{ch_id_355_s}) 355 nm - S')
    ax.plot( rcs_355_s.altitude, rcs_355_s.mean(dim='time') * (F_355_avg), '--', label='355 nm - S * Factor')
    ax.plot( rcs_355_s.altitude, rcs_355_s.mean(dim='time') * (F_355_avg/ND_filter_355), '--', label='355 nm - S * (Factor * NDF355)')
    ax.set_ylabel('Lidar Signals (MHz)')
    ax = axs[1]
    ax.plot( rcs_532_p.altitude, rcs_532_p.mean(dim='time'), label=f'(ID:{ch_id_532_p}) 532 nm - P')
    ax.plot( rcs_532_s.altitude, rcs_532_s.mean(dim='time'), label=f'(ID:{ch_id_532_s}) 532 nm - S')
    ax.plot( rcs_532_s.altitude, rcs_532_s.mean(dim='time') * (F_532_avg), '--', label='532 nm - S * Factor')
    ax.plot( rcs_532_s.altitude, rcs_532_s.mean(dim='time') * (F_532_avg/ND_filter_532), '--', label='532 nm - S * (Factor * NDF532)')
    fig.suptitle(f'Checking P and S signals {rcs_355_p.time.values[0]} to {rcs_355_p.time.values[-1]}')
    for ax in axs:
        ax.legend()
        ax.set_ylim(vdr_cfg["diagnostic_signal_min"])
        ax.set_xlim(0, vdr_cfg["diagnostic_altitude_max_m"])
        # ax.set_yscale('log')
        ax.set_xlabel('Altitude (m)')
    fig.tight_layout()
    plt.show()
    plt.close()


# %% [notebook cell 32]
if qck_vdr:
    vdr_355_prime = cal_vdr_prime(rcs_355_p, rcs_355_s)
    vdr_532_prime = cal_vdr_prime(rcs_532_p, rcs_532_s)


# %% [notebook cell 33]
if qck_vdr:
    # Dimensionless optical coefficients; reflection is 1 - transmission.
    Ts_355 = vdr_cfg["ts_355"]
    Rs_355 = 1 - Ts_355
    Tp_355 = vdr_cfg["tp_355"]
    Rp_355 = 1 - Tp_355
    NDF_355 = vdr_cfg["ndf_355"]

    Ts_532 = vdr_cfg["ts_532"]
    Rs_532 = 1 - Ts_532
    Tp_532 = vdr_cfg["tp_532"]
    Rp_532 = 1 - Tp_532
    NDF_532 = vdr_cfg["ndf_532"]


# %% [notebook cell 34]
if qck_vdr:
    dateTime_matrix = [str(dtime).split(' ')[1] for dtime in allChannel_dataset.time.values]
    date_matrix     = allChannel_dataset.date


# %% [notebook cell 35]
if qck_vdr:
    F_355_avg_set = F_355_avg * NDF_355
    F_532_avg_set = F_532_avg * NDF_532
    vdr_355_part = cal_vdr_raymetric_vers_0(vdr_355_prime, Rp_355, Tp_355, Rs_355, Ts_355, F_355_avg_set)
    set_vmax = vdr_355_part.sel(altitude=slice(*vdr_cfg["plot_search_altitude_m"])).max()
    custom_ymax = vdr_cfg["plot_altitude_max_m"]
    figSize = vdr_cfg["plot_figure_size_in"]
    cmap_style = vdr_cfg["plot_colormap"]
    if set_vmax > vdr_cfg["plot_invalid_max_threshold"]:
        set_vmax = vdr_cfg["plot_355_fallback_max"]
    plot_signal_matrix_v2(vdr_355_part, dateTime_matrix, vdr_355_part.altitude.values, '355 nm LVDR', date_matrix, logScale=False, 
                          custom_vmax=set_vmax, custom_vmin=vdr_cfg["plot_color_min"], custom_ymax=custom_ymax, cmap_style=cmap_style, figSize=figSize,
                          psave=vdr_cfg["save_plots"], outDir=outDir, ptitle='355 nm LVDR', Xticks=vdr_cfg["plot_time_tick_count"])

    vdr_532_part = cal_vdr_raymetric_vers_0(vdr_532_prime, Rp_532, Tp_532, Rs_532, Ts_532, F_532_avg_set)
    set_vmax = vdr_532_part.sel(altitude=slice(*vdr_cfg["plot_search_altitude_m"])).max()
    if set_vmax > vdr_cfg["plot_invalid_max_threshold"]:
        set_vmax = vdr_cfg["plot_532_fallback_max"]
    plot_signal_matrix_v2(vdr_532_part, dateTime_matrix, vdr_532_part.altitude.values, '532 nm LVDR', date_matrix, logScale=False, 
                          custom_vmax=set_vmax, custom_vmin=vdr_cfg["plot_color_min"], custom_ymax=custom_ymax, cmap_style=cmap_style, figSize=figSize,
                          psave=vdr_cfg["save_plots"], outDir=outDir, ptitle='532 nm LVDR', Xticks=vdr_cfg["plot_time_tick_count"])


# Report the exact settings applied by the engine for runtime verification.
import json
print(
    "QUICKLOOK_EXECUTED|channels="
    + json.dumps([int(value) for value in channel_list])
    + "|altitude_m="
    + repr(float(maxAltitude))
    + "|workflow="
    + arguments.workflow
)
