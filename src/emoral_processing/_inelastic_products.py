"""Focused preprocessing and retrievals for EMORAL inelastic channels.

This module contains the executable logic used by
``_calc_1_preOptical_inelastic.ipynb``.  It deliberately keeps plotting and
campaign-specific path selection out of the scientific functions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os
import tempfile
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from emoral_processing._error import BasicErrorPropagation, LidarErrorPropagation


INELASTIC_CHANNEL_IDS = tuple(range(9, 17))
# Compatibility defaults for callers that omit explicit channel settings.
DEFAULT_CHANNEL_MAP = {
    "raman_387_analog": 12,
    "raman_387_photon_counting": 14,
    "water_vapor_408_analog": 16,
    "water_vapor_408_photon_counting": 18,
    "fluorescence_470_analog": 20,
    "fluorescence_470_photon_counting": 22,
}

MODES = ("analog", "photon_counting")


@dataclass(frozen=True)
class FluorescenceConfig:
    """Parameters for the 470/387-nm fluorescence retrieval.

    ``system_factor`` is :math:`C_R/C_F`, including the receiver spectral
    transmission and detector-gain ratio.  Defaults reproduce the current
    EMORAL exchange-test constants and must be replaced after a campaign-
    specific calibration.
    """

    channel_map: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_CHANNEL_MAP))
    system_factor: dict[str, float] = field(
        default_factory=lambda: {
            "analog": (0.79631442 / 0.8145802368) * 5.67,
            "photon_counting": (0.79631442 / 0.8145802368) * 2.77,
        }
    )
    system_factor_relative_uncertainty: dict[str, float] = field(
        default_factory=lambda: {"analog": 0.10, "photon_counting": 0.10}
    )
    nitrogen_raman_cross_section_m2_sr: float = 2.744e-34
    cross_section_relative_uncertainty: float = 0.02
    nitrogen_density_relative_uncertainty: float = 0.02
    transmission_relative_uncertainty: float = 0.03
    overlap_ratio_relative_uncertainty: float = 0.0
    smoothing_bins: int = 21
    noise_window_profiles: int = 5
    minimum_snr: float = 1.0


@dataclass(frozen=True)
class WVMRConfig:
    """Parameters for the 408/387-nm Raman water-vapour retrieval."""

    channel_map: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_CHANNEL_MAP))
    calibration_constant: dict[str, float] | None = None
    calibration_relative_uncertainty: dict[str, float] = field(
        default_factory=lambda: {"analog": 0.10, "photon_counting": 0.10}
    )
    transmission_relative_uncertainty: float = 0.03
    overlap_ratio_relative_uncertainty: float = 0.0
    smoothing_bins: int = 21
    noise_window_profiles: int = 5
    minimum_snr: float = 1.0


def _read_sonde_table(path) -> pd.DataFrame:
    """Read a sonde table using the CSV and whitespace formats used by EMORAL."""
    path = Path(path)
    errors = []
    for kwargs in ({}, {"sep": r"\s+"}):
        try:
            table = pd.read_csv(path, **kwargs)
            table.columns = [str(column).strip().upper() for column in table.columns]
            if "HGHT" in table.columns:
                return table
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
            errors.append(str(exc))
    raise ValueError(
        f"Could not read sonde file {path} or find its HGHT column. "
        f"Reader errors: {'; '.join(errors) or 'unsupported table layout'}"
    )


def find_closest_sonde_file(sonde_directory, target_time) -> tuple[Path | None, float | None]:
    """Find the closest timestamped EMORAL sonde text file.

    Filenames are expected to start with ``YYYYMMDD_HHMM`` as in the previous
    preprocessing notebooks. Files containing ``-list`` are ignored.
    """
    directory = Path(sonde_directory)
    if not directory.is_dir():
        return None, None
    target = pd.Timestamp(target_time)
    candidates = []
    for path in directory.glob("*.txt"):
        if "-list" in path.name:
            continue
        tokens = path.stem.split("_")
        if len(tokens) < 2:
            continue
        try:
            timestamp = pd.to_datetime(tokens[0] + tokens[1], format="%Y%m%d%H%M")
        except (TypeError, ValueError):
            continue
        candidates.append((abs((timestamp - target).total_seconds()) / 3600.0, path))
    if not candidates:
        return None, None
    separation_hours, path = min(candidates, key=lambda item: item[0])
    return path, float(separation_hours)


def attach_sonde_humidity(
    dataset: xr.Dataset,
    sonde_file,
    *,
    sonde_altitude_is_asl=True,
    station_height_m=None,
) -> xr.Dataset:
    """Interpolate sonde mixing ratio and relative humidity to the lidar grid.

    ``MIXR`` is used when available. Otherwise mixing ratio is calculated from
    ``RELH``, ``TEMP`` (degrees Celsius), and ``PRES`` (hPa) using the Bolton
    saturation-vapour-pressure approximation.
    """
    table = _read_sonde_table(sonde_file)
    required = {"HGHT"}
    if not required.issubset(table.columns):
        raise ValueError("Sonde data require an HGHT altitude column.")
    altitude = pd.to_numeric(table["HGHT"], errors="coerce").to_numpy(dtype=float)
    if not sonde_altitude_is_asl:
        if station_height_m is None:
            raise ValueError("station_height_m is required when sonde HGHT is not ASL.")
        altitude = altitude + float(station_height_m)

    relative_humidity = None
    if "RELH" in table:
        relative_humidity = pd.to_numeric(table["RELH"], errors="coerce").to_numpy(dtype=float)
    if "MIXR" in table:
        mixing_ratio = pd.to_numeric(table["MIXR"], errors="coerce").to_numpy(dtype=float)
        mixing_ratio_source = "sonde MIXR column"
    else:
        missing = {"RELH", "TEMP", "PRES"} - set(table.columns)
        if missing:
            raise ValueError(
                "Sonde lacks MIXR and cannot derive mixing ratio; missing columns: "
                f"{sorted(missing)}"
            )
        temperature_c = pd.to_numeric(table["TEMP"], errors="coerce").to_numpy(dtype=float)
        pressure_hpa = pd.to_numeric(table["PRES"], errors="coerce").to_numpy(dtype=float)
        saturation_hpa = 6.112 * np.exp(17.67 * temperature_c / (temperature_c + 243.5))
        vapour_pressure_hpa = np.clip(relative_humidity, 0.0, 100.0) / 100.0 * saturation_hpa
        mixing_ratio = 621.97 * vapour_pressure_hpa / (pressure_hpa - vapour_pressure_hpa)
        mixing_ratio_source = "derived from sonde RELH, TEMP, and PRES"

    lidar_altitude = np.asarray(dataset.altitude.values, dtype=float)
    valid = np.isfinite(altitude) & np.isfinite(mixing_ratio)
    if valid.sum() < 3:
        raise ValueError("Sonde mixing-ratio interpolation requires at least three finite levels.")
    order = np.argsort(altitude[valid])
    sonde_altitude = altitude[valid][order]
    sonde_mixing_ratio = mixing_ratio[valid][order]
    result = dataset.copy()
    result["sonde_MR"] = xr.DataArray(
        np.interp(lidar_altitude, sonde_altitude, sonde_mixing_ratio, left=np.nan, right=np.nan),
        dims="altitude",
        coords={"altitude": dataset.altitude},
        attrs={"units": "g kg-1", "source": mixing_ratio_source, "sonde_file": str(sonde_file)},
    )
    if relative_humidity is not None:
        rh_valid = np.isfinite(altitude) & np.isfinite(relative_humidity)
        if rh_valid.sum() >= 3:
            rh_order = np.argsort(altitude[rh_valid])
            result["sonde_RELH"] = xr.DataArray(
                np.interp(
                    lidar_altitude,
                    altitude[rh_valid][rh_order],
                    relative_humidity[rh_valid][rh_order],
                    left=np.nan,
                    right=np.nan,
                ),
                dims="altitude",
                coords={"altitude": dataset.altitude},
                attrs={"units": "%", "source": "sonde RELH column", "sonde_file": str(sonde_file)},
            )
    result.attrs.update(
        {
            "sonde_available": "True",
            "sonde_file": str(sonde_file),
            "sonde_mixing_ratio_source": mixing_ratio_source,
        }
    )
    return result


def search_and_attach_sonde(
    dataset: xr.Dataset,
    sonde_directory,
    *,
    target_time=None,
    maximum_age_hours=48.0,
    warning_age_hours=12.0,
    sonde_altitude_is_asl=True,
    station_height_m=None,
) -> tuple[xr.Dataset, dict]:
    """Search for a nearby sonde and attach humidity fields when usable."""
    if target_time is None:
        target_time = pd.to_datetime(dataset.time.values[0])
    sonde_file, age_hours = find_closest_sonde_file(sonde_directory, target_time)
    info = {
        "available": False,
        "file": None,
        "separation_hours": age_hours,
        "reason": "no timestamped sonde file found",
    }
    result = dataset.copy()
    if sonde_file is None:
        result.attrs["sonde_available"] = "False"
        result.attrs["sonde_status"] = info["reason"]
        return result, info
    info["file"] = str(sonde_file)
    if age_hours > float(maximum_age_hours):
        info["reason"] = f"closest sonde is {age_hours:.2f} h away (limit {maximum_age_hours:.2f} h)"
        result.attrs["sonde_available"] = "False"
        result.attrs["sonde_status"] = info["reason"]
        return result, info
    if age_hours > float(warning_age_hours):
        warnings.warn(
            f"Closest sonde is {age_hours:.2f} hours from the lidar start time.",
            RuntimeWarning,
            stacklevel=2,
        )
    try:
        result = attach_sonde_humidity(
            result,
            sonde_file,
            sonde_altitude_is_asl=sonde_altitude_is_asl,
            station_height_m=station_height_m,
        )
    except (OSError, ValueError, KeyError) as exc:
        info["reason"] = f"sonde found but unusable: {exc}"
        result.attrs["sonde_available"] = "False"
        result.attrs["sonde_status"] = info["reason"]
        return result, info
    info.update({"available": True, "reason": "usable sonde attached"})
    result.attrs["sonde_time_separation_hours"] = float(age_hours)
    result.attrs["sonde_status"] = info["reason"]
    return result, info


def channel_tag(channel_ids=INELASTIC_CHANNEL_IDS) -> str:
    """Return a deterministic filename tag such as ``9_16``."""
    ids = tuple(int(value) for value in channel_ids)
    if not ids:
        raise ValueError("At least one channel ID is required.")
    if len(set(ids)) != len(ids):
        raise ValueError("Channel IDs must be unique.")
    ordered = tuple(sorted(ids))
    if ordered == tuple(range(ordered[0], ordered[-1] + 1)):
        return f"{ordered[0]}_{ordered[-1]}"
    return "_".join(str(value) for value in ordered)


def validate_inelastic_channels(dataset: xr.Dataset, channel_ids=INELASTIC_CHANNEL_IDS) -> xr.Dataset:
    """Select and validate the requested numeric channel IDs."""
    if "channel" not in dataset.dims:
        raise ValueError("Dataset must have a 'channel' dimension.")
    requested = np.asarray(tuple(int(value) for value in channel_ids))
    available = np.asarray(dataset["channel"].values)
    try:
        available_int = available.astype(int)
    except (TypeError, ValueError) as exc:
        raise ValueError("The 'channel' coordinate must contain numeric channel IDs.") from exc
    missing = sorted(set(requested) - set(available_int))
    if missing:
        raise ValueError(f"Missing required inelastic channel IDs: {missing}")
    selected = dataset.assign_coords(channel=available_int).sel(channel=requested)
    selected.attrs["selected_channel_ids"] = ",".join(map(str, requested))
    selected.attrs["channel_filename_tag"] = channel_tag(requested)
    return selected


def validate_inelastic_molecular_parameters(dataset):
    """Check the molecular coordinate contract shared by both retrievals."""
    density = dataset["molecular_number_density"]
    transmission = dataset["molecular_transmission"]
    for variable in (density, transmission):
        if "altitude" not in variable.dims or not variable.altitude.identical(dataset.altitude):
            raise ValueError(f"{variable.name} must share the L1a altitude coordinate.")
    if "wavelength" not in transmission.dims or not {387, 408, 470}.issubset(
        transmission.get_index("wavelength")
    ) or not transmission.get_index("wavelength").is_unique:
        raise ValueError("L1a molecular_transmission requires unique wavelengths including 387, 408 and 470 nm.")


def embedded_wvmr_sonde(dataset, altitude_region):
    """Describe a usable embedded mixing ratio, or return None for lookup."""
    if "sonde_MR" not in dataset:
        return None
    reference = dataset.sonde_MR
    if reference.dims != ("altitude",) or not reference.altitude.identical(dataset.altitude):
        return None
    if reference.attrs.get("units", "").strip() not in {"g/kg", "g kg-1", "g kg^-1"}:
        return None
    reference = reference.sel(altitude=slice(*altitude_region))
    if int((np.isfinite(reference) & (reference >= 0)).sum()) < 3:
        return None
    return {
        "available": True,
        "file": dataset.attrs.get("sonde_file") or reference.attrs.get("sonde_file"),
        "separation_hours": dataset.attrs.get("sonde_time_separation_hours"),
        "reason": "embedded L1a sonde",
    }


def _rolling_mean_with_uncertainty(signal, uncertainty, dim, window, minimum=1):
    """Use the same finite signal contributors for the mean and its 1σ."""
    values = signal.where(np.isfinite(signal)).rolling(
        {dim: window}, center=True
    ).construct("window_sample")
    errors = uncertainty.rolling({dim: window}, center=True).construct("window_sample")
    present = values.notnull()
    usable = present & np.isfinite(errors) & (errors >= 0)
    count = present.sum("window_sample")
    valid_count = usable.sum("window_sample")
    weights = present / count.clip(min=1)

    def propagate(v, u, w):
        result = BasicErrorPropagation.weighted_sum(v, u, w, axis=-1)
        return result.value, result.uncertainty

    mean, sigma = xr.apply_ufunc(
        propagate, values.fillna(0), errors.where(usable, 0), weights,
        input_core_dims=[["window_sample"]] * 3,
        output_core_dims=[[], []], dask="parallelized", output_dtypes=[float, float],
    )
    enough = count >= minimum
    return mean.where(enough), sigma.where(enough & (count == valid_count)), count, valid_count


def add_lidar_signal_uncertainties(
    dataset: xr.Dataset,
    *,
    noise_window_profiles=5,
    temporal_smoothing_profiles=1,
    minimum_periods=2,
    maximum_gap_seconds=90.0,
    reuse_saved_uncertainty=False,
) -> xr.Dataset:
    """Estimate and propagate random uncertainty for L1a lidar signals.

    The absolute 1-sigma uncertainty of an unsmoothed acquisition is estimated
    as the centred rolling sample standard deviation along time. This empirical
    estimate is valid for both analog and photon-counting channels in their
    stored units and avoids applying Poisson ``sqrt(signal)`` to analog voltage,
    background-subtracted negative samples, or count-rate data whose effective
    integration time is unavailable.

    If a temporal rolling mean is requested, independent random variances are
    propagated as ``sigma_mean = sqrt(sum(sigma_i**2)) / N``. Range correction
    is treated as multiplication by the deterministic factor ``r**2``:
    ``sigma_Prcs = abs(r**2) * sigma_P``. Consequently, relative uncertainty is
    unchanged by range correction. Range-coordinate uncertainty and systematic
    calibration uncertainty are outside this function's scope.

    Set ``reuse_saved_uncertainty`` for L1a whose saved absolute uncertainty
    represents individual profiles. Missing or invalid saved values remain
    missing and contribute to incomplete-window QA.
    """
    if "lidar_signal" not in dataset:
        raise ValueError("Dataset must contain 'lidar_signal'.")
    if "time" not in dataset["lidar_signal"].dims:
        raise ValueError("'lidar_signal' must contain a time dimension.")
    if "altitude" not in dataset.coords:
        raise ValueError("Dataset must contain an altitude coordinate for range correction.")

    noise_window_profiles = int(noise_window_profiles)
    temporal_smoothing_profiles = int(temporal_smoothing_profiles)
    minimum_periods = int(minimum_periods)
    if noise_window_profiles < 2:
        raise ValueError("noise_window_profiles must be at least 2.")
    if temporal_smoothing_profiles < 1:
        raise ValueError("temporal_smoothing_profiles must be at least 1.")
    if minimum_periods < 2 or minimum_periods > noise_window_profiles:
        raise ValueError("minimum_periods must be between 2 and noise_window_profiles.")

    previous_window = dataset.attrs.get("lidar_signal_temporal_smoothing_profiles", 1)
    if int(previous_window) > 1 or int(dataset.lidar_signal.attrs.get("temporal_smoothing_profiles", 1)) > 1:
        if (
            int(previous_window) == temporal_smoothing_profiles
            and dataset.attrs.get("lidar_signal_uncertainty_noise_window_profiles") == noise_window_profiles
            and dataset.attrs.get("uncertainty_minimum_profiles") == minimum_periods
            and dataset.attrs.get("uncertainty_maximum_gap_seconds") == (
                maximum_gap_seconds if maximum_gap_seconds is not None else "disabled"
            )
            and "lidar_signal_absolute_uncertainty" in dataset
        ):
            return dataset
        raise ValueError("Changing the uncertainty settings requires unsmoothed L1a input.")
    if dataset.attrs.get("lidar_signal_preprocessed_vertical_smoothing"):
        raise ValueError("Empirical uncertainty estimation requires vertically unsmoothed L1a input.")

    result = dataset.copy()
    # Split both estimation and averaging at acquisition discontinuities.
    if maximum_gap_seconds is not None:
        if not np.isfinite(maximum_gap_seconds) or maximum_gap_seconds <= 0:
            raise ValueError('maximum_gap_seconds must be positive and finite.')
        times = pd.to_datetime(dataset.time.values)
        differences = np.diff(times.to_numpy()) / np.timedelta64(1, "s")
        if times.hasnans or np.any(differences <= 0):
            raise ValueError('Time must be finite and strictly increasing.')
        cuts = np.flatnonzero(differences > maximum_gap_seconds) + 1
        if cuts.size:
            pieces = [add_lidar_signal_uncertainties(
                dataset.isel(time=slice(a, b)),
                noise_window_profiles=noise_window_profiles,
                temporal_smoothing_profiles=temporal_smoothing_profiles,
                minimum_periods=minimum_periods, maximum_gap_seconds=None,
                reuse_saved_uncertainty=reuse_saved_uncertainty,
            ) for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(times)])]
            result = xr.concat(pieces, dim='time', data_vars="minimal", coords="minimal")
            result.attrs['uncertainty_maximum_gap_seconds'] = float(maximum_gap_seconds)
            return result
    original_signal = result["lidar_signal"].astype(float)
    original_signal = original_signal.where(np.isfinite(original_signal))
    signal_attrs = dict(original_signal.attrs)

    reuse = reuse_saved_uncertainty and "lidar_signal_absolute_uncertainty" in result
    if reuse:
        saved = result.lidar_signal_absolute_uncertainty
        if set(saved.dims) != set(original_signal.dims):
            raise ValueError("Saved lidar signal uncertainty must use the same dimensions as lidar_signal.")
        absolute_uncertainty = saved.transpose(*original_signal.dims).where(
            np.isfinite(saved) & (saved >= 0) & original_signal.notnull()
        )
        estimator_count = result.get("uncertainty_estimator_sample_count")
        for source, target in (
            ("uncertainty_maximum_gap_seconds", "saved_uncertainty_estimator_gap_seconds"),
            ("lidar_signal_uncertainty_noise_window_profiles", "saved_uncertainty_estimator_window_profiles"),
            ("uncertainty_minimum_profiles", "saved_uncertainty_estimator_minimum_profiles"),
        ):
            if source in dataset.attrs:
                result.attrs[target] = dataset.attrs[source]
    else:
        noise_samples = original_signal.rolling(
            time=noise_window_profiles, center=True
        ).construct("noise_sample")
        estimator_count = noise_samples.count("noise_sample")
        absolute_uncertainty = noise_samples.std("noise_sample", ddof=1)
        absolute_uncertainty = absolute_uncertainty.where(
            (estimator_count >= minimum_periods) & original_signal.notnull() & np.isfinite(absolute_uncertainty)
        )

    if temporal_smoothing_profiles > 1:
        signal, absolute_uncertainty, signal_count, contributing_uncertainties = (
            _rolling_mean_with_uncertainty(original_signal, absolute_uncertainty, "time", temporal_smoothing_profiles)
        )
        signal = signal.where(original_signal.notnull())
        absolute_uncertainty = absolute_uncertainty.where(original_signal.notnull())
    else:
        signal = original_signal
        signal_count = original_signal.notnull().astype(int)
        contributing_uncertainties = absolute_uncertainty.notnull().astype(int)

    relative_uncertainty = (
        absolute_uncertainty / np.abs(signal)
    ).where(np.isfinite(signal) & (signal != 0) & np.isfinite(absolute_uncertainty))

    def propagate_range(p, u, r):
        propagated = LidarErrorPropagation.range_correct(p, u, r)
        return propagated.value, propagated.uncertainty
    range_corrected_signal, range_corrected_absolute_uncertainty = xr.apply_ufunc(
        propagate_range, signal, absolute_uncertainty, result['altitude'],
        output_core_dims=[[], []], dask="parallelized", output_dtypes=[float, float],
    )
    range_corrected_relative_uncertainty = relative_uncertainty.where(
        np.isfinite(range_corrected_signal) & (range_corrected_signal != 0))
    if estimator_count is not None and not reuse:
        result['uncertainty_estimator_sample_count'] = estimator_count
        result['uncertainty_insufficient_profiles_flag'] = (estimator_count < minimum_periods).astype("int8")
    result.attrs["uncertainty_input_source"] = "saved absolute 1-sigma" if reuse else "empirical estimate"
    result['uncertainty_signal_sample_count'] = signal_count
    result['uncertainty_valid_sample_count'] = contributing_uncertainties
    result['uncertainty_incomplete_flag'] = ((signal_count != contributing_uncertainties) | signal.isnull()).astype('int8')
    result['uncertainty_incomplete_flag'].attrs['description'] = '1: missing signal or incomplete contributing uncertainties; 0: complete'
    result.attrs.update({
        'uncertainty_ddof': 1, 'uncertainty_minimum_profiles': minimum_periods,
        'uncertainty_maximum_gap_seconds': float(maximum_gap_seconds) if maximum_gap_seconds is not None else 'disabled',
        'uncertainty_independence_assumption': 'Independent acquisition errors; correlated and systematic errors excluded',
        'uncertainty_smoothing_history': f'Estimated before temporal averaging; centered mean of {temporal_smoothing_profiles} profiles',
    })

    signal.attrs.update(signal_attrs)
    signal.attrs.update(
        {
            "temporal_smoothing_profiles": temporal_smoothing_profiles,
            "uncertainty_method": "empirical rolling temporal sample standard deviation",
        }
    )
    result["lidar_signal"] = signal
    result["lidar_signal_absolute_uncertainty"] = absolute_uncertainty
    result["lidar_signal_relative_uncertainty"] = relative_uncertainty
    result["range_corrected_signal"] = range_corrected_signal
    result["range_corrected_signal_absolute_uncertainty"] = range_corrected_absolute_uncertainty
    result["range_corrected_signal_relative_uncertainty"] = range_corrected_relative_uncertainty

    signal_units = signal_attrs.get("units", "same units as lidar_signal")
    result["lidar_signal_absolute_uncertainty"].attrs.update(
        {
            "long_name": "absolute standard uncertainty of lidar signal",
            "units": signal_units,
            "uncertainty_type": "random standard uncertainty (1 sigma)",
            "method": (
                "propagated from saved absolute L1a standard uncertainty" if reuse
                else f"centered rolling sample standard deviation over {noise_window_profiles} profiles"
            ),
            "systematic_uncertainty_included": "False",
        }
    )
    result["lidar_signal_relative_uncertainty"].attrs.update(
        {
            "long_name": "relative standard uncertainty of lidar signal",
            "units": "1",
            "definition": "absolute_uncertainty / abs(lidar_signal)",
            "systematic_uncertainty_included": "False",
        }
    )
    result["range_corrected_signal"].attrs.update(
        {
            "long_name": "range-corrected lidar signal",
            "range_correction": "lidar_signal * altitude**2",
        }
    )
    result["range_corrected_signal_absolute_uncertainty"].attrs.update(
        {
            "long_name": "absolute standard uncertainty of range-corrected signal",
            "units": f"({signal_units}) m2",
            "uncertainty_type": "random standard uncertainty (1 sigma)",
            "propagation": "sigma(P*r^2) = abs(r^2)*sigma(P); range uncertainty neglected",
            "systematic_uncertainty_included": "False",
        }
    )
    result["range_corrected_signal_relative_uncertainty"].attrs.update(
        {
            "long_name": "relative standard uncertainty of range-corrected signal",
            "units": "1",
            "propagation": "equal to lidar_signal_relative_uncertainty; range uncertainty neglected",
            "systematic_uncertainty_included": "False",
        }
    )
    result.attrs.update(
        {
            "lidar_signal_uncertainty_method": "empirical rolling temporal sample standard deviation",
            "lidar_signal_uncertainty_noise_window_profiles": noise_window_profiles,
            "lidar_signal_temporal_smoothing_profiles": temporal_smoothing_profiles,
            "lidar_signal_uncertainty_scope": "random only; systematic and range-coordinate uncertainty excluded",
        }
    )
    return result


def preprocess_inelastic_channels(
    dark_path,
    normal_paths,
    system_parameters: pd.DataFrame,
    *,
    channel_ids=INELASTIC_CHANNEL_IDS,
    bin_limit=4000,
    day_hours=(0.0, 24.0),
    acquisition_time=60,
    preprocess=True,
    atmospheric_background=True,
    correct_dead_time=True,
    update_photon_dead_time=True,
    convert_mhz=False,
    smooth_vertical=False,
    smoothing_method="savgol",
    nshots=None,
    nshots_mode="universal",
    calculate_uncertainty=True,
    debug=False,
) -> xr.Dataset:
    """Read and preprocess only the requested Licel channels.

    Existing low-level detector corrections are delegated to
    :func:`generate_signal_matrix_v2`; this wrapper standardises coordinates,
    channel metadata, uncertainties, and range correction for the new workflow.
    """
    from emoral_processing._preprocessor import generate_signal_matrix_v2

    if smooth_vertical and calculate_uncertainty:
        raise ValueError("Disable reader vertical smoothing when estimating empirical uncertainty.")

    required_columns = {"channel_id", "channel_str", "first_bin"}
    missing_columns = required_columns - set(system_parameters.columns)
    if missing_columns:
        raise ValueError(f"System parameter table is missing columns: {sorted(missing_columns)}")
    indexed = system_parameters.set_index("channel_id", drop=False)
    datasets = []
    for channel_id in tuple(int(value) for value in channel_ids):
        if channel_id not in indexed.index:
            raise ValueError(f"Channel {channel_id} is absent from the system parameter table.")
        row = indexed.loc[channel_id]
        dead_time = pd.to_numeric(pd.Series([row.get("dead_time")]), errors="coerce").iloc[0]
        dead_time = float(dead_time) if pd.notna(dead_time) else None
        result = generate_signal_matrix_v2(
            dark_path,
            normal_paths,
            ch_idx=channel_id,
            ch_name=str(row["channel_str"]),
            firstBin=int(row["first_bin"]),
            system_file=system_parameters,
            binLimit=int(bin_limit),
            dayHour=list(day_hours),
            # Uncertainty is estimated after all selected channels have been
            # assembled.  The legacy reader's sqrt(signal) approximation is
            # not valid for analog, background-subtracted, or rate data.
            stat_error=False,
            atm_bkg_correction=bool(atmospheric_background),
            get_raw=False,
            convert_MHz=bool(convert_mhz),
            correctDt=bool(correct_dead_time),
            dead_time=dead_time,
            update_ph_dt=bool(update_photon_dead_time),
            rangeCorrected=False,
            normalize=False,
            acquisition_time=acquisition_time,
            nshots=nshots,
            nshots_mode=nshots_mode,
            smoothSig=bool(smooth_vertical),
            smoothMethod=smoothing_method,
            preprocessFlag=bool(preprocess),
            debug=bool(debug),
        )
        signal, altitude, dates, acquisition, times, name, station_height = result
        # The raw reader returns day-first timestamps (for example,
        # ``13/03/2026 00:00:40``).  Recent pandas versions infer one format
        # from the first value for the entire sequence, which can incorrectly
        # select month-first parsing while the day is <= 12 and then fail at
        # the first unambiguous day-first value.  Parse each representation
        # independently and prefer day-first ordering for ambiguous strings.
        time_index = pd.to_datetime(times, format="mixed", dayfirst=True)
        signal_da = xr.DataArray(
            signal,
            dims=("altitude", "time"),
            coords={"altitude": altitude, "time": time_index},
        )
        ds = xr.Dataset(
            {
                "lidar_signal": signal_da,
                "range_corrected_signal": signal_da * xr.DataArray(altitude, dims="altitude") ** 2,
                "acquisition_time": ("time", acquisition),
            },
            coords={"altitude": altitude, "time": time_index},
            attrs={"date": ",".join(map(str, dates)), "station_height_m_asl": float(station_height)},
        ).expand_dims(channel=[channel_id])
        ds = ds.assign_coords(channel_str=("channel", [str(name)]))
        datasets.append(ds)
    output = xr.concat(datasets, dim="channel", combine_attrs="drop_conflicts")
    output = output.assign_coords(channel_str=("channel", [str(indexed.loc[i, "channel_str"]) for i in output.channel.values]))
    output.attrs.update(
        {
            "processing_level": "L1a",
            "processing_scope": "inelastic channels only",
            "selected_channel_ids": ",".join(map(str, channel_ids)),
            "channel_filename_tag": channel_tag(channel_ids),
            "processing_order": "read; detector corrections; background; trigger delay; optional smoothing; range correction",
        }
    )
    if smooth_vertical:
        output.attrs["lidar_signal_preprocessed_vertical_smoothing"] = 1
    if calculate_uncertainty:
        output = add_lidar_signal_uncertainties(output)
    return output


def add_molecular_atmosphere(
    dataset: xr.Dataset,
    *,
    pressure_pa=None,
    temperature_k=None,
    nitrogen_number_density_m3=None,
    source="standard_atmosphere",
    wavelengths=(387, 408, 470),
) -> xr.Dataset:
    """Add molecular density and one-way transmissions on the lidar grid."""
    from emoral_processing._helper_functions import calcAtmoParams
    from emoral_processing._preprocessingHelper import CalcN2

    altitude = np.asarray(dataset["altitude"].values, dtype=float)
    if pressure_pa is None or temperature_k is None:
        model = CalcN2().model_v2(altitude)
        pressure_pa = model["pressure (Pa)"].to_numpy()
        temperature_k = model["temperature (K)"].to_numpy()
        if nitrogen_number_density_m3 is None:
            nitrogen_number_density_m3 = model["N2 number density (m^-3)"].to_numpy()
    pressure_pa = np.asarray(pressure_pa, dtype=float)
    temperature_k = np.asarray(temperature_k, dtype=float)
    if nitrogen_number_density_m3 is None:
        nitrogen_number_density_m3 = 0.78084 * pressure_pa / (1.380649e-23 * temperature_k)
    nitrogen_number_density_m3 = np.asarray(nitrogen_number_density_m3, dtype=float)
    for name, values in {
        "pressure_pa": pressure_pa,
        "temperature_k": temperature_k,
        "nitrogen_number_density_m3": nitrogen_number_density_m3,
    }.items():
        if values.shape != altitude.shape or not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must be finite and match the altitude coordinate.")
    if np.any(pressure_pa <= 0) or np.any(temperature_k <= 0) or np.any(nitrogen_number_density_m3 <= 0):
        raise ValueError("Atmospheric pressure, temperature, and N2 density must be positive.")

    calculator = calcAtmoParams()
    lidar_ratio = 8.0 * np.pi / 3.0
    beta_rows, alpha_rows, transmission_rows = [], [], []
    for wavelength in wavelengths:
        beta, alpha = calculator.calc_mol_alpha_beta(wavelength, pressure_pa, temperature_k, lidar_ratio)
        transmission = calculator.calc_transmission(altitude, alpha)
        beta_rows.append(beta)
        alpha_rows.append(alpha)
        transmission_rows.append(transmission)
    result = dataset.copy()
    coords = {"wavelength": list(wavelengths), "altitude": dataset.altitude}
    result["molecular_scattering_coefficient"] = xr.DataArray(
        beta_rows, dims=("wavelength", "altitude"), coords=coords, attrs={"units": "m-1 sr-1"}
    )
    result["molecular_extinction_coefficient"] = xr.DataArray(
        alpha_rows, dims=("wavelength", "altitude"), coords=coords, attrs={"units": "m-1"}
    )
    result["molecular_transmission"] = xr.DataArray(
        transmission_rows,
        dims=("wavelength", "altitude"),
        coords=coords,
        attrs={"units": "1", "definition": "one-way molecular transmission"},
    )
    result["molecular_number_density"] = xr.DataArray(
        nitrogen_number_density_m3,
        dims="altitude",
        coords={"altitude": dataset.altitude},
        attrs={"units": "molecules m-3", "species": "N2", "source": source},
    )
    result["temperature"] = xr.DataArray(
        temperature_k, dims="altitude", coords={"altitude": dataset.altitude}, attrs={"units": "K", "source": source}
    )
    result["pressure"] = xr.DataArray(
        pressure_pa, dims="altitude", coords={"altitude": dataset.altitude}, attrs={"units": "Pa", "source": source}
    )
    result.attrs["molecular_atmosphere_source"] = source
    return result


def _signal(dataset, channel_id, smoothing_bins):
    variable = "lidar_signal" if "lidar_signal" in dataset else "range_corrected_signal"
    da = dataset[variable].sel(channel=channel_id).transpose("altitude", "time")
    if smoothing_bins and smoothing_bins > 1:
        da = da.rolling(altitude=int(smoothing_bins), center=True, min_periods=max(1, int(smoothing_bins) // 2)).mean()
    return da


def _ensure_retrieval_uncertainty(dataset, noise_window_profiles):
    if (
        "lidar_signal" in dataset
        and "lidar_signal_absolute_uncertainty" not in dataset
        and int(dataset.attrs.get("lidar_signal_temporal_smoothing_profiles", 1)) == 1
        and int(dataset.lidar_signal.attrs.get("temporal_smoothing_profiles", 1)) == 1
        and not dataset.attrs.get("lidar_signal_preprocessed_vertical_smoothing")
    ):
        return add_lidar_signal_uncertainties(dataset, noise_window_profiles=noise_window_profiles)
    return dataset


def _retrieval_signal(dataset, channel_id, smoothing_bins):
    variable = "lidar_signal" if "lidar_signal" in dataset else "range_corrected_signal"
    signal = _signal(dataset, channel_id, 1)
    uncertainty_name = f"{variable}_absolute_uncertainty"
    sigma = (
        dataset[uncertainty_name].sel(channel=channel_id).transpose(*signal.dims)
        if uncertainty_name in dataset else xr.full_like(signal, np.nan, dtype=float)
    )
    window = max(1, int(smoothing_bins or 1))
    minimum = max(1, window // 2)
    mean, sigma, count, valid_count = _rolling_mean_with_uncertainty(
        signal, sigma, "altitude", window, minimum
    )
    insufficient = count < minimum
    if "uncertainty_insufficient_profiles_flag" in dataset:
        short = dataset.uncertainty_insufficient_profiles_flag.sel(channel=channel_id)
        insufficient = insufficient | (
            ((short == 1) & np.isfinite(signal)).rolling(altitude=window, center=True)
            .construct("window_sample").fillna(False).any("window_sample")
        )
    return mean, sigma, insufficient, count != valid_count


def _ratio_qa(numerator, denominator, numerator_u, denominator_u, minimum_snr,
              insufficient=False, incomplete=False):
    qa = xr.zeros_like(numerator, dtype=np.uint16)
    qa = qa | xr.where(~np.isfinite(numerator) | ~np.isfinite(denominator), 1, 0).astype(np.uint16)
    qa = qa | xr.where(numerator <= 0, 2, 0).astype(np.uint16)
    qa = qa | xr.where(denominator <= 0, 4, 0).astype(np.uint16)
    snr_num = np.abs(numerator) / numerator_u.where(numerator_u > 0)
    snr_den = np.abs(denominator) / denominator_u.where(denominator_u > 0)
    qa = qa | xr.where((snr_num < minimum_snr) | (snr_den < minimum_snr), 8, 0).astype(np.uint16)
    missing = incomplete | (
        np.isfinite(numerator) & (~np.isfinite(numerator_u) | (numerator_u < 0))
    ) | (np.isfinite(denominator) & (~np.isfinite(denominator_u) | (denominator_u < 0)))
    qa = qa | xr.where(missing, 32, 0).astype(np.uint16)
    qa = qa | xr.where(insufficient, 64, 0).astype(np.uint16)
    return qa, qa == 0


def _ratio_random_relative(num, den, num_u, den_u, valid):
    def propagate(a, ua, b, ub):
        return BasicErrorPropagation.multiply_divide(
            a, ua, b, ub, operation="divide"
        ).relative_uncertainty

    return xr.apply_ufunc(
        propagate, num.where(valid), num_u.where(valid), den.where(valid), den_u.where(valid),
        dask="parallelized", output_dtypes=[float],
    )


def prepare_inelastic_retrieval_signals(dataset, channel_ids, smoothing_bins=21, noise_window_profiles=5):
    """Prepare one vertical mean and propagated 1σ per channel for reuse."""
    dataset = _ensure_retrieval_uncertainty(dataset, noise_window_profiles)
    return {
        channel_id: _retrieval_signal(dataset, channel_id, smoothing_bins)
        for channel_id in dict.fromkeys(channel_ids)
    }


def calculate_fluorescence_backscatter(dataset: xr.Dataset, config=FluorescenceConfig(), *, prepared_signals=None) -> xr.Dataset:
    """Calculate fluorescence backscatter and its random/systematic uncertainty."""
    required = {"molecular_number_density", "molecular_transmission"}
    missing = required - set(dataset.variables)
    if missing:
        raise ValueError(f"Fluorescence retrieval is missing variables: {sorted(missing)}")
    if prepared_signals is None:
        prepared_signals = prepare_inelastic_retrieval_signals(
            dataset, (config.channel_map[f"{role}_{mode}"] for mode in MODES
                      for role in ("fluorescence_470", "raman_387")),
            config.smoothing_bins, config.noise_window_profiles,
        )
    outputs = []
    random_rows, systematic_rows, combined_rows, qa_rows = [], [], [], []
    n2 = dataset["molecular_number_density"]
    transmission_ratio = (
        dataset["molecular_transmission"].sel(wavelength=387)
        / dataset["molecular_transmission"].sel(wavelength=470)
    )
    if bool(((transmission_ratio <= 0) | ~np.isfinite(transmission_ratio)).any()):
        raise ValueError("387/470-nm molecular transmission ratio must be finite and positive.")
    for mode in MODES:
        fluorescence, fluorescence_u, f_short, f_missing = prepared_signals[config.channel_map[f"fluorescence_470_{mode}"]]
        raman, raman_u, r_short, r_missing = prepared_signals[config.channel_map[f"raman_387_{mode}"]]
        qa, valid = _ratio_qa(fluorescence, raman, fluorescence_u, raman_u, config.minimum_snr,
                              f_short | r_short, f_missing | r_missing)
        beta = (
            fluorescence / raman
            * n2
            * config.nitrogen_raman_cross_section_m2_sr
            * transmission_ratio
            * config.system_factor[mode]
        ).where(valid)
        random_relative = _ratio_random_relative(fluorescence, raman, fluorescence_u, raman_u, valid)
        systematic_relative = np.sqrt(
            config.system_factor_relative_uncertainty[mode] ** 2
            + config.cross_section_relative_uncertainty**2
            + config.nitrogen_density_relative_uncertainty**2
            + config.transmission_relative_uncertainty**2
            + config.overlap_ratio_relative_uncertainty**2
        )
        outputs.append(beta)
        random_rows.append(abs(beta) * random_relative)
        systematic_rows.append(abs(beta) * systematic_relative)
        combined_rows.append(abs(beta) * np.sqrt(random_relative**2 + systematic_relative**2))
        qa_rows.append(qa)
    mode_coord = xr.DataArray(list(MODES), dims="mode", name="mode")
    result = xr.Dataset(
        {
            "fluorescence_backscatter_coefficient": xr.concat(outputs, mode_coord).transpose("altitude", "time", "mode"),
            "fluorescence_backscatter_random_uncertainty": xr.concat(random_rows, mode_coord).transpose("altitude", "time", "mode"),
            "fluorescence_backscatter_systematic_uncertainty": xr.concat(systematic_rows, mode_coord).transpose("altitude", "time", "mode"),
            "fluorescence_backscatter_combined_uncertainty": xr.concat(combined_rows, mode_coord).transpose("altitude", "time", "mode"),
            "fluorescence_backscatter_quality_flag": xr.concat(qa_rows, mode_coord).transpose("altitude", "time", "mode"),
        }
    )
    for name in result.data_vars:
        result[name].attrs["units"] = "1" if name.endswith("quality_flag") else "m-1 sr-1"
    result["fluorescence_backscatter_quality_flag"].attrs.update(
        {"flag_masks": "1,2,4,8,32,64", "flag_meanings": "nonfinite_input nonpositive_fluorescence nonpositive_raman low_snr missing_uncertainty insufficient_samples"}
    )
    result.attrs["fluorescence_equation"] = "beta_F=(P_F/P_R)*N_N2*sigma_R*(T_R/T_F)*(C_R/C_F)"
    return result


def derive_wvmr_calibration(
    dataset: xr.Dataset,
    *,
    altitude_region,
    time_region=None,
    config=WVMRConfig(),
    prepared_signals=None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Derive through-origin WVMR calibration constants from ``sonde_MR``."""
    if "sonde_MR" not in dataset:
        raise ValueError("Sonde calibration requires dataset variable 'sonde_MR' in g kg-1.")
    lower, upper = map(float, altitude_region)
    if lower >= upper:
        raise ValueError("altitude_region must contain increasing bounds.")
    transmission_ratio = dataset.molecular_transmission.sel(wavelength=387) / dataset.molecular_transmission.sel(wavelength=408)
    constants, relative_uncertainties = {}, {}
    reference = dataset.sonde_MR.sel(altitude=slice(lower, upper))
    for mode in MODES:
        water_id = config.channel_map[f"water_vapor_408_{mode}"]
        nitrogen_id = config.channel_map[f"raman_387_{mode}"]
        if prepared_signals is None:
            water = _signal(dataset, water_id, config.smoothing_bins)
            nitrogen = _signal(dataset, nitrogen_id, config.smoothing_bins)
        else:
            water = prepared_signals[water_id][0]
            nitrogen = prepared_signals[nitrogen_id][0]
        ratio = water / nitrogen
        ratio = (ratio * transmission_ratio).sel(altitude=slice(lower, upper))
        if time_region is not None:
            ratio = ratio.sel(time=slice(*time_region))
        ratio = ratio.mean("time")
        x, y = xr.align(ratio, reference, join="inner")
        valid = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y >= 0)
        xv, yv = x.values[valid.values], y.values[valid.values]
        if xv.size < 3:
            raise ValueError(f"At least three finite calibration bins are required for {mode} mode.")
        constant = float(np.sum(xv * yv) / np.sum(xv**2))
        residual = yv - constant * xv
        standard_error = np.sqrt(np.sum(residual**2) / (xv.size - 1) / np.sum(xv**2))
        constants[mode] = constant
        relative_uncertainties[mode] = float(standard_error / abs(constant))
    return constants, relative_uncertainties


def calculate_water_vapor_mixing_ratio(dataset: xr.Dataset, config: WVMRConfig, *, prepared_signals=None) -> xr.Dataset:
    """Calculate WVMR or an explicitly flagged uncalibrated Raman ratio.

    If calibration constants are absent, the returned quantity uses unit factors,
    has units ``1``, carries ``calibration_status='uncalibrated'``, and sets QA
    bit 16. It must not be interpreted as an absolute mixing ratio in g kg-1.
    """
    calibrated = config.calibration_constant is not None
    if prepared_signals is None:
        prepared_signals = prepare_inelastic_retrieval_signals(
            dataset, (config.channel_map[f"{role}_{mode}"] for mode in MODES
                      for role in ("water_vapor_408", "raman_387")),
            config.smoothing_bins, config.noise_window_profiles,
        )
    calibration_constants = config.calibration_constant or {
        "analog": 1.0,
        "photon_counting": 1.0,
    }
    transmission_ratio = dataset.molecular_transmission.sel(wavelength=387) / dataset.molecular_transmission.sel(wavelength=408)
    if bool(((transmission_ratio <= 0) | ~np.isfinite(transmission_ratio)).any()):
        raise ValueError("387/408-nm molecular transmission ratio must be finite and positive.")
    outputs, random_rows, systematic_rows, combined_rows, qa_rows = [], [], [], [], []
    for mode in MODES:
        water, water_u, w_short, w_missing = prepared_signals[config.channel_map[f"water_vapor_408_{mode}"]]
        nitrogen, nitrogen_u, n_short, n_missing = prepared_signals[config.channel_map[f"raman_387_{mode}"]]
        qa, valid = _ratio_qa(water, nitrogen, water_u, nitrogen_u, config.minimum_snr,
                              w_short | n_short, w_missing | n_missing)
        wvmr = (calibration_constants[mode] * water / nitrogen * transmission_ratio).where(valid)
        random_relative = _ratio_random_relative(water, nitrogen, water_u, nitrogen_u, valid)
        calibration_relative_uncertainty = (
            config.calibration_relative_uncertainty[mode] if calibrated else 0.0
        )
        systematic_relative = np.sqrt(
            calibration_relative_uncertainty**2
            + config.transmission_relative_uncertainty**2
            + config.overlap_ratio_relative_uncertainty**2
        )
        if not calibrated:
            qa = qa | np.uint16(16)
        outputs.append(wvmr)
        random_rows.append(abs(wvmr) * random_relative)
        systematic_rows.append(abs(wvmr) * systematic_relative)
        combined_rows.append(abs(wvmr) * np.sqrt(random_relative**2 + systematic_relative**2))
        qa_rows.append(qa)
    mode_coord = xr.DataArray(list(MODES), dims="mode", name="mode")
    result = xr.Dataset(
        {
            "water_vapor_mixing_ratio": xr.concat(outputs, mode_coord).transpose("altitude", "time", "mode"),
            "water_vapor_mixing_ratio_random_uncertainty": xr.concat(random_rows, mode_coord).transpose("altitude", "time", "mode"),
            "water_vapor_mixing_ratio_systematic_uncertainty": xr.concat(systematic_rows, mode_coord).transpose("altitude", "time", "mode"),
            "water_vapor_mixing_ratio_combined_uncertainty": xr.concat(combined_rows, mode_coord).transpose("altitude", "time", "mode"),
            "water_vapor_mixing_ratio_quality_flag": xr.concat(qa_rows, mode_coord).transpose("altitude", "time", "mode"),
        }
    )
    product_units = "g kg-1" if calibrated else "1"
    for name in result.data_vars:
        result[name].attrs["units"] = "1" if name.endswith("quality_flag") else product_units
    result["water_vapor_mixing_ratio_quality_flag"].attrs.update(
        {
            "flag_masks": "1,2,4,8,16,32,64",
            "flag_meanings": "nonfinite_input nonpositive_water_vapor nonpositive_nitrogen low_snr uncalibrated missing_uncertainty insufficient_samples",
        }
    )
    result.attrs["wvmr_equation"] = "w=K*(P_408/P_387)*(T_387/T_408)"
    result.attrs["wvmr_calibrated"] = str(bool(calibrated))
    result.attrs["wvmr_calibration_status"] = "calibrated" if calibrated else "uncalibrated signal ratio"
    result.attrs["wvmr_calibration_constants"] = ",".join(
        f"{mode}:{calibration_constants[mode]:.12g}" for mode in MODES
    )
    if not calibrated:
        result["water_vapor_mixing_ratio"].attrs["warning"] = (
            "No usable sonde or external calibration constant was available; "
            "values are differential-transmission-corrected Raman signal ratios, not absolute WVMR."
        )
    return result


def assemble_l1b(l1a: xr.Dataset, fluorescence: xr.Dataset, wvmr: xr.Dataset) -> xr.Dataset:
    """Merge retrieval products with signal, uncertainty, and atmosphere fields."""
    l1a_names = [
        name
        for name in (
            "lidar_signal",
            "lidar_signal_absolute_uncertainty",
            "lidar_signal_relative_uncertainty",
            "range_corrected_signal",
            "range_corrected_signal_absolute_uncertainty",
            "range_corrected_signal_relative_uncertainty",
            "acquisition_time",
            "molecular_number_density",
            "molecular_transmission",
            "temperature",
            "pressure",
        )
        if name in l1a
    ]
    result = xr.merge([l1a[l1a_names], fluorescence, wvmr], compat="no_conflicts")
    result.attrs.update(l1a.attrs)
    result.attrs.update(
        {
            "processing_level": "L1b",
            "product_scope": "fluorescence backscatter coefficient and water-vapor mixing ratio",
            "selected_channel_ids": ",".join(map(str, l1a.channel.values.astype(int))),
            "channel_filename_tag": channel_tag(l1a.channel.values.astype(int)),
        }
    )
    return result


def build_output_path(output_directory, level, campaign, dataset: xr.Dataset, *, suffix="inelastic") -> Path:
    """Construct an output path containing the selected channel IDs."""
    times = pd.to_datetime(dataset.time.values)
    if times.size == 0:
        raise ValueError("Cannot construct an output filename for an empty time coordinate.")
    stamp = lambda value: pd.Timestamp(value).strftime("%Y%m%dT%H%M%S")
    tag = dataset.attrs.get("channel_filename_tag") or channel_tag(dataset.channel.values)
    return Path(output_directory) / f"{level}_{tag}_{suffix}_{campaign}_{stamp(times[0])}_to_{stamp(times[-1])}.nc"


def safe_write_netcdf(dataset: xr.Dataset, path, *, overwrite=False, compression_level=5) -> Path:
    """Write NetCDF atomically and refuse replacement unless explicitly enabled."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {destination}")
    encoding = {
        name: {"zlib": True, "complevel": int(compression_level)}
        for name, variable in dataset.data_vars.items()
        if np.issubdtype(variable.dtype, np.number)
    }
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.stem}.", suffix=".tmp.nc", dir=destination.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
        dataset.to_netcdf(temporary, mode="w", encoding=encoding)
        os.replace(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return destination
