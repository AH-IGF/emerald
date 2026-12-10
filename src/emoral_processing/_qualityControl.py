"""General quality-control utilities for EMORAL L1a data.

The functions in this module operate on :class:`xarray.DataArray` objects and
preserve their dimensions and coordinates.  They are suitable for L1a signals,
derived time series such as ABLH, and other time-resolved products.

Design principles
-----------------
* A QC mask is always boolean and ``True`` always means *accepted*.
* Raw input is never modified in place.
* Rejection reasons are retained in a bitwise integer ``qc_flag``.
* Coordinate and dimension problems raise early, descriptive exceptions.
* Individual checks can be called separately, while ``mandatory_qc_check`` and
  ``full_qc_check`` provide staged orchestration.

The temporal checks work independently along ``time_dim`` and vectorize over
all remaining dimensions, including altitude and channel.  Thresholds must be
chosen for the physical variable being checked; defaults are deliberately
conservative and are not universal scientific limits.
"""

from __future__ import annotations

from enum import IntFlag
from functools import reduce
from typing import Any, Mapping, Sequence

import numpy as np
import xarray as xr


class QCFlag(IntFlag):
    """Bit values used by :func:`mandatory_qc_check` and :func:`full_qc_check`."""

    ACCEPTED = 0
    NONFINITE = 1
    BELOW_MINIMUM = 2
    ABOVE_MAXIMUM = 4
    ISOLATED_SPIKE = 8
    ROLLING_MAD_OUTLIER = 16
    REVERSING_RATE = 32


QC_FLAG_MEANINGS: dict[int, str] = {
    int(QCFlag.NONFINITE): "nonfinite",
    int(QCFlag.BELOW_MINIMUM): "below_minimum",
    int(QCFlag.ABOVE_MAXIMUM): "above_maximum",
    int(QCFlag.ISOLATED_SPIKE): "isolated_spike",
    int(QCFlag.ROLLING_MAD_OUTLIER): "rolling_mad_outlier",
    int(QCFlag.REVERSING_RATE): "reversing_rate",
}


def input_requirement_report(
    data: xr.DataArray,
    *,
    required_dims: Sequence[str] = ("time", "altitude"),
    time_dim: str = "time",
    altitude_dim: str = "altitude",
) -> dict[str, bool]:
    """Return a non-raising report of the core input requirements.

    This helper is useful in notebooks and tests when callers want to inspect
    failures before invoking :func:`validate_qc_input`.

    Parameters
    ----------
    data:
        Candidate DataArray.
    required_dims:
        Dimensions that must be present.  Extra dimensions are allowed.
    time_dim, altitude_dim:
        Names of the temporal and vertical dimensions.

    Returns
    -------
    dict[str, bool]
        One boolean per requirement. ``all(report.values())`` is ``True`` only
        when the input meets every requirement.
    """
    is_dataarray = isinstance(data, xr.DataArray)
    if not is_dataarray:
        return {
            "is_dataarray": False,
            "numeric_data": False,
            "required_dimensions": False,
            "nonempty_dimensions": False,
            "dimension_coordinates": False,
            "unique_coordinates": False,
            "increasing_coordinates": False,
            "finite_altitude_coordinate": False,
        }

    required_dims = tuple(required_dims)
    dimensions_present = all(dim in data.dims for dim in required_dims)
    nonempty = dimensions_present and all(data.sizes[dim] > 0 for dim in required_dims)
    coordinates_present = dimensions_present and all(
        dim in data.coords
        and data.coords[dim].ndim == 1
        and data.coords[dim].dims == (dim,)
        for dim in required_dims
    )

    unique = False
    increasing = False
    if coordinates_present:
        unique = all(data.indexes[dim].is_unique for dim in required_dims)
        increasing = all(data.indexes[dim].is_monotonic_increasing for dim in required_dims)

    finite_altitude = False
    if altitude_dim in data.coords and data.coords[altitude_dim].ndim == 1:
        try:
            altitude = np.asarray(data.coords[altitude_dim].values, dtype=float)
            finite_altitude = bool(np.all(np.isfinite(altitude)))
        except (TypeError, ValueError):
            finite_altitude = False

    return {
        "is_dataarray": True,
        "numeric_data": bool(np.issubdtype(data.dtype, np.number)),
        "required_dimensions": dimensions_present,
        "nonempty_dimensions": nonempty,
        "dimension_coordinates": coordinates_present,
        "unique_coordinates": unique,
        "increasing_coordinates": increasing,
        "finite_altitude_coordinate": finite_altitude,
    }


def validate_qc_input(
    data: xr.DataArray,
    *,
    required_dims: Sequence[str] = ("time", "altitude"),
    time_dim: str = "time",
    altitude_dim: str = "altitude",
) -> xr.DataArray:
    """Validate a DataArray before QC and return it unchanged.

    Extra dimensions such as ``channel`` are allowed.  Time and altitude must
    be one-dimensional, unique, and increasing.  The function does not sort or
    deduplicate automatically because either operation can conceal an upstream
    L1a processing problem.

    Raises
    ------
    TypeError
        If ``data`` is not a numeric DataArray.
    ValueError
        If required dimensions or valid coordinates are missing, empty,
        duplicated, non-monotonic, or the altitude coordinate is non-finite.
    """
    report = input_requirement_report(
        data,
        required_dims=required_dims,
        time_dim=time_dim,
        altitude_dim=altitude_dim,
    )
    if not report["is_dataarray"]:
        raise TypeError(f"data must be an xarray.DataArray, got {type(data).__name__}")
    if not report["numeric_data"]:
        raise TypeError(f"data must have a numeric dtype, got {data.dtype}")
    if not report["required_dimensions"]:
        missing = [dim for dim in required_dims if dim not in data.dims]
        raise ValueError(f"required dimensions are missing: {missing}; received {data.dims}")
    if not report["nonempty_dimensions"]:
        raise ValueError("required dimensions must contain at least one sample")
    if not report["dimension_coordinates"]:
        raise ValueError(
            "every required dimension must have a one-dimensional coordinate "
            "with the same name"
        )
    if not report["unique_coordinates"]:
        raise ValueError("required coordinates must be unique; duplicates were found")
    if not report["increasing_coordinates"]:
        raise ValueError(
            "required coordinates must be monotonically increasing; sort the "
            "input explicitly before QC"
        )
    if altitude_dim in required_dims and not report["finite_altitude_coordinate"]:
        raise ValueError(f"coordinate {altitude_dim!r} must contain finite numeric values")
    return data


def finite_qc_mask(data: xr.DataArray) -> xr.DataArray:
    """Return ``True`` where data values are finite."""
    if not isinstance(data, xr.DataArray):
        raise TypeError("data must be an xarray.DataArray")
    mask = np.isfinite(data).astype(bool).rename("finite_qc_mask")
    mask.attrs.update(
        long_name="Finite-value quality-control mask",
        mask_semantics="True means accepted",
    )
    return mask


def value_range_qc_mask(
    data: xr.DataArray,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> xr.DataArray:
    """Return a mask accepting values inside optional inclusive limits."""
    if not isinstance(data, xr.DataArray):
        raise TypeError("data must be an xarray.DataArray")
    if minimum is not None and not np.isfinite(minimum):
        raise ValueError("minimum must be finite or None")
    if maximum is not None and not np.isfinite(maximum):
        raise ValueError("maximum must be finite or None")
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError("minimum must not exceed maximum")

    mask = xr.ones_like(data, dtype=bool)
    if minimum is not None:
        mask = mask & (data >= float(minimum))
    if maximum is not None:
        mask = mask & (data <= float(maximum))
    mask = mask.fillna(False).astype(bool).rename("value_range_qc_mask")
    mask.attrs.update(
        long_name="Inclusive physical-value range quality-control mask",
        mask_semantics="True means accepted",
        minimum="None" if minimum is None else float(minimum),
        maximum="None" if maximum is None else float(maximum),
    )
    return mask


def isolated_spike_qc_mask(
    data: xr.DataArray,
    *,
    threshold: float,
    neighbour_tolerance: float,
    time_dim: str = "time",
) -> xr.DataArray:
    """Reject one-sample excursions whose two neighbours agree.

    A point is rejected only if it is farther than ``threshold`` from both
    neighbours while those neighbours differ by no more than
    ``neighbour_tolerance``. Sustained steps are therefore retained.
    """
    _validate_temporal_parameters(data, time_dim=time_dim)
    _validate_nonnegative_scalar(threshold, "threshold")
    _validate_nonnegative_scalar(neighbour_tolerance, "neighbour_tolerance")
    previous = data.shift({time_dim: 1})
    following = data.shift({time_dim: -1})
    rejected = (
        np.isfinite(previous)
        & np.isfinite(data)
        & np.isfinite(following)
        & (abs(data - previous) > float(threshold))
        & (abs(data - following) > float(threshold))
        & (abs(previous - following) <= float(neighbour_tolerance))
    )
    mask = (~rejected).fillna(True).astype(bool).rename("isolated_spike_qc_mask")
    mask.attrs.update(
        long_name="Isolated-spike quality-control mask",
        mask_semantics="True means accepted",
        threshold=float(threshold),
        neighbour_tolerance=float(neighbour_tolerance),
        time_dimension=time_dim,
    )
    return mask


def rolling_mad_qc_mask(
    data: xr.DataArray,
    *,
    window: int = 11,
    mad_factor: float = 5.0,
    absolute_deviation: float = 0.0,
    min_periods: int | None = None,
    time_dim: str = "time",
) -> xr.DataArray:
    """Reject local outliers using a rolling median and robust MAD scale."""
    _validate_temporal_parameters(data, time_dim=time_dim)
    if not isinstance(window, (int, np.integer)) or isinstance(window, bool):
        raise TypeError("window must be an odd integer >= 3")
    if window < 3 or window % 2 == 0:
        raise ValueError("window must be an odd integer >= 3")
    _validate_nonnegative_scalar(mad_factor, "mad_factor")
    _validate_nonnegative_scalar(absolute_deviation, "absolute_deviation")
    if min_periods is None:
        min_periods = max(3, window // 2)
    if not isinstance(min_periods, (int, np.integer)) or not 1 <= min_periods <= window:
        raise ValueError("min_periods must be an integer between 1 and window")

    local_median = data.rolling(
        {time_dim: window}, center=True, min_periods=int(min_periods)
    ).median()
    residual = abs(data - local_median)
    local_mad = residual.rolling(
        {time_dim: window}, center=True, min_periods=int(min_periods)
    ).median()
    adaptive_limit = xr.where(
        np.isfinite(local_mad),
        np.maximum(
            float(absolute_deviation),
            float(mad_factor) * 1.4826 * local_mad,
        ),
        float(absolute_deviation),
    )
    rejected = np.isfinite(data) & np.isfinite(local_median) & (residual > adaptive_limit)
    mask = (~rejected).fillna(True).astype(bool).rename("rolling_mad_qc_mask")
    mask.attrs.update(
        long_name="Rolling median absolute-deviation quality-control mask",
        mask_semantics="True means accepted",
        window=int(window),
        mad_factor=float(mad_factor),
        absolute_deviation=float(absolute_deviation),
        time_dimension=time_dim,
    )
    return mask


def reversing_rate_qc_mask(
    data: xr.DataArray,
    *,
    maximum_rate_per_minute: float,
    time_dim: str = "time",
) -> xr.DataArray:
    """Reject rapid changes that immediately reverse at the next sample.

    The coordinate along ``time_dim`` must be datetime-like. A rapid sustained
    step is retained; only a point with excessive incoming and outgoing rates
    is rejected.
    """
    _validate_temporal_parameters(data, time_dim=time_dim)
    _validate_nonnegative_scalar(maximum_rate_per_minute, "maximum_rate_per_minute")
    time_values = np.asarray(data[time_dim].values)
    if not np.issubdtype(time_values.dtype, np.datetime64):
        raise TypeError(
            f"{time_dim!r} must be datetime-like for a per-minute rate check"
        )
    if data.sizes[time_dim] < 3:
        return xr.ones_like(data, dtype=bool).rename("reversing_rate_qc_mask")

    elapsed = np.diff(time_values) / np.timedelta64(1, "m")
    if np.any(~np.isfinite(elapsed)) or np.any(elapsed <= 0):
        raise ValueError("time spacing must be finite and strictly positive")
    elapsed_da = xr.DataArray(
        elapsed,
        dims=(time_dim,),
        coords={time_dim: data[time_dim].isel({time_dim: slice(1, None)})},
    )
    backward_rate = abs(data.diff(time_dim)) / elapsed_da
    backward_rate = backward_rate.reindex({time_dim: data[time_dim]})
    forward_rate = backward_rate.shift({time_dim: -1})
    rejected = (
        np.isfinite(backward_rate)
        & np.isfinite(forward_rate)
        & (backward_rate > float(maximum_rate_per_minute))
        & (forward_rate > float(maximum_rate_per_minute))
    )
    mask = (~rejected).fillna(True).astype(bool).rename("reversing_rate_qc_mask")
    mask.attrs.update(
        long_name="Reversing rate-of-change quality-control mask",
        mask_semantics="True means accepted",
        maximum_rate_per_minute=float(maximum_rate_per_minute),
        time_dimension=time_dim,
    )
    return mask


def combine_qc_masks(*masks: xr.DataArray, name: str = "qc_mask") -> xr.DataArray:
    """Combine one or more compatible acceptance masks with logical AND."""
    if not masks:
        raise ValueError("at least one QC mask is required")
    if not all(isinstance(mask, xr.DataArray) for mask in masks):
        raise TypeError("every mask must be an xarray.DataArray")
    aligned = xr.align(*masks, join="exact", copy=False)
    boolean_masks = [mask.fillna(False).astype(bool) for mask in aligned]
    combined = reduce(lambda left, right: left & right, boolean_masks)
    combined = combined.rename(name)
    combined.attrs.update(
        long_name="Combined quality-control acceptance mask",
        mask_semantics="True means accepted",
    )
    return combined


def apply_qc_mask(
    data: xr.DataArray,
    qc_mask: xr.DataArray,
    *,
    name: str | None = None,
) -> xr.DataArray:
    """Return a copy of ``data`` with rejected values replaced by NaN."""
    if not isinstance(data, xr.DataArray) or not isinstance(qc_mask, xr.DataArray):
        raise TypeError("data and qc_mask must be xarray.DataArray objects")
    data_aligned, mask_aligned = xr.align(data, qc_mask, join="exact", copy=False)
    result = data_aligned.where(mask_aligned.fillna(False).astype(bool))
    result.name = name or (f"{data.name}_qc" if data.name else "data_qc")
    result.attrs.update(data.attrs)
    result.attrs["quality_control_applied"] = True
    return result


def mandatory_qc_check(
    data: xr.DataArray,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    required_dims: Sequence[str] = ("time", "altitude"),
    time_dim: str = "time",
    altitude_dim: str = "altitude",
) -> xr.Dataset:
    """Run mandatory structural, finite-value, and physical-range QC.

    Returns a Dataset containing the untouched ``data_raw``, filtered
    ``data_qc``, boolean ``qc_mask``, and bitwise ``qc_flag``.
    """
    validate_qc_input(
        data,
        required_dims=required_dims,
        time_dim=time_dim,
        altitude_dim=altitude_dim,
    )
    finite = finite_qc_mask(data)
    in_range = value_range_qc_mask(data, minimum=minimum, maximum=maximum)
    mask = combine_qc_masks(finite, in_range)
    flag = xr.zeros_like(data, dtype=np.uint16)
    flag = xr.where(~finite, flag | np.uint16(QCFlag.NONFINITE), flag)
    if minimum is not None:
        flag = xr.where(
            np.isfinite(data) & (data < float(minimum)),
            flag | np.uint16(QCFlag.BELOW_MINIMUM),
            flag,
        )
    if maximum is not None:
        flag = xr.where(
            np.isfinite(data) & (data > float(maximum)),
            flag | np.uint16(QCFlag.ABOVE_MAXIMUM),
            flag,
        )
    return _build_qc_result(data, mask, flag, stage="mandatory")


def full_qc_check(
    data: xr.DataArray,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    spike_threshold: float | None = None,
    neighbour_tolerance: float = 0.0,
    rolling_window: int | None = None,
    mad_factor: float = 5.0,
    absolute_deviation: float = 0.0,
    maximum_rate_per_minute: float | None = None,
    required_dims: Sequence[str] = ("time", "altitude"),
    time_dim: str = "time",
    altitude_dim: str = "altitude",
) -> xr.Dataset:
    """Run mandatory QC plus selected temporal plausibility checks.

    Temporal checks are opt-in. Pass a non-``None`` threshold/window to enable
    the corresponding check. This prevents inappropriate defaults from
    over-filtering variables with different units or natural variability.
    """
    result = mandatory_qc_check(
        data,
        minimum=minimum,
        maximum=maximum,
        required_dims=required_dims,
        time_dim=time_dim,
        altitude_dim=altitude_dim,
    )
    mask = result["qc_mask"]
    flag = result["qc_flag"].astype(np.uint16)

    if spike_threshold is not None:
        spike_mask = isolated_spike_qc_mask(
            data,
            threshold=spike_threshold,
            neighbour_tolerance=neighbour_tolerance,
            time_dim=time_dim,
        )
        mask = combine_qc_masks(mask, spike_mask)
        flag = xr.where(
            ~spike_mask,
            flag | np.uint16(QCFlag.ISOLATED_SPIKE),
            flag,
        )

    if rolling_window is not None:
        mad_mask = rolling_mad_qc_mask(
            data,
            window=rolling_window,
            mad_factor=mad_factor,
            absolute_deviation=absolute_deviation,
            time_dim=time_dim,
        )
        mask = combine_qc_masks(mask, mad_mask)
        flag = xr.where(
            ~mad_mask,
            flag | np.uint16(QCFlag.ROLLING_MAD_OUTLIER),
            flag,
        )

    if maximum_rate_per_minute is not None:
        rate_mask = reversing_rate_qc_mask(
            data,
            maximum_rate_per_minute=maximum_rate_per_minute,
            time_dim=time_dim,
        )
        mask = combine_qc_masks(mask, rate_mask)
        flag = xr.where(
            ~rate_mask,
            flag | np.uint16(QCFlag.REVERSING_RATE),
            flag,
        )

    return _build_qc_result(data, mask, flag, stage="full")


def mandatory_qc_dataset(
    dataset: xr.Dataset,
    variable_options: Mapping[str, Mapping[str, Any]],
    **common_options: Any,
) -> xr.Dataset:
    """Apply :func:`mandatory_qc_check` to selected Dataset variables.

    ``variable_options`` maps each variable name to its variable-specific
    keyword arguments, for example ``{"signal": {"minimum": 0}}``.
    Common options such as dimension names may be supplied separately.
    """
    return _qc_dataset(
        dataset,
        variable_options,
        checker=mandatory_qc_check,
        common_options=common_options,
    )


def full_qc_dataset(
    dataset: xr.Dataset,
    variable_options: Mapping[str, Mapping[str, Any]],
    **common_options: Any,
) -> xr.Dataset:
    """Apply :func:`full_qc_check` independently to selected variables."""
    return _qc_dataset(
        dataset,
        variable_options,
        checker=full_qc_check,
        common_options=common_options,
    )


def _qc_dataset(
    dataset: xr.Dataset,
    variable_options: Mapping[str, Mapping[str, Any]],
    *,
    checker,
    common_options: Mapping[str, Any],
) -> xr.Dataset:
    if not isinstance(dataset, xr.Dataset):
        raise TypeError("dataset must be an xarray.Dataset")
    if not variable_options:
        raise ValueError("variable_options must identify at least one variable")
    missing = [name for name in variable_options if name not in dataset.data_vars]
    if missing:
        raise KeyError(f"variables not found in dataset: {missing}")

    output = dataset.copy()
    for variable, options in variable_options.items():
        kwargs = dict(common_options)
        kwargs.update(dict(options))
        result = checker(dataset[variable], **kwargs)
        output[f"{variable}_qc"] = result["data_qc"]
        output[f"{variable}_qc_mask"] = result["qc_mask"]
        output[f"{variable}_qc_flag"] = result["qc_flag"]
    output.attrs.update(dataset.attrs)
    output.attrs["quality_control_variables"] = " ".join(variable_options)
    return output


def _build_qc_result(
    data: xr.DataArray,
    mask: xr.DataArray,
    flag: xr.DataArray,
    *,
    stage: str,
) -> xr.Dataset:
    mask = mask.fillna(False).astype(bool).rename("qc_mask")
    flag = flag.fillna(np.uint16(QCFlag.NONFINITE)).astype(np.uint16).rename("qc_flag")
    flag.attrs.update(
        long_name="Quality-control rejection bitmask",
        flag_masks=np.asarray(sorted(QC_FLAG_MEANINGS), dtype=np.uint16),
        flag_meanings=" ".join(QC_FLAG_MEANINGS[value] for value in sorted(QC_FLAG_MEANINGS)),
    )
    mask.attrs.update(
        long_name="Combined quality-control acceptance mask",
        mask_semantics="True means accepted",
    )
    raw = data.rename("data_raw")
    filtered = apply_qc_mask(data, mask, name="data_qc")
    result = xr.Dataset(
        {"data_raw": raw, "data_qc": filtered, "qc_mask": mask, "qc_flag": flag}
    )
    result.attrs.update(
        quality_control_stage=stage,
        quality_control_mask_semantics="True means accepted",
    )
    return result


def _validate_temporal_parameters(data: xr.DataArray, *, time_dim: str) -> None:
    if not isinstance(data, xr.DataArray):
        raise TypeError("data must be an xarray.DataArray")
    if time_dim not in data.dims:
        raise ValueError(f"time dimension {time_dim!r} is not present in {data.dims}")
    if time_dim not in data.coords or data[time_dim].dims != (time_dim,):
        raise ValueError(f"{time_dim!r} must have a one-dimensional coordinate")
    if not data.indexes[time_dim].is_unique:
        raise ValueError(f"{time_dim!r} coordinate must be unique")
    if not data.indexes[time_dim].is_monotonic_increasing:
        raise ValueError(f"{time_dim!r} coordinate must be increasing")


def _validate_nonnegative_scalar(value: float, name: str) -> None:
    if not np.isscalar(value) or not np.isfinite(value) or float(value) < 0:
        raise ValueError(f"{name} must be a finite non-negative scalar")


__all__ = [
    "QCFlag",
    "QC_FLAG_MEANINGS",
    "input_requirement_report",
    "validate_qc_input",
    "finite_qc_mask",
    "value_range_qc_mask",
    "isolated_spike_qc_mask",
    "rolling_mad_qc_mask",
    "reversing_rate_qc_mask",
    "combine_qc_masks",
    "apply_qc_mask",
    "mandatory_qc_check",
    "full_qc_check",
    "mandatory_qc_dataset",
    "full_qc_dataset",
]


# ---------------------------------------------------------------------------
# COMMENTED USAGE EXAMPLES
# ---------------------------------------------------------------------------
# from emoral_processing._qualityControl import (
#     validate_qc_input,
#     isolated_spike_qc_mask,
#     mandatory_qc_check,
#     full_qc_check,
#     full_qc_dataset,
# )
#
# # 1. Validate one L1a DataArray before processing.
# signal = ds_l1a["range_corrected_signal"].sel(channel=4)
# validate_qc_input(signal)
#
# # 2. Run only one individual check.
# spike_mask = isolated_spike_qc_mask(
#     signal,
#     threshold=3.5e5,
#     neighbour_tolerance=1.5e5,
# )
# signal_without_spikes = signal.where(spike_mask)
#
# # 3. Mandatory QC: structure, finite values, and physical limits.
# mandatory = mandatory_qc_check(signal, minimum=0.0, maximum=1.0e8)
# clean_signal = mandatory["data_qc"]
# rejection_reasons = mandatory["qc_flag"]
#
# # 4. Full staged QC. Temporal checks are enabled explicitly.
# full = full_qc_check(
#     signal,
#     minimum=0.0,
#     maximum=1.0e8,
#     spike_threshold=3.5e5,
#     neighbour_tolerance=1.5e5,
#     rolling_window=11,
#     mad_factor=5.0,
#     absolute_deviation=3.0e5,
#     maximum_rate_per_minute=1.0e5,
# )
# full["data_qc"].plot()
#
# # 5. Apply different thresholds to several L1a variables.
# ds_qc = full_qc_dataset(
#     ds_l1a,
#     {
#         "range_corrected_signal": {
#             "minimum": 0.0,
#             "spike_threshold": 3.5e5,
#             "neighbour_tolerance": 1.5e5,
#             "rolling_window": 11,
#             "absolute_deviation": 3.0e5,
#         },
#         "signal": {
#             "minimum": 0.0,
#             "rolling_window": 11,
#             "absolute_deviation": 1.0e4,
#         },
#     },
# )


# Source-preserving helpers extracted from the raw preprocessing notebook.

def raw_notebook_clean_photon_counting_signal(dataset: xr.Dataset, max_value: float, variable: str='range_corrected_signal', pc_channels=(1, 2, 3, 6, 8, 10, 12, 14, 16), inplace: bool=False, verbose: bool=True):
    import numpy as np
    import pandas as pd
    import xarray as xr
    '\n    Remove unrealistically large values from photon-counting channels.\n\n    Values larger than ``max_value`` are replaced with NaN only in the\n    specified photon-counting channels. Analog channels are left unchanged.\n\n    Parameters\n    ----------\n    dataset : xr.Dataset\n        Input lidar dataset.\n\n    max_value : float\n        Maximum acceptable value. Values above this threshold are replaced\n        with NaN.\n\n    variable : str, optional\n        Variable to clean.\n        Default: "range_corrected_signal".\n\n    pc_channels : sequence of int, optional\n        Channel IDs corresponding to photon-counting channels.\n        Default: (1, 2, 3, 6, 8, 10, 12, 14, 16).\n\n    inplace : bool, optional\n        If False, return a copy of the dataset.\n        If True, modify the supplied dataset.\n        Default: False.\n\n    verbose : bool, optional\n        Print QC information.\n        Default: True.\n\n    Returns\n    -------\n    dataset_clean : xr.Dataset\n        Dataset containing the cleaned signal.\n\n    qc_report : pd.DataFrame\n        QC summary for each photon-counting channel.\n    '
    if not isinstance(dataset, xr.Dataset):
        raise TypeError(f"'dataset' must be an xarray.Dataset, got {type(dataset).__name__}.")
    if variable not in dataset.data_vars:
        raise KeyError(f"Variable '{variable}' not found in dataset.\nAvailable variables: {list(dataset.data_vars)}")
    signal = dataset[variable]
    if 'channel' not in signal.dims:
        raise ValueError(f"Variable '{variable}' does not contain a 'channel' dimension.\nCurrent dimensions: {signal.dims}")
    if 'channel' not in dataset.coords:
        raise ValueError("Dataset does not contain a 'channel' coordinate.")
    if not np.isscalar(max_value):
        raise TypeError("'max_value' must be a scalar.")
    if not np.isfinite(max_value):
        raise ValueError("'max_value' must be finite.")
    if max_value <= 0:
        raise ValueError("'max_value' should be larger than zero.")
    available_channels = np.asarray(dataset['channel'].values)
    requested_pc = np.asarray(pc_channels)
    valid_pc = requested_pc[np.isin(requested_pc, available_channels)]
    missing_pc = requested_pc[~np.isin(requested_pc, available_channels)]
    if len(valid_pc) == 0:
        raise ValueError('None of the specified photon-counting channels exist in the dataset.')
    if verbose and len(missing_pc) > 0:
        print(f'Warning: the following photon-counting channels were not found and will be ignored: {missing_pc.tolist()}')
    is_pc = dataset['channel'].isin(valid_pc)
    too_large = signal > max_value
    bad = is_pc & too_large
    reduce_dims = [dim for dim in signal.dims if dim != 'channel']
    n_bad_channel = bad.sum(dim=reduce_dims)
    n_total_channel = signal.notnull().sum(dim=reduce_dims)
    fraction_bad = xr.where(n_total_channel > 0, n_bad_channel / n_total_channel, np.nan)
    report = pd.DataFrame({'channel': valid_pc})
    report['n_removed'] = [int(n_bad_channel.sel(channel=ch).item()) for ch in valid_pc]
    report['n_valid_before'] = [int(n_total_channel.sel(channel=ch).item()) for ch in valid_pc]
    report['fraction_removed'] = [float(fraction_bad.sel(channel=ch).item()) for ch in valid_pc]
    report['percent_removed'] = report['fraction_removed'] * 100
    cleaned_signal = signal.where(~bad)
    if inplace:
        dataset_clean = dataset
    else:
        dataset_clean = dataset.copy()
    dataset_clean[variable] = cleaned_signal
    total_removed = int(bad.sum().item())
    remaining_bad = (is_pc & (dataset_clean[variable] > max_value)).sum()
    remaining_bad = int(remaining_bad.item())
    if remaining_bad != 0:
        raise RuntimeError(f'QC failed: {remaining_bad} values above {max_value} remain after cleaning.')
    if verbose:
        print(f'Variable cleaned : {variable}')
        print(f'PC channels      : {valid_pc.tolist()}')
        print(f'Upper threshold  : {max_value:g}')
        print(f'Values replaced  : {total_removed}')
        if total_removed == 0:
            print('No values exceeded the specified threshold.')
        print('\nRemoved values per channel:')
        print(report[['channel', 'n_removed', 'n_valid_before', 'percent_removed']].to_string(index=False))
    return (dataset_clean, report)

