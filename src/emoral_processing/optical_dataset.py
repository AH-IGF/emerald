"""Adapters for already-open optical datasets; no file loading.

Package APIs require explicit mappings, correction factors and altitude dimension.
Selections use coordinate labels. Reductions, optional fields, inclusive time
filtering and calibration validity retain the notebook's established behavior.
"""
import numpy as np
from collections.abc import Mapping
from .optical_retrieval import validate_altitude, combine_polarized_elastic_rcs

def inspect_dataset(dataset):
    """Print a compact inventory for building DATASET_MAP."""
    print("Dimensions:")
    for name, size in dataset.sizes.items():
        print(f"  {name}: {size}")

    print("\nCoordinates:")
    for name, coordinate in dataset.coords.items():
        preview = np.asarray(coordinate.values).reshape(-1)[:12]
        units = coordinate.attrs.get("units", "not stated")
        print(f"  {name}: dims={coordinate.dims}, units={units}, values={preview}")

    print("\nData variables:")
    for name, variable in dataset.data_vars.items():
        units = variable.attrs.get("units", "not stated")
        print(f"  {name}: dims={variable.dims}, shape={variable.shape}, units={units}")



def select_dataset_time_period(
    dataset,
    time_coordinate="time",
    start_time=None,
    end_time=None,
):
    """
    Select an inclusive time interval before averaging and optical retrieval.

    Set both start_time and end_time to None to keep every available time bin.
    Either boundary may be used alone for an open-ended interval.
    ISO strings such as "2024-10-17T18:00:00" are recommended.
    """
    if start_time is None and end_time is None:
        return dataset
    if time_coordinate not in dataset.coords and time_coordinate not in dataset.dims:
        raise KeyError(
            f"Time coordinate '{time_coordinate}' was not found in the dataset"
        )
    if start_time is not None and end_time is not None:
        if np.datetime64(start_time) > np.datetime64(end_time):
            raise ValueError("START_TIME must be earlier than or equal to END_TIME")

    selected = dataset.sel({time_coordinate: slice(start_time, end_time)})
    if selected.sizes.get(time_coordinate, 0) == 0:
        raise ValueError(
            f"The selected interval [{start_time}, {end_time}] contains no data"
        )
    return selected


REQUIRED_MAP_KEYS = ('altitude_m', 'elastic_parallel_rcs', 'elastic_cross_rcs', 'raman_rcs', 'raman_uncertainty', 'reference_number_density', 'beta_molecular_elastic', 'alpha_molecular_elastic', 'alpha_molecular_raman', 'overlap_complete', 'cloud_mask')

def build_dataset_mapping(wavelength, dataset_mapping, channel_mapping, molecular_mapping, channel_coordinate='channel'):
    """Combine editable templates using coordinate labels, without changing them.

    Set channel_coordinate to the dataset's actual name: channel or channels.
    Other selectors (for example track) and all reductions/scales are retained.
    An unmapped uncertainty or volume ratio stays optional (None).
    """
    from copy import deepcopy
    if wavelength not in channel_mapping or wavelength not in molecular_mapping:
        raise ValueError(f'No mapping configured for wavelength {wavelength}')
    if channel_coordinate not in ('channel', 'channels'):
        raise ValueError("channel_coordinate must be 'channel' or 'channels'")
    result = deepcopy(dataset_mapping)
    for key, selectors in channel_mapping[wavelength].items():
        entry = result[key]
        selection = entry.setdefault('select', {})
        selection.pop('channel', None)
        selection.pop('channels', None)
        selection[channel_coordinate] = selectors['channel']
    for key, label in molecular_mapping[wavelength].items():
        result[key].setdefault('select', {})['wavelength'] = label
    return result

def _get_dataset_field(dataset, variable_name, map_key):
    if variable_name in dataset:
        return dataset[variable_name]
    if variable_name in dataset.coords:
        return dataset.coords[variable_name]
    raise KeyError(f"DATASET_MAP['{map_key}']: variable '{variable_name}' was not found")

def _apply_map_entry(dataset, map_key, specification, altitude_size=None, *, altitude_dimension: str):
    if '_cached_profile' in specification:
        return specification['_cached_profile']
    variable_name = specification.get('variable')
    if variable_name is None:
        if 'default' not in specification:
            return None
        if altitude_size is None:
            raise ValueError(f"DATASET_MAP['{map_key}'] needs altitude_size for its default")
        return np.full(altitude_size, specification['default'])
    data = _get_dataset_field(dataset, variable_name, map_key)
    if specification.get('_positions'):
        data = data.isel(specification['_positions'])
    for coordinate, value in specification.get('select', {}).items():
        if value is None:
            raise ValueError(f"DATASET_MAP['{map_key}']['select']['{coordinate}'] is still None")
        if coordinate not in data.coords and coordinate not in data.dims:
            raise KeyError(f"DATASET_MAP['{map_key}']: selector '{coordinate}' is not available for '{variable_name}'")
        try:
            data = data.sel({coordinate: value})
        except KeyError as error:
            available = np.asarray(data[coordinate].values).reshape(-1)[:30]
            raise KeyError(f"DATASET_MAP['{map_key}']: value {value!r} is unavailable for '{coordinate}'. Available values include {available}") from error
    for dimension, method in specification.get('reduce', {}).items():
        if dimension not in data.dims:
            continue
        if method == 'mean':
            data = data.mean(dimension, skipna=True)
        elif method == 'all':
            data = data.astype(bool).all(dimension)
        elif method == 'any':
            data = data.astype(bool).any(dimension)
        else:
            raise ValueError(f"DATASET_MAP['{map_key}']: reduction must be 'mean', 'all', or 'any'")
    data = data.squeeze(drop=True)
    if map_key != 'altitude_m':
        remaining = tuple(data.dims)
        if remaining != (altitude_dimension,):
            raise ValueError(f"DATASET_MAP['{map_key}'] produced dimensions {remaining}; expected only ('{altitude_dimension}',). Add a selector or reduction.")
    values = np.asarray(data.values)
    if values.ndim != 1:
        raise ValueError(f"DATASET_MAP['{map_key}'] produced shape {values.shape}; expected 1-D")
    scale = specification.get('scale', 1.0)
    offset = specification.get('offset', 0.0)
    return values * scale + offset

def map_dataset_to_retrieval_inputs(dataset, dataset_map, elastic_cross_correction_factor, *, altitude_dimension: str):
    """
    Validate DATASET_MAP and return inputs for retrieve_optical_products().

    The mapped elastic parallel and cross channels are combined as:
    elastic_rcs = parallel_rcs + factor * cross_rcs.
    """
    missing_keys = [key for key in REQUIRED_MAP_KEYS if key not in dataset_map]
    if missing_keys:
        raise KeyError(f'DATASET_MAP is missing required entries: {missing_keys}')
    altitude = _apply_map_entry(dataset, 'altitude_m', dataset_map['altitude_m'], altitude_dimension=altitude_dimension)
    altitude = validate_altitude(altitude)
    mapped = {'altitude_m': altitude}
    for key in REQUIRED_MAP_KEYS[1:]:
        mapped[key] = _apply_map_entry(dataset, key, dataset_map[key], altitude.size, altitude_dimension=altitude_dimension)
    optional_depolarization = dataset_map.get('volume_depolarization', {})
    mapped['volume_depolarization'] = _apply_map_entry(dataset, 'volume_depolarization', optional_depolarization, altitude.size, altitude_dimension=altitude_dimension)
    for key, values in mapped.items():
        if values is not None and np.shape(values) != np.shape(altitude):
            raise ValueError(f"Mapped '{key}' has shape {np.shape(values)}; expected {altitude.shape}")
    mapped['elastic_rcs'] = combine_polarized_elastic_rcs(mapped.pop('elastic_parallel_rcs'), mapped.pop('elastic_cross_rcs'), elastic_cross_correction_factor)
    mapped['overlap_complete'] = mapped['overlap_complete'].astype(bool)
    mapped['cloud_mask'] = mapped['cloud_mask'].astype(bool)
    return mapped

def map_selected_wavelengths(dataset, wavelengths, configs, dataset_mapping, channel_mapping, molecular_mapping, *, channel_coordinate='channel', cross_correction_factor=1.0, altitude_dimension: str, compiled=None):
    """Map wavelengths with a shared scalar or wavelength-keyed cross factor.

    Total elastic RCS = parallel + factor[wavelength] * cross. A missing
    wavelength in a factor mapping is an error, never a silent fallback.
    """
    selected = list(wavelengths)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError('Select at least one wavelength, without duplicates')
    if any((w not in (355, 532, 1064) or w not in configs for w in selected)):
        raise ValueError('Supported wavelength selections are 355, 532 and/or 1064')
    mapped = {}
    for wavelength in selected:
        specification = (compiled[wavelength] if compiled is not None else build_dataset_mapping(wavelength, dataset_mapping, channel_mapping, molecular_mapping, channel_coordinate))
        if wavelength == 1064:
            z = validate_altitude(_apply_map_entry(
                dataset, 'altitude_m', specification['altitude_m'], altitude_dimension=altitude_dimension))
            mapped[wavelength] = {'altitude_m': z}
            for key in ('elastic_parallel_rcs', 'beta_molecular_elastic', 'overlap_complete', 'cloud_mask'):
                output_key = 'elastic_rcs' if key == 'elastic_parallel_rcs' else key
                mapped[wavelength][output_key] = _apply_map_entry(
                    dataset, key, specification[key], z.size, altitude_dimension=altitude_dimension)
            continue
        factor = cross_correction_factor[wavelength] if isinstance(cross_correction_factor, Mapping) else cross_correction_factor
        mapped[wavelength] = map_dataset_to_retrieval_inputs(dataset, specification, factor, altitude_dimension=altitude_dimension)
    return mapped

def prepare_volume_products(dataset, mapped_inputs_by_wavelength, *, enabled, routing, records=(), track=None, time_coordinate='time', dataset_mapping, channel_mapping, molecular_mapping, channel_coordinate='channel', altitude_dimension: str, calibration=None, compiled=None):
    """Resolve mapped/calibrated VLDR without changing the optical inputs.

    A calibration must cover the whole selected dataset before its time mean.
    Cross-correction used for total elastic RCS is NOT applied to detector ratios.
    """
    from emoral_processing.depolarization import resolve_volume_depolarization, resolve_manual_volume_depolarization
    prepared, statuses = ({}, {})
    for wavelength, inputs in mapped_inputs_by_wavelength.items():
        if wavelength == 1064:
            prepared[wavelength] = inputs.copy()
            statuses[wavelength] = {'source': 'unavailable', 'reason': 'Single elastic channel'}
            continue
        mapped = inputs.get('volume_depolarization')
        signals, start, end = (None, None, None)
        has_mapped = mapped is not None and np.any(np.isfinite(mapped) & (np.asarray(mapped) >= 0))
        proposed = routing.get(wavelength, {})
        if not has_mapped and enabled and proposed.get('confirmed', False):
            if time_coordinate in dataset.coords:
                times = np.asarray(dataset[time_coordinate].values)
                if times.ndim == 1 and times.size and np.issubdtype(times.dtype, np.datetime64) and (not np.any(np.isnat(times))):
                    start, end = (times.min(), times.max())
            specification = (compiled[wavelength] if compiled is not None else build_dataset_mapping(wavelength, dataset_mapping, channel_mapping, molecular_mapping, channel_coordinate))
            signals = {}
            for key in ('elastic_parallel_rcs', 'elastic_cross_rcs'):
                label = channel_mapping[wavelength][key]['channel'] if compiled is not None else specification[key]['select'][channel_coordinate]
                signals[label] = _apply_map_entry(dataset, key, specification[key], altitude_dimension=altitude_dimension)
        if calibration is not None:
            volume, status = resolve_manual_volume_depolarization(
                mapped, fallback_enabled=enabled, signals_by_channel=signals,
                routing=proposed, calibration=calibration.get(wavelength))
            status['wavelength'] = wavelength
        else:
            # Preserve legacy callers; the main notebook uses explicit calibration.
            volume, status = resolve_volume_depolarization(mapped, fallback_enabled=enabled, signals_by_channel=signals, wavelength=wavelength, track=track, period_start=start, period_end=end, routing=proposed, calibration_records=records)
        prepared[wavelength] = dict(inputs, volume_depolarization=volume)
        statuses[wavelength] = status
    return (prepared, statuses)

def plan_uncertainty_inputs(raw, processed, wavelengths, dataset_mapping, channel_mapping,
                            molecular_mapping, options, *, signal, channels, volume,
                            altitude_dimension, time_dimension, channel_dimension):
    """Compile mappings once per run and materialize only inputs needed by trials.

    Static profiles come from the already rolled nominal dataset. Bootstrap
    time-dependent fields always follow the resampled profiles, including
    atmospheric properties. Never interpolate, rescale or cache trial values.
    """
    supplied = options.mode == 'supplied' or (
        options.mode == 'auto' and options.relative_error_variable in raw)
    dynamic = {signal}
    if volume is not None:
        dynamic.add(volume)
    compiled = {}
    for w in wavelengths:
        spec = build_dataset_mapping(w, dataset_mapping, channel_mapping,
                                     molecular_mapping, channel_dimension)
        keys = (('altitude_m', 'elastic_parallel_rcs', 'beta_molecular_elastic',
                 'overlap_complete', 'cloud_mask') if w == 1064
                else (*REQUIRED_MAP_KEYS, 'volume_depolarization'))
        compiled[w] = {key: spec[key] for key in keys if key in spec}
        for entry in compiled[w].values():
            name = entry.get('variable')
            if name and not supplied and time_dimension in raw[name].dims:
                dynamic.add(name)
    needed = set(dynamic)
    if supplied:
        needed.update((options.relative_error_variable, options.absolute_error_variable))
    if volume and options.volume_error_variable:
        needed.add(options.volume_error_variable)
    subset = raw[[k for k in raw.data_vars if k in needed]]
    # Restrict the channel dimension only when every consumer is selected.
    selectors = [entry.get('select', {}).get(channel_dimension)
                 for spec in compiled.values() for entry in spec.values()
                 if entry.get('variable') in dynamic and
                 channel_dimension in raw[entry['variable']].dims]
    if selectors and all(label in channels for label in selectors):
        subset = subset.sel({channel_dimension: list(channels)})
    for spec in compiled.values():
        for key, entry in spec.items():
            name = entry.get('variable')
            if name is None:
                continue
            if name not in dynamic:
                entry['_cached_profile'] = _apply_map_entry(
                    processed, key, entry, altitude_dimension=altitude_dimension)
                continue
            for dim, label in list(entry.get('select', {}).items()):
                if dim in (channel_dimension, 'wavelength') and dim in subset.indexes:
                    pos = subset.indexes[dim].get_loc(label)
                    if isinstance(pos, (int, np.integer)):
                        entry.setdefault('_positions', {})[dim] = int(pos)
                        del entry['select'][dim]
    # Avoid concurrent lazy NetCDF reads from notebook worker threads.
    return subset.load(), compiled, tuple(k for k in subset.data_vars if k in dynamic)
