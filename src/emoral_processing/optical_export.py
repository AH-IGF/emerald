"""Lossless numeric optical-product packaging and explicit local NetCDF export.

No measurement files are opened. Nested result dictionaries are flattened using
double underscores; source_key records the original dictionary path as JSON.
"""
import json
import re
from pathlib import Path

import numpy as np
import xarray as xr


def retrieval_config_metadata(config):
    """Serialize public configuration values, never class/dataclass machinery."""
    from dataclasses import fields, is_dataclass
    if is_dataclass(config):
        names = [field.name for field in fields(config)]
    else:
        names = [name for name in dir(config) if not name.startswith('_')
                 and not callable(getattr(config, name))]
    return {name: getattr(config, name) for name in names}


def optical_products_to_dataset(products, *, metadata=None):
    """Package wavelength-keyed results without interpolation or averaging.

    Requires identical altitude grids. Missing numeric values use NaN (float)
    or -1 (integer/boolean); booleans use int8 for NetCDF compatibility.
    Each variable has a per-wavelength presence indicator. Ragged ancillary
    arrays, including reference indices, have their own padded dimension.
    Caller-supplied run metadata is stored as JSON, not inferred from files.
    """
    if not products:
        raise ValueError("No retrieval products to export")
    waves = list(products)
    z = np.asarray(products[waves[0]]['altitude_m'], dtype=float)
    if z.ndim != 1 or not z.size or not np.all(np.isfinite(z)) or np.any(np.diff(z) <= 0):
        raise ValueError("Altitude must be finite, one-dimensional and increasing")
    for product in products.values():
        if not np.array_equal(z, np.asarray(product['altitude_m'])):
            raise ValueError("Wavelength altitude grids differ; no implicit alignment is allowed")
    ds = xr.Dataset(coords={'wavelength': waves, 'altitude': z.copy()})
    ds.wavelength.attrs.update(units='nm', long_name='Nominal wavelength label')
    ds.altitude.attrs.update(units='m', long_name='Input altitude (vertical datum unchanged)')
    ds.attrs.update(export_schema='emoral_optical_products_v1',
                    profile_scope='One averaged profile per wavelength; no time series inferred')
    if metadata is not None:
        ds.attrs['run_metadata_json'] = json.dumps(metadata, default=_json_default, allow_nan=False)

    def leaves(obj, path=()):
        for key, value in obj.items():
            current = path + (str(key),)
            if isinstance(value, dict):
                yield from leaves(value, current)
            elif value is not None:
                yield current, value

    flat = {w: dict(leaves(p)) for w, p in products.items()}
    paths = dict.fromkeys(path for fields in flat.values() for path in fields)
    used = set(ds.variables)
    for path in paths:
        if path == ('altitude_m',):
            continue
        name = re.sub(r'[^a-zA-Z0-9_]', '_', '__'.join(path))
        present = np.array([path in flat[w] for w in waves], dtype=np.int8)
        values = [np.asarray(flat[w][path]) for w in waves if path in flat[w]]
        if name in used or name + '__present' in used:
            raise ValueError(f"Export name collision: {path}")
        used.update((name, name + '__present'))
        attrs = {'source_key': json.dumps(path)}
        if all(v.dtype.kind in 'US' and v.ndim == 0 for v in values):
            data = np.array([str(flat[w].get(path, '')) for w in waves], dtype=str)
            dims = ('wavelength',)
        else:
            if any(v.dtype.kind not in 'biuf' or v.ndim > 1 for v in values):
                raise ValueError(f"Unsupported export value at {path}; nothing silently discarded")
            if len({v.ndim for v in values}) != 1:
                raise ValueError(f"Inconsistent scalar/profile shape at {path}")
            boolean = all(v.dtype.kind == 'b' for v in values)
            integer = all(v.dtype.kind in 'biu' for v in values)
            dtype = np.int8 if boolean else np.int64 if integer else np.float64
            fill = -1 if integer else np.nan
            if integer and any(np.any(v < 0) or np.any(v > np.iinfo(np.int64).max) for v in values):
                raise ValueError(f"Integer values outside nonnegative export range at {path}")
            if values[0].ndim == 0:
                shape, dims = (len(waves),), ('wavelength',)
            else:
                length = max(v.size for v in values)
                is_profile = path != ('reference_indices',) and all(v.size == z.size for v in values)
                dim = 'altitude' if is_profile else name + '__element'
                shape, dims = (len(waves), length), ('wavelength', dim)
            data = np.full(shape, fill, dtype=dtype)
            for i, w in enumerate(waves):
                if path in flat[w]:
                    value = np.asarray(flat[w][path])
                    if value.ndim == 0:
                        data[i] = value
                    else:
                        data[i, :value.size] = value
            if integer:
                attrs['missing_value_convention'] = '-1 means unavailable or padding'
            if boolean:
                attrs.update(flag_values=np.array([0, 1], dtype=np.int8), flag_meanings='false true')
            key = path[-1]
            if key.endswith('_valid_count') or key.endswith('_valid_fraction'):
                attrs['units'] = '1'
            elif 'm-1_sr-1' in key:
                attrs['units'] = 'm-1 sr-1'
            elif 'm-1' in key:
                attrs['units'] = 'm-1'
            elif key.endswith('_nm'):
                attrs['units'] = 'nm'
            elif key.endswith('_m'):
                attrs['units'] = 'm'
            elif key.endswith('_sr') or 'lidar_ratio_uncertainty_sr_' in key:
                attrs['units'] = 'sr'
            elif 'depolarization' in key or 'ratio' in key:
                attrs['units'] = '1'
        if 'uncertainty' in path[-1] and np.issubdtype(data.dtype, np.floating):
            for suffix, description in (
                ('_statistical', 'Statistical standard deviation before ground sensitivity'),
                ('_input', 'Propagated reported input uncertainty before ground sensitivity'),
                ('_extrapolation', 'Assumed ground model sensitivity, coherent over altitude')):
                if path[-1].endswith(suffix):
                    attrs['uncertainty_component'] = description
        ds[name] = xr.DataArray(data, dims=dims, attrs=attrs)
        ds[name + '__present'] = ('wavelength', present)
        ds[name + '__present'].attrs['long_name'] = 'Original result contains ' + name
    if 'quality_flags' in ds:
        from .optical_retrieval import QualityFlag
        ds.quality_flags.attrs.update(flag_masks=np.array([int(f) for f in QualityFlag], dtype=np.int32),
                                     flag_meanings=' '.join(f.name.lower() for f in QualityFlag))
    return ds


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported metadata type: {type(value).__name__}")


def compact_optical_products(dataset):
    """Keep science products and provenance while omitting bulky diagnostics."""
    diagnostics = {
        'nominal_wavelength_nm', 'reference_indices', 'total_backscatter_m-1_sr-1',
        'particle_depolarization_raw', 'particle_depolarization_denominator',
        'particle_to_molecular_backscatter_ratio',
    }
    drop = []
    availability = {}
    for name, variable in dataset.data_vars.items():
        if name.endswith('__present'):
            drop.append(name)
            continue
        source = variable.attrs.get('source_key')
        path = json.loads(source) if source else [name]
        key = path[-1]
        if (key in diagnostics or key == 'raw_volume_depolarization'
                or path[0] == 'particle_depolarization_flags'
                or key.endswith(('_previous_estimate', '_valid_count'))):
            drop.append(name)
            continue
        presence = dataset.get(name + '__present')
        if presence is not None:
            availability[name] = presence.wavelength.values[presence.values == 1].tolist()
    compact = dataset.drop_vars(drop)
    for dim in tuple(compact.dims):
        if dim.endswith('__element') and not any(
                dim in variable.dims for variable in compact.data_vars.values()):
            compact = compact.drop_dims(dim)
    return compact.assign_attrs(
        export_detail='compact', variable_wavelength_availability_json=json.dumps(availability))


def save_optical_products_netcdf(dataset, path, *, shrink=False, overwrite=False):
    """Write a local NetCDF file, refusing to overwrite by default.

    Uses xarray's installed default backend. No parent directories are created.
    The exclusive file reservation prevents accidental overwrite. A failed write
    removes only the file reserved by this call. Set shrink=True to save the
    compact subset while retaining the caller's complete in-memory dataset.
    With overwrite=True, replace the destination only after a successful write.
    """
    if shrink:
        dataset = compact_optical_products(dataset)
    target = Path(path)
    if overwrite:
        from tempfile import NamedTemporaryFile

        with NamedTemporaryFile(dir=target.parent, suffix='.nc', delete=False) as file:
            temporary = Path(file.name)
        try:
            dataset.to_netcdf(temporary)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        return target
    with target.open('xb'):
        pass
    try:
        dataset.to_netcdf(target)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return target
