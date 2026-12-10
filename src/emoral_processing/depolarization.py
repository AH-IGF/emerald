"""Particle depolarization recalculation extracted from Particle_Depolarization_SCC.

SCC final conversion: https://docs.scc.imaa.cnr.it/en/latest/depolarization/depolarization.html
Inputs: backscatter in m^-1 sr^-1, ratios as fractions, altitude in metres ASL.
The standard-atmosphere Rayleigh approximation and empirical corrections retain
notebook behavior; they are not a complete SCC calibration implementation.
No file I/O is performed. Functions operate on caller-supplied arrays/datasets.
"""
import numpy as np
import warnings


def resolve_manual_volume_depolarization(mapped_volume, *, fallback_enabled,
        signals_by_channel=None, routing=None, calibration=None):
    """Use explicit constant-interval coefficients with the existing equation.

    C is final (NDF already included). No record lookup, gain derivation or
    averaging of calibration coefficients is performed. Caller must split
    processing intervals whenever instrument state changes.
    """
    if mapped_volume is not None:
        mapped = np.asarray(mapped_volume, dtype=float)
        valid = np.isfinite(mapped) & (mapped >= 0)
        if np.any(valid):
            return np.where(valid, mapped, np.nan), {
                'source': 'mapped', 'valid': valid,
                'reason': 'Mapped product preferred; invalid bins masked, not filled'}
    if not fallback_enabled:
        return None, {'source': 'unavailable', 'reason': 'Calibration fallback disabled'}
    routing = routing or {}
    numerator, denominator = routing.get('numerator_channel'), routing.get('denominator_channel')
    if not routing.get('confirmed', False) or numerator is None or denominator is None or numerator == denominator:
        raise ValueError('Confirm distinct numerator/denominator labels in VOLUME_ROUTING')
    calibration = calibration or {}
    keys = ('C', 'Tp', 'Ts', 'Rs', 'Rp')
    if any(k not in calibration or calibration[k] is None for k in keys):
        raise ValueError('VOLUME_CALIBRATION requires C, Tp, Ts, Rs and Rp for fallback')
    coefficients = {}
    for key in keys:
        value = np.asarray(calibration[key])
        if value.ndim or value.dtype.kind not in 'iuf' or not np.isfinite(value):
            raise ValueError(f'VOLUME_CALIBRATION {key} must be a finite scalar; split changing intervals')
        coefficients[key] = float(value)
    if coefficients['C'] == 0 or any(not 0 <= coefficients[k] <= 1 for k in keys if k != 'C'):
        raise ValueError('VOLUME_CALIBRATION needs C != 0 and PBS coefficients in [0, 1]')
    if signals_by_channel is None or any(k not in signals_by_channel for k in (numerator, denominator)):
        raise ValueError('Required raw detector profiles are missing for volume fallback')
    a, b = (np.asarray(signals_by_channel[k], dtype=float) for k in (numerator, denominator))
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError('Fallback requires aligned one-dimensional detector profiles')
    good = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    ratio = np.divide(a, b, out=np.full(a.shape, np.nan), where=good)
    raw = cal_vdr_raymetric_vers_0(ratio, **coefficients)
    valid = good & np.isfinite(raw) & (raw >= 0)
    status = {'source': 'calibrated' if np.any(valid) else 'unavailable',
              'reason': 'Explicit coefficients for constant instrument state' if np.any(valid)
                        else 'No valid calibrated bins; replace placeholder coefficients and check routing',
              'coefficients': coefficients, 'equation': 'raymetric_v0',
              'calibration_source': str(calibration.get('source', 'user supplied; provenance unspecified')),
              'numerator_channel': numerator, 'denominator_channel': denominator,
              'interval_policy': 'User asserts constant instrument state; split at changes',
              'raw_volume_depolarization': raw, 'valid': valid}
    return (np.where(valid, raw, np.nan) if np.any(valid) else None), status


def resolve_volume_depolarization(mapped_volume, *, fallback_enabled=True,
        signals_by_channel=None, wavelength=None, track=None,
        period_start=None, period_end=None, routing=None, calibration_records=()):
    """Prefer mapped VLDR, otherwise use one explicitly matched calibration.

    Inputs are already aligned/averaged profiles. A single calibration must
    cover every sample used in that average: valid_from <= period_start and
    period_end < valid_to. Split the retrieval period at calibration changes.
    Track and numerator/denominator channel labels must match exactly.
    Missing/ambiguous prerequisites return None plus a diagnostic status.
    Invalid numeric results are masked, while raw values remain diagnostic.
    No workbook, dataset or other file is opened by this function.

    Calibration records explicitly use the existing raymetric_v0 equation
    convention. They must affirm routing_confirmed=True; p/s labels alone do
    not prove the optical path or the coefficient convention. C is the final
    gain used by the equation, including any applicable NDF exactly once.
    """
    def unavailable(reason):
        return None, {'source': 'unavailable', 'reason': reason}
    if mapped_volume is not None:
        mapped = np.asarray(mapped_volume, dtype=float)
        valid = np.isfinite(mapped) & (mapped >= 0)
        if np.any(valid):
            return np.where(valid, mapped, np.nan), {
                'source': 'mapped', 'valid': valid,
                'reason': 'Mapped product preferred; invalid bins masked, not filled'}
    if not fallback_enabled:
        return unavailable('Calibration fallback disabled')
    if track is None or period_start is None or period_end is None:
        return unavailable('Set a track and the complete selected time interval')
    if routing is None or not routing.get('confirmed', False):
        return unavailable('Proposed detector routing has not been confirmed in notebook settings')
    numerator = routing.get('numerator_channel')
    denominator = routing.get('denominator_channel')
    if numerator is None or denominator is None or numerator == denominator:
        return unavailable('Specify distinct numerator and denominator channel labels')
    try:
        start, end = np.datetime64(period_start, 'ns'), np.datetime64(period_end, 'ns')
    except (ValueError, TypeError):
        return unavailable('Invalid selected time interval')
    if np.isnat(start) or np.isnat(end) or start > end:
        return unavailable('Invalid selected time interval')
    matches = []
    for record in calibration_records:
        if (record.get('wavelength') != wavelength or record.get('track') != track
                or record.get('numerator_channel') != numerator
                or record.get('denominator_channel') != denominator):
            continue
        try:
            a = np.datetime64(record['valid_from'], 'ns')
            b = np.datetime64(record['valid_to'], 'ns')
            if np.isnat(a) or np.isnat(b) or a >= b:
                return unavailable('Matching calibration has invalid validity bounds')
        except (KeyError, TypeError, ValueError):
            return unavailable('Matching calibration lacks valid_from/valid_to')
        # Consider every overlapping record, even one covering only part of
        # the period, so a stale broader record cannot hide a gain change.
        if a <= end and b > start:
            matches.append((record, a, b))
    if len(matches) != 1:
        return unavailable('Need exactly one calibration overlapping the selected period')
    record, a, b = matches[0]
    if a > start or b <= end:
        return unavailable('Calibration does not cover the full period; split at its boundary')
    if record.get('equation') != 'raymetric_v0' or record.get('routing_confirmed') is not True:
        return unavailable('Confirm the calibration equation and routing convention')
    if not record.get('id') or not record.get('source'):
        return unavailable('Supply a calibration identifier and source/provenance')
    keys = ('Rp', 'Tp', 'Rs', 'Ts', 'C')
    if any(record.get(k) is None for k in keys):
        return unavailable('Calibration coefficients or final gain C are missing')
    if signals_by_channel is None or numerator not in signals_by_channel or denominator not in signals_by_channel:
        return unavailable('Required detector channel profiles are unavailable')
    reflected = np.asarray(signals_by_channel[numerator], dtype=float)
    transmitted = np.asarray(signals_by_channel[denominator], dtype=float)
    if reflected.ndim != 1 or reflected.shape != transmitted.shape:
        raise ValueError('Fallback requires aligned 1-D detector profiles')
    good_signal = np.isfinite(reflected) & np.isfinite(transmitted) & (reflected > 0) & (transmitted > 0)
    ratio = np.divide(reflected, transmitted, out=np.full(reflected.shape, np.nan), where=good_signal)
    try:
        # Uses exactly the package's established equation, now in this module.
        raw = cal_vdr_raymetric_vers_0(ratio, **{k: record[k] for k in keys})
    except (ValueError, TypeError) as error:
        return unavailable(f'Invalid calibration: {error}')
    valid = good_signal & np.isfinite(raw) & (raw >= 0)
    if not np.any(valid):
        return None, {'source': 'unavailable', 'reason': 'No valid calibrated bins',
                      'raw_volume_depolarization': raw, 'valid': valid}
    return np.where(valid, raw, np.nan), {
        'source': 'calibrated', 'reason': 'Single calibration covers full selected period',
        'calibration_id': record['id'], 'calibration_source': record['source'],
        'wavelength': wavelength, 'track': track,
        'numerator_channel': numerator, 'denominator_channel': denominator,
        'valid_from': str(a), 'valid_to': str(b), 'equation': record['equation'],
        'coefficients': {k: record[k] for k in keys},
        'raw_volume_depolarization': raw, 'valid': valid}

def normalize_volume_depolarization(altitude_m, volume, molecular, reference_height,
                                   *, window_m=500., min_valid_points=3):
    """Subtract one LVDR offset from a presumed molecular reference region.

    Window is full width in metres (100--500 m). Molecular arrays use their
    mean on the same finite reference points. Aerosol contamination biases this
    empirical correction; it is not a polarization calibration replacement.
    Missing reference support returns an unchanged copy and a skip reason.
    """
    z, v = np.asarray(altitude_m, dtype=float), np.asarray(volume, dtype=float)
    if z.ndim != 1 or v.shape != z.shape or not np.all(np.isfinite(z)) or np.any(np.diff(z) <= 0):
        raise ValueError('Altitude and LVDR must share a strictly increasing finite 1D grid')
    d = np.asarray(molecular, dtype=float)
    if d.ndim and d.shape != v.shape:
        raise ValueError('Molecular depolarization must be scalar or match LVDR')
    d = np.broadcast_to(d, v.shape)
    if not np.isscalar(window_m) or not np.isfinite(window_m) or not 100 <= window_m <= 500:
        raise ValueError('Normalization window must be between 100 and 500 m')
    if not isinstance(min_valid_points, (int, np.integer)) or min_valid_points < 1:
        raise ValueError('min_valid_points must be a positive integer')
    info = dict(applied=False, offset=0., valid_reference_points=0,
                window_m=float(window_m), reason='Missing reference height')
    if reference_height is None or not np.isfinite(reference_height):
        return v.copy(), info
    info['reference_height_m'] = float(reference_height)
    use = (abs(z-reference_height) <= window_m/2) & np.isfinite(v) & np.isfinite(d)
    info['valid_reference_points'] = int(use.sum())
    if use.sum() < min_valid_points:
        info['reason'] = 'Insufficient finite reference points; original LVDR retained'
        return v.copy(), info
    offset = float(np.mean(v[use])-np.mean(d[use]))
    info.update(applied=True, offset=offset, molecular_reference_mean=float(np.mean(d[use])),
                original_reference_mean=float(np.mean(v[use])), reason='Molecular reference offset applied')
    return v-offset, info


def particle_depolarization(volume_depolarization, backscatter,
                            molecular_backscatter, molecular_depolarization,
                            *, backscatter_kind="particle", min_particle_ratio=0.0):
    """SCC Eq. (6). Scalars or equal-shaped arrays; ratios are fractions.

    Returns PLDR, R and validity mask. No file access or coordinate alignment.
    Backscatter inputs must share units and include both polarizations.
    """
    if backscatter_kind not in ("particle", "total"):
        raise ValueError("Choose particle or total backscatter")
    if not np.isscalar(min_particle_ratio) or not np.isfinite(min_particle_ratio) or min_particle_ratio < 0:
        raise ValueError("min_particle_ratio must be finite and nonnegative")
    arrays = [np.asarray(x, dtype=float) for x in
              (volume_depolarization, backscatter, molecular_backscatter,
               molecular_depolarization)]
    if len({x.shape for x in arrays if x.ndim}) > 1:
        raise ValueError("Non-scalar inputs must have identical shapes")
    v, b, m, d = np.broadcast_arrays(*arrays)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        p = b if backscatter_kind == 'particle' else b - m
        R = 1 + p / m
        a = (1 + d) * R
        denominator = a - (1 + v)
        raw = (a * v - (1 + v) * d) / denominator
        valid = (np.isfinite(v) & np.isfinite(b) & np.isfinite(m)
                 & np.isfinite(d) & (v >= 0) & (d >= 0) & (m > 0)
                 & (p > 0) & (p / m > min_particle_ratio)
                 & (denominator > 1e-12 * np.maximum(abs(a), abs(1 + v)))
                 & np.isfinite(raw) & (raw >= 0))
    # Separate the equation result from the screened scientific product.
    # Masks can overlap; inspect them rather than interpreting NaN as missing input.
    flags = {
        'nonfinite_input': ~(np.isfinite(v) & np.isfinite(b) & np.isfinite(m) & np.isfinite(d)),
        'nonpositive_particle_backscatter': p <= 0,
        'nonpositive_molecular_backscatter': m <= 0,
        'negative_input_depolarization': (v < 0) | (d < 0),
        'below_particle_threshold': (R - 1) <= min_particle_ratio,
        'invalid_denominator': denominator <= 1e-12 * np.maximum(abs(a), abs(1 + v)),
        'negative_retrieval': np.isfinite(raw) & (raw < 0),
        'nonfinite_retrieval': ~np.isfinite(raw),
    }
    return {'particle_depolarization': np.where(valid, raw, np.nan),
            'raw_particle_depolarization': raw,
            'denominator': denominator,
            'particle_to_molecular_ratio': R - 1,
            'backscatter_ratio': R, 'valid': valid, 'flags': flags}


def standard_molecular(altitude_asl_m, wavelength_nm, *,
                       backscatter_cross_section=None, approximate_rayleigh=False):
    """Model P [Pa], T [K], N [m^-3], beta [m^-1 sr^-1] on input grid."""
    z = np.asarray(altitude_asl_m, dtype=float)
    if np.any(~np.isfinite(z)) or np.any(z < 0):
        raise ValueError("Require finite geometric ASL altitude >= 0 m")
    h = 6356766.0 * z / (6356766.0 + z)
    if np.any(h > 32000 + 1e-8):
        raise ValueError("Model implemented only through 32 km geopotential height")
    if not np.isscalar(wavelength_nm) or not np.isfinite(wavelength_nm) or wavelength_nm <= 0:
        raise ValueError("Provide one positive wavelength in nm")
    h = np.minimum(h, 32000.)  # tolerate conversion roundoff at upper boundary
    bases = [0., 11000., 20000.]
    lapse = [-0.0065, 0., 0.001]
    g_over_R = 9.80665 * 0.0289644 / 8.31432
    tb, pb = [288.15], [101325.]
    for i in range(2):
        dh = bases[i+1] - bases[i]
        tn = tb[i] + lapse[i]*dh
        pn = (pb[i] * (tb[i]/tn)**(g_over_R/lapse[i]) if lapse[i]
              else pb[i]*np.exp(-g_over_R*dh/tb[i]))
        tb.append(tn); pb.append(pn)
    index = np.searchsorted(bases[1:], h, side='right')
    T, P = np.zeros_like(h), np.zeros_like(h)
    for i, L in enumerate(lapse):
        dh = h - bases[i]
        ti = tb[i] + L*dh
        pi = pb[i]*(tb[i]/ti)**(g_over_R/L) if L else pb[i]*np.exp(-g_over_R*dh/tb[i])
        T = np.where(index == i, ti, T)
        P = np.where(index == i, pi, P)
    if backscatter_cross_section is None:
        if not approximate_rayleigh:
            raise ValueError("Supply effective cross-section or explicitly enable approximation")
        sigma = 5.45e-32 * (550. / wavelength_nm)**4
    else:
        sigma = np.asarray(backscatter_cross_section, dtype=float)
        if sigma.ndim and sigma.shape != z.shape:
            raise ValueError("Cross-section must be scalar or match altitude shape")
        if np.any(~np.isfinite(sigma)) or np.any(sigma <= 0):
            raise ValueError("Cross-section must be positive and finite")
    N = P / (1.380649e-23 * T)
    return dict(pressure=P, temperature=T, number_density=N,
                molecular_backscatter=N*sigma)


def add_standard_depolarization(ds, *, altitude_name, particle_name, volume_name,
                               wavelength_nm, molecular_depolarization,
                               station_elevation_m=0., backscatter_cross_section=None,
                               approximate_rayleigh=False):
    import xarray as xr
    altitude = ds[altitude_name]
    if altitude.ndim != 1:
        raise ValueError("Expected a one-dimensional altitude coordinate")
    if not np.isfinite(station_elevation_m):
        raise ValueError("Station elevation must be finite")
    bp, v = xr.align(ds[particle_name], ds[volume_name], join='exact')
    if set(bp.dims) != set(v.dims) or altitude.dims[0] not in bp.dims:
        raise ValueError("Particle and volume profiles must share dimensions including altitude")
    v = v.transpose(*bp.dims)
    d = float(molecular_depolarization)
    if not np.isfinite(d) or d < 0:
        raise ValueError("Provide a nonnegative receiver-specific molecular ratio")
    model = standard_molecular(altitude.values + station_elevation_m, wavelength_nm,
            backscatter_cross_section=backscatter_cross_section,
            approximate_rayleigh=approximate_rayleigh)
    names = ['model_pressure', 'model_temperature', 'model_molecular_backscatter',
             'model_molecular_depolarization', 'particle_depolarization_recalculated',
             'particle_depolarization_valid']
    if any(name in ds for name in names):
        raise ValueError("Output names already exist; rename or remove them explicitly")
    coords = {dim: ds.coords[dim] for dim in altitude.dims if dim in ds.coords}
    mol = xr.DataArray(model['molecular_backscatter'], dims=altitude.dims, coords=coords)
    mol_full = mol.broadcast_like(bp).transpose(*bp.dims)
    result = particle_depolarization(v.values, bp.values, mol_full.values, d)
    out = ds.copy()
    for name, key, unit in [('model_pressure','pressure','Pa'),
                           ('model_temperature','temperature','K'),
                           ('model_molecular_backscatter','molecular_backscatter','m-1 sr-1')]:
        out[name] = xr.DataArray(model[key], dims=altitude.dims, coords=coords,
                attrs={'units':unit, 'model':'US Standard Atmosphere 1976, lower 3 layers'})
    out['model_molecular_backscatter'].attrs.update(wavelength_nm=wavelength_nm,
        cross_section_method=('approximate lambda^-4' if backscatter_cross_section is None
                              else 'user supplied effective cross-section'))
    out['model_molecular_depolarization'] = xr.full_like(mol, d)
    out['model_molecular_depolarization'].attrs = {'units':'1', 'source':'user supplied receiver value'}
    out['particle_depolarization_recalculated'] = bp.copy(data=result['particle_depolarization'])
    out['particle_depolarization_recalculated'].attrs = {'units':'1', 'method':'SCC Eq. (6), standard-atmosphere molecular correction', 'wavelength_nm':wavelength_nm}
    out['particle_depolarization_valid'] = bp.copy(data=result['valid'])
    out['particle_depolarization_valid'].attrs = {'description':'Local numerical validity mask; not SCC quality flags'}
    return out


def preprocess_profile(values, altitude_m, *, axis=-1, interpolate=False,
                       max_gap_m=150., smooth=False, smooth_window=5):
    """Optional short-gap linear interpolation then centered boxcar smoothing.

    No extrapolation; max_gap_m is the distance between finite bounding bins.
    Smoothing uses complete odd windows within finite runs; edges are unchanged.
    Nonfinite inputs become NaN. No clipping or filling of negative finite values.
    """
    z = np.asarray(altitude_m, float)
    a = np.asarray(values, float)
    if z.ndim != 1 or not len(z) or np.any(~np.isfinite(z)) or np.any(np.diff(z) <= 0):
        raise ValueError("Altitude must be finite, strictly increasing, in metres")
    if a.ndim == 0 or a.shape[axis] != z.size:
        raise ValueError("Altitude length must match selected profile axis")
    if not np.isfinite(max_gap_m) or max_gap_m <= 0:
        raise ValueError("max_gap_m must be positive")
    if not isinstance(smooth_window, (int, np.integer)) or smooth_window < 1 or smooth_window % 2 != 1:
        raise ValueError("smooth_window must be a positive odd integer")
    if smooth and z.size > 2 and not np.allclose(np.diff(z), np.diff(z)[0], rtol=1e-3):
        raise ValueError("Bin-window smoothing requires approximately uniform altitude spacing")
    x = np.moveaxis(a, axis, -1).copy()
    x[~np.isfinite(x)] = np.nan
    filled = np.zeros(x.shape, bool); smoothed = np.zeros(x.shape, bool)
    for index in np.ndindex(x.shape[:-1]):
        row = x[index]
        good = np.flatnonzero(np.isfinite(row))
        if interpolate:
            for left, right in zip(good[:-1], good[1:]):
                if right > left + 1 and z[right] - z[left] <= max_gap_m:
                    row[left+1:right] = np.interp(z[left+1:right], z[[left,right]], row[[left,right]])
                    filled[index][left+1:right] = True
        if smooth and smooth_window > 1:
            source = row.copy(); half = smooth_window // 2
            for j in range(half, z.size-half):
                window = source[j-half:j+half+1]
                if np.all(np.isfinite(window)):
                    row[j] = window.mean(); smoothed[index][j] = True
    return (np.moveaxis(x, -1, axis), np.moveaxis(filled, -1, axis),
            np.moveaxis(smoothed, -1, axis))


def correct_molecular_offset(vldr, molecular_depolarization, *, altitude_dim='altitude',
                             normalization_range_m=(11000.,12000.), min_valid_bins=3):
    """Empirical additive correction per profile; retain named-dimension alignment.

    Raise if any profile lacks reference support. Apply only where an independent
    assessment supports a molecular-only region and an altitude-independent bias.
    """
    import xarray as xr
    lo, hi = normalization_range_m
    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        raise ValueError("Normalization range must have finite increasing limits")
    if not isinstance(min_valid_bins, int) or min_valid_bins < 1:
        raise ValueError("min_valid_bins must be a positive integer")
    if not np.isscalar(molecular_depolarization) or not np.isfinite(molecular_depolarization) or molecular_depolarization < 0:
        raise ValueError("Supply a finite nonnegative receiver molecular ratio")
    z = vldr[altitude_dim]
    finite = vldr.where(np.isfinite(vldr))
    reference = finite.where((z >= lo) & (z <= hi), drop=True)
    counts = reference.count(dim=altitude_dim)
    if bool((counts < min_valid_bins).any()):
        raise ValueError("Insufficient finite normalization bins in at least one profile")
    offset = reference.mean(dim=altitude_dim, skipna=True) - molecular_depolarization
    corrected = finite - offset  # xarray aligns time and other named dimensions
    return corrected, offset, counts


def scale_volume_depolarization(vldr, depolarization_value, *, altitude_dim='altitude',
                               scaling_range_m=(11000.,12000.), min_valid_bins=3,
                               anchor=0., minimum_reference_excess=1e-12):
    """Scale about a fixed anchor using the global reference maximum (not per-profile mean).

    corrected = anchor + gain * (vldr - anchor)
    gain = (target - anchor) / (global_reference_maximum - anchor)
    With anchor=0 this is ordinary multiplicative scaling. Use the molecular
    ratio as anchor AFTER molecular offset correction to preserve that reference.
    Returns corrected profile, multiplicative gain, and finite reference counts.
    Unsupported profiles return NaN gain and an entirely NaN corrected profile;
    supported profiles continue. Invalid configuration still raises ValueError.
    This empirical adjustment does not replace instrument polarization calibration.
    """
    lo, hi = scaling_range_m
    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        raise ValueError("Scaling range must have finite increasing limits")
    if not isinstance(min_valid_bins, (int, np.integer)) or min_valid_bins < 1:
        raise ValueError("min_valid_bins must be a positive integer")
    for name, value in [('target', depolarization_value), ('anchor', anchor),
                        ('minimum_reference_excess', minimum_reference_excess)]:
        if not np.isscalar(value) or not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite nonnegative scalar")
    if depolarization_value <= anchor or minimum_reference_excess <= 0:
        raise ValueError("Target must exceed anchor and minimum reference excess must be positive")
    if altitude_dim not in vldr.dims or vldr[altitude_dim].dims != (altitude_dim,):
        raise ValueError("Require a one-dimensional altitude coordinate")
    z = vldr[altitude_dim]
    finite = vldr.where(np.isfinite(vldr))
    reference = finite.where((z >= lo) & (z <= hi), drop=True)
    counts = reference.count(dim=altitude_dim)
    # excess = reference.mean(dim=altitude_dim, skipna=True) - anchor
    excess = reference.max() - anchor
    supported = ((counts >= min_valid_bins) & np.isfinite(excess)
                 & (excess > minimum_reference_excess))
    # Mask before division: unsupported profiles never receive an identity gain.
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        gain = (depolarization_value - anchor) / excess.where(supported)
    gain = gain.where(np.isfinite(gain) & (gain > 0))
    corrected = (anchor + gain * (finite - anchor)).transpose(*vldr.dims)
    return corrected, gain, counts


def preprocess_dataarray(profile, *, altitude_dim='altitude', **options):
    """Preserve DataArray dimensions and coordinates; no file access."""
    values, filled, smoothed = preprocess_profile(profile.values,
        profile[altitude_dim].values, axis=profile.get_axis_num(altitude_dim), **options)
    return profile.copy(data=values), profile.copy(data=filled), profile.copy(data=smoothed)


def recalculate_particle_depolarization(ds, *, wavelength_nm,
        molecular_depolarization, particle_name='backscatter',
        volume_name='volumedepolarization', wavelength_dim='wavelength',
        apply_offset=True, normalization_range_m=(10900., 11100.),
        apply_scaling=True, scaling_range_m=(7500., 10000.), scaling_target_vldr=0.2,
        interpolate_backscatter=True, interpolate_vldr=True,
        smooth_backscatter=True, smooth_vldr=True, max_gap_m=150., smooth_window=5,
        molecular_backscatter_scale=1.0):
    """Return a selected-wavelength dataset copy with recalculated PLDR.

    Reproduces the accepted measurement-cell order: interpolate/smooth, scale,
    offset-correct, model molecules, retrieve PLDR. Uses an `altitude` dimension
    in metres ASL and approximate Rayleigh backscatter at wavelength_nm (nm).
    Scaling uses the GLOBAL reference maximum over all profiles, exactly as in
    the current notebook. Offset correction is per profile and still raises if
    any profile lacks sufficient normalization samples. Scaling failures produce
    NaN profiles; enabling offset afterward may therefore raise for those profiles.
    Scaling target is applied before the subsequent offset, not guaranteed after it.
    Defaults reproduce the notebook; reference ranges/target are user assumptions.
    Disable corrections explicitly when inappropriate for another measurement.
    Original dataset is not modified. No file reading, writing or plotting.
    """
    import xarray as xr
    out = ds.sel({wavelength_dim: wavelength_nm}, drop=True).copy() if wavelength_dim in ds.dims else ds.copy()
    vldr = out[volume_name]
    selected_wavelength_nm = wavelength_nm
    dm_demo = molecular_depolarization
    APPLY_OFFSET, NORMALIZATION_RANGE_M = apply_offset, normalization_range_m
    APPLY_SCALING, SCALING_RANGE_M = apply_scaling, scaling_range_m
    SCALING_TARGET_VLDR = scaling_target_vldr
    SCALING_ANCHOR = float(dm_demo) if APPLY_OFFSET else 0.0
    INTERPOLATE_BACKSCATTER, INTERPOLATE_VLDR = interpolate_backscatter, interpolate_vldr
    SMOOTH_BACKSCATTER, SMOOTH_VLDR = smooth_backscatter, smooth_vldr
    MAX_GAP_M, SMOOTH_WINDOW = max_gap_m, smooth_window
    vldr_original = vldr.copy()

    # 
    # Use your particle-backscatter DataArray here, before calling .values.
    beta_p = out[particle_name]

    vldr, beta_p = xr.align(vldr, beta_p, join="exact")
    beta_p = beta_p.transpose(*vldr.dims)

    beta_p, backscatter_interpolated, backscatter_smoothed = preprocess_dataarray(
        beta_p, interpolate=INTERPOLATE_BACKSCATTER, max_gap_m=MAX_GAP_M,
        smooth=SMOOTH_BACKSCATTER, smooth_window=SMOOTH_WINDOW)
    vldr, vldr_interpolated, vldr_smoothed = preprocess_dataarray(
        vldr, interpolate=INTERPOLATE_VLDR, max_gap_m=MAX_GAP_M,
        smooth=SMOOTH_VLDR, smooth_window=SMOOTH_WINDOW)


    
    if APPLY_SCALING:
        vldr, scaling_factor, scaling_reference_counts = scale_volume_depolarization(
            vldr, SCALING_TARGET_VLDR, scaling_range_m=SCALING_RANGE_M,
            anchor=SCALING_ANCHOR)
        scaling_valid = np.isfinite(scaling_factor)
    else:
        scaling_factor = xr.ones_like(vldr.isel(altitude=0, drop=True))
        scaling_valid = xr.ones_like(scaling_factor, dtype=bool)
        scaling_reference_counts = xr.zeros_like(scaling_factor, dtype=int)
    
    if APPLY_OFFSET:
        vldr, offset_vdr, reference_counts = correct_molecular_offset(
            vldr, dm_demo, normalization_range_m=NORMALIZATION_RANGE_M)

    else:
        offset_vdr = xr.zeros_like(vldr.isel(altitude=0, drop=True))
    
    
    # Recompute molecules at the selected measurement wavelength and exact grid.
    model_demo = standard_molecular(vldr.altitude.values, float(selected_wavelength_nm),
                                    approximate_rayleigh=True)
    if not np.isfinite(molecular_backscatter_scale) or molecular_backscatter_scale <= 0:
        raise ValueError('molecular_backscatter_scale must be positive and finite')
    bm = model_demo['molecular_backscatter'] * molecular_backscatter_scale


    # bm must have been calculated using this exact altitude grid.
    # Replace "altitude" if your vertical dimension has a different name.
    beta_m = xr.DataArray(
        bm,
        dims=("altitude",),
        coords={"altitude": vldr["altitude"]},
    )
    beta_m = beta_m.broadcast_like(vldr).transpose(*vldr.dims)

    result = particle_depolarization(
        volume_depolarization=vldr.values,
        backscatter=beta_p.values,
        molecular_backscatter=beta_m.values,
        molecular_depolarization=dm_demo,
        backscatter_kind="particle",
    )

    out["particle_depolarization_recalculated"] = xr.DataArray(
        result["particle_depolarization"],
        dims=vldr.dims,
        coords=vldr.coords,
        attrs={"units": "1"},
    )
    # Preserve preprocessing provenance alongside the result in memory.
    out['backscatter_preprocessed'] = beta_p
    out['volume_depolarization_preprocessed'] = vldr
    out['volume_depolarization_offset'] = offset_vdr
    out['volume_depolarization_scaling_gain'] = scaling_factor
    out['volume_depolarization_scaling_valid'] = scaling_valid
    out['volume_depolarization_scaling_valid'].attrs = {'description':'True when scaling succeeded, or scaling was disabled; see scaling_applied'}
    out['volume_depolarization_scaling_reference_count'] = scaling_reference_counts
    out['volume_depolarization_scaling_reference_count'].attrs = {'description':'Finite reference bins after configured preprocessing; zero when scaling disabled'}
    out['volume_depolarization_scaling_gain'].attrs = {'description':'Multiplicative gain about scaling anchor', 'units':'1'}
    for name, mask in [('backscatter_interpolated', backscatter_interpolated),
                       ('backscatter_smoothed', backscatter_smoothed),
                       ('vldr_interpolated', vldr_interpolated),
                       ('vldr_smoothed', vldr_smoothed)]:
        out[name] = mask
    out['particle_depolarization_recalculated'].attrs.update(
        offset_applied=int(APPLY_OFFSET), normalization_range_m=list(NORMALIZATION_RANGE_M),
        scaling_applied=int(APPLY_SCALING), scaling_range_m=list(SCALING_RANGE_M),
        scaling_target_vldr=SCALING_TARGET_VLDR, scaling_anchor=SCALING_ANCHOR,
        interpolate_backscatter=int(INTERPOLATE_BACKSCATTER), interpolate_vldr=int(INTERPOLATE_VLDR),
        smooth_backscatter=int(SMOOTH_BACKSCATTER), smooth_vldr=int(SMOOTH_VLDR),
        max_gap_m=MAX_GAP_M, smooth_window_bins=SMOOTH_WINDOW)

    return out



def recalculate_particle_depolarization_with_uncertainty(ds, *,
        backscatter_error, volume_error, n_samples=200, seed=0,
        min_valid_fraction=0.95, molecular_depolarization_error=0.,
        molecular_backscatter_relative_error=0., scaling_target_error=0.,
        original_particle_error=None, **kwargs):
    """Full-workflow Monte Carlo standard uncertainty (absolute ratio units).

    backscatter_error and volume_error: dataset variable names, scalar standard
    deviations, or DataArrays aligned exactly to the respective input. Required
    finite, nonnegative at finite input bins; missing input bins remain missing.
    Errors must be 1-sigma in input units, not percentages or confidence intervals.
    Original PLDR error is copied only as a reference, never propagated as the new
    uncertainty. `kwargs` are arguments to recalculate_particle_depolarization.

    Independent Gaussian noise across input bins/variables is assumed. Molecular
    ratio and scaling-target errors are scalar absolute SDs; molecular backscatter
    relative error is a fractional SD on a common multiplicative model factor.
    These three draws are shared across a whole realization. No spatial/input
    covariance, unknown systematic bias, or extra interpolation-model uncertainty
    is inferred. Zero optional errors treat those assumptions as exact.
    All corrections are re-estimated per draw, including the global maximum.
    Reported sample SD is conditional on valid trials; require >=95% by default.
    Check convergence with more samples before reporting scientific uncertainties.
    Reference: https://www.bipm.org/en/doi/10.59161/jcgm101-2008
    """
    import xarray as xr
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 2:
        raise ValueError('n_samples must be an integer >= 2')
    if not np.isfinite(min_valid_fraction) or not 0 < min_valid_fraction <= 1:
        raise ValueError('min_valid_fraction must be in (0, 1]')
    for value in (molecular_depolarization_error, molecular_backscatter_relative_error, scaling_target_error):
        if not np.isscalar(value) or not np.isfinite(value) or value < 0:
            raise ValueError('Optional standard uncertainties must be finite nonnegative scalars')
    wave_dim = kwargs.get('wavelength_dim', 'wavelength')
    wave = kwargs['wavelength_nm']
    source = ds.sel({wave_dim: wave}, drop=True).copy() if wave_dim in ds.dims else ds.copy()
    bp_name = kwargs.get('particle_name', 'backscatter')
    v_name = kwargs.get('volume_name', 'volumedepolarization')

    def uncertainty_array(spec, template):
        value = source[spec] if isinstance(spec, str) else spec
        if isinstance(value, xr.DataArray):
            if wave_dim in value.dims:
                value = value.sel({wave_dim: wave}, drop=True)
            if set(value.dims) - set(template.dims):
                raise ValueError('Error dimensions must be a subset of input dimensions')
            value, template = xr.align(value, template, join='exact')
            value = value.broadcast_like(template).transpose(*template.dims)
        elif np.isscalar(value):
            value = xr.full_like(template, float(value), dtype=float)
        else:
            raise TypeError('Errors must be variable names, scalars or named DataArrays')
        invalid = np.isfinite(template) & (~np.isfinite(value) | (value < 0))
        if bool(invalid.any()):
            raise ValueError('Missing or negative uncertainty at a finite input bin')
        return value

    sb = uncertainty_array(backscatter_error, source[bp_name])
    sv = uncertainty_array(volume_error, source[v_name])
    out = recalculate_particle_depolarization(source, **kwargs)
    nominal = out['particle_depolarization_recalculated']
    rng = np.random.default_rng(seed)
    count = np.zeros(nominal.shape, dtype=int)
    mean = np.zeros(nominal.shape); m2 = np.zeros(nominal.shape)
    failed = 0
    for _ in range(n_samples):
        trial = source.copy()
        for name, sigma in ((bp_name, sb), (v_name, sv)):
            trial[name] = source[name] + sigma * rng.standard_normal(source[name].shape)
        options = dict(kwargs)
        options['molecular_depolarization'] = kwargs['molecular_depolarization'] + rng.normal(0, molecular_depolarization_error)
        options['molecular_backscatter_scale'] = kwargs.get('molecular_backscatter_scale', 1.) * (1 + rng.normal(0, molecular_backscatter_relative_error))
        if kwargs.get('apply_scaling', True):
            options['scaling_target_vldr'] = kwargs.get('scaling_target_vldr', .2) + rng.normal(0, scaling_target_error)
        try:
            draw = recalculate_particle_depolarization(trial, **options)['particle_depolarization_recalculated'].values
        except ValueError:
            # Nominal call validated configuration; perturbed reference/parameters
            # may fail. Count the entire failed realization in the denominator.
            failed += 1
            continue
        good = np.isfinite(draw)
        count += good
        delta = np.where(good, draw - mean, 0.)
        mean += delta / np.maximum(count, 1)
        m2 += np.where(good, delta * (draw - mean), 0.)
    fraction = count / n_samples
    usable = np.isfinite(nominal.values) & (count >= 2) & (fraction >= min_valid_fraction)
    error = np.where(usable, np.sqrt(np.maximum(m2, 0.) / np.maximum(count - 1, 1)), np.nan)
    out['particle_depolarization_recalculated_error'] = nominal.copy(data=error)
    out['particle_depolarization_recalculated_error'].attrs = dict(
        units='1', uncertainty_type='sample standard deviation (1 sigma), conditional on valid trials',
        method='Monte Carlo, complete recalculation workflow', n_samples=int(n_samples),
        min_valid_fraction=float(min_valid_fraction), failed_realizations=failed,
        seed=str(seed), assumptions='Independent Gaussian input errors; no inferred covariance or unprovided model bias',
        molecular_depolarization_error=float(molecular_depolarization_error),
        molecular_backscatter_relative_error=float(molecular_backscatter_relative_error),
        scaling_target_error=float(scaling_target_error))
    out['particle_depolarization_uncertainty_valid_fraction'] = nominal.copy(data=fraction)
    out['particle_depolarization_uncertainty_valid_fraction'].attrs = {'units':'1'}
    out['particle_depolarization_uncertainty_valid_count'] = nominal.copy(data=count)
    out['particle_depolarization_uncertainty_valid_count'].attrs = {'units':'1'}
    if original_particle_error is not None:
        ref = uncertainty_array(original_particle_error, nominal)
        out['particle_depolarization_original_error_reference'] = ref.copy()
        out['particle_depolarization_original_error_reference'].attrs = {
            'units':'1', 'description':'Original product uncertainty for comparison only; not uncertainty of recalculated PLDR'}
    return out


def cal_vdr_raymetric_vers_0(
    vdr_prime, Rp, Tp, Rs, Ts, C, *, denominator_tolerance=None,
    qa_physical_max=1.0,
):
    """Convert a calibrated PBS signal ratio to volume depolarization ratio.

    The implemented measurement equation is

    ``delta = (Rs - q*Ts) / (q*Tp - Rp)``, with ``q = vdr_prime / C``.

    Here ``vdr_prime`` must use the detector-path orientation required by the
    coefficient set (normally ``I_R / I_T``), and ``C`` is the corresponding
    gain/calibration constant. ``Rp``/``Rs`` are reflected-path efficiencies
    for incident p/s polarization and ``Tp``/``Ts`` are transmitted-path
    efficiencies.  The function does not infer optical routing from channel
    names such as ``parallel`` or ``cross``.

    The function masks only numerically singular denominator locations.  It
    does not clip negative or large VDR values: those values are preserved and
    reported with ``RuntimeWarning`` so channel mapping, calibration, and NDF
    conventions can be diagnosed.

    Parameters
    ----------
    vdr_prime : array-like
        Raw detector signal ratio, before division by ``C``.
    Rp, Tp, Rs, Ts : float
        Dimensionless PBS reflection/transmission coefficients in [0, 1].
    C : float
        Finite, non-zero dimensionless gain/calibration constant.
    denominator_tolerance : float, optional
        Absolute threshold below which the equation denominator is treated as
        singular. The default is scaled machine precision.
    qa_physical_max : float or None, optional
        Upper QA threshold used only for warnings; values are not clipped.
    """
    coefficients = {"Rp": Rp, "Tp": Tp, "Rs": Rs, "Ts": Ts}
    invalid = [name for name, value in coefficients.items()
               if not np.isfinite(value) or not 0 <= value <= 1]
    if invalid:
        raise ValueError(
            "PBS coefficients must be finite and within [0, 1]; invalid: "
            + ", ".join(invalid)
        )
    if not np.isscalar(C) or not np.isfinite(C) or C == 0:
        raise ValueError("C must be a finite, non-zero scalar calibration constant.")

    q_ratio = vdr_prime / C
    nom_term = Rs - (q_ratio * Ts)
    den_term = (q_ratio * Tp) - Rp
    if denominator_tolerance is None:
        denominator_tolerance = np.sqrt(np.finfo(float).eps) * max(1.0, abs(Rp))
    if not np.isfinite(denominator_tolerance) or denominator_tolerance <= 0:
        raise ValueError("denominator_tolerance must be finite and greater than zero.")

    singular = np.abs(den_term) <= denominator_tolerance
    if hasattr(den_term, "where"):
        vdr = (nom_term / den_term).where(~singular)
        singular_count = int(singular.sum().item())
        negative_count = int((vdr < 0).sum().item())
        above_count = (
            int((vdr > qa_physical_max).sum().item())
            if qa_physical_max is not None else 0
        )
        vdr.attrs.update({
            "vdr_equation": "(Rs - (vdr_prime/C)*Ts) / ((vdr_prime/C)*Tp - Rp)",
            "required_signal_ratio_convention": "detector reflected / transmitted (I_R/I_T)",
            "qa_singular_denominator_count": singular_count,
            "qa_negative_value_count": negative_count,
            "qa_above_physical_max_count": above_count,
            "qa_physical_max": qa_physical_max if qa_physical_max is not None else "not checked",
        })
    else:
        singular_array = np.asarray(singular)
        with np.errstate(divide="ignore", invalid="ignore"):
            vdr = np.where(singular_array, np.nan, nom_term / den_term)
        singular_count = int(np.count_nonzero(singular_array))
        negative_count = int(np.count_nonzero(np.asarray(vdr) < 0))
        above_count = (
            int(np.count_nonzero(np.asarray(vdr) > qa_physical_max))
            if qa_physical_max is not None else 0
        )

    if singular_count:
        warnings.warn(
            f"VDR equation masked {singular_count} near-singular denominator value(s).",
            RuntimeWarning,
            stacklevel=2,
        )
    if negative_count or above_count:
        warnings.warn(
            "VDR QA found "
            f"{negative_count} negative value(s) and {above_count} value(s) above "
            f"{qa_physical_max}; values were preserved for diagnosis.",
            RuntimeWarning,
            stacklevel=2,
        )
    return vdr
