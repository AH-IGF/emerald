"""One-dimensional optical retrieval kernels extracted from the main notebook.

Inputs are explicit profiles in SI units, except wavelengths in nm and lidar
ratios in sr. Functions preserve the notebook's algorithms and QC bit values.
They do not load files, select datasets, or depend on notebook configuration.

Known limitations are unchanged: residual-scaled slope errors, heuristic
reference selection, and cumulative-integral propagation of masked values.
See docs/optical_products_refactor_progress.md before changing these methods.
The legacy particle_depolarization_ratio helper remains for compatibility;
the main workflow uses depolarization.particle_depolarization's stronger guards.
"""
from enum import IntFlag

from functools import lru_cache
import numpy as np
from scipy.integrate import cumulative_trapezoid

class QualityFlag(IntFlag):
    GOOD = 0
    NONFINITE = 1
    NONPOSITIVE_SIGNAL = 2
    INCOMPLETE_OVERLAP = 4
    CLOUD = 8
    LOW_SNR = 16
    INVALID_UNCERTAINTY = 32
    UNSTABLE_DENOMINATOR = 64
    OUTSIDE_RETRIEVAL = 128


def as_profile(values, name):
    """Return a finite-compatible 1-D float array without hiding shape errors."""
    if hasattr(values, "values"):
        values = values.values
    result = np.asarray(values, dtype=float)
    if result.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {result.shape}")
    return result


def validate_altitude(altitude_m):
    """Validate a strictly increasing altitude coordinate expressed in metres."""
    z = as_profile(altitude_m, "altitude_m")
    if z.size < 3:
        raise ValueError("altitude_m must contain at least three bins")
    if not np.all(np.isfinite(z)):
        raise ValueError("altitude_m contains non-finite values")
    if not np.all(np.diff(z) > 0):
        raise ValueError("altitude_m must be strictly increasing")
    if np.nanmedian(np.diff(z)) < 0.1:
        raise ValueError("Altitude spacing is unexpectedly small; pass altitude in metres")
    return z


def require_same_shape(reference, **profiles):
    """Raise a clear error when profiles do not share the altitude shape."""
    for name, values in profiles.items():
        if np.shape(values) != np.shape(reference):
            raise ValueError(
                f"{name} has shape {np.shape(values)}; expected {np.shape(reference)}"
            )


def range_correct(raw_signal, range_m):
    """Apply range correction once: RCS = signal * range^2."""
    signal = as_profile(raw_signal, "raw_signal")
    distance = as_profile(range_m, "range_m")
    require_same_shape(signal, range_m=distance)
    return signal * distance**2


def build_quality_flags(
    signal,
    signal_uncertainty=None,
    overlap_complete=None,
    cloud_mask=None,
    minimum_snr=3.0,
):
    """Create a bit mask that keeps the reason for every rejected bin."""
    signal = as_profile(signal, "signal")
    flags = np.zeros(signal.size, dtype=np.uint16)
    flags[~np.isfinite(signal)] |= int(QualityFlag.NONFINITE)
    flags[signal <= 0] |= int(QualityFlag.NONPOSITIVE_SIGNAL)

    if signal_uncertainty is not None:
        error = as_profile(signal_uncertainty, "signal_uncertainty")
        require_same_shape(signal, signal_uncertainty=error)
        bad_error = ~np.isfinite(error) | (error <= 0)
        flags[bad_error] |= int(QualityFlag.INVALID_UNCERTAINTY)
        snr = np.divide(signal, error, out=np.zeros_like(signal), where=~bad_error)
        flags[snr < minimum_snr] |= int(QualityFlag.LOW_SNR)

    if overlap_complete is not None:
        overlap = np.asarray(overlap_complete, dtype=bool)
        require_same_shape(signal, overlap_complete=overlap)
        flags[~overlap] |= int(QualityFlag.INCOMPLETE_OVERLAP)

    if cloud_mask is not None:
        cloud = np.asarray(cloud_mask, dtype=bool)
        require_same_shape(signal, cloud_mask=cloud)
        flags[cloud] |= int(QualityFlag.CLOUD)

    return flags


def combine_polarized_elastic_rcs(
    parallel_rcs,
    cross_rcs,
    cross_correction_factor=1.0,
):
    """
    Build total elastic RCS from the parallel (p) and cross (s) channels.

    total_rcs = parallel_rcs + cross_correction_factor * cross_rcs

    The correction factor defaults to 1.0 and can be changed in the real-data
    control section. Both channels must already be background corrected and
    range corrected.
    """
    parallel = as_profile(parallel_rcs, "parallel_rcs")
    cross = as_profile(cross_rcs, "cross_rcs")
    require_same_shape(parallel, cross_rcs=cross)
    factor = float(cross_correction_factor)
    if not np.isfinite(factor) or factor < 0:
        raise ValueError("cross_correction_factor must be finite and non-negative")
    return parallel + factor * cross


def inverse_variance_mean(values, uncertainties):
    """Return an inverse-variance mean and its one-sigma uncertainty."""
    values = as_profile(values, "values")
    uncertainties = as_profile(uncertainties, "uncertainties")
    require_same_shape(values, uncertainties=uncertainties)
    valid = np.isfinite(values) & np.isfinite(uncertainties) & (uncertainties > 0)
    if not np.any(valid):
        return np.nan, np.nan
    weights = 1.0 / uncertainties[valid] ** 2
    mean = np.sum(weights * values[valid]) / np.sum(weights)
    mean_error = np.sqrt(1.0 / np.sum(weights))
    return mean, mean_error


def _weighted_slope(x, y, y_uncertainty=None):
    """Fit y = intercept + slope*x and return slope and its standard error."""
    valid = np.isfinite(x) & np.isfinite(y)
    if y_uncertainty is not None:
        valid &= np.isfinite(y_uncertainty) & (y_uncertainty > 0)
    x = x[valid]
    y = y[valid]
    if x.size < 3:
        return np.nan, np.nan

    weights = np.ones(x.size) if y_uncertainty is None else 1.0 / y_uncertainty[valid] ** 2
    x_center = np.sum(weights * x) / np.sum(weights)
    design = np.column_stack([np.ones(x.size), x - x_center])
    normal = design.T @ (weights[:, None] * design)
    try:
        covariance_base = np.linalg.inv(normal)
    except np.linalg.LinAlgError:
        return np.nan, np.nan
    coefficients = covariance_base @ (design.T @ (weights * y))
    residual = y - design @ coefficients
    dof = max(x.size - 2, 1)
    residual_scale = np.sum(weights * residual**2) / dof
    slope_error = np.sqrt(max(covariance_base[1, 1] * residual_scale, 0.0))
    return coefficients[1], slope_error


@lru_cache(maxsize=64)
def _window_bounds(grid, widths):
    """Cache only grid geometry. Match the inclusive legacy test even at roundoff boundaries."""
    z = np.frombuffer(grid, dtype=float)
    radius = np.frombuffer(widths, dtype=float) / 2
    left = np.searchsorted(z, z - radius)
    right = np.searchsorted(z, z + radius, side="right")
    for idx, step in ((left, -1), (right, 1)):
        edge = idx if step < 0 else idx - 1
        idx -= step * (np.abs(z[edge] - z) > radius)
        outside = idx - 1 if step < 0 else idx
        idx += step * ((outside >= 0) & (outside < z.size) &
                       (np.abs(z[outside.clip(0, z.size-1)] - z) <= radius))
    return left, right


def _batch_slopes(x, y, error, left, right):
    """Batch equal-size fits, retaining the centered weighted design and residual scale."""
    slopes = np.full(left.size, np.nan)
    errors = slopes.copy()
    lengths = right - left
    for length in np.unique(lengths[lengths >= 3]):
        rows = np.flatnonzero(lengths == length)
        chunk = max(1, 65536 // length)
        for start in range(0, rows.size, chunk):
            ids = rows[start:start+chunk]
            take = left[ids, None] + np.arange(length)
            xx, yy = x[take], y[take]
            w = np.ones_like(xx) if error is None else 1. / error[take]**2
            center = (w*xx).sum(axis=1) / w.sum(axis=1)
            design = np.stack((np.ones_like(xx), xx-center[:, None]), axis=-1)
            trans = design.swapaxes(1, 2)
            try:
                cov = np.linalg.inv(trans @ (w[..., None]*design))
            except np.linalg.LinAlgError:
                for i, indices in zip(ids, take):
                    slopes[i], errors[i] = _weighted_slope(
                        x[indices], y[indices], None if error is None else error[indices])
                continue
            coef = cov @ (trans @ (w*yy)[..., None])
            residual = yy - (design @ coef)[..., 0]
            scale = (w*residual**2).sum(axis=1)/(length-2)
            slopes[ids] = coef[:, 1, 0]
            errors[ids] = np.sqrt(np.maximum(cov[:, 1, 1]*scale, 0.))
    return slopes, errors


def _adaptive_batch(z, log_q, log_err, valid, floors, step, maximum, target):
    good = valid & np.isfinite(log_q)
    if log_err is not None:
        good &= np.isfinite(log_err) & (log_err > 0)
    # Map grid boundaries to the compact vector of usable observations.
    offsets = np.r_[0, np.cumsum(good)]
    counts = np.r_[0, np.cumsum(valid)]
    x, y = z[good], log_q[good]
    errors = None if log_err is None else log_err[good]
    grid = z.astype(float, copy=False).tobytes()
    width = floors.astype(float, copy=True)
    slope, sigma, resolution = (np.full(z.shape, np.nan) for _ in range(3))
    active = np.arange(z.size)
    while active.size:
        lo, hi = _window_bounds(grid, width.tobytes())
        left, right = lo[active], hi[active]
        fit, err = _batch_slopes(x, y, errors, offsets[left], offsets[right])
        rel = np.abs(np.divide(err, fit, out=np.full_like(err, np.inf),
                               where=np.isfinite(fit) & (fit != 0)))
        last = width[active] >= maximum
        accept = (counts[right]-counts[left] >= 3) & ((rel <= target) | last)
        ids = active[accept]
        slope[ids], sigma[ids], resolution[ids] = fit[accept], err[accept], width[ids]
        active = active[~(accept | last)]
        width = np.minimum(maximum, width + step)
    return slope, sigma, resolution


def adaptive_log_derivative(
    altitude_m,
    positive_quantity,
    relative_uncertainty=None,
    base_window_m=300.0,
    maximum_window_m=2_000.0,
    target_relative_uncertainty=0.20,
    valid_mask=None,
    minimum_window_profile_m=None,
    optimized=False,
):
    """
    Estimate d/dz log(quantity) with centered local weighted fits.

    The fit window grows until the slope uncertainty is acceptable or the
    configured maximum is reached. An optional per-bin minimum increases the
    starting window with altitude. Returned width is fit support, not a measured
    effective resolution. Omitting the profile preserves the original algorithm.
    """
    z = validate_altitude(altitude_m)
    quantity = as_profile(positive_quantity, "positive_quantity")
    require_same_shape(z, positive_quantity=quantity)
    valid = np.isfinite(quantity) & (quantity > 0)
    if valid_mask is not None:
        valid &= np.asarray(valid_mask, dtype=bool)

    log_quantity = np.full(z.shape, np.nan)
    log_quantity[valid] = np.log(quantity[valid])
    log_error = None
    if relative_uncertainty is not None:
        log_error = as_profile(relative_uncertainty, "relative_uncertainty")
        require_same_shape(z, relative_uncertainty=log_error)
        log_error = np.where((log_error > 0) & np.isfinite(log_error), log_error, np.nan)

    derivative = np.full(z.shape, np.nan)
    derivative_error = np.full(z.shape, np.nan)
    effective_resolution = np.full(z.shape, np.nan)
    step = max(float(np.nanmedian(np.diff(z))), base_window_m / 4.0)
    floors = np.full(z.shape, base_window_m) if minimum_window_profile_m is None else np.asarray(minimum_window_profile_m, dtype=float)
    if floors.shape != z.shape or not np.all(np.isfinite(floors)) or np.any(floors < base_window_m) or np.any(floors > maximum_window_m):
        raise ValueError('Minimum window profile must match altitude and lie between base and maximum widths')

    if optimized:
        return _adaptive_batch(z, log_quantity, log_error, valid, floors, step,
                               maximum_window_m, target_relative_uncertainty)
    for index, center in enumerate(z):
        window = float(floors[index])
        while True:
            inside = valid & (np.abs(z - center) <= window / 2.0)
            slope, slope_error = _weighted_slope(
                z[inside],
                log_quantity[inside],
                None if log_error is None else log_error[inside],
            )
            relative_error = abs(slope_error / slope) if np.isfinite(slope) and slope != 0 else np.inf
            enough = np.count_nonzero(inside) >= 3
            if enough and (relative_error <= target_relative_uncertainty or window >= maximum_window_m):
                derivative[index] = slope
                derivative_error[index] = slope_error
                effective_resolution[index] = window
                break
            if window >= maximum_window_m:
                break
            window = min(maximum_window_m, window + step)

    return derivative, derivative_error, effective_resolution

def raman_particle_extinction(
    altitude_m,
    raman_rcs,
    reference_number_density,
    alpha_molecular_elastic,
    alpha_molecular_raman,
    elastic_wavelength_nm,
    raman_wavelength_nm,
    angstrom_exponent=1.0,
    raman_uncertainty=None,
    quality_flags=None,
    derivative_window_m=300.0,
    maximum_derivative_window_m=2_000.0,
    target_relative_uncertainty=0.20,
    minimum_window_profile_m=None,
    optimized=False,
):
    """Retrieve particle extinction at the elastic wavelength from Raman RCS."""
    z = validate_altitude(altitude_m)
    signal = as_profile(raman_rcs, "raman_rcs")
    density = as_profile(reference_number_density, "reference_number_density")
    alpha_m0 = as_profile(alpha_molecular_elastic, "alpha_molecular_elastic")
    alpha_mr = as_profile(alpha_molecular_raman, "alpha_molecular_raman")
    require_same_shape(
        z,
        raman_rcs=signal,
        reference_number_density=density,
        alpha_molecular_elastic=alpha_m0,
        alpha_molecular_raman=alpha_mr,
    )

    valid = np.isfinite(signal) & np.isfinite(density) & (signal > 0) & (density > 0)
    if quality_flags is not None:
        flags = np.asarray(quality_flags, dtype=np.uint16)
        require_same_shape(z, quality_flags=flags)
        valid &= flags == QualityFlag.GOOD

    ratio = np.full(z.shape, np.nan)
    ratio[valid] = density[valid] / signal[valid]
    ratio_relative_error = None
    if raman_uncertainty is not None:
        error = as_profile(raman_uncertainty, "raman_uncertainty")
        require_same_shape(z, raman_uncertainty=error)
        ratio_relative_error = np.divide(
            error,
            signal,
            out=np.full(z.shape, np.nan),
            where=valid & (error > 0),
        )

    log_derivative, derivative_error, effective_resolution = adaptive_log_derivative(
        z,
        ratio,
        relative_uncertainty=ratio_relative_error,
        base_window_m=derivative_window_m,
        maximum_window_m=maximum_derivative_window_m,
        target_relative_uncertainty=target_relative_uncertainty,
        valid_mask=valid,
        minimum_window_profile_m=minimum_window_profile_m, optimized=optimized,
    )
    wavelength_factor = 1.0 + (elastic_wavelength_nm / raman_wavelength_nm) ** angstrom_exponent
    extinction = (log_derivative - alpha_m0 - alpha_mr) / wavelength_factor
    extinction_error = derivative_error / wavelength_factor
    extinction[~valid] = np.nan
    extinction_error[~valid] = np.nan
    return extinction, extinction_error, effective_resolution

def select_reference_window(
    altitude_m,
    measured_profile,
    molecular_profile,
    quality_flags,
    signal_uncertainty=None,
    search_min_m=5_000.0,
    search_max_m=12_000.0,
    window_m=1_000.0,
    minimum_snr=3.0,
):
    """Return indices for the best aerosol-poor calibration interval."""
    z = validate_altitude(altitude_m)
    measured = as_profile(measured_profile, "measured_profile")
    molecular = as_profile(molecular_profile, "molecular_profile")
    flags = np.asarray(quality_flags, dtype=np.uint16)
    require_same_shape(z, measured_profile=measured, molecular_profile=molecular, quality_flags=flags)
    error = None if signal_uncertainty is None else as_profile(signal_uncertainty, "signal_uncertainty")
    if error is not None:
        require_same_shape(z, signal_uncertainty=error)

    candidates = []
    centers = z[(z >= search_min_m + window_m / 2) & (z <= search_max_m - window_m / 2)]
    for center in centers:
        inside = (np.abs(z - center) <= window_m / 2) & (flags == QualityFlag.GOOD)
        if np.count_nonzero(inside) < 5:
            continue
        ratio = measured[inside] / molecular[inside]
        if np.any(~np.isfinite(ratio)) or np.any(ratio <= 0):
            continue
        relative_std = np.std(ratio) / abs(np.mean(ratio))
        slope, _ = _weighted_slope(z[inside], np.log(ratio))
        slope_cost = abs(slope) * window_m
        if error is None:
            snr = np.inf
        else:
            snr = np.nanmedian(measured[inside] / error[inside])
        if snr < minimum_snr:
            continue
        score = relative_std + slope_cost + 1.0 / max(snr, 1.0)
        candidates.append((score, center, np.flatnonzero(inside)))

    if not candidates:
        raise ValueError("No valid reference interval was found; inspect masks, SNR, and search limits")
    _, center, indices = min(candidates, key=lambda item: item[0])
    return indices, center

def integrate_from_reference(values, altitude_m, reference_index):
    """Return the signed cumulative integral from z_ref to every altitude."""
    z = validate_altitude(altitude_m)
    y = as_profile(values, "values")
    require_same_shape(z, values=y)
    if not 0 <= reference_index < z.size:
        raise IndexError("reference_index is outside the profile")
    cumulative = cumulative_trapezoid(y, z, initial=0.0)
    return cumulative - cumulative[reference_index]

def raman_particle_backscatter(
    *,
    altitude_m,
    elastic_rcs,
    raman_rcs,
    reference_number_density,
    beta_molecular_elastic,
    alpha_molecular_elastic,
    alpha_molecular_raman,
    alpha_particle_elastic,
    reference_indices,
    elastic_wavelength_nm,
    raman_wavelength_nm,
    angstrom_exponent=1.0,
    reference_particle_to_molecular_ratio=0.0,
):
    """Retrieve particle backscatter at the elastic wavelength."""
    z = validate_altitude(altitude_m)
    elastic = as_profile(elastic_rcs, "elastic_rcs")
    raman = as_profile(raman_rcs, "raman_rcs")
    density = as_profile(reference_number_density, "reference_number_density")
    beta_m = as_profile(beta_molecular_elastic, "beta_molecular_elastic")
    alpha_m0 = as_profile(alpha_molecular_elastic, "alpha_molecular_elastic")
    alpha_mr = as_profile(alpha_molecular_raman, "alpha_molecular_raman")
    alpha_p0 = as_profile(alpha_particle_elastic, "alpha_particle_elastic")
    require_same_shape(
        z, elastic_rcs=elastic, raman_rcs=raman, reference_number_density=density,
        beta_molecular_elastic=beta_m, alpha_molecular_elastic=alpha_m0,
        alpha_molecular_raman=alpha_mr, alpha_particle_elastic=alpha_p0,
    )
    if not np.isfinite(reference_particle_to_molecular_ratio) or reference_particle_to_molecular_ratio < 0:
        raise ValueError("reference_particle_to_molecular_ratio must be finite and nonnegative")
    reference_indices = np.asarray(reference_indices, dtype=int)
    reference_index = int(np.round(np.mean(reference_indices)))
    beta_total_ref = np.nanmean(beta_m[reference_indices]) * (
        1.0 + reference_particle_to_molecular_ratio
    )

    alpha_pr = alpha_p0 * (elastic_wavelength_nm / raman_wavelength_nm) ** angstrom_exponent
    alpha_total_elastic = alpha_m0 + alpha_p0
    alpha_total_raman = alpha_mr + alpha_pr
    integral_elastic = integrate_from_reference(alpha_total_elastic, z, reference_index)
    integral_raman = integrate_from_reference(alpha_total_raman, z, reference_index)

    signal_ratio = (
        raman[reference_index] * elastic * density
        / (elastic[reference_index] * raman * density[reference_index])
    )
    transmission_ratio = np.exp(integral_elastic - integral_raman)
    beta_total = beta_total_ref * signal_ratio * transmission_ratio
    beta_particle = beta_total - beta_m
    return beta_particle, beta_total

def klett_fernald_particle_backscatter(
    *,
    altitude_m,
    elastic_rcs,
    beta_molecular,
    reference_indices,
    particle_lidar_ratio_sr,
    molecular_lidar_ratio_sr=8.0 * np.pi / 3.0,
    reference_particle_to_molecular_ratio=0.0,
):
    """Retrieve particle backscatter with a fixed-boundary Klett-Fernald solution."""
    z = validate_altitude(altitude_m)
    signal = as_profile(elastic_rcs, "elastic_rcs")
    beta_m = as_profile(beta_molecular, "beta_molecular")
    require_same_shape(z, elastic_rcs=signal, beta_molecular=beta_m)
    if particle_lidar_ratio_sr <= 0:
        raise ValueError("particle_lidar_ratio_sr must be positive")
    if not np.isfinite(reference_particle_to_molecular_ratio) or reference_particle_to_molecular_ratio < 0:
        raise ValueError("reference_particle_to_molecular_ratio must be finite and nonnegative")

    reference_indices = np.asarray(reference_indices, dtype=int)
    reference_index = int(np.round(np.mean(reference_indices)))
    beta_total_ref = np.nanmean(beta_m[reference_indices]) * (
        1.0 + reference_particle_to_molecular_ratio
    )

    molecular_integral = cumulative_trapezoid(beta_m, z, initial=0.0)
    transformed_signal = signal * np.exp(
        -2.0 * (particle_lidar_ratio_sr - molecular_lidar_ratio_sr) * molecular_integral
    )
    signal_integral = integrate_from_reference(transformed_signal, z, reference_index)
    denominator = (
        transformed_signal[reference_index] / beta_total_ref
        - 2.0 * particle_lidar_ratio_sr * signal_integral
    )
    stable = np.isfinite(denominator) & (denominator > 0)
    beta_total = np.full(z.shape, np.nan)
    beta_total[stable] = transformed_signal[stable] / denominator[stable]
    beta_particle = beta_total - beta_m
    return beta_particle, beta_total, stable

def particle_depolarization_ratio(
    volume_depolarization,
    beta_particle,
    beta_molecular,
    molecular_depolarization,
    denominator_tolerance=1e-12,
):
    """Calculate particle linear depolarization ratio and a stability mask."""
    delta_v = as_profile(volume_depolarization, "volume_depolarization")
    beta_p = as_profile(beta_particle, "beta_particle")
    beta_m = as_profile(beta_molecular, "beta_molecular")
    delta_m = np.broadcast_to(np.asarray(molecular_depolarization, dtype=float), delta_v.shape)
    require_same_shape(delta_v, beta_particle=beta_p, beta_molecular=beta_m)
    backscatter_ratio = np.divide(
        beta_p + beta_m,
        beta_m,
        out=np.full(delta_v.shape, np.nan),
        where=beta_m > 0,
    )
    numerator = (1 + delta_m) * delta_v * backscatter_ratio - (1 + delta_v) * delta_m
    denominator = (1 + delta_m) * backscatter_ratio - (1 + delta_v)
    stable = np.isfinite(denominator) & (np.abs(denominator) > denominator_tolerance)
    delta_p = np.divide(
        numerator,
        denominator,
        out=np.full(delta_v.shape, np.nan),
        where=stable,
    )
    return delta_p, stable


def particle_lidar_ratio(alpha_particle, beta_particle, minimum_backscatter=1e-12):
    """Calculate particle lidar ratio only where particle backscatter is stable."""
    alpha_p = as_profile(alpha_particle, "alpha_particle")
    beta_p = as_profile(beta_particle, "beta_particle")
    require_same_shape(alpha_p, beta_particle=beta_p)
    valid = np.isfinite(alpha_p) & np.isfinite(beta_p) & (beta_p > minimum_backscatter)
    ratio = np.divide(alpha_p, beta_p, out=np.full(alpha_p.shape, np.nan), where=valid)
    return ratio, valid

def extrapolate_ground_extinction(z, alpha, flags, search_max_m=1000., ground_m=0.):
    """Extend the lowest good maximum down to ground, replacing finite bins too."""
    if not np.isfinite(ground_m) or not np.isfinite(search_max_m) or search_max_m <= 0:
        raise ValueError("Ground altitude must be finite and search height finite and positive")
    result = np.array(alpha, dtype=float, copy=True)
    mask = np.zeros_like(result, dtype=bool)
    above = z >= ground_m
    valid = above & np.isfinite(result)
    source = valid & (z < ground_m + search_max_m) & (flags == QualityFlag.GOOD)
    if source.any():
        peak = result[source].max()
        if peak >= 0:
            mask = above & (z < z[source][np.argmax(result[source])]) & ((flags & int(QualityFlag.CLOUD)) == 0)
            result[mask] = peak
    return result, mask


def retrieve_optical_products(
    *,
    altitude_m,
    elastic_rcs,
    raman_rcs,
    raman_uncertainty,
    reference_number_density,
    beta_molecular_elastic,
    alpha_molecular_elastic,
    alpha_molecular_raman,
    overlap_complete,
    cloud_mask,
    volume_depolarization=None,
    molecular_depolarization=0.0037,
    config,
    ground_shift=0., optimized=False,
):
    """Run the clean Raman optical-product retrieval in a fixed order."""
    z = validate_altitude(altitude_m)
    flags = build_quality_flags(
        raman_rcs,
        signal_uncertainty=raman_uncertainty,
        overlap_complete=overlap_complete,
        cloud_mask=cloud_mask,
        minimum_snr=config.minimum_snr,
    )
    minimum_windows = None
    if getattr(config, 'altitude_dependent_smoothing', False):
        start = config.smoothing_start_altitude_m
        end = config.smoothing_end_altitude_m
        upper = config.smoothing_upper_window_m
        if not np.all(np.isfinite([start, end, upper])) or end <= start or not config.derivative_window_m <= upper <= config.maximum_derivative_window_m:
            raise ValueError('Altitude smoothing requires increasing heights and base <= upper window <= maximum')
        minimum_windows = np.interp(z, [start, end], [config.derivative_window_m, upper])
    alpha_p, alpha_error, effective_resolution = raman_particle_extinction(
        z, raman_rcs, reference_number_density,
        alpha_molecular_elastic, alpha_molecular_raman,
        config.elastic_wavelength_nm, config.raman_wavelength_nm,
        angstrom_exponent=config.angstrom_exponent,
        raman_uncertainty=raman_uncertainty,
        quality_flags=flags,
        derivative_window_m=config.derivative_window_m,
        maximum_derivative_window_m=config.maximum_derivative_window_m,
        target_relative_uncertainty=config.target_relative_uncertainty,
        minimum_window_profile_m=minimum_windows, optimized=optimized,
    )
    reference_indices, reference_center_m = select_reference_window(
        z, elastic_rcs, beta_molecular_elastic, flags,
        search_min_m=config.reference_search_min_m,
        search_max_m=config.reference_search_max_m,
        window_m=config.reference_window_m,
        minimum_snr=config.minimum_snr,
    )
    ground_mask = None
    ground_sigma = None
    if getattr(config, "extrapolat_alpha_ground", False):
        alpha_p, ground_mask = extrapolate_ground_extinction(
            z, alpha_p, flags, getattr(config, "alpha_ground_search_max_m", 1000.),
            getattr(config, "alpha_ground_altitude_m", 0.))
        # Extrapolated bins have no local derivative fit or resolution.
        alpha_error = np.where(ground_mask, np.nan, alpha_error)
        if ground_mask.any() and getattr(config, "propagate_alpha_ground_uncertainty", False):
            fraction = config.alpha_ground_relative_uncertainty
            if not np.isfinite(fraction) or not 0 <= fraction <= 1:
                raise ValueError("Ground relative uncertainty must be in [0, 1]")
            ground = getattr(config, "alpha_ground_altitude_m", 0.)
            sources = ((z >= ground) & (z < ground + config.alpha_ground_search_max_m)
                       & ~ground_mask & (flags == QualityFlag.GOOD) & np.isfinite(alpha_p))
            peak = np.flatnonzero(sources)[np.argmax(alpha_p[sources])]
            # One coherent model perturbation across the extrapolated layer.
            ground_sigma = np.zeros_like(alpha_p)
            ground_sigma[ground_mask] = (fraction * alpha_p[peak] *
                (z[peak] - z[ground_mask]) / (z[peak] - ground))
            alpha_p = alpha_p + ground_shift * ground_sigma
            # The shared peak fit is the statistical fallback, not an independent draw per bin.
            alpha_error[ground_mask] = alpha_error[peak]
        effective_resolution = np.where(ground_mask, np.nan, effective_resolution)
    beta_p, beta_total = raman_particle_backscatter(
        altitude_m=z,
        elastic_rcs=elastic_rcs,
        raman_rcs=raman_rcs,
        reference_number_density=reference_number_density,
        beta_molecular_elastic=beta_molecular_elastic,
        alpha_molecular_elastic=alpha_molecular_elastic,
        alpha_molecular_raman=alpha_molecular_raman,
        alpha_particle_elastic=alpha_p,
        reference_indices=reference_indices,
        elastic_wavelength_nm=config.elastic_wavelength_nm,
        raman_wavelength_nm=config.raman_wavelength_nm,
        angstrom_exponent=config.angstrom_exponent,
        reference_particle_to_molecular_ratio=getattr(config, "reference_particle_to_molecular_ratio", 0.0),
    )
    lidar_ratio, lidar_ratio_valid = particle_lidar_ratio(alpha_p, beta_p)
    result = {
        "altitude_m": z,
        "particle_extinction_m-1": alpha_p,
        "particle_extinction_uncertainty_m-1": alpha_error,
        "effective_vertical_resolution_m": effective_resolution,
        "particle_backscatter_m-1_sr-1": beta_p,
        "total_backscatter_m-1_sr-1": beta_total,
        "particle_lidar_ratio_sr": lidar_ratio,
        "quality_flags": flags,
        "reference_indices": reference_indices,
        "reference_center_m": reference_center_m,
        "reference_particle_to_molecular_ratio": getattr(config, "reference_particle_to_molecular_ratio", 0.0),
        "lidar_ratio_valid": lidar_ratio_valid,
    }
    if ground_mask is not None:
        result["particle_extinction_ground_extrapolated"] = ground_mask
        if ground_sigma is not None:
            result["particle_extinction_uncertainty_m-1_extrapolation"] = ground_sigma
            result["ground_relative_uncertainty_assumed"] = fraction
    if volume_depolarization is not None:
        delta_p, delta_valid = particle_depolarization_ratio(
            volume_depolarization, beta_p, beta_molecular_elastic, molecular_depolarization
        )
        result["particle_depolarization_ratio"] = delta_p
        result["particle_depolarization_valid"] = delta_valid
    return result

def retrieve_elastic_backscatter(inputs, config):
    """Run the fixed-boundary elastic inversion below its reference bin."""
    z = validate_altitude(inputs['altitude_m'])
    signal = inputs['elastic_rcs']
    molecular = inputs['beta_molecular_elastic']
    flags = build_quality_flags(signal, overlap_complete=inputs['overlap_complete'],
                                cloud_mask=inputs['cloud_mask'], minimum_snr=config.minimum_snr)
    require_same_shape(z, elastic_rcs=signal, molecular_backscatter=molecular)
    indices, center = select_reference_window(
        z, signal, molecular, flags, search_min_m=config.reference_search_min_m,
        search_max_m=config.reference_search_max_m, window_m=config.reference_window_m)
    ratio = getattr(config, 'reference_particle_to_molecular_ratio', 0.0)
    particle, total, stable = klett_fernald_particle_backscatter(
        altitude_m=z, elastic_rcs=signal, beta_molecular=molecular,
        reference_indices=indices, particle_lidar_ratio_sr=config.particle_lidar_ratio_sr,
        reference_particle_to_molecular_ratio=ratio)
    reference_index = int(np.round(np.mean(indices)))
    valid = stable & (np.arange(z.size) <= reference_index) & (flags == QualityFlag.GOOD)
    return {
        'altitude_m': z, 'wavelength_nm': config.elastic_wavelength_nm,
        'nominal_wavelength_nm': 1064, 'backscatter_method': 'Klett-Fernald',
        'particle_backscatter_m-1_sr-1': np.where(valid, particle, np.nan),
        'total_backscatter_m-1_sr-1': np.where(valid, total, np.nan),
        'backscatter_valid': valid, 'quality_flags': flags,
        'reference_indices': indices, 'reference_center_m': center,
        'reference_particle_to_molecular_ratio': ratio,
        'assumed_particle_lidar_ratio_sr': config.particle_lidar_ratio_sr,
    }


def retrieve_selected_wavelengths(mapped_inputs_by_wavelength, configs, molecular_settings,
                                 *, calculate_particle_depolarization=True,
                                 min_particle_ratio=0.0, norm_volume=False,
                                 normalize_lvdr=False, normalization_window_m=500.,
                                 normalization_min_valid_points=3, ground_shift=0.,
                                 optimized=False, molecular_models=None):
    """Run the unchanged optical algorithms with matching wavelength settings.

    The dictionary keys are nominal wavelength labels; the editable config
    holds the physical laser wavelength. Model settings use temperature in K.
    No file access occurs. Results and molecular-model provenance stay separate.
    normalize_lvdr optionally subtracts a single molecular-reference LVDR offset
    immediately before LPDR. Original LVDR is preserved. norm_volume is retained
    as an alias. Aerosol in the reference region biases this empirical correction;
    its uncertainty is not propagated. Disabled normalization preserves baseline.
    """
    from emoral_processing.molecular_properties import molecular_depolarization_gaussian
    from emoral_processing.depolarization import particle_depolarization, normalize_volume_depolarization
    products = {}
    for wavelength, inputs in mapped_inputs_by_wavelength.items():
        config = configs[wavelength]
        if wavelength == 1064:
            if not ground_shift:
                products[wavelength] = retrieve_elastic_backscatter(inputs, config)
            continue
        model = molecular_models[wavelength] if molecular_models is not None else molecular_depolarization_gaussian(
            laser_wavelength_nm=config.elastic_wavelength_nm,
            **molecular_settings[wavelength])
        delta_m = np.asarray(model["molecular_depolarization"])
        if delta_m.ndim and delta_m.shape != np.shape(inputs["altitude_m"]):
            raise ValueError("Molecular temperature profile must match the altitude grid")
        # Keep the standalone legacy function compatible, but use the guarded
        # package conversion exclusively in this wavelength-aware workflow.
        optical_inputs = dict(inputs, volume_depolarization=None)
        result = retrieve_optical_products(
            **optical_inputs, config=config, molecular_depolarization=delta_m, ground_shift=ground_shift, optimized=optimized)
        volume = inputs.get("volume_depolarization")
        if not calculate_particle_depolarization:
            result["particle_depolarization_status"] = "disabled"
        elif volume is None:
            result["particle_depolarization_status"] = "unavailable: no volume ratio"
        else:
            # Keep original LVDR in the original output field; never clip the correction.
            if normalize_lvdr or norm_volume:
                volume, normalization = normalize_volume_depolarization(
                    inputs['altitude_m'], volume, delta_m, result['reference_center_m'],
                    window_m=normalization_window_m, min_valid_points=normalization_min_valid_points)
                result['volume_depolarization_corrected'] = volume.copy()
                result['volume_depolarization_normalization'] = normalization
            particle = particle_depolarization(
                volume, result["particle_backscatter_m-1_sr-1"],
                inputs["beta_molecular_elastic"], delta_m,
                backscatter_kind="particle", min_particle_ratio=min_particle_ratio)
            result["particle_depolarization_ratio"] = particle["particle_depolarization"]
            result["particle_depolarization_valid"] = particle["valid"]
            result["particle_depolarization_raw"] = particle["raw_particle_depolarization"]
            result["particle_depolarization_flags"] = particle["flags"]
            result["particle_depolarization_denominator"] = particle["denominator"]
            result["particle_to_molecular_backscatter_ratio"] = particle["particle_to_molecular_ratio"]
            result["particle_depolarization_status"] = (
                "calculated" if np.any(particle["valid"]) else "unavailable: no valid particle bins")
            result["particle_depolarization_uncertainty_status"] = (
                "not propagated: calibrated volume and particle-backscatter errors are not mapped")
        result["wavelength_nm"] = config.elastic_wavelength_nm
        result["nominal_wavelength_nm"] = wavelength
        result["molecular_depolarization_ratio"] = delta_m.copy()
        result["molecular_depolarization_model"] = model
        if inputs.get("volume_depolarization") is not None:
            result["volume_depolarization_ratio"] = np.array(inputs["volume_depolarization"], copy=True)
        products[wavelength] = result
    return products
