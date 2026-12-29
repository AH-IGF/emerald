"""Optical error estimates from already-open, selected, PRE-ROLLING profiles.

No I/O. Nominal products are unchanged. Supplied errors use Gaussian Monte Carlo;
fallback uses paired moving time blocks and repeats the complete retrieval.
"""
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from time import perf_counter
import warnings
import numpy as np


ERROR_FIELDS = {
    'particle_extinction_m-1': 'particle_extinction_uncertainty_m-1',
    'particle_backscatter_m-1_sr-1': 'particle_backscatter_uncertainty_m-1_sr-1',
    'volume_depolarization_ratio': 'volume_depolarization_uncertainty',
    'volume_depolarization_corrected': 'volume_depolarization_corrected_uncertainty',
    'particle_depolarization_ratio': 'particle_depolarization_uncertainty',
    'particle_lidar_ratio_sr': 'particle_lidar_ratio_uncertainty_sr',
}


@dataclass(frozen=True)
class OpticalUncertaintyOptions:
    enabled: bool = True
    mode: str = 'auto'  # auto, supplied, bootstrap
    relative_error_variable: str = 'range_corrected_signal_relative_uncertainty'
    absolute_error_variable: str = 'range_corrected_signal_absolute_uncertainty'
    relative_error_scale: float = 1.0  # fractional 1-sigma; use .01 for percent
    n_resamples: int = 64
    block_length: int | None = None  # default ceil(sqrt(N)), a tunable heuristic
    minimum_blocks: int = 4
    minimum_valid_fraction: float = .8
    seed: int = 20261124
    supplied_correlation: str = 'independent'  # or fully_correlated (sensitivity case)
    time_spacing_tolerance: float = .01
    maximum_gap_factor: float = 1.5
    volume_error_variable: str | None = 'volume_depolarization_uncertainty'
    volume_error_scale: float = 1.0  # absolute sigma in the mapped variable's native units
    irregular_time_policy: str = 'raise'  # split in the release notebook
    optimized: bool = False
    parallel: bool = False
    n_jobs: int = 4
    show_progress: bool = False


def estimate_optical_uncertainty(dataset, nominal, retrieve, *, options=None,
                                 signal_variable='range_corrected_signal',
                                 time_dimension='time', channel_dimension='channel',
                                 signal_channels=None, excluded_products=(), volume_variable=None):
    """Return new product dictionaries with propagated errors and provenance.

    ``dataset`` must contain the selected interval before time/height rolling.
    ``retrieve(trial)`` repeats exactly the nominal rolling, mapping, reference
    selection, calibration and normalization, returning wavelength-keyed products.
    No extra noise is added in bootstrap mode. All channels/variables share each
    resampled time index, preserving within-block and cross-channel structure.

    Supplied errors are converted BEFORE averaging: sigma=abs(RCS)*relative_error.
    Their one-sigma/Gaussian interpretation and the chosen correlation model are
    explicit assumptions, not information inferred from the data. Calibration
    and molecular systematic errors are not added. No mode double-counts supplied
    errors and empirical scatter. With insufficient support no bars are invented.

    Exclude products dependent on unprovided uncertain inputs, e.g. mapped LVDR
    held fixed in supplied-RCS mode. Standard deviation across retrieval draws is
    already an error of the retrieved average; do not divide by sqrt(draw count).
    Invalid draws are counted; conditional errors require the valid fraction.
    """
    opt = options or OpticalUncertaintyOptions()
    out = {w: dict(p) for w, p in nominal.items()}
    if not opt.enabled:
        return out
    if opt.mode not in ('auto', 'supplied', 'bootstrap'):
        raise ValueError('Uncertainty mode must be auto, supplied or bootstrap')
    if not isinstance(opt.n_resamples, int) or opt.n_resamples < 2:
        raise ValueError('At least two uncertainty resamples are required')
    if not 0 < opt.minimum_valid_fraction <= 1:
        raise ValueError('minimum_valid_fraction must be in (0,1]')
    if not isinstance(opt.minimum_blocks, int) or opt.minimum_blocks < 2:
        raise ValueError('minimum_blocks must be at least two')
    supplied = opt.mode == 'supplied' or (opt.mode == 'auto' and opt.relative_error_variable in dataset)
    if supplied and opt.relative_error_variable not in dataset:
        raise ValueError('Requested relative uncertainty variable is missing')
    method = 'supplied_relative_error_mc' if supplied else 'paired_time_block_bootstrap'
    label = ('Input-reported uncertainty (1 sigma assumed); calibration/systematic effects not added'
             if supplied else 'Estimated statistical uncertainty only (1 sigma); systematic/calibration uncertainties excluded')
    info = dict(method=method, label=label, seed=opt.seed, requested_resamples=opt.n_resamples,
                minimum_valid_fraction=opt.minimum_valid_fraction,
                systematic_uncertainty_added=False, status='pending')

    def unavailable(reason):
        if not supplied and opt.irregular_time_policy == 'split':
            warnings.warn(f'Bootstrap skipped: {reason}. Nominal retrieval retained.', UserWarning, stacklevel=2)
        # Existing extinction fit uncertainty remains available and is not relabelled.
        for p in out.values():
            p['uncertainty_provenance'] = dict(info, status='unavailable', reason=reason)
        return out

    # A time-dependent mapped LVDR is resampled jointly in bootstrap mode.
    # Otherwise use absolute 1-sigma errors, or report beta-only LPDR explicitly.
    volume_sigma = None
    paired_groups = None
    if volume_variable is not None:
        volume = dataset[volume_variable]
        if not supplied and time_dimension in volume.dims:
            info['lvdr_method'] = 'paired time bootstrap'
        elif opt.volume_error_variable and opt.volume_error_variable in dataset:
            err = dataset[opt.volume_error_variable]
            if set(err.dims) != set(volume.dims):
                raise ValueError('LVDR error dimensions must match mapped LVDR')
            if not np.isfinite(opt.volume_error_scale) or opt.volume_error_scale <= 0:
                raise ValueError('LVDR error scale must be finite and positive')
            volume_sigma = err.transpose(*volume.dims).astype(float) * opt.volume_error_scale
            if bool(((volume_sigma < 0) | ~np.isfinite(volume_sigma)).where(np.isfinite(volume), False).any()):
                raise ValueError('Finite LVDR requires finite nonnegative absolute errors')
            info.update(lvdr_method='Gaussian absolute 1-sigma, independent of RCS and across bins',
                        lvdr_error_variable=opt.volume_error_variable, lvdr_error_scale=opt.volume_error_scale)
        else:
            excluded_products = tuple(excluded_products) + ('volume_depolarization_ratio', 'volume_depolarization_corrected')
            info['lvdr_method'] = 'fixed LVDR: no mapped error; LPDR conditional on LVDR'
    fields = {(w, key): error for w, p in out.items() for key, error in ERROR_FIELDS.items()
              if key in p and key not in excluded_products}
    counts = {k: np.zeros(np.shape(out[k[0]][k[1]]), dtype=int) for k in fields}
    means = {k: np.zeros_like(v, dtype=float) for k, v in counts.items()}
    m2 = {k: np.zeros_like(v, dtype=float) for k, v in counts.items()}
    rng = np.random.default_rng(opt.seed)
    upstream_window = dataset.attrs.get('lidar_signal_temporal_smoothing_profiles', 1)
    if not isinstance(upstream_window, (int, np.integer)) or upstream_window < 1:
        raise ValueError('Invalid upstream temporal smoothing metadata')
    info['upstream_temporal_smoothing_profiles'] = int(upstream_window)
    if supplied:
        import xarray as xr
        if signal_variable not in dataset:
            raise ValueError('Signal variable is missing')
        signal, relative = dataset[signal_variable], dataset[opt.relative_error_variable]
        if signal_channels is not None:
            signal = signal.sel({channel_dimension: list(signal_channels)})
            relative = relative.sel({channel_dimension: list(signal_channels)})
        if set(signal.dims) != set(relative.dims):
            raise ValueError('Relative errors must have the same dimensions as signals')
        signal, relative = xr.align(signal, relative.transpose(*signal.dims), join='exact')
        if not np.isfinite(opt.relative_error_scale) or opt.relative_error_scale <= 0:
            raise ValueError('relative_error_scale must be finite and positive')
        units = str(relative.attrs.get('units', '')).lower()
        if units in ('%', 'percent', 'percentage') and opt.relative_error_scale != .01:
            raise ValueError('Percent errors require relative_error_scale=0.01')
        if opt.supplied_correlation not in ('independent', 'fully_correlated'):
            raise ValueError('Unsupported supplied error correlation model')
        if upstream_window > 1 and opt.supplied_correlation == 'independent':
            raise ValueError('Input profiles are already temporally smoothed; independent-error Monte Carlo is inappropriate. Use bootstrap with adequate blocks or supply an appropriate covariance model.')
        values = np.asarray(signal.values, dtype=float)
        rel = np.asarray(relative.values, dtype=float)*opt.relative_error_scale
        if np.any(np.isfinite(values) & np.isfinite(rel) & (rel < 0)):
            raise ValueError('Negative relative errors on finite selected signals')
        sigma = np.abs(values)*rel
        absolute_fill_count = 0
        if opt.absolute_error_variable in dataset:
            absolute = dataset[opt.absolute_error_variable]
            if signal_channels is not None:
                absolute = absolute.sel({channel_dimension: list(signal_channels)})
            if set(absolute.dims) != set(signal.dims):
                raise ValueError('Absolute errors must match signal dimensions')
            _, absolute = xr.align(signal, absolute.transpose(*signal.dims), join='exact')
            abs_values = np.asarray(absolute.values, dtype=float)
            if np.any(np.isfinite(values) & np.isfinite(abs_values) & (abs_values < 0)):
                raise ValueError('Negative absolute errors on finite selected signals')
            fill = np.isfinite(values) & ~np.isfinite(sigma) & np.isfinite(abs_values)
            absolute_fill_count = int(fill.sum())
            sigma = np.where(fill, abs_values, sigma)
        if np.any(np.isfinite(values) & ~np.isfinite(sigma)):
            raise ValueError('Missing errors on finite selected signals; no silent statistical replacement')
        if str(relative.attrs.get('systematic_uncertainty_included', '')).lower() == 'false':
            label = 'Propagated input statistical uncertainty (1 sigma assumed); systematic/calibration uncertainties excluded'
            info['label'] = label
        info.update(relative_error_variable=opt.relative_error_variable,
                    relative_error_scale=opt.relative_error_scale,
                    absolute_error_fallback_variable=opt.absolute_error_variable,
                    absolute_error_fallback_count=absolute_fill_count,
                    correlation_assumption=opt.supplied_correlation,
                    distribution_assumption='Gaussian, supplied errors interpreted as 1-sigma')
    else:
        if opt.irregular_time_policy not in ('raise', 'split'):
            raise ValueError('irregular_time_policy must be raise or split')
        tol, gap = opt.time_spacing_tolerance, opt.maximum_gap_factor
        if not 0 <= tol < 1 or not np.isfinite(gap) or gap <= 1:
            raise ValueError('Expected tolerance in [0,1) and maximum_gap_factor > 1')
        info.update(irregular_time_policy=opt.irregular_time_policy,
                    time_spacing_tolerance=tol, maximum_gap_factor=gap)
        n = dataset.sizes.get(time_dimension, 0)
        if n < 2:
            return unavailable('Fewer than two selected time profiles before rolling')
        block = opt.block_length if opt.block_length is not None else max(upstream_window, int(np.ceil(np.sqrt(n))))
        if not isinstance(block, (int, np.integer)) or block < 1:
            raise ValueError('block_length must be a positive integer')
        if block < upstream_window:
            raise ValueError('Block length must cover known upstream temporal smoothing')
        info.update(selected_time_profiles=n, block_length=int(block),
                    available_blocks=int(n//block),
                    block_selection='user supplied' if opt.block_length is not None else 'ceil(sqrt(N)); heuristic, check sensitivity')
        eligible = np.arange(n-block+1)
        if time_dimension in dataset.coords:
            t = np.asarray(dataset[time_dimension].values)
            if np.issubdtype(t.dtype, np.unsignedinteger):
                t = t.astype(float)
            differences = np.diff(t)
            if np.issubdtype(t.dtype, np.datetime64):
                if np.any(np.isnat(t)):
                    raise ValueError('Invalid time coordinates for block resampling')
                differences = differences.astype('timedelta64[ns]').astype(float)
            elif not np.issubdtype(t.dtype, np.number):
                raise ValueError('Time coordinates must be numeric or datetime')
            if not np.all(np.isfinite(differences)) or np.any(differences <= 0):
                raise ValueError('Block resampling requires increasing time coordinates')
            cadence = np.median(differences)
            gaps = differences > gap * cadence
            irregular = ~np.isclose(differences, cadence, rtol=tol, atol=0)
            boundaries = np.flatnonzero(gaps | irregular) + 1
            if boundaries.size and opt.irregular_time_policy == 'raise':
                raise ValueError('Irregular time spacing: select a regularly sampled interval before block resampling')
            lengths = np.diff(np.r_[0, boundaries, n])
            info.update(time_segments=int(lengths.size), large_gaps=int(gaps.sum()),
                        irregular_intervals=int(irregular.sum()),
                        available_blocks=int((lengths // block).sum()))
            if boundaries.size:
                # A source block may end at a boundary, but never span it.
                eligible = eligible[np.searchsorted(boundaries, eligible, side='right') ==
                                    np.searchsorted(boundaries, eligible + block - 1, side='right')]
                omitted = int(lengths[lengths < block].sum())
                info['profiles_outside_full_blocks'] = omitted
                if omitted:
                    # Keep every profile. Partition at gaps and resample whole chunks
                    # within length classes. Each chunk has expected multiplicity one.
                    groups = {}
                    for start, size in zip(np.r_[0, boundaries], lengths):
                        for i in range(start, start + size, block):
                            length = min(block, start + size - i)
                            groups.setdefault(length, []).append(i)
                    paired_groups = groups
                    fixed = sum(k for k, v in groups.items() if len(v) == 1)
                    info.update(short_segment_profiles_retained=omitted,
                                fixed_profiles=int(fixed),
                                bootstrap_design='length-stratified blocks; singleton groups fixed')
                    if fixed:
                        warnings.warn(f'{fixed} profiles held fixed in singleton block groups; '
                                      'bootstrap uncertainty is conditional on those profiles', UserWarning)
        if info['available_blocks'] < opt.minimum_blocks:
            return unavailable('Too few time blocks for a statistical uncertainty estimate')
    if not isinstance(opt.n_jobs, int) or opt.n_jobs < 1:
        raise ValueError('n_jobs must be a positive integer')
    workers = min(opt.n_jobs, opt.n_resamples) if opt.parallel else 1
    info.update(workers=workers, optimized=opt.optimized)
    failures = 0
    started = perf_counter()

    direct_signal = supplied and opt.optimized and (
        signal_channels is None or np.array_equal(
            dataset[channel_dimension].values, list(signal_channels)))

    def make_trial():
        # Consume the RNG only on the caller thread, in original trial order.
        if supplied:
            draw = rng.standard_normal(values.shape if opt.supplied_correlation == 'independent' else ())
            trial = dataset.copy(deep=False)
            simulated = values + sigma * draw
            if direct_signal or signal_channels is None:
                if signal_channels is not None:
                    # Match the dtype conversion in the original .loc assignment.
                    simulated = simulated.astype(signal.dtype, copy=False)
                trial[signal_variable] = signal.copy(data=simulated)
            else:
                trial[signal_variable] = dataset[signal_variable].copy(deep=True)
                trial[signal_variable].loc[{channel_dimension: list(signal_channels)}] = signal.copy(data=simulated)
        else:
            if paired_groups is None:
                starts = rng.choice(eligible, size=int(np.ceil(n/block)))
                indices = np.concatenate([np.arange(start, start+block) for start in starts])[:n]
            else:
                indices = np.arange(n)
                for length, starts in paired_groups.items():
                    for dest, src in zip(starts, rng.choice(starts, size=len(starts))):
                        indices[dest:dest+length] = np.arange(src, src+length)
            trial = dataset.isel({time_dimension: indices})
            if time_dimension in dataset.coords:
                trial = trial.assign_coords({time_dimension: dataset[time_dimension]})
        if volume_sigma is not None:
            trial[volume_variable] = volume + volume_sigma * rng.standard_normal(volume.shape)
        return trial

    def evaluate(trial):
        try:
            return retrieve(trial)
        except (ValueError, FloatingPointError):
            return None

    def ordered_trials():
        if workers == 1:
            for _ in range(opt.n_resamples):
                yield evaluate(make_trial())
            return
        # Bounded queue, notebook-safe threads, ordered Welford updates.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = deque()
            for _ in range(opt.n_resamples):
                pending.append(pool.submit(evaluate, make_trial()))
                if len(pending) == workers:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()

    if opt.show_progress:
        print(f'Uncertainty: {opt.n_resamples} trials, {workers} worker(s)', flush=True)
    for done, products in enumerate(ordered_trials(), 1):
        if opt.show_progress:
            elapsed = perf_counter() - started
            eta = elapsed * (opt.n_resamples - done) / done
            print(f'[{done}/{opt.n_resamples}] {done/opt.n_resamples:.0%} | '
                  f'Elapsed {elapsed:.1f}s | Remaining ~{eta:.1f}s', flush=True)
        if products is None:
            failures += 1
            continue
        for field in fields:
            w, key = field
            if w not in products or key not in products[w]:
                continue
            a = np.asarray(products[w][key], dtype=float)
            if a.shape != counts[field].shape:
                raise ValueError('Uncertainty retrieval changed product shape')
            good = np.isfinite(a)
            count = counts[field]
            count += good
            delta = np.where(good, a-means[field], 0.)
            means[field] += delta/np.maximum(count, 1)
            m2[field] += np.where(good, delta*(a-means[field]), 0.)
    for (w, key), error in fields.items():
        p = out[w]
        count = counts[w, key]
        fraction = count/opt.n_resamples
        valid = np.isfinite(p[key]) & (count >= 2) & (fraction >= opt.minimum_valid_fraction)
        sd = np.sqrt(np.maximum(m2[w, key], 0.)/np.maximum(count-1, 1))
        if error in p:
            p[error+'_previous_estimate'] = p[error]
        p[error] = np.where(valid, sd, np.nan)
        p[error+'_valid_fraction'] = fraction
        p[error+'_valid_count'] = count
        partial = key == 'particle_depolarization_ratio' and info.get('lvdr_method', '').startswith('fixed')
        p[error+'_source'] = label + ('; LPDR conditional on fixed LVDR (backscatter only)' if partial else '')
        if key == 'particle_depolarization_ratio':
            p['particle_depolarization_uncertainty_status'] = (p[error+'_source'] if valid.any()
                else 'unavailable: insufficient valid retrieval trials')
    for p in out.values():
        p['uncertainty_provenance'] = dict(info, status='unavailable' if failures == opt.n_resamples else 'estimated', failed_resamples=failures,
                                         excluded_products=','.join(excluded_products),
                                         estimator='sample SD across retrieved replicates, conditional on valid draws')
    return out

def finish_optical_uncertainty(products, shifted_retrieval=None):
    """Combine independent retrieval errors with a coherent +/-1 ground sensitivity.

    shifted_retrieval(sign) reruns the nominal inputs, including Raman transmission,
    LVDR normalization and LPDR QC. No extra random perturbations or fit double count.
    """
    alpha = ERROR_FIELDS['particle_extinction_m-1']
    model_key = alpha + '_extrapolation'
    affected = [w for w, p in products.items() if model_key in p]
    if affected and shifted_retrieval is None:
        raise ValueError('Ground propagation requires a shifted retrieval callback')
    if affected:
        low, high = shifted_retrieval(-1.), shifted_retrieval(1.)
    for w, p in products.items():
        info = p.setdefault('uncertainty_provenance', {'status': 'disabled'})
        info['calibration_component'] = 'No separate calibration uncertainty propagated'
        if w in affected:
            info['ground_model'] = ('Assumed coherent linear increase towards ground; '
                                    'half difference of +/-1 trials, independent of retrieval errors')
        for key, error in ERROR_FIELDS.items():
            if key not in p:
                continue
            if w in affected and key in ('particle_backscatter_m-1_sr-1', 'particle_lidar_ratio_sr',
                                         'particle_depolarization_ratio'):
                p[error+'_extrapolation'] = np.where(np.isfinite(p[key]),
                    np.abs(high[w][key] - low[w][key]) / 2., np.nan)
            if error not in p:
                continue
            sd = np.asarray(p[error], float)
            if error == alpha and error+'_previous_estimate' in p and not np.isfinite(sd).any():
                sd = np.asarray(p[error+'_previous_estimate'], float)
                p.pop(error+'_source', None)
            source = p.get(error+'_source', 'Extinction fit only; peak fit shared below peak')
            component = '_input' if info.get('method') == 'supplied_relative_error_mc' and error+'_source' in p else '_statistical'
            if error+'_extrapolation' in p:
                p[error+component] = sd.copy()
                sd = np.hypot(sd, p[error+'_extrapolation'])
                source += '; includes assumed ground extrapolation sensitivity in quadrature'
            p[error] = sd
            p[error+'_source'] = source
            if key == 'particle_depolarization_ratio':
                p['particle_depolarization_uncertainty_status'] = source if np.isfinite(sd).any() else 'unavailable: insufficient valid trials'
    return products


def report_optical_uncertainty(products):
    """Print support and reasons without exposing profile values."""
    for wave, p in products.items():
        info = p.get('uncertainty_provenance', {})
        print(f"{wave} nm uncertainty:", info.get('method', ''), info.get('status', ''),
              info.get('reason', ''), info.get('lvdr_method', ''))
        if 'failed_resamples' in info:
            print("  Failed trials:", info['failed_resamples'], "of", info['requested_resamples'],
                  "| minimum valid fraction:", info['minimum_valid_fraction'])
        if info.get('fixed_profiles'):
            print("  Profiles held fixed:", info['fixed_profiles'])
        for key, error in ERROR_FIELDS.items():
            if key not in p:
                continue
            valid = np.isfinite(p[key])
            count = np.count_nonzero(valid & np.isfinite(p.get(error, np.nan)))
            reason = ''
            if not count:
                if not valid.any():
                    reason = 'no valid product bins'
                elif key in info.get('excluded_products', '').split(','):
                    reason = 'input error unavailable'
                else:
                    reason = info.get('reason') or ('insufficient valid draws or missing sensitivity' if error in p else 'no propagated errors')
            print(f"  {key}: {count}/{valid.sum()} bins with uncertainty", reason)
