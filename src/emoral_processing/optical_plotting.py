"""Lightweight plotting for wavelength-keyed optical retrieval profiles.

Only NumPy and Matplotlib are required; no measurement files are opened.
"""
from collections.abc import Mapping
from typing import Any

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator, FuncFormatter

def plot_optical_products(
    products_by_wavelength: Mapping[int, Mapping[str, Any]],
    plot_options: Mapping[str, bool],
    *,
    show_uncertainty: bool = True,
    uncertainty_style: str = 'band',
    errorbar_every: int = 10,
    volume_profile: str = 'auto',
    x_limits: Mapping[str, tuple[float | None, float | None] | None] | None = None,
) -> tuple[Figure | None, dict[str, Axes], list[str]]:
    """Plot enabled, available profiles without changing or re-averaging inputs.

    Returns (figure or None, axes keyed by category, skipped category names).
    Bands/bars use supplied absolute one-sigma arrays only. Auto volume chooses
    the corrected LVDR when available. Original errors are never reused for a
    corrected profile; its error must include the normalization-offset error.
    Missing/all-NaN categories are omitted rather than creating blank panels.
    x_limits maps panel names to (lower, upper) in displayed axis units.
    Omitted panels/None use automatic limits; either endpoint may be None.
    """
    if uncertainty_style not in ('band', 'bars', 'both') or volume_profile not in ('auto', 'original', 'corrected'):
        raise ValueError('Invalid uncertainty_style or volume_profile')
    if not isinstance(errorbar_every, (int, np.integer)) or errorbar_every < 1:
        raise ValueError('errorbar_every must be a positive integer')
    specifications = {
        "extinction": ("particle_extinction_m-1", "particle_extinction_uncertainty_m-1", 1e6,
                       "Extinction", r"Extinction [$Mm^{-1}$]"),
        "backscatter": ("particle_backscatter_m-1_sr-1", "particle_backscatter_uncertainty_m-1_sr-1", 1e6,
                        "Backscatter", r"Backscatter [$Mm^{-1}\ sr^{-1}$]"),
        "particle_depolarization": ("particle_depolarization_ratio", "particle_depolarization_uncertainty", 1.,
                                    "Particle depolarization", "Particle linear depolarization [1]"),
        "volume_depolarization": ("volume_depolarization_ratio", "volume_depolarization_uncertainty", 1.,
                                  "Volume depolarization", "Volume linear depolarization [1]"),
        "lidar_ratio": ("particle_lidar_ratio_sr", "particle_lidar_ratio_uncertainty_sr", 1.,
                        "Lidar ratio", "Lidar ratio [sr]"),
    }
    if x_limits is not None and not isinstance(x_limits, Mapping):
        raise ValueError('x_limits must be a panel-name mapping or None')
    limits = {} if x_limits is None else dict(x_limits)
    unknown = (set(plot_options) | set(limits)) - set(specifications)
    if unknown:
        raise ValueError(f"Unknown plot options: {sorted(unknown)}")
    for category, bounds in limits.items():
        if bounds is None:
            continue
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError(f'{category}: x limits must be (lower, upper) or None')
        if any(v is not None and (not np.isscalar(v) or not np.isreal(v) or not np.isfinite(v)) for v in bounds):
            raise ValueError(f'{category}: x-limit endpoints must be finite numbers or None')
        lower, upper = bounds
        if lower is not None and upper is not None and lower >= upper:
            raise ValueError(f'{category}: lower x limit must be smaller than upper')
    available, skipped = {}, []
    uncertainty_notes = []
    for category, (key, error_key, scale, title, label) in specifications.items():
        if not plot_options.get(category, False):
            continue
        curves = []
        for wavelength, product in products_by_wavelength.items():
            plot_key, plot_error_key = key, error_key
            normalized = False
            if category == 'volume_depolarization' and volume_profile != 'original':
                if product.get('volume_depolarization_corrected') is not None:
                    plot_key = 'volume_depolarization_corrected'
                    plot_error_key = 'volume_depolarization_corrected_uncertainty'
                    normalized = product.get('volume_depolarization_normalization', {}).get('applied', False)
                    if product.get('volume_depolarization_normalization', {}).get('applied') is False:
                        plot_error_key = error_key
                elif volume_profile == 'corrected':
                    continue
            if product.get(plot_key) is None:
                continue
            z = np.asarray(product["altitude_m"], dtype=float)
            values = np.asarray(product[plot_key], dtype=float)
            if z.ndim != 1 or values.shape != z.shape:
                raise ValueError(f"{wavelength} nm {key} must match its 1-D altitude grid")
            valid = np.isfinite(z) & np.isfinite(values)
            if not np.any(valid):
                continue
            # Preserve gaps: mask invalid points instead of joining across them.
            values = np.where(valid, values * scale, np.nan)
            error = None
            if show_uncertainty and product.get(plot_error_key) is not None:
                error = np.asarray(product[plot_error_key], dtype=float)
                if error.shape != z.shape:
                    raise ValueError(f"{wavelength} nm {error_key} must match altitude")
                error = np.where(valid & np.isfinite(error) & (error >= 0), error * scale, np.nan)
                if np.any(np.isfinite(error)):
                    note = product.get(plot_error_key + '_source')
                    if note is None and category == 'extinction':
                        note = 'Extinction fit-based statistical error only; systematic/calibration uncertainties excluded'
                    if note and note not in uncertainty_notes:
                        uncertainty_notes.append(note)
            curves.append((wavelength, z / 1e3, values, error, normalized))
        if curves:
            available[category] = curves
        else:
            skipped.append(category)
    if not available:
        return None, {}, skipped
    fig, array = plt.subplots(1, len(available), figsize=(3.4 * len(available), 5.5),
                              sharey=True, squeeze=False, layout="constrained")
    axes = {}
    styles = {355: ("blue", "-"), 532: ("green", "-"), 1064: ("red", "-")}
    for axis, (category, curves) in zip(array[0], available.items()):
        axes[category] = axis
        missing_errors = []
        for wavelength, altitude, values, error, normalized in curves:
            color, linestyle = styles.get(wavelength, ("#333333", ":"))
            axis.plot(values, altitude, color=color, linestyle=linestyle,
                      linewidth=1.6, label=f"{wavelength} nm" + (' (normalized)' if normalized else ''))
            if error is not None:
                if uncertainty_style in ('band', 'both'):
                    axis.fill_betweenx(altitude, values - error, values + error,
                                       color=color, alpha=.15, linewidth=0)
                if uncertainty_style in ('bars', 'both'):
                    ix = np.arange(0, len(values), errorbar_every)
                    ix = ix[np.isfinite(values[ix]) & np.isfinite(error[ix])]
                    axis.errorbar(values[ix], altitude[ix], xerr=error[ix], fmt='none',
                                  ecolor=color, alpha=.65, elinewidth=.7, capsize=0)
            if show_uncertainty and (error is None or not np.any(np.isfinite(error))):
                missing_errors.append(str(wavelength))
        if missing_errors:
            axis.text(.02, .01, 'Uncertainty unavailable: '+', '.join(missing_errors)+' nm',
                      transform=axis.transAxes, fontsize=7, va='bottom')
        axis.set_title(specifications[category][3], fontsize=10)
        axis.set_xlabel(specifications[category][4])
        axis.axvline(0, color="black", linewidth=.8)
        axis.set_ylim(bottom=0)
        axis.grid(alpha=.3)
        axis.legend(fontsize=9, loc='upper right')
        if limits.get(category) is not None:
            lower, upper = limits[category]
            axis.set_xlim(left=lower, right=upper)
    array[0, 0].set_ylabel("Altitude [km a.g.l.]")
    array[0, 0].yaxis.set_major_locator(MultipleLocator(1))
    array[0, 0].yaxis.set_minor_locator(MultipleLocator(0.5))

    array[0, 0].tick_params(axis='y', which='major', length=6)
    array[0, 0].tick_params(axis='y', which='minor', length=3)
    # show the y-ticks for every 1 km
    # array[0.0].set
    if uncertainty_notes:
        import textwrap
        fig.supxlabel('\n'.join(textwrap.fill(note, width=100) for note in uncertainty_notes), fontsize=8)
    return fig, axes, skipped
