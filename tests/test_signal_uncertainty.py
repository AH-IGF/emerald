"""Synthetic-only checks; no campaign inputs or notebook outputs inspected."""
import numpy as np
import pandas as pd
import xarray as xr
from emoral_processing._inelastic_products import add_lidar_signal_uncertainties as estimate

def dataset(values, seconds=None):
    return xr.Dataset({'lidar_signal': (('altitude', 'time'), [values])}, coords={
        'altitude': [2.0], 'time': pd.Timestamp('2020-01-01') + pd.to_timedelta(
            seconds if seconds is not None else np.arange(len(values))*60, unit='s')})

def test_synthetic_signal_uncertainties():
    d = dataset(np.arange(11.0))
    u = estimate(d)
    averaged = estimate(d, temporal_smoothing_profiles=3)
    np.testing.assert_allclose(averaged.lidar_signal_absolute_uncertainty.values[0,5],
                               u.lidar_signal_absolute_uncertainty.values[0,5]/np.sqrt(3))
    np.testing.assert_allclose(u.range_corrected_signal_absolute_uncertainty,
                               4*u.lidar_signal_absolute_uncertainty)
    missing = estimate(dataset([1, 2, np.nan, 4, 5]), temporal_smoothing_profiles=3)
    assert np.isnan(missing.lidar_signal.values[0,2])
    gaps = estimate(dataset([1, 2, 100, 101], [0,60,600,660]), temporal_smoothing_profiles=3)
    assert gaps.lidar_signal.values[0,1] == 1.5
    incomplete = estimate(dataset([1]))
    assert incomplete.uncertainty_incomplete_flag.item() == 1
    assert np.isnan(incomplete.lidar_signal_absolute_uncertainty.item())
