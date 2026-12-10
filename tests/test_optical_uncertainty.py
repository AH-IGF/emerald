"""Synthetic uncertainty tests. No measurements or loader cells are used."""
import unittest
from dataclasses import replace
import numpy as np
import xarray as xr
from emoral_processing.optical_uncertainty import estimate_optical_uncertainty, OpticalUncertaintyOptions
from emoral_processing.optical_export import optical_products_to_dataset


def data(n=32, errors=False):
    rng=np.random.default_rng(5)
    a=10+rng.normal(size=(2,n,5))
    ds=xr.Dataset({'range_corrected_signal':(('channel','time','altitude'),a)},
                  coords={'channel':[3,1],'time':np.arange(n),'altitude':np.arange(5.)})
    if errors:ds['range_corrected_signal_relative_uncertainty']=xr.full_like(ds.range_corrected_signal,.1)
    return ds


def retrieve(ds):
    mean=ds.range_corrected_signal.mean('time')
    p=mean.sel(channel=3).values;s=mean.sel(channel=1).values
    return {532:dict(altitude_m=ds.altitude.values,
        particle_backscatter_m_ignored=p, **{'particle_backscatter_m-1_sr-1':p+2*s},
        volume_depolarization_ratio=s/p,
        volume_depolarization_corrected=s/p-np.mean((s/p)[:2])+.004,
        particle_depolarization_ratio=2*s/p-.2,
        particle_lidar_ratio_sr=p/s)}


class UncertaintyTests(unittest.TestCase):
    def test_supplied_errors_convert_before_mean_and_include_elastic(self):
        ds=data(16,True);original=ds.copy(deep=True);nominal=retrieve(ds)
        out=estimate_optical_uncertainty(ds,nominal,retrieve,signal_channels=[3,1],
                 options=OpticalUncertaintyOptions(n_resamples=600))
        r=out[532]
        expected=np.sqrt(((ds.range_corrected_signal.sel(channel=3).values*.1)**2).sum(axis=0)+4*((ds.range_corrected_signal.sel(channel=1).values*.1)**2).sum(axis=0))/16
        np.testing.assert_allclose(r['particle_backscatter_uncertainty_m-1_sr-1'],expected,rtol=.12)
        xr.testing.assert_identical(ds,original)
        np.testing.assert_array_equal(r['particle_backscatter_m-1_sr-1'],nominal[532]['particle_backscatter_m-1_sr-1'])
        self.assertIn('supplied',r['uncertainty_provenance']['method'])
        self.assertTrue(np.all(np.isfinite(r['volume_depolarization_corrected_uncertainty'])))
        self.assertNotIn('particle_backscatter_uncertainty_m-1_sr-1',nominal[532])
        packaged=optical_products_to_dataset(out)
        self.assertIn('volume_depolarization_corrected_uncertainty',packaged)
        self.assertEqual(packaged.particle_backscatter_uncertainty_m_1_sr_1_valid_count.attrs['units'],'1')

    def test_bootstrap_preserves_pairing_and_estimates_mean_error(self):
        ds=data();ds.range_corrected_signal.loc[{'channel':1}]=2*ds.range_corrected_signal.sel(channel=3)
        out=estimate_optical_uncertainty(ds,retrieve(ds),retrieve,
             options=OpticalUncertaintyOptions(n_resamples=400,block_length=1))
        r=out[532]
        np.testing.assert_allclose(r['volume_depolarization_uncertainty'],0,atol=1e-14)
        expected=5*ds.range_corrected_signal.sel(channel=3).std('time',ddof=1).values/np.sqrt(32)
        np.testing.assert_allclose(r['particle_backscatter_uncertainty_m-1_sr-1'],expected,rtol=.15)
        self.assertIn('statistical uncertainty only',r['particle_backscatter_uncertainty_m-1_sr-1_source'])
    def test_too_few_profiles_and_no_fake_errors(self):
        ds=data(2);out=estimate_optical_uncertainty(ds,retrieve(ds),retrieve)
        self.assertEqual(out[532]['uncertainty_provenance']['status'],'unavailable')
        self.assertNotIn('particle_backscatter_uncertainty_m-1_sr-1',out[532])
    def test_percent_scale_and_invalid_reported_errors(self):
        ds=data(16,True);ds.range_corrected_signal_relative_uncertainty.attrs['units']='%'
        with self.assertRaises(ValueError):estimate_optical_uncertainty(ds,retrieve(ds),retrieve)
        out=estimate_optical_uncertainty(ds,retrieve(ds),retrieve,options=OpticalUncertaintyOptions(relative_error_scale=.01,n_resamples=4))
        self.assertEqual(out[532]['uncertainty_provenance']['relative_error_scale'],.01)
        ds.range_corrected_signal_relative_uncertainty.values[0,0,0]=np.nan
        with self.assertRaises(ValueError):estimate_optical_uncertainty(ds,retrieve(ds),retrieve,options=OpticalUncertaintyOptions(relative_error_scale=.01))
    def test_invalid_replicate_fraction_and_excluded_products(self):
        ds=data(16,True);calls=[]
        def trial(x):
            calls.append(1);r=retrieve(x)
            if len(calls)<4:r[532]['particle_lidar_ratio_sr'][:]=np.nan
            return r
        out=estimate_optical_uncertainty(ds,retrieve(ds),trial,
            options=OpticalUncertaintyOptions(n_resamples=4),excluded_products=['particle_depolarization_ratio'])
        self.assertTrue(np.isnan(out[532]['particle_lidar_ratio_uncertainty_sr']).all())
        self.assertNotIn('particle_depolarization_uncertainty',out[532])
    def test_irregular_time_rejected_and_repeatable(self):
        ds=data();ds=ds.assign_coords(time=np.r_[np.arange(31),35])
        with self.assertRaises(ValueError):estimate_optical_uncertainty(ds,retrieve(ds),retrieve)
        ds=data();opts=OpticalUncertaintyOptions(n_resamples=4)
        a=estimate_optical_uncertainty(ds,retrieve(ds),retrieve,options=opts)
        b=estimate_optical_uncertainty(ds,retrieve(ds),retrieve,options=opts)
        np.testing.assert_array_equal(a[532]['particle_backscatter_uncertainty_m-1_sr-1'],b[532]['particle_backscatter_uncertainty_m-1_sr-1'])
    def test_zero_signal_absolute_fallback_and_upstream_guard(self):
        ds=data(16,True)
        ds.range_corrected_signal.values[0,0,0]=0.
        ds.range_corrected_signal_relative_uncertainty.values[0,0,0]=np.nan
        ds['range_corrected_signal_absolute_uncertainty']=xr.full_like(ds.range_corrected_signal,.2)
        ds.range_corrected_signal_relative_uncertainty.attrs['systematic_uncertainty_included']='False'
        out=estimate_optical_uncertainty(ds,retrieve(ds),retrieve,options=OpticalUncertaintyOptions(n_resamples=4))
        info=out[532]['uncertainty_provenance']
        self.assertEqual(info['absolute_error_fallback_count'],1)
        self.assertIn('statistical',info['label'])
        ds.attrs['lidar_signal_temporal_smoothing_profiles']=3
        with self.assertRaises(ValueError):estimate_optical_uncertainty(ds,retrieve(ds),retrieve)
        with self.assertRaises(ValueError):estimate_optical_uncertainty(ds,retrieve(ds),retrieve,options=OpticalUncertaintyOptions(mode='bootstrap',block_length=1))
