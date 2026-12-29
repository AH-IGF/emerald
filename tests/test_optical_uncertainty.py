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
    def test_split_blocks_and_jitter(self):
        time = np.arange(32)*30
        time[4] += 1
        time[16:] += 90
        ds = data().assign_coords(time=time.astype('datetime64[s]'), index=('time', np.arange(32)))
        opts = OpticalUncertaintyOptions(n_resamples=12, block_length=4,
            irregular_time_policy='split', time_spacing_tolerance=.05)
        def check(trial):
            blocks = trial['index'].values.reshape(-1, 4)
            self.assertTrue(np.all(np.diff(time[blocks], axis=1) <= 31))
            return retrieve(trial)
        result = estimate_optical_uncertainty(ds, retrieve(ds), check, options=opts)
        info = result[532]['uncertainty_provenance']
        self.assertEqual((info['time_segments'], info['large_gaps'], info['status']), (2, 1, 'estimated'))
        fragmented = ds.assign_coords(time=np.arange(32) + 5*(np.arange(32)//3))
        with self.assertWarnsRegex(UserWarning, 'Bootstrap skipped'):
            result = estimate_optical_uncertainty(fragmented, retrieve(ds), check, options=opts)
        self.assertEqual(result[532]['uncertainty_provenance']['status'], 'unavailable')
        np.testing.assert_array_equal(result[532]['particle_lidar_ratio_sr'], retrieve(ds)[532]['particle_lidar_ratio_sr'])

    def test_parallel_reproducibility_and_progress(self):
        from contextlib import redirect_stdout
        from io import StringIO
        for supplied in (True, False):
            ds = data(errors=supplied)
            options = OpticalUncertaintyOptions(n_resamples=8)
            kwargs = dict(signal_channels=[3, 1])
            expected = estimate_optical_uncertainty(ds, retrieve(ds), retrieve,
                                                    options=options, **kwargs)[532]
            messages = StringIO()
            with redirect_stdout(messages):
                actual = estimate_optical_uncertainty(ds, retrieve(ds), retrieve,
                    options=replace(options, optimized=True, parallel=True,
                                    n_jobs=3, show_progress=True), **kwargs)[532]
            self.assertIn('[8/8] 100%', messages.getvalue())
            for key, value in expected.items():
                if isinstance(value, np.ndarray):
                    np.testing.assert_array_equal(value, actual[key])

    def test_batched_adaptive_fits(self):
        from emoral_processing.optical_retrieval import adaptive_log_derivative
        rng = np.random.default_rng(42)
        for z in (np.arange(350)*7.5, np.cumsum(rng.uniform(3., 10., 350))):
            y = np.exp(-z*.0002) + rng.normal(0., .01, z.size)
            y[42:60] = np.nan
            error = rng.uniform(.01, .1, z.size)
            error[100:120] = 0.
            for sigma in (None, error):
                args = dict(relative_uncertainty=sigma, valid_mask=z > 100.,
                            minimum_window_profile_m=np.linspace(300., 800., z.size))
                expected = adaptive_log_derivative(z, y, **args)
                actual = adaptive_log_derivative(z, y, optimized=True, **args)
                np.testing.assert_array_equal(expected[2], actual[2])
                np.testing.assert_allclose(expected[:2], actual[:2], rtol=1e-12, atol=1e-16)

    def test_cached_mapping_keeps_dynamic_molecular_profiles(self):
        from emoral_processing.optical_dataset import plan_uncertainty_inputs, map_selected_wavelengths
        ds = data().assign(beta=(('time', 'altitude'), np.arange(160.).reshape(32, 5)))
        ds['unused'] = ds.range_corrected_signal
        mapping = dict(altitude_m=dict(variable='altitude'),
                       elastic_parallel_rcs=dict(variable='range_corrected_signal', reduce={'time': 'mean'}),
                       beta_molecular_elastic=dict(variable='beta', reduce={'time': 'mean'}),
                       overlap_complete=dict(default=True), cloud_mask=dict(default=False))
        channels = {1064: dict(elastic_parallel_rcs={'channel': 3})}
        molecular = {1064: {}}
        inputs, compiled, dynamic = plan_uncertainty_inputs(
            ds, ds, [1064], mapping, channels, molecular, OpticalUncertaintyOptions(),
            signal='range_corrected_signal', channels=[3], volume=None, altitude_dimension='altitude',
            time_dimension='time', channel_dimension='channel')
        self.assertNotIn('unused', inputs)
        self.assertIn('beta', dynamic)
        self.assertEqual(inputs.sizes['channel'], 1)
        def run(x, plan):
            return map_selected_wavelengths(x.isel(time=slice(5, 10)), [1064], {1064: None},
                mapping, channels, molecular, altitude_dimension='altitude', compiled=plan)[1064]
        expected, actual = run(ds, None), run(inputs, compiled)
        for key in expected:
            np.testing.assert_array_equal(expected[key], actual[key])

    def test_short_tail_retained(self):
        ds = data(33).assign_coords(time=np.r_[np.arange(32), 90])
        opt = OpticalUncertaintyOptions(block_length=4, irregular_time_policy='split', n_resamples=8)
        with self.assertWarnsRegex(UserWarning, 'held fixed'):
            out = estimate_optical_uncertainty(ds, retrieve(ds), retrieve, options=opt)
        info = out[532]['uncertainty_provenance']
        self.assertEqual((info['fixed_profiles'], info['status']), (1, 'estimated'))

    def test_supplied_volume_and_partial_lpdr(self):
        ds = data(errors=True)
        ds['v'] = ('altitude', np.full(5, .04))
        def trial(x):
            p = retrieve(x)
            p[532]['volume_depolarization_ratio'] = x.v.values
            p[532]['particle_depolarization_ratio'] += x.v.values
            return p
        for supplied in (False, True):
            if supplied:
                ds['volume_depolarization_uncertainty'] = ('altitude', np.full(5, .002))
            p = estimate_optical_uncertainty(ds, trial(ds), trial, volume_variable='v',
                options=OpticalUncertaintyOptions(n_resamples=8))[532]
            self.assertEqual('volume_depolarization_uncertainty' in p, supplied)
            self.assertTrue(np.all(p['particle_depolarization_uncertainty'] > 0))
            self.assertEqual('backscatter only' in p['particle_depolarization_uncertainty_source'], not supplied)

    def test_ground_peak_and_downstream_sensitivity(self):
        from types import SimpleNamespace
        from emoral_processing.optical_retrieval import retrieve_selected_wavelengths
        from emoral_processing.optical_uncertainty import finish_optical_uncertainty, ERROR_FIELDS
        z = np.arange(100)*50.
        ones = np.ones_like(z)
        cfg = SimpleNamespace(
            minimum_snr=1, elastic_wavelength_nm=355, raman_wavelength_nm=387,
            angstrom_exponent=1, derivative_window_m=400, maximum_derivative_window_m=600,
            target_relative_uncertainty=.5, reference_search_min_m=3100,
            reference_search_max_m=4400, reference_window_m=500, extrapolat_alpha_ground=True,
            alpha_ground_altitude_m=0., alpha_ground_search_max_m=1000.,
            propagate_alpha_ground_uncertainty=True, alpha_ground_relative_uncertainty=.3)
        raman = np.exp(-np.cumsum(3e-5 + 2e-4*np.exp(-((z-550)/200)**2))*50)
        inputs = dict(altitude_m=z, elastic_rcs=raman*(5-z/1400), raman_rcs=raman,
                      raman_uncertainty=None, reference_number_density=ones,
                      beta_molecular_elastic=ones*1e-6, alpha_molecular_elastic=ones*1e-5,
                      alpha_molecular_raman=ones*1e-5, overlap_complete=ones,
                      cloud_mask=ones*0, volume_depolarization=ones*.035)
        def run(shift):
            return retrieve_selected_wavelengths({355: inputs}, {355: cfg},
                {355: dict(filter_center_nm=354.78, filter_fwhm_nm=.57)}, ground_shift=shift)
        p = finish_optical_uncertainty(run(0.), run)[355]
        a = p['particle_extinction_m-1']
        sigma = p['particle_extinction_uncertainty_m-1_extrapolation']
        self.assertAlmostEqual(sigma[0]/a[0], .3)
        self.assertTrue(np.all(sigma[~p['particle_extinction_ground_extrapolated']] == 0))
        for field in ('particle_backscatter_m-1_sr-1', 'particle_depolarization_ratio',
                      'particle_lidar_ratio_sr'):
            self.assertGreater(p[ERROR_FIELDS[field]+'_extrapolation'][0], 0.)
        cfg.propagate_alpha_ground_uncertainty = False
        baseline = run(0.)[355]
        np.testing.assert_equal(baseline['particle_extinction_m-1'], a)
        self.assertNotIn('particle_extinction_uncertainty_m-1_extrapolation', baseline)

    def test_ground_components(self):
        from emoral_processing.optical_uncertainty import finish_optical_uncertainty
        p = retrieve(data())
        key = 'particle_extinction_uncertainty_m-1'
        p[532].update({'particle_extinction_m-1': np.ones(5), key: np.full(5, 3.),
                       key+'_extrapolation': np.full(5, 4.)})
        def shifted(sign):
            return {532: {k: v + sign for k, v in p[532].items()}}
        result = finish_optical_uncertainty(p, shifted)
        np.testing.assert_allclose(result[532][key], 5.)
        np.testing.assert_allclose(result[532]['particle_depolarization_uncertainty_extrapolation'], 1.)
        self.assertIn('particle_extinction_uncertainty_m_1_statistical', optical_products_to_dataset(result))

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
