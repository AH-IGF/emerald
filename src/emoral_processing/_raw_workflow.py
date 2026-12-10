

# Source-preserving helpers extracted from the raw preprocessing notebook.

def raw_notebook_single_channel(channel_id=15, preprocessFlag=False, rangeCorrectedTag=True, smoothSig=False, smoothMethod='dMASA', normalizeTag=False, dT=60, maxAlti=15000, custom_vmin=None, custom_vmax=None, psave=False, *, Parallel, campaign_name, combine_xarray_datasets, date_folder, dirPlot, dir_preprocess, get_file_paths, plot_signal_matrix, process_channel, selectDate):
    from joblib import delayed
    import gc
    import numpy as np
    import xarray as xr
    '\n    To perform the quicklook generation for a single channel\n\n    Args:\n        channel_id (int, optional): the id of the channel. Defaults to 15.\n        rangeCorrectedTag (bool, optional): Flag to generate quicklook in RCS or raw. Defaults to True (in RCS).\n        normalizeTag (bool, optional): _description_. Defaults to False.\n        dT (int, optional): acquisition time during the measurement, in seconds. Defaults to 60.\n    '
    maxBin = int(maxAlti / 3.75)
    processed_files = get_file_paths(dir_preprocess)
    print(campaign_name)
    processedDataAvailable = False
    processed_data = []
    for file in processed_files:
        if campaign_name in file:
            if channel_id != 'all' and f'_ID{channel_id}' in file:
                if selectDate != None or 'date' in file:
                    if str(selectDate) not in file:
                        continue
                print('Processed data available for channel ', channel_id)
                processedDataAvailable = True
                processed_data.append(file)
            elif channel_id == 'all':
                if selectDate != None:
                    if str(selectDate) not in file:
                        continue
                print('Processed data available for all channels')
                processedDataAvailable = True
                processed_data.append(file)
    if processedDataAvailable:
        ds_processed = processed_data[0]
        print(processed_data)
    if processedDataAvailable == False:
        print('processedDataAvailable is not available, generating processing chains')
        if channel_id == 'all':
            datasets = Parallel(n_jobs=6)((delayed(process_channel)(i) for i in range(17)))
            combined_ds = datasets[0]
            for ds in datasets[1:]:
                combined_ds = combine_xarray_datasets(combined_ds, ds, saveFile=False, campaign_name=campaign_name, file_path=dir_preprocess)
            for ds in datasets:
                ds.close()
                del ds
            del datasets
        else:
            combined_ds = process_channel(channel_id)
        if smoothSig:
            addTitle = f'smoothed-{smoothMethod}'
        else:
            addTitle = 'nonsmoothed'
        if psave:
            if channel_id != 'all':
                addTitle = f'{addTitle}_ID{channel_id}'
            if selectDate != None:
                combined_ds.to_netcdf(f'{dir_preprocess}\\{campaign_name}_date{selectDate}_{addTitle}.nc')
            else:
                combined_ds.to_netcdf(f'{dir_preprocess}\\{campaign_name}_{addTitle}.nc')
            print(f'Combined signal matrix saved to {dir_preprocess}')
        if combined_ds is not None:
            combined_ds.close()
            del combined_ds
        gc.collect()
        if selectDate is not None:
            ds = xr.open_dataset(f'{dir_preprocess}\\{campaign_name}_{selectDate}_{addTitle}.nc')
        else:
            ds = xr.open_dataset(f'{dir_preprocess}\\{campaign_name}_{addTitle}.nc')
        ds = ds.sel(altitude=slice(0, maxAlti))
        try:
            ch_name = ds['channel'][channel_id].values
        except:
            ch_name = ds.attrs['channel_name']
        if channel_id != 'all':
            signal_matrix = ds['signal_matrix'].values
        elif channel_id == 'all':
            signal_matrix = ds['signal_matrix'].sel(channel=ch_name).values
        altitude_update = ds['altitude'].values
        date_matrix = ds.attrs['date']
        acquisition_time_matrix = ds['acquisition_time'].values
        dateTime_matrix = ds['time'].values
    elif processedDataAvailable:
        print(ds_processed)
        ds = xr.open_dataset(f'{ds_processed}')
        ds = ds.sel(altitude=slice(0, maxAlti))
        try:
            ch_name = ds['channel'][channel_id].values
        except:
            ch_name = ds.attrs['channel_name']
        if channel_id != 'all':
            signal_matrix = ds['signal_matrix'].values
        elif channel_id == 'all':
            signal_matrix = ds['signal_matrix'].sel(channel=ch_name).values
        altitude_update = ds['altitude'].values
        date_matrix = ds.attrs['date']
        acquisition_time_matrix = ds['acquisition_time'].values
        dateTime_matrix = ds['time'].values
    if rangeCorrectedTag:
        ptitle = f'{date_folder} - Quicklook of {int(maxAlti * 0.001)}km RCS'
    else:
        ptitle = f'{date_folder} - Quicklook of {int(maxAlti * 0.001)}km Profiles'
    if not isinstance(date_matrix, (list, np.ndarray)):
        if len(set(date_matrix.split(' '))) > 2:
            x_range_matrix = date_matrix
        else:
            x_range_matrix = dateTime_matrix
    else:
        x_range_matrix = dateTime_matrix
    plot_signal_matrix(signal_matrix, acquisition_time_matrix, x_range_matrix, altitude_update, f'{ch_name}', date_matrix, logScale=True, normalize=False, custom_vmin=custom_vmin, custom_vmax=custom_vmax, ptitle=ptitle, psave=psave, outDir=dirPlot)
    del signal_matrix, altitude_update, date_matrix, acquisition_time_matrix, dateTime_matrix, ch_name
    ds.close()


def prepare_molecular_geometry(allChannel_dataset, station_height, zAngle):
    import numpy as np
    global_altitude = allChannel_dataset.altitude.values
    MOLECULAR_ZENITH_ANGLE_DEG = float(zAngle)
    if not np.isfinite(station_height) or not np.isfinite(MOLECULAR_ZENITH_ANGLE_DEG):
        raise ValueError('Finite station height and zenith angle are required.')
    if abs(MOLECULAR_ZENITH_ANGLE_DEG) >= 90:
        raise ValueError('Molecular zenith angle must be within (-90, 90) degrees from vertical.')
    altitude_asl = float(station_height) + global_altitude * np.cos(np.deg2rad(MOLECULAR_ZENITH_ANGLE_DEG))
    allChannel_dataset.attrs['station_height_m_asl'] = float(station_height)
    allChannel_dataset.attrs['molecular_zenith_angle_deg'] = MOLECULAR_ZENITH_ANGLE_DEG
    allChannel_dataset.attrs['molecular_altitude_reference'] = 'ASL lookup; stored on instrument-relative altitude dimension'
    allChannel_dataset.attrs['molecular_geometry'] = 'altitude_asl = station_height_m_asl + altitude*cos(zenith_angle_deg); angle from vertical'
    return (global_altitude, MOLECULAR_ZENITH_ANGLE_DEG, altitude_asl)


def validate_final_time_coordinate(allChannel_dataset):
    import numpy as np
    import pandas as pd
    import warnings
    raw_time_values = allChannel_dataset['time'].values
    try:
        parsed_time = pd.to_datetime(raw_time_values, format='%d/%m/%Y %H:%M:%S', errors='raise')
    except (ValueError, TypeError):
        parsed_time = pd.to_datetime(raw_time_values, errors='raise')
    allChannel_dataset = allChannel_dataset.assign_coords(time=parsed_time)
    allChannel_dataset = allChannel_dataset.sortby('time')
    duplicate_mask = pd.Index(allChannel_dataset.time.values).duplicated(keep='first')
    if duplicate_mask.any():
        warnings.warn(f'Removing {int(duplicate_mask.sum())} duplicate timestamps after sorting.')
        allChannel_dataset = allChannel_dataset.isel(time=~duplicate_mask)
    final_time_differences = np.diff(allChannel_dataset.time.values)
    if not np.all(final_time_differences > np.timedelta64(0, 'ns')):
        raise ValueError('Final time coordinate is not strictly monotonically increasing.')
    allChannel_dataset.attrs['time_coordinate_validation'] = 'sorted; duplicate timestamps removed; strict monotonicity verified'
    print('Time coordinate is strictly monotonically increasing:', allChannel_dataset.time.values[0], allChannel_dataset.time.values[-1])
    return (allChannel_dataset,)


def attach_raw_molecular_parameters(_n2, allChannel_dataset, altitude_asl, calcAtmo, calcInterp, calc_att_mol_beta, celsius_to_kelvin, global_altitude, hpa_to_pa, molFlag, smooth_data, sonde_altitude, sonde_data=None):
    import numpy as np
    import xarray as xr
    if molFlag == 'sonde':
        _n2_array = calcInterp.interpolate(sonde_altitude, altitude_asl, _n2['N2 number density (m^-3)'])
    else:
        _n2_array = np.asarray(_n2['N2 number density (m^-3)'])
    if molFlag == 'sonde':
        print('sonde data is used to generate molecular parameters')
        pres = hpa_to_pa(smooth_data(calcInterp.interpolate(sonde_data['HGHT'], altitude_asl, sonde_data['PRES']), 71))
        temp = celsius_to_kelvin(smooth_data(calcInterp.interpolate(sonde_data['HGHT'], altitude_asl, sonde_data['TEMP']), 71))
        sonde_MR = sonde_data['MIXR']
        sonde_MR = calcInterp.interpolate(sonde_data['HGHT'], altitude_asl, sonde_MR)
        allChannel_dataset['sonde_MR'] = xr.DataArray(sonde_MR, dims=['altitude'], coords={'altitude': global_altitude}, attrs={'description': 'Sonde data for mixing ratio', 'units': 'g/kg'})
        allChannel_dataset['sonde_MR'].attrs['description'] = 'Sonde data for mixing ratio'
        allChannel_dataset['sonde_MR'].attrs['units'] = 'g/kg'
        sonde_RELH = sonde_data['RELH']
        sonde_RELH = calcInterp.interpolate(sonde_data['HGHT'], altitude_asl, sonde_RELH)
        allChannel_dataset['sonde_RELH'] = xr.DataArray(sonde_RELH, dims=['altitude'], coords={'altitude': global_altitude}, attrs={'description': 'Sonde data for relative humidity', 'units': '%'})
        allChannel_dataset['sonde_RELH'].attrs['description'] = 'Sonde data for relative humidity'
        allChannel_dataset['sonde_RELH'].attrs['units'] = '%'
    elif molFlag == 'model':
        print('model data is used to generate molecular parameters')
        temp = _n2['temperature (K)']
        pres = _n2['pressure (Pa)']
        _n2_check = _n2[_n2['altitude (m)'] < 20000]
        temp_check = _n2_check['temperature (K)']
        temp = np.asarray(temp)
        if not np.any(np.isfinite(temp_check)) or np.nanmin(temp_check) < 150 or np.nanmax(temp_check) > 330:
            raise ValueError(f'Model temperature must be expressed in kelvin; observed finite range: {np.nanmin(temp)} to {np.nanmax(temp)} K')
        if not np.any(np.isfinite(pres)) or np.nanmin(pres) <= 0:
            raise ValueError('Model pressure must contain positive values expressed in pascals')
    mol_LR = 8 * np.pi / 3
    molScaCoeff355, molExtCoeff355 = calcAtmo.calc_mol_alpha_beta(355, pres, temp, mol_LR)
    molScaCoeff387, molExtCoeff387 = calcAtmo.calc_mol_alpha_beta(387, pres, temp, mol_LR)
    molScaCoeff470, molExtCoeff470 = calcAtmo.calc_mol_alpha_beta(470, pres, temp, mol_LR)
    molScaCoeff408, molExtCoeff408 = calcAtmo.calc_mol_alpha_beta(408, pres, temp, mol_LR)
    molScaCoeff532, molExtCoeff532 = calcAtmo.calc_mol_alpha_beta(532, pres, temp, mol_LR)
    molScaCoeff607, molExtCoeff607 = calcAtmo.calc_mol_alpha_beta(607, pres, temp, mol_LR)
    molScaCoeff1064, molExtCoeff1064 = calcAtmo.calc_mol_alpha_beta(1064, pres, temp, mol_LR)
    transmission_355 = calcAtmo.calc_transmission(global_altitude, molExtCoeff355)
    transmission_387 = calcAtmo.calc_transmission(global_altitude, molExtCoeff387)
    transmission_408 = calcAtmo.calc_transmission(global_altitude, molExtCoeff408)
    transmission_470 = calcAtmo.calc_transmission(global_altitude, molExtCoeff470)
    transmission_532 = calcAtmo.calc_transmission(global_altitude, molExtCoeff532)
    transmission_607 = calcAtmo.calc_transmission(global_altitude, molExtCoeff607)
    transmission_1064 = calcAtmo.calc_transmission(global_altitude, molExtCoeff1064)
    wavelengths = [355, 387, 408, 470, 532, 607, 1064]
    molecular_scattering_coefficients = xr.DataArray([molScaCoeff355, molScaCoeff387, molScaCoeff408, molScaCoeff470, molScaCoeff532, molScaCoeff607, molScaCoeff1064], dims=['wavelength', 'altitude'], coords={'wavelength': wavelengths, 'altitude': global_altitude}, attrs={'units': 'm-1sr-1'})
    molecular_extinction_coefficients = xr.DataArray([molExtCoeff355, molExtCoeff387, molExtCoeff408, molExtCoeff470, molExtCoeff532, molExtCoeff607, molExtCoeff1064], dims=['wavelength', 'altitude'], coords={'wavelength': wavelengths, 'altitude': global_altitude}, attrs={'units': 'sr-1'})
    molecular_transmission = xr.DataArray([transmission_355, transmission_387, transmission_408, transmission_470, transmission_532, transmission_607, transmission_1064], dims=['wavelength', 'altitude'], coords={'wavelength': wavelengths, 'altitude': global_altitude})
    molecular_lidar_ratio = xr.DataArray(mol_LR, dims=[], attrs={'units': 'sr'})
    molecular_number_density = xr.DataArray(_n2_array, dims=['altitude'], coords={'altitude': global_altitude}, attrs={'description': 'number density of molecular Nitrogen calculated from sonde data', 'units': 'molecules m-3'})
    temperature = xr.DataArray(temp, dims=['altitude'], coords={'altitude': global_altitude}, attrs={'description': 'atmospheric temperature profile', 'units': 'K', 'source': f'{molFlag} calculation'})
    pressure = xr.DataArray(pres, dims=['altitude'], coords={'altitude': global_altitude}, attrs={'description': 'atmospheric pressure profile', 'units': 'Pa', 'source': f'{molFlag} calculation'})
    allChannel_dataset['molecular_scattering_coefficients'] = molecular_scattering_coefficients
    allChannel_dataset['molecular_extinction_coefficients'] = molecular_extinction_coefficients
    allChannel_dataset['molecular_transmission'] = molecular_transmission
    allChannel_dataset['molecular_lidar_ratio'] = molecular_lidar_ratio
    allChannel_dataset['molecular_number_density'] = molecular_number_density
    allChannel_dataset['temperature'] = temperature
    allChannel_dataset['pressure'] = pressure
    att_beta_355 = calc_att_mol_beta(molScaCoeff355, transmission_355)
    att_beta_387 = calc_att_mol_beta(molScaCoeff387, transmission_387)
    att_beta_408 = calc_att_mol_beta(molScaCoeff408, transmission_408)
    att_beta_470 = calc_att_mol_beta(molScaCoeff470, transmission_470)
    att_beta_532 = calc_att_mol_beta(molScaCoeff532, transmission_532)
    att_beta_607 = calc_att_mol_beta(molScaCoeff607, transmission_607)
    att_beta_1064 = calc_att_mol_beta(molScaCoeff1064, transmission_1064)
    attenuated_backscatter_mol = xr.DataArray([att_beta_355, att_beta_387, att_beta_408, att_beta_470, att_beta_532, att_beta_607, att_beta_1064], dims=['wavelength', 'altitude'], coords={'wavelength': wavelengths, 'altitude': global_altitude}, attrs={'units': 'm-1sr-1'})
    allChannel_dataset['attenuated_molecular_backscatter_coefficient'] = attenuated_backscatter_mol
    return (allChannel_dataset,)

