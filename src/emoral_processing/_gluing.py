"""
_gluing
===========

This module provides functionalities for:
1. run additional preprocessing for gluing
2. Options:
    - perform the gluing on the raw data
    - perform the gluing on the rcs data

Author: Afwan Hafiz
Created: 01.08.2023
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import logging
import os
import uncertainties.unumpy as unp
from emoral_processing import _error
from emoral_processing import _smoothing
import matplotlib.pyplot as plt

from emoral_processing._smoothing import dynamic_MA, smooth_data


def read_ADPC(dataframe,labelPC,labelAD):
    """
    Function to read analog and photon counting data from dataframe with uncertainties format
    """
    try:
        photon_data, photon_data_std = zip(*[map(float, value.split('+/-')) for value in dataframe[labelPC]])
        analog_data, analog_data_std = zip(*[map(float, value.split('+/-')) for value in dataframe[labelAD]])
    except: 
        photon_data, photon_data_std = unp.nominal_values(dataframe[labelPC]), unp.std_devs(dataframe[labelPC])
        analog_data, analog_data_std = unp.nominal_values(dataframe[labelAD]), unp.std_devs(dataframe[labelAD])
    
    photon_data = np.array(photon_data,dtype=float)
    analog_data = np.array(analog_data,dtype=float)
    photon_data_std = np.array(photon_data_std,dtype=float)
    analog_data_std = np.array(analog_data_std,dtype=float)
    return photon_data, photon_data_std, analog_data, analog_data_std

class PreProcess:
    """
    Class for fitting analog to 
    """
    @staticmethod
    def shift_(photon_data, analog_data, minbin=20, maxbin=100):
        """
        (optional) Additional bin shift on analog data --> after comparing to the photon counting
            --> no longer required if first bin correction have been performed
        :param analog_data:
        :param minbin:
        :param maxbin:
        :return:
        """
        ph_max = max(pd.Series(photon_data).head(400)[
                     minbin:maxbin])  # the index where the pothon counting should have the max, to avoid artifact to be counted as max
        an_max = max(pd.Series(analog_data).head(400)[minbin:maxbin])

        # create two sample lists
        list1 = np.array(photon_data)  # for photon counting
        list2 = np.array(analog_data)  # analog

        # print('maxvalues: ',ph_max, an_max)
        # print(type(list1))

        # find the index of the maximum value in each list
        max_index1 = np.where(list1 == ph_max)
        max_index2 = np.where(list2 == an_max)
        # print('maxsidx: ', max_index1,max_index2)

        # calculate the shift required to match the maximum values
        shift_factor = (max_index1[0] - max_index2[0])[0]
        # print(f'shifted bins: {shift_factor}')

        # Shift the values of series_2 by 2 positions to the right
        shifted_analog = analog_data.shift(shift_factor)

        # Insert NaN values at the beginning of series_2_shifted
        shifted_analog[:shift_factor] = pd.Series([float('NaN')] * shift_factor)

        return shifted_analog, shift_factor

    @staticmethod
    def correlation_coeff(photon_data, analog_data):
        """
        Finds the range of two datasets with the highest correlation value.

        Args:
            x (np.ndarray): The first dataset.
            y (np.ndarray): The second dataset.

        Returns:
            tuple: A tuple containing the start and end indices of the range in x and y with highest correlation value.
        """
        x, y = np.array(analog_data,dtype=float), np.array(photon_data,dtype=float)
        # Calculate the correlation coefficient
        corr_matrix = np.corrcoef(x, y)
        corr_coeff = corr_matrix[0, 1]

        # print("Correlation coefficient: ", corr_coeff)
        return corr_coeff  # start_index, end_index

    # finding the highest correlated region for fitting and gluing
    @staticmethod
    def find_best_correlation_range(photon_data, analog_data, winStep=10,  print=False):
        '''
        Find tha range (currently still in bins) of photon counting and analog dataset that have the highest correlation
        params:
            x (np.ndarray): The first dataset. --> analog data
            y (np.ndarray): The second dataset. --> photon data
        returns:
            list of int --> list of 2 int values (start and end index of the best range with highest dataset)

        '''
        x, y = analog_data, photon_data
        str_id = 0
        best_corr = 0  # --> besr correlation coefficient value (range=0,1)
        # window_bins = 200  # --> 200 bins, later to be corrected to altitude
        for window_bins in (10, 50, 100):#, 200, 300, 400):
            while str_id < len(y)/10:
                # print(str_id) 
                if str_id*3.75 >= 7000:
                    str_id += winStep 
                    continue # to skip finding best range bove 10km
                corr_coef = PreProcess.correlation_coeff(x[str_id:str_id + window_bins], y[str_id:str_id + window_bins])
                # print(f'Correlation Coeff: {corr_coef}\tat: {[str_id,str_id+window_bins]}')
                if corr_coef > best_corr:
                    best_corr = corr_coef
                    best_range = [str_id, str_id + window_bins]
                str_id += winStep
        if print == True:
            print(f'Highest Correlation: {best_corr}\nat: {best_range}')
        return best_corr, best_range

    # --> Calculating linear regression of photon and analog
    @staticmethod
    def linear_regression(photon_data, analog_data, best_range, print=False):
        """
        return:
            a and b for scaling AD channel
        """
        # Create some example data
        x = np.array(analog_data)[best_range[0]:best_range[1]]  # -> analog
        y = np.array(photon_data)[best_range[0]:best_range[1]]  # -> photon
        # Convert arrays to NumPy arrays if they are Pandas series
        if isinstance(x, pd.Series):
            x = x.values
        if isinstance(y, pd.Series):
            y = y.values

        # Reshape arrays to have a single feature
        x = x.reshape(-1, 1)
        y = y.reshape(-1, 1)

        # Create a LinearRegression object and fit the data
        model = LinearRegression().fit(x, y)

        slope = model.coef_[0][0]  # a
        intercept = model.intercept_[0]  # --> b
        if print == True:
            print("Slope: ", slope)
            print("Intercept: ", intercept)

        # Return the slope and intercept of the linear regression line
        return model.coef_[0][0], model.intercept_[0]
    # --> testing: fing best correlation range

    # --> correct PC and AD, then fit and scale analog
    @staticmethod
    def fit_AD_PC_complex(df_avg, shifting=False, plot=False, title='Add Plot Title', save=False, out_path=''):
        """
        function: fitting AD and PC with df_avg as complex datasert array (nominal + std)
            1. the same with the original version but:
            2. input: averaged, dark+background substracted, deadtime corrected, and cleaned (from artifact)
            3. fitting ad to pc data and scale up ad based on fitting parameters
        params:
            df_nrm (df) : contains nrm dataset
            df_drk (df) : contains drk dataset
        return:
            (df) of all signals (analog fitted and scalled)
        """
        sample_avg = df_avg
        PC_label = sorted([label for label in sample_avg.columns if '_ph' in label])
        AD_label = sorted([label for label in sample_avg.columns if '_an' in label and '1064' not in label])
        altitude = sample_avg['altitude']
        df_sig = pd.DataFrame({'altitude': altitude})
        for (photon_label, analog_label) in zip(PC_label, AD_label):
            # photon_data = unp.nominal_values(sample_avg[photon_label])
            # analog_data = unp.nominal_values(sample_avg[analog_label])
            # # --> fututre updates: how to include the uncertainties propagation
            # photon_data_std = unp.std_devs(sample_avg[photon_label])
            # analog_data_std = unp.std_devs(sample_avg[analog_label])
            # 
            photon_data, photon_data_std = zip(*[map(float, value.split('+/-')) for value in sample_avg[photon_label]])
            analog_data, analog_data_std = zip(*[map(float, value.split('+/-')) for value in sample_avg[analog_label]])
            photon_data = np.array(photon_data,dtype=float)
            analog_data = np.array(analog_data,dtype=float)
            photon_data_std = np.array(photon_data_std,dtype=float)
            analog_data_std = np.array(analog_data_std,dtype=float)
            print(f'Fitting {photon_label} and {analog_label}')
            if shifting: #(check this feature again)
                try:
                    analog_data = PreProcess.shift_(photon_data=photon_data, analog_data=analog_data, minbin=20, maxbin=100)[
                        0]  # --> temporal shift of analog data (reminder: currently still in bins)
                    shifting_factor = PreProcess.shift_(photon_data=photon_data, analog_data=analog_data, minbin=20, maxbin=100)[
                                        1] * 3.75  # --> to cenvert bin to m
                except Exception as e:
                    logging.exception("An exception occurred: %s", e)
                    shifting_factor = 0

            corr_coef, best_range = PreProcess.find_best_correlation_range(photon_data, analog_data)
            fit_params = PreProcess.linear_regression(photon_data, analog_data, best_range)
            # print(fit_params)
            analog_data_fit = (fit_params[0] * analog_data) + fit_params[1]
            analog_data_std = (fit_params[0] * analog_data_std) + fit_params[1]

            if plot:
                # plotting raw
                fig, axs = plt.subplots(1, 2, figsize=(20, 5))
                axs[0].plot(altitude, sample_avg[analog_label], label='analog signal')
                axs[0].plot(altitude, sample_avg[photon_label], label='photon signal')
                axs[0].set_title(f'{photon_label} and {analog_label}')

                # --> plotting fitted data
                axs[1].plot(altitude, photon_data, label='photon signal')
                axs[1].plot(altitude, analog_data, label='analog signal')
                axs[1].plot(altitude, analog_data_fit,
                            label=f'analog_fit\nfitting range: {best_range[0] * 3.75} - {best_range[1] * 3.75}')
                axs[1].set_title(f'{analog_label} fitted')
                for ax in axs:
                    ax.set_xlabel('altitude a.g.l [m]')
                    ax.set_ylabel('signal strength [mV]')
                    ax.set_xlim(0, 6000)
                    ax.legend()
                fig.subplots_adjust(wspace=0.1)
                fig.suptitle(title)
                if save == True: fig.savefig(os.path.join(out_path, 'plots', f'{title}_fit_{analog_label[:-7]}.png'),
                                             bbox_inches='tight')
            photon_data = unp.uarray(photon_data, photon_data_std) # --> putting back the uncertainties
            analog_data_fit = unp.uarray(analog_data_fit, abs(analog_data_std)) # --> putting back the uncertainties (note: propagation of error for AD not yet done)
            df_sig[photon_label], df_sig[analog_label] = photon_data, analog_data_fit

        # --> for 1064:
        # if '1064' in sample_avg.columns:
        try:
            nrm_1064, nrm_1064_std = zip(*[map(float, value.split('+/-')) for value in sample_avg['1064_s_analog']])
            nrm_1064 = np.array(nrm_1064,dtype=float)
            nrm_1064_std = np.array(nrm_1064_std,dtype=float)
            df_sig['1064_s_analog'] = unp.uarray(nrm_1064,abs(nrm_1064_std))
        except:
            nrm_1064, nrm_1064_std = zip(*[map(float, value.split('+/-')) for value in sample_avg['1064_o_analog']])
            nrm_1064 = np.array(nrm_1064,dtype=float)
            nrm_1064_std = np.array(nrm_1064_std,dtype=float)
            df_sig['1064_o_analog'] = unp.uarray(nrm_1064,abs(nrm_1064_std))

        return df_sig

    @staticmethod
    def fit_AD_PC(df_avg, df_std, shifting=False, plot=False, title='Add Plot Title', save=False, out_path=''):
        """
        function: fitting AD and PC with df_avg as complex datasert array (nominal + std)
            1. the same with the original version but:
            2. input: averaged, dark+background substracted, deadtime corrected, and cleaned (from artifact)
            3. fitting ad to pc data and scale up ad based on fitting parameters
        params:
            df_nrm (df) : contains nrm dataset
            df_drk (df) : contains drk dataset
        return:
            (df) of all signals (analog fitted and scalled)
        """
        sample_avg = df_avg
        sample_std = df_std
        PC_label = sorted([label for label in sample_avg.columns if '_ph' in label])
        AD_label = sorted([label for label in sample_avg.columns if '_an' in label and '1064' not in label])
        altitude = sample_avg['altitude']
        df_sig = pd.DataFrame({'altitude': altitude})
        df_std = pd.DataFrame({'altitude': altitude})
        for (photon_label, analog_label) in zip(PC_label, AD_label):
            # photon_data = unp.nominal_values(sample_avg[photon_label])
            # analog_data = unp.nominal_values(sample_avg[analog_label])
            # # --> fututre updates: how to include the uncertainties propagation
            # photon_data_std = unp.std_devs(sample_avg[photon_label])
            # analog_data_std = unp.std_devs(sample_avg[analog_label])
            #
            photon_data, photon_data_std = sample_avg[photon_label], sample_std[photon_label]
            analog_data, analog_data_std = sample_avg[analog_label], sample_std[analog_label]
            photon_data = np.array(photon_data,dtype=float)
            analog_data = np.array(analog_data,dtype=float)
            photon_data_std = np.array(photon_data_std,dtype=float)
            analog_data_std = np.array(analog_data_std,dtype=float)
            print(f'Fitting {photon_label} and {analog_label}')
            if shifting: #(check this feature again)
                try:
                    analog_data = PreProcess.shift_(photon_data=photon_data, analog_data=analog_data, minbin=20, maxbin=100)[
                        0]  # --> temporal shift of analog data (reminder: currently still in bins)
                    shifting_factor = PreProcess.shift_(photon_data=photon_data, analog_data=analog_data, minbin=20, maxbin=100)[
                                        1] * 3.75  # --> to cenvert bin to m
                except Exception as e:
                    logging.exception("An exception occurred: %s", e)
                    shifting_factor = 0

            corr_coef, best_range = PreProcess.find_best_correlation_range(photon_data, analog_data)
            fit_params = PreProcess.linear_regression(photon_data, analog_data, best_range)
            # print(fit_params)
            a = fit_params[0]
            b = fit_params[1]
            analog_data_fit = (fit_params[0] * analog_data) + fit_params[1]
            # analog_data_std = (fit_params[0] * analog_data_std) #+ fit_params[1] # addition rules
            # alternative std propagation 
            analog_data_std = _error.calc_std_fitting(a=a, b=b, x_values=analog_data, delta_x_values=analog_data_std)

            if plot:
                # plotting raw
                fig, axs = plt.subplots(1, 2, figsize=(20, 5))
                axs[0].plot(altitude, sample_avg[analog_label], label='analog signal')
                axs[0].plot(altitude, sample_avg[photon_label], label='photon signal')
                axs[0].set_title(f'{photon_label} and {analog_label}')

                # --> plotting fitted data
                axs[1].plot(altitude, photon_data, label='photon signal')
                axs[1].plot(altitude, analog_data, label='analog signal')
                axs[1].plot(altitude, analog_data_fit,
                            label=f'analog_fit\nfitting range: {best_range[0] * 3.75} - {best_range[1] * 3.75}')
                axs[1].set_title(f'{analog_label} fitted')
                for ax in axs:
                    ax.set_xlabel('altitude a.g.l [m]')
                    ax.set_ylabel('signal strength [mV]')
                    ax.set_xlim(0, 6000)
                    ax.legend()
                fig.subplots_adjust(wspace=0.1)
                fig.suptitle(title)
                if save == True: fig.savefig(os.path.join(out_path, 'plots', f'{title}_fit_{analog_label[:-7]}.png'),
                                             bbox_inches='tight')
            # photon_data = unp.uarray(photon_data, photon_data_std) # --> putting back the uncertainties
            # analog_data_fit = unp.uarray(analog_data_fit, abs(analog_data_std)) # --> putting back the uncertainties (note: propagation of error for AD not yet done)
            df_sig[photon_label], df_sig[analog_label] = photon_data, analog_data_fit
            df_std[photon_label], df_std[analog_label] = abs(photon_data_std), abs(analog_data_std)

        # --> for 1064:
        # if '1064' in sample_avg.columns:
        try:
            try: nrm_1064, nrm_1064_std = sample_avg['1064_s_an'], sample_std['1064_s_an']
            except: nrm_1064, nrm_1064_std = sample_avg['1064_s_analog'], sample_std['1064_s_analog']
            nrm_1064 = np.array(nrm_1064,dtype=float)
            nrm_1064_std = np.array(nrm_1064_std,dtype=float)
            df_sig['1064_s_an'],df_std['1064_s_an'] = nrm_1064,abs(nrm_1064_std)
        except:
            try: nrm_1064, nrm_1064_std = sample_avg['1064_o_an'], sample_std['1064_o_an']
            except: nrm_1064, nrm_1064_std = sample_avg['1064_o_analog'], sample_std['1064_o_analog']
            nrm_1064 = np.array(nrm_1064,dtype=float)
            nrm_1064_std = np.array(nrm_1064_std,dtype=float)
            df_sig['1064_o_an'],df_std['1064_o_an'] = nrm_1064,abs(nrm_1064_std)

        return df_sig, df_std
class Gluing:
    #--> splicing, note this code still in bins, not in altitude yet
    @staticmethod
    def splicing_an_ph(photon_data,analog_data,best_range,altitude,plot=False, smoothAD=False, window_len=11, steps=200, win_increase=10):
        """
        Function:
            splicing analog and photon counting:
            1. analog for near range
            2. photon counting for far range
            3. submodule to be used in splice_Data module
        params:
            best_rane (list of int) : list containing 2 values 
        """
        spliced_signal = []
        b_idx,t_idx = best_range[1], best_range[1]+best_range[0], # bottom and top iindex threshold
        # print(b_idx,t_idx)
        H_b = altitude[b_idx]
        H_t = altitude[t_idx]
        for (h_idx,AD,PC) in zip(range(b_idx+1,t_idx+1),analog_data[b_idx+1:t_idx+1],photon_data[b_idx+1:t_idx+1]):
            H = altitude[h_idx]
            w_an = (H - H_b) / (H_t - H_b)
            w_ph = 1 - w_an
            # print(w_an,w_ph)
            I = (w_an * PC) + (w_ph * AD)
            spliced_signal.append(I)
        if smoothAD:
            AD_spliced = dynamic_MA(np.array(analog_data[:b_idx]), window_len, steps, win_increase)
        else: AD_spliced = np.array(analog_data[:b_idx])
            
        PC_spliced = np.array(photon_data[t_idx:])
        combined = np.concatenate((AD_spliced,np.array(spliced_signal)) )
        combined = np.concatenate((combined,PC_spliced))
        if plot:
            plt.plot(altitude[:b_idx],AD_spliced,label='AD')
            plt.plot(altitude[t_idx:],PC_spliced,label='PC')
            plt.plot(altitude[b_idx:t_idx],spliced_signal,label='glued')
            plt.plot(altitude,combined,label='glued')
            plt.legend()
            plt.show()
        return combined
    #--> Testing lines
    # spliced_data = splicing_an_ph(photon_corr_scaled,analog_data,best_range,altitude)

    #==> splice all channels date
    def splice_data(sig_dataframe,df_std,title,dsave=False,out_path='',plot=False,psave=False,todaydate=False):
        """
        Function:
            Splice all the channel in the given raw data
        Params:
        Returns:
            (dataframe) spliced dataframe of all channels
        """
        if todaydate==True:
            import datetime
            today = datetime.date.today()
        else: today="_"
        PC_label = [label for label in sig_dataframe.columns if 'ph' in label]
        AD_label = [label for label in sig_dataframe.columns if 'an' in label]
        if "1064" in AD_label:
            try: AD_label.remove('1064_s_an')
            except: AD_label.remove('1064_o_an')
        spliced_dataframe = pd.DataFrame()
        spliced_dataframe_std = pd.DataFrame()
        for (photon_label,analog_label) in zip(PC_label,AD_label):
            # fitting analog and photon counting
            sample_data = sig_dataframe
            sample_std  = df_std
            # dataframe = pd.DataFrame({f"altitude_photon":altitude,f"{photon_label}":photon_corr_scaled,"altitude_analog":altitude_shifted,f"{analog_label}":analog_data})
            
            # photon_data, photon_data_std, \
            #     analog_data, analog_data_std = read_ADPC(sample_data,photon_label,analog_label)
            photon_data, photon_data_std, \
                analog_data, analog_data_std = sample_data[photon_label], sample_std[photon_label], \
                sample_data[analog_label], sample_std[analog_label]
            altitude        = sample_data['altitude']
            corr_coef,best_range = PreProcess.find_best_correlation_range(photon_data,analog_data)        
            spliced_data = Gluing.splicing_an_ph(photon_data,analog_data,best_range,altitude)
            spliced_data_std  = Gluing.splicing_an_ph(photon_data_std,analog_data_std,best_range,altitude)

            #--> create dataframe to store sliced date for all channel
            # try: spliced_data_std = _error.get_std(photon_data_std,analog_data_std)
            # except: spliced_data_std = get_std(photon_data_std,analog_data_std)
            spliced_dataframe[f'{photon_label[:-3]}'] = spliced_data
            spliced_dataframe_std[f'{photon_label[:-3]}'] = spliced_data_std
        # ====================> it is checked up to this points
        try:
            spliced_dataframe['1064'] = sig_dataframe['1064_o_an']
            spliced_dataframe_std['1064'] = df_std['1064_o_an']
        except:
            spliced_dataframe['1064'] = sig_dataframe['1064_s_an']
            spliced_dataframe_std['1064'] = df_std['1064_s_an']
        spliced_dataframe[f'altitude'] = sig_dataframe['altitude']
        spliced_dataframe_std[f'altitude'] = df_std['altitude']
        if dsave == True: spliced_dataframe.to_csv(os.path.join(out_path, f'glued_{title}_{today}.csv'))
        return spliced_dataframe, spliced_dataframe_std
    

    @staticmethod
    def combPolarization(dataframe_sig,dataframe_std):
        """
        combine p and s polarized signal (without any additional processing
        Args:
            dataframe_sig: dataframe containing signal data
            dataframe_std: dataframe containing the corresponding std for signal data

        Returns:

        """
        label_pola = sorted([label for label in dataframe_sig.columns if '355' in label or '532' in label])
        label_s     = sorted([label for label in label_pola if '_s' in label])
        label_p     = sorted([label for label in label_pola if '_p' in label])
        label_rest = sorted([label for label in dataframe_sig.columns if '355' not in label and '532' not in label])
        combined_updated = pd.DataFrame()
        combined_updated_std = pd.DataFrame()
        for (sChannel,pChannel) in zip(label_s,label_p):
            print('Combining: ',sChannel,pChannel)
            sSignal, pSignal = dataframe_sig[sChannel], dataframe_sig[pChannel]
            sSignal_std, pSignal_std = dataframe_std[sChannel], dataframe_std[pChannel]
            combinedSignal = sSignal + pSignal
            combinedSTD = _error.get_std(sSignal_std, pSignal_std)
            print(combinedSTD)

            # print(sChannel[:-2])
            combined_updated[sChannel[:-2]] = combinedSignal
            combined_updated_std[sChannel[:-2]] = combinedSTD.get()
        for channel in label_rest:
            combined_updated[channel] = dataframe_sig[channel]
            combined_updated_std[channel] = dataframe_std[channel]
        return combined_updated, combined_updated_std


# =============================================================================
# Collected gluing and signal-repair procedures
# =============================================================================
#
# These routines were collected from the repository's gluing notebooks.  The
# original implementations above and the notebook cells are intentionally left
# untouched.  Names in this section use a ``collected_`` prefix where necessary
# so that comparison work can continue without silently replacing legacy code.

from dataclasses import dataclass
import warnings

import xarray as xr


COLLECTED_GLUING_METHODS = {
    "legacy_dataframe": "PreProcess.fit_AD_PC + Gluing.splice_data",
    "version_1": "collected_start_gluing_v1",
    "version_2_elpp": "collected_start_gluing_elpp",
    "analog_patch": "collected_patch_profile / collected_patch_dataset",
    "photon_shape_recovery": "collected_recover_photon_counting_from_analog_shape",
}


def collected_is_array_safe_for_svd(array, condition_threshold=1e12):
    """Return whether an array is finite, well-conditioned, and SVD-safe.

    Collected from ``_calc_0a_preProcessor_raw_gluing_opt.ipynb``.
    """
    array = np.asarray(array)
    if np.isnan(array).any():
        return False, "Array contains NaN values."
    if np.isinf(array).any():
        return False, "Array contains infinite values."
    try:
        condition = np.linalg.cond(array)
    except Exception as exc:
        return False, f"Error computing condition number: {exc}"
    if condition > condition_threshold:
        return False, f"Matrix condition number is too high ({condition:.2e}); it may be ill-conditioned."
    try:
        np.linalg.svd(array, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        return False, f"SVD did not converge: {exc}"
    except Exception as exc:
        return False, f"Unexpected error during SVD: {exc}"
    return True, "Matrix is safe for SVD."


def _collected_allocate_glued_outputs(dataset, channel_names, average_profile):
    """Allocate the outputs used by notebook gluing Versions 1 and 2."""
    channel_names = list(channel_names)
    dataset = dataset.assign_coords(channel_glued=channel_names)
    if average_profile:
        shape = (len(channel_names), dataset.sizes["altitude"])
        dims = ("channel_glued", "altitude")
        coords = {"channel_glued": channel_names, "altitude": dataset.altitude}
    else:
        shape = (len(channel_names), dataset.sizes["altitude"], dataset.sizes["time"])
        dims = ("channel_glued", "altitude", "time")
        coords = {
            "channel_glued": channel_names,
            "altitude": dataset.altitude,
            "time": dataset.time,
        }
    dataset["glued_signal"] = xr.DataArray(np.full(shape, np.nan), dims=dims, coords=coords)
    for name in ("glued_signal_range_min", "glued_signal_range_max", "glued_signal_glue_point"):
        dataset[name] = xr.DataArray(
            np.full(len(channel_names), np.nan),
            dims=("channel_glued",),
            coords={"channel_glued": channel_names},
        )
    dataset["glued_signal_ok"] = xr.DataArray(
        np.zeros(len(channel_names), dtype=bool),
        dims=("channel_glued",),
        coords={"channel_glued": channel_names},
    )
    return dataset


def collected_start_gluing_v1(
    dataset,
    channel_names,
    average_profile=False,
    init_bin=250,
    stop_bin=2000,
    channel_reader=None,
):
    """Run the correlation/regression/splice procedure used as Version 1.

    ``channel_reader`` must accept ``(dataset, channel_name, rcs=False,
    avg=average_profile)``.  If omitted, the package's ``get_channel_data``
    helper is used.  A copied dataset is returned with per-channel status and
    failure messages instead of suppressing failures in console output.
    """
    if channel_reader is None:
        from emoral_processing._helper_functions import get_channel_data as channel_reader

    result = _collected_allocate_glued_outputs(dataset.copy(), channel_names, average_profile)
    result["glued_signal_failure"] = xr.DataArray(
        np.full(len(channel_names), "", dtype=object),
        dims=("channel_glued",),
        coords={"channel_glued": list(channel_names)},
    )
    altitude = np.asarray(result.altitude.values, dtype=float)

    for base in channel_names:
        analog_name, photon_name = base + "_an", base + "_ph"
        try:
            analog = np.asarray(channel_reader(result, analog_name, rcs=False, avg=average_profile), dtype=float)
            photon = np.asarray(channel_reader(result, photon_name, rcs=False, avg=average_profile), dtype=float)
            if analog.shape != photon.shape:
                raise ValueError("Analog and photon-counting shapes differ.")

            def glue_one(analog_profile, photon_profile):
                _, local_range = PreProcess.find_best_correlation_range(
                    photon_profile[init_bin:stop_bin], analog_profile[init_bin:stop_bin]
                )
                slope, intercept = PreProcess.linear_regression(
                    photon_profile[init_bin:stop_bin],
                    analog_profile[init_bin:stop_bin],
                    local_range,
                )
                fitted_analog = slope * analog_profile + intercept
                absolute_range = [local_range[0] + init_bin, local_range[1] + init_bin]
                glued = Gluing.splicing_an_ph(photon_profile, fitted_analog, absolute_range, altitude)
                return glued, absolute_range

            if average_profile:
                glued, glue_range = glue_one(np.ravel(analog), np.ravel(photon))
            else:
                if analog.ndim != 2:
                    raise ValueError("Non-averaged inputs must be two-dimensional.")
                if analog.shape[0] != altitude.size and analog.shape[1] == altitude.size:
                    analog, photon = analog.T, photon.T
                if analog.shape[0] != altitude.size:
                    raise ValueError("No input axis matches the altitude coordinate.")
                profiles = [glue_one(analog[:, i], photon[:, i]) for i in range(analog.shape[1])]
                glued = np.column_stack([item[0] for item in profiles])
                glue_range = [
                    int(np.nanmedian([item[1][0] for item in profiles])),
                    int(np.nanmedian([item[1][1] for item in profiles])),
                ]

            result["glued_signal"].loc[{"channel_glued": base}] = glued
            result["glued_signal_range_min"].loc[{"channel_glued": base}] = altitude[glue_range[0]]
            result["glued_signal_range_max"].loc[{"channel_glued": base}] = altitude[min(glue_range[1], altitude.size - 1)]
            result["glued_signal_ok"].loc[{"channel_glued": base}] = True
        except Exception as exc:
            result["glued_signal_failure"].loc[{"channel_glued": base}] = str(exc)

    result["glued_signal"].attrs.update(
        description="Glued lidar signal (collected notebook Version 1).",
        units="a.u.",
        algorithm="correlation window + linear regression + linear splice",
    )
    result.attrs["gluing status"] = str(bool(result.glued_signal_ok.any()))
    return result


def collected_start_gluing_elpp(
    dataset,
    channel_names,
    average_profile=False,
    *,
    init_bin=250,
    stop_bin=2000,
    r_th=0.90,
    dz_step=30.0,
    m=2,
    n=1,
    min_points=15,
    curvature_split_n=30,
    force_nonnegative=False,
    channel_reader=None,
    glue_function=None,
):
    """Run the ELPP-style procedure collected as notebook Version 2.

    The original notebook imported ``glue_signals`` from an external
    ``references`` folder.  Pass that function explicitly, or make
    ``gluing_elpp.glue_signals`` importable, to keep this dependency visible.
    """
    if channel_reader is None:
        from emoral_processing._helper_functions import get_channel_data as channel_reader
    if glue_function is None:
        try:
            from gluing_elpp import glue_signals as glue_function
        except ImportError as exc:
            raise ImportError(
                "ELPP Version 2 requires glue_function or an importable gluing_elpp.glue_signals."
            ) from exc

    result = _collected_allocate_glued_outputs(dataset.copy(), channel_names, average_profile)
    altitude = np.asarray(result.altitude.values, dtype=float)

    def glue_one(analog_profile, photon_profile):
        analog_profile = np.asarray(analog_profile, dtype=float)
        photon_profile = np.asarray(photon_profile, dtype=float)
        if force_nonnegative:
            analog_profile = np.where(np.isfinite(analog_profile), np.maximum(analog_profile, 0), analog_profile)
            photon_profile = np.where(np.isfinite(photon_profile), np.maximum(photon_profile, 0), photon_profile)
        return glue_function(
            altitude, analog_profile, photon_profile,
            z0=init_bin, z1=stop_bin, r_th=r_th, dz_step=dz_step,
            m=m, n=n, min_points=min_points, curvature_split_n=curvature_split_n,
        )

    for base in channel_names:
        analog = np.asarray(channel_reader(result, base + "_an", rcs=False, avg=average_profile), dtype=float)
        photon = np.asarray(channel_reader(result, base + "_ph", rcs=False, avg=average_profile), dtype=float)
        if average_profile:
            profiles = [glue_one(analog, photon)]
            glued = profiles[0].get("signal") if profiles[0].get("ok") else None
        else:
            if analog.shape[0] != altitude.size and analog.shape[1] == altitude.size:
                analog, photon = analog.T, photon.T
            profiles = [glue_one(analog[:, i], photon[:, i]) for i in range(analog.shape[1])]
            glued = np.column_stack([
                item["signal"] if item.get("ok") else np.full(altitude.size, np.nan)
                for item in profiles
            ])
        successful = [item for item in profiles if item.get("ok")]
        if successful and glued is not None:
            result["glued_signal"].loc[{"channel_glued": base}] = glued
            for variable, key in (
                ("glued_signal_range_min", "z0_opt"),
                ("glued_signal_range_max", "z1_opt"),
                ("glued_signal_glue_point", "zg"),
            ):
                result[variable].loc[{"channel_glued": base}] = float(np.nanmedian([item[key] for item in successful]))
            result["glued_signal_ok"].loc[{"channel_glued": base}] = len(successful) == len(profiles)

    result["glued_signal"].attrs.update(
        description="Glued lidar signal (collected notebook Version 2).",
        units="a.u.",
        algorithm="ELPP-style gluing",
    )
    return result


COLLECTED_PATCH_METHODS = {"scaled_photon", "analog_fit"}


def collected_variable_smooth(data_array, dim="points", window_start=3, window_end=30):
    """Apply the altitude-varying moving mean from the analogue-patching backup."""
    size = data_array.sizes[dim]
    windows = np.linspace(window_start, window_end, size).astype(int)
    values = data_array.values
    smoothed = np.full_like(values, np.nan, dtype=float)
    for index, window in enumerate(windows):
        half = window // 2
        smoothed[index] = np.nanmean(values[max(0, index - half):min(size, index + half + 1)])
    return data_array.copy(data=smoothed)


def collected_build_channel_pairs(channel_parameters, dataset_channel_ids):
    """Match configuration entries ending in ``_an`` and ``_ph`` by stem."""
    dataset_index = {int(value): index for index, value in enumerate(np.asarray(dataset_channel_ids).tolist())}
    parameter_ids = {name: int(parameters["channel_ID"]) for name, parameters in channel_parameters.items()}
    pairs, skipped = [], []
    for analog_name, analog_id in parameter_ids.items():
        if not analog_name.lower().endswith("_an"):
            continue
        photon_name, reason = analog_name[:-3] + "_ph", None
        photon_id = parameter_ids.get(photon_name)
        if photon_id is None:
            reason = f"no configuration entry named {photon_name}"
        elif analog_id not in dataset_index:
            reason = f"analog channel ID {analog_id} is absent from the dataset"
        elif photon_id not in dataset_index:
            reason = f"photon channel ID {photon_id} is absent from the dataset"
        item = {"stem": analog_name[:-3], "analog_name": analog_name, "analog_id": analog_id,
                "analog_index": dataset_index.get(analog_id)}
        if reason:
            item["reason"] = reason
            skipped.append(item)
        else:
            item.update(photon_name=photon_name, photon_id=photon_id, photon_index=dataset_index[photon_id])
            pairs.append(item)
    return pairs, skipped


def _collected_linear_boundary_scale(analog_region, photon_region, boundary_window=10):
    valid = np.isfinite(analog_region) & np.isfinite(photon_region) & (photon_region != 0)
    window = min(max(int(boundary_window), 1), analog_region.size)
    if not np.any(valid[:window]) or not np.any(valid[-window:]):
        raise ValueError("Cannot calculate a scale near both patch boundaries.")
    left = np.median(analog_region[:window][valid[:window]] / photon_region[:window][valid[:window]])
    right = np.median(analog_region[-window:][valid[-window:]] / photon_region[-window:][valid[-window:]])
    return np.linspace(left, right, analog_region.size)


def _collected_local_residual(values):
    values = np.asarray(values, dtype=float)
    x = np.arange(values.size, dtype=float)
    finite = np.isfinite(values)
    if finite.sum() < 3:
        return np.array([], dtype=float)
    trend = np.polynomial.Polynomial.fit(x[finite], values[finite], deg=1)(x)
    return (values - trend)[finite]


def _collected_block_resampled_fluctuations(
    analog_values, start, end, window=50, block_size=8, taper_points=15, rng=None,
):
    """Synthesize correlated residual texture collected from analogue patching."""
    rng = rng or np.random.default_rng()
    left = analog_values[max(0, start - max(window, 3)):start]
    right = analog_values[end + 1:min(analog_values.size, end + 1 + max(window, 3))]
    residuals = [_collected_local_residual(left), _collected_local_residual(right)]
    sources, scales = [], []
    for residual in residuals:
        scale = float(np.std(residual)) if residual.size else np.nan
        if residual.size >= 3 and np.isfinite(scale) and scale > np.finfo(float).eps:
            sources.append((residual - np.mean(residual)) / scale)
            scales.append(scale)
        else:
            sources.append(None)
            scales.append(np.nan)
    available = [source for source in sources if source is not None]
    if not available:
        return np.zeros(end - start + 1)
    valid_scales = [scale for scale in scales if np.isfinite(scale)]
    left_scale = scales[0] if np.isfinite(scales[0]) else valid_scales[0]
    right_scale = scales[1] if np.isfinite(scales[1]) else valid_scales[-1]
    size = end - start + 1
    signature = np.empty(size)
    cursor = 0
    while cursor < size:
        source = available[int(rng.integers(0, len(available)))]
        count = min(max(int(block_size), 1), size - cursor, source.size)
        source_start = int(rng.integers(0, source.size - count + 1))
        signature[cursor:cursor + count] = source[source_start:source_start + count]
        cursor += count
    signature -= np.mean(signature)
    signature *= np.linspace(left_scale, right_scale, size)
    taper_points = min(max(int(taper_points), 0), size // 2)
    if taper_points:
        taper = np.ones(size)
        ramp = np.sin(np.linspace(0, np.pi / 2, taper_points)) ** 2
        taper[:taper_points], taper[-taper_points:] = ramp, ramp[::-1]
        signature *= taper
    return signature


def collected_patch_profile(analog_profile, photon_profile, start, end, method="scaled_photon",
                            analog_fit_degree=7, scale_boundary_window=10,
                            add_analog_fluctuations=False, fluctuation_window=50,
                            fluctuation_block_size=8, fluctuation_taper_points=15, rng=None):
    """Patch an analogue interval using scaled photon data or a polynomial fit."""
    if method not in COLLECTED_PATCH_METHODS:
        raise ValueError(f"method must be one of {sorted(COLLECTED_PATCH_METHODS)}")
    analog = np.asarray(analog_profile, dtype=float)
    region = slice(start, end + 1)
    original = analog[region]
    if method == "scaled_photon":
        photon = np.asarray(photon_profile, dtype=float)
        if analog.shape != photon.shape:
            raise ValueError("Analog and photon profiles must have the same shape.")
        replacement = photon[region] * _collected_linear_boundary_scale(
            original, photon[region], scale_boundary_window
        )
    else:
        x = np.arange(start, end + 1, dtype=float)
        finite = np.isfinite(original)
        degree = min(int(analog_fit_degree), int(finite.sum()) - 1)
        if degree < 1:
            raise ValueError("At least two finite analogue values are required.")
        replacement = np.polynomial.Polynomial.fit(x[finite], original[finite], deg=degree)(x)
    correction = np.linspace(original[0] - replacement[0], original[-1] - replacement[-1], original.size)
    replacement = replacement + correction
    fluctuation = np.zeros(original.size)
    if method == "analog_fit" and add_analog_fluctuations:
        fluctuation = _collected_block_resampled_fluctuations(
            analog, start, end, window=fluctuation_window,
            block_size=fluctuation_block_size, taper_points=fluctuation_taper_points, rng=rng,
        )
        replacement = replacement + fluctuation
    patched = analog.copy()
    patched[region] = replacement
    return patched, {
        "left_boundary_change": float(replacement[0] - original[0]),
        "right_boundary_change": float(replacement[-1] - original[-1]),
        "fluctuation_rms": float(np.sqrt(np.mean(fluctuation ** 2))),
        "finite_replacement": bool(np.all(np.isfinite(replacement))),
    }


def collected_patch_dataset(dataset, channel_pairs, start, end, method="scaled_photon", **patch_options):
    """Apply ``collected_patch_profile`` to eligible ``Raw_Lidar_Data`` profiles."""
    result = dataset.copy(deep=True)
    source = np.asarray(dataset["Raw_Lidar_Data"].values)
    output = result["Raw_Lidar_Data"].values
    report = []
    for pair in channel_pairs:
        failures = []
        for time_index in range(dataset.sizes["time"]):
            try:
                patched, _ = collected_patch_profile(
                    source[time_index, pair["analog_index"], :],
                    source[time_index, pair["photon_index"], :],
                    start, end, method=method, **patch_options,
                )
                output[time_index, pair["analog_index"], start:end + 1] = patched[start:end + 1]
            except (ValueError, FloatingPointError) as exc:
                failures.append((time_index, str(exc)))
        report.append({"channel": pair["stem"], "profiles_patched": dataset.sizes["time"] - len(failures),
                       "profiles_skipped": len(failures), "failures": failures})
    result.attrs.update(analog_patch_method=method, analog_patch_point_start=int(start), analog_patch_point_end=int(end))
    return result, report


@dataclass(frozen=True)
class CollectedRecoveryConfig:
    """Configuration collected from photon-counting shape recovery notebook."""
    analysis_range_m: tuple = (0.0, 5000.0)
    correction_range_m: tuple = (0.0, 1500.0)
    reference_range_m: tuple = (1500.0, 5000.0)
    min_snr_analog: float = 5.0
    min_snr_photon: float = 5.0
    min_reference_bins: int = 40
    min_reference_correlation: float = 0.95
    max_ratio_relative_mad: float = 0.10
    activation_relative_difference_pct: float = 10.0
    max_correction_factor: float = 3.0
    transition_width_m: float = 150.0
    epsilon: float = 1e-12


def collected_recover_photon_counting_from_analog_shape(
    altitude_m, analog_signal, photon_signal, analog_snr, photon_snr,
    *, analog_quality_mask=None, config=None,
):
    """Quality-gated near-range photon recovery using trusted analogue shape."""
    config = config or CollectedRecoveryConfig()
    altitude, analog, photon, snr_analog, snr_photon = [
        np.asarray(value, dtype=float)
        for value in (altitude_m, analog_signal, photon_signal, analog_snr, photon_snr)
    ]
    if any(value.ndim != 1 for value in (altitude, analog, photon, snr_analog, snr_photon)):
        raise ValueError("All inputs must be one-dimensional profiles.")
    if len({value.size for value in (altitude, analog, photon, snr_analog, snr_photon)}) != 1:
        raise ValueError("All inputs must have the same length.")
    if analog_quality_mask is None:
        quality = np.ones(altitude.shape, dtype=bool)
        warnings.warn("No independent analog_quality_mask supplied; result is experimental.", stacklevel=2)
    else:
        quality = np.asarray(analog_quality_mask, dtype=bool)
    finite = np.isfinite(analog) & np.isfinite(photon) & (analog > 0) & (photon > 0)
    reference = (finite & quality & (snr_analog >= config.min_snr_analog) &
                 (snr_photon >= config.min_snr_photon) &
                 (altitude >= config.reference_range_m[0]) &
                 (altitude <= config.reference_range_m[1]))
    diagnostics = {"accepted": False, "reference_bins": int(reference.sum())}
    if reference.sum() < config.min_reference_bins:
        diagnostics["reason"] = "too few trusted reference bins"
        return photon.copy(), diagnostics
    ratios = photon[reference] / analog[reference]
    scale = float(np.nanmedian(ratios))
    relative_mad = float(np.nanmedian(np.abs(ratios - scale)) / max(abs(scale), config.epsilon))
    correlation = float(np.corrcoef(analog[reference], photon[reference])[0, 1])
    diagnostics.update(scale=scale, reference_correlation=correlation, ratio_relative_mad=relative_mad)
    if not np.isfinite(correlation) or correlation < config.min_reference_correlation:
        diagnostics["reason"] = "reference correlation below threshold"
        return photon.copy(), diagnostics
    if relative_mad > config.max_ratio_relative_mad:
        diagnostics["reason"] = "analog/photon ratio is unstable in reference region"
        return photon.copy(), diagnostics
    expected = scale * analog
    difference = 100 * (expected - photon) / np.maximum(np.abs(expected), config.epsilon)
    correction_region = (finite & quality & (altitude >= config.correction_range_m[0]) &
                         (altitude <= config.correction_range_m[1]))
    apply_mask = correction_region & (difference >= config.activation_relative_difference_pct)
    factor = np.clip(expected / np.maximum(photon, config.epsilon), 1.0, config.max_correction_factor)
    transition_start = max(config.correction_range_m[0], config.correction_range_m[1] - config.transition_width_m)
    blend = np.ones(altitude.shape)
    transition = (altitude > transition_start) & (altitude <= config.correction_range_m[1])
    blend[transition] = ((config.correction_range_m[1] - altitude[transition]) /
                         max(config.correction_range_m[1] - transition_start, config.epsilon))
    corrected = photon.copy()
    effective_factor = 1 + blend * (factor - 1)
    corrected[apply_mask] *= effective_factor[apply_mask]
    diagnostics.update(accepted=True, reason="quality gates passed", corrected_bins=int(apply_mask.sum()),
                       maximum_applied_factor=float(np.nanmax(effective_factor[apply_mask])) if apply_mask.any() else 1.0,
                       expected_photon=expected, relative_difference_pct=difference, correction_mask=apply_mask)
    return corrected, diagnostics


def collected_gluing_metrics(analog, photon, glued, transition_mask=None):
    """Return common comparison metrics for every gluing method."""
    analog, photon, glued = [np.asarray(value, dtype=float) for value in (analog, photon, glued)]
    finite = np.isfinite(analog) & np.isfinite(photon) & np.isfinite(glued)
    mask = finite if transition_mask is None else finite & np.asarray(transition_mask, dtype=bool)
    if not np.any(mask):
        return {"valid_bins": 0, "rmse_vs_analog": np.nan, "rmse_vs_photon": np.nan,
                "correlation_analog_photon": np.nan}
    return {
        "valid_bins": int(mask.sum()),
        "rmse_vs_analog": float(np.sqrt(np.mean((glued[mask] - analog[mask]) ** 2))),
        "rmse_vs_photon": float(np.sqrt(np.mean((glued[mask] - photon[mask]) ** 2))),
        "correlation_analog_photon": float(np.corrcoef(analog[mask], photon[mask])[0, 1]),
        "maximum_absolute_step": float(np.nanmax(np.abs(np.diff(glued[mask])))) if mask.sum() > 1 else np.nan,
    }


# Source-preserving helpers extracted from the raw preprocessing notebook.

def raw_notebook_start_gluing(allChannel_dataset, ch_str_to_glue, avg_profile, init_bin=250, stop_bin=2000, *, PreProcess, get_channel_data, is_array_safe_for_svd, procGlu, procPre):
    import numpy as np
    import xarray as xr
    allChannel_dataset = allChannel_dataset.assign_coords({'channel_glued': ch_str_to_glue})
    if avg_profile:
        if 'glued_signal' not in allChannel_dataset:
            allChannel_dataset['glued_signal'] = xr.DataArray(np.full((len(ch_str_to_glue), len(allChannel_dataset.altitude)), np.nan), dims=['channel_glued', 'altitude'], coords={'channel_glued': ch_str_to_glue, 'altitude': allChannel_dataset.altitude})
            allChannel_dataset['glued_signal_range_min'] = xr.DataArray(np.full(len(ch_str_to_glue), np.nan), dims=['channel_glued'], coords={'channel_glued': ch_str_to_glue})
            allChannel_dataset['glued_signal_range_max'] = xr.DataArray(np.full(len(ch_str_to_glue), np.nan), dims=['channel_glued'], coords={'channel_glued': ch_str_to_glue})
    elif 'glued_signal' not in allChannel_dataset:
        allChannel_dataset['glued_signal'] = xr.DataArray(np.full((len(ch_str_to_glue), len(allChannel_dataset.altitude), len(allChannel_dataset.time)), np.nan), dims=['channel_glued', 'altitude', 'time'], coords={'channel_glued': ch_str_to_glue, 'altitude': allChannel_dataset.altitude, 'time': allChannel_dataset.time})
        allChannel_dataset['glued_signal_range_min'] = xr.DataArray(np.full(len(ch_str_to_glue), np.nan), dims=['channel_glued'], coords={'channel_glued': ch_str_to_glue})
        allChannel_dataset['glued_signal_range_max'] = xr.DataArray(np.full(len(ch_str_to_glue), np.nan), dims=['channel_glued'], coords={'channel_glued': ch_str_to_glue})
    for prepro_ch_str in ch_str_to_glue:
        prepro_ch_str_an = prepro_ch_str + '_an'
        prepro_ch_str_ph = prepro_ch_str + '_ph'
        channel_index_an = int(allChannel_dataset.channel_str.to_index().get_loc(prepro_ch_str_an))
        channel_index_ph = int(allChannel_dataset.channel_str.to_index().get_loc(prepro_ch_str_ph))
        print('Performing Gluing for:', prepro_ch_str_ph, prepro_ch_str_an)
        P_an = get_channel_data(allChannel_dataset, prepro_ch_str_an, rcs=False, avg=avg_profile)
        P_ph = get_channel_data(allChannel_dataset, prepro_ch_str_ph, rcs=False, avg=avg_profile)
        safe_SVD_an, msg = is_array_safe_for_svd(P_an)
        safe_SVD_ph, msg = is_array_safe_for_svd(P_an)
        print(P_ph)
        try:
            best_corr, best_range = procPre.find_best_correlation_range(P_ph[init_bin:stop_bin], P_an[init_bin:stop_bin])
            fit_params = PreProcess.linear_regression(P_ph[init_bin:], P_an[init_bin:], best_range)
            P_an = fit_params[0] * P_an + fit_params[1]
            max_index = len(P_ph)
            best_range = [min(best_range[0] + init_bin, max_index - 1), min(best_range[1] + init_bin, max_index)]
            bin0_ph = allChannel_dataset.first_bin.sel(channel=channel_index_ph).values
            bin0_an = allChannel_dataset.first_bin.sel(channel=channel_index_an).values
            gluing_altitude = allChannel_dataset.altitude.values
            print(f'Performing Gluing ({prepro_ch_str}) at range:', best_range[0] * 3.75, '-', best_range[1] * 3.75, ' m')
            P_glued = procGlu.splicing_an_ph(np.array(P_ph), np.array(P_an), np.array(best_range), np.array(allChannel_dataset.altitude.values))
            allChannel_dataset['glued_signal'].loc[{'channel_glued': prepro_ch_str}] = P_glued
            allChannel_dataset['glued_signal'].attrs['description'] = 'Glued lidar signal.'
            allChannel_dataset['glued_signal'].attrs['units'] = 'a.u'
            allChannel_dataset['glued_signal'].attrs['first bin'] = f'analog channel: {bin0_an}.\nphoton counting channel: {bin0_ph}.'
            allChannel_dataset['glued_signal_range_min'].loc[{'channel_glued': prepro_ch_str}] = best_range[0] * 3.75
            allChannel_dataset['glued_signal_range_max'].loc[{'channel_glued': prepro_ch_str}] = best_range[1] * 3.75
        except Exception as e:
            print(f'Error during gluing for {prepro_ch_str}: {e}')
            allChannel_dataset['glued_signal'].loc[{'channel_glued': prepro_ch_str}] = np.nan
            allChannel_dataset['glued_signal_range_min'].loc[{'channel_glued': prepro_ch_str}] = np.nan
            allChannel_dataset['glued_signal_range_max'].loc[{'channel_glued': prepro_ch_str}] = np.nan
    return allChannel_dataset


def raw_notebook_is_array_safe_for_svd(A, condition_threshold=1000000000000.0):
    import numpy as np
    '\n    Checks if a numpy array A is likely to run SVD without encountering convergence issues.\n    \n    Parameters:\n        A (np.array): The input matrix.\n        condition_threshold (float): Maximum acceptable condition number. Default is 1e12.\n        \n    Returns:\n        safe (bool): True if the array passes all checks, False otherwise.\n        message (str): Explanation of the check result.\n    '
    if np.isnan(A).any():
        return (False, 'Array contains NaN values.')
    if np.isinf(A).any():
        return (False, 'Array contains infinite values.')
    try:
        cond = np.linalg.cond(A)
    except Exception as e:
        return (False, f'Error computing condition number: {e}')
    if cond > condition_threshold:
        return (False, f'Matrix condition number is too high ({cond:.2e}); it may be ill-conditioned.')
    try:
        _ = np.linalg.svd(A, full_matrices=False)
    except np.linalg.LinAlgError as e:
        return (False, f'SVD did not converge: {e}')
    except Exception as e:
        return (False, f'Unexpected error during SVD: {e}')
    return (True, 'Matrix is safe for SVD.')


