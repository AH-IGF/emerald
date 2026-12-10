"""
_error
===========

This module provides functionalities for propagating errors

Author: Afwan Hafiz
Date: 31.07.2023
"""

import numpy as np
import pandas as pd
import math
from dataclasses import dataclass
try: 
    import cupy as cp
except ImportError:
    print("CuPy is not installed. Falling back to NumPy if available.")


@dataclass(frozen=True)
class UncertaintyResult:
    """A value and its one-standard-deviation absolute uncertainty."""

    value: np.ndarray
    uncertainty: np.ndarray

    @property
    def relative_uncertainty(self):
        """Return sigma/|value| for finite nonzero values and valid 1σ."""
        value, sigma = np.broadcast_arrays(
            np.asarray(self.value, dtype=float), np.asarray(self.uncertainty, dtype=float)
        )
        return np.divide(
            sigma, np.abs(value), out=np.full_like(sigma, np.nan),
            where=np.isfinite(value) & (value != 0) & np.isfinite(sigma) & (sigma >= 0),
        )


class BasicErrorPropagation:
    """First-order propagation for independent input uncertainties.

    All uncertainty inputs are absolute one-standard-deviation values. These
    methods assume independent inputs unless a covariance is explicitly given.
    """

    @staticmethod
    def add_subtract(a, sigma_a, b, sigma_b, operation="subtract", covariance=0.0):
        a, b = np.asarray(a, float), np.asarray(b, float)
        sign = -1.0 if operation == "subtract" else 1.0
        value = a + sign * b
        variance = np.asarray(sigma_a, float) ** 2 + np.asarray(sigma_b, float) ** 2
        variance += 2.0 * sign * np.asarray(covariance, float)
        return UncertaintyResult(value, np.sqrt(np.maximum(variance, 0.0)))

    @staticmethod
    def multiply_divide(a, sigma_a, b, sigma_b, operation="multiply"):
        a, b = np.asarray(a, float), np.asarray(b, float)
        sigma_a, sigma_b = np.asarray(sigma_a, float), np.asarray(sigma_b, float)
        if operation == "multiply":
            value = a * b
            sigma = np.sqrt((b * sigma_a) ** 2 + (a * sigma_b) ** 2)
        elif operation == "divide":
            value = a / b
            sigma = np.sqrt((sigma_a / b) ** 2 + (a * sigma_b / b**2) ** 2)
        else:
            raise ValueError("operation must be 'multiply' or 'divide'")
        return UncertaintyResult(value, sigma)

    @staticmethod
    def scale(value, uncertainty, factor, factor_uncertainty=0.0):
        return BasicErrorPropagation.multiply_divide(
            value, uncertainty, factor, factor_uncertainty, operation="multiply"
        )

    @staticmethod
    def power(value, uncertainty, exponent):
        value = np.asarray(value, float)
        result = value**exponent
        sigma = np.abs(exponent * value ** (exponent - 1)) * np.asarray(uncertainty, float)
        return UncertaintyResult(result, sigma)

    @staticmethod
    def weighted_sum(values, uncertainties, weights, axis=0):
        values, uncertainties, weights = map(lambda x: np.asarray(x, float), (values, uncertainties, weights))
        return UncertaintyResult(
            np.sum(weights * values, axis=axis),
            np.sqrt(np.sum((weights * uncertainties) ** 2, axis=axis)),
        )

    @staticmethod
    def mean(values, uncertainties, axis=0):
        values, uncertainties = np.asarray(values, float), np.asarray(uncertainties, float)
        n = values.shape[axis]
        return UncertaintyResult(
            np.mean(values, axis=axis),
            np.sqrt(np.sum(uncertainties**2, axis=axis)) / n,
        )


class LidarErrorPropagation:
    """Basic lidar-specific propagation building blocks.

    These methods do not constitute a complete ELPP uncertainty model. They
    make the assumptions explicit so each processing stage can adopt them
    independently in a future notebook integration.
    """

    @staticmethod
    def photon_poisson(counts, scale=1.0):
        counts = np.asarray(counts, float)
        sigma = np.sqrt(np.clip(counts, 0.0, None)) * abs(scale)
        return UncertaintyResult(counts * scale, sigma)

    @staticmethod
    def subtract_background(signal, signal_uncertainty, background, background_uncertainty):
        return BasicErrorPropagation.add_subtract(
            signal, signal_uncertainty, background, background_uncertainty, "subtract"
        )

    @staticmethod
    def range_correct(signal, signal_uncertainty, range_m, range_uncertainty=0.0):
        signal, sigma_signal = np.asarray(signal, float), np.asarray(signal_uncertainty, float)
        range_m, sigma_range = np.asarray(range_m, float), np.asarray(range_uncertainty, float)
        value = signal * range_m**2
        sigma = np.sqrt((range_m**2 * sigma_signal) ** 2 + (2 * signal * range_m * sigma_range) ** 2)
        return UncertaintyResult(value, sigma)

    @staticmethod
    def nonparalyzable_dead_time(measured_rate, measured_uncertainty, dead_time, dead_time_uncertainty=0.0):
        measured_rate = np.asarray(measured_rate, float)
        sigma_m = np.asarray(measured_uncertainty, float)
        tau, sigma_tau = float(dead_time), float(dead_time_uncertainty)
        denominator = 1.0 - tau * measured_rate
        valid = (measured_rate >= 0) & (denominator > 0)
        corrected = np.full_like(measured_rate, np.nan)
        sigma = np.full_like(measured_rate, np.nan)
        corrected[valid] = measured_rate[valid] / denominator[valid]
        sigma[valid] = np.sqrt(
            (sigma_m[valid] / denominator[valid] ** 2) ** 2
            + (measured_rate[valid] ** 2 * sigma_tau / denominator[valid] ** 2) ** 2
        )
        return UncertaintyResult(corrected, sigma)

    @staticmethod
    def paralyzable_dead_time(corrected_rate, measured_uncertainty, dead_time, dead_time_uncertainty=0.0):
        """Propagate uncertainty after the paralyzable inverse was solved.

        ``corrected_rate`` is the selected physical root of m=r*exp(-tau*r).
        This method propagates errors only; it deliberately does not solve the
        inverse or select between its two mathematical branches.
        """
        rate = np.asarray(corrected_rate, float)
        sigma_m = np.asarray(measured_uncertainty, float)
        tau, sigma_tau = float(dead_time), float(dead_time_uncertainty)
        denominator = 1.0 - tau * rate
        valid = (rate >= 0) & (rate <= 1.0 / tau) & (denominator > 0)
        sigma = np.full_like(rate, np.nan)
        dm_factor = np.exp(tau * rate[valid]) / denominator[valid]
        dtau_factor = rate[valid] ** 2 / denominator[valid]
        sigma[valid] = np.sqrt((dm_factor * sigma_m[valid]) ** 2 + (dtau_factor * sigma_tau) ** 2)
        return UncertaintyResult(rate, sigma)

def get_std(std1, std2, debug=False):
    """
    Basic propagation of two variables with uncertainties for addition and substraction operation
    :param std1: array-like or scalar
    :param std2: array-like or scalar (default set to 0, module will generate zero-valued array in the size of std1)
    :return array-like or scalar propagated error from two input variables
    """
    std1 = cp.array(std1)
    if type(std2) != type(std1):
        std2 = cp.array([std2]*(len(std1)))
    else:
        if std1.size != std2.size:
            if debug: print(std2.size)
            std2 = cp.array([std2] * (len(std1)))
        else:
            std2 = cp.array(std2)
    return cp.sqrt((std1 ** 2) + (std2 ** 2))

def get_std_cpu(std1, std2):
    """
    Basic propagation of two variables with uncertainties
    :param std1: array-like or scalar
    :param std2: array-like or scalar (default set to 0, module will generate zero-valued array in the size of std1)
    :return array-like or scalar propagated error from two input variables
    """
    try: std1 = np.array(std1.get())
    except: std1 = np.array(std1)
    if type(std2) != type(std1):
        try: std2 = np.array([std2]*(len(std1)))
        except: std2 = np.array([std2.get()] * (len(std1)))
    else:
        if std1.size != std2.size:
            std2 = np.array([std2] * (len(std1)))
        else:
            try: std2 = np.array(std2.get())
            except: std2 = np.array(std2)
    return np.sqrt(std1 ** 2 + (std2) ** 2)


def add_subtract_error(std1, std2):
    return math.sqrt(std1**2 + std2**2)

def multiply_divide_error(std1, std2, A, B):
    try:    relative_std1 = std1 / A
    except: relative_std1 = np.nan
    try:    relative_std2 = std2 / B
    except: relative_std2 = np.nan
    return np.sqrt(relative_std1**2 + relative_std2**2)


# for range correction process:

def calc_std_rcs(sig_dataframe, rcs_dataframe, error_dataframe):
    """
    sig_dataframe, Dataframe of non rcs lidar signal
    rcs_dataframe, Dataframe of rcs lidar signal
    error_dataframe, Dataframe of std of non rcs lidar signal
    """

    rcs = rcs_dataframe
    std = error_dataframe
    ch_col = [col for col in rcs.columns if 'alti' not in col]
    std_rcs = pd.DataFrame(rcs['altitude'])
    for ch in ch_col:
        ch_rcs = rcs[ch]
        ch_std = std[ch]
        constant = rcs['altitude'] * 2
        # Calculate the absolute error in z
        # z = ch_rcs * constant**2
        absolute_error_z = abs(ch_rcs) * (ch_std / abs(sig_dataframe[ch]))
        std_rcs[ch] = absolute_error_z
    return std_rcs


def calc_std_fitting(a, b, x_values, delta_x_values):
    """
    Calculate error propagation for the fitting equation y = ax + b.

    Parameters:
    - a (float): The constant 'a' without error.
    - b (float): The constant 'b' without error.
    - x_values (array-like): An array of data values 'x'.
    - delta_x_values (array-like): An array of corresponding errors for 'x'.

    Returns:
    - y_values (numpy.ndarray): An array of calculated 'y' values.
    - delta_y_values (numpy.ndarray): An array of absolute errors in 'y'.
    """

    # Calculate the absolute error in y for each x
    delta_y_values = np.sqrt((a * delta_x_values)**2 + (0)**2)

    # Calculate y for each x
    # y_values = a * x_values + b

    return delta_y_values #y_values,


def error_rcs(sig_dataframe, rcs_dataframe, error_dataframe):
    """
    sig_dataframe, Dataframe of non rcs lidar signal
    rcs_dataframe, Dataframe of rcs lidar signal
    error_dataframe, Dataframe of std of non rcs lidar signal
    """

    rcs = rcs_dataframe
    std = error_dataframe
    ch_col = [col for col in rcs.columns if 'alti' not in col]
    std_rcs = pd.DataFrame(rcs['altitude'])
    for ch in ch_col:
        ch_rcs = rcs[ch]
        ch_std = std[ch]
        constant = rcs['altitude'] * 2
        # Calculate the absolute error in z
        # z = ch_rcs * constant**2
        absolute_error_z = abs(ch_rcs) * (ch_std / abs(sig_dataframe[ch]))
        std_rcs[ch] = absolute_error_z
    return std_rcs


def calc_std_fitting_v2(a, b, x_values, delta_x_values):
    """
    Calculate error propagation for the fitting equation y = ax + b.

    Parameters:
    - a (float): The constant 'a' without error.
    - b (float): The constant 'b' without error.
    - x_values (array-like): An array of data values 'x'.
    - delta_x_values (array-like): An array of corresponding errors for 'x'.

    Returns:
    - y_values (numpy.ndarray): An array of calculated 'y' values.
    - delta_y_values (numpy.ndarray): An array of absolute errors in 'y'.
    """

    # Calculate the absolute error in y for each x
    delta_y_values = np.sqrt((a * delta_x_values)**2 + (0)**2)

    # Calculate y for each x
    y_values = a * x_values + b

    return y_values, delta_y_values
