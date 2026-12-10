"""
FFT-based band-stop filtering for lidar profiles.

This module provides a lightweight filtering function designed to remove
periodic electronic artifacts (ringing) from lidar range profiles.
The filter parameters are determined automatically using FFT peak detection.

The implementation is intentionally minimal and is designed to be integrated
into larger data processing pipelines.

Main function
-------------
filter_profile_fft(profile: np.ndarray) -> np.ndarray

The function:
    • detects dominant spectral peaks in the FFT of the signal
    • builds Butterworth band-stop filters around detected frequencies
    • applies filtering only within a selected range interval

Dependencies
------------
numpy
scipy.signal

Author
------
Tycjan Kossowski-Kołodziej
University of Warsaw

Created: 2026
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks, peak_widths


def filter_profile_fft(
    profile: np.ndarray, # Input lidar range profile (1D signal).
    fs: float = 40e6, # Sampling frequency [Hz].
    dr: float = 3.75, # Range bin size [m].
    fft_range_m: tuple[float, float] = (900, 1700), # Range interval used for FFT peak detection [m].
    filter_range_m: tuple[float, float] = (900, 2500), # Range interval where band-stop filtering is applied [m].
    auto_min_freq_mhz: float = 2.0, # Minimum frequency considered for peak detection [MHz].
    auto_max_freq_mhz: float = 12.0, # Maximum frequency considered for peak detection [MHz].
    auto_num_peaks: int = 12, # Maximum number of FFT peaks used to build filters.
    auto_peak_prominence_factor: float = 0.1, # Peak prominence threshold relative to FFT baseline.
    auto_peak_height_factor: float = 0.1, # Peak height threshold relative to FFT baseline.
    auto_min_margin: float = 0.01, # Minimum relative bandwidth of the band-stop filter.
    auto_max_margin: float = 0.5, # Maximum relative bandwidth of the band-stop filter.
    auto_filter_order: int = 1, # Butterworth filter order.
    force_margin_factor: float = 2.5, # Forces wider margins
    use_window: bool = True, # Apply Hanning window before FFT computation
) -> np.ndarray:

    """
        FFT-based band-stop filtering for lidar profiles.
        Main function: filter_profile_fft(profile: np.ndarray) -> np.ndarray

        The function:
        detects dominant spectral peaks in the FFT of the signal,
        builds Butterworth band-stop filters around detected frequencies,
        applies filtering only within a selected range interval.
        """

    profile = np.asarray(profile, dtype=float).copy()
    n = len(profile)

    def meters_to_bin_range(start_m: float, end_m: float) -> tuple[int, int]:
        start_bin = max(0, int(start_m / dr))
        end_bin = min(n, int(end_m / dr))
        if start_bin >= end_bin:
            raise ValueError("Invalid range: start must be smaller than end.")
        return start_bin, end_bin

    def compute_fft_magnitude(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = y.astype(float, copy=True)
        y = y - np.mean(y)

        if use_window:
            y = y * np.hanning(len(y))

        Y = np.fft.rfft(y)
        f = np.fft.rfftfreq(len(y), d=1 / fs)
        mag = np.abs(Y)
        return f, mag

    def make_bandstop_sos(stop_low: float, stop_high: float, order: int):
        nyq = 0.5 * fs
        low = stop_low / nyq
        high = stop_high / nyq
        if not (0 < low < high < 1):
            raise ValueError(
                f"Invalid band-stop range: {stop_low/1e6:.3f}-{stop_high/1e6:.3f} MHz"
            )
        return butter(order, [low, high], btype="bandstop", output="sos")

    # --- FFT analysis window ---
    fft_start, fft_end = meters_to_bin_range(*fft_range_m)
    y_fft = profile[fft_start:fft_end]

    f, mag = compute_fft_magnitude(y_fft)

    # --- auto-detect peaks ---
    band_mask = (f >= auto_min_freq_mhz * 1e6) & (f <= auto_max_freq_mhz * 1e6)
    f_sel = f[band_mask]
    mag_sel = mag[band_mask]

    if len(f_sel) < 5:
        return profile

    baseline = np.median(mag_sel)
    prominence = auto_peak_prominence_factor * baseline
    min_height = auto_peak_height_factor * baseline

    peaks, props = find_peaks(
        mag_sel,
        prominence=prominence,
        height=min_height
    )

    if len(peaks) == 0:
        return profile

    peak_heights = props["peak_heights"]
    order_idx = np.argsort(peak_heights)[::-1]
    peaks = peaks[order_idx[:auto_num_peaks]]
    peaks = np.sort(peaks)

    widths, _, left_ips, right_ips = peak_widths(mag_sel, peaks, rel_height=0.5)
    dfreq = f_sel[1] - f_sel[0]

    sos_filters = []
    for peak_idx, left_ip, right_ip in zip(peaks, left_ips, right_ips):
        peak_freq = f_sel[peak_idx]
        width_hz = max((right_ip - left_ip) * dfreq, dfreq)

        margin = 0.5 * width_hz / peak_freq * force_margin_factor
        margin = float(np.clip(margin, auto_min_margin, auto_max_margin))

        stop_low = peak_freq * (1 - margin)
        stop_high = peak_freq * (1 + margin)

        sos_filters.append(make_bandstop_sos(stop_low, stop_high, auto_filter_order))

    # --- apply filtering only in selected range ---
    filter_start, filter_end = meters_to_bin_range(*filter_range_m)
    filtered = profile.copy()
    segment = filtered[filter_start:filter_end].copy()

    for sos in sos_filters:
        segment = sosfiltfilt(sos, segment)

    filtered[filter_start:filter_end] = segment
    return filtered