"""
FFT-based band-stop filtering for lidar profiles.

This module provides a lightweight filtering function designed to remove
periodic electronic artifacts (ringing) from lidar range profiles.
The filter parameters can be determined automatically using FFT peak
detection and/or provided manually as forced filters.

The implementation is intentionally minimal and is designed to be integrated
into larger data processing pipelines.

Main function
-------------
filter_profile_fft(profile: np.ndarray) -> np.ndarray

The function:
    • detects dominant spectral peaks in the FFT of the signal
    • builds Butterworth band-stop filters around detected frequencies
    • optionally adds user-defined forced filters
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
    profile: np.ndarray,
    fs: float = 40e6,
    dr: float = 3.75,
    fft_range_m: tuple[float, float] = (900, 1700),
    filter_range_m: tuple[float, float] = (900, 2500),
    auto_min_freq_mhz: float = 2.0,
    auto_max_freq_mhz: float = 12.0,
    auto_num_peaks: int = 12,
    auto_peak_prominence_factor: float = 0.1,
    auto_peak_height_factor: float = 0.1,
    auto_min_margin: float = 0.01,
    auto_max_margin: float = 0.5,
    auto_filter_order: int = 1,
    force_margin_factor: float = 2.5,
    use_window: bool = True,
    auto_detect_filters: bool = True,
    use_forced_filters: bool = False,
    forced_filters: list[tuple[float, float, int]] | None = None,
    apply_smoothing: bool = True,
    smoothing_window_bins: int = 21,
    smooth_full_profile: bool = False,
) -> np.ndarray:
    """
    FFT-based band-stop filtering for lidar profiles.

    Parameters
    ----------
    profile : np.ndarray
        Input lidar range profile (1D signal).
    fs : float, default=40e6
        Sampling frequency [Hz].
    dr : float, default=3.75
        Range bin size [m].
    fft_range_m : tuple[float, float], default=(900, 1700)
        Range interval used for FFT peak detection [m].
    filter_range_m : tuple[float, float], default=(900, 2500)
        Range interval where band-stop filtering is applied [m].
    auto_min_freq_mhz : float, default=2.0
        Minimum frequency considered for automatic peak detection [MHz].
    auto_max_freq_mhz : float, default=12.0
        Maximum frequency considered for automatic peak detection [MHz].
    auto_num_peaks : int, default=12
        Maximum number of FFT peaks used to build automatic filters.
    auto_peak_prominence_factor : float, default=0.1
        Peak prominence threshold relative to FFT baseline.
    auto_peak_height_factor : float, default=0.1
        Peak height threshold relative to FFT baseline.
    auto_min_margin : float, default=0.01
        Minimum relative half-width of automatic band-stop filters.
    auto_max_margin : float, default=0.5
        Maximum relative half-width of automatic band-stop filters.
    auto_filter_order : int, default=1
        Butterworth filter order for automatically detected filters.
    force_margin_factor : float, default=2.5 --> 2.5 evaluated from some test cases
        Scale factor used to widen automatically estimated filter widths.
    use_window : bool, default=True
        Apply Hann window before FFT computation.
    auto_detect_filters : bool, default=True
        Enable automatic FFT peak detection and filter construction.
    use_forced_filters : bool, default=False
        Enable manually specified forced filters.
    forced_filters : list[tuple[float, float, int]] | None, default=None
        Manual filters defined as:
            (peak_mhz, margin, order)
        where:
            peak_mhz : float
                Filter center frequency [MHz]
            margin : float
                Relative half-width, must satisfy 0 < margin < 1
            order : int
                Butterworth filter order
    apply_smoothing : bool, default=True
        Apply moving-average smoothing filter.
    smoothing_window_bins : int, default=21
        Smoothing window size in bins.
    smooth_full_profile : bool, default=False
        If True, apply smoothing to the entire profile.
        If False, apply smoothing only within the filtered range.
    Returns
    -------
    np.ndarray
        Filtered lidar profile.

    Notes
    -----
    The function applies filtering only within `filter_range_m`.
    Outside this interval, the profile is left unchanged.
    """

    profile = np.asarray(profile, dtype=float).copy()

    if profile.ndim != 1:
        raise ValueError("profile must be a 1D array")

    n = len(profile)
    if n < 2:
        raise ValueError("profile must contain at least 2 samples")

    def moving_average_1d(y, window):
        y = np.asarray(y, dtype=float).copy()
        window = int(window)

        if window <= 1:
            return y
        if window > len(y):
            raise ValueError("smoothing_window_bins cannot be larger than signal length")

        kernel = np.ones(window, dtype=float) / window
        return np.convolve(y, kernel, mode="same")

    def meters_to_bin_range(start_m: float, end_m: float) -> tuple[int, int]:
        start_bin = max(0, int(start_m / dr))
        end_bin = min(n, int(end_m / dr))
        if start_bin >= end_bin:
            raise ValueError("Invalid range: start must be smaller than end.")
        return start_bin, end_bin

    def compute_fft_magnitude(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = np.asarray(y, dtype=float).copy()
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

    def build_forced_filter_specs(
        filters: list[tuple[float, float, int]]
    ) -> list[dict]:
        specs = []

        for item in filters:
            if len(item) != 3:
                raise ValueError(
                    "Each forced filter must be defined as (peak_mhz, margin, order)"
                )

            peak_mhz, margin, order = item

            peak_hz = float(peak_mhz) * 1e6
            margin = float(margin)
            order = int(order)

            if peak_hz <= 0:
                raise ValueError(f"Peak frequency must be > 0, got {peak_mhz} MHz")
            if not (0 < margin < 1):
                raise ValueError(f"Margin must satisfy 0 < margin < 1, got {margin}")
            if order < 1:
                raise ValueError(f"Filter order must be >= 1, got {order}")

            stop_low = peak_hz * (1 - margin)
            stop_high = peak_hz * (1 + margin)

            specs.append(
                {
                    "peak": peak_hz,
                    "margin": margin,
                    "order": order,
                    "stop_low": stop_low,
                    "stop_high": stop_high,
                    "source": "forced",
                }
            )

        return specs

    filter_specs = []

    if auto_detect_filters:
        fft_start, fft_end = meters_to_bin_range(*fft_range_m)
        y_fft = profile[fft_start:fft_end]

        f, mag = compute_fft_magnitude(y_fft)

        band_mask = (f >= auto_min_freq_mhz * 1e6) & (f <= auto_max_freq_mhz * 1e6)
        f_sel = f[band_mask]
        mag_sel = mag[band_mask]

        if len(f_sel) >= 5:
            baseline = np.median(mag_sel)
            prominence = auto_peak_prominence_factor * baseline
            min_height = auto_peak_height_factor * baseline

            peaks, props = find_peaks(
                mag_sel,
                prominence=prominence,
                height=min_height,
            )

            if len(peaks) > 0:
                peak_heights = props["peak_heights"]
                order_idx = np.argsort(peak_heights)[::-1]
                peaks = peaks[order_idx[:auto_num_peaks]]
                peaks = np.sort(peaks)

                _, _, left_ips, right_ips = peak_widths(
                    mag_sel, peaks, rel_height=0.5
                )
                dfreq = f_sel[1] - f_sel[0]

                for peak_idx, left_ip, right_ip in zip(peaks, left_ips, right_ips):
                    peak_freq = f_sel[peak_idx]
                    width_hz = max((right_ip - left_ip) * dfreq, dfreq)

                    margin = 0.5 * width_hz / peak_freq * force_margin_factor
                    margin = float(np.clip(margin, auto_min_margin, auto_max_margin))

                    stop_low = peak_freq * (1 - margin)
                    stop_high = peak_freq * (1 + margin)

                    filter_specs.append(
                        {
                            "peak": float(peak_freq),
                            "margin": margin,
                            "order": int(auto_filter_order),
                            "stop_low": float(stop_low),
                            "stop_high": float(stop_high),
                            "source": "auto",
                        }
                    )

    if use_forced_filters:
        if forced_filters is None:
            forced_filters = []
        filter_specs.extend(build_forced_filter_specs(forced_filters))

    filter_start, filter_end = meters_to_bin_range(*filter_range_m)
    filtered = profile.copy()

    if filter_specs:
        sos_filters = [
            make_bandstop_sos(spec["stop_low"], spec["stop_high"], spec["order"])
            for spec in filter_specs
        ]

        segment = filtered[filter_start:filter_end].copy()

        for sos in sos_filters:
            segment = sosfiltfilt(sos, segment)

        filtered[filter_start:filter_end] = segment

    if apply_smoothing:

        if smooth_full_profile:
            filtered = moving_average_1d(filtered, smoothing_window_bins)

        else:
            pad = smoothing_window_bins // 2

            smooth_start = max(0, filter_start - pad)
            smooth_end = min(len(filtered), filter_end + pad)

            extended_segment = filtered[smooth_start:smooth_end].copy()
            smoothed_extended = moving_average_1d(extended_segment, smoothing_window_bins)

            inner_start = filter_start - smooth_start
            inner_end = inner_start + (filter_end - filter_start)

            filtered[filter_start:filter_end] = smoothed_extended[inner_start:inner_end]

    return filtered