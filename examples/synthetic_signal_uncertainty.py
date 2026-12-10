"""Estimate signal uncertainty from profiles generated in memory."""

import numpy as np
import xarray as xr

from emoral_processing._inelastic_products import add_lidar_signal_uncertainties


def main():
    altitude = np.arange(30.0, 330.0, 30.0)
    time = np.datetime64("2020-01-01") + np.arange(9) * np.timedelta64(60, "s")
    signal = np.exp(-altitude[:, None] / 180) * (1 + 0.02 * np.arange(time.size))
    profiles = xr.Dataset(
        {"lidar_signal": (("altitude", "time"), signal)},
        coords={"altitude": altitude, "time": time},
    )
    result = add_lidar_signal_uncertainties(profiles, temporal_smoothing_profiles=3)
    sample = result.lidar_signal_absolute_uncertainty.isel(altitude=0, time=4).item()
    print(f"Processed {time.size} synthetic profiles across {altitude.size} range bins.")
    print(f"Example absolute signal uncertainty: {sample:.6f}")


if __name__ == "__main__":
    main()
