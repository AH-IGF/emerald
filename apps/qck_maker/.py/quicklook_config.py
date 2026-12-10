"""Typed, strict configuration loader for the raw-data quicklook notebook."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping
import tomllib
import warnings


class ConfigurationError(ValueError):
    """Raised when a quicklook configuration value is invalid."""


def _fail(key: str, value: Any, reason: str) -> None:
    raise ConfigurationError(f"{key}: {reason}; problematic value={value!r}")


def _table(data: Any, key: str, allowed: set[str]) -> Mapping[str, Any]:
    if not isinstance(data, dict):
        _fail(key, data, "expected a TOML table")
    missing = sorted(allowed - data.keys())
    if missing:
        _fail(f"{key}.{missing[0]}", None, "missing required key")
    unknown = sorted(data.keys() - allowed)
    if unknown:
        _fail(f"{key}.{unknown[0]}", data[unknown[0]], "unknown key")
    return data


def _value(data: Mapping[str, Any], key: str, expected: type) -> Any:
    value = data[key.rsplit(".", 1)[-1]]
    if expected is bool:
        valid = type(value) is bool
    elif expected is int:
        valid = type(value) is int
    elif expected is float:
        valid = type(value) in (int, float)
    else:
        valid = isinstance(value, expected)
    if not valid:
        _fail(key, value, f"expected {expected.__name__}")
    return float(value) if expected is float else value


def _list(
    data: Mapping[str, Any],
    key: str,
    item_type: type,
    *,
    length: int | None = None,
) -> list[Any]:
    value = data[key.rsplit(".", 1)[-1]]
    if not isinstance(value, list):
        _fail(key, value, "expected an array")
    if length is not None and len(value) != length:
        _fail(key, value, f"expected exactly {length} items")
    converted = []
    for index, item in enumerate(value):
        if item_type is int:
            valid = type(item) is int
        elif item_type is float:
            valid = type(item) in (int, float)
        else:
            valid = isinstance(item, item_type)
        if not valid:
            _fail(f"{key}[{index}]", item, f"expected {item_type.__name__}")
        converted.append(float(item) if item_type is float else item)
    return converted


def _timestamp(value: str, key: str) -> datetime:
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        _fail(key, value, 'expected timestamp format "YYYY-MM-DD HH:MM:SS"')


def _ordered(values: list[float], key: str, *, minimum: float | None = None) -> None:
    if values[0] >= values[1]:
        _fail(key, values, "range must be strictly increasing")
    if minimum is not None and values[0] < minimum:
        _fail(key, values, f"range values must be >= {minimum}")


def _path(value: str, key: str, *, required: bool, kind: str) -> Path | None:
    if not value:
        if required:
            _fail(key, value, "path is required")
        return None
    path = Path(value).expanduser()
    if required and not path.exists():
        _fail(key, value, "required path does not exist")
    if required and kind == "file" and not path.is_file():
        _fail(key, value, "required path is not a file")
    if required and kind == "directory" and not path.is_dir():
        _fail(key, value, "required path is not a directory")
    return path


@dataclass(frozen=True)
class DatasetConfig:
    from_excel: bool
    excel_row: int
    campaign_name: str
    normal_data_dir: str
    auto_dark: bool
    dark_data_dir: str
    old_system: bool


@dataclass(frozen=True)
class TimeConfig:
    enabled: bool
    start: str
    end: str
    start_datetime: datetime
    end_datetime: datetime


@dataclass(frozen=True)
class RunConfig:
    dataset: DatasetConfig
    time: TimeConfig
    channel_ids: tuple[int, ...]
    maximum_altitude_m: float


@dataclass(frozen=True)
class InstallationConfig:
    quicklook_settings_workbook: str
    system_settings_workbook: str
    system_settings_sheet: str
    raw_data_root: str
    vdr_processed_root: str
    vdr_calibration_workbook: str
    quicklook_output_root: str


@dataclass(frozen=True)
class ProcessingConfig:
    values: Mapping[str, Any]

    def __getattr__(self, name: str) -> Any:
        try:
            return self.values[name]
        except KeyError as error:
            raise AttributeError(name) from error


@dataclass(frozen=True)
class PlotConfig:
    values: Mapping[str, Any]

    def __getattr__(self, name: str) -> Any:
        try:
            return self.values[name]
        except KeyError as error:
            raise AttributeError(name) from error


@dataclass(frozen=True)
class RatioPlotConfig:
    """Validated channel-ratio plot selections."""

    ratio_470_387_modes: tuple[str, ...]
    ratio_408_387_modes: tuple[str, ...]
    vmax_search_altitude_m: tuple[float, float]


@dataclass(frozen=True)
class OptionalConfig:
    fluorescence: Mapping[str, Any]
    fft_diagnostic: Mapping[str, Any]
    vdr: Mapping[str, Any]


@dataclass(frozen=True)
class QuicklookConfig:
    source: Path
    run: RunConfig
    installation: InstallationConfig
    processing: ProcessingConfig
    plot: PlotConfig
    ratio_plots: RatioPlotConfig
    optional: OptionalConfig

    def legacy_variables(self) -> dict[str, Any]:
        """Return validated values under existing notebook variable names."""
        dataset = self.run.dataset
        time = self.run.time
        processing = self.processing
        plot = self.plot
        installation = self.installation
        values = {
            "from_iFile": dataset.from_excel,
            "irow": dataset.excel_row if dataset.from_excel else None,
            "campaign_name": dataset.campaign_name,
            "selectFolder": dataset.normal_data_dir or None,
            "autoDark": dataset.auto_dark,
            "drk_manual": dataset.dark_data_dir or None,
            "oldSystem_flag": dataset.old_system,
            "setTimeSelection": time.enabled,
            "set_start_date": time.start,
            "set_end_date": time.end,
            "channel_list": list(self.run.channel_ids),
            "maxAltitude": self.run.maximum_altitude_m,
            "inputfile_path": installation.quicklook_settings_workbook,
            "system_settings": installation.system_settings_workbook,
            "system_settings_sheet": installation.system_settings_sheet,
            "raw_data_root": installation.raw_data_root,
            "quicklook_output_root": installation.quicklook_output_root,
            "vdr_processed_root": installation.vdr_processed_root,
            "vdr_calibration_workbook": installation.vdr_calibration_workbook,
            "dayHour": list(processing.excluded_decimal_hours),
            "preprocessFlag": processing.enabled,
            "get_raw_flag": processing.get_raw,
            "preproc_atm_bkg": (
                processing.atmospheric_background_correction
                if processing.enabled
                else False
            ),
            "rangeCorrectedTag": (
                processing.range_corrected if processing.enabled else False
            ),
            "convert_MHz_flag": processing.convert_to_mhz,
            "correctdT_flag": (
                processing.correct_acquisition_time if not processing.get_raw else False
            ),
            "dT": processing.acquisition_time_s,
            "range_bin_resolution_m": processing.range_bin_resolution_m,
            "normalizeTag": processing.normalize_signal,
            "normalize": processing.normalize_signal,
            "smoothVertical": processing.vertical_smoothing,
            "smoothMethod": processing.smoothing_method,
            "errors_flag": processing.calculate_errors,
            "fft_filter_flag": (
                processing.fft_filter if not processing.get_raw else False
            ),
            "debug_flag": processing.debug,
            "recheck_time_gaps": processing.fill_time_gaps,
            "exclude_daytime_multiday_inelastic": (
                processing.exclude_daytime_multiday_inelastic
            ),
            "daytime_folder_name": processing.daytime_folder_name,
            "compact_daytime_gap_columns": processing.compact_daytime_gap_columns,
            "custom_vrange": plot.custom_color_range,
            "custom_vmin": plot.color_min,
            "custom_vmax": plot.color_max if plot.custom_color_range else None,
            "search_vrange": list(plot.auto_scale_altitude_m),
            "custom_ymin": plot.altitude_min_m,
            "custom_ymax": plot.altitude_max_m,
            "cmap_style": plot.colormap,
            "logScale": plot.log_scale,
            "psave": plot.save,
            "scalebin": plot.scale_bin,
            "figSizeParams": list(plot.figure_size_in),
            "vmin_zero": plot.force_color_min_zero,
            "auto_scale_multiplier": plot.auto_scale_multiplier,
            "fallback_color_min": plot.fallback_color_min,
            "fallback_color_max": plot.fallback_color_max,
            "autoscale_profile_figure_size_in": list(
                plot.autoscale_profile_figure_size_in
            ),
            "autoscale_profile_log_y": plot.autoscale_profile_log_y,
            "x_tick_multiplier": plot.x_tick_multiplier,
            "ratio_plot_cfg": {
                "ratio_470_387_modes": list(
                    self.ratio_plots.ratio_470_387_modes
                ),
                "ratio_408_387_modes": list(
                    self.ratio_plots.ratio_408_387_modes
                ),
                "vmax_search_altitude_m": list(
                    self.ratio_plots.vmax_search_altitude_m
                ),
            },
            "fluorescence_cfg": self.optional.fluorescence,
            "fft_diagnostic_cfg": self.optional.fft_diagnostic,
            "vdr_cfg": self.optional.vdr,
            "qck_vdr": self.optional.vdr["enabled"],
        }
        return values

    def print_summary(self) -> None:
        """Print a concise, validated run summary."""
        dataset = self.run.dataset
        interval = (
            f"{self.run.time.start} -> {self.run.time.end}"
            if self.run.time.enabled
            else "all indexed files"
        )
        signal = "raw" if self.processing.get_raw else (
            "range-corrected" if self.processing.range_corrected else "processed"
        )
        optional = [
            name
            for name, enabled in (
                ("fluorescence", self.optional.fluorescence["enabled"]),
                ("FFT diagnostic", self.optional.fft_diagnostic["enabled"]),
                ("VDR", self.optional.vdr["enabled"]),
            )
            if enabled
        ]
        ratios = [
            f"{label} ({', '.join(modes)})"
            for label, modes in (
                ("470/387", self.ratio_plots.ratio_470_387_modes),
                ("408/387", self.ratio_plots.ratio_408_387_modes),
            )
            if modes
        ]
        daytime_filter = (
            f"armed (folder={self.processing.daytime_folder_name!r}, "
            f"gap_columns={self.processing.compact_daytime_gap_columns})"
            if self.processing.exclude_daytime_multiday_inelastic
            else "off"
        )
        print(
            "Validated run | "
            f"campaign={dataset.campaign_name!r} | "
            f"source={'Excel row ' + str(dataset.excel_row) if dataset.from_excel else 'TOML paths'} | "
            f"time={interval} | channels={list(self.run.channel_ids)} | "
            f"altitude=0-{self.run.maximum_altitude_m:g} m | signal={signal} | "
            f"multiday_daytime_filter={daytime_filter} | "
            f"ratios={', '.join(ratios) if ratios else 'none'} | "
            f"optional={', '.join(optional) if optional else 'none'}"
        )


ROOT_KEYS = {
    "run", "installation", "processing", "plot", "ratio_plots", "optional"
}
RUN_KEYS = {"dataset", "time", "channels", "altitude"}
DATASET_KEYS = {
    "from_excel", "excel_row", "campaign_name", "normal_data_dir",
    "auto_dark", "dark_data_dir", "old_system",
}
TIME_KEYS = {"enabled", "start", "end"}
CHANNEL_KEYS = {"ids"}
ALTITUDE_KEYS = {"maximum_m"}
INSTALLATION_KEYS = {
    "quicklook_settings_workbook", "system_settings_workbook", "system_settings_sheet", "vdr_processed_root",
    "vdr_calibration_workbook", "quicklook_output_root", "raw_data_root",
}
PROCESSING_KEYS = {
    "enabled", "get_raw",
    "atmospheric_background_correction", "range_corrected", "convert_to_mhz",
    "correct_acquisition_time", "acquisition_time_s", "range_bin_resolution_m",
    "normalize_signal",
    "vertical_smoothing", "smoothing_method", "calculate_errors", "fft_filter",
    "debug", "fill_time_gaps", "excluded_decimal_hours",
    "exclude_daytime_multiday_inelastic", "daytime_folder_name",
    "compact_daytime_gap_columns",
}
PLOT_KEYS = {
    "custom_color_range", "color_min", "color_max",
    "auto_scale_altitude_m", "altitude_min_m", "altitude_max_m", "colormap",
    "log_scale", "save", "scale_bin", "figure_size_in", "force_color_min_zero",
    "auto_scale_multiplier", "fallback_color_min", "fallback_color_max",
    "autoscale_profile_figure_size_in", "autoscale_profile_log_y",
    "x_tick_multiplier",
}
RATIO_MODE_KEYS = {"ratio_470_387_modes", "ratio_408_387_modes"}
RATIO_PLOT_KEYS = RATIO_MODE_KEYS | {"vmax_search_altitude_m"}
RATIO_MODES = {"photon_counting", "analog"}
RATIO_CHANNEL_PAIRS = {
    "ratio_470_387_modes": {
        "photon_counting": (16, 10),
        "analog": (15, 9),
    },
    "ratio_408_387_modes": {
        "photon_counting": (12, 10),
        "analog": (11, 9),
    },
}
OPTIONAL_KEYS = {"fluorescence", "fft_diagnostic", "vdr"}
FLUORESCENCE_KEYS = {
    "enabled", "channel_id", "start", "end",
    "altitude_window_bins", "altitude_min_periods", "time_window_samples",
    "time_min_periods", "weak_threshold", "strong_threshold",
    "support_altitude_bins", "support_altitude_min_count",
    "support_time_samples", "support_time_min_count",
    "plot_figure_size_in", "plot_time_tick_count", "weak_color", "strong_color",
}
FFT_KEYS = {
    "enabled", "plot_point_range", "forced_filters", "auto_detect_filters",
    "use_forced_filters", "apply_smoothing", "smoothing_window_bins",
    "smooth_full_profile", "filter_range_m",
    "plot_figure_size_in",
}
VDR_KEYS = {
    "enabled", "calibration_source", "calibration_sheet",
    "calibration_selection", "fallback_campaign_sheet", "data_drive",
    "use_range_corrected_input", "apply_ray_fit_coefficient", "channel_355_s",
    "channel_355_p", "channel_532_s", "channel_532_p",
    "smoothing_window_bins", "nd_filter_355", "nd_filter_532", "ts_355",
    "tp_355", "ndf_355", "ts_532", "tp_532", "ndf_532",
    "plot_altitude_max_m", "plot_color_min", "plot_355_fallback_max",
    "plot_532_fallback_max", "plot_invalid_max_threshold",
    "plot_search_altitude_m",
    "plot_figure_size_in", "plot_colormap", "save_plots",
    "scc_primary_355_file", "scc_primary_532_file", "scc_new_355_file",
    "scc_new_532_file", "scc_reference_355_file", "scc_reference_532_file",
    "diagnostic_figure_size_in", "diagnostic_altitude_max_m",
    "diagnostic_signal_min",
    "plot_time_tick_count",
}


def load_config(path: str | Path) -> QuicklookConfig:
    """Load and strictly validate a quicklook TOML configuration."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        _fail("configuration_file", str(source), "required TOML file does not exist")
    try:
        with source.open("rb") as stream:
            raw = tomllib.load(stream)
    except tomllib.TOMLDecodeError as error:
        _fail("configuration_file", str(source), f"invalid TOML: {error}")

    root = _table(raw, "config", ROOT_KEYS)
    run_raw = _table(root["run"], "run", RUN_KEYS)
    dataset_raw = _table(run_raw["dataset"], "run.dataset", DATASET_KEYS)
    time_raw = _table(run_raw["time"], "run.time", TIME_KEYS)
    channels_raw = _table(run_raw["channels"], "run.channels", CHANNEL_KEYS)
    altitude_raw = _table(run_raw["altitude"], "run.altitude", ALTITUDE_KEYS)
    installation_raw = _table(
        root["installation"], "installation", INSTALLATION_KEYS
    )
    processing_raw = _table(root["processing"], "processing", PROCESSING_KEYS)
    plot_raw = _table(root["plot"], "plot", PLOT_KEYS)
    ratio_plot_raw = _table(
        root["ratio_plots"], "ratio_plots", RATIO_PLOT_KEYS
    )
    optional_raw = _table(root["optional"], "optional", OPTIONAL_KEYS)
    fluorescence_raw = _table(
        optional_raw["fluorescence"],
        "optional.fluorescence",
        FLUORESCENCE_KEYS,
    )
    fft_raw = _table(
        optional_raw["fft_diagnostic"], "optional.fft_diagnostic", FFT_KEYS
    )
    vdr_raw = _table(optional_raw["vdr"], "optional.vdr", VDR_KEYS)

    dataset = DatasetConfig(
        from_excel=_value(dataset_raw, "run.dataset.from_excel", bool),
        excel_row=_value(dataset_raw, "run.dataset.excel_row", int),
        campaign_name=_value(dataset_raw, "run.dataset.campaign_name", str),
        normal_data_dir=_value(dataset_raw, "run.dataset.normal_data_dir", str),
        auto_dark=_value(dataset_raw, "run.dataset.auto_dark", bool),
        dark_data_dir=_value(dataset_raw, "run.dataset.dark_data_dir", str),
        old_system=_value(dataset_raw, "run.dataset.old_system", bool),
    )
    if dataset.excel_row < 0:
        _fail("run.dataset.excel_row", dataset.excel_row, "must be >= 0")
    if not dataset.campaign_name.strip():
        _fail("run.dataset.campaign_name", dataset.campaign_name, "must not be empty")

    start_text = _value(time_raw, "run.time.start", str)
    end_text = _value(time_raw, "run.time.end", str)
    start_datetime = _timestamp(start_text, "run.time.start")
    end_datetime = _timestamp(end_text, "run.time.end")
    if start_datetime > end_datetime:
        _fail(
            "run.time",
            {"start": start_text, "end": end_text},
            "start must be earlier than or equal to end",
        )
    time = TimeConfig(
        enabled=_value(time_raw, "run.time.enabled", bool),
        start=start_text,
        end=end_text,
        start_datetime=start_datetime,
        end_datetime=end_datetime,
    )

    channel_ids = _list(channels_raw, "run.channels.ids", int)
    if not channel_ids:
        _fail("run.channels.ids", channel_ids, "must contain at least one channel")
    if any(channel < 0 for channel in channel_ids):
        _fail("run.channels.ids", channel_ids, "channel IDs must be non-negative")
    if len(set(channel_ids)) != len(channel_ids):
        _fail("run.channels.ids", channel_ids, "channel IDs must be unique")
    maximum_altitude = _value(
        altitude_raw, "run.altitude.maximum_m", float
    )
    if maximum_altitude <= 0:
        _fail("run.altitude.maximum_m", maximum_altitude, "must be > 0 metres")

    installation_values = {
        key: _value(installation_raw, f"installation.{key}", str)
        for key in INSTALLATION_KEYS
    }
    installation = InstallationConfig(**installation_values)

    if not installation.system_settings_sheet.strip():
        _fail(
            "installation.system_settings_sheet",
            installation.system_settings_sheet,
            "must not be empty",
        )

    # Validate paths only when the corresponding workflow actively requires them.
    _path(
        installation.system_settings_workbook,
        "installation.system_settings_workbook",
        required=True,
        kind="file",
    )
    try:
        import pandas as pd

        system_table = pd.read_excel(
            installation.system_settings_workbook,
            sheet_name=installation.system_settings_sheet,
        )
    except Exception as error:
        _fail(
            "installation.system_settings_sheet",
            installation.system_settings_sheet,
            "could not read the selected sheet from "
            f"{installation.system_settings_workbook!r}: {error}",
        )
    for column in ("first_bin", "channel_str"):
        if column not in system_table.columns:
            _fail(
                f"installation.system_settings_sheet.{column}",
                list(system_table.columns),
                "selected sheet is missing the required column",
            )
    missing_channel_rows = [
        channel_id
        for channel_id in channel_ids
        if channel_id >= len(system_table)
        or pd.isna(system_table.iloc[channel_id]["first_bin"])
        or pd.isna(system_table.iloc[channel_id]["channel_str"])
    ]
    if missing_channel_rows:
        _fail(
            "installation.system_settings_sheet",
            installation.system_settings_sheet,
            "selected sheet has no complete first_bin/channel_str row for "
            f"channel IDs {missing_channel_rows!r}",
        )
    _path(
        installation.quicklook_settings_workbook,
        "installation.quicklook_settings_workbook",
        required=dataset.from_excel,
        kind="file",
    )
    _path(
        installation.raw_data_root,
        "installation.raw_data_root",
        required=dataset.from_excel,
        kind="directory",
    )
    _path(
        dataset.normal_data_dir,
        "run.dataset.normal_data_dir",
        required=not dataset.from_excel,
        kind="directory",
    )
    _path(
        dataset.dark_data_dir,
        "run.dataset.dark_data_dir",
        required=not dataset.from_excel and not dataset.auto_dark,
        kind="directory",
    )
    if dataset.from_excel:
        try:
            import pandas as pd

            campaign_table = pd.read_excel(
                installation.quicklook_settings_workbook,
                sheet_name=0,
            )
        except Exception as error:
            _fail(
                "installation.quicklook_settings_workbook",
                installation.quicklook_settings_workbook,
                f"could not read first worksheet: {error}",
            )
        if dataset.excel_row >= len(campaign_table):
            _fail(
                "run.dataset.excel_row",
                dataset.excel_row,
                f"row does not exist; available rows are 0..{len(campaign_table) - 1}",
            )
        for column in ("campaign_name", "drk_path"):
            if column not in campaign_table.columns:
                _fail(
                    f"installation.quicklook_settings_workbook.{column}",
                    list(campaign_table.columns),
                    "missing required column",
                )
        selected_row = campaign_table.iloc[dataset.excel_row]
        selected_campaign = selected_row["campaign_name"]
        if pd.isna(selected_campaign) or not str(selected_campaign).strip():
            _fail(
                f"run.dataset.excel_row[{dataset.excel_row}].campaign_name",
                selected_campaign,
                "must not be empty",
            )
        selected_dark = selected_row["drk_path"]
        selected_dark_text = "" if pd.isna(selected_dark) else str(selected_dark)
        if not dataset.auto_dark:
            _path(
                selected_dark_text,
                f"run.dataset.excel_row[{dataset.excel_row}].drk_path",
                required=True,
                kind="directory",
            )
        dataset = replace(
            dataset,
            campaign_name=str(selected_campaign).strip(),
            dark_data_dir=selected_dark_text,
        )

    bool_processing = PROCESSING_KEYS - {
        "acquisition_time_s", "range_bin_resolution_m", "smoothing_method",
        "excluded_decimal_hours", "daytime_folder_name",
        "compact_daytime_gap_columns",
    }
    processing_values = {
        key: _value(processing_raw, f"processing.{key}", bool)
        for key in bool_processing
    }
    processing_values["acquisition_time_s"] = _value(
        processing_raw, "processing.acquisition_time_s", float
    )
    processing_values["range_bin_resolution_m"] = _value(
        processing_raw, "processing.range_bin_resolution_m", float
    )
    processing_values["smoothing_method"] = _value(
        processing_raw, "processing.smoothing_method", str
    )
    processing_values["daytime_folder_name"] = _value(
        processing_raw, "processing.daytime_folder_name", str
    )
    processing_values["compact_daytime_gap_columns"] = _value(
        processing_raw, "processing.compact_daytime_gap_columns", int
    )
    processing_values["excluded_decimal_hours"] = _list(
        processing_raw, "processing.excluded_decimal_hours", float, length=2
    )
    _ordered(
        processing_values["excluded_decimal_hours"],
        "processing.excluded_decimal_hours",
        minimum=0,
    )
    if processing_values["excluded_decimal_hours"][1] > 24:
        _fail(
            "processing.excluded_decimal_hours",
            processing_values["excluded_decimal_hours"],
            "decimal hours must be <= 24",
        )
    if processing_values["acquisition_time_s"] <= 0:
        _fail(
            "processing.acquisition_time_s",
            processing_values["acquisition_time_s"],
            "must be > 0 seconds",
        )
    if processing_values["range_bin_resolution_m"] <= 0:
        _fail(
            "processing.range_bin_resolution_m",
            processing_values["range_bin_resolution_m"],
            "must be > 0 metres",
        )
    daytime_folder_name = processing_values["daytime_folder_name"]
    if (
        not daytime_folder_name
        or daytime_folder_name in {".", ".."}
        or "/" in daytime_folder_name
        or "\\" in daytime_folder_name
    ):
        _fail(
            "processing.daytime_folder_name",
            daytime_folder_name,
            "must be one non-empty directory name without path separators",
        )
    compact_columns = processing_values["compact_daytime_gap_columns"]
    if not 1 <= compact_columns <= 20:
        _fail(
            "processing.compact_daytime_gap_columns",
            compact_columns,
            "must be between 1 and 20 columns",
        )
    if (
        processing_values["exclude_daytime_multiday_inelastic"]
        and not processing_values["fill_time_gaps"]
    ):
        _fail(
            "processing.exclude_daytime_multiday_inelastic",
            True,
            "requires processing.fill_time_gaps=true so excluded daytime "
            "periods receive compact NaN separators",
        )
    if processing_values["smoothing_method"] not in {"savgol", "dMASA"}:
        _fail(
            "processing.smoothing_method",
            processing_values["smoothing_method"],
            'valid values are "savgol" and "dMASA"',
        )
    if processing_values["get_raw"]:
        conflicts = [
            key
            for key in (
                "enabled", "atmospheric_background_correction",
                "range_corrected", "correct_acquisition_time", "normalize_signal",
                "vertical_smoothing", "calculate_errors", "fft_filter",
            )
            if processing_values[key]
        ]
        if conflicts:
            _fail(
                "processing.get_raw",
                True,
                f"incompatible with enabled options {conflicts}; disable them for raw mode",
            )
    processing = ProcessingConfig(processing_values)

    plot_values = {
        "custom_color_range": _value(
            plot_raw, "plot.custom_color_range", bool
        ),
        "color_min": _value(plot_raw, "plot.color_min", float),
        "color_max": _value(plot_raw, "plot.color_max", float),
        "auto_scale_altitude_m": _list(
            plot_raw, "plot.auto_scale_altitude_m", float, length=2
        ),
        "altitude_min_m": _value(plot_raw, "plot.altitude_min_m", float),
        "altitude_max_m": _value(plot_raw, "plot.altitude_max_m", float),
        "colormap": _value(plot_raw, "plot.colormap", str),
        "log_scale": _value(plot_raw, "plot.log_scale", bool),
        "save": _value(plot_raw, "plot.save", bool),
        "scale_bin": _value(plot_raw, "plot.scale_bin", int),
        "figure_size_in": _list(
            plot_raw, "plot.figure_size_in", float, length=2
        ),
        "force_color_min_zero": _value(
            plot_raw, "plot.force_color_min_zero", bool
        ),
        "auto_scale_multiplier": _value(
            plot_raw, "plot.auto_scale_multiplier", float
        ),
        "fallback_color_min": _value(
            plot_raw, "plot.fallback_color_min", float
        ),
        "fallback_color_max": _value(
            plot_raw, "plot.fallback_color_max", float
        ),
        "autoscale_profile_figure_size_in": _list(
            plot_raw, "plot.autoscale_profile_figure_size_in", float, length=2
        ),
        "autoscale_profile_log_y": _value(
            plot_raw, "plot.autoscale_profile_log_y", bool
        ),
        "x_tick_multiplier": _value(plot_raw, "plot.x_tick_multiplier", int),
    }
    try:
        from matplotlib import colormaps
    except Exception as error:
        _fail(
            "plot.colormap",
            plot_values["colormap"],
            f"could not load Matplotlib colormaps: {error}",
        )
    if plot_values["colormap"] not in colormaps:
        _fail(
            "plot.colormap",
            plot_values["colormap"],
            "unknown Matplotlib colormap",
        )
    _ordered(
        plot_values["auto_scale_altitude_m"],
        "plot.auto_scale_altitude_m",
        minimum=0,
    )
    if plot_values["auto_scale_altitude_m"][1] > maximum_altitude:
        _fail(
            "plot.auto_scale_altitude_m[1]",
            plot_values["auto_scale_altitude_m"][1],
            f"must not exceed run.altitude.maximum_m={maximum_altitude!r}",
        )
    if plot_values["color_min"] >= plot_values["color_max"]:
        _fail(
            "plot.color_min",
            plot_values["color_min"],
            f"must be less than plot.color_max={plot_values['color_max']!r}",
        )
    if (
        plot_values["altitude_min_m"] < 0
        or plot_values["altitude_min_m"] >= plot_values["altitude_max_m"]
    ):
        _fail(
            "plot.altitude_min_m",
            plot_values["altitude_min_m"],
            f"must be >= 0 and less than plot.altitude_max_m={plot_values['altitude_max_m']!r}",
        )
    if plot_values["altitude_max_m"] > maximum_altitude:
        _fail(
            "plot.altitude_max_m",
            plot_values["altitude_max_m"],
            f"must not exceed run.altitude.maximum_m={maximum_altitude!r}",
        )
    if plot_values["altitude_max_m"] < maximum_altitude:
        warnings.warn(
            "plot.altitude_max_m="
            f"{plot_values['altitude_max_m']!r} truncates processed altitude "
            f"run.altitude.maximum_m={maximum_altitude!r}",
            stacklevel=2,
        )
    if plot_values["scale_bin"] <= 0:
        _fail("plot.scale_bin", plot_values["scale_bin"], "must be > 0")
    if plot_values["auto_scale_multiplier"] <= 0:
        _fail(
            "plot.auto_scale_multiplier",
            plot_values["auto_scale_multiplier"],
            "must be > 0",
        )
    if plot_values["fallback_color_min"] >= plot_values["fallback_color_max"]:
        _fail(
            "plot.fallback_color_min",
            plot_values["fallback_color_min"],
            f"must be less than fallback_color_max={plot_values['fallback_color_max']!r}",
        )
    if plot_values["x_tick_multiplier"] <= 0:
        _fail(
            "plot.x_tick_multiplier",
            plot_values["x_tick_multiplier"],
            "must be > 0",
        )
    if any(size <= 0 for size in plot_values["figure_size_in"]):
        _fail(
            "plot.figure_size_in",
            plot_values["figure_size_in"],
            "both dimensions must be > 0 inches",
        )
    if any(size <= 0 for size in plot_values["autoscale_profile_figure_size_in"]):
        _fail(
            "plot.autoscale_profile_figure_size_in",
            plot_values["autoscale_profile_figure_size_in"],
            "both dimensions must be > 0 inches",
        )
    plot = PlotConfig(plot_values)
    ratio_plots = _validate_ratio_plots(
        ratio_plot_raw, channel_ids, maximum_altitude
    )

    fluorescence = _validate_fluorescence(fluorescence_raw)
    fft_diagnostic = _validate_fft(fft_raw)
    vdr = _validate_vdr(vdr_raw, installation)
    if fluorescence["enabled"] and fluorescence["channel_id"] not in channel_ids:
        _fail(
            "optional.fluorescence.channel_id",
            fluorescence["channel_id"],
            f"must also appear in run.channels.ids={channel_ids!r}",
        )
    optional = OptionalConfig(fluorescence, fft_diagnostic, vdr)

    return QuicklookConfig(
        source=source,
        run=RunConfig(dataset, time, tuple(channel_ids), maximum_altitude),
        installation=installation,
        processing=processing,
        plot=plot,
        ratio_plots=ratio_plots,
        optional=optional,
    )


def _validate_ratio_plots(
    data: Mapping[str, Any],
    channel_ids: list[int],
    maximum_altitude: float,
) -> RatioPlotConfig:
    """Validate ratio modes and their required selected channel IDs."""
    values: dict[str, Any] = {}
    selected = set(channel_ids)
    for key in sorted(RATIO_MODE_KEYS):
        modes = _list(data, f"ratio_plots.{key}", str)
        if len(modes) != len(set(modes)):
            _fail(f"ratio_plots.{key}", modes, "modes must be unique")
        for index, mode in enumerate(modes):
            if mode not in RATIO_MODES:
                _fail(
                    f"ratio_plots.{key}[{index}]",
                    mode,
                    f"valid values are {sorted(RATIO_MODES)!r}",
                )
            required = RATIO_CHANNEL_PAIRS[key][mode]
            missing = sorted(set(required) - selected)
            if missing:
                _fail(
                    f"ratio_plots.{key}",
                    modes,
                    f"mode {mode!r} requires channel IDs {list(required)!r}; "
                    f"missing from run.channels.ids: {missing!r}",
                )
        values[key] = tuple(modes)
    search_altitude = _list(
        data,
        "ratio_plots.vmax_search_altitude_m",
        float,
        length=2,
    )
    _ordered(
        search_altitude,
        "ratio_plots.vmax_search_altitude_m",
        minimum=0,
    )
    ratios_enabled = any(values[key] for key in RATIO_MODE_KEYS)
    if ratios_enabled and search_altitude[1] > maximum_altitude:
        _fail(
            "ratio_plots.vmax_search_altitude_m[1]",
            search_altitude[1],
            f"must not exceed run.altitude.maximum_m={maximum_altitude!r}",
        )
    values["vmax_search_altitude_m"] = tuple(search_altitude)
    return RatioPlotConfig(**values)


def _validate_fluorescence(data: Mapping[str, Any]) -> dict[str, Any]:
    values = {
        "enabled": _value(data, "optional.fluorescence.enabled", bool),
        "channel_id": _value(data, "optional.fluorescence.channel_id", int),
        "start": _value(data, "optional.fluorescence.start", str),
        "end": _value(data, "optional.fluorescence.end", str),
    }
    start = _timestamp(values["start"], "optional.fluorescence.start")
    end = _timestamp(values["end"], "optional.fluorescence.end")
    if start > end:
        _fail("optional.fluorescence", values, "start must not be after end")
    int_keys = {
        "channel_id", "altitude_window_bins",
        "altitude_min_periods", "time_window_samples", "time_min_periods",
        "support_altitude_bins", "support_altitude_min_count",
        "support_time_samples", "support_time_min_count", "plot_time_tick_count",
    }
    for key in int_keys:
        values[key] = _value(data, f"optional.fluorescence.{key}", int)
        if values[key] < 0:
            _fail(f"optional.fluorescence.{key}", values[key], "must be >= 0")
    for key in ("weak_threshold", "strong_threshold"):
        values[key] = _value(data, f"optional.fluorescence.{key}", float)
    values["plot_figure_size_in"] = _list(
        data, "optional.fluorescence.plot_figure_size_in", float, length=2
    )
    values["weak_color"] = _value(
        data, "optional.fluorescence.weak_color", str
    )
    values["strong_color"] = _value(
        data, "optional.fluorescence.strong_color", str
    )
    if values["weak_threshold"] >= values["strong_threshold"]:
        _fail(
            "optional.fluorescence.weak_threshold",
            values["weak_threshold"],
            f"must be less than strong_threshold={values['strong_threshold']!r}",
        )
    for key in (
        "altitude_window_bins", "altitude_min_periods", "time_window_samples",
        "time_min_periods", "support_altitude_bins",
        "support_altitude_min_count", "support_time_samples",
        "support_time_min_count",
    ):
        if values[key] <= 0:
            _fail(f"optional.fluorescence.{key}", values[key], "must be > 0")
    if any(size <= 0 for size in values["plot_figure_size_in"]):
        _fail(
            "optional.fluorescence.plot_figure_size_in",
            values["plot_figure_size_in"],
            "both dimensions must be > 0 inches",
        )
    return values


def _validate_fft(data: Mapping[str, Any]) -> dict[str, Any]:
    values = {
        key: _value(data, f"optional.fft_diagnostic.{key}", bool)
        for key in {
            "enabled", "auto_detect_filters", "use_forced_filters",
            "apply_smoothing", "smooth_full_profile",
        }
    }
    values["plot_point_range"] = _list(
        data, "optional.fft_diagnostic.plot_point_range", int, length=2
    )
    values["filter_range_m"] = _list(
        data, "optional.fft_diagnostic.filter_range_m", float, length=2
    )
    values["plot_figure_size_in"] = _list(
        data, "optional.fft_diagnostic.plot_figure_size_in", float, length=2
    )
    _ordered(values["plot_point_range"], "optional.fft_diagnostic.plot_point_range", minimum=0)
    _ordered(values["filter_range_m"], "optional.fft_diagnostic.filter_range_m", minimum=0)
    values["smoothing_window_bins"] = _value(
        data, "optional.fft_diagnostic.smoothing_window_bins", int
    )
    if values["smoothing_window_bins"] <= 0:
        _fail(
            "optional.fft_diagnostic.smoothing_window_bins",
            values["smoothing_window_bins"],
            "must be > 0",
        )
    if any(size <= 0 for size in values["plot_figure_size_in"]):
        _fail(
            "optional.fft_diagnostic.plot_figure_size_in",
            values["plot_figure_size_in"],
            "both dimensions must be > 0 inches",
        )
    filters = data["forced_filters"]
    if not isinstance(filters, list):
        _fail("optional.fft_diagnostic.forced_filters", filters, "expected an array")
    validated_filters = []
    for index, item in enumerate(filters):
        if not isinstance(item, list) or len(item) != 3:
            _fail(
                f"optional.fft_diagnostic.forced_filters[{index}]",
                item,
                "expected [frequency, relative_width, order]",
            )
        if type(item[0]) not in (int, float) or type(item[1]) not in (int, float) or type(item[2]) is not int:
            _fail(
                f"optional.fft_diagnostic.forced_filters[{index}]",
                item,
                "expected [number, number, integer]",
            )
        validated_filters.append([float(item[0]), float(item[1]), item[2]])
    values["forced_filters"] = validated_filters
    if values["enabled"] and values["use_forced_filters"] and not validated_filters:
        _fail(
            "optional.fft_diagnostic.forced_filters",
            validated_filters,
            "must not be empty when forced filters are enabled",
        )
    return values


def _validate_vdr(
    data: Mapping[str, Any], installation: InstallationConfig
) -> dict[str, Any]:
    bool_keys = {
        "enabled", "use_range_corrected_input",
        "apply_ray_fit_coefficient", "save_plots",
    }
    str_keys = {
        "calibration_source", "calibration_sheet", "fallback_campaign_sheet",
        "data_drive", "plot_colormap",
        "scc_primary_355_file", "scc_primary_532_file", "scc_new_355_file",
        "scc_new_532_file", "scc_reference_355_file",
        "scc_reference_532_file",
    }
    int_keys = {
        "channel_355_s", "channel_355_p", "channel_532_s", "channel_532_p",
        "smoothing_window_bins", "plot_time_tick_count",
    }
    float_keys = VDR_KEYS - bool_keys - str_keys - int_keys - {
        "calibration_selection", "plot_search_altitude_m", "plot_figure_size_in",
        "diagnostic_figure_size_in",
    }
    values = {
        key: _value(data, f"optional.vdr.{key}", bool) for key in bool_keys
    }
    values.update(
        {key: _value(data, f"optional.vdr.{key}", str) for key in str_keys}
    )
    values.update(
        {key: _value(data, f"optional.vdr.{key}", int) for key in int_keys}
    )
    values.update(
        {key: _value(data, f"optional.vdr.{key}", float) for key in float_keys}
    )
    selection = data["calibration_selection"]
    if not (type(selection) is int or selection == "mean"):
        _fail(
            "optional.vdr.calibration_selection",
            selection,
            'expected a non-negative integer or "mean"',
        )
    if type(selection) is int and selection < 0:
        _fail("optional.vdr.calibration_selection", selection, "must be >= 0")
    values["calibration_selection"] = selection
    values["plot_search_altitude_m"] = _list(
        data, "optional.vdr.plot_search_altitude_m", float, length=2
    )
    values["plot_figure_size_in"] = _list(
        data, "optional.vdr.plot_figure_size_in", float, length=2
    )
    values["diagnostic_figure_size_in"] = _list(
        data, "optional.vdr.diagnostic_figure_size_in", float, length=2
    )
    _ordered(
        values["plot_search_altitude_m"],
        "optional.vdr.plot_search_altitude_m",
        minimum=0,
    )
    if values["calibration_source"] not in {"emerald", "scc"}:
        _fail(
            "optional.vdr.calibration_source",
            values["calibration_source"],
            'valid values are "emerald" and "scc"',
        )
    try:
        from matplotlib import colormaps
    except Exception as error:
        _fail(
            "optional.vdr.plot_colormap",
            values["plot_colormap"],
            f"could not load Matplotlib colormaps: {error}",
        )
    if values["plot_colormap"] not in colormaps:
        _fail(
            "optional.vdr.plot_colormap",
            values["plot_colormap"],
            "unknown Matplotlib colormap",
        )
    if any(values[key] < 0 for key in int_keys):
        _fail("optional.vdr channel/window values", values, "must be non-negative")
    for key in ("smoothing_window_bins", "plot_time_tick_count"):
        if values[key] <= 0:
            _fail(f"optional.vdr.{key}", values[key], "must be > 0")
    for key in (
        "nd_filter_355", "nd_filter_532", "ndf_355", "ndf_532",
        "plot_altitude_max_m", "plot_color_min", "plot_355_fallback_max",
        "plot_532_fallback_max", "diagnostic_altitude_max_m",
        "diagnostic_signal_min", "plot_invalid_max_threshold",
    ):
        if values[key] <= 0:
            _fail(f"optional.vdr.{key}", values[key], "must be > 0")
    for key in ("ts_355", "tp_355", "ts_532", "tp_532"):
        if not 0 <= values[key] <= 1:
            _fail(f"optional.vdr.{key}", values[key], "must be between 0 and 1")
    if any(size <= 0 for size in values["plot_figure_size_in"]):
        _fail(
            "optional.vdr.plot_figure_size_in",
            values["plot_figure_size_in"],
            "both dimensions must be > 0 inches",
        )
    if any(size <= 0 for size in values["diagnostic_figure_size_in"]):
        _fail(
            "optional.vdr.diagnostic_figure_size_in",
            values["diagnostic_figure_size_in"],
            "both dimensions must be > 0 inches",
        )
    if values["enabled"] and values["calibration_source"] == "emerald":
        _path(
            installation.vdr_calibration_workbook,
            "installation.vdr_calibration_workbook",
            required=True,
            kind="file",
        )
    if values["enabled"] and values["calibration_source"] == "scc":
        for key in (
            "scc_primary_355_file", "scc_primary_532_file", "scc_new_355_file",
            "scc_new_532_file", "scc_reference_355_file",
            "scc_reference_532_file",
        ):
            _path(
                values[key],
                f"optional.vdr.{key}",
                required=True,
                kind="file",
            )
    return values
