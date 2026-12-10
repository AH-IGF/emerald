"""Local Streamlit interface for validated EMORAL quicklook runs."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import streamlit as st
from matplotlib import colormaps

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from quicklook_config import ConfigurationError, QuicklookConfig
from quicklook_runtime import (
    create_runtime_config,
    execute_quicklook,
    load_template_data,
    new_run_directory,
)
from verify_quicklook_environment import check_environment


CHANNEL_FALLBACK = {
    0: "0355_s_an",
    1: "0355_s_ph",
    2: "0355_p_an",
    3: "0355_p_ph",
    4: "1064_s_an",
    5: "0532_p_an",
    6: "0532_p_ph",
    7: "0532_s_an",
    8: "0532_s_ph",
    9: "0387_o_an",
    10: "0387_o_ph",
    11: "0408_o_an",
    12: "0408_o_ph",
    13: "0607_o_an",
    14: "0607_o_ph",
    15: "0470_o_an",
    16: "0470_o_ph",
}
RATIO_MODE_LABELS = {
    "photon_counting": "Photon counting",
    "analog": "Analog",
}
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


def _workbook_sheets(system_workbook: str) -> list[str]:
    """Return worksheet names from a local system-settings workbook."""
    path = Path(system_workbook)
    if not path.is_file():
        return []
    try:
        return list(pd.ExcelFile(path).sheet_names)
    except Exception:
        return []


def _channel_labels(system_workbook: str, sheet_name: str) -> dict[int, str]:
    """Read human-readable channel names, falling back to documented defaults."""
    path = Path(system_workbook)
    if not path.is_file():
        return CHANNEL_FALLBACK
    try:
        frame = pd.read_excel(path, sheet_name=sheet_name)
        if "channel_str" not in frame:
            return CHANNEL_FALLBACK
        labels = {
            int(index): str(value)
            for index, value in frame["channel_str"].items()
            if pd.notna(value)
        }
        return labels or CHANNEL_FALLBACK
    except Exception:
        return CHANNEL_FALLBACK


def _parse_timestamp(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")


def _format_timestamp(date_value, time_value) -> str:
    return datetime.combine(date_value, time_value).strftime("%Y-%m-%d %H:%M:%S")


def _campaign_name_from_raw_directory(raw_directory: str) -> str:
    """Return the final directory component as the default campaign name.

    Parameters
    ----------
    raw_directory : str
        Local or mapped directory containing the selected campaign's raw data.

    Returns
    -------
    str
        Directory name without trailing separators, or an empty string when no
        directory has been entered.
    """
    cleaned = raw_directory.strip().rstrip("/\\")
    return Path(cleaned).name if cleaned else ""


def _required_ratio_channels(data: dict[str, Any]) -> list[int]:
    """Return sorted channel IDs implied by the selected ratio modes."""
    return sorted(
        {
            channel
            for key in ("ratio_470_387_modes", "ratio_408_387_modes")
            for mode in data["ratio_plots"][key]
            for channel in RATIO_CHANNEL_PAIRS[key][mode]
        }
    )


def _main_workflow_data(data: dict[str, Any]) -> dict[str, Any]:
    """Return a runtime copy with ratio plotting disabled."""
    prepared = deepcopy(data)
    prepared["ratio_plots"]["ratio_470_387_modes"] = []
    prepared["ratio_plots"]["ratio_408_387_modes"] = []
    return prepared


def _ratio_workflow_data(data: dict[str, Any]) -> dict[str, Any]:
    """Return a runtime copy containing only ratio-required channels."""
    prepared = deepcopy(data)
    prepared["run"]["channels"]["ids"] = _required_ratio_channels(prepared)
    return prepared


def _validation_workflow_data(data: dict[str, Any]) -> dict[str, Any]:
    """Return a copy that validates main and selected ratio dependencies."""
    prepared = deepcopy(data)
    prepared["run"]["channels"]["ids"] = sorted(
        set(prepared["run"]["channels"]["ids"])
        | set(_required_ratio_channels(prepared))
    )
    return prepared


def _apply_ui_values(template: dict[str, Any]) -> dict[str, Any]:
    """Render controls and return a complete runtime-schema dictionary."""
    data = deepcopy(template)
    dataset = data["run"]["dataset"]
    time_cfg = data["run"]["time"]
    installation = data["installation"]
    processing = data["processing"]
    plot = data["plot"]
    ratio_plots = data["ratio_plots"]

    # These compatibility presets remain in the shared TOML schema, but are not
    # part of the current Streamlit workflow.
    processing["normalize_signal"] = False
    processing["calculate_errors"] = False
    for optional_workflow in data["optional"].values():
        optional_workflow["enabled"] = False

    with st.sidebar:
        st.header("Run configuration")
        with st.container(border=True):
            st.markdown("**Dataset**")
            input_mode = st.radio(
                "Dataset selection",
                ("Local/mapped directory", "Excel campaign row"),
                index=1 if dataset["from_excel"] else 0,
                help=(
                    "Raw files remain local. This app never uploads them "
                    "through the browser."
                ),
            )
            dataset["from_excel"] = input_mode == "Excel campaign row"
            dataset["normal_data_dir"] = st.text_input(
                "Raw data directory",
                value=dataset["normal_data_dir"],
                disabled=dataset["from_excel"],
                help="Local or mapped directory. No browser upload is used.",
            )
            if dataset["from_excel"]:
                st.caption("Campaign name is read from the selected Excel row.")
            else:
                generated_campaign = _campaign_name_from_raw_directory(
                    dataset["normal_data_dir"]
                )
                customize_campaign = st.checkbox(
                    "Customize campaign name",
                    value=False,
                    help=(
                        "By default, the final raw-data folder name is used for "
                        "metadata and the output directory."
                    ),
                )
                if customize_campaign:
                    dataset["campaign_name"] = st.text_input(
                        "Campaign name",
                        value=generated_campaign or dataset["campaign_name"],
                    )
                else:
                    dataset["campaign_name"] = generated_campaign
                    st.caption(
                        "Generated campaign: "
                        f"**{generated_campaign or '(select a directory)'}**"
                    )
            dataset["auto_dark"] = st.checkbox(
                "Automatically discover dark data",
                value=dataset["auto_dark"],
            )

    with st.sidebar.expander("Installation paths and output", expanded=False):
        path_columns = st.columns(2)
        installation["system_settings_workbook"] = path_columns[0].text_input(
            "System settings workbook",
            value=installation["system_settings_workbook"],
        )
        workbook_sheets = _workbook_sheets(
            installation["system_settings_workbook"]
        )
        configured_sheet = installation["system_settings_sheet"]
        sheet_options = workbook_sheets or [configured_sheet]
        if configured_sheet not in sheet_options:
            sheet_options = [configured_sheet, *sheet_options]
        installation["system_settings_sheet"] = path_columns[0].selectbox(
            "System settings sheet",
            options=sheet_options,
            index=sheet_options.index(configured_sheet),
            help="Sheet containing first_bin and channel_str for each channel ID.",
        )
        installation["quicklook_settings_workbook"] = path_columns[1].text_input(
            "Campaign-table workbook",
            value=installation["quicklook_settings_workbook"],
            disabled=not dataset["from_excel"],
        )
        installation["raw_data_root"] = path_columns[0].text_input(
            "Raw-data campaign root",
            value=installation["raw_data_root"],
            disabled=not dataset["from_excel"],
        )
        dataset["dark_data_dir"] = path_columns[1].text_input(
            "Manual dark-data directory",
            value=dataset["dark_data_dir"],
            disabled=dataset["auto_dark"] or dataset["from_excel"],
        )
        installation["quicklook_output_root"] = st.text_input(
            "Quicklook output root",
            value=installation["quicklook_output_root"],
            help="The campaign name is appended to this local or mapped path.",
        )

    with st.sidebar:
        with st.container(border=True):
            st.markdown("**Time and channels**")
            if dataset["from_excel"]:
                dataset["excel_row"] = int(
                    st.number_input(
                        "Excel row (zero based)",
                        min_value=0,
                        value=int(dataset["excel_row"]),
                        step=1,
                    )
                )
            time_cfg["enabled"] = st.checkbox(
                "Restrict measurement interval",
                value=time_cfg["enabled"],
            )
            start_default = _parse_timestamp(time_cfg["start"])
            end_default = _parse_timestamp(time_cfg["end"])
            start_columns = st.columns(2)
            start_date = start_columns[0].date_input(
                "Start date",
                value=start_default.date(),
                disabled=not time_cfg["enabled"],
            )
            start_time = start_columns[1].time_input(
                "Start time",
                value=start_default.time(),
                disabled=not time_cfg["enabled"],
            )
            end_columns = st.columns(2)
            end_date = end_columns[0].date_input(
                "End date",
                value=end_default.date(),
                disabled=not time_cfg["enabled"],
            )
            end_time = end_columns[1].time_input(
                "End time",
                value=end_default.time(),
                disabled=not time_cfg["enabled"],
            )
            time_cfg["start"] = _format_timestamp(start_date, start_time)
            time_cfg["end"] = _format_timestamp(end_date, end_time)

            channel_labels = _channel_labels(
                installation["system_settings_workbook"],
                installation["system_settings_sheet"],
            )
            available_channels = sorted(channel_labels)
            default_channels = [
                channel
                for channel in data["run"]["channels"]["ids"]
                if channel in channel_labels
            ]
            data["run"]["channels"]["ids"] = st.multiselect(
                "Channels",
                options=available_channels,
                default=default_channels,
                format_func=lambda channel: f"{channel}: {channel_labels[channel]}",
                help="Only these channel IDs are processed and plotted.",
            )

        with st.container(border=True):
            st.markdown("**Processing**")
            processing_altitude = st.number_input(
                "Processing maximum altitude (m)",
                min_value=1.0,
                value=float(data["run"]["altitude"]["maximum_m"]),
                step=100.0,
            )
            data["run"]["altitude"]["maximum_m"] = processing_altitude
            dataset["old_system"] = st.checkbox(
                "Use legacy-system raw parser",
                value=dataset["old_system"],
            )
            with st.expander("Advanced processing", expanded=False):
                processing["get_raw"] = st.checkbox(
                    "Reader-native raw mode",
                    value=processing["get_raw"],
                    help="Raw mode disables preprocessing-dependent settings.",
                )
                raw_mode = processing["get_raw"]
                processing["enabled"] = st.checkbox(
                    "Enable standard preprocessing",
                    value=False if raw_mode else processing["enabled"],
                    disabled=raw_mode,
                )
                processing["atmospheric_background_correction"] = st.checkbox(
                    "Atmospheric/background correction",
                    value=False
                    if raw_mode
                    else processing["atmospheric_background_correction"],
                    disabled=raw_mode or not processing["enabled"],
                )
                processing["range_corrected"] = st.checkbox(
                    "Generate range-corrected signal",
                    value=False if raw_mode else processing["range_corrected"],
                    disabled=raw_mode or not processing["enabled"],
                )
                processing["correct_acquisition_time"] = st.checkbox(
                    "Correct acquisition time",
                    value=False
                    if raw_mode
                    else processing["correct_acquisition_time"],
                    disabled=raw_mode,
                )
                processing["fft_filter"] = st.checkbox(
                    "FFT filter during preprocessing",
                    value=False if raw_mode else processing["fft_filter"],
                    disabled=raw_mode,
                )
                processing["vertical_smoothing"] = st.checkbox(
                    "Vertical smoothing",
                    value=False if raw_mode else processing["vertical_smoothing"],
                    disabled=raw_mode,
                )
                processing["smoothing_method"] = st.selectbox(
                    "Smoothing method",
                    ("savgol", "dMASA"),
                    index=("savgol", "dMASA").index(
                        processing["smoothing_method"]
                    ),
                    disabled=raw_mode or not processing["vertical_smoothing"],
                )
                processing["fill_time_gaps"] = st.checkbox(
                    "Fill time-grid gaps",
                    value=processing["fill_time_gaps"],
                )
                processing["exclude_daytime_multiday_inelastic"] = st.checkbox(
                    "Exclude daytime folder for multi-date inelastic runs",
                    value=(
                        processing["exclude_daytime_multiday_inelastic"]
                        if processing["fill_time_gaps"]
                        else False
                    ),
                    disabled=not processing["fill_time_gaps"],
                    help=(
                        "Optional and off by default. It excludes exact folder "
                        "02 files only when selected data span multiple dates "
                        "and at least one selected channel is inelastic."
                    ),
                )
                compact_daytime_enabled = processing[
                    "exclude_daytime_multiday_inelastic"
                ]
                processing["daytime_folder_name"] = st.text_input(
                    "Daytime folder name",
                    value=processing["daytime_folder_name"],
                    disabled=not compact_daytime_enabled,
                    help="Exact path component to exclude; normally 02.",
                )
                processing["compact_daytime_gap_columns"] = int(
                    st.number_input(
                        "NaN columns per daytime gap",
                        min_value=1,
                        max_value=20,
                        value=int(processing["compact_daytime_gap_columns"]),
                        step=1,
                        disabled=not compact_daytime_enabled,
                        help=(
                            "Fixed displayed gap width; this does not allocate "
                            "one NaN profile per missing acquisition."
                        ),
                    )
                )
                processing["debug"] = st.checkbox(
                    "Show detailed processing messages",
                    value=processing["debug"],
                    help=(
                        "Print additional progress and troubleshooting "
                        "information."
                    ),
                )
                if raw_mode:
                    for key in (
                        "enabled",
                        "atmospheric_background_correction",
                        "range_corrected",
                        "correct_acquisition_time",
                        "vertical_smoothing",
                        "fft_filter",
                    ):
                        processing[key] = False

    with st.sidebar.expander("Plotting options", expanded=False):
        altitude_columns = st.columns(2)
        separate_plot_altitude = altitude_columns[0].checkbox(
            "Use a lower plot-altitude override",
            value=float(plot["altitude_max_m"]) < float(processing_altitude),
            help="If disabled, plot maximum altitude follows processing altitude.",
        )
        if separate_plot_altitude:
            plot["altitude_max_m"] = altitude_columns[1].number_input(
                "Plot maximum altitude (m)",
                min_value=max(1.0, float(plot["altitude_min_m"]) + 1.0),
                max_value=float(processing_altitude),
                value=min(
                    float(plot["altitude_max_m"]), float(processing_altitude)
                ),
                step=100.0,
            )
        else:
            plot["altitude_max_m"] = float(processing_altitude)

        plot_columns = st.columns(2)
        plot["save"] = plot_columns[0].checkbox(
            "Save main quicklook images",
            value=plot["save"],
        )
        available_colormaps = sorted(colormaps)
        configured_colormap = plot["colormap"]
        if configured_colormap not in available_colormaps:
            plot_columns[1].warning(
                f"Configured colormap {configured_colormap!r} is unavailable; "
                "using 'jet'."
            )
            configured_colormap = "jet"
        plot["colormap"] = plot_columns[1].selectbox(
            "Matplotlib colormap",
            options=available_colormaps,
            index=available_colormaps.index(configured_colormap),
        )
        plot["log_scale"] = plot_columns[0].checkbox(
            "Logarithmic quicklook color scale",
            value=plot["log_scale"],
        )
        plot["custom_color_range"] = st.checkbox(
            "Use manual signal color limits",
            value=plot["custom_color_range"],
        )
        color_columns = st.columns(2)
        plot["color_min"] = color_columns[0].number_input(
            "Signal color minimum",
            value=float(plot["color_min"]),
            disabled=not plot["custom_color_range"],
            format="%.6g",
        )
        plot["color_max"] = color_columns[1].number_input(
            "Signal color maximum",
            value=float(plot["color_max"]),
            disabled=not plot["custom_color_range"],
            format="%.6g",
        )
        customize_auto_scale_region = st.checkbox(
            "Customize automatic color-limit altitude region",
            value=False,
            disabled=plot["custom_color_range"],
            help=(
                "When manual limits are disabled, this interval estimates "
                "vmin and vmax."
            ),
        )
        auto_scale_upper_cap = float(processing_altitude)
        auto_scale_lower_default = min(
            float(plot["auto_scale_altitude_m"][0]),
            max(0.0, auto_scale_upper_cap - 1.0),
        )
        auto_scale_upper_default = min(
            max(
                float(plot["auto_scale_altitude_m"][1]),
                auto_scale_lower_default + 1.0,
            ),
            auto_scale_upper_cap,
        )
        auto_scale_columns = st.columns(2)
        plot["auto_scale_altitude_m"][0] = auto_scale_columns[0].number_input(
            "Automatic-scale region minimum (m)",
            value=auto_scale_lower_default,
            disabled=(
                plot["custom_color_range"] or not customize_auto_scale_region
            ),
            format="%.1f",
            help="Must be non-negative and lower than the region maximum.",
        )
        plot["auto_scale_altitude_m"][1] = auto_scale_columns[1].number_input(
            "Automatic-scale region maximum (m)",
            value=auto_scale_upper_default,
            disabled=(
                plot["custom_color_range"] or not customize_auto_scale_region
            ),
            format="%.1f",
            help=(
                "Must exceed the region minimum and not exceed processing "
                "maximum altitude."
            ),
        )

        st.divider()
        st.markdown("**Channel-ratio plots**")
        st.caption(
            "Ratios are dimensionless and run separately from the main "
            "quicklooks. Required channels are selected automatically for the "
            "ratio-only run."
        )
        ratio_columns = st.columns(2)
        for column, key, label in (
            (ratio_columns[0], "ratio_470_387_modes", "470/387"),
            (ratio_columns[1], "ratio_408_387_modes", "408/387"),
        ):
            enabled = column.checkbox(
                f"Plot {label} ratio",
                value=bool(ratio_plots[key]),
            )
            ratio_plots[key] = (
                column.multiselect(
                    f"{label} acquisition modes",
                    options=list(RATIO_MODE_LABELS),
                    default=ratio_plots[key] or ["photon_counting"],
                    format_func=lambda mode: RATIO_MODE_LABELS[mode],
                )
                if enabled
                else []
            )

        ratio_modes_selected = bool(
            ratio_plots["ratio_470_387_modes"]
            or ratio_plots["ratio_408_387_modes"]
        )
        search_columns = st.columns(2)
        ratio_plots["vmax_search_altitude_m"][0] = search_columns[0].number_input(
            "Ratio vmax search minimum (m)",
            value=float(ratio_plots["vmax_search_altitude_m"][0]),
            disabled=not ratio_modes_selected,
            format="%.1f",
            help="Lower altitude used to estimate the automatic ratio vmax.",
        )
        ratio_plots["vmax_search_altitude_m"][1] = search_columns[1].number_input(
            "Ratio vmax search maximum (m)",
            value=float(ratio_plots["vmax_search_altitude_m"][1]),
            disabled=not ratio_modes_selected,
            format="%.1f",
            help=(
                "Upper altitude used to estimate vmax; it must not exceed the "
                "processing altitude. Ratio vmin is always 0."
            ),
        )
        if ratio_modes_selected:
            st.info(
                "Ratio-only processing channels: "
                f"{_required_ratio_channels(data)}. Ratio vmin is fixed at 0."
            )
    return data


def _summary(config: QuicklookConfig) -> None:
    dataset = config.run.dataset
    interval = (
        f"{config.run.time.start} -> {config.run.time.end}"
        if config.run.time.enabled
        else "all indexed files"
    )
    output = Path(config.installation.quicklook_output_root) / dataset.campaign_name
    st.success("Settings validated")
    summary_table = pd.DataFrame(
        {
            "Information": ("Campaign", "Channels", "Altitude", "Time", "Output"),
            "Value": (
                dataset.campaign_name,
                ", ".join(map(str, config.run.channel_ids)),
                f"{config.run.maximum_altitude_m:g} m",
                interval,
                str(output),
            ),
        }
    )
    st.table(summary_table.style.hide(axis="index"))
    ratio_descriptions = [
        f"{label}: {', '.join(RATIO_MODE_LABELS[mode] for mode in modes)}"
        for label, modes in (
            ("470/387", config.ratio_plots.ratio_470_387_modes),
            ("408/387", config.ratio_plots.ratio_408_387_modes),
        )
        if modes
    ]
    if ratio_descriptions:
        search_min, search_max = config.ratio_plots.vmax_search_altitude_m
        st.caption(
            "Ratio plots: "
            + " | ".join(ratio_descriptions)
            + f" | vmin=0; vmax search={search_min:g}-{search_max:g} m"
        )


def _display_result(result: Any | None, *, workflow: str) -> None:
    """Display one workflow result without replacing the other workflow tab."""
    if result is None:
        label = "ratio plots" if workflow == "ratios" else "main quicklooks"
        st.info(f"No {label} have been generated in this session.")
        return

    with st.expander("Execution log", expanded=not result.succeeded):
        st.code(result.log or "(No process output.)")
    if result.result_images:
        for image in result.result_images:
            st.image(str(image), caption=str(image))
    else:
        st.info(
            "No new or modified image files were detected for this run. "
            "Older campaign images are intentionally not shown."
        )


st.set_page_config(page_title="EMORAL Quicklook", layout="wide")
st.title("EMERALD\nEMORAL Raw-Data Quicklook")
environment_report = check_environment()
if not environment_report.valid:
    st.error("The quicklook application is running in the wrong or incomplete environment.")
    for environment_error in environment_report.errors:
        st.code(environment_error)
    st.info(
        "Close this process and start the application with "
        "`qck_maker.bat` from the apps directory."
    )
    st.stop()
st.caption(f"Python environment: {environment_report.executable}")
st.caption(
    "Local-only interface. Enter local or mapped paths; raw files are never uploaded "
    "through the browser. The documented TOML template is never overwritten."
)

template_data = load_template_data()
runtime_data = _apply_ui_values(template_data)
ratio_configured = bool(
    runtime_data["ratio_plots"]["ratio_470_387_modes"]
    or runtime_data["ratio_plots"]["ratio_408_387_modes"]
)

with st.sidebar:
    with st.container(border=True):
        st.markdown("**Run actions**")
        validate_clicked = st.button(
            "Validate Settings",
            type="secondary",
            use_container_width=True,
        )
        generate_clicked = st.button(
            "Generate Quicklook",
            type="primary",
            use_container_width=True,
        )
        generate_ratio_clicked = st.button(
            "Generate Ratio Plots",
            type="secondary",
            use_container_width=True,
            disabled=not ratio_configured,
            help=(
                "Runs only the selected ratio plots and their required channels."
            ),
        )

if validate_clicked:
    try:
        validation_data = _validation_workflow_data(runtime_data)
        runtime_path, validated = create_runtime_config(
            validation_data,
            run_dir=new_run_directory("validate"),
        )
        st.session_state["validated_config_path"] = str(runtime_path)
        _summary(validated)
        st.caption(f"Validated runtime file: {runtime_path}")
    except (ConfigurationError, OSError, TypeError, ValueError) as error:
        st.error(str(error))
        st.warning("Validation failed. Correct the highlighted setting and try again.")

if generate_clicked or generate_ratio_clicked:
    log_placeholder = st.empty()
    requested_workflow = "ratios" if generate_ratio_clicked else "main"
    execution_data = (
        _ratio_workflow_data(runtime_data)
        if requested_workflow == "ratios"
        else _main_workflow_data(runtime_data)
    )

    def update_log(text: str) -> None:
        log_placeholder.code(text[-20000:] or "Starting quicklook engine...")

    try:
        preview_dir = new_run_directory("preflight")
        preview_path, validated = create_runtime_config(
            execution_data,
            run_dir=preview_dir,
        )
        _summary(validated)
        st.caption(f"Preflight runtime file: {preview_path}")
        spinner_label = (
            "Generating channel-ratio plots locally..."
            if requested_workflow == "ratios"
            else "Running the main quicklook locally..."
        )
        with st.spinner(spinner_label):
            result = execute_quicklook(
                execution_data,
                workflow=requested_workflow,
                log_callback=update_log,
            )
        result_state_key = (
            "last_ratio_result"
            if requested_workflow == "ratios"
            else "last_main_result"
        )
        st.session_state[result_state_key] = result
        if result.succeeded:
            completion_label = (
                "Ratio plots" if requested_workflow == "ratios" else "Quicklook"
            )
            st.success(
                f"{completion_label} completed and verified: "
                f"channels={list(result.verified_channels or ())}, "
                f"altitude={result.verified_altitude_m:g} m"
            )
        else:
            st.error(
                f"{requested_workflow.capitalize()} workflow failed with return "
                f"code {result.return_code}."
            )
            st.warning(
                "Quicklook generation failed. Review the execution log below "
                "for the processing error."
            )
        st.caption(f"Python engine: {result.engine_script}")
    except (ConfigurationError, OSError, RuntimeError, TypeError, ValueError) as error:
        st.error(str(error))
        st.warning(
            "Quicklook generation failed before completion. Review the message "
            "above, correct the settings or paths, and try again."
        )

st.subheader("Current-session results")
main_results_tab, ratio_results_tab = st.tabs(
    ["Main quicklooks", "Channel-ratio plots"]
)
with main_results_tab:
    _display_result(st.session_state.get("last_main_result"), workflow="main")
with ratio_results_tab:
    _display_result(st.session_state.get("last_ratio_result"), workflow="ratios")
