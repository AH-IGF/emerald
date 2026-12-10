"""Optional compact daytime-gap handling for multi-day inelastic quicklooks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import PureWindowsPath

import numpy as np
import pandas as pd


def validate_unique_generated_times(
    date_time_values: Sequence,
    *,
    channel_id: int,
    signal_kind: str,
) -> None:
    """Reject duplicate generated timestamps before xarray alignment.

    This diagnostic guard does not modify, remove, aggregate, or reorder any
    timestamp or profile. It moves an otherwise cryptic downstream xarray error
    to the point where ``dateTime_matrix`` is first available.

    Parameters
    ----------
    date_time_values : sequence
        Generated profile timestamps destined for the xarray ``time`` coordinate.
    channel_id : int
        Channel being processed.
    signal_kind : str
        Human-readable processing branch, such as ``range-corrected``.

    Raises
    ------
    ValueError
        If timestamps cannot be parsed or contain duplicate values.
    """
    raw_values = np.asarray(date_time_values)
    parsed = pd.to_datetime(raw_values, dayfirst=True, errors="coerce")
    invalid_mask = np.asarray(parsed.isna())
    if invalid_mask.any():
        invalid_values = raw_values[invalid_mask][:10].tolist()
        raise ValueError(
            "generated time coordinate contains invalid timestamps | "
            f"channel={channel_id} | signal={signal_kind!r} | "
            f"problematic_values={invalid_values!r}"
        )

    time_index = pd.Index(parsed)
    duplicate_mask = time_index.duplicated(keep=False)
    if duplicate_mask.any():
        duplicated = time_index[duplicate_mask]
        counts = pd.Series(duplicated).value_counts().sort_index()
        examples = [
            {
                "timestamp": timestamp.isoformat(sep=" "),
                "occurrences": int(count),
            }
            for timestamp, count in counts.head(10).items()
        ]
        raise ValueError(
            "generated time coordinate contains duplicate timestamps before "
            "xarray conversion | "
            f"channel={channel_id} | signal={signal_kind!r} | "
            f"duplicate_rows={int(duplicate_mask.sum())} | "
            f"duplicate_timestamps={len(counts)} | examples={examples!r}. "
            "No profiles were removed or changed. Run "
            "diagnose_quicklook_duplicate_times.ipynb to inspect the source."
        )


def filter_multiday_inelastic_daytime_files(
    dates: Sequence,
    paths: Sequence[str],
    channel_ids: Sequence[int],
    channel_names: Mapping[int, str],
    *,
    enabled: bool,
    daytime_folder: str,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Optionally remove exact daytime-folder paths from an eligible selection.

    The filter activates only when explicitly enabled, the selected files span
    multiple calendar dates, and at least one selected channel name contains the
    EMORAL inelastic marker ``_o_``. All channels use the same filtered paths so
    their time coordinates remain aligned.

    Returns
    -------
    filtered_dates, filtered_paths : numpy.ndarray
        Corresponding selected timestamps and paths.
    activated : bool
        Whether at least one daytime path was removed.
    """
    date_values = np.asarray(dates)
    path_values = np.asarray(paths, dtype=object)
    if len(date_values) != len(path_values):
        raise ValueError(
            "daytime filtering requires matching date and path counts; "
            f"problematic value={{'dates': {len(date_values)}, "
            f"'paths': {len(path_values)}}}"
        )
    if not enabled:
        return date_values, path_values, False

    parsed_dates = pd.to_datetime(date_values, errors="coerce")
    if parsed_dates.isna().any():
        bad = date_values[np.asarray(parsed_dates.isna())][:5].tolist()
        raise ValueError(
            "processing.exclude_daytime_multiday_inelastic: could not parse "
            f"selected file dates; problematic value={bad!r}"
        )
    if len(parsed_dates.normalize().unique()) < 2:
        print("Compact daytime exclusion inactive: selected files span one date.")
        return date_values, path_values, False

    inelastic_ids = [
        int(channel_id)
        for channel_id in channel_ids
        if "_o_" in str(channel_names.get(int(channel_id), "")).casefold()
    ]
    if not inelastic_ids:
        print("Compact daytime exclusion inactive: no inelastic channels selected.")
        return date_values, path_values, False

    keep = np.asarray(
        [
            daytime_folder.casefold()
            not in {part.casefold() for part in PureWindowsPath(str(path)).parts}
            for path in path_values
        ],
        dtype=bool,
    )
    removed = int((~keep).sum())
    if removed == 0:
        print(
            "Compact daytime exclusion active but no files were found under "
            f"an exact {daytime_folder!r} path component."
        )
        return date_values, path_values, False
    if not keep.any():
        raise ValueError(
            "processing.daytime_folder_name: exclusion removed every selected "
            f"raw file; problematic value={daytime_folder!r}"
        )

    print(
        "Compact daytime exclusion activated | "
        f"inelastic_channels={inelastic_ids} | folder={daytime_folder!r} | "
        f"excluded_files={removed} | retained_files={int(keep.sum())}"
    )
    return date_values[keep], path_values[keep], True


def fill_time_gaps_with_compact_outages(
    dataset,
    *,
    placeholder_columns: int,
    time_dim: str = "time",
    maximum_fill_cycles: int = 10,
):
    """Fill short gaps and represent every long outage with fixed NaN columns."""
    if time_dim not in dataset.coords and time_dim not in dataset.dims:
        raise ValueError(f"{time_dim!r} not found in dataset")
    raw_time = np.asarray(dataset[time_dim].values)
    input_was_string = raw_time.dtype.kind in {"U", "S", "O"}
    original_dtype = raw_time.dtype
    parsed = pd.to_datetime(
        raw_time,
        format="%d/%m/%Y %H:%M:%S" if input_was_string else None,
        errors="coerce",
    )
    if parsed.isna().any():
        bad = raw_time[np.asarray(parsed.isna())][:5].tolist()
        raise ValueError(
            f"Could not parse compact-gap time values in {time_dim!r}: {bad!r}"
        )

    time_values = parsed.to_numpy(dtype="datetime64[ns]")
    working = dataset.assign_coords({time_dim: time_values}).sortby(time_dim)
    time_values = working[time_dim].values
    if len(time_values) < 2:
        return dataset
    positive_diffs = np.diff(time_values)
    positive_diffs = positive_diffs[positive_diffs > np.timedelta64(0, "ns")]
    if len(positive_diffs) == 0:
        return dataset
    unique_diffs, counts = np.unique(positive_diffs, return_counts=True)
    expected_diff = unique_diffs[np.argmax(counts)]
    markers: list[np.datetime64] = []
    short_gap_count = 0
    long_gap_count = 0
    for index, difference in enumerate(np.diff(time_values)):
        if difference < 2 * expected_diff:
            continue
        start_ns = time_values[index].astype("datetime64[ns]").astype(np.int64)
        end_ns = time_values[index + 1].astype("datetime64[ns]").astype(np.int64)
        if difference <= maximum_fill_cycles * expected_diff:
            short_gap_count += 1
            missing = np.arange(
                time_values[index] + expected_diff,
                time_values[index + 1],
                expected_diff,
                dtype="datetime64[ns]",
            )
            markers.extend(missing)
        else:
            long_gap_count += 1
            for position in range(1, placeholder_columns + 1):
                marker_ns = start_ns + (end_ns - start_ns) * position // (
                    placeholder_columns + 1
                )
                markers.append(np.datetime64(int(marker_ns), "ns"))

    if not markers:
        print("No missing acquisitions or long outages require NaN columns.")
        return dataset

    full_time = np.sort(
        np.unique(np.concatenate([time_values, np.asarray(markers)]))
    )
    result = working.reindex({time_dim: full_time})
    if input_was_string:
        formatted = pd.to_datetime(result[time_dim].values).strftime(
            "%d/%m/%Y %H:%M:%S"
        )
        result = result.assign_coords(
            {time_dim: np.asarray(formatted, dtype=original_dtype)}
        )
    print(
        "Compact long-gap separators inserted | "
        f"short_gaps={short_gap_count} | long_outages={long_gap_count} | "
        f"columns_per_long_outage={placeholder_columns} | "
        f"added_columns={len(markers)}"
    )
    return result
