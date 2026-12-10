# Local Streamlit quicklook interface

Copy the [example configuration](../qck_maker.example.toml) to
`apps/qck_maker.toml` and set your input, instrument settings, and output
locations. Relative paths start from `apps/` when launched with
`emoral-quicklook`. The app uses the example defaults until a local
configuration file exists. Supply local inputs before running validation.

Main quicklook plots label the altitude axis at every whole kilometre within
the selected display range (for example, 0, 1, 2, ..., 16 km). When manual
signal color limits are off, enable **Customize automatic color-limit altitude
region** to change the altitude interval used to estimate automatic `vmin` and
`vmax`. The interval must be ordered and remain inside the processing altitude.
The two fields can be edited in either order; their relationship is checked by
**Validate Settings** instead of by changing one widget's bounds during entry.

Run the application by double-clicking:

```text
..\qck_maker.bat
```

The launcher does not use the Windows default `python` command. It reads the
interpreter path from `../python_environment.bat`. On another computer, set
`EMORAL_PYTHON` to the full path of the intended Conda environment's
`python.exe`, or update that shared environment file.

Before starting Streamlit, it verifies the interpreter, Streamlit,
`emoral_processing`, and the required scientific dependencies. The check imports
scikit-learn's compiled NumPy extension so binary incompatibilities are reported
before processing starts. The application repeats this check at startup.

If the environment needs repair, use that same interpreter explicitly:

```powershell
& "$env:USERPROFILE\miniconda3\envs\my_env\python.exe" -m pip install -r requirements-streamlit.txt
```

NumPy, SciPy, and scikit-learn are pinned as one tested binary-compatible set.
Upgrade their pins together rather than upgrading NumPy alone.

The browser is only a local interface. Enter local or mapped filesystem paths;
raw measurement files are not uploaded.

For local-directory selection, the campaign name is generated from the final
folder name in **Raw data directory**. Enable **Customize campaign name** only
when the metadata/output name should differ from that folder. Excel selection
continues to read the campaign name from the selected workbook row.

The Streamlit interface currently runs only the main quicklook workflow.
Experimental fluorescence, FFT-diagnostic, and VDR workflows remain documented
as inactive TOML presets but are not displayed or enabled by Streamlit. The
**FFT filter during preprocessing** control is independent and remains
available. Signal normalization and uncertainty-estimate controls are omitted
because their outputs are not used by this app.

Frequently changed run settings are grouped in bordered sections in the left
sidebar: dataset selection, time, channels, processing altitude, advanced
processing, and run actions. Long installation/output paths and detailed
plotting settings remain in collapsed sections on the main page. Validation
summaries, execution logs, errors, and current-run images use the full main-page
width.

The **Channel-ratio plots** subsection supports optional dimensionless 470/387
and 408/387 quicklooks in photon-counting and/or analog mode:

| Ratio | Photon counting | Analog |
| --- | --- | --- |
| 470/387 | channel 16 / channel 10 | channel 15 / channel 9 |
| 408/387 | channel 12 / channel 10 | channel 11 / channel 9 |

**Generate Quicklook** runs only the main selected-channel quicklooks.
**Generate Ratio Plots** is a separate action that processes only the channel
pairs required by the selected ratios, so enabling ratio presets does not add
ratio work to the main run. Ratio plots mask zero denominators, always use
`vmin=0`, and use the 98th finite percentile within the independently configured
vmax-search altitude (default 500–1500 m). Validation and generation failures
display both the specific error and a visible warning describing the next
action.

Advanced Processing includes the optional, default-off **Exclude daytime folder
for multi-date inelastic runs** switch. When enabled, it excludes files under
the exact configured daytime folder (normally `02`) only if the selected files
span multiple calendar dates and at least one selected channel is marked `_o_`.
Each resulting long daytime outage is represented by a fixed number of all-NaN
columns instead of one column per missing acquisition. Mixed elastic/inelastic
runs use the same filtered file set to keep every channel time-aligned. When the
switch is off, existing file selection and time-gap behavior are unchanged.

Before each generated signal matrix is converted to xarray, Quicklook Maker
checks that its generated `time` coordinate is valid and unique. The check does
not remove, reorder, average, or otherwise change profiles. Unique datasets
continue unchanged; duplicates stop early with the affected channel, signal
branch, counts, and example timestamps. Inspect the underlying raw, Licel-header, and dark-file timestamps locally.

Python sources live under `apps/qck_maker/.py`. Each validation or execution
creates a unique directory under `apps/qck_maker/runtime_runs`.
The application writes a separate `runtime_config.toml` and runs
`.py/quicklook_engine.py` with the exact interpreter that started Streamlit.
Jupyter, nbconvert, and kernelspecs are not involved. It never modifies
`..\qck_maker.toml` or the optional interactive notebook.

After execution, the application verifies the channel IDs and processing altitude
reported by the Python engine. It snapshots output images before processing and
only shows files created or modified by the current run.

`__quicklook_maker_raw.ipynb` remains available for interactive investigation,
but it is not used by the Streamlit application and cannot affect its interpreter.

## Troubleshooting

- `listdir: path should be string, bytes, os.PathLike or None`: update to the
  current Python engine. It normalizes the selected NumPy/pandas path array to
  the Python list required by the legacy signal generator.
- `plot.colormap: unknown Matplotlib colormap`: select a colormap offered by the
  interface. Names such as `parula` are not available in every Matplotlib
  installation.
