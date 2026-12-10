# EMERALD

# Installation
From the software repository root in an initialized Conda shell:

```powershell
conda create -n emerald python=3.12 pip
conda activate emerald
python -m pip install -e ".[dev]"
python -m pip check
python -c "import emoral_processing, xarray, netCDF4, scipy, sklearn; print(emoral_processing.__file__)"
python -m ipykernel install --user --name emerald --display-name "Python (EMERALD)"
python -m jupyter lab
```

Select **Python (EMERALD)** in the notebook. The editable install keeps application resources available in the checkout. The build declares NumPy, pandas, xarray, SciPy, h5py, Matplotlib, netCDF4, h5netcdf, Jupyter, ipykernel, scc_access, atmospheric-lidar, Cartopy, geopy, Dask, openpyxl, PyOD, scikit-learn, seaborn, statsmodels, uncertainties, Streamlit and nbconvert. The development extra adds JupyterLab, Notebook, ipywidgets and pytest, alongside ipykernel and h5netcdf. Some workflows import joblib. Quicklook's requirements file lists it explicitly.

For Quicklook Maker, start `emoral-quicklook` from the activated environment. On Windows, `apps\qck_maker.bat` uses the interpreter configured by `apps\python_environment.bat` or the `EMORAL_PYTHON` override. Verify that same interpreter before launching:

```powershell
python apps/qck_maker/.py/verify_quicklook_environment.py
```

Quicklook checks the scientific imports and scikit-learn's compiled extension. For a binary incompatibility, use the same interpreter to install `-r apps/qck_maker/requirements-streamlit.txt`. The app requirements pin NumPy 2.4.6, SciPy 1.18.0 and scikit-learn 1.9.0 as a group. [AUTHOR REVIEW REQUIRED] Confirm that the pinned group resolves on each release platform.


From a Python 3.12 environment at the root of the checkout, run:

```sh
python -m pip install -e ".[dev]"
python examples/synthetic_signal_uncertainty.py
python -m pytest -q tests
```

See [Testing EMERALD](TESTING.md) for coverage and verification details.

## Versioning

Package versions come from Git tags. Use an annotated tag such as
`v1.0.0rc1` for a private release candidate and `v1.0.0` for the first
stable release. Builds from commits after a tag receive development
versions automatically. When building from Git, use a checkout with the
tags available. An official source distribution carries its version
metadata and can be built without Git history.

## Quicklook

Quicklook uses the source checkout. Copy
[apps/qck_maker.example.toml](apps/qck_maker.example.toml) to
`apps/qck_maker.toml`, supply local instrument settings and input paths,
then run `emoral-quicklook`. On Windows, `apps/qck_maker.bat` is also
available with `EMORAL_PYTHON` set to the intended interpreter. See the
[Quicklook guide](apps/qck_maker/STREAMLIT_QUICKLOOK.md).

## License

Original EMERALD materials are licensed under the GNU General Public License,
version 3 only. See [LICENCE.txt](LICENCE.txt).

### Third-party code

- [LicelReader](https://github.com/BerndMielke/LicelReader) is the upstream
  source for the bundled code under `src/emoral_processing/LicelReader/`.
  The upstream licensing terms for the bundled revision are unverified.
  Obtain a compatible license or written permission for redistribution before
  including this component in a public release.
- The planned FFT filtering integration will incorporate code from a separate
  project that is still in preparation. Before distributing any imported
  portion, record its upstream URL and revision, verify GPLv3 compatibility,
  and preserve the applicable license and attribution notices.
