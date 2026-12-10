# Testing EMERALD

Create and activate a clean Python 3.12 environment. From the release directory, install the package with its development dependencies and run the synthetic suite.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q tests
```

With the dependencies already installed, you can also test the checkout directly from PowerShell.

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
python -m pytest -q tests
```

## Coverage

- [Signal uncertainty](tests/test_signal_uncertainty.py) uses in-memory profiles to check temporal averaging, range correction, gaps, and missing or insufficient observations. NumPy may warn about degrees of freedom in the deliberately incomplete case.
- [Optical uncertainty](tests/test_optical_uncertainty.py) uses seeded in-memory profiles to check propagation of supplied errors, bootstrap behavior, invalid inputs, and conversion to an xarray dataset.

The suite is adapted from the original emoral_processing repository and generates its inputs at runtime. Coverage is limited to uncertainty calculations and in-memory dataset conversion. Raw binary decoding, notebook integration, plotting, and disk export still need separate release verification.

## Run the synthetic example

```sh
python examples/synthetic_signal_uncertainty.py
```

Expect a report of nine profiles across ten range bins followed by an example
absolute signal uncertainty. The example uses in-memory data and prints its
result to the terminal.
