# EMERALD v1.0.0 (draft, unreleased)

EMERALD is a Python toolkit for analyzing lidar observations. This first
stable release is planned to include the `emoral_processing` package,
Quicklook Maker, and a synthetic example you can run without instrument files.

## Highlights

- Calculate signal uncertainty for temporal averaging and range correction,
  including cases with gaps or too few observations.
- Estimate optical uncertainty using supplied errors or bootstrap sampling
  and convert results to an xarray dataset.
- Generate quicklooks with a Streamlit app configured for your instrument
  and local input paths.

## Try the synthetic example

From the repository root in an activated Python 3.12 environment, run

```sh
python -m pip install -e ".[dev]"
python examples/synthetic_signal_uncertainty.py
```

The example uses nine synthetic profiles with ten range bins each.
For Quicklook Maker, copy `apps/qck_maker.example.toml` to
`apps/qck_maker.toml`, edit the instrument settings and paths, then run
`emoral-quicklook` from the checkout.

## Verification and citation

Run `python -m pytest -q tests` for the synthetic uncertainty and in-memory
dataset conversion tests. These tests do not cover binary decoding,
notebook integration, plotting, or file export.

Please cite EMERALD using `CITATION.cff` and include the version you used.
The original EMERALD code is licensed under GPL-3.0-only.

