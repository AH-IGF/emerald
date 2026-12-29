# EMERALD v1.0.0 (draft, unreleased)

EMERALD is a Python toolkit for analyzing lidar data. This first
stable release is planned to include the 'Preprocessor', 'WV_FLuo', and 'Optiocal' packages.
# EMERALD v1.0.0

First public release of EMERALD.

## Main features
- Lidar signal preprocessing
- Optical property retrieval
- Water vapor and fluorescence retrieval

## Requirements
- Python 3.12 or higher
- Dependencies listed in pyproject.toml

## Known limitations
- Primarily developed and tested for EMORAL measurements.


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

