"""Preprocessing, retrieval, and visualization tools for EMORAL lidar data.

The package supports the main stages of the EMORAL processing workflow:

* :mod:`emoral_processing._preprocessor` reads Licel and converted
  measurements, averages profiles, applies signal corrections, assembles
  time-height matrices, and writes :mod:`xarray` datasets.
* :mod:`emoral_processing._processor` derives optical and calibration
  products, including molecular and particle backscatter and extinction,
  fluorescence backscatter, water-vapour mixing ratio, overlap, and
  depolarization quantities.
* :mod:`emoral_processing._signal`, :mod:`emoral_processing._smoothing`, and
  :mod:`emoral_processing._gluing` provide lower-level signal correction,
  smoothing, and analogue/photon-counting gluing operations.
* :mod:`emoral_processing._visualizer` contains profile, quicklook, and
  product-plotting utilities.
* :mod:`emoral_processing.rayleigh_scattering`,
  :mod:`emoral_processing.rayleigh_scattering_bucholtz`,
  :mod:`emoral_processing.refractive_index`, and
  :mod:`emoral_processing.molecular_properties` provide atmospheric and
  molecular calculations used by retrieval workflows.

Typical usage imports the required submodule or object explicitly::

    from emoral_processing import _preprocessor, _processor
    from emoral_processing._preprocessor import FilesAveraging

The package root deliberately performs no eager submodule imports. Several
workflows have substantial scientific, plotting, or optional GPU dependencies;
explicit imports keep ``import emoral_processing`` lightweight and avoid
initializing dependencies that a workflow does not use. Consequently,
star-importing from the package root exports no names.

When installed from the source checkout, the ``emoral-quicklook``,
``emoral-scc-optical``, and ``emoral-scc-provision`` console commands launch
the repository's Streamlit applications.

Notes
-----
Modules whose names begin with an underscore are currently implementation
modules rather than a stable, versioned public API. Their interfaces may
change as the processing pipeline evolves.
"""

__all__: list[str] = []
