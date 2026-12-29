# EMERALD Documentation

Expandable Module for Rapid Analysis of Lidar Data

Introduction, processing workflow, products, and component reference

Prepared from the EMERALD project documentation set

Manual revision 1.1

## Contents

- [Introduction](#introduction)
- [Getting Started](#getting-started)
- [Scientific Background](#scientific-background)
- [Python User Guide](#python-user-guide)
- [Examples](#examples)
- [Python API Reference](#python-api-reference)
- [References](#references)
- [Citation](#citation)
- [Changelog](#changelog)
- [License](#license)

## Introduction

### Overview

EMERALD is a Python-based, expandable processing environment developed for rapid analysis of data from the European Space Agency Mobile Raman Lidar (EMORAL). Its purpose is to transform raw multi-channel lidar measurements into quality-controlled signals and scientific products, while remaining flexible enough to accommodate new EMORAL channels and future retrieval methods.

The manual is intended for EMORAL operators, lidar-data analysts, software developers, and researchers who need to understand what EMERALD processes, how the components connect, and which products are available.

EMORAL is a compact mobile Mie-Raman lidar operated by the Remote Sensing Laboratory at the University of Warsaw. It was designed for campaign deployment and Earth-observation calibration/validation. The system can be installed or packed in approximately one to two hours, enabling co-located observations at different sites.

| Principle | Meaning in EMERALD |
| --- | --- |
| Expandable | Components can be extended as the EMORAL detection configuration and scientific objectives evolve. |
| System-aware | Preprocessing is controlled by an editable system-information file containing channel and instrument parameters. |
| Layered processing | Raw data, Level-1 products, optical retrievals, and advanced products are kept as distinct stages. |
| Rapid assessment | Quick looks and quasi-products support early checks during mobile campaigns. |
| Interoperable | Outputs can be compared with SCC, ATLAS, other ground-based lidars, and EarthCARE ATLID products. |
| Quality-oriented | The workflow incorporates correction metadata, statistical variability, QA tests, and cross-tool comparisons. |

### Scientific objectives

EMORAL can retrieve the standard ACTRIS-recommended optical configuration through the SCC: three particle backscatter coefficients, two extinction coefficients, and two particle depolarization ratios (3β + 2α + 2δ). However, the evolving instrument also includes water-vapor and broadband-fluorescence channels whose products are not supported by the SCC version described in the project materials.

EMERALD therefore complements the SCC by supporting rapid local processing, quick-look assessment, water-vapor mixing ratio, fluorescence backscatter coefficient, fluorescence capacity, intensive products, and campaign-oriented comparison workflows. This is particularly important for mobile deployments and EarthCARE calibration/validation activities, where near-real-time assessment is valuable.

### Processing workflow

| Component | Primary responsibility | Main outputs |
| --- | --- | --- |
| 1 — SM1 preprocessing | Read raw files, apply instrument corrections, calculate molecular parameters, integrate, glue, smooth, and range-correct. | L1a and L1b data; quick-look-ready signals |
| 2 — SM2 retrieval | Retrieve standard aerosol optical properties with elastic or Raman methods. | Backscatter, extinction, and particle depolarization profiles |
| 3 — advanced products | Retrieve water-vapor, fluorescence, and intensive parameters. | WVMR, fluorescence backscatter, fluorescence capacity, lidar ratio, Ångström exponent, color index |
| 4 — analysis/visualization | Visualize products, identify layers, and support interpretation. | Plots, selected layers, layer averages, qualitative products |
| 5 — EarthCARE support | Find overpasses and compare ATLID with ground-based observations. | Maps, ATLID visualization, space/ground comparisons |

| Stage | Input | Processing | Output |
| --- | --- | --- | --- |
| Raw ingestion | EMORAL raw files + system information | LicerReader converts recorded values to physical values. | Channel-wise physical signals |
| L1a | Physical signals | Channel corrections; no time integration or analog/photon-counting gluing. | Optional corrected high-time-resolution data |
| L1b | Corrected time series | Integration, uncertainty statistics, gluing, smoothing, optional overlap correction, range correction. | Retrieval-ready signal plus molecular/instrumental information |
| Optical retrieval | L1b + retrieval settings | Elastic Klett-Fernald or Raman inversion; depolarization calculation. | Standard optical products |
| Advanced retrieval | L1b, optical products, calibration/reference inputs | Water-vapor and fluorescence calculations; intensive ratios. | Advanced and intensive products |
| Interpretation | Retrieved profiles | Visualization, layer identification, averaging, comparison. | Figures and analysis-ready results |

The component numbers in this manual describe the processing workflow. The article drafts use differing submodule numbers, and the Python API Reference identifies the corresponding implementation modules.

## Getting Started

### Requirements

The release checkout requires Python 3.12 or later. Its build metadata lists the scientific and application dependencies, including NumPy, SciPy, pandas, xarray, Matplotlib, NetCDF libraries and Streamlit. The development extra adds tools for notebooks and testing. Build from a checkout with Git tags available or an official source distribution with version metadata.

### Installation

From the EMERALD software checkout, run these commands in an initialized Conda shell.

```powershell
conda create -n emerald python=3.12 pip
conda activate emerald
python -m pip install -e ".[dev]"
python -m pip check
```

### Quick start

Run `python examples/synthetic_signal_uncertainty.py` from the checkout to try the synthetic example. For interactive quick looks, copy apps/qck_maker.example.toml to apps/qck_maker.toml, set the instrument options and input paths, and run emoral-quicklook in the activated environment.

## Scientific Background

### Theoretical foundation

Backscatter indicates the strength and vertical distribution of aerosol scattering. Extinction represents attenuation of the lidar beam. Particle depolarization provides information on particle shape and helps distinguish nonspherical particles such as mineral dust from more spherical particles such as droplets.

#### EMORAL transmitter and receiver

The transmitter uses an Innolas SpitLight Compact 400 Nd:YAG laser and emits 355, 532, and 1064 nm pulses simultaneously at 10 Hz, with pulse duration of approximately 5–7 ns. Listed pulse energies are 128 mJ at 355 nm, 103 mJ at 532 nm, and 112 mJ at 1064 nm.

The receiver uses a 30 cm Dall-Kirkham Cassegrain telescope with a 1950 mm focal length and adjustable field of view of approximately 1.5–3.6 mrad. A wavelength-separation unit directs elastic, Raman, water-vapor, and fluorescence returns to the corresponding detectors.

#### Detection channels

| Channel | Role | Detection |
| --- | --- | --- |
| 355 nm parallel/cross | Elastic backscatter and depolarization | Analog and photon counting; PMT |
| 532 nm parallel/cross | Elastic backscatter and depolarization | Analog and photon counting; PMT |
| 1064 nm | Elastic backscatter | Analog; APD |
| 387 nm | Nitrogen Raman reference | Analog and photon counting; PMT |
| 607 nm | Raman return | Analog and photon counting; PMT |
| 408 nm | Water-vapor Raman channel | Analog and photon counting; PMT |
| 470 nm broadband | Induced fluorescence | Analog and photon counting; PMT; 100 nm filter |

### Mathematical formulation

Range correction multiplies the background-corrected signal P(r) by the square of range, P(r) × r². The lidar ratio is particle extinction divided by particle backscatter at the same wavelength, Sλ = αp,λ / βp,λ. The backscattering ratio is total backscatter divided by molecular backscatter. Fluorescence capacity is the fluorescence backscatter coefficient divided by the particle backscatter coefficient at the selected elastic wavelength.

### Assumptions

> **Night-time constraint** The Raman, water-vapor, and fluorescence measurements described in the source materials are limited to night-time because sunlight produces strong background.

Retrieval depends on the availability of valid channels, a suitable reference region, wavelength-specific molecular profiles and the relevant calibration. The elastic Klett–Fernald inversion requires an assumed particle lidar ratio. Radiosonde observations or the standard atmosphere supply molecular inputs.

### Uncertainty analysis

L1b includes the statistical standard deviation calculated during time integration. This statistic characterizes spread in the averaged interval. Optical retrieval has a separate uncertainty workflow in optical_uncertainty.py. Review uncertainty and quality flags alongside each retrieved profile.

#### Instrument quality assurance

EMORAL includes ±45° tests, sliding gray filters, a sliding depolarization filter, automatic telecover testing, and a 532 nm overlap camera for rapid alignment. EMERALD’s supporting analysis functions can inspect telecover results, depolarization calibration, dark signals, first-bin behavior, atmospheric-background levels, and full-overlap estimates.

#### Comparison and validation

The described validation compares the same raw dataset processed by EMERALD SM1, SCC/ELPP, and the CARS AuTomated Lidar Quality Analysis Software (ATLAS). Test cases should include clean atmospheric conditions and cases with strong backscatterers such as clouds or dense aerosol layers. The comparison should be performed per channel and across multiple datasets to assess stability.

| Issue | Interpretation / action |
| --- | --- |
| Near-range differences | Check first-bin correction and confirm that the same current configuration is used in all tools. |
| Different gluing regions | Methods differ; quantify the effect and document the gluing interval. |
| Scale differences with ELPP | Recheck configurations, units, and preprocessing assumptions before attributing the difference to the algorithm. |
| High aerosol load | The drafts note that SCC-based backscatter retrieval may be suboptimal, which can propagate to fluorescence products. |
| Fluorescence noise | The current moving-average approach (5–10 points, 3.75 m bins) may require refinement; alternative denoising such as Kalman filtering is proposed for testing. |

The project motivation includes adding a retrieval-reliability score based on the approach cited in the drafts as Song Mao et al. (2024), to complement established lidar QA procedures. The available materials do not provide a complete implemented scoring specification, thresholds, or user interface, so this should be treated as a documented development objective rather than a fully defined operating feature.

## Python User Guide

### Configuration

Use config/config_preprocessor_template.toml as the starting point for the preprocessing workflow and apps/qck_maker.example.toml for Quicklook Maker. Check that channel mappings and instrument parameters match the selected measurements before processing.

| Field | Description |
| --- | --- |
| Channel IDs | Index number of each channel in the raw file. |
| Channel names | String names corresponding to the channel IDs. |
| Zero-bin values | Index of range bin zero for each channel. |
| Full-overlap ranges | Range at which each channel reaches full overlap. |

The source materials state that additional instrument parameters required by the preprocessing chain are stored in the CSV file, but they do not provide a complete field catalogue.

### Input file specifications

| Input | Requirement and use |
| --- | --- |
| Raw EMORAL data | Mandatory. Contains the recorded channel signals and time series. |
| System-information CSV | Mandatory. Contains channel identifiers, names, zero-bin values, full-overlap ranges, and correction parameters. |
| Radiosonde profile | Optional. Used to calculate wavelength-dependent molecular parameters; a standard atmosphere is used when unavailable. |
| Dark-test files | Optional/conditional. Support correction for electronic influence and atmospheric/background noise. |
| QA reports | Operational reference. Trigger-delay and related parameters should reflect the latest CARS quality-assurance results. |

### Preprocessing

SM1 converts EMORAL raw measurements into Level-1 data corrected for instrumental and acquisition effects. Its behavior is configured through the system-information CSV file, which makes the chain adaptable to channel changes and updated QA parameters.

| Order | Operation | Purpose |
| --- | --- | --- |
| 1 | Read with LicerReader | Convert recorded raw values into physical channel values. |
| 2 | Loop over configured channels | Apply the correct processing logic to each defined detector channel. |
| 3 | Dead-time correction | Correct nonlinear photon-counting response of PMT channels. |
| 4 | Background/dark correction | Remove atmospheric background and electronic contributions when supporting files are provided. |
| 5 | Trigger-delay / zero-bin correction | Align profiles in range using configuration informed by QA testing. |
| 6 | Optional L1a write | Preserve corrected, non-integrated and non-glued data for detailed checks or quick looks. |
| 7 | Time integration | Average the selected measurement interval and calculate statistical standard deviation. |
| 8 | Analog–photon-counting gluing | Combine near- and far-range signals into a usable profile. |
| 9 | Vertical smoothing | Default described setting: Savitzky–Golay, 21 bins, second-order polynomial; alternatives include moving average or linear fit. |
| 10 | Overlap correction | Optional in SM1; if deferred, it is expected in the retrieval stage. |
| 11 | Range correction and L1b write | Prepare the final Level-1 profile for retrieval. |

#### Level-1 products

L1a is intended for diagnostic use where the analyst needs corrected data before time integration and signal gluing. L1b is the retrieval-ready product. The materials indicate that L1b stores Rayleigh-fitted range-corrected signals, instrumental factors, and wavelength-specific molecular scattering, extinction, and transmission parameters derived from radiosonde data or a standard atmosphere.

> **Implementation note** The SCC/ELPP gluing method is described as a planned future integration. Existing comparisons found broadly similar preprocessed signals, with differences near the instrument and in gluing regions that require configuration and method checks.

### Retrieval methodology

#### Standard optical retrieval

SM2 is the core scientific retrieval component. It takes Level-1 preprocessed signals and produces standard aerosol optical properties using the method appropriate to channel availability and observing conditions.

| Method | When used | Products |
| --- | --- | --- |
| Elastic Klett–Fernald | Daytime or cases without usable Raman information. | Particle backscatter coefficient; associated depolarization products |
| Raman inversion | Night-time when Raman returns are available. | Particle extinction and backscatter coefficients |
| Depolarization retrieval | After backscatter retrieval, using parallel and cross-polarized signals. | Volume and particle depolarization ratios |

The described standard configuration supports particle backscatter coefficients at 355, 532, and 1064 nm; particle extinction coefficients at 355 and 532 nm; and particle depolarization ratios at 355 and 532 nm. These products correspond to the ACTRIS-oriented 3β + 2α + 2δ configuration.

#### Advanced and intensive products

This functional component extends the standard optical retrieval with products enabled by the 408 nm water-vapor channel, the 470 nm broadband-fluorescence channel, and combinations of retrieved optical profiles.

Water-vapor mixing ratio. Water-vapor mixing ratio (WVMR) is derived from the ratio of the water-vapor Raman signal to a reference nitrogen Raman signal. The instrumental constant can be obtained from system constants or by comparison with radiosonde observations. The result is a calibrated vertical humidity profile.

Fluorescence backscatter coefficient. The fluorescence channel uses a broadband filter centered near 470 nm with approximately 100 nm width. The fluorescence backscatter coefficient is derived using the fluorescence return and a Raman reference, together with the relevant transmission, instrumental, and molecular terms.

Fluorescence capacity. Fluorescence capacity (GF) is the ratio of fluorescence backscatter to elastic particle backscatter, calculated using a selected elastic wavelength, typically 355 or 532 nm. It emphasizes the fluorescent contribution relative to the total aerosol load and can strengthen aerosol-typing analysis.

| Product | Definition or use |
| --- | --- |
| Lidar ratio | Relationship between extinction and backscatter; used in aerosol characterization. EMERALD can also calculate layer-averaged values. |
| Ångström exponent | Wavelength dependence used to infer relative particle size; lower values generally indicate larger particles. |
| Color index | Wavelength-dependent scattering indicator used in qualitative aerosol characterization. |
| Backscattering ratio | Comparison of total to molecular backscatter. |
| Fluorescence capacity | Relative fluorescent response, useful as an additional aerosol-typing dimension. |

> **Development status** Aerosol classification is described as an intended final feature. Literature-based classification is the planned baseline, with machine-learning methods such as NATALI considered after standard approaches are finalized.

#### Product reference

| Product | Type | Primary source / requirement | Interpretation |
| --- | --- | --- | --- |
| Range-corrected signal | Time–height or profile | SM1 corrected signal | Rapid view of layers and clouds |
| Backscatter coefficient: 355/532/1064 nm | Profile | SM2; Raman or elastic method | Aerosol loading and vertical distribution |
| Extinction coefficient: 355/532 nm | Profile | SM2 Raman retrieval | Aerosol attenuation |
| Particle depolarization: 355/532 nm | Profile | Polarized channels + backscatter | Particle nonsphericity |
| Water-vapor mixing ratio | Profile | 408/387 signals + calibration | Vertical humidity |
| Fluorescence backscatter coefficient | Profile | 470 nm fluorescence + Raman reference | Strength of fluorescent aerosol return |
| Fluorescence capacity | Profile | Fluorescence / elastic backscatter | Fluorescent fraction relative to aerosol load |
| Lidar ratio | Profile / layer average | Extinction and backscatter | Aerosol optical type indicator |
| Ångström exponent | Profile | Multi-wavelength optical products | Relative particle-size information |
| Color index | Profile | Multi-wavelength backscatter | Wavelength-dependent scattering |
| Backscattering ratio | Profile | Total and molecular backscatter | Aerosol contribution above molecular background |

### Visualization

The analysis and visualization component consumes any available subset of optical and advanced products; complete output from every retrieval is not mandatory. Its role is to support fast inspection, product interpretation, and preparation of analysis figures.

| Function | Use |
| --- | --- |
| Quick-look visualization | Displays time–height range-corrected signals after basic preprocessing for early campaign assessment. |
| Interactive plot controls | Adjusts altitude and time domains and supports linear or logarithmic color scaling. |
| Quasi-products | Uses 470/387 as a fluorescence indicator and 408/387 as a qualitative water-vapor indicator before full calibration. |
| Product visualization | Plots retrieved optical, water-vapor, fluorescence, and intensive profiles. |
| Layer identification | Defines aerosol-layer boundaries at range-corrected-signal level. |
| Layer averaging | Calculates layer-level summaries such as average lidar ratio. |

Quick looks are an operational check, not a substitute for calibrated retrieval. They help identify clouds, aerosol layers, signal instability, background problems, and campaign periods that merit detailed processing. For a mobile system, this early feedback is especially useful for confirming system stability and atmospheric conditions during satellite overpasses.

#### Lidar Analyzer

Lidar Analyzer began as a tool for evaluating retrieved optical products and was extended to inspect multiple data levels. The described capabilities include raw-data inspection, monitoring and correction of files converted for SCC input, and basic QA functions such as telecover, depolarization calibration, dark-signal, and first-bin inspection.

#### Lidar Comparison Tool

The Lidar Comparison Tool supports rapid intercomparison when EMORAL measures alongside other lidars. Its converter can be customized for external products and has been tested with Polly-based and EarthCARE data according to the project drafts.

#### EarthCARE and ATLID support

The EarthCARE-oriented extension was initiated to support calibration and validation after the ESA–JAXA EarthCARE launch and within ATMO-ACCESS activities. It connects EMORAL ground-based measurements with ATLID spaceborne lidar observations.

| Function | Expected result |
| --- | --- |
| ATLID product visualization | Readable displays of EarthCARE lidar observations. |
| Overpass finder | Identification of relevant satellite passes for a ground station or campaign. |
| Map generator | Spatial context for the satellite ground track and measurement location. |
| Space-versus-ground comparison | Coordinated comparison of ATLID and EMORAL or other ground-based lidar products. |

> **Scope boundary** The source materials name these functions but do not define their command interfaces, supported ATLID product versions, collocation thresholds, or uncertainty-matching procedure. Those items should be added to a future software-specific operating guide.

## Examples

### Basic example

Run python examples/synthetic_signal_uncertainty.py after installation. The example uses synthetic signals to demonstrate the signal-uncertainty workflow.

### Complete processing workflow

Use the following walkthrough with the configured EMORAL inputs and the products required for your analysis.

| Check | Acceptance condition |
| --- | --- |
| Raw files | The intended time range and all expected channels are present. |
| System information | Channel IDs, channel names, zero-bin values, full-overlap ranges, and correction parameters match the current configuration. |
| QA parameters | Trigger delay and related settings reflect the latest available QA report. |
| Supporting observations | Radiosonde and dark-test files are available when the selected products or corrections require them. |
| Night-time channels | Raman, water-vapor, and fluorescence retrievals are attempted only where background conditions permit. |
| Output plan | The analyst has selected L1a, L1b, standard optical, advanced, visualization, and comparison outputs as needed. |

| Step | Action | Decision point |
| --- | --- | --- |
| 1 | Ingest the raw data through LicerReader. | Confirm physical values and channel mapping. |
| 2 | Run SM1 channel corrections. | Inspect backgrounds, first bin, and obvious artifacts. |
| 3 | Write L1a when high-resolution diagnostics are required. | Skip only if no pre-integration review is needed. |
| 4 | Integrate, glue, smooth, and write L1b. | Verify the chosen interval and smoothing settings. |
| 5 | Generate quick looks and qualitative channel ratios. | Select valid periods and layers for retrieval. |
| 6 | Run SM2 optical retrieval. | Choose Raman or elastic retrieval according to signal availability. |
| 7 | Run advanced retrievals. | Provide radiosonde/calibration information where required. |
| 8 | Calculate intensive parameters and layer averages. | Confirm compatible wavelengths and valid layer boundaries. |
| 9 | Visualize and evaluate products. | Review physical plausibility, continuity, noise, and uncertainty. |
| 10 | Perform cross-tool or EarthCARE comparisons when applicable. | Document collocation, configuration, and method differences. |

Review each output at the level where it is created. For Level-1 data, focus on corrections, gluing, overlap behavior, and noise. For optical products, check retrieval range, reference-region choice, continuity, and physical plausibility. For water-vapor and fluorescence products, verify calibration inputs and background sensitivity. For intensive products, confirm that all contributing profiles are valid over the same altitude range.

## Python API Reference

### Modules

Import the required submodule explicitly. Within emoral_processing, optical_retrieval contains the optical inversion routines and optical_uncertainty contains their uncertainty workflow. The _preprocessor, _processor and _visualizer modules contain implementation interfaces that may change between releases.

### Functions

optical_retrieval.range_correct(raw_signal, range_m) applies squared-range correction. optical_retrieval.particle_lidar_ratio(alpha_particle, beta_particle, minimum_backscatter=1e-12) calculates particle lidar ratio above the minimum backscatter threshold.

### Classes

optical_retrieval.QualityFlag represents retrieval quality conditions as bit flags. optical_uncertainty.OpticalUncertaintyOptions configures the optical uncertainty calculation. The implementation classes _preprocessor.FilesAveraging and _preprocessor.Correction support profile averaging and signal corrections.

## References

EMERALD project documentation. article2-EMERALD.docx and its Chapter 1, Chapter 3, Chapter 4 and L2Processor extracts. See the article references for the lidar methods cited in the project drafts.

EMERALD software checkout. README.md, pyproject.toml, TESTING.md, LICENCE.txt, and the emoral_processing source modules.

### Terminology

| Term | Meaning |
| --- | --- |
| ACTRIS | Aerosol, Clouds and Trace Gases Research Infrastructure. |
| ATLAS | AuTomated Lidar Quality Analysis Software developed by CARS. |
| CARS | Center of Aerosol Remote Sensing. |
| ELPP | Preprocessing module within the SCC context described in the drafts. |
| EMORAL | European Space Agency Mobile Raman Lidar. |
| EMERALD | Expandable Module for Rapid Analysis of Lidar Data. |
| GF | Fluorescence capacity. |
| L1a | Corrected Level-1 data before time integration and analog/photon-counting gluing. |
| L1b | Integrated, glued, smoothed, and range-corrected retrieval-ready Level-1 product. |
| SCC | Single Calculus Chain, the EARLINET automatic lidar-analysis system. |
| WVMR | Water-vapor mixing ratio. |

## Citation

When citing EMERALD, identify the software as EMERALD (Expandable Module for Rapid Analysis of Lidar Data) and record the Git tag or commit used. Use the author list, year and persistent identifier from the published release or software paper when available. The project materials reviewed for this manual do not supply a confirmed release DOI.

## Changelog

Manual revision 1.1 reorganizes the documentation, adds checkout-based setup instructions and examples, and identifies Python interfaces. Software versions are tracked separately through Git tags.

## License

The repository identifies the original EMERALD materials as GNU General Public License version 3 only. See EMERALD-public-release/LICENCE.txt for the license text and the README’s third-party code section for the status of bundled LicelReader and planned FFT filtering integration.
