# EMERALD Documentation

TECHNICAL USER MANUAL

Expandable Module for Rapid Analysis of Lidar Data

Introduction, processing workflow, products, and component reference

Manual revision 1.1

## Contents

- [Introduction](#introduction)
- [Getting Started](#getting-started)
- [Python User Guide](#python-user-guide)
- [Examples](#examples)
- [References](#references)
- [Citation](#citation)
- [Changelog](#changelog)
- [License](#license)

## Introduction

### Overview

EMERALD is a Python-based, expandable processing environment developed for rapid analysis of data from the European Space Agency Mobile Raman Lidar (EMORAL). Its purpose is to transform raw multi-channel lidar measurements into quality-controlled signals and scientific products, while remaining flexible enough to accommodate new EMORAL channels and future retrieval methods.

The manual is intended for EMORAL operators, lidar-data analysts, software developers, and researchers who need to understand what EMERALD processes, how the components connect, and which products are available.

EMORAL is a compact mobile Mie-Raman lidar operated by the Remote Sensing Laboratory at the University of Warsaw. It was designed for campaign deployment and Earth-observation calibration/validation. The system can be installed or packed in approximately one to two hours, enabling co-located observations at different sites.

The following table summarizes the design principles that guide EMERALD's processing and development.

**Table O1. EMERALD design principles**

| Principle | Meaning in EMERALD |
| --- | --- |
| Expandable | Components can be extended as the EMORAL detection configuration and scientific objectives evolve. |
| System-aware | Preprocessing is controlled by an editable system-information file containing channel and instrument parameters. |
| Layered processing | Raw data, Level-1 products, optical retrievals, and water vapor and fluorescence products are kept as distinct stages. |
| Rapid assessment | Quick looks and products can be checks during the process. |
| Interoperable | Outputs can be compared with SCC, ATLAS, other ground-based lidars, and EarthCARE ATLID products. |
| Quality-oriented | The workflow incorporates correction metadata, statistical variability, QA tests, and cross-tool comparisons. |

These principles support the modular workflows described in the following sections.

### Scientific objectives

EMORAL can retrieve the standard ACTRIS-recommended optical configuration through the SCC: three particle backscatter coefficients, two extinction coefficients, and two particle depolarization ratios (3β + 2α + 2δ). However, the evolving instrument also includes water-vapor and broadband-fluorescence channels whose products are not supported by the SCC version described in the project materials.

EMERALD therefore complements the SCC by supporting rapid local processing, quick-look assessment, water-vapor mixing ratio, fluorescence backscatter coefficient, fluorescence capacity, intensive products, and campaign-oriented comparison workflows. This is particularly important for mobile deployments and EarthCARE calibration/validation activities, where near-real-time assessment is valuable.

### Modules Description

#### Module: Preprocessor

The preprocessor workflow consists of seven main stages:

Acquisition selection. EMERALD selects raw files within the configured time interval and retains the channels specified in the preprocessing configuration. It checks acquisition metadata, including temporal resolution and the measurement site's latitude and longitude.

Raw file reading. EMERALD reads each raw file individually using the open-source https://github.com/BerndMielke/LicelReader from Licel GmbH.

Information extraction. EMERALD extracts the lidar signal, acquisition timestamp, and channel metadata, including the detection mode and zero-bin information. The acquisition timestamps define the time coordinate of the L1a product.

Signal preprocessing. EMERALD applies a non-paralyzable dead-time correction to photon-counting signals and, where applicable, subtracts the dark signal. When pre-trigger sampling is disabled, the default procedure estimates the background from finite samples in the final 6,000 range bins and subtracts that estimate from the corresponding profile. EMERALD then corrects the trigger delay by shifting the signal by an integer number of bins determined from zero-bin tests. Finally, it multiplies the corrected signal by the square of the range from the lidar to obtain the range-corrected signal (RCS). These steps follow the general lidar preprocessing approach described by (D’amico et al., 2016).

Signal product generation and uncertainty propagation. EMERALD estimates random signal uncertainty at each range bin from the sample standard deviation over a centered window of five consecutive profiles, assuming approximately stationary conditions over that window. When temporal averaging is enabled, EMERALD propagates uncertainty assuming independent acquisition errors. It treats range as a fixed quantity when propagating uncertainty through range correction, following the principles of (JCGM, 2008).

Molecular reference profile calculation. EMERALD derives molecular reference profiles from an atmospheric model or radiosonde measurements. It uses the lidar site elevation and laser zenith angle to convert range to altitude above sea level. At those altitudes, EMERALD evaluates the atmospheric model or interpolates the radiosonde profiles and stores the resulting molecular fields on the lidar range grid.

Optional signal gluing and diagnostic outputs. When enabled, signal gluing combines the analog and photon-counting signals for the same lidar channel into a single profile. The combined profile can use the analog signal at shorter ranges, where high count rates can limit photon-counting measurements, and the photon-counting signal at longer ranges, where the return is weaker. Optional diagnostic outputs and quicklooks support visual inspection of the preprocessed signals.

#### Module: Water vapour and fluorescence backscatter coefficient

##### Water-vapour mixing ratio

The water-vapour mass mixing ratio $m$ is obtained from the 408 nm water-vapour to 387 nm nitrogen Raman signal ratio, using a molecular differential transmission correction and a mode-specific calibration coefficient $K$. This is the form implemented in EMERALD, based on the Raman-ratio formulation presented in (Stachlewska et al., 2017; Whiteman et al., 2006).

$$
m(z)=K\frac{{P}_{407}}{{P}_{387}}\frac{{T}_{387}^{mol}(r)}{{T}_{470}^{mol}(r)} \tag{1}
$$

When sonde calibration is selected, $K=\sum_{i} {m}_{i}{w}_{i}^{sonde}/\sum_{i} {m}_{i}^{2}$ is fitted over the selected calibration bins using the time-averaged corrected ratio, ${w}_{i}^{sonde}$ , which is the relative humidity from radiosonde data. Calibrated $w$ is reported in $g k{g}^{-1}$. Without a usable calibration, EMERALD reports the dimensionless ratio $w$ and flags it as uncalibrated.

##### Fluorescence backscatter

The band-integrated fluorescence backscatter coefficient ${\beta }_{F}$ is retrieved by normalizing the 470 nm fluorescence signal to the 387 nm nitrogen Raman signal. EMERALD uses the molecular differential transmission between the two return wavelengths and a mode-specific relative instrument factor. This follows the calculation presented in (Veselovskii et al., 2020).

$$
{\beta }_{F,\Delta \lambda }(r)=\frac{{P}_{470}(r)}{{P}_{387}(r)}\frac{{C}_{387}}{{C}_{470}}\frac{{O}_{387}(r)}{{O}_{470}(r)}{N}_{{N}_{2}}(r)\frac{d{\sigma }_{387}}{d\Omega }\frac{{T}_{387}^{mol}(r)}{{T}_{470}^{mol}(r)} \tag{2}
$$

Here ${P}_{\lambda }$is the preprocessed, averaged signal at wavelength$\lambda$, ${T}_{\lambda }^{mol}$ is the one-way molecular transmission, ${N}_{{N}_{2}}$ is the nitrogen number density, and $\frac{d{\sigma }_{387}}{d\Omega }$ is the differential nitrogen Raman backscattering cross section. The factor $\frac{{C}_{387}}{{C}_{470}}$ accounts for the relative instrument response, or the fluorescence channel calibration factor. The coefficient is reported in ${m}^{-1}s{r}^{-1}$.

Random uncertainty. The initial signal standard uncertainty is estimated as the centred five-profile temporal sample standard deviation (ddof=1, at least two valid profiles). For a mean over N contributing samples, the propagated random uncertainty is

$$
{u}_{\overline{p}}=\frac{\sqrt{{\sum }_{i=1}^{N}{u}_{{p}_{i}}^{2}}}{N} \tag{3}
$$

Equation (3) is applied to both temporal and vertical averaging using the same valid samples as the signal mean. Retrieval uncertainties are then propagated through the ratios using first-order propagation. The calculation neglects temporal, vertical, and inter-channel covariance. The empirical estimate can include atmospheric variability within the estimation window (JCGM, 2008).

#### Module: Optical retrieval

##### Raman retrieval (Stage 02A)

Aerosol extinction and backscatter coefficients at 355 and 532 nm are retrieved using the Raman method (Ansmann et al., 1992). The retrieval consists of two main processes:

Retrieval A - Aerosol extinction coefficient. The aerosol extinction coefficient is derived from the Raman signal and the corresponding molecular reference profiles, implementing the Raman inversion method presented in (Ansmann et al., 1992).

$$
{\alpha }_{p}({\lambda }_{0},r)=\frac{\frac{d}{dr}ln[\frac{{N}_{{N}_{2}}(r)}{{r}^{2}{P}_{R}(r)/{O}_{R}(r)}]-{\alpha }_{m}({\lambda }_{0},r)-{\alpha }_{m}({\lambda }_{R},r)}{1+{(\frac{{\lambda }_{0}}{{\lambda }_{R}})}^{{Å}_{\alpha }}} \tag{4}
$$

Here $N$ is the Raman scatterer number density, ${P}_{R}$ is the corrected Raman signal, ${\alpha }_{m}$ denotes molecular extinction, and $\hat{A}$is the assumed particle extinction Ångström exponent

Retrieval B - Aerosol backscatter coefficient and lidar ratio. The parallel and perpendicular components of the elastic signals are combined using the depolarisation calibration factor, ${C}_{\lambda }$ , to obtain the total elastic signal, ${P}_{e}={P}_{\parallel }+{C}_{\lambda }{P}_{\perp }$. The aerosol backscatter coefficient is retrieved using the elastic and Raman signals, the extinction profile, and the molecular reference profiles as demonstrated in (Ansmann et al., 1992).

$$
{\beta }_{p}({\lambda }_{0},r)={\beta }_{tot}({\lambda }_{0},{r}_{0})\frac{{P}_{el}(r)}{{Z({r}_{0}) P}_{R}(r)}\frac{{O}_{R}(r)}{{O}_{el}(r)}{N}_{R}(r)  exp[\int_{{r}_{0}}^{r} ({\alpha }_{tot}({\lambda }_{0},s)-{\alpha }_{tot}({\lambda }_{R},s))\, ds]-{\beta }_{m,} \tag{5}
$$

where the total backscatter at the reference height, ${\beta }_{tot}({\lambda }_{0},{r}_{0})=(1+R){{ \beta }_{m}}_{ref}$, with $R$, as the backscatter ratio of particle to molecular. The lidar ratio then is calculated as the ratio of the aerosol extinction coefficient to the aerosol backscatter coefficient.

##### Klett–Fernald retrieval (Stage 02B).

At wavelengths without a corresponding Raman channel, the aerosol backscatter coefficient is retrieved using the elastic inversion method, the Klett-Fernald approach presented in (Klett, 1985).

Retrieval C - Elastic backscatter coefficient. The aerosol backscatter coefficient at 1064 nm is derived from the elastic range-corrected signal and molecular reference profiles using the Klett–Fernald method.

$$
X(z)={P}_{e}(z)expexp  [-2({S}_{p}-{S}_{m})\int_{{z}_{min}}^{z} {\beta }_{m}(z')\, dz'] \tag{6}
$$

$$
{\beta }_{p}(z)=\frac{X(z)}{X({z}_{0})/{B}_{0}-2{S}_{p}\int_{{z}_{0}}^{z} X(z')\, dz'}-{\beta }_{m}(z) \tag{7}
$$

where $z\le {z}_{0}$ and ${S}_{m}=8\pi /3 sr$ is the molecular lidar ratio. The retrieval requires an assumed aerosol lidar ratio and a reference height for the boundary condition. These parameters are defined by users in the retrieval configuration.

##### Depolarisation ratio retrieval (Stage 03)

The linear volume depolarisation ratio (${\delta }_{v}$) is calculated from the parallel and perpendicular components of the elastic signals using the depolarisation calibration factor. The resulting profile is normalised using the molecular depolarisation ratio at the reference height retrieved or assumed during the retrieval of backscatter coefficients in stage 02A or 02B.

Retrieval D - Linear particle depolarisation ratio. The linear particle depolarisation ratio (${\delta }_{p}$) is derived from the normalised ${\delta }_{v}$, aerosol backscatter coefficient, and molecular scattering parameters.

$$
{\delta }_{p}=\frac{(1+{\delta }_{m})\, {\delta }_{v}R-(1+{\delta }_{v})\, {\delta }_{m}}{(1+{\delta }_{m})R-(1+{\delta }_{v})},  R=1+\frac{{\beta }_{p}}{{\beta }_{m}} \tag{8}
$$

here ${\delta }_{m}$ is the molecular linear depolarisation ratio.

##### Data product generation (Stage 04)

The retrieved optical properties and associated reference heights are assembled into the L2a dataset and exported in NetCDF format. Vertical profiles of the retrieved optical properties are also generated and exported in PNG format for visual inspection.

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

The commands create and activate the environment, install EMERALD with its development dependencies, and check dependency consistency. Proceed to Quick start after the dependency check succeeds.

### Quick start

Run `python examples/synthetic_signal_uncertainty.py` from the checkout to try the synthetic example. For interactive quick looks, copy apps/qck\_maker.example.toml to apps/qck\_maker.toml, set the instrument options and input paths, and run emoral-quicklook in the activated environment.

## Python User Guide

### Configuration

EMERALD uses two configuration templates in the config directory: config\_preprocessor\_template.toml controls the raw-data preprocessing notebook, and config\_channel\_parameters\_template.xlsx defines the instrument channel mapping. Copy the TOML template, edit the copy, and set CONFIG\_FILE in Preprocessor notebook to its path. Select the corresponding channel workbook and worksheet in the TOML file.

The TOML file is organized into three sections. Use lowercase true/false for Boolean options, quoted strings for paths and times, and square brackets for lists. Single-quoted Windows paths permit ordinary backslashes.

[inputs] identifies raw and dark acquisitions, campaign and date selection, the radiosonde directory, instrument workbooks and worksheets, and the maximum range in metres. USE\_CAMPAIGN\_SETTINGS\_TABLE selects workbook-based campaign paths or manual campaign selection. USE\_TIME\_SELECTION\_TABLE selects workbook intervals or START\_TIME and END\_TIME (YYYY-MM-DD HH:MM:SS). CHANNEL\_IDS overrides the default ALL\_CHANNEL\_IDS when provided. The template also defines basic, fluorescence, UV, visible, IR and daytime channel groups.

[processing] controls preprocessing, raw-signal reading, vertical smoothing and its method, normalization, signal uncertainty, photon counting conversion to MHz, dead-time correction and diagnostic messages. MOLECULAR\_SOURCE selects model or sonde. ACQUISITION\_TIME\_S is the initial duration and can be updated from the header. SHOT\_COUNT\_MODE selects universal or per-file shots. Separate initial and later gluing switches and averaging options allow analog and photon-counting profiles to be combined at the selected stage. PROCESSING\_DAY\_HOURS configures the time-of-day exclusion filter.

[outputs] controls saving, overwriting, output and quicklook directories, single-channel tests, quicklook generation, and NetCDF compression. NETCDF\_COMPRESSION\_LEVEL accepts 0–9. The template enables saving and overwriting, so review OVERWRITE\_EXISTING before processing.

The channel workbook contains the config\_2024 worksheet and an additional Sheet2 worksheet as example and can be modified as needed. The TOML template selects config\_2024 through SYSTEM\_PARAMETERS\_SHEET. Set SYSTEM\_PARAMETERS\_FILE to the intended workbook (or OLD\_SYSTEM\_PARAMETERS\_FILE for the old system), and verify that the selected worksheet matches the instrument configuration.

| Field | Description |
| --- | --- |
| channel\_id | Integer index identifying a channel in the raw acquisition. |
| channel\_str | Channel identifier string used to distinguish wavelength, polarization and acquisition mode. |
| first\_bin | Channel-specific index used for first-bin alignment and trigger-delay correction. |
| mode | Acquisition mode in config\_2024: analog or photon\_counting. |

Check channel IDs and names against the selected instrument, confirm first-bin values against the applicable QA settings, and use the correct acquisition mode. Sheet2 has the first three columns only. Use the worksheet specified in the TOML configuration and update instrument-specific values before processing. The template paths and values are examples to adapt to the intended run.

### Input file specifications

The following table lists the measurement and supporting inputs used in the processing workflow.

**Table I1. Required and supporting EMERALD inputs**

| Input | Requirement and use |
| --- | --- |
| Raw EMORAL data | Mandatory. Contains the recorded channel signals and time series. |
| Channel-information CSV | Mandatory. Contains channel identifiers, names, zero-bin values, and correction parameters. |
| Radiosonde profile | Optional. Used to calculate wavelength-dependent molecular parameters; a standard atmosphere is used when unavailable. |
| Dark-test files | Optional/conditional. Support correction for electronic influence and atmospheric/background noise. |
| QA reports | Operational reference. Trigger-delay and related parameters should reflect the latest CARS quality-assurance results. |

Before processing, confirm that the selected channel-information file and instrument settings correspond to the raw acquisition. Supply optional inputs according to the intended retrieval and correction steps.

### Outputs

EMERALD exports datasets at different processing levels. Table 1 summarizes their sampling, dimensions and variables. The subsequent tables define the coordinates, signal fields, retrieval products, quality flags and filenames used to interpret these outputs.

**Table 1 EMERALD products level description, sampling and dimensions, and product variables**

| Product level | Sampling and dimensions | Product variables |
| --- | --- | --- |
| L0 | channel × altitude × time; | Lidar raw signal |
| L1a | Lidar profile series:<br>channel × altitude × time;<br>Molecular profile series: wavelength × altitude | Lidar signal, range-corrected signal, uncertainties when enabled, channel metadata, molecular atmosphere and optional sonde profiles |
| L1b | altitude × time × mode, where mode is analog or photon\_counting;<br>selected L1a fields are retained | Fluorescence backscatter coefficient, water-vapour mixing ratio or uncalibrated Raman ratio, random/systematic/combined uncertainties and quality flags |
| L2a | wavelength × altitude | Particle backscatter, particle extinction, lidar ratio, optional depolarization, uncertainties and quality flags |

The information on the coordinates and dimensions implemented in the data products is summarized in Table 2.

**Table 2 Dimension and coordinates assigned to the product datasets.**

| Name | Applies to | Definition | Units/representation |
| --- | --- | --- | --- |
| time | L0, L1a, L1b | Acquisition timestamp in UTC | Datetime coordinate |
| altitude | L0, L1a, L1b, L2a | Instrument-relative range in m a.g.l. | m |
| channel | L0, L1a; retained signal fields in L1b | Numeric detector-channel identifier | Integer label |
| channel\_str | L0, L1a; L1b | Human-readable channel label associated with channel | String label |
| wavelength | Molecular L1a fields and L2a | Molecular or nominal retrieval wavelength | nm |
| mode | L1b retrieval fields | Detection mode | analog, photon\_counting |

Use the coordinate definitions in Table 2 to interpret the dimensions and units of the variables in Tables 3–6. Availability depends on the processing level and selected workflow.

#### L1a core variables

The L1a schema pairs preprocessed signals with acquisition and detector metadata; they are summarized in Table 3.

**Table 3 Core L1a signal and acquisition variables**

| Variable | Dimensions | Units | Status | Definition |
| --- | --- | --- | --- | --- |
| lidar\_signal | channel × altitude × time | Detector-dependent: mV for analog channels and MHz for photon-counting channels | Required | Lidar signal after standard lidar preprocessed chains |
| range\_corrected\_signal | channel × altitude × time | a.u. | Required | lidar\_signal × altitude². |
| acquisition\_time | time | UTC | Required by the inelastic L1a builder; represented as a time coordinate in the raw converter | Acquisition of each lidar profile. |
| first\_bin | channel | Bin index | Raw-workflow output | First usable bin  (0 m) configured for each channel. |
| dead\_time | channel | ns | Raw-workflow output | Photon-counter dead time; NaN for analog channels. |

Additionally, the L1a products also contain atmospheric molecular variables and glued signals when applied, summarized in Table 4. The atmospheric and ancillary fields depend on the workflow, input sources, and enabled processing options.

**Table 4 L1a atmospheric and optional variables**

| Variable | Dimensions | Units | Status/definition |
| --- | --- | --- | --- |
| molecular\_scattering\_coefficient | wavelength × altitude | m-1 sr-1 | Molecular backscatter coefficient |
| molecular\_extinction\_coefficient | wavelength × altitude | m-1 | Molecular extinction coefficient |
| molecular\_transmission | wavelength × altitude | 1 | One-way molecular transmission |
| molecular\_lidar\_ratio | Scalar | sr | Molecular lidar ratio |
| molecular\_number\_density | altitude | molecules m-3 | Molecular nitrogen number density |
| temperature | altitude | K | Atmospheric temperature |
| pressure | altitude | Pa | Atmospheric pressure |
| attenuated\_molecular\_backscatter\_coefficient | wavelength × altitude | m-1 sr-1 | Attenuated molecular backscatter |
| sonde\_MR | altitude | g kg-1 | Optional radiosonde mixing ratio |
| sonde\_RELH | altitude | % | Optional radiosonde relative humidity. |
| glued\_signal, glued\_rcs and gluing diagnostics | Configuration-dependent | Signal-dependent | Optional analog/photon-counting gluing products |

Review the core signal and acquisition fields together with the optional atmospheric and glued fields when inspecting an L1a dataset.

#### L1b core variables

The L1b dataset retains available L1a signal, uncertainty, acquisition and molecular-atmosphere fields, then adds the variables listed in Table 5.

**Table 5 L1b inelastic retrieval variables**

| Variable | Dimensions | Units | Definition |
| --- | --- | --- | --- |
| fluorescence\_backscatter\_coefficient | altitude × time × mode | m-1 sr-1 | Retrieved fluorescence backscatter coefficient. |
| fluorescence\_backscatter\_random\_uncertainty | altitude × time × mode | m-1 sr-1 | Random standard uncertainty. |
| fluorescence\_backscatter\_systematic\_uncertainty | altitude × time × mode | m-1 sr-1 | Implemented systematic standard uncertainty. |
| fluorescence\_backscatter\_combined\_uncertainty | altitude × time × mode | m-1 sr-1 | Root-sum-square combination of random and systematic terms. |
| fluorescence\_backscatter\_quality\_flag | altitude × time × mode | 1 | Bitwise fluorescence quality flag. |
| water\_vapor\_mixing\_ratio | altitude × time × mode | g kg-1 if calibrated; otherwise 1 | Water-vapour mixing ratio when calibrated. Without calibration it is a differential-transmission-corrected Raman signal ratio. |
| water\_vapor\_mixing\_ratio\_random\_uncertainty | altitude × time × mode | Same as product | Random standard uncertainty. |
| water\_vapor\_mixing\_ratio\_systematic\_uncertainty | altitude × time × mode | Same as product | Implemented systematic standard uncertainty. |
| water\_vapor\_mixing\_ratio\_combined\_uncertainty | altitude × time × mode | Same as product | Root-sum-square combination of random and systematic terms. |
| water\_vapor\_mixing\_ratio\_quality\_flag | altitude × time × mode | 1 | Bitwise water-vapour quality flag. |

The L1b inelastic variables supplement the underlying L1a fields. Their availability depends on the chosen retrieval and calibration inputs.

#### L2a optical products

The exported variables describe the available optical retrievals and their diagnostics by wavelength.

**Table 6. L2a optical retrieval variables**

| Variable or family | Dimensions | Units | Definition/availability |
| --- | --- | --- | --- |
| particle\_backscatter\_m-1\_sr-1 | wavelength × altitude | m-1 sr-1 | Particle backscatter coefficient; available for Raman or elastic inversion |
| particle\_extinction\_m-1 | wavelength × altitude | m-1 | Raman particle extinction coefficient; Raman only |
| particle\_extinction\_uncertainty\_m-1 | wavelength × altitude | m-1 | Retrieval uncertainty associated with particle extinction |
| particle\_lidar\_ratio\_sr | wavelength × altitude | sr | Particle extinction-to-backscatter ratio where both quantities are valid |
| assumed\_particle\_lidar\_ratio\_sr | wavelength | sr | Assumed lidar ratio used by the elastic Klett–Fernald route |
| total\_backscatter\_m-1\_sr-1 | wavelength × altitude | m-1 sr-1 | Particle plus molecular backscatter; diagnostic field |
| volume\_depolarization\_ratio and volume\_depolarization\_corrected | wavelength × altitude | 1 | Input or normalized volume depolarization where enabled |
| particle\_depolarization\_ratio | wavelength × altitude | 1 | Retrieved particle depolarization where volume depolarization and required molecular inputs are available |
| quality\_flags | wavelength × altitude | 1 | Bitwise optical-retrieval quality flag |
| reference\_indices | wavelength × reference\_indices\_\_element | Index | Retrieval reference-window indices |

L2a applied quality-flag masks in the dataset products as supporting parameters to identify conditions that can affect the interpretation of individual altitude bins.

**Table 7. L2a optical retrieval quality-flag masks**

| Mask | Meaning |
| --- | --- |
| 1 | Non-finite input |
| 2 | Non-positive signal |
| 4 | Incomplete overlap |
| 8 | Cloud |
| 16 | Low signal-to-noise ratio |
| 32 | Invalid uncertainty |
| 64 | Unstable denominator |
| 128 | Outside retrieval region |

Multiple masks can be set for the same bin.

Consult the quality flags together with the retrieved values and uncertainties before using individual altitude bins in quantitative analysis.

#### File naming

Use these patterns to identify the producing workflow and processing level from the filename.

**Table 8. EMERALD output filename patterns**

| Product | Current naming pattern |
| --- | --- |
| L0 | L0Raw\_&lt;channel-tag&gt;\_&lt;file-type&gt;\_&lt;campaign&gt;\_&lt;start&gt;\_to\_&lt;end&gt;.nc |
| L1a | L1a\_&lt;channel-tag&gt;\_&lt;file-type&gt;\_&lt;campaign&gt;\_&lt;start&gt;\_to\_&lt;end&gt;.nc |
| L1b | L1b\_&lt;channel-tag&gt;\_inelastic\_&lt;campaign&gt;\_&lt;start&gt;\_to\_&lt;end&gt;.nc |
| Optical L2a | L2a\_all\_channels\_nrm\_&lt;campaign&gt;\_&lt;start&gt;\_to\_&lt;end&gt;.nc |

The products carry processing-level and workflow metadata. L2a additionally stores caller-supplied run metadata as JSON in the global run\_metadata\_json attribute.

## Examples

### Basic example

From the activated Python environment and repository root, run python examples/synthetic\_signal\_uncertainty.py. The script constructs nine in-memory profiles across ten range bins, calls \_inelastic\_products.add\_lidar\_signal\_uncertainties with temporal\_smoothing\_profiles=3, and prints an example absolute signal uncertainty. The example requires no measurement files. Run python -m pytest -q tests for the synthetic signal and optical uncertainty verification suite.

### Complete processing workflow

The current checkout provides three notebooks in notebooks/. Start JupyterLab from the installed EMERALD environment and select the Python (EMERALD) kernel. Run the setup and configuration cells first, then execute the processing stages in their documented order.

1. Preprocessor.ipynb — Set CONFIG\_FILE to a copy of config/config\_preprocessor\_template.toml, choose the channel workbook and acquisition interval, and inspect metadata. Run a single-channel test and quicklook if needed. Process the selected channels, apply the configured corrections, add molecular fields and optionally glue signals. Inspect time-coordinate continuity and save the L1a dataset.

2. WV-FLuo.ipynb — Configure the campaign and build or load the focused L1a dataset. Calculate fluorescence backscatter and water-vapour mixing ratio using the appropriate channel, molecular and calibration inputs. Assemble L1b, inspect QA and diagnostic quicklooks, and save the principal L1b output.

3. Optical.ipynb — Configure retrieval wavelengths, time selection, polarization channels and reference conditions. Inspect the dataset and check the mapping. Run the Raman or elastic retrieval, depolarization and uncertainty stages as applicable. Review quality flags and plots, then convert the products to an xarray dataset and optionally save NetCDF.

Quicklook Maker is available separately. Copy apps/qck\_maker.example.toml to apps/qck\_maker.toml, set local input paths and instrument settings, and launch emoral-quicklook. TESTING.md describes synthetic verification coverage and identifies raw decoding, notebook integration, plotting and disk export as requiring separate release verification.

## References

Ansmann, A., Wandinger, U., Riebesell, M., Weitkamp, C., & Michaelis, W. (1992). Independent measurement of extinction and backscatter profiles in cirrus clouds by using a combined Raman elastic-backscatter lidar. Applied Optics, 31(33), 7113. https://doi.org/10.1364/AO.31.007113

D’Amico, G., Amodeo, A., Mattis, I., Freudenthaler, V., & Pappalardo, G. (2016). EARLINET Single Calculus Chain – technical – Part 1: Pre-processing of raw lidar data. Atmospheric Measurement Techniques, 9, 491–507. https://doi.org/10.5194/amt-9-491-2016

JCGM. (2008). Evaluation of measurement data – Guide to the expression of uncertainty in measurement / Évaluation des données de mesure – Guide pour l’expression de l’incertitude de mesure. https://www.bipm.org

Klett, J. D. (1985). Lidar inversion with variable backscatter/extinction ratios. Applied Optics, 24(11), 1638. https://doi.org/10.1364/ao.24.001638

Stachlewska, I. S., Costa-Surós, M., & Althausen, D. (2017). Raman lidar water vapor profiling over Warsaw, Poland. Atmospheric Research, 194, 258–267. https://doi.org/10.1016/j.atmosres.2017.05.004

Whiteman, D. N., Demoz, B., Di Girolamo, P., Comer, J., Veselovskii, I., Evans, K., Wang, Z., Sabatino, D., Schwemmer, G., Gentry, B., Lin, R. F., Behrendt, A., Wulfmeyer, V., Browell, E., Ferrare, R., Ismail, S., & Wang, J. (2006). Raman lidar measurements during the International H2O Project. Part II: Case studies. Journal of Atmospheric and Oceanic Technology, 23(2), 170–183. https://doi.org/10.1175/JTECH1839.1

### Terminology

| Term | Meaning |
| --- | --- |
| ACTRIS | Aerosol, Clouds and Trace Gases Research Infrastructure. |
| ATLAS | AuTomated Lidar Quality Analysis Software developed by CARS. |
| CARS | Center of Aerosol Remote Sensing. |
| ELPP | Preprocessing module within the SCC context described in the drafts. |
| EMORAL | European Space Agency Mobile Raman Lidar. |
| EMERALD | Expandable Module for Rapid Analysis of Lidar Data. |
| SCC | Single Calculus Chain, the EARLINET automatic lidar-analysis system. |
| WVMR | Water-vapor mixing ratio. |

## Citation

When citing EMERALD, identify the software as EMERALD (Expandable Module for Rapid Analysis of Lidar Data) and record the Git tag or commit used. Use the author list, year and persistent identifier from the published release or software paper when available. The project materials reviewed for this manual do not supply a confirmed release DOI.

## Changelog

Manual revision 1.1 reorganizes the documentation, adds checkout-based setup instructions and examples, and identifies Python interfaces. Software versions are tracked separately through Git tags.

## License

The repository identifies the original EMERALD materials as GNU General Public License version 3 only. See EMERALD-public-release/LICENCE.txt for the license text and the README’s third-party code section for the status of bundled LicelReader and planned FFT filtering integration.
