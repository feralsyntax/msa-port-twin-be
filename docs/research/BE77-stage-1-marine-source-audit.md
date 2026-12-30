# BE77 — Stage 1 Marine Source Audit and Characterisation

**Project:** MSA Port Twin — Port of Mombasa  
**Stage:** Stage 1 — Audit and characterise downloaded data  
**Status:** Audit consolidation complete  
**Scope:** Existing marine observations, gridded products, satellite imagery, bathymetric references and supporting research  
**Code changes:** None  
**Source-data changes:** None  

---

## 1. Purpose and scope

This document consolidates the Stage 1 investigation of the marine datasets collected for the MSA Port Twin project.

Stage 1 establishes what data is available, its provenance, temporal and spatial coverage, coordinate systems, resolution, variables, units, quality characteristics, limitations and outstanding data gaps.

It is an evidence and source-characterisation exercise. It does not establish that the available sources are suitable for a particular bathymetric retrieval method, hydrodynamic model or machine-learning training dataset.

The audit covers:

- UHSLC Mombasa tide-gauge observations.
- Copernicus Marine GLORYS daily and hourly products.
- GEBCO 2026 bathymetry and Type Identifier (TID) grid.
- Landsat Collection 2 Level-2 imagery and its existing quality assessment.
- KMFRI's published Mombasa satellite-derived bathymetry study.
- Existing synthetic shallow-water products and their distinction from observations.
- The available spatial and vertical reference information.

The audit reuses existing investigations and provenance records. It does not repeat source downloads, regenerate Landsat products or modify raw datasets.

## 2. Executive summary

The project has assembled several complementary sources, but they differ substantially in measurement type, spatial resolution, temporal coverage and evidential strength.

The principal findings are:

1. **UHSLC provides the strongest independent historical local water-level observation record.** Its hourly Mombasa record covers 17 June 1986 to 31 December 2024. All 263,399 valid observations in the current CSV match the 39 annual DAT archive files exactly.
2. **GLORYS provides regional ocean-state context, not harbour-scale observations.** The daily product covers 2020–2025 with 23 depth levels. The hourly product covers June 2022–December 2025 at one near-surface depth level. Their approximately 9 km horizontal spacing is too coarse to resolve Kilindini Channel and berth-scale processes.
3. **GEBCO 2026 provides regional bathymetric context, not verified harbour survey soundings.** Its nominal 15-arc-second grid is approximately 460 m locally. The BA666 assessment window contains a mixture of land, optical, singlebeam and gravity-derived or gravity-guided source classifications.
4. **Landsat has a substantial existing scene collection and documented pixel-quality assessment.** The final inventory contains 75 assessed scenes: 54 meeting the provisional clear-coverage threshold in both configured domains and 21 below it. Spatial overlap with GEBCO optical-source cells is strong, but overlap and clear observations do not establish bathymetric validity.
5. **KMFRI provides relevant local methodological precedent.** Its 2018 study used Landsat 8 and BA666 chart information for satellite-derived bathymetry in Mombasa. Its reported performance must not be transferred to the project's own imagery without independent validation.
6. **Vertical datum compatibility remains unresolved.** The existing Copernicus, GEBCO and local tide-gauge reference systems cannot yet be combined into a verified, consistent harbour water-level and seabed-depth reference.
7. **JICA provides historical port-planning context, not authoritative channel geometry or current bathymetry.** Its 2015 master plan illustrates the entrance channel, inner harbour and proposed facility layouts, but the inspected development-plan figures are not georeferenced hydrographic surveys.
8. **Authoritative harbour soundings are not currently evidenced in the inspected repository.** References to BA616 and BA666 exist, but chart files and chart-derived sounding datasets were not found.

**Overall conclusion:** Stage 1 has established the available source inventory and its principal strengths, limitations and gaps. The evidence supports regional context, historical tidal characterisation and exploratory research. It does not establish a validated, high-resolution bathymetric or hydrodynamic representation of Mombasa Port.

---

## 3. Source inventory

| Source | Data type | Temporal coverage | Principal role |
|---|---|---|---|
| UHSLC RQDS 101A | In-situ tide-gauge observations | 1986–2024 | Historical local sea-level reference |
| GLORYS daily | Gridded ocean analysis and forecast fields | 2020–2025 | Regional ocean-state context |
| GLORYS hourly | Gridded near-surface ocean fields | 2022–2025 | Higher-frequency regional context |
| GEBCO 2026 | Gridded global bathymetry and TID | Static release | Regional elevation and source context |
| Landsat Collection 2 Level-2 | Satellite surface reflectance and QA | Multiple acquisition dates | Optical observations and potential SDB research |
| KMFRI 2018 study | Published research | Study imagery acquired 10 April 2015 | Local SDB methodology and historical reference |
| JICA Mombasa Port Master Plan (2015) | Historical port-planning study and development-plan figures | Planning horizons through 2035 | Qualitative harbour layout and historical channel-planning context |
| Shallow-water solver outputs | Synthetic model-generated fields | Scenario-dependent | Physics-based synthetic experimentation |

These sources are not interchangeable. In particular, model-generated fields are not independent observations, satellite reflectance is not measured bathymetry, and a global bathymetric grid is not equivalent to a recent hydrographic survey.

## 4. UHSLC Mombasa tide-gauge observations

### 4.1 Source and station

**Provider:** University of Hawaii Sea Level Center (UHSLC)  
**Dataset:** Research Quality Data Set (RQDS), Indian Ocean, hourly  
**Station:** Mombasa  
**Station identifier:** 101A  
**GLOSS identifier:** 8  
**Source URL:** https://uhslc.soest.hawaii.edu/data/csv/rqds/indian/hourly/h101a.csv

The station is located approximately at 39.657°E, 4.070°S.

The current source CSV is:

`data/raw/observations/uhslc/h101a_rqds_hourly_current.csv`

Its provenance is recorded in:

`data/raw/observations/uhslc/h101a_rqds_hourly_current.provenance.json`

### 4.2 Format and temporal coverage

The CSV is headerless and contains five fields:

1. Year
2. Month
3. Day
4. Hour
5. Sea level

Timestamps are GMT. Sea level is expressed in millimetres.

| Property | Finding |
|---|---:|
| First observation | 17 June 1986, 10:00 UTC |
| Last observation | 31 December 2024, 23:00 UTC |
| Rows | 337,862 |
| Duplicate timestamps | 0 |
| Valid observations | 263,399 |
| Missing observations | 74,463 |
| Missing-data proportion | Approximately 22.0% |

The record is hourly, but it is not complete. Missing observations must be interpreted using the documented sentinel rather than as measured sea levels.

### 4.3 Missing values and quality

The current CSV represents missing observations with `-32767`.

The annual DAT archive represents missing observations with `9999`.

The missing-value interpretation was checked against UHSLC Research Quality NetCDF metadata and the annual archive.

The accompanying UHSLC quality document is:

`data/external/marine/reference_documents/uhslc/qa101a.dmt`

It was updated on 16 April 2019 and does not cover the entire current export.

The station history documents changes in instrumentation over time, including legacy float-based instruments, an encoder period and radar observations from 2006 onward. Instrument history and the station's benchmark documentation should remain part of any later uncertainty assessment.

### 4.4 Archive validation

The current CSV was compared against all 39 annual DAT files covering the available archive period.

| Validation metric | Result |
|---|---:|
| Annual files compared | 39 |
| Valid observations compared | 263,399 |
| Exact measurement matches | 263,399 |
| Measurement mismatches | 0 |
| Missing slots within current CSV coverage | 74,463 |
| Earlier archive missing slots before CSV coverage | 4,018 |

All valid observations agree exactly between the current CSV and the annual DAT archive.

The provenance also records a separate comparison against an older 2020–2024 CSV: 38,645 exact matches and 376 observations where the current export is 1 mm higher, among 39,021 comparable finite observations. The reason for these small differences remains unresolved. The current UHSLC export and validated annual DAT archive are the preferred source of record.

### 4.5 Vertical reference

The record is expressed relative to the station tide-staff zero. This is not automatically equivalent to local mean sea level, a national vertical datum or Admiralty Chart Datum.

The BODC/GLOSS station documentation records a benchmark relationship:

`TGZ = Admiralty Chart Datum - 0.942 m`

where TGZ is tide-gauge zero.

This relationship is valuable reference information, but its applicability to the specific observations, benchmark history and intended conversion period must be confirmed before using it for operational datum conversion.

### 4.6 Existing tidal-characterisation evidence

A simplified harmonic analysis of the Mombasa gauge record over 2014–2019 produced:

| Constituent | Fitted gauge amplitude | KMFRI published amplitude |
|---|---:|---:|
| M2 | 1.07405 m | 1.0457 m |
| S2 | 0.51445 m | 0.5129 m |
| N2 | 0.19450 m | 0.1923 m |
| K1 | 0.17407 m | 0.1928 m |
| O1 | 0.09584 m | 0.1145 m |
| K2 | 0.11212 m | 0.1393 m |

The fitted M2 and S2 amplitudes are close to the published local values. This supports the use of the gauge record for preliminary local tidal characterisation.

The fit is not a professional tidal prediction solution. It does not include the full corrections, constituent inference and uncertainty analysis expected of a formal tidal analysis.

### 4.7 Assessment

**Strengths**
- Long historical local record.
- Hourly sampling.
- Independent in-situ observations.
- Validated against the annual archive.
- Published local tidal characteristics provide an independent comparison.

**Limitations**
- Approximately 22% missing observations.
- Instrumentation and station history vary over time.
- The quality document does not cover the complete current export.
- Station zero is not itself Chart Datum.
- The benchmark relationship requires period-specific confirmation.

**Stage 1 finding:** A credible historical local sea-level source, with documented missing data and vertical-reference limitations.

---

## 5. Copernicus Marine GLORYS products

### 5.1 Source and spatial grid

The inspected products are Copernicus Marine global ocean physics products:

- Daily: `cmems_mod_glo_phy_my_0.083deg_P1D-m`
- Hourly: `cmems_mod_glo_phy_anfc_0.083deg_PT1H-m`

Both use a regional subset covering approximately:

| Coordinate | Extent |
|---|---:|
| Longitude | 39.0000°E to 40.4167°E |
| Latitude | 4.7500°S to 3.3333°S |
| Horizontal dimensions | 18 × 18 |
| Approximate horizontal spacing | 0.0833° (about 9 km locally) |

The horizontal grid is too coarse to represent narrow harbour channels, berth-scale circulation or detailed port geometry.

### 5.2 Daily product

Inspected file:

`cmems_mod_glo_phy_my_0.083deg_P1D-m_1798041654462.nc`

| Property | Finding |
|---|---|
| First timestamp | 1 January 2020 |
| Last timestamp | 31 December 2025 |
| Time steps | 2,192 |
| Horizontal dimensions | 18 × 18 |
| Depth levels | 23 |
| Shallowest depth coordinate | Approximately 0.494 m |
| Deepest depth coordinate | Approximately 109.729 m |

Variables:

| Variable | Description | Units |
|---|---|---|
| `bottomT` | Sea-floor potential temperature | degrees C |
| `mlotst` | Density ocean mixed-layer thickness | m |
| `siconc` | Sea-ice concentration | 1 |
| `sithick` | Sea-ice thickness | m |
| `so` | Salinity | 1e-3 |
| `thetao` | Temperature | degrees C |
| `uo` | Eastward velocity | m/s |
| `vo` | Northward velocity | m/s |
| `zos` | Sea-surface height | m |
| `usi` | Sea-ice eastward velocity | m/s |
| `vsi` | Sea-ice northward velocity | m/s |

The daily product contains three-dimensional ocean fields for the 23 depth coordinates and several two-dimensional surface or column fields.

The timestamp count corresponds to the full daily calendar interval. A separate missing-value and spatial-validity assessment is still required before assuming every grid cell and variable is populated throughout the period.

### 5.3 Hourly product

Inspected file:

`cmems_mod_glo_phy_anfc_0.083deg_PT1H-m_1798042037063.nc`

| Property | Finding |
|---|---|
| First timestamp | 1 June 2022, 00:00 |
| Last timestamp | 31 December 2025, 12:00 |
| Time steps | 31,429 |
| Horizontal dimensions | 18 × 18 |
| Depth levels | 1 |
| Depth coordinate | Approximately 0.494 m |

Variables:

| Variable | Description | Units |
|---|---|---|
| `so` | Sea-surface salinity | 1e-3 |
| `thetao` | Sea-surface temperature | degrees C |
| `uo` | Eastward surface velocity | m/s |
| `vo` | Northward surface velocity | m/s |
| `zos` | Sea-surface height | m |

The hourly file contains a single near-surface depth level. It should not be treated as a vertically resolved hourly water-column dataset.

### 5.4 Temporal and spatial limitations

The daily product provides a continuous calendar-sized timestamp sequence by count, while the hourly product's timestamps extend from June 2022 to the end of December 2025. Exact interval continuity and data-value completeness should be checked independently if these products are later used for time-series training.

The approximately 9 km horizontal grid cannot resolve the port's narrow channels and harbour features.

### 5.5 Existing sea-surface-height assessment

The earlier BE52 investigation assessed the hourly GLORYS `zos` field against Mombasa tidal characteristics.

Its simplified harmonic analysis found very small fitted M2 and S2 amplitudes relative to the local tide-gauge record.

The existing GLO12 `zos` field must therefore not be treated as a substitute for local astronomical tidal prediction.

A separate Copernicus merged sea-level product that includes ocean and load tide contributions was identified as a candidate for later evaluation. It was not downloaded or validated as part of this audit.

### 5.6 Assessment

**Strengths**
- Broad regional ocean-state coverage.
- Daily three-dimensional fields.
- Hourly near-surface fields.
- Multiple physical variables and multi-year temporal coverage.

**Limitations**
- Approximately 9 km horizontal resolution.
- Hourly product contains only one near-surface depth.
- Regional model output is not an in-situ harbour observation.
- Existing GLO12 `zos` does not reproduce the local astronomical tidal signal.
- Vertical reference compatibility with local gauge and bathymetry remains unresolved.
- Timestamp continuity does not by itself prove spatial or variable-level data completeness.

**Stage 1 finding:** Useful regional ocean-state context, not a direct harbour-scale hydrodynamic or local tidal reference.

---

## 6. GEBCO 2026 bathymetry and Type Identifier

### 6.1 Source files

Raw files:

- `data/raw/gebco/gebco_2026_mombasa_extended.nc`
- `data/raw/gebco/gebco_2026_mombasa_extended_tid.nc`

Provenance:

`data/raw/gebco/gebco_2026_mombasa_extended.provenance.json`

**Provider:** General Bathymetric Chart of the Oceans (GEBCO)  
**Release:** GEBCO_2026  
**Retrieved:** 5 November 2026

### 6.2 Regional grid

The regional subset has:

| Property | Finding |
|---|---:|
| West | 38.99°E |
| East | 41.01°E |
| South | 5.01°S |
| North | 2.99°S |
| Grid dimensions | 484 × 484 |
| Nominal grid spacing | 15 arc-seconds |
| Approximate local spacing | 460–463 m |

The grid includes land and seabed elevations.

Its horizontal coordinate reference is WGS84 / EPSG:4326. The elevation variable is in metres and is described as elevation relative to mean sea level.

GEBCO is a global compilation of bathymetric sources. Its nominal grid spacing must not be confused with the resolution or accuracy of the underlying source measurements.

### 6.3 BA666 port-window assessment

The spatial assessment used the published BA666 chart-window bounds:

| Boundary | Coordinate |
|---|---:|
| West | 39.5947°E |
| East | 39.7187°E |
| South | 4.1052°S |
| North | 4.0317°S |

These bounds define the audit window. They do not define the exact geometry of the navigable channel or provide chart soundings.

Within the window, the GEBCO grid contains 493 cells (17 × 29).

### 6.4 TID distribution

The complete window contains:

| TID | Source classification | Cells | Share of all cells |
|---:|---|---:|---:|
| 0 | Land | 319 | 64.71% |
| 10 | Singlebeam | 2 | 0.41% |
| 16 | Optical | 50 | 10.14% |
| 40 | Predicted from satellite-derived gravity | 87 | 17.65% |
| 44 | Sounding constrained by satellite-derived gravity guidance | 35 | 7.10% |
| | **Total** | **493** | **100%** |

There are 174 non-land cells.

Among those water cells:
- TID 10: 2 (1.15%).
- TID 16: 50 (28.74%).
- TID 40: 87 (50.00%).
- TID 44: 35 (20.11%).

No TID 11 multibeam or TID 14 ENC-sounding cells were identified in this window.

TID 44 should not be interpreted as a direct recent sounding at every cell. TID codes describe source provenance, not a cell-level accuracy guarantee.

### 6.5 Optical-source cells and Landsat overlap

The 50 TID16 cells were assessed against the 54 Landsat scenes in the final within-threshold collection.

The centre-point assessment found at least one clear observation for every TID16 cell.

A subsequent full-cell footprint assessment evaluated 2,700 cell-scene combinations:

- Eligible Landsat scenes: 54.
- GEBCO TID16 cells: 50.
- Cell-scene records: 2,700.
- Cells with any scene footprint: 50.
- Cells with valid observations: 50.
- Cells with clear observations: 50.
- Cells with at least 10 scenes having at least 50% clear pixels: 50.

The full-cell assessment measures valid and clear Landsat pixel coverage within each GEBCO cell footprint using the existing Landsat quality logic.

It establishes spatial and temporal observation overlap. It does not establish that the pixels are water, that the seabed is optically visible, or that the GEBCO elevations are accurate bathymetric labels.

The supplementary assessment CSVs were written to `/tmp` and were not promoted to permanent repository outputs.

### 6.6 Vertical-reference metadata

The GEBCO elevation variable describes height relative to mean sea level.

However, the inspected file's global `geospatial_bounds_vertical_crs` attribute declares EPSG:5831, which identifies Instantaneous Water Level depth. This does not align straightforwardly with the elevation variable's stated mean-sea-level height reference.

The prepared Mombasa bathymetry metadata also repeats EPSG:5831 as a vertical CRS declaration.

This inconsistency remains unresolved. The horizontal CRS and the vertical reference must not be conflated.

No vertical correction or datum transformation was applied during Stage 1.

### 6.7 Projected bathymetry grids and spatial coverage

The repository contains projected GEBCO-derived grids prepared for the approaches and port-operations domains:

| Prepared grid | Target spacing | Grid dimensions | Target cells | Cells with source coverage | Coverage |
|---|---:|---:|---:|---:|---:|
| Approaches | 250 m | 199 × 131 | 26,069 | 15,562 | 59.7% |
| Port operations | 100 m | 74 × 130 | 9,620 | 3,356 | 34.9% |

The projected grids use UTM Zone 37S / EPSG:32737. Their target spacing is a preparation-grid parameter, not the resolution of the original GEBCO observations. The underlying GEBCO source remains approximately 460–463 m at Mombasa.

The approaches grid contains source-covered TID cells classified as:
- TID 10: 2,330 cells.
- TID 14: 631 cells.
- TID 16: 1,275 cells.
- TID 40: 10,377 cells.
- TID 44: 949 cells.

The port-operations grid contains:
- TID 10: 14 cells.
- TID 16: 926 cells.
- TID 40: 1,698 cells.
- TID 44: 718 cells.

These are counts on the prepared target grids, not independent source soundings. The approaches grid's TID 14 cells do not contradict the absence of TID 14 in the smaller BA666 chart-window assessment; the spatial extents differ.

The preparation workflow linearly interpolates elevation, uses nearest-neighbour assignment for TID, and does not extrapolate beyond source coverage. A source-coverage mask records where values are supported by the source grid. Resampling does not recover sub-grid bathymetric detail absent from GEBCO.

The shallow-water domain preparation uses source coverage, finite positive-down depth and a largest four-neighbour connected-component selection to construct a computational water domain. This connected component is not a surveyed shoreline, navigable-channel polygon, berth boundary or validated channel mask.

No vertical correction is applied during this preparation. The source vertical-reference metadata is retained, including the unresolved EPSG:5831 inconsistency described above.

**Stage 1 finding:** The projected grids provide partial, source-traceable regional bathymetric coverage for the configured domains. Their 100 m and 250 m target spacing must not be represented as equivalent source resolution or as evidence of channel-scale bathymetric accuracy.

### 6.8 Assessment

**Strengths**
- Broad regional bathymetric coverage.
- Published source-provenance classification through TID.
- Useful for regional context and exploratory visualisation.
- Optical-source cells overlap well with the existing Landsat collection.

**Limitations**
- Approximately 460 m nominal local grid spacing.
- Mixed source provenance.
- Most non-land cells in the BA666 window are gravity-predicted or gravity-guided.
- No multibeam or ENC-sounding TID cells in the assessed window.
- TID does not provide cell-level uncertainty or accuracy.
- Vertical metadata inconsistency remains unresolved.
- Not a navigation-grade hydrographic survey.

**Stage 1 finding:** Useful regional bathymetric context and provenance evidence, but not verified harbour bathymetry.

---

## 7. Landsat Collection 2 Level-2 imagery

### 7.1 Source collection

The local source collection is organised under:

`~/Downloads/msa-port-twin-landsat/`

The final collection is divided into:

- `within-threshold/` — 54 scenes meeting the provisional 50% clear-coverage threshold in both configured domains.
- `below-threshold/` — 21 scenes failing that threshold in one or both domains.

Both groups are retained as source data. The distinction is a scene-selection result, not a claim that the below-threshold scenes contain no useful observations.

The final assessed inventory is 75 scenes.

An older Landsat assessment document records an initial count of 77 scenes and 154 scene-domain records. That count is superseded by the final 75-scene inventory and 150 final scene-domain quality records documented in the current provenance.

### 7.2 Prepared products and QA outputs

Prepared products:

- `data/processed/marine/landsat_prepared/`
- `data/processed/marine/landsat_below_threshold_prepared/`

Quality outputs:

- `data/processed/marine/landsat_quality/scene_inventory.csv`
- `data/processed/marine/landsat_quality/scene_quality.csv`
- `data/processed/marine/landsat_quality/spatial_coverage.csv`
- `data/processed/marine/landsat_quality/spatial_coverage_cells.csv`
- `data/processed/marine/landsat_quality/provenance.json`

The existing assessment uses native raster pixels without reprojection or resampling of pixel values.

### 7.3 Spectral and quality inputs

The assessment uses:

| Input | Role |
|---|---|
| SR_B2 | Blue surface reflectance |
| SR_B3 | Green surface reflectance |
| SR_B4 | Red surface reflectance |
| SR_B5 | Near-infrared surface reflectance |
| QA_PIXEL | Atmospheric and surface quality flags |
| QA_RADSAT | Radiometric saturation and terrain occlusion |
| MTL metadata | Scene metadata, including cloud cover |

Required reflectance bands must be unmasked, finite and non-zero. QA observations must be present, and the fill flag must be unset.

Clear coverage excludes:
- Dilated cloud.
- Cirrus.
- Cloud.
- Cloud shadow.
- Snow.
- Saturation in the four reflectance bands.
- Terrain occlusion.

QA_PIXEL bit 7 water classification is counted separately. It is not used to define clear coverage and is not an independently validated water mask.

### 7.4 Configured domains

**Approaches**
- West: 39.55°E
- East: 39.8517°E
- South: 4.3333°S
- North: 3.8812°S
- Target model resolution: 250 m

**Port operations**
- West: 39.5947°E
- East: 39.7187°E
- South: 4.1052°S
- North: 4.0317°S
- Target model resolution: 100 m

These are configured geographic domain bounds, not proof of navigable channel geometry.

The pixel-quality assessment uses the portion of each domain intersecting the scene raster footprint. It does not assume that every scene covers the complete configured domain.

### 7.5 Quality interpretation

The quality assessment distinguishes:
- Valid-data coverage.
- Clear coverage.
- Clear-water coverage.
- Scene-wide cloud-cover metadata.

A clear observation is not necessarily a clear-water observation. A QA water classification is not a bathymetric label.

The existing assessment does not evaluate:
- Water-column optical properties.
- Turbidity or suspended sediment effects.
- Glint.
- Bottom visibility.
- Bathymetric retrieval accuracy.
- Independent water classification accuracy.

### 7.6 Assessment

**Strengths**
- 75 assessed scenes across the configured domains.
- 54 scenes meet the provisional clear-coverage threshold in both domains.
- Pixel-level quality assessment uses Landsat QA layers.
- Existing prepared products and provenance are available.
- Strong spatial and temporal overlap with the 50 GEBCO TID16 cell footprints.

**Limitations**
- QA classifications are not independent ground truth.
- Clear coverage does not establish water classification or seabed visibility.
- Scene-wide cloud cover is not a substitute for domain-specific quality.
- The assessment does not establish bathymetric accuracy.
- The 10 × 10 scene-relative coverage bins are not a fixed geographic grid and cannot be directly compared as geographic cells between scenes.

**Stage 1 finding:** The Landsat collection is inventoried and quality-characterised. Its suitability for deriving bathymetry remains unestablished.

---

## 8. KMFRI Mombasa satellite-derived bathymetry study

### 8.1 Publication

Amon Kimeli et al. (2018), **“Satellite-derived bathymetry: A case study of Mombasa Port Channel and its approaches, Kenya,”** Western Indian Ocean Journal of Marine Science, Volume 17, Issue 2, pages 93–102.

The study is directly relevant because it investigates satellite-derived bathymetry in the Mombasa Port Channel and its approaches.

### 8.2 Reported methodology

The study used:
- Landsat 8 imagery acquired on 10 April 2015.
- A blue/green band-ratio approach.
- Admiralty Chart 666, Edition 3, dated 30 May 2015.
- Chart depth reference associated with Kenyan Chart Datum / Lowest Astronomical Tide.

The paper discusses the effects of water clarity, turbidity, suspended matter, waves and optical properties on bathymetric retrieval.

It reports approximately:
- R² = 0.90.
- RMSE = 1.61 m.
- Optical extinction depth of approximately 3 m.

These are results reported by that study, not performance estimates for the project's own Landsat scenes or future models.

### 8.3 Data availability implications

The exact 10 April 2015 study acquisition was not identified in the project's downloaded Landsat collection.

The paper is a secondary methodological and local-context reference. It is not itself a source of pixel-level bathymetric training data.

The study's chart reference does not mean the corresponding BA666 chart file or chart-derived soundings are held in this repository.

### 8.4 Assessment

**Strengths**
- Local Mombasa study area.
- Relevant published SDB methodology.
- Documents a historical comparison with chart information.
- Identifies important optical and environmental limitations.

**Limitations**
- Different imagery and acquisition conditions from the current collection.
- Published performance cannot be assumed to transfer.
- Study results are not independent validation of the project's future retrievals.
- The underlying chart and sounding data have not been established as available project assets.

**Stage 1 finding:** Important local research evidence and methodological precedent, but not a substitute for project-specific reference bathymetry.

---

## 9. JICA Mombasa Port Master Plan and historical channel-planning context

### 9.1 Source

The inspected document is:

`data/external/marine/reference_documents/jica/mombasa_port_master_plan_2015.pdf`

The relevant development-plan figures appear on the report's printed pages 29–36 (physical PDF pages 39–46). They include spatial-utilisation alternatives and successive facility-development plans extending through the 2030s.

### 9.2 Harbour and channel context

The report's narrative describes the Mombasa entrance channel's S-bend between Ras Serani and Ras Mzime. It reports:
- An inside bend radius of approximately 1,000 m.
- A restricted width of approximately 300 m at Florida Gap.
- A proposal to deepen the main channel to 16 m to accommodate larger vessels.

The report also describes an earlier dredging project to approximately -15.0 m Chart Datum as far as the new container terminal, with the stated objective of accommodating vessels up to 4,500 TEU. Its project history records the first phase of entrance-channel improvement works, including the navigational channel, turning basin and proposed berths 20–23, as commencing in February 2011 and completing in April 2012.

The report discusses further widening of entrance-channel bends for larger 6,000–6,500 TEU vessels as a recommendation requiring additional simulations. This must not be interpreted as evidence that the widening was subsequently implemented.

The inspected development-plan figures show the entrance channel, inner harbour and proposed facility layouts under different planning scenarios and years. They are useful qualitative spatial context for interpreting the report's planning narrative.

### 9.3 Interpretation and limitations

The figures are port-development plans, not standalone hydrographic charts or bathymetric surveys. The chart-style background has not been independently identified, georeferenced or validated for this project.

The figures do not provide a verified digital channel polygon, current channel boundaries, independently usable soundings, a validated bathymetric surface or evidence of present-day dredging status.

The historical planning dimensions and dredging statements are reported as JICA document evidence. They must not be treated as current surveyed conditions without independent confirmation.

Some dimensions appearing elsewhere in the report, including an access-channel length of 4,460 m, width of 230 m and depth references of -15.5 m or -13.5 m Chart Datum, concern the proposed Mbegani-Bagamoyo port in Tanzania. They are not Mombasa channel dimensions and are excluded from the Mombasa assessment.

### 9.4 Assessment

**Strengths**
- Provides historical planning context for the Mombasa entrance channel and inner harbour.
- Describes the S-bend, Florida Gap and historical channel-improvement planning.
- Illustrates the relationship between the channel, harbour and planned port facilities.
- Helps distinguish historical completed works from proposed development scenarios.

**Limitations**
- Not a current hydrographic survey or authoritative chart dataset.
- No verified georeferenced channel geometry was extracted.
- The chart-style figure background has not been independently validated.
- Proposed dimensions and future development scenarios do not establish present-day conditions.
- Does not resolve bathymetric accuracy, source coverage or vertical-datum compatibility.

**Stage 1 finding:** JICA is a useful historical planning and qualitative spatial-context source. It does not close the project's harbour bathymetric reference-data gap.

---

## 10. Synthetic shallow-water products

The repository contains synthetic shallow-water scenario products under:

`data/processed/marine/shallow_water/`

These include baseline and scenario variants involving tidal levels and wind conditions, with individual provenance JSON files.

They are generated through a shallow-water modelling workflow and represent synthetic or physics-generated fields.

They must be distinguished from:
- UHSLC in-situ tide-gauge observations.
- Copernicus gridded ocean analysis and forecast fields.
- GEBCO compiled bathymetry.
- Landsat satellite observations.

Synthetic fields can provide controlled scenarios and physics-based augmentation. Their presence does not establish that the model is calibrated against local harbour observations or that the fields reproduce actual channel-scale conditions.

The offshore inference dataset and existing prepared Mombasa training metadata also require their domain definitions to be respected. The previously inspected prepared Mombasa grid is located east of the port chart window and does not cover Mombasa Port or Kilindini Channel.

**Stage 1 finding:** Synthetic data is available as a separate model-generated source category. It must not be represented as independent measured marine data.

---

## 11. Coordinate systems, spatial resolution and vertical references

### 10.1 Horizontal references

The inspected source data includes geographic coordinates in WGS84 / EPSG:4326.

The marine-domain implementation also defines projected UTM Zone 37S / EPSG:32737 for local projected processing.

These coordinate systems serve different purposes:
- EPSG:4326 is used for geographic source coordinates and domain bounds.
- EPSG:32737 is used for projected local spatial operations and grid preparation.

Coordinate transformation does not increase the intrinsic spatial resolution or accuracy of a source dataset.

### 10.2 Spatial-resolution comparison

| Source | Approximate horizontal resolution | Local modelling implication |
|---|---:|---|
| GLORYS daily | 9 km | Regional ocean context |
| GLORYS hourly | 9 km | Regional near-surface context |
| GEBCO 2026 | 460–463 m | Regional bathymetric context |
| Landsat Level-2 | Approximately 30 m native multispectral pixels | Optical observations, subject to quality and water-column effects |
| Approaches configured grid | 250 m target | Prepared model-domain resolution |
| Port operations configured grid | 100 m target | Prepared model-domain resolution |

A prepared target grid can be finer than the source data used to populate it. That does not create new observational detail.

### 10.3 Vertical references

The Stage 1 investigation identified three important reference systems:

1. Copernicus `zos` is geoid-referenced sea-surface height.
2. GEBCO elevation is described as height relative to mean sea level, but its inspected metadata includes an inconsistent EPSG:5831 vertical CRS declaration.
3. UHSLC sea level is referenced to station tide-gauge zero, with a documented relationship to Admiralty Chart Datum.

No verified complete transformation has been established between the Copernicus, GEBCO and local Mombasa references.

Consequently, the datasets must not be combined vertically using an assumed or arbitrary offset.

---

## 12. Outstanding data gaps and unresolved issues

The following gaps remain after Stage 1.

### 11.1 Harbour bathymetric reference data

No BA616 or BA666 chart files or chart-derived sounding datasets were found in the inspected `data` and `docs` repository paths.

The project currently lacks verified evidence of a high-resolution, authoritative harbour sounding dataset suitable for independent channel-scale bathymetric validation.

The BA666 geographic window used in the audit is not a substitute for the chart itself. The JICA 2015 master plan supplies historical channel-planning descriptions and development-plan illustrations, but it does not provide a validated georeferenced channel polygon or usable current hydrographic soundings.

### 11.2 Vertical datum transformation

The transformation between:
- GEBCO elevation reference.
- Copernicus geoid-referenced sea-surface height.
- Local Mombasa mean sea level.
- UHSLC station zero.
- Admiralty Chart Datum.

has not been fully established.

The EPSG:5831 GEBCO metadata inconsistency also requires resolution before treating the prepared bathymetry as vertically authoritative.

### 11.3 Bathymetric validation

There is no established independent project-specific bathymetric validation dataset for the current Landsat collection.

GEBCO TID16 optical cells and Landsat overlap provide a promising area for further investigation, but they do not constitute validated depth labels. The projected approaches and port-operations grids have partial source coverage (59.7% and 34.9%, respectively); their finer target spacing does not improve the intrinsic resolution of the approximately 460 m GEBCO source. The connected-component water-domain selection is computational, not a validated navigable-channel boundary.

### 11.4 Optical water discrimination

The existing Landsat quality assessment distinguishes clear pixels from pixels carrying the QA water classification.

It does not independently establish water extent, shallow-water status, bottom visibility or bathymetric suitability.

### 11.5 GLORYS data completeness and suitability

The inspected dimensions and timestamp ranges characterise the GLORYS products, but a complete variable-by-variable missing-data and valid-cell assessment has not been established in this consolidation.

The existing GLO12 spatial resolution and tidal limitations are already sufficient to rule out treating it as a direct harbour-scale source.

### 11.6 UHSLC reference history

The UHSLC archive validation is strong, but the older quality document does not cover the entire current export. The historical benchmark and instrumentation record should be checked before using the gauge for datum conversion or formal uncertainty claims.

### 11.7 Source consistency

The 376 one-millimetre differences between the current UHSLC export and the older 2020–2024 CSV remain unexplained. The current export nevertheless matches all valid annual DAT archive observations exactly.

---

## 13. Consolidated source assessment

| Source | Stage 1 conclusion | Main limitation |
|---|---|---|
| UHSLC Mombasa | Strong historical local observation source | Missing data and station-zero reference |
| GLORYS daily | Regional ocean-state context | Approximately 9 km grid |
| GLORYS hourly | Higher-frequency regional surface context | Approximately 9 km grid and one depth level |
| GEBCO 2026 | Regional bathymetric context | Coarse grid and mixed source provenance |
| Landsat Level-2 | Quality-characterised optical observations | No established bathymetric ground truth |
| KMFRI study | Local methodological precedent | Results do not transfer automatically |
| JICA 2015 master plan | Historical channel-planning and port-layout context | Development plans are not current channel geometry or hydrographic surveys |
| Shallow-water scenarios | Synthetic physics-based fields | Not independent observations |

### Overall interpretation

The sources provide complementary information but do not yet form a vertically consistent, independently validated, harbour-scale observation dataset. JICA adds historical planning context for the entrance channel and inner harbour, while the projected GEBCO grids provide only partial resampled coverage and do not establish navigable-channel geometry or harbour-scale bathymetric accuracy.

The most important distinction is between:
- **Observed data:** local tide-gauge measurements and satellite observations.
- **Compiled or modelled products:** GEBCO and GLORYS.
- **Published evidence:** KMFRI methodology and reported results.
- **Synthetic products:** shallow-water scenario outputs.

Their different roles and limitations must be retained in all later modelling and dataset preparation.

---

## 14. Stage 1 completion decision

The original Stage 1 objective was to audit and characterise the downloaded data, not to develop a bathymetric retrieval method or construct a training dataset.

The following work is complete:

- UHSLC station identity, temporal coverage, sampling, units, missing values, reference level and archive validation.
- GLORYS daily and hourly product dimensions, temporal ranges, spatial coverage, depth coordinates and variables.
- KMFRI local SDB study and its methodology, chart reference and reported limitations.
- Landsat source inventory, pixel-quality assessment, scene-selection status and spatial coverage.
- GEBCO grid dimensions, geographic coverage, resolution, elevation characteristics and TID source classifications.
- Projected GEBCO-derived approaches and port-operations grid coverage, interpolation behaviour, source-coverage masks and computational water-domain limitations.
- Supplementary spatial overlap assessment between GEBCO TID16 cells and the existing Landsat scene collection.
- JICA historical channel-planning narrative and development-plan figure inspection, including the distinction between historical works and proposed development.
- Identification of major source compatibility issues and outstanding data gaps.

The following activities are explicitly outside the completed Stage 1 scope:
- Spectral water discrimination using NDWI or MNDWI.
- Bathymetric retrieval experiments.
- Optical-depth suitability assessment.
- Selection or calibration of an SDB algorithm.
- Construction of bathymetric training labels.
- Integration of source datasets into a new training dataset.
- Model training or validation.

**Stage 1 decision: COMPLETE.**

The remaining gaps are recorded as findings for subsequent work. They include the absence of verified current harbour soundings and channel geometry, unresolved vertical-datum transformations, partial GEBCO source coverage, and the untested suitability of Landsat observations for bathymetric retrieval. The JICA planning figures do not remove these gaps. They do not require repeating the Stage 1 inventory and characterisation exercise.

Stage 2 should begin with a separate scope and should explicitly address the scientific suitability of the available sources, optical water discrimination, bathymetric reference availability, datum compatibility and training-data construction.

---

## 15. References and supporting project evidence

### Project evidence

1. `docs/research/BE52-marine-data-audit.md` — tide, domain, resolution, provenance and vertical datum investigation.
2. `docs/research/BE77-landsat-quality-assessment.md` — Landsat pixel-quality assessment methodology and limitations.
3. `data/raw/observations/uhslc/h101a_rqds_hourly_current.provenance.json` — UHSLC retrieval, format, coverage and annual archive validation.
4. `data/raw/gebco/gebco_2026_mombasa_extended.provenance.json` — GEBCO release and regional subset provenance.
5. `data/raw/copernicus/mombasa_reanalysis_2020_2025_manifest.csv` — Copernicus daily retrieval manifest.
6. `data/processed/marine/landsat_quality/provenance.json` — Landsat quality assessment provenance.
7. `data/processed/marine/bathymetry/` — prepared GEBCO bathymetry provenance.
8. `data/processed/marine/shallow_water/` — synthetic shallow-water scenario provenance.
9. `data/processed/marine/bathymetry/approaches_gebco_2026_utm37s_250m.nc` — projected approaches bathymetry grid and source-coverage information.
10. `data/processed/marine/bathymetry/port_operations_gebco_2026_utm37s_100m.nc` — projected port-operations bathymetry grid and source-coverage information.
11. `port_twin_app/services/marine_data/preparation/projected_bathymetry.py` — projected bathymetry interpolation, TID assignment and source-coverage handling.
12. `port_twin_app/services/marine_data/shallow_water/domain.py` — computational shallow-water domain construction and connected-component selection.
13. `port_twin_app/tests/test_projected_bathymetry.py` and `port_twin_app/tests/test_shallow_water_domain.py` — projected bathymetry and computational-domain behaviour tests.
14. `data/external/marine/reference_documents/jica/mombasa_port_master_plan_2015.pdf` — historical Mombasa port-planning narrative and development-plan figures.

### External references

1. **GEBCO Bathymetric Compilation Group (2026)** — [The GEBCO_2026 Grid](https://www.gebco.net/data-products-gridded-bathymetry-data/gebco2026-grid).
2. **Copernicus Marine Service** — [Global Ocean Physics Analysis and Forecast](https://data.marine.copernicus.eu/product/GLOBAL_ANALYSISFORECAST_PHY_001_024/services).
3. **Copernicus Marine Service** — [Product Quality Information Documents](https://documentation.marine.copernicus.eu/).
4. **UHSLC** — [Research Quality Data System](https://uhslc.soest.hawaii.edu/data/).
5. **BODC / GLOSS** — [Mombasa Station Information Sheet](https://www.bodc.ac.uk/resources/inventories/gloss_handbook/stations/8/).
6. **BODC** — [Mombasa Site History](https://www.bodc.ac.uk/data/documents/nodb/57529/).
7. **IOC Sea Level Monitoring** — [Mombasa Station Details](https://www.ioc-sealevelmonitoring.org/ssc/stationdetails.php?id=SSC-momb).
8. **Kimeli et al. (2018)** — “Satellite-derived bathymetry: A case study of Mombasa Port Channel and its approaches, Kenya,” Western Indian Ocean Journal of Marine Science, 17(2), 93–102.
9. **EPSG** — [EPSG:5831 — Instantaneous Water Level depth](https://epsg.io/5831).

