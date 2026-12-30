# BE77 Stage 4 — Marine Dataset Validation

**Project:** Port of Mombasa Hydro-Dynamic Channel & Marine Vessel Queueing Twin  
**Stage:** 4 — Dataset Validation  
**Validation status:** Completed  
**Checks assessed:** 25 of 25  
**Overall outcome:** PASS WITH WARNINGS  
**Validation scope:** Seven assembled marine data products  
**Report classification:** Research and experimental modelling dataset validation

---

## 1. Executive summary

Stage 4 assessed the structural integrity, metadata, temporal coverage, spatial compatibility, numerical values, internal consistency and cross-source suitability of the seven assembled marine data products.

All 25 planned checks were assessed. No confirmed dataset corruption, structural failure or internal array-consistency defect was identified that requires modification of the assembled products.

The validation supports using the assembled collection as a research and experimental modelling dataset, subject to the limitations documented in this report.

It does **not** establish that the collection is ready to support validated, observation-grounded harbour-scale predictions. In particular:

- GLORYS and ERA5 have regional grid resolutions that cannot resolve harbour channels, berths or narrow coastal features.
- The tide-gauge record has substantial missing periods, including long outages, and its vertical reference has not been reconciled with the bathymetric or simulation reference.
- Landsat observations are temporally sparse, and the exact reflectance scaling provenance requires confirmation.
- Shallow-water simulations are internally consistent but have not been independently validated against observations.
- Predictive performance, generalisation and operational reliability were outside this stage's scope.

No assembled NetCDF product was modified during validation.

## 2. Scope and validation approach

The validation covered these seven assembled products:

1. `marine_static_spatial.nc`
2. `marine_glorys_daily.nc`
3. `marine_glorys_hourly.nc`
4. `marine_uhslc_observations.nc`
5. `marine_landsat_quarterly.nc`
6. `marine_era5_daily.nc`
7. `marine_shallow_water_scenarios.nc`

Five work packages were used:

| Work package | Checks | Scope |
|---|---:|---|
| 4.1 Structural and metadata integrity | 5 | File readability, structure, coordinates, CRS, metadata and storage encoding |
| 4.2 Temporal coverage and quality | 5 | Cadence, continuity, missing values, temporal overlap and observation gaps |
| 4.3 Spatial integrity and compatibility | 5 | Extents, grid resolution, masks, CRS transformation and coordinate validity |
| 4.4 Variable-level and physical plausibility | 5 | Numeric ranges, non-finite values, simulation masks, volume accounting, reflectance and band consistency |
| 4.5 Cross-source consistency and modelling suitability | 5 | Bathymetry lineage, resolution suitability, tide-gauge comparison, wind forcing and overall suitability |
| **Total** | **25** | |

Outcomes use the following meanings:

- **PASS:** The tested property was supported by the available evidence.
- **WARNING:** A limitation or unresolved issue affects interpretation or downstream use, but does not establish a dataset defect.
- **FAIL:** A confirmed defect prevents acceptance of the tested property.
- **NOT ASSESSED:** The question requires evidence or evaluation outside the scope or available inputs of this stage.

A PASS is limited to the property actually tested. It is not a general guarantee of source accuracy, physical correctness or predictive performance.

## 3. Work package results

### 3.1 Structural and metadata integrity — 4.1

**Outcome: PASS with metadata and storage warnings.**

All seven assembled products were present and opened successfully with their expected broad structures, dimensions and variables.

Coordinate integrity checks found finite, correctly ordered coordinate axes across the products. The geographic and projected coordinates were consistent with their declared coordinate systems and axis orientations.

The products retained their expected CRS and physical units where applicable. GLORYS and ERA5 retained their regular geographic grids; projected local products used EPSG:32737. The static spatial product retained its projection metadata and spatial grid mapping.

Storage inspection found expected floating-point representations, fill values and compression/chunking for the principal numerical products. No unexpected scale-factor or offset encoding was identified.

Warnings:

- Some Landsat reflectance metadata describes units as source surface-reflectance units without sufficiently precise scale provenance.
- Some custom supporting variables do not have complete CF standard-name or units metadata; categorical and boolean variables do not necessarily require physical units.
- The shallow-water product lacks explicit CF grid-mapping references on its spatial fields, limiting interoperability with software that relies on those references.
- Tide-gauge sea-level data is stored in a single large chunk, which may be inefficient for partial time-range access.

These findings concern metadata completeness and access efficiency, not confirmed corruption.

### 3.2 Temporal coverage and quality — 4.2

**Outcome: PASS with coverage and missing-data warnings.**

Regular time axes were continuous and had the expected cadence:

| Product | Coverage | Cadence / observation structure |
|---|---|---|
| GLORYS daily | 2020-01-01 to 2025-12-31 | 2,192 consecutive daily records |
| GLORYS hourly | 2022-06-01 to 2025-12-31 12:00 | 31,429 consecutive hourly records |
| UHSLC tide gauge | 1986-06-17 10:00 to 2024-12-31 23:00 | 337,862 hourly timestamps |
| ERA5 daily | 2020-01-01 to 2025-12-31 | 2,192 consecutive daily records |
| Shallow-water scenarios | 0 to 43,200 elapsed seconds | 13 outputs per scenario, hourly |
| Landsat quarterly | 14 available quarter labels | Sparse quarterly observations |

No timestamp cadence defects or unexplained timestamp discontinuities were identified in the regular time axes.

The daily GLORYS and ERA5 products cover the full 2020–2025 period. The hourly GLORYS product starts in June 2022, so it must not be treated as a complete hourly record from 2020.

The four principal observational and forcing sources—daily GLORYS, hourly GLORYS, UHSLC and ERA5—share a common period from 2022-06-01 through 2024-12-31. Timestamp overlap does not imply equivalent spatial resolution, measurement semantics or temporal aggregation.

**Missing-data findings**

- UHSLC contains 74,463 flagged missing observations out of 337,862 timestamps, approximately 22.04%. The missing flag agrees with the sea-level fill sentinel.
- The tide-gauge record contains 373 contiguous missing runs. The longest is approximately 2.47 years, from 2004-02-17 to 2006-08-06. Other substantial outages include 2010–2011 and approximately six months during 2020.
- These outages materially limit the continuity of observational comparison, particularly during parts of the shared 2020–2024 period.
- Landsat contains 14 available quarterly composites per spatial group, with identical quarter labels for approaches and port operations. Several quarters are absent. Missing quarters were preserved rather than fabricated or interpolated.
- Landsat observation-count coverage is broad across the stored rasters, but the percentage of pixels with observations uses the full raster as its denominator. It does not prove uniform coverage of eligible water pixels.
- ERA5 u10 and v10 contain no missing values.
- GLORYS missingness is spatially structured. At the 12 approximate nearest static-grid locations classified as connected computational water, the sampled surface fields were complete. Deeper GLORYS levels have progressively more restricted spatial availability.
- GLORYS sea-ice variables are entirely missing. These variables are unavailable and not relevant to the Mombasa application; their absence is not evidence that the other GLORYS fields are corrupted.

The Landsat and tide-gauge gaps must remain explicit in downstream analysis. No gap filling or interpolation was performed during validation.

### 3.3 Spatial integrity and compatibility — 4.3

**Outcome: 4 PASS, 1 WARNING.**

The static local spatial grid uses EPSG:32737, a regular 250 m grid, with dimensions 199 northing by 131 easting.

Landsat uses EPSG:32737 at 30 m resolution. Its approaches and port-operations groups have separate grids and dimensions. Matching CRS does not make the grids pixel-aligned; any later combination requires explicit spatial alignment or aggregation.

GLORYS uses an approximately 0.0833-degree grid, equivalent to roughly 9.3 km near Mombasa. Only 20 of its 324 grid points fall within the static spatial extent. ERA5 uses an approximately 0.25-degree grid, equivalent to roughly 27.8 km, with only 2 of 81 grid points inside the static extent.

This is a significant scale mismatch for harbour-scale analysis. GLORYS and ERA5 are appropriate as regional oceanographic and atmospheric context or forcing sources, not as direct representations of individual berths or narrow harbour channels.

**Static spatial masks**

The static mask checks confirmed the expected logical relationships:

- Connected and disconnected water masks are subsets of source-supported water.
- Connected and disconnected water masks are disjoint.
- Together, they partition source-supported water.
- Land does not overlap preliminary water or unclassified cells.
- The spatial extent masks are nonempty.
- The port-operations extent is contained within the approaches extent.

Mask counts included 15,562 source-supported water cells, of which 15,530 were connected computational water cells and 32 were disconnected.

These checks establish internal logical consistency, not geographical correctness or navigability. The port-operations extent is a bounding region, not a classification of every enclosed cell as water. A navigable fairway has not been digitised or independently verified.

An independent EPSG:32737-to-EPSG:4326 transformation produced plausible Mombasa coastal coordinates. This supports coordinate transformation plausibility but does not independently verify source accuracy.

### 3.4 Variable-level and physical plausibility — 4.4

**Outcome: PASS with interpretation and provenance warnings.**

Numeric inspection found finite values within broadly plausible ranges for the principal GLORYS, ERA5, tide-gauge, Landsat and shallow-water fields. No positive or negative infinities were found in the inspected numerical fields.

**GLORYS**

- Temperature, salinity, sea-level anomaly and current fields had finite values within the inspected ranges.
- Missingness was spatially structured, with good sampled surface coverage in connected computational water locations and reduced availability at deeper levels.
- Sea-ice variables contained no finite values and should be treated as unavailable for this application.

**ERA5**

- Both 10 m wind components were complete and finite.
- The inspected component ranges were consistent with wind-speed values suitable for regional atmospheric context.

**UHSLC tide gauge**

- The finite sea-level values ranged from 810 to 5,287 mm.
- The series contains repeated tidal-scale changes, including large hourly changes. Their magnitude alone does not establish invalidity, and no external corroboration was available to certify the signal.
- The station reference is tide-staff zero. It must not be assumed to be chart datum, official mean sea level or directly compatible with the bathymetric vertical reference.

**Shallow-water simulations**

- Water level and current fields have finite values on wet computational cells and missing values on dry cells.
- All 18 scenario masks contain 15,530 wet cells.
- Across all scenarios and output times, wet/dry mask consistency was exact for water level and both current components.
- At every time step, the change in water volume agrees with cumulative net boundary volume exchange. Initial exchange is zero, and final volume change agrees with final cumulative exchange.

This is strong evidence of internal volume-accounting consistency. It is not independent validation of the solver's physical accuracy or the simulated hydrodynamics.

**Landsat reflectance**

- All four stored bands have identical validity masks within each spatial group.
- Pixels with positive observation counts but missing reflectance have a count of exactly one, consistent with the assembly's minimum-two-observation eligibility requirement.
- No reflectance pixels were found with zero observation count.
- The observed spectral distributions and values are broadly plausible for scaled surface reflectance.
- Exact reflectance scaling provenance remains insufficiently explicit. The validation does not assume that a particular Collection 2 conversion has or has not been applied.

No reflectance values were changed during this stage.

### 3.5 Cross-source consistency and modelling suitability — 4.5

**Outcome: PASS with significant modelling-suitability warnings.**

#### 4.5.1 Static bathymetry and simulation bathymetry

The static and shallow-water bathymetry coordinates match exactly. All 15,530 common computational water cells have exactly matching bathymetry values, with zero mean and maximum absolute difference.

The 32 cells excluded from the simulation are the disconnected source-supported water cells.

**PASS:** This establishes internal lineage and consistency between the assembled static bathymetry and simulation input. It does not establish real-world bathymetric accuracy.

#### 4.5.2 Regional grid resolution

GLORYS has approximately 9.3 km spacing and ERA5 approximately 27.8 km spacing near Mombasa. Neither resolves harbour channels, individual berths or narrow coastal features.

The 250 m shallow-water grid provides a finer local computational representation, while Landsat supplies 30 m surface observations. The datasets require explicit alignment and scientifically justified aggregation or resampling before combined analysis.

**WARNING:** Regional GLORYS and ERA5 inputs must not be upsampled and then represented as new harbour-scale physical information.

#### 4.5.3 Tide gauge and simulation comparison

The tide-gauge record uses a tide-staff-zero reference, while the shallow-water water-level field is a free-surface anomaly relative to an assumed mean-sea-level reference.

No verified vertical-datum transformation was established between the gauge, GEBCO bathymetry and simulation reference.

The shallow-water scenarios use elapsed simulation seconds rather than calendar timestamps. Their initial water-level fields are zero across wet cells, even where scenario labels distinguish high-, low- and nominal-tide configurations.

Scenario labels alone therefore do not establish that their initial water levels represent distinct observed tide elevations.

**WARNING:** Direct absolute tide-level validation cannot be claimed from these products. The relevant scenario configuration and vertical-reference provenance must be understood before comparison.

#### 4.5.4 ERA5 wind and scenario forcing

The shallow-water scenarios use controlled, fixed wind components:

- Calm: 0 m/s.
- Eastward: 3 m/s and 5 m/s.
- Northward: 3 m/s.
- Southward: 3 m/s.
- Westward: 3 m/s.

ERA5 daily wind-speed percentiles across its regional grid were approximately:

| Percentile | Wind speed |
|---|---:|
| P50 | 4.85 m/s |
| P90 | 8.20 m/s |
| P95 | 9.11 m/s |
| P99 | 10.66 m/s |
| Maximum | 13.72 m/s |

The controlled scenarios are sensitivity experiments, not direct reproductions of time-varying ERA5 conditions. Their magnitudes and directions provide limited forcing coverage relative to the regional ERA5 distribution.

ERA5's coarse grid also limits its representativeness at harbour scale.

**WARNING:** The scenarios are useful for controlled experiments but do not establish comprehensive or observationally representative wind forcing.

#### 4.5.5 Overall cross-source consistency and modelling suitability

The assembled products have sufficient internal structure, provenance and consistency to support research and experimental modelling, with explicit treatment of their different resolutions, temporal coverage, missingness and measurement references.

The collection is not yet demonstrated to support validated, observation-grounded harbour-scale predictions. The regional forcing resolution, unresolved vertical-reference compatibility, sparse observational coverage and synthetic nature of the simulation scenarios constrain that claim.

**PASS WITH RESTRICTIONS:** Research and experimental modelling suitability.

**WARNING:** Validated harbour-scale predictive capability has not been established.

**NOT ASSESSED:** Predictive performance, generalisation to unseen conditions and operational reliability.

## 4. Consolidated findings and limitations

| Area | Finding | Consequence |
|---|---|---|
| Structural integrity | All seven products open and retain expected structures | No structural blocker identified |
| Coordinate integrity | Coordinate axes finite and correctly ordered | No coordinate-ordering defect identified |
| Metadata | Some metadata and CF interoperability gaps remain | Improve provenance and interoperability before wider reuse |
| Temporal continuity | Regular axes have exact cadence | No timestamp continuity defect identified |
| Tide gauge | 22.04% missing, with long outages | Limit validation windows and disclose gaps |
| GLORYS | Regional grid and depth-dependent availability | Use as regional context, not berth-scale truth |
| ERA5 | Coarse regional grid | Use as regional forcing/context with spatial limitations |
| Landsat | Sparse quarterly observations and ambiguous scale provenance | Preserve gaps and verify reflectance provenance |
| Static masks | Logical partition and subset relationships hold | Internal mask consistency supported |
| Bathymetry | Static and simulation inputs match exactly | Lineage supported, real-world accuracy unverified |
| Shallow-water simulations | Wet/dry masks and volume accounting are internally consistent | Internal numerical consistency supported, physical accuracy unverified |
| Vertical reference | Gauge, bathymetry and simulation references not reconciled | Absolute water-level comparisons are not justified |
| Scenario forcing | Controlled fixed wind and tide configurations | Sensitivity experiments, not comprehensive observed forcing |
| Predictive performance | Not evaluated in Stage 4 | Requires a separate model-evaluation stage |

## 5. Data handling decisions

The following decisions were maintained throughout validation:

1. No source or assembled NetCDF values were modified.
2. No missing observations were interpolated or fabricated.
3. No missing Landsat quarters were created.
4. No unsupported vertical-datum conversion was applied.
5. No regional grid was upsampled and presented as harbour-scale physical resolution.
6. No simulation result was treated as observational ground truth.
7. No navigability or navigational-safety claim was inferred from the static spatial masks.

## 6. Overall acceptance decision

**Stage 4: COMPLETED — PASS WITH WARNINGS.**

The seven assembled products are accepted as a documented research and experimental modelling dataset. Their known limitations must remain attached to any subsequent analysis, modelling, evaluation or presentation.

This acceptance is not certification of source accuracy, physical validity or operational suitability.

The following questions remain outside Stage 4:

- Predictive accuracy against independent observations.
- Generalisation across unseen dates, environmental conditions and scenarios.
- Suitability of regional forcing for local harbour-scale predictions.
- Physical validation of shallow-water simulations.
- Operational reliability and decision-support performance.

Those questions require separate evidence and evaluation; they must not be inferred from successful dataset assembly or internal consistency checks.

## 7. Stage completion

| Stage | Status |
|---|---|
| Stage 1 — Marine source audit | Completed |
| Stage 2 — Spatial domain establishment | Completed |
| Stage 3 — Dataset assembly | Completed |
| Stage 4 — Dataset validation | Completed |

**Stage 4 result:** 25/25 planned checks assessed. No confirmed dataset defect requiring modification of the assembled products was identified.
