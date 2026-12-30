# BE77 Stage 3 — Marine Dataset Assembly

## Objective

Assemble the observational, oceanographic, optical, bathymetric,
atmospheric and simulated marine sources into provenance-preserving
products for the Mombasa Port Twin.

Stage 3 covers source registration, preparation reuse, assembly,
harmonised metadata and documentation of known limitations.
Formal validation is explicitly deferred to Stage 4.

## Target period and spatial reference

- Target period: 1 January 2020 to 31 December 2025.
- Time references: UTC unless otherwise specified.
- Common computational grid: EPSG:32737 at 250 m.
- Native source grids, resolutions and temporal semantics are retained.
- Assembly does not imply that every source covers the entire target
  period or has the resolution of the common computational grid.

## Registered sources and assembly status

### UH-SLC research-quality sea-level observations

**Station:** Mombasa, 101A, version A.

- Assembled product: `marine_uhslc_observations.nc`
- Source coverage: 1986-06-17 10:00 UTC to 2024-12-31 23:00 UTC.
- Records: 337,862.
- Missing observations: 74,463.
- Valid measurements were preserved in millimetres.
- The historical record was retained without gap filling, temporal
  interpolation, unit conversion or datum correction.

Limitations:
- The record does not cover 2025.
- These are point observations, not gridded ocean fields.
- The station tide-staff zero must not be assumed equivalent to chart
  datum or the GEBCO vertical reference.
- Existing provenance records 376 one-millimetre differences against
  a separate 2020–2024 CSV among 39,021 comparable finite observations.
- The available station quality assessment only extends through 2018.

### GLORYS12 daily mean physics

- Assembled product: `marine_glorys_daily.nc`
- Coverage: 2020-01-01 to 2025-12-31.
- Records: 2,192.
- Native grid: 18 × 18 geographic cells.
- Depth levels: 23.
- Variables: bottomT, mlotst, siconc, sithick, so, thetao, uo,
  usi, vo, vsi and zos.

Limitations:
- Native spatial resolution is approximately 0.083 degrees and is
  substantially coarser than the 250 m computational grid.
- No spatial interpolation or artificial resolution enhancement
  was applied.

### GLORYS12 hourly analysis and forecast physics

- Assembled product: `marine_glorys_hourly.nc`
- Actual coverage: 2022-06-01 00:00 UTC to 2025-12-31 12:00 UTC.
- Records: 31,429.
- Native grid: 18 × 18 geographic cells.
- Depth dimension: one surface level.
- Variables: so, thetao, uo, vo and zos.

Limitations:
- Hourly coverage is absent from 2020-01-01 through 2022-05-31.
- The actual file coverage governs; the requested six-year hourly
  interval was not obtained.
- No daily data were substituted for missing hourly observations.
- No temporal or spatial interpolation was applied.

### Landsat 8 and 9 Collection 2 Level-2

- Assembled product: `marine_landsat_quarterly.nc`
- Scene inventory: 75 scenes.
- Primary within-threshold group: 54 scenes.
- Below-threshold group: 21 scenes.
- Quarterly composite records: 14 per zone, 28 total.
- Zones: approaches and port_operations.
- Bands: SR_B2, SR_B3, SR_B4 and SR_B5.
- Composite method: per-pixel median of eligible clear observations.
- Minimum observations per eligible pixel: two.
- Native reflectance resolution: 30 m.
- Each zone retains its own EPSG:32737 grid and dimensions.

Limitations:
- Available quarters are sparse, not continuous:
  2020Q1; 2021Q4; 2022Q1–Q4; 2023Q1 and Q3;
  2024Q1–Q4; 2025Q1 and Q4.
- Missing quarters remain missing.
- The two zone grids are retained separately; they are not merged
  or resampled into a common raster.
- Optical reflectance and NDWI are not bathymetric depth measurements.
- Aggregation to the 250 m computational grid requires a separately
  defined method and valid-pixel support policy.

### GEBCO 2026 bathymetry and spatial support

- Assembled product: `marine_static_spatial.nc`
- Common computational grid: EPSG:32737, 250 m.
- Dimensions: 199 northing × 131 easting.
- Includes bathymetry, source coverage, source classification,
  land/water masks, functional-zone extent masks and CRS metadata.
- The common computational water mask contains 15,530 connected cells.
- Source-supported water contains 15,562 cells; 32 are disconnected.
- Eighteen cells remain unclassified.

Limitations:
- Grid spacing does not establish bathymetric accuracy.
- GEBCO vertical-reference compatibility with the UH-SLC station
  reference remains unresolved.
- Computational water masks are not navigability masks.
- Entrance-channel and Kilindini Harbour boundaries are not
  established navigational boundaries.
- A surveyed navigable fairway has not been digitised.
- The domain must not be represented as validated for navigation.

### ERA5 daily wind forcing

- Assembled product: `marine_era5_daily.nc`
- Coverage: January 2020 to December 2025.
- Monthly source archives: 72.
- NetCDF source members: 144.
- Variables: u10 and v10.
- Dimensions: 2,192 daily records × 9 × 9 native grid.
- Temporal representation: daily means.
- The December 2019 archive was retained in raw storage but excluded
  from the target-period assembled product.

Limitations:
- Native ERA5 grid is retained without spatial interpolation.
- Wind forcing is a reanalysis product, not a local marine observation.

### Mombasa shallow-water simulations

- Assembled product: `marine_shallow_water_scenarios.nc`
- Scenario files: 18.
- Dimensions: 18 scenarios × 13 elapsed-time steps × 199 × 131.
- Grid: EPSG:32737 at 250 m.
- Simulation duration: 43,200 seconds.
- Output interval: 3,600 seconds.
- Fields include water level, depth-averaged currents, bathymetry,
  water mask, water volume and boundary volume exchange.
- Scenario descriptions, forcing configurations, source filenames
  and original global attributes are retained.

Limitations:
- These are simulated fields, not observations or ground truth.
- Scenario time is elapsed simulation time, not calendar time.
- The solver was not rerun during assembly.
- No spatial or temporal interpolation was applied.

## Assembled products

| Product | Output | Status |
|---|---|---|
| static_spatial | `marine_static_spatial.nc` | assembled |
| ocean_daily | `marine_glorys_daily.nc` | assembled |
| ocean_hourly | `marine_glorys_hourly.nc` | assembled |
| tide_gauge | `marine_uhslc_observations.nc` | assembled |
| optical_quarterly | `marine_landsat_quarterly.nc` | assembled |
| wind_daily | `marine_era5_daily.nc` | assembled |
| hydrodynamic_scenarios | `marine_shallow_water_scenarios.nc` | assembled |

All seven outputs are stored under
`data/processed/marine/assembled/`.

## Assembly principles

1. Preserve raw source files and original provenance.
2. Keep observed, reanalysis, forecast, satellite-derived and simulated
   data distinguishable.
3. Preserve native spatial resolution and temporal semantics.
4. Do not interpret resampling as an increase in source resolution.
5. Do not silently fill temporal gaps or replace missing observations.
6. Keep tide-gauge station reference levels distinct from chart and
   mean-sea-level datums.
7. Preserve Landsat quality groups, composite observation counts
   and zone-specific grids.
8. Keep shallow-water scenario time separate from calendar time.
9. Record known coverage and domain limitations rather than hiding
   them through interpolation or assumptions.

## Stage completion

All seven planned assembly products have been created and their
manifest entries marked `assembled`.

Stage 3 completion means the selected source datasets have been
assembled into documented, provenance-preserving products. It does
not establish scientific validity, physical consistency, accuracy,
or suitability as model ground truth.

## Validation boundary

Formal validation is deferred to BE77 Stage 4.

No cross-source validation, physical consistency assessment,
accuracy evaluation, model training or validation metrics are
claimed as part of this stage.

## Machine-readable register

`data/processed/marine/assembled/assembly_manifest.json`
