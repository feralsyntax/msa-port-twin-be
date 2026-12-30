# BE77 Stage 3 — Marine Dataset Assembly

Manifest created: 2026-12-30T14:30:38.269418+00:00

## Objective

Assemble the observational, oceanographic, optical, bathymetric, atmospheric and simulated marine sources into provenance-preserving products for the Mombasa Port Twin.

This stage covers source registration and dataset assembly. Product validation is explicitly deferred to the next stage.

## Target period

- 1 January 2020 to 31 December 2025.
- Time references are UTC unless otherwise specified.
- The common computational grid is EPSG:32737 at 250 m.
- Native source grids and resolutions are retained as source metadata.

## Registered sources

### uhslc_rqds

**University of Hawaii Sea Level Center Research Quality Data System**

- Assembly status: `source_registered`
- Coverage: `{'start': '1986-06-17T10:00:00Z', 'end': '2024-12-31T23:00:00Z', 'rows': 337862}`
- Known limitations:
  - Does not cover 2025.
  - Station observations are point measurements, not gridded ocean fields.
  - The station reference level must not be assumed equivalent to chart datum or GEBCO mean sea level.
  - Existing provenance records unresolved 1 mm differences against a separate 2020-2024 CSV.

### glorys_daily

**GLORYS12 daily mean physics**

- Assembly status: `source_registered`
- Coverage: `{'start': '2020-01-01T00:00:00', 'end': '2025-12-31T00:00:00', 'records': 2192}`
- Known limitations:
  - Native grid is geographic and substantially coarser than the 250 m computational grid.
  - Interpolation to the computational grid does not create new physical resolution.

### glorys_hourly

**GLORYS12 hourly analysis and forecast physics**

- Assembly status: `source_registered`
- Actual coverage: `{'start': '2022-06-01T00:00:00', 'end': '2025-12-31T12:00:00', 'records': 31429}`
- Known limitations:
  - No hourly coverage from 2020-01-01 through 2022-05-31.
  - Surface-only depth dimension.
  - Do not infer missing hourly values from daily data without an explicit temporal interpolation policy.

### landsat_8_9

**Landsat 8 and 9 Collection 2 Level-2 scenes**

- Assembly status: `source_registered_existing_preparation_available`
- Scene inventory records: 75
- Quarterly provenance records: 28
- Known limitations:
  - Within-threshold and below-threshold source scenes must remain distinguishable.
  - Quarterly composites are available for selected quarters, not every quarter in the target period.
  - Native prepared reflectance products are 30 m; aggregation to the 250 m computational grid requires an explicit method.
  - Optical reflectance and NDWI are not bathymetric depth measurements.

### gebco_bathymetry

**GEBCO 2026 bathymetry and spatial support**

- Assembly status: `prepared_supporting_source`
- Known limitations:
  - 250 m computational grid spacing does not imply 250 m bathymetric accuracy.
  - GEBCO vertical reference compatibility with the UH-SLC station reference remains unresolved.
  - Computational water masks do not define navigable fairways.

### era5_daily_wind

**ERA5 daily wind archives**

- Assembly status: `source_registered_metadata_pending`
- ERA5 monthly archives (2020–2025): 72
- Known limitations:
  - Archive contents, timestamps, units and spatial coverage must be carried into the assembled product metadata.

### shallow_water_simulations

**Mombasa shallow-water solver scenario outputs**

- Assembly status: `existing_simulated_products`
- Scenario files: 18
- Known limitations:
  - These are simulated fields, not observations.
  - Scenario time is elapsed simulation time, not a real-world date/time.
  - Retain scenario configurations and source provenance.

## Planned assembled products

| Product | Output | Status |
|---|---|---|
| static_spatial | `data/processed/marine/assembled/marine_static_spatial.nc` | assembled |
| ocean_daily | `data/processed/marine/assembled/marine_glorys_daily.nc` | planned |
| ocean_hourly | `data/processed/marine/assembled/marine_glorys_hourly.nc` | planned |
| tide_gauge | `data/processed/marine/assembled/marine_uhslc_observations.nc` | planned |
| optical_quarterly | `data/processed/marine/assembled/marine_landsat_quarterly.nc` | planned |
| wind_daily | `data/processed/marine/assembled/marine_era5_daily.nc` | planned |
| hydrodynamic_scenarios | `data/processed/marine/assembled/marine_shallow_water_scenarios.nc` | planned |

## Assembly principles

1. Preserve native source files and their original provenance.
2. Keep observed, reanalysis, forecast, satellite-derived and simulated data distinguishable.
3. Preserve each source's temporal semantics, units, vertical reference and native resolution.
4. Do not interpret resampling as an increase in source resolution.
5. Do not silently fill temporal gaps or convert missing observations into measured values.
6. Keep tide-gauge station reference levels distinct from chart and mean-sea-level datums.
7. Preserve Landsat scene quality groups and observation counts.
8. Keep shallow-water scenario time separate from calendar observation time.

## Validation boundary

Formal validation of assembled products is deferred to the next stage.

## Machine-readable register

`data/processed/marine/assembled/assembly_manifest.json`
