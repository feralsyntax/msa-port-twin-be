# BE77 — Stage 2: Establish the Harbour/Channel Spatial Model

## 1. Objective

Establish a common computational spatial domain for the Mombasa approaches and port area, including:

- A projected computational coordinate system.
- A common grid extent and resolution.
- Functional definitions for the approaches, entrance channel, Kilindini Harbour and port operations area.
- Preliminary land/water classification and bathymetric source-coverage masks.
- A computational water mask consistent with the existing shallow-water scenarios.
- An assessment of what the available bathymetry can and cannot establish about navigable-channel coverage.

This stage establishes a computational spatial model. It does not establish official navigational boundaries or certify navigability.

## 2. Spatial model

### 2.1 Coordinate reference system

The common computational grid uses:

| Property              | Value                                        |
| --------------------- | -------------------------------------------- |
| CRS                   | EPSG:32737 — WGS 84 / UTM zone 37S           |
| Grid resolution       | 250 m                                        |
| Grid dimensions       | 131 columns × 199 rows                       |
| Total cells           | 26,069                                       |
| Easting cell centres  | 561,500–594,000 m                            |
| Northing cell centres | 9,521,250–9,570,750 m                        |
| Cell-edge extent      | 561,375–594,125 m E; 9,521,125–9,570,875 m N |

The approaches projected GEBCO grid provides the alignment reference for the common computational grid.

The original port-operations bathymetry product has a 100 m grid. It remains a source-derived product; it is not treated as a separate computational grid. The common domain uses the 250 m grid.

Grid spacing is a computational modelling choice. It does not imply equivalent bathymetric accuracy or source resolution.

### 2.2 Functional zones

The spatial model distinguishes four functional zones:

| Zone              | Purpose                                                | Spatial definition                        |
| ----------------- | ------------------------------------------------------ | ----------------------------------------- |
| Approaches        | Offshore approaches to Mombasa                         | Existing provisional computational extent |
| Entrance channel  | Channel connecting the approaches to Kilindini Harbour | Boundary not established                  |
| Kilindini Harbour | Harbour water area                                     | Boundary not established                  |
| Port operations   | Port operational area within Kilindini Harbour         | Existing provisional computational extent |

The approaches and port-operations extents retain their existing definitions in `mombasa_channel.py`.

The entrance channel is represented as a functional connection between the approaches and Kilindini Harbour. Port operations is represented as a functional subarea of Kilindini Harbour.

These relationships do not constitute surveyed or digitised geographic boundaries. The existing rectangular extents are computational extents, not official navigational boundaries.

### 2.3 Spatial evidence and limitations

The existing project documentation references British Admiralty Charts 616 and 666. The actual chart files were not available for digitisation during this stage.

The JICA Mombasa Port Master Plan (2015) provides historical documentary evidence, including figures identifying the 2008 KPA bathymetric survey area. These figures were not georeferenced because suitable spatial control points were unavailable.

Consequently, neither the entrance-channel boundary nor the Kilindini Harbour boundary has been established as a spatial polygon.

## 3. Common-domain masks

The common-domain dataset distinguishes the following concepts:

| Mask                                       | Meaning                                                              |
| ------------------------------------------ | -------------------------------------------------------------------- |
| `approaches_extent_mask`                   | Cells within the provisional approaches computational extent         |
| `port_operations_extent_mask`              | Cells within the provisional port-operations computational extent    |
| `source_classification_coverage_mask`      | Cells receiving a GEBCO source classification                        |
| `land_mask`                                | Classified cells with GEBCO TID 0                                    |
| `preliminary_water_mask`                   | Classified non-land cells with negative source elevation             |
| `unclassified_mask`                        | Cells not classified as land or preliminary water                    |
| `source_supported_water_mask`              | Preliminary-water cells with bathymetric source coverage             |
| `connected_computational_water_mask`       | Largest four-neighbour-connected component of source-supported water |
| `disconnected_source_supported_water_mask` | Source-supported water outside that largest connected component      |

The preliminary water mask is a computational classification derived from GEBCO provenance and elevation. It is not a surveyed coastline, shoreline or navigable-water boundary.

The source-supported water mask additionally requires bathymetric source coverage. It does not represent a measure of survey accuracy.

The connected computational-water mask uses the largest four-neighbour-connected component. This reproduces the water mask used by the existing shallow-water scenarios.

## 4. GEBCO bathymetric coverage assessment

The source bathymetry is GEBCO 2026, originally provided at 15 arc-second resolution and projected onto the computational grid.

Source classifications were transferred from the original geographic GEBCO dataset to the projected common grid using nearest-neighbour resampling. The resampling distance threshold is recorded in the generated dataset.

GEBCO TID values describe data provenance, not a uniform measure of accuracy, survey age, sounding density or navigability.

Relevant source types within the project extents include:

- TID 10: singlebeam.
- TID 14: ENC-derived sounding.
- TID 16: optical.
- TID 40: predicted from satellite-derived gravity.
- TID 44: sounding-constrained by soundings with gravity-guided interpolation.

These source types must not be treated as equivalent evidence of hydrographic survey quality.

### 4.1 Coverage within provisional computational extents

| Measure                                            | Approaches | Port operations |
| -------------------------------------------------- | ---------: | --------------: |
| Total cells                                        |     26,069 |           1,815 |
| Preliminary-water cells                            |     15,572 |             669 |
| Land cells                                         |     10,479 |           1,146 |
| Unclassified cells                                 |         18 |               0 |
| Source-supported water cells                       |     15,562 |             669 |
| Preliminary-water cells without bathymetry support |         10 |               0 |
| Source-supported coverage of preliminary water     |     99.94% |         100.00% |

These percentages describe source-supported coverage within the provisional rectangular computational extents only.

They do not measure coverage of the actual navigable channel, fairway, berths or safe vessel passage.

### 4.2 Classification limitations

Eighteen cells remain unclassified:

- Twelve cells have TID 14 with non-negative source elevation.
- Six cells have TID 16 with non-negative source elevation.

These cells have deliberately not been forced into the land or water masks.

Ten preliminary-water cells lack bathymetric source support and are excluded from the source-supported water mask.

The original GEBCO source classifications and elevations are retained in the common-domain dataset to preserve provenance and allow later reassessment.

## 5. Computational water domain

The common-domain source-supported water mask contains 15,562 cells.

Connected-component analysis identifies:

| Measure                             |  Cells |
| ----------------------------------- | -----: |
| Source-supported water              | 15,562 |
| Connected computational water       | 15,530 |
| Disconnected source-supported water |     32 |

The connected and disconnected masks partition source-supported water without overlap.

The 32 disconnected cells belong to smaller components and are excluded from the computational water domain.

Validation against the existing `v2_calm_nominal_tide.nc` shallow-water scenario confirms that `connected_computational_water_mask` matches the scenario's `water_mask` exactly, cell for cell.

This preserves consistency with the existing shallow-water computational domain. It does not establish that the resulting mask represents the full navigable fairway.

## 6. Navigable-channel coverage and bathymetric credibility

The available data are sufficient to establish a common computational grid and a preliminary, source-supported hydrodynamic water domain.

They are not sufficient to quantify how much of the actual navigable channel is represented credibly.

The principal limitation is the absence of a georeferenced fairway or navigable-channel geometry against which bathymetric coverage could be measured.

Additional limitations include:

- Actual BA Chart 616 and BA Chart 666 files were unavailable for spatial digitisation.
- The JICA material provides historical survey documentation, not a current georeferenced bathymetric dataset.
- GEBCO TID classifications do not independently establish survey accuracy, age or sounding density.
- The 250 m computational resolution is coarser than the detail required to establish navigational suitability.
- The available source-coverage percentages apply to provisional computational extents, not to verified navigable boundaries.

Therefore, no percentage of actual navigable-channel coverage or navigational adequacy is claimed.

## 7. Generated artefact

The common spatial-domain dataset is:

`data/processed/marine/bathymetry/projected/mombasa_common_spatial_domain_utm37s_250m.nc`

It contains the projected grid, bathymetric data, transferred source classifications, spatial masks, zone extents and metadata describing the spatial model and its limitations.

The original source-derived bathymetry products and existing shallow-water scenario files remain unchanged.

## 8. Validation

The implementation and generated artefact passed the following checks:

- 25 tests passed across `test_spatial_model` and `test_common_spatial_domain`.
- Django system checks reported no issues.
- The generated dataset reports EPSG:32737 and 250 m resolution.
- The dataset dimensions are 199 northing rows by 131 easting columns.
- Connected and disconnected masks partition source-supported water without overlap.
- The connected computational-water mask matches the existing shallow-water scenario mask exactly.
- All four functional zones are represented in the dataset metadata.
- Undefined entrance-channel and Kilindini Harbour boundaries remain explicitly unresolved.

## 9. Stage 2 outcome

The common computational spatial model has been established.

The project now has a shared projected grid, functional zone definitions, preliminary land/water classification, bathymetric source-support masks and a computational water mask consistent with the existing shallow-water scenarios.

The available bathymetry supports computational modelling within the provisional extents, but does not establish the coverage or navigational credibility of the actual fairway.

Acquisition and assessment of better hydrographic data, including suitable chart or survey data and georeferenced fairway geometry, remain separate follow-on work. They are not prerequisites for completing this computational spatial model.

**Stage 2 outcome: computational spatial model established; actual navigable-channel geometry and bathymetric adequacy remain unverified.**
