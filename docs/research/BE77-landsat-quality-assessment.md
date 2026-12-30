# BE77: Landsat Scene Quality Assessment

## 1. Purpose

This assessment evaluates the quality and spatial usability of Landsat Collection 2 Level-2 imagery over the Mombasa Port Twin model domains.

The objective is to identify scenes with sufficient clear observations for subsequent marine data preparation and potential satellite-derived bathymetry (SDB) research.

Assessment is performed independently for the two configured domains:

- **Approaches:** Offshore and channel-approach model domain.
- **Port operations:** Harbour and port-operations model domain.

The assessment is a pixel-level quality evaluation. It does not establish bathymetric accuracy, validate water depth, or guarantee suitability for a particular downstream model.

## 2. Input data

The assessment uses Landsat Level-2 Surface Reflectance products.

Required raster files per scene:

| Input       | Purpose                                            |
| ----------- | -------------------------------------------------- |
| `SR_B2`     | Blue surface reflectance                           |
| `SR_B3`     | Green surface reflectance                          |
| `SR_B4`     | Red surface reflectance                            |
| `SR_B5`     | Near-infrared surface reflectance                  |
| `QA_PIXEL`  | Pixel-level atmospheric and surface quality flags  |
| `QA_RADSAT` | Radiometric saturation and terrain-occlusion flags |

Scene metadata is read from the corresponding MTL file. `CLOUD_COVER` is retained as supplementary scene-wide metadata.

All required rasters must share the same CRS, dimensions, and affine transform. Misaligned rasters are rejected rather than silently resampled.

Assessment is performed on the native raster grid without reprojection or resampling of the pixel values.

## 3. Spatial assessment

Each configured model domain is represented by its geographic bounding geometry and transformed into the raster CRS.

The assessment window is restricted to the intersection between the domain geometry and the scene raster footprint.

Pixels outside the domain geometry are excluded.

**Important:** `domain_pixels` represents the intersected domain footprint, not necessarily the entire configured domain. Consequently, a high clear-pixel percentage does not independently establish complete spatial coverage of the model domain.

## 4. Pixel validity

A pixel is considered valid when all of the following conditions hold:

1. The pixel lies inside the configured domain.
2. All four reflectance bands are unmasked.
3. All four reflectance values are finite.
4. All four reflectance values are non-zero.
5. `QA_PIXEL` contains an unmasked observation.
6. `QA_RADSAT` contains an unmasked observation.
7. The `QA_PIXEL` fill flag (bit 0) is not set.

The four-band requirement ensures that the assessment uses a consistent set of observations across the selected spectral bands.

Zero-valued reflectance is treated as invalid by the current implementation. This is an assessment convention and should not be interpreted as a general statement that every zero reflectance measurement is physically impossible.

## 5. Clear-pixel assessment

A valid pixel is considered clear when none of the following conditions apply.

### 5.1 QA_PIXEL exclusions

| Bit | Flag          | Interpretation             |
| --: | ------------- | -------------------------- |
|   0 | Fill          | No valid observation       |
|   1 | Dilated cloud | Cloud-adjacent exclusion   |
|   2 | Cirrus        | Cirrus contamination       |
|   3 | Cloud         | Cloud contamination        |
|   4 | Cloud shadow  | Cloud-shadow contamination |
|   5 | Snow          | Snow contamination         |

Bit 0 is handled during valid-data assessment. Bits 1–5 are excluded during clear-pixel assessment.

### 5.2 QA_RADSAT exclusions

| Bit | Flag              | Interpretation                          |
| --: | ----------------- | --------------------------------------- |
|   1 | SR_B2 saturation  | Blue-band saturation                    |
|   2 | SR_B3 saturation  | Green-band saturation                   |
|   3 | SR_B4 saturation  | Red-band saturation                     |
|   4 | SR_B5 saturation  | Near-infrared saturation                |
|  11 | Terrain occlusion | Terrain-related observation obstruction |

A pixel is excluded from clear coverage when any of the four relevant reflectance saturation bits or the terrain-occlusion bit is set.

The assessment does not currently report saturation independently for each spectral band.

## 6. Water classification

`QA_PIXEL` bit 7 identifies pixels classified as water by the Landsat quality layer.

The assessment counts this flag separately among otherwise clear pixels.

This distinction is intentional:

- Water classification does not determine whether a pixel is clear.
- A clear pixel without the water flag remains part of clear coverage.
- A water-classified pixel affected by cloud, shadow, saturation, or another exclusion does not contribute to clear-water coverage.

The QA water flag is not an independently validated water mask. It must not be treated as ground truth, a shallow-water classification, or a bathymetric measurement.

Further water identification for SDB research requires additional spectral analysis and appropriate validation.

## 7. Assessment metrics

Each scene produces one record per configured domain.

| Metric                     | Definition                                                                                   |
| -------------------------- | -------------------------------------------------------------------------------------------- |
| `domain_pixels`            | Number of pixels inside the domain and scene-footprint intersection.                         |
| `valid_data_pixels`        | Number of pixels satisfying all validity requirements.                                       |
| `clear_pixels`             | Number of valid pixels without the specified atmospheric, saturation, or terrain exclusions. |
| `clear_water_pixels`       | Number of clear pixels with QA_PIXEL water bit 7 set.                                        |
| `valid_data_pct_of_domain` | `valid_data_pixels / domain_pixels × 100`.                                                   |
| `clear_pct_of_valid_data`  | `clear_pixels / valid_data_pixels × 100`.                                                    |
| `clear_pct_of_domain`      | `clear_pixels / domain_pixels × 100`.                                                        |
| `clear_water_pct_of_clear` | `clear_water_pixels / clear_pixels × 100`.                                                   |
| `scene_cloud_cover_pct`    | Scene-wide cloud-cover metadata from the MTL file.                                           |
| `*_pixels` QA_PIXEL fields | Individual QA flag counts within the domain where QA_PIXEL observations are available.       |
| `saturated_pixels_b2_b5`   | Pixels with at least one of the four relevant reflectance saturation flags.                  |
| `terrain_occlusion_pixels` | Pixels with the QA_RADSAT terrain-occlusion flag.                                            |

Percentages are rounded to three decimal places. A percentage is recorded as unavailable when its denominator is zero.

QA flag counts are diagnostic counts. Multiple flags can occur on the same pixel, so they are not mutually exclusive and should not be summed to derive a total number of affected pixels.

Saturation and terrain-occlusion counts are calculated where QA_RADSAT observations are available. They are also not necessarily mutually exclusive.

## 8. Interpreting the metrics

The metrics answer different questions and should be considered together.

- **Valid-data coverage** indicates how much of the intersected footprint contains usable reflectance and QA observations.
- **Clear coverage** indicates how much of the footprint remains after the specified quality exclusions.
- **Clear-water coverage** indicates how much of the clear area carries the QA water classification.
- **Scene-wide cloud cover** provides supplementary metadata but cannot replace domain-specific pixel assessment.

A scene can have high valid-data coverage but poor clear coverage. Likewise, a scene can have substantial clear coverage but a relatively low QA water percentage.

Neither situation automatically indicates an assessment error.

Scene selection should be performed independently for the approaches and port-operations domains because atmospheric conditions and spatial coverage can differ between them.

## 9. Outputs and reproducibility

The `assess_landsat_quality` management command produces:

| Output                | Description                                                    |
| --------------------- | -------------------------------------------------------------- |
| `scene_quality.csv`   | Per-scene, per-domain pixel-quality metrics.                   |
| `scene_inventory.csv` | Inventory of discovered scenes and their required input files. |
| `provenance.json`     | Assessment provenance and execution metadata.                  |

These are derived local outputs and should not be committed to version control.

The configured output directory is excluded through `.gitignore`:

`data/processed/marine/landsat_quality/`

## 10. Limitations

The assessment has several important limitations:

1. Landsat QA flags are algorithm-generated classifications, not independent ground truth.
2. QA_PIXEL water classification does not establish water depth or bathymetric suitability.
3. The assessment does not perform atmospheric correction beyond using the supplied Level-2 surface reflectance products.
4. The four-band validity requirement and zero-value exclusion are conservative processing conventions.
5. The assessment does not evaluate glint, turbidity, suspended sediment, bottom visibility, or spectral suitability for SDB.
6. Scene-footprint intersection does not establish complete coverage of the configured domain.
7. The assessment does not establish temporal consistency or suitability for training a particular machine-learning model.

Further SDB processing must evaluate spectral conditions, water-column effects, spatial coverage, and validation data before imagery is used to derive bathymetric information.

## 11. Current assessment status

The initial assessment covered 77 Landsat scenes and generated 154 scene-domain records across the two configured domains.

The results are preliminary quality-assessment outputs. Scene-selection thresholds and final training-scene eligibility must be established through subsequent data analysis rather than assumed from the quality metrics alone.
