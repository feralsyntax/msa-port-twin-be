# Harbour FNO v0.1.0 — Training and Evaluation Report

**Experiment status:** Baseline trained and evaluated on synthetic shallow-water scenarios.

- Generated: `2027-01-02T11:14:45.865698+00:00`
- Model version: `harbour-fno-0.1.0`
- Source repository: `feralsyntax/msa-port-twin-be`
- Source branch: `feat/train-harbour-channel-fno`
- Source commit: `a09537f00cd95208281264567600b4f051c7190c`
- Dataset: `marine_shallow_water_scenarios.nc`
- Dataset version: `v2`
- Device: `cuda`
- Python: `3.13.16`
- PyTorch: `2.11.0+cu130`
- CUDA: `13.0`

## 1. Objective and scope

Train a Fourier Neural Operator (FNO) baseline to predict depth-averaged water level and horizontal current components over the Mombasa harbour approaches computational grid.

This experiment evaluates learning and autoregressive prediction against the supplied synthetic shallow-water simulations. It does not establish real-world forecasting skill or operational suitability.

## 2. Dataset and input design

Seven assembled products were validated and inventoried. Only `marine_shallow_water_scenarios.nc` supplies supervised transitions. The other six products provide independent context, provenance or consistency information; they are not concatenated as additional model input channels.

- Grid: `131 × 199` cells
- CRS: `EPSG:32737`
- Grid spacing: `250.0 m`
- Computational water cells: `15530`
- Input channels: `13`
- Output channels: `3`
- Forecast interval: `3600 seconds`
- Forecast horizon: `12 steps`

### Input channels

1. `water_level_m`
2. `current_u_ms`
3. `current_v_ms`
4. `bathymetry_m`
5. `water_mask`
6. `normalized_easting`
7. `normalized_northing`
8. `wind_u_ms`
9. `wind_v_ms`
10. `tide_amplitude_m`
11. `tide_phase_sin`
12. `tide_phase_cos`
13. `east_boundary_indicator`

### Predicted channels

1. `water_level_m`
2. `current_u_ms`
3. `current_v_ms`

## 3. Scenario-level split

Scenarios, rather than individual transitions, were assigned to splits. This prevents transitions from the same simulation scenario appearing in more than one split.

| Split | Wind conditions | Scenarios | Transitions |
|---|---|---:|---:|
| Training | Calm, eastward | 12 | 144 |
| Validation | Southward | 3 | 36 |
| Testing | Westward | 3 | 36 |

### Exact scenario membership

**Training**

- `v2_calm_high_tide`
- `v2_calm_low_tide`
- `v2_calm_nominal_tide`
- `v2_eastward_3ms_high_tide`
- `v2_eastward_3ms_low_tide`
- `v2_eastward_3ms_nominal_tide`
- `v2_eastward_5ms_high_tide`
- `v2_eastward_5ms_low_tide`
- `v2_eastward_5ms_nominal_tide`
- `v2_northward_3ms_high_tide`
- `v2_northward_3ms_low_tide`
- `v2_northward_3ms_nominal_tide`

**Validation**

- `v2_southward_3ms_high_tide`
- `v2_southward_3ms_low_tide`
- `v2_southward_3ms_nominal_tide`

**Testing**

- `v2_westward_3ms_high_tide`
- `v2_westward_3ms_low_tide`
- `v2_westward_3ms_nominal_tide`

Normalization statistics were fitted using training data only and stored in the checkpoint.

## 4. Model and training configuration

| Parameter | Value |
|---|---:|
| Model | Fourier Neural Operator |
| Width | 24 |
| Fourier modes (x) | 8 |
| Fourier modes (y) | 8 |
| Spectral layers | 4 |
| Padding | 8 |
| Maximum epochs | 100 |
| Batch size | 4 |
| Learning rate | 0.001 |
| Weight decay | 1e-06 |
| Early-stopping patience | 15 |
| Random seed | 42 |

Training uses teacher-forced one-step transitions. The best validation checkpoint was retained.

- Best epoch: **79**
- Best validation loss: `0.014727943680`
- Epochs completed: `94`

## 5. Autoregressive evaluation

Each held-out test scenario was rolled forward for 12 hourly steps. Predictions were fed back into subsequent model inputs. The persistence baseline holds the initial state constant.

### Aggregate results

| Variable | Model MAE | Persistence MAE | MAE improvement | Model RMSE | Persistence RMSE |
|---|---:|---:|---:|---:|---:|
| Water level (m) | 0.014000 | 0.334862 | 95.8% | 0.019815 | 0.397562 |
| Current u (m/s) | 0.001161 | 0.005291 | 78.1% | 0.003720 | 0.018851 |
| Current v (m/s) | 0.000847 | 0.002716 | 68.8% | 0.003024 | 0.013474 |

### Per-scenario test MAE

| Test scenario | Water level (m) | Current u (m/s) | Current v (m/s) |
|---|---:|---:|---:|
| westward 3ms high tide | 0.021832 | 0.001590 | 0.001182 |
| westward 3ms low tide | 0.009207 | 0.000790 | 0.000572 |
| westward 3ms nominal tide | 0.010960 | 0.001103 | 0.000788 |

The FNO outperformed persistence on all three predicted variables for each of the three held-out westward scenarios.

The aggregate MAE improvements are approximately 95.8% for water level, 78.1% for current u and 68.8% for current v.

These improvements describe performance against the synthetic test simulations only.

## 6. Limitations and interpretation

1. **Synthetic supervision:** the only supervised targets are shallow-water simulation states, not observations or independently verified ground truth.
2. **Limited scenario diversity:** validation uses southward winds and testing uses westward winds. Generalisation to arbitrary wind directions and environmental conditions is untested.
3. **Idealised forcing:** the scenario suite uses a limited set of prescribed wind and tidal profiles, not the full variability of local harbour conditions.
4. **No event-matched validation:** scenario times are elapsed seconds from independent simulation starts, not calendar dates. ERA5, GLORYS and UHSLC observations therefore cannot be directly matched to these simulations for validation.
5. **Regional data resolution:** ERA5 and GLORYS products do not resolve all harbour-scale hydrodynamic features.
6. **Tide-gauge limitations:** UHSLC observations contain substantial missing periods, and compatibility of the station tide-staff zero with the model vertical reference has not been established.
7. **Landsat provenance:** reflectance scaling provenance requires confirmation; quarterly composites have different native grids and cadence and are not baseline model inputs.
8. **Spatial resolution:** the 250 m grid is an approaches-scale representation, not a detailed berth-scale model.
9. **Autoregressive behaviour:** training uses teacher-forced one-step transitions while testing uses a 12-step autoregressive rollout. The results do not establish reliability over longer horizons or unseen scenarios.
10. **Physical-model limitations:** the shallow-water simulations have not been independently validated against measured harbour hydrodynamics. Boundary assumptions and wet/dry treatment remain limitations of the synthetic supervision.
11. **No operational validation:** the experiment does not establish operational reliability, navigational suitability or real-world predictive accuracy.

The dataset assembly validation result `pass_with_warnings` concerns dataset assembly and consistency checks, not predictive model validation.

## 7. Reproducibility

The experiment was run from source commit `a09537f00cd95208281264567600b4f051c7190c` on branch `feat/train-harbour-channel-fno`.

The original training command was:

```bash
python scripts/train_harbour_fno.py \
  --data-dir /kaggle/input/datasets/bensonlangat/msa-port-twin-harbour-fno-training-data \
  --output-dir /kaggle/working/harbour-fno \
  --epochs 100 --batch-size 4 --learning-rate 1e-3 \
  --weight-decay 1e-6 --patience 15 --seed 42 \
  --width 24 --modes-x 8 --modes-y 8 --layers 4 \
  --padding 8 --device cuda
```

The checkpoint contains the model state, normalization statistics, channel ordering, grid metadata, scenario split, training configuration, best epoch, validation loss and training history.

## 8. Conclusion

**Harbour FNO v0.1.0 is a successfully trained and evaluated baseline on synthetic shallow-water scenarios.** It outperformed the persistence baseline on the held-out westward scenarios across all three predicted variables. The results support further investigation of the FNO approach, but do not establish real-world forecasting accuracy or operational readiness.

