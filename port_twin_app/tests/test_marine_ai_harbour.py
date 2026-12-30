"""Tests for Harbour FNO architecture, preparation, training and evaluation."""

import json
import tempfile
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from django.test import SimpleTestCase

from port_twin_app.services.marine_ai.harbour_model import (
    INPUT_CHANNELS,
    OUTPUT_CHANNELS,
    HarbourFNO,
)
from port_twin_app.services.marine_ai.harbour_preparation import (
    prepare_harbour_dataset,
)
from port_twin_app.services.marine_ai.harbour_training import (
    fit_normalization,
    masked_mse,
)


class HarbourFNOModelTests(SimpleTestCase):
    def test_forward_shape(self):
        model = HarbourFNO(
            width=4,
            modes_x=2,
            modes_y=2,
            layers=2,
            padding=2,
        )

        inputs = torch.randn(2, INPUT_CHANNELS, 16, 12)
        output = model(inputs)

        self.assertEqual(output.shape, (2, OUTPUT_CHANNELS, 16, 12))
        self.assertTrue(torch.isfinite(output).all().item())

    def test_rejects_wrong_channel_count(self):
        model = HarbourFNO(width=4, modes_x=2, modes_y=2, layers=1)

        with self.assertRaisesRegex(
            ValueError,
            "Expected 13 input channels",
        ):
            model(torch.randn(1, 12, 16, 12))

    def test_rejects_non_finite_input(self):
        model = HarbourFNO(width=4, modes_x=2, modes_y=2, layers=1)
        inputs = torch.randn(1, INPUT_CHANNELS, 16, 12)
        inputs[0, 0, 0, 0] = float("nan")

        with self.assertRaisesRegex(ValueError, "NaN or infinite"):
            model(inputs)


class HarbourTrainingTests(SimpleTestCase):
    def test_masked_mse_ignores_land_cells(self):
        prediction = torch.zeros(1, 3, 2, 2)
        target = torch.ones(1, 3, 2, 2)
        mask = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])

        # Change predictions only on land.
        prediction[:, :, :, 1] = 1000.0

        loss = masked_mse(prediction, target, mask)

        self.assertAlmostEqual(loss.item(), 1.0, places=6)


def write_synthetic_dataset(path):
    scenario_names = []
    configurations = []

    for index in range(18):
        if index < 3:
            wind_u, wind_v = 0.0, 0.0
        elif index < 6:
            wind_u, wind_v = 3.0, 0.0
        elif index < 9:
            wind_u, wind_v = 5.0, 0.0
        elif index < 12:
            wind_u, wind_v = 0.0, 3.0
        elif index < 15:
            wind_u, wind_v = 0.0, -3.0
        else:
            wind_u, wind_v = -3.0, 0.0

        scenario_names.append(f"scenario_{index:02d}")
        configurations.append(
            json.dumps(
                {
                    "wind_u_ms": wind_u,
                    "wind_v_ms": wind_v,
                    "tide_amplitude_m": 0.5,
                    "tide_period_seconds": 44712.0,
                    "tide_phase_radians": 1.04719755,
                    "tidal_boundary": "east",
                }
            )
        )

    shape = (18, 13, 3, 4)
    state = np.full(shape, 0.1, dtype=np.float32)

    mask = np.ones((18, 3, 4), dtype=np.float32)
    mask[:, 0, 0] = 0.0

    bathymetry = np.full((18, 3, 4), 10.0, dtype=np.float32)

    dataset = xr.Dataset(
        data_vars={
            "water_level_m": (
                ("scenario", "time_seconds", "northing", "easting"),
                state,
            ),
            "current_u_ms": (
                ("scenario", "time_seconds", "northing", "easting"),
                state * 0.1,
            ),
            "current_v_ms": (
                ("scenario", "time_seconds", "northing", "easting"),
                state * 0.2,
            ),
            "bathymetry_m": (
                ("scenario", "northing", "easting"),
                bathymetry,
            ),
            "water_mask": (
                ("scenario", "northing", "easting"),
                mask,
            ),
            "configuration": (
                ("scenario",),
                np.asarray(configurations, dtype=str),
            ),
        },
        coords={
            "scenario": np.asarray(scenario_names, dtype=str),
            "time_seconds": np.arange(13, dtype=np.float32) * 3600,
            "northing": np.array([9521250, 9521500, 9521750]),
            "easting": np.array([561500, 561750, 562000, 562250]),
        },
        attrs={
            "grid_crs": "EPSG:32737",
            "grid_spacing_m": 250.0,
        },
    )

    dataset.to_netcdf(path)


class HarbourDatasetPreparationTests(SimpleTestCase):
    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.dataset_path = Path(self.temp_directory.name) / "harbour.nc"
        write_synthetic_dataset(self.dataset_path)

    def tearDown(self):
        self.temp_directory.cleanup()

    def test_splits_scenarios_before_transitions(self):
        split = prepare_harbour_dataset(self.dataset_path)

        self.assertEqual(len(split.train_scenarios), 12)
        self.assertEqual(len(split.validation_scenarios), 3)
        self.assertEqual(len(split.test_scenarios), 3)

        self.assertEqual(len(split.train), 144)
        self.assertEqual(len(split.validation), 36)
        self.assertEqual(len(split.test), 36)

        self.assertTrue(
            set(split.train_scenarios).isdisjoint(split.validation_scenarios)
        )
        self.assertTrue(set(split.train_scenarios).isdisjoint(split.test_scenarios))
        self.assertTrue(
            set(split.validation_scenarios).isdisjoint(split.test_scenarios)
        )

        self.assertEqual(split.train[0].inputs.shape, (13, 3, 4))
        self.assertEqual(split.train[0].target.shape, (3, 3, 4))

    def test_normalization_uses_training_transitions_only(self):
        split = prepare_harbour_dataset(self.dataset_path)
        normalization = fit_normalization(split.train)

        self.assertEqual(normalization.input_mean.shape, (1, 13, 1, 1))
        self.assertEqual(normalization.target_mean.shape, (1, 3, 1, 1))

        self.assertTrue(np.isfinite(normalization.input_std).all())
        self.assertTrue(np.all(normalization.input_std > 0))


class HarbourTrainingIntegrationTests(SimpleTestCase):
    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.dataset_path = Path(self.temp_directory.name) / "harbour.nc"
        self.checkpoint_path = Path(self.temp_directory.name) / "harbour-test.pt"
        write_synthetic_dataset(self.dataset_path)

    def tearDown(self):
        self.temp_directory.cleanup()

    def test_training_checkpoint_and_autoregressive_rollout(self):
        from port_twin_app.services.marine_ai.harbour_evaluation import (
            evaluate_autoregressive,
            load_harbour_checkpoint,
        )
        from port_twin_app.services.marine_ai.harbour_training import (
            HarbourTrainingConfig,
            train_harbour_model,
        )

        split = prepare_harbour_dataset(self.dataset_path)

        result = train_harbour_model(
            split=split,
            checkpoint_path=self.checkpoint_path,
            config=HarbourTrainingConfig(
                epochs=1,
                batch_size=4,
                patience=1,
                width=4,
                modes_x=2,
                modes_y=2,
                layers=1,
                padding=1,
                seed=42,
            ),
            device="cpu",
        )

        self.assertTrue(self.checkpoint_path.exists())
        self.assertEqual(result["best_epoch"], 1)

        model, normalization, _ = load_harbour_checkpoint(
            self.checkpoint_path,
            device="cpu",
        )

        metrics = evaluate_autoregressive(
            model=model,
            split=split,
            normalization=normalization,
            device="cpu",
        )

        self.assertEqual(len(metrics["test_scenarios"]), 3)
        self.assertEqual(len(metrics["per_lead_time"]), 12)
        self.assertIn(
            "water_level_m_rmse",
            metrics["overall"]["model"],
        )
        self.assertIn(
            "current_u_ms_rmse",
            metrics["overall"]["persistence"],
        )
