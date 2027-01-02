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
from scripts.train_harbour_fno import (
    inspect_assembled_products,
    write_experiment_report,
    write_json,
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


class HarbourExperimentRunnerTests(SimpleTestCase):
    PRODUCT_FILES = {
        "hydrodynamic_scenarios": "marine_shallow_water_scenarios.nc",
        "static_spatial": "marine_static_spatial.nc",
        "wind_daily": "marine_era5_daily.nc",
        "ocean_daily": "marine_glorys_daily.nc",
        "ocean_hourly": "marine_glorys_hourly.nc",
        "optical_quarterly": "marine_landsat_quarterly.nc",
        "tide_gauge": "marine_uhslc_observations.nc",
    }

    def setUp(self):
        import h5py

        self.temp_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_directory.name)
        self.manifest_path = self.root / "assembly_manifest.json"

        # Supervised shallow-water scenario product.
        coordinates = {
            "scenario": ["scenario_01"],
            "time_seconds": [0],
            "northing": [9521250, 9521500],
            "easting": [561500, 561750],
        }
        scenario = xr.Dataset(
            data_vars={
                "water_level_m": (
                    ("scenario", "time_seconds", "northing", "easting"),
                    np.ones((1, 1, 2, 2), dtype=np.float32),
                ),
                "current_u_ms": (
                    ("scenario", "time_seconds", "northing", "easting"),
                    np.ones((1, 1, 2, 2), dtype=np.float32),
                ),
                "current_v_ms": (
                    ("scenario", "time_seconds", "northing", "easting"),
                    np.ones((1, 1, 2, 2), dtype=np.float32),
                ),
                "bathymetry_m": (
                    ("scenario", "northing", "easting"),
                    np.full((1, 2, 2), 10.0, dtype=np.float32),
                ),
                "water_mask": (
                    ("scenario", "northing", "easting"),
                    np.ones((1, 2, 2), dtype=np.float32),
                ),
            },
            coords=coordinates,
        )
        scenario.attrs["grid_crs"] = "EPSG:32737"
        scenario.to_netcdf(self.root / self.PRODUCT_FILES["hydrodynamic_scenarios"])

        # Static spatial product sharing the scenario grid.
        static = xr.Dataset(
            data_vars={
                "bathymetry_m": (
                    ("northing", "easting"),
                    np.full((2, 2), 10.0, dtype=np.float32),
                ),
                "elevation_m": (
                    ("northing", "easting"),
                    np.full((2, 2), -10.0, dtype=np.float32),
                ),
                "connected_computational_water_mask": (
                    ("northing", "easting"),
                    np.ones((2, 2), dtype=np.int8),
                ),
            },
            coords={
                "northing": coordinates["northing"],
                "easting": coordinates["easting"],
            },
        )
        static.attrs["horizontal_crs"] = "EPSG:32737"
        static.to_netcdf(self.root / self.PRODUCT_FILES["static_spatial"])

        # Regional and observational products.
        variables = {
            "wind_daily": ("u10", "v10"),
            "ocean_daily": ("zos", "uo", "vo"),
            "ocean_hourly": ("zos", "uo", "vo"),
            "tide_gauge": ("sea_level",),
        }
        for product, names in variables.items():
            dataset = xr.Dataset(
                {name: (("time",), np.array([1.0], dtype=np.float32)) for name in names}
            )
            dataset.to_netcdf(self.root / self.PRODUCT_FILES[product])

        # Landsat is a grouped NetCDF/HDF5 product.
        landsat_path = self.root / self.PRODUCT_FILES["optical_quarterly"]
        with h5py.File(landsat_path, "w") as dataset:
            for group_name in ("approaches", "port_operations"):
                group = dataset.create_group(group_name)
                group.create_dataset(
                    "surface_reflectance",
                    data=np.ones((1, 4, 2, 2), dtype=np.float32),
                )

        manifest = {
            "status": "assembled",
            "assembly_products": [
                {"id": key, "path": filename}
                for key, filename in self.PRODUCT_FILES.items()
            ],
            "validation": {
                "status": "completed",
                "outcome": "pass_with_warnings",
            },
        }
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def tearDown(self):
        self.temp_directory.cleanup()

    def test_inventories_and_validates_all_seven_products(self):
        inventory, resolved = inspect_assembled_products(self.manifest_path)

        self.assertEqual(inventory["product_count"], 7)
        self.assertEqual(len(inventory["products"]), 7)
        self.assertEqual(set(resolved), set(self.PRODUCT_FILES))
        self.assertTrue(
            all(
                product["validation"] == "passed"
                for product in inventory["products"].values()
            )
        )
        self.assertEqual(
            inventory["assembly_validation"]["outcome"],
            "pass_with_warnings",
        )
        self.assertEqual(
            inventory["static_scenario_compatibility"]["status"],
            "passed",
        )
        self.assertEqual(
            inventory["manifest"],
            "assembly_manifest.json",
        )

        for product in inventory["products"].values():
            self.assertFalse(Path(product["path"]).is_absolute())

        self.assertEqual(
            inventory["products"]["static_spatial"]["schema"]["crs"],
            {
                "identifier": "EPSG:32737",
                "source": "global_attribute:horizontal_crs",
            },
        )

        self.assertEqual(
            inventory["products"]["hydrodynamic_scenarios"]["schema"]["crs"],
            {
                "identifier": "EPSG:32737",
                "source": "global_attribute:grid_crs",
            },
        )

    def test_rejects_product_missing_required_variables(self):
        bad_path = self.root / self.PRODUCT_FILES["wind_daily"]
        xr.Dataset({"u10": (("time",), np.array([1.0], dtype=np.float32))}).to_netcdf(
            bad_path, mode="w"
        )

        with self.assertRaisesRegex(
            ValueError,
            "missing required variables",
        ):
            inspect_assembled_products(self.manifest_path)

    def test_rejects_static_scenario_bathymetry_mismatch(self):
        static_path = self.root / self.PRODUCT_FILES["static_spatial"]
        static = xr.Dataset(
            data_vars={
                "bathymetry_m": (
                    ("northing", "easting"),
                    np.full((2, 2), 99.0, dtype=np.float32),
                ),
                "elevation_m": (
                    ("northing", "easting"),
                    np.full((2, 2), -99.0, dtype=np.float32),
                ),
                "connected_computational_water_mask": (
                    ("northing", "easting"),
                    np.ones((2, 2), dtype=np.int8),
                ),
            },
            coords={
                "northing": [9521250, 9521500],
                "easting": [561500, 561750],
            },
        )
        static.to_netcdf(static_path, mode="w")

        with self.assertRaisesRegex(
            ValueError,
            "Static/scenario consistency checks failed",
        ):
            inspect_assembled_products(self.manifest_path)

    def test_writes_inventory_and_experiment_report(self):
        inventory, _ = inspect_assembled_products(self.manifest_path)

        inventory_path = self.root / "inventory.json"
        report_path = self.root / "report.md"

        write_json(inventory_path, inventory)
        write_experiment_report(
            report_path,
            inventory,
            {"device": "cpu"},
            {
                "model_version": "harbour-fno-0.1.0",
                "best_epoch": 1,
                "best_validation_loss": 0.25,
            },
            {
                "overall": {
                    "model": {"water_level_m_rmse": 0.1},
                    "persistence": {"water_level_m_rmse": 0.2},
                }
            },
        )

        self.assertTrue(inventory_path.is_file())
        self.assertTrue(report_path.is_file())
        self.assertEqual(
            json.loads(inventory_path.read_text())["product_count"],
            7,
        )

        report = report_path.read_text()
        self.assertIn("Experiment design", report)
        self.assertIn("Limitations", report)
        self.assertIn("pass", report.lower())
