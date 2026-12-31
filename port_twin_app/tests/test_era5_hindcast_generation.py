import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import xarray as xr
from django.test import SimpleTestCase

from port_twin_app.services.marine_data.generation.hindcast import (
    generate_era5_hindcast_datasets,
)


class ERA5HindcastGenerationTests(SimpleTestCase):
    def test_requires_at_least_one_start_date(self):
        with self.assertRaisesMessage(ValueError, "At least one"):
            generate_era5_hindcast_datasets(start_dates=())

    def test_requires_midnight_utc_start_dates(self):
        with self.assertRaisesMessage(ValueError, "00:00 UTC"):
            generate_era5_hindcast_datasets(
                start_dates=("2022-01-01T06:00:00Z",)
            )

    def test_rejects_duplicate_start_dates(self):
        with self.assertRaisesMessage(ValueError, "unique"):
            generate_era5_hindcast_datasets(
                start_dates=("2022-01-01", "2022-01-01T00:00:00Z")
            )

    @patch(
        "port_twin_app.services.marine_data.generation.hindcast."
        "run_shallow_water_simulation"
    )
    @patch(
        "port_twin_app.services.marine_data.generation.hindcast."
        "prepare_era5_wind_forcing"
    )
    def test_generates_netcdf_and_provenance(
        self,
        prepare_forcing,
        run_simulation,
    ):
        domain = SimpleNamespace(
            source_file="bathymetry.nc",
            source_sha256="test-sha256",
            source_dataset_version="test-v1",
            source_vertical_reference="height_above_mean_sea_level",
            projected_crs="EPSG:32737",
            grid_spacing_m=250.0,
            total_water_cells=10,
            excluded_water_cells=2,
        )

        forcing = SimpleNamespace(
            source_metadata_json=json.dumps(
                {
                    "source_dataset": "marine_era5_daily.nc",
                    "source_temporal_semantics": "daily mean",
                    "temporal_interpolation": "previous",
                }
            )
        )
        prepare_forcing.return_value = forcing

        run_simulation.return_value = xr.Dataset(
            data_vars={
                "water_volume_m3": (
                    ("time_seconds",),
                    np.array([1000.0, 1012.0, 1020.0]),
                ),
                "boundary_volume_exchange_m3": (
                    ("time_seconds",),
                    np.array([0.0, 12.0, 20.0]),
                ),
            },
            coords={
                "time_seconds": np.array([0.0, 3600.0, 7200.0]),
            },
            attrs={
                "numerical_flux": "Rusanov",
                "time_integrator": "SSP-RK2",
            },
        )

        with tempfile.TemporaryDirectory() as directory:
            generated = generate_era5_hindcast_datasets(
                start_dates=("2022-01-01",),
                output_directory=directory,
                duration_seconds=7200,
                output_interval_seconds=3600,
                domain=domain,
            )

            netcdf_path = generated["20220101"]
            provenance_path = Path(directory) / (
                "era5_hindcast_20220101.provenance.json"
            )

            self.assertTrue(netcdf_path.is_file())
            self.assertTrue(provenance_path.is_file())

            with xr.open_dataset(netcdf_path, engine="h5netcdf") as result:
                np.testing.assert_allclose(
                    result["mass_balance_residual_m3"].values,
                    [0.0, 0.0, 0.0],
                )
                self.assertEqual(
                    result.attrs["data_classification"],
                    "simulated_hindcast",
                )
                self.assertEqual(
                    result.attrs["simulation_start_time_utc"],
                    "2022-01-01T00:00:00+00:00",
                )

            provenance = json.loads(
                provenance_path.read_text(encoding="utf-8")
            )
            self.assertEqual(
                provenance["forcing"]["wind"]["source_dataset"],
                "marine_era5_daily.nc",
            )
            self.assertFalse(
                provenance["forcing"]["tide"][
                    "calibrated_to_local_observations"
                ]
            )
            self.assertEqual(
                provenance["data_classification"],
                "simulated_hindcast",
            )

        prepare_forcing.assert_called_once()
        run_simulation.assert_called_once()
