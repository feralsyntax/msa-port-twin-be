"""Tests for preparing assembled datasets as shallow-water forcing."""

import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xarray as xr
from django.test import SimpleTestCase
from pyproj import Transformer

from port_twin_app.services.marine_data.shallow_water.preparation import (
    prepare_era5_wind_forcing,
)


class ERA5WindPreparationTests(SimpleTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.dataset_path = Path(self.temp_dir.name) / "era5_daily.nc"

        self.start_time = datetime(2020, 1, 1, tzinfo=UTC)

        self.domain = self._make_domain()
        self._write_dataset()

    def _make_domain(self):
        transformer = Transformer.from_crs(
            "EPSG:4326",
            "EPSG:32737",
            always_xy=True,
        )

        centre_x, centre_y = transformer.transform(40.0, -4.0)

        easting = np.array([centre_x - 250.0, centre_x + 250.0])
        northing = np.array([centre_y - 250.0, centre_y + 250.0])

        return SimpleNamespace(
            easting_m=easting,
            northing_m=northing,
            bathymetry_m=np.full((2, 2), 30.0),
            water_mask=np.ones((2, 2), dtype=bool),
            grid_spacing_m=500.0,
            projected_crs="EPSG:32737",
            source_vertical_reference="synthetic-test",
            source_dataset_version="synthetic-test",
        )

    def _write_dataset(self):
        times = np.array(
            [
                "2020-01-01",
                "2020-01-02",
                "2020-01-03",
            ],
            dtype="datetime64[ns]",
        )

        latitude = np.linspace(-5.0, -3.0, 9)
        longitude = np.linspace(39.0, 41.0, 9)

        shape = (3, latitude.size, longitude.size)

        u10 = np.stack(
            [
                np.full((9, 9), 2.0),
                np.full((9, 9), 4.0),
                np.full((9, 9), 6.0),
            ]
        )

        v10 = np.stack(
            [
                np.full((9, 9), -1.0),
                np.full((9, 9), -2.0),
                np.full((9, 9), -3.0),
            ]
        )

        self.assertEqual(u10.shape, shape)
        self.assertEqual(v10.shape, shape)

        dataset = xr.Dataset(
            data_vars={
                "u10": (
                    ("valid_time", "latitude", "longitude"),
                    u10,
                    {"units": "m s-1"},
                ),
                "v10": (
                    ("valid_time", "latitude", "longitude"),
                    v10,
                    {"units": "m s-1"},
                ),
            },
            coords={
                "valid_time": times,
                "latitude": latitude[::-1],
                "longitude": longitude,
            },
            attrs={
                "source_product": "synthetic ERA5 daily mean test",
            },
        )

        # The latitude coordinate is descending, so reverse the data rows
        # to keep each value associated with its original geographic point.
        dataset["u10"] = dataset["u10"].isel(latitude=slice(None, None, -1))
        dataset["v10"] = dataset["v10"].isel(latitude=slice(None, None, -1))

        dataset.to_netcdf(self.dataset_path)
        dataset.close()

    def prepare(self, duration_seconds=86400.0, **overrides):
        arguments = {
            "domain": self.domain,
            "start_time": self.start_time,
            "duration_seconds": duration_seconds,
            "dataset_path": self.dataset_path,
        }
        arguments.update(overrides)

        return prepare_era5_wind_forcing(**arguments)

    def test_prepares_wind_fields_on_solver_grid(self):
        forcing = self.prepare()

        self.assertEqual(forcing.wind_u_ms.shape, (2, 2, 2))
        self.assertEqual(forcing.wind_v_ms.shape, (2, 2, 2))

        np.testing.assert_allclose(forcing.wind_u_ms[0], 2.0)
        np.testing.assert_allclose(forcing.wind_v_ms[0], -1.0)

        self.assertEqual(forcing.wind_interpolation_method, "previous")

    def test_daily_mean_wind_is_piecewise_constant(self):
        forcing = self.prepare(duration_seconds=2 * 86400.0)

        np.testing.assert_array_equal(
            forcing.wind_time_seconds,
            [0.0, 86400.0, 172800.0],
        )

        wind_u, wind_v = forcing.wind_at(12 * 3600.0)
        np.testing.assert_allclose(wind_u, 2.0)
        np.testing.assert_allclose(wind_v, -1.0)

        wind_u, wind_v = forcing.wind_at(86400.0)
        np.testing.assert_allclose(wind_u, 4.0)
        np.testing.assert_allclose(wind_v, -2.0)

        # Endpoint holds the final simulated day's mean rather than
        # switching to the next day's ERA5 record.
        wind_u, wind_v = forcing.wind_at(172800.0)
        np.testing.assert_allclose(wind_u, 4.0)
        np.testing.assert_allclose(wind_v, -2.0)

    def test_preparation_does_not_create_initial_currents_or_water_levels(self):
        forcing = self.prepare()

        self.assertIsNone(forcing.initial_water_level_m)
        self.assertIsNone(forcing.initial_current_u_ms)
        self.assertIsNone(forcing.initial_current_v_ms)

    def test_preparation_attaches_source_provenance(self):
        forcing = self.prepare()

        metadata = json.loads(forcing.source_metadata_json)

        self.assertEqual(metadata["source_dataset"], "era5_daily.nc")
        self.assertEqual(metadata["source_temporal_semantics"], "daily mean")
        self.assertEqual(
            metadata["temporal_interpolation"],
            "previous; piecewise constant daily means",
        )
        self.assertEqual(
            metadata["spatial_interpolation"],
            "bilinear in EPSG:4326",
        )
        self.assertFalse(metadata["spatial_extrapolation"])
        self.assertEqual(metadata["target_crs"], "EPSG:32737")
        self.assertEqual(metadata["target_water_cells"], 4)

    def test_preparation_requires_timezone_aware_start(self):
        with self.assertRaises(ValueError):
            self.prepare(
                start_time=datetime(2020, 1, 1),
            )

    def test_preparation_requires_midnight_utc(self):
        with self.assertRaises(ValueError):
            self.prepare(
                start_time=datetime(2020, 1, 1, 12, tzinfo=UTC),
            )

    def test_preparation_requires_exact_available_daily_timestamp(self):
        with self.assertRaises(ValueError):
            self.prepare(
                start_time=datetime(2020, 1, 4, tzinfo=UTC),
            )

    def test_preparation_rejects_insufficient_source_time_coverage(self):
        with self.assertRaises(ValueError):
            self.prepare(duration_seconds=4 * 86400.0)
