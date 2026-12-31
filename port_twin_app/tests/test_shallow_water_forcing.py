"""Tests for environmental forcing of the shallow-water solver."""

from types import SimpleNamespace

import numpy as np
from django.test import SimpleTestCase

from port_twin_app.services.marine_data.shallow_water import (
    ShallowWaterConfig,
    ShallowWaterForcing,
)
from port_twin_app.services.marine_data.shallow_water.solver import (
    run_shallow_water_simulation,
)


class ShallowWaterForcingTests(SimpleTestCase):
    def setUp(self):
        self.ny = 8
        self.nx = 10
        self.shape = (self.ny, self.nx)

        self.domain = SimpleNamespace(
            bathymetry_m=np.full(self.shape, 20.0),
            water_mask=np.ones(self.shape, dtype=bool),
            easting_m=np.arange(self.nx) * 250.0,
            northing_m=np.arange(self.ny) * 250.0,
            grid_spacing_m=250.0,
            projected_crs="EPSG:32737",
            source_vertical_reference="synthetic-test",
            source_dataset_version="synthetic-test",
            source_sha256="a" * 64,
        )

        self.times = np.array([0.0, 60.0, 120.0])

    def make_forcing(self, **overrides):
        """Build a valid forcing object, allowing individual fields to vary."""
        wind_u = np.full((3, self.ny, self.nx), 5.0)
        wind_v = np.zeros_like(wind_u)

        values = {
            "initial_current_u_ms": np.full(self.shape, 0.1),
            "initial_current_v_ms": np.zeros(self.shape),
            "wind_time_seconds": self.times,
            "wind_u_ms": wind_u,
            "wind_v_ms": wind_v,
            "east_boundary_time_seconds": self.times,
            "east_boundary_water_level_m": np.array(
                [
                    np.zeros(self.ny),
                    np.full(self.ny, 0.1),
                    np.full(self.ny, 0.2),
                ]
            ),
        }
        values.update(overrides)
        return ShallowWaterForcing(**values)

    def test_wind_forcing_is_linearly_interpolated(self):
        forcing = self.make_forcing(
            wind_u_ms=np.stack(
                [
                    np.zeros(self.shape),
                    np.full(self.shape, 10.0),
                    np.full(self.shape, 20.0),
                ]
            ),
            wind_v_ms=np.stack(
                [
                    np.zeros(self.shape),
                    np.full(self.shape, 4.0),
                    np.full(self.shape, 8.0),
                ]
            ),
        )

        wind_u, wind_v = forcing.wind_at(30.0)

        np.testing.assert_allclose(wind_u, 5.0)
        np.testing.assert_allclose(wind_v, 2.0)

    def test_east_boundary_is_linearly_interpolated(self):
        forcing = self.make_forcing()

        boundary = forcing.east_boundary_at(30.0)

        np.testing.assert_allclose(boundary, 0.05)

    def test_wind_forcing_rejects_time_extrapolation(self):
        forcing = self.make_forcing()

        with self.assertRaises(ValueError):
            forcing.wind_at(121.0)

        with self.assertRaises(ValueError):
            forcing.wind_at(-1.0)

    def test_boundary_forcing_rejects_time_extrapolation(self):
        forcing = self.make_forcing()

        with self.assertRaises(ValueError):
            forcing.east_boundary_at(121.0)

    def test_initial_current_components_must_be_supplied_together(self):
        with self.assertRaises(ValueError):
            ShallowWaterForcing(
                initial_current_u_ms=np.zeros(self.shape),
            )

    def test_wind_fields_must_be_supplied_together(self):
        with self.assertRaises(ValueError):
            ShallowWaterForcing(
                wind_time_seconds=self.times,
                wind_u_ms=np.zeros((3, self.ny, self.nx)),
            )

    def test_wind_arrays_must_match_time_and_spatial_dimensions(self):
        with self.assertRaises(ValueError):
            self.make_forcing(
                wind_u_ms=np.zeros((2, self.ny, self.nx)),
            )

    def test_forcing_rejects_non_increasing_time_coordinates(self):
        with self.assertRaises(ValueError):
            self.make_forcing(
                wind_time_seconds=np.array([0.0, 60.0, 60.0]),
            )

    def test_forcing_rejects_non_finite_values(self):
        wind_u = np.full((3, self.ny, self.nx), 5.0)
        wind_u[1, 2, 3] = np.nan

        with self.assertRaises(ValueError):
            self.make_forcing(wind_u_ms=wind_u)

    def test_forcing_validates_initial_field_shape_against_domain(self):
        forcing = self.make_forcing(
            initial_current_u_ms=np.zeros((self.ny - 1, self.nx)),
            initial_current_v_ms=np.zeros((self.ny - 1, self.nx)),
        )

        with self.assertRaises(ValueError):
            forcing.validate_for_domain(
                self.domain.water_mask,
                duration_seconds=120.0,
            )

    def test_forcing_validates_wind_spatial_shape_against_domain(self):
        forcing = self.make_forcing(
            wind_u_ms=np.zeros((3, self.ny - 1, self.nx)),
            wind_v_ms=np.zeros((3, self.ny - 1, self.nx)),
        )

        with self.assertRaises(ValueError):
            forcing.validate_for_domain(
                self.domain.water_mask,
                duration_seconds=120.0,
            )

    def test_forcing_must_cover_simulation_duration(self):
        forcing = self.make_forcing(
            wind_time_seconds=np.array([0.0, 60.0]),
            wind_u_ms=np.zeros((2, self.ny, self.nx)),
            wind_v_ms=np.zeros((2, self.ny, self.nx)),
            east_boundary_time_seconds=np.array([0.0, 60.0]),
            east_boundary_water_level_m=np.zeros((2, self.ny)),
        )

        with self.assertRaises(ValueError):
            forcing.validate_for_domain(
                self.domain.water_mask,
                duration_seconds=120.0,
            )

    def test_forcing_validates_boundary_northing_dimension(self):
        forcing = self.make_forcing(
            east_boundary_water_level_m=np.zeros((3, self.ny - 1)),
        )

        with self.assertRaises(ValueError):
            forcing.validate_for_domain(
                self.domain.water_mask,
                duration_seconds=120.0,
            )

    def test_solver_applies_initial_current_conditions(self):
        initial_u = np.full(self.shape, 0.1)
        initial_v = np.full(self.shape, -0.05)

        forcing = self.make_forcing(
            initial_current_u_ms=initial_u,
            initial_current_v_ms=initial_v,
            wind_u_ms=np.zeros((3, self.ny, self.nx)),
            wind_v_ms=np.zeros((3, self.ny, self.nx)),
            east_boundary_water_level_m=np.zeros((3, self.ny)),
        )

        result = run_shallow_water_simulation(
            self.domain,
            ShallowWaterConfig(
                duration_seconds=120,
                output_interval_seconds=60,
                wind_u_ms=0.0,
                wind_v_ms=0.0,
            ),
            forcing=forcing,
        )

        np.testing.assert_allclose(
            result.current_u_ms.isel(time_seconds=0).values,
            initial_u,
        )
        np.testing.assert_allclose(
            result.current_v_ms.isel(time_seconds=0).values,
            initial_v,
        )

    def test_solver_uses_environmental_forcing_metadata(self):
        forcing = self.make_forcing()

        result = run_shallow_water_simulation(
            self.domain,
            ShallowWaterConfig(
                duration_seconds=120,
                output_interval_seconds=60,
            ),
            forcing=forcing,
        )

        self.assertTrue(result.attrs["environmental_forcing"])
        self.assertEqual(
            result.attrs["wind_forcing"],
            "time-varying spatial fields",
        )
        self.assertEqual(
            result.attrs["east_boundary_forcing"],
            "time-varying supplied water levels",
        )

        self.assertTrue(np.isfinite(result.current_u_ms.values).all())
        self.assertTrue(np.isfinite(result.current_v_ms.values).all())
        self.assertTrue(np.isfinite(result.water_level_m.values).all())

    def test_wind_forcing_can_use_previous_sample_interpolation(self):
        forcing = self.make_forcing(
            wind_time_seconds=np.array([0.0, 60.0, 120.0]),
            wind_u_ms=np.stack(
                [
                    np.zeros(self.shape),
                    np.full(self.shape, 10.0),
                    np.full(self.shape, 20.0),
                ]
            ),
            wind_v_ms=np.zeros((3, self.ny, self.nx)),
            wind_interpolation_method="previous",
        )

        wind_u, _ = forcing.wind_at(59.999)
        np.testing.assert_allclose(wind_u, 0.0)

        wind_u, _ = forcing.wind_at(60.0)
        np.testing.assert_allclose(wind_u, 10.0)

        wind_u, _ = forcing.wind_at(119.999)
        np.testing.assert_allclose(wind_u, 10.0)

    def test_invalid_wind_interpolation_method_is_rejected(self):
        with self.assertRaises(ValueError):
            ShallowWaterForcing(
                wind_interpolation_method="nearest",
            )

    def test_source_metadata_must_be_valid_json_object(self):
        with self.assertRaises(ValueError):
            ShallowWaterForcing(
                source_metadata_json="not-json",
            )

        with self.assertRaises(ValueError):
            ShallowWaterForcing(
                source_metadata_json='["not", "an", "object"]',
            )
