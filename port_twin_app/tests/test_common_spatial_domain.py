import numpy as np
import xarray as xr
from django.test import SimpleTestCase

from port_twin_app.services.marine_data.domains.spatial_model import (
    COMMON_GRID,
)
from port_twin_app.services.marine_data.preparation.common_spatial_domain import (
    build_common_spatial_domain,
)


def synthetic_projected_source():
    shape = COMMON_GRID.shape

    elevation = np.full(shape, -20.0, dtype=np.float32)
    tid = np.full(shape, 40.0, dtype=np.float32)
    coverage = np.ones(shape, dtype=bool)

    # Explicit land and ambiguous cells.
    elevation[0, 0] = 5.0
    tid[0, 0] = 0

    elevation[0, 1] = 5.0
    tid[0, 1] = 14

    elevation[0, 2] = np.nan
    tid[0, 2] = np.nan

    return xr.Dataset(
        data_vars={
            "elevation_m": (
                ("northing", "easting"),
                elevation,
            ),
            "bathymetry_m": (
                ("northing", "easting"),
                np.where(elevation < 0, -elevation, np.nan),
            ),
            "tid": (
                ("northing", "easting"),
                tid,
            ),
            "source_coverage": (
                ("northing", "easting"),
                coverage,
            ),
        },
        coords={
            "easting": (
                "easting",
                COMMON_GRID.easting_first
                + np.arange(COMMON_GRID.width) * COMMON_GRID.resolution_m,
            ),
            "northing": (
                "northing",
                COMMON_GRID.northing_first
                + np.arange(COMMON_GRID.height) * COMMON_GRID.resolution_m,
            ),
        },
        attrs={
            "projected_crs": COMMON_GRID.crs,
            "grid_resolution_m": COMMON_GRID.resolution_m,
        },
    )


class CommonSpatialDomainTests(SimpleTestCase):
    def test_preserves_common_grid_dimensions_and_coordinates(self):
        dataset = build_common_spatial_domain(synthetic_projected_source())

        self.assertEqual(dataset.sizes["easting"], COMMON_GRID.width)
        self.assertEqual(dataset.sizes["northing"], COMMON_GRID.height)
        self.assertEqual(dataset.attrs["projected_crs"], "EPSG:32737")
        self.assertEqual(dataset.attrs["grid_resolution_m"], 250)

    def test_adds_distinct_preliminary_gebco_masks(self):
        dataset = build_common_spatial_domain(synthetic_projected_source())

        self.assertTrue(dataset.land_mask.values[0, 0])
        self.assertTrue(dataset.unclassified_mask.values[0, 1])
        self.assertTrue(dataset.unclassified_mask.values[0, 2])
        self.assertTrue(dataset.preliminary_water_mask.values[1, 1])

    def test_source_supported_water_requires_existing_coverage(self):
        source = synthetic_projected_source()
        source["source_coverage"].values[1, 1] = False

        dataset = build_common_spatial_domain(source)

        self.assertTrue(dataset.preliminary_water_mask.values[1, 1])
        self.assertFalse(dataset.source_supported_water_mask.values[1, 1])

    def test_adds_computational_extent_masks(self):
        dataset = build_common_spatial_domain(synthetic_projected_source())

        self.assertTrue(dataset.approaches_extent_mask.values.any())
        self.assertTrue(dataset.port_operations_extent_mask.values.any())

        self.assertTrue(
            np.all(
                dataset.port_operations_extent_mask.values
                <= dataset.approaches_extent_mask.values
            )
        )

    def test_does_not_claim_navigability_or_fairway_geometry(self):
        dataset = build_common_spatial_domain(synthetic_projected_source())

        self.assertEqual(dataset.attrs["navigability_assessment"], "not_established")
        self.assertEqual(dataset.attrs["fairway_geometry_status"], "not_digitised")

    def test_rejects_a_different_grid_resolution(self):
        source = synthetic_projected_source()
        source.attrs["grid_resolution_m"] = 100

        with self.assertRaises(ValueError):
            build_common_spatial_domain(source)
