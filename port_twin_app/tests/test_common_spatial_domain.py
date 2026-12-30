import numpy as np
import xarray as xr
from django.test import SimpleTestCase
from pyproj import Transformer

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


def synthetic_geographic_classification_source():
    """Small geographic GEBCO fixture around four common-grid cells."""
    transformer = Transformer.from_crs(
        COMMON_GRID.crs,
        "EPSG:4326",
        always_xy=True,
    )

    easting = COMMON_GRID.easting_first + np.array([10, 11]) * COMMON_GRID.resolution_m
    northing = (
        COMMON_GRID.northing_first + np.array([10, 11]) * COMMON_GRID.resolution_m
    )

    east, north = np.meshgrid(easting, northing)
    longitude, latitude = transformer.transform(east, north)

    return xr.Dataset(
        data_vars={
            "tid": (
                ("latitude", "longitude"),
                np.array(
                    [
                        [0, 40],
                        [14, 10],
                    ],
                    dtype=np.float32,
                ),
            ),
            "elevation_m": (
                ("latitude", "longitude"),
                np.array(
                    [
                        [5, -20],
                        [5, -30],
                    ],
                    dtype=np.float32,
                ),
            ),
        },
        coords={
            "longitude": ("longitude", longitude[0, :]),
            "latitude": ("latitude", latitude[:, 0]),
        },
    )


class GeographicClassificationIntegrationTests(SimpleTestCase):
    def test_resamples_original_geographic_classifications(self):
        dataset = build_common_spatial_domain(
            source_dataset=synthetic_projected_source(),
            classification_dataset=synthetic_geographic_classification_source(),
        )

        # The four source classifications should transfer to their
        # corresponding common-grid cells.
        self.assertTrue(dataset.land_mask.values[10, 10])
        self.assertTrue(dataset.preliminary_water_mask.values[10, 11])
        self.assertTrue(dataset.unclassified_mask.values[11, 10])
        self.assertTrue(dataset.preliminary_water_mask.values[11, 11])

        np.testing.assert_array_equal(
            dataset.gebco_source_tid.values[10:12, 10:12],
            np.array(
                [
                    [0, 40],
                    [14, 10],
                ],
                dtype=np.float32,
            ),
        )

        # Classification coverage must not extend indefinitely beyond
        # the nearest valid geographic source cells.
        self.assertFalse(dataset.source_classification_coverage_mask.values[100, 100])

        # The resampling path must record its method and distance threshold.
        self.assertEqual(
            dataset.attrs["classification_resampling_method"],
            "nearest_neighbour",
        )
        self.assertGreater(
            dataset.attrs["classification_distance_limit_m"],
            0,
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

    def test_adds_connected_and_disconnected_computational_water_masks(self):
        dataset = build_common_spatial_domain(synthetic_projected_source())

        connected = dataset.connected_computational_water_mask.values
        supported = dataset.source_supported_water_mask.values
        disconnected = dataset.disconnected_source_supported_water_mask.values

        np.testing.assert_array_equal(
            connected | disconnected,
            supported,
        )
        self.assertFalse(np.any(connected & disconnected))

    def test_records_functional_zone_metadata(self):
        import json

        dataset = build_common_spatial_domain(synthetic_projected_source())
        zones = {
            zone["name"]: zone for zone in json.loads(dataset.attrs["functional_zones"])
        }

        self.assertEqual(len(zones), 4)
        self.assertEqual(
            zones["entrance_channel"]["extent_status"],
            "boundary_not_defined",
        )
        self.assertIsNone(zones["entrance_channel"]["geographic_bounds"])
        self.assertEqual(
            zones["port_operations"]["parent_zone"],
            "kilindini_harbour",
        )

    def test_records_computational_water_mask_method_and_counts(self):
        dataset = build_common_spatial_domain(synthetic_projected_source())

        self.assertEqual(
            dataset.attrs["computational_water_mask_method"],
            "largest_four_neighbour_connected_component",
        )
        self.assertEqual(
            dataset.attrs["connected_computational_water_cell_count"],
            int(dataset.connected_computational_water_mask.sum()),
        )
