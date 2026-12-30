import numpy as np
from django.test import SimpleTestCase

from port_twin_app.services.marine_data.domains.spatial_model import (
    APPROACHES_AREA,
    COMMON_GRID,
    ENTRANCE_CHANNEL,
    FUNCTIONAL_ZONES,
    KILINDINI_HARBOUR,
    PORT_OPERATIONS_AREA,
    ComputationalGrid,
    derive_connected_water_mask,
    derive_gebco_masks,
    get_functional_zone,
    validate_functional_zones,
)


class ComputationalGridTests(SimpleTestCase):
    def test_common_grid_matches_existing_approaches_grid(self):
        self.assertEqual(COMMON_GRID.crs, "EPSG:32737")
        self.assertEqual(COMMON_GRID.resolution_m, 250)
        self.assertEqual(COMMON_GRID.shape, (199, 131))

    def test_common_grid_cell_edge_bounds(self):
        self.assertEqual(
            COMMON_GRID.cell_edge_bounds,
            (561375.0, 9521125.0, 594125.0, 9570875.0),
        )

    def test_rejects_inconsistent_grid_dimensions(self):
        with self.assertRaises(ValueError):
            ComputationalGrid(
                crs="EPSG:32737",
                resolution_m=250,
                easting_first=561500,
                easting_last=594000,
                easting_count=130,
                northing_first=9521250,
                northing_last=9570750,
                northing_count=199,
            )


class FunctionalZoneTests(SimpleTestCase):
    def test_registry_contains_four_required_functional_zones(self):
        self.assertEqual(
            {zone.name for zone in FUNCTIONAL_ZONES},
            {
                "approaches",
                "entrance_channel",
                "kilindini_harbour",
                "port_operations",
            },
        )
        validate_functional_zones()

    def test_existing_extents_are_not_misrepresented_as_boundaries(self):
        self.assertEqual(
            APPROACHES_AREA.extent_status,
            "computational_extent_only",
        )
        self.assertEqual(
            PORT_OPERATIONS_AREA.extent_status,
            "computational_extent_only",
        )

    def test_undefined_geometries_remain_explicitly_unresolved(self):
        self.assertIsNone(ENTRANCE_CHANNEL.extent)
        self.assertIsNone(KILINDINI_HARBOUR.extent)

    def test_functional_zone_lookup(self):
        self.assertEqual(
            get_functional_zone("entrance_channel"),
            ENTRANCE_CHANNEL,
        )

    def test_unknown_functional_zone_is_rejected(self):
        with self.assertRaises(ValueError):
            get_functional_zone("unknown")

    def test_functional_zone_relationships(self):
        self.assertEqual(
            ENTRANCE_CHANNEL.connects_zones,
            ("approaches", "kilindini_harbour"),
        )
        self.assertEqual(
            PORT_OPERATIONS_AREA.parent_zone,
            "kilindini_harbour",
        )
        self.assertIsNone(APPROACHES_AREA.parent_zone)
        self.assertIsNone(KILINDINI_HARBOUR.parent_zone)


class GebcoMaskTests(SimpleTestCase):
    def test_derives_distinct_land_water_and_source_support_masks(self):
        elevation = np.array(
            [
                [5.0, -12.0, -8.0],
                [-3.0, 0.0, np.nan],
            ]
        )
        tid = np.array(
            [
                [0, 10, 40],
                [16, 0, 10],
            ]
        )
        coverage = np.array(
            [
                [False, True, False],
                [False, False, True],
            ]
        )

        masks = derive_gebco_masks(elevation, tid, coverage)

        np.testing.assert_array_equal(
            masks.land,
            [[True, False, False], [False, True, False]],
        )
        np.testing.assert_array_equal(
            masks.water,
            [[False, True, True], [True, False, False]],
        )
        np.testing.assert_array_equal(
            masks.source_supported_water,
            [[False, True, False], [False, False, False]],
        )
        np.testing.assert_array_equal(
            masks.unclassified,
            [[False, False, False], [False, False, True]],
        )

    def test_rejects_mismatched_array_shapes(self):
        with self.assertRaises(ValueError):
            derive_gebco_masks(
                np.zeros((2, 2)),
                np.zeros((2, 2)),
                np.zeros((3, 3), dtype=bool),
            )


class ConnectedWaterMaskTests(SimpleTestCase):
    def test_retains_largest_four_neighbour_component(self):
        water = np.zeros((8, 8), dtype=bool)

        water[1:5, 1:5] = True  # 16-cell component
        water[6, 6] = True  # Single-cell component
        water[0, 7] = True
        water[1, 7] = True  # Two-cell component

        result = derive_connected_water_mask(water)

        self.assertEqual(int(result.sum()), 16)
        self.assertTrue(np.all(result[1:5, 1:5]))
        self.assertFalse(result[6, 6])
        self.assertFalse(result[0, 7])
        self.assertFalse(result[1, 7])

    def test_diagonal_cells_are_not_connected(self):
        water = np.eye(3, dtype=bool)

        result = derive_connected_water_mask(water)

        self.assertEqual(int(result.sum()), 1)

    def test_rejects_non_two_dimensional_mask(self):
        with self.assertRaises(ValueError):
            derive_connected_water_mask(np.ones(5, dtype=bool))

    def test_rejects_empty_water_mask(self):
        with self.assertRaises(ValueError):
            derive_connected_water_mask(np.zeros((3, 3), dtype=bool))
