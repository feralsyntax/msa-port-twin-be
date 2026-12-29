import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rasterio
from django.test import SimpleTestCase
from rasterio.transform import from_origin

from port_twin_app.services.marine_data.preparation import landsat_preparation


class LandsatPreparationTests(SimpleTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.root = Path(self.temp_dir.name)
        self.source_dir = self.root / "source"
        self.output_dir = self.root / "output"
        self.source_dir.mkdir()

        self.zone = SimpleNamespace(
            name="test_zone",
            bounds=SimpleNamespace(
                west=39.52,
                south=-4.18,
                east=39.68,
                north=-4.02,
            ),
        )

        self.product_id = "LC08_L2SP_166063_20240624_20240702_02_T1"
        self.transform = from_origin(39.5, -4.0, 0.01, 0.01)
        self.crs = "EPSG:4326"
        self.height = 20
        self.width = 20

        self.bands = {}

        for band_name in (
            "SR_B2",
            "SR_B3",
            "SR_B4",
            "SR_B5",
            "QA_PIXEL",
            "QA_RADSAT",
        ):
            path = self.source_dir / f"{self.product_id}_{band_name}.TIF"
            self.bands[band_name] = path

            dtype = "uint16"
            values = np.full(
                (self.height, self.width),
                1000,
                dtype=np.uint16,
            )

            if band_name == "QA_PIXEL":
                values.fill(0)
                values |= np.uint16(1 << 7)
                values[5, 5] |= np.uint16(1 << 3)

            elif band_name == "QA_RADSAT":
                values.fill(0)
                values[5, 6] = np.uint16(1 << 1)

            profile = {
                "driver": "GTiff",
                "height": self.height,
                "width": self.width,
                "count": 1,
                "dtype": dtype,
                "crs": self.crs,
                "transform": self.transform,
                "nodata": 0 if band_name.startswith("SR_") else None,
            }

            with rasterio.open(path, "w", **profile) as dataset:
                dataset.write(values, 1)

        self.metadata = {
            "LANDSAT_PRODUCT_ID": self.product_id,
            "REFLECTANCE_MULT_BAND_2": "0.0000275",
            "REFLECTANCE_MULT_BAND_3": "0.0000275",
            "REFLECTANCE_MULT_BAND_4": "0.0000275",
            "REFLECTANCE_MULT_BAND_5": "0.0000275",
            "REFLECTANCE_ADD_BAND_2": "-0.2",
            "REFLECTANCE_ADD_BAND_3": "-0.2",
            "REFLECTANCE_ADD_BAND_4": "-0.2",
            "REFLECTANCE_ADD_BAND_5": "-0.2",
        }

        self.scene = {
            "product_id": self.product_id,
            "mtl_path": self.source_dir / f"{self.product_id}_MTL.txt",
            "metadata": self.metadata,
            "bands": self.bands,
        }

    def test_reflectance_scaling_uses_scene_metadata(self):
        multiplier, offset = landsat_preparation._reflectance_scaling(
            self.metadata,
            "SR_B2",
        )

        self.assertEqual(multiplier, 0.0000275)
        self.assertEqual(offset, -0.2)

    def test_missing_or_invalid_scaling_metadata_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "scaling metadata"):
            landsat_preparation._reflectance_scaling(
                {},
                "SR_B2",
            )

        invalid_metadata = {
            "REFLECTANCE_MULT_BAND_2": "nan",
            "REFLECTANCE_ADD_BAND_2": "-0.2",
        }

        with self.assertRaisesRegex(ValueError, "Non-finite"):
            landsat_preparation._reflectance_scaling(
                invalid_metadata,
                "SR_B2",
            )

    @patch.object(
        landsat_preparation,
        "ZONES",
        [
            SimpleNamespace(
                name="test_zone",
                bounds=SimpleNamespace(
                    west=39.52,
                    south=-4.18,
                    east=39.68,
                    north=-4.02,
                ),
            )
        ],
    )
    @patch.object(
        landsat_preparation,
        "discover_scenes",
    )
    def test_preparation_writes_scaled_reflectance_and_masks(
        self,
        discover_scenes,
    ):
        discover_scenes.return_value = [self.scene]

        records = landsat_preparation.prepare_landsat_collection(
            self.source_dir,
            self.output_dir,
        )

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["status"], "prepared")
        self.assertEqual(records[0]["crs"], "EPSG:32737")
        self.assertEqual(records[0]["resolution_m"], 30.0)

        reflectance_path = Path(records[0]["reflectance_file"])
        masks_path = Path(records[0]["masks_file"])

        self.assertTrue(reflectance_path.is_file())
        self.assertTrue(masks_path.is_file())
        self.assertTrue((self.output_dir / "preparation_provenance.json").is_file())

        with rasterio.open(reflectance_path) as dataset:
            self.assertEqual(dataset.count, 4)
            self.assertEqual(dataset.crs.to_string(), "EPSG:32737")
            self.assertEqual(dataset.dtypes, ("float32",) * 4)
            self.assertEqual(
                dataset.descriptions,
                ("SR_B2", "SR_B3", "SR_B4", "SR_B5"),
            )

            values = dataset.read(1, masked=True).compressed()

            self.assertGreater(values.size, 0)

            expected = 1000 * 0.0000275 - 0.2
            self.assertAlmostEqual(
                float(np.median(values)),
                expected,
                delta=0.01,
            )

        with rasterio.open(masks_path) as dataset:
            self.assertEqual(dataset.count, 2)
            self.assertEqual(
                dataset.descriptions,
                ("valid_observation", "clear_observation"),
            )

            valid = dataset.read(1)
            clear = dataset.read(2)

            self.assertTrue(np.isin(valid, [0, 1, 255]).all())
            self.assertTrue(np.isin(clear, [0, 1, 255]).all())

            valid_pixels = valid != 255
            clear_pixels = clear != 255

            self.assertTrue(np.all(clear[clear_pixels] <= valid[clear_pixels]))
            self.assertTrue(np.all(clear_pixels <= valid_pixels))
            self.assertGreater(int(valid.sum()), 0)
            self.assertGreater(int(clear.sum()), 0)

    @patch.object(
        landsat_preparation,
        "ZONES",
        [],
    )
    @patch.object(
        landsat_preparation,
        "discover_scenes",
    )
    def test_empty_scene_discovery_is_rejected(self, discover_scenes):
        discover_scenes.return_value = []

        with self.assertRaisesRegex(ValueError, "No Landsat scenes"):
            landsat_preparation.prepare_landsat_collection(
                self.source_dir,
                self.output_dir,
            )
