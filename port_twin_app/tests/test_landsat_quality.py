import tempfile
from pathlib import Path

import numpy as np
import rasterio
from django.test import SimpleTestCase
from rasterio.transform import from_origin

from port_twin_app.services.marine_data.domains.mombasa_channel import (
    ZONES,
)
from port_twin_app.services.marine_data.preparation.landsat_quality import (
    REQUIRED_FILES,
    assess_scene_zone,
    discover_scenes,
)

PRODUCT_ID = "LC08_L2SP_166063_20240624_20240702_02_T1"


class LandsatQualityTests(SimpleTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.zone = next(zone for zone in ZONES if zone.name == "port_operations")

        self.transform = from_origin(
            39.55,
            -3.95,
            0.01,
            0.01,
        )

        self.bands = {}

        for name in REQUIRED_FILES:
            path = self.root / f"{PRODUCT_ID}_{name}.TIF"

            if name.startswith("SR_"):
                data = np.full((20, 20), 1000, dtype=np.uint16)
                nodata = 0
            else:
                data = np.zeros((20, 20), dtype=np.uint16)
                nodata = None

            if name == "QA_PIXEL":
                # Water classification is independent of the clear flag.
                data[:, :] = 1 << 7

                # One cloud pixel inside the port_operations zone.
                data[10, 10] = (1 << 7) | (1 << 3)

            if name == "QA_RADSAT":
                # One pixel with SR_B2 saturation.
                data[10, 11] = 1 << 1

            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                width=20,
                height=20,
                count=1,
                dtype=data.dtype,
                crs="EPSG:4326",
                transform=self.transform,
                nodata=nodata,
            ) as dataset:
                dataset.write(data, 1)

            self.bands[name] = path

        self.scene = {
            "product_id": PRODUCT_ID,
            "metadata": {
                "CLOUD_COVER": "12.3",
                "SPACECRAFT_ID": "LANDSAT_8",
            },
            "bands": self.bands,
        }

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_assesses_pixel_quality_inside_configured_zone(self):
        result = assess_scene_zone(self.scene, self.zone)

        self.assertEqual(result["status"], "assessed")
        self.assertGreater(result["domain_pixels"], 0)
        self.assertEqual(
            result["valid_data_pixels"],
            result["domain_pixels"],
        )
        self.assertEqual(result["cloud_pixels"], 1)
        self.assertEqual(result["saturated_pixels_b2_b5"], 1)
        self.assertEqual(result["clear_pixels"], result["domain_pixels"] - 2)
        self.assertEqual(
            result["scene_cloud_cover_pct"],
            12.3,
        )

    def test_clear_water_count_excludes_cloud_and_saturated_pixels(self):
        result = assess_scene_zone(self.scene, self.zone)

        self.assertEqual(
            result["clear_water_pixels"],
            result["clear_pixels"],
        )
        self.assertEqual(
            result["clear_water_pct_of_clear"],
            100.0,
        )

    def test_rejects_misaligned_qa_raster(self):
        path = self.bands["QA_PIXEL"]

        with rasterio.open(
            path,
            "r+",
        ) as dataset:
            dataset.transform = from_origin(
                39.56,
                -3.95,
                0.01,
                0.01,
            )

        with self.assertRaisesRegex(ValueError, "different pixel grid"):
            assess_scene_zone(self.scene, self.zone)

    def test_discovery_groups_files_by_product_id(self):
        mtl_path = self.root / f"{PRODUCT_ID}_MTL.txt"
        mtl_path.write_text(
            "\n".join(
                [
                    f'LANDSAT_PRODUCT_ID = "{PRODUCT_ID}"',
                    'SPACECRAFT_ID = "LANDSAT_8"',
                    'DATE_ACQUIRED = "2024-06-24"',
                    "WRS_PATH = 166",
                    "WRS_ROW = 63",
                    "CLOUD_COVER = 12.3",
                ]
            ),
            encoding="utf-8",
        )

        scenes = discover_scenes(self.root)

        self.assertEqual(len(scenes), 1)
        self.assertEqual(scenes[0]["product_id"], PRODUCT_ID)
        self.assertEqual(scenes[0]["duplicate_mtl_count"], 0)
        self.assertTrue(all(scenes[0]["bands"][name] for name in REQUIRED_FILES))

    def test_discovery_reports_duplicate_metadata_files(self):
        first = self.root / f"{PRODUCT_ID}_MTL.txt"
        second = self.root / f"{PRODUCT_ID}_duplicate_MTL.txt"

        contents = f'LANDSAT_PRODUCT_ID = "{PRODUCT_ID}"\n'
        first.write_text(contents, encoding="utf-8")
        second.write_text(contents, encoding="utf-8")

        scenes = discover_scenes(self.root)

        self.assertEqual(len(scenes), 1)
        self.assertEqual(scenes[0]["duplicate_mtl_count"], 1)
