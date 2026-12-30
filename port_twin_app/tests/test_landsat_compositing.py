import json
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import rasterio
from django.test import SimpleTestCase
from rasterio.transform import from_origin

from port_twin_app.services.marine_data.preparation import (
    landsat_compositing,
)


class LandsatCompositingTests(SimpleTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.root = Path(self.temp_dir.name)
        self.input_dir = self.root / "prepared"
        self.output_dir = self.root / "composites"
        self.input_dir.mkdir()

        self.zone = "approaches"
        self.transform = from_origin(565000, 9550000, 30, 30)
        self.crs = "EPSG:32737"

        self.product_ids = [
            "LC08_L2SP_166063_20200105_20200823_02_T1",
            "LC08_L2SP_166063_20200206_20200823_02_T1",
        ]

        self._write_scene(
            self.product_ids[0],
            reflectance_value=0.2,
            clear=np.array(
                [
                    [1, 1],
                    [0, 0],
                ],
                dtype=np.uint8,
            ),
        )

        self._write_scene(
            self.product_ids[1],
            reflectance_value=0.4,
            clear=np.array(
                [
                    [1, 1],
                    [0, 0],
                ],
                dtype=np.uint8,
            ),
        )

    def _write_scene(
        self,
        product_id,
        reflectance_value,
        clear,
        transform=None,
        valid=None,
    ):
        scene_dir = self.input_dir / product_id / self.zone
        scene_dir.mkdir(parents=True, exist_ok=True)

        reflectance_path = scene_dir / "surface_reflectance.tif"
        masks_path = scene_dir / "observation_masks.tif"

        transform = transform or self.transform

        if valid is None:
            valid = np.ones((2, 2), dtype=np.uint8)

        reflectance_profile = {
            "driver": "GTiff",
            "width": 2,
            "height": 2,
            "count": 4,
            "dtype": "float32",
            "crs": self.crs,
            "transform": transform,
            "nodata": landsat_compositing.REFLECTANCE_NODATA,
        }

        with rasterio.open(
            reflectance_path,
            "w",
            **reflectance_profile,
        ) as dataset:
            values = np.full(
                (4, 2, 2),
                reflectance_value,
                dtype=np.float32,
            )
            dataset.write(values)

            for index, band_name in enumerate(
                landsat_compositing.REFLECTANCE_BANDS,
                start=1,
            ):
                dataset.set_band_description(index, band_name)

        masks_profile = {
            "driver": "GTiff",
            "width": 2,
            "height": 2,
            "count": 2,
            "dtype": "uint8",
            "crs": self.crs,
            "transform": transform,
            "nodata": landsat_compositing.MASK_NODATA,
        }

        with rasterio.open(
            masks_path,
            "w",
            **masks_profile,
        ) as dataset:
            dataset.write(valid.astype(np.uint8), 1)
            dataset.write(clear.astype(np.uint8), 2)

        return reflectance_path, masks_path

    def test_acquisition_date_and_quarter_grouping(self):
        acquisition_date = landsat_compositing._acquisition_date(self.product_ids[0])

        self.assertEqual(acquisition_date, date(2020, 1, 5))
        self.assertEqual(
            landsat_compositing._quarter_for_date(acquisition_date),
            (2020, 1),
        )

        self.assertEqual(
            landsat_compositing._quarter_for_date(date(2020, 4, 1)),
            (2020, 2),
        )
        self.assertEqual(
            landsat_compositing._quarter_for_date(date(2020, 12, 31)),
            (2020, 4),
        )

    def test_quarterly_composite_uses_clear_pixel_medians(self):
        records = landsat_compositing.create_landsat_quarterly_composites(
            self.input_dir,
            self.output_dir,
        )

        self.assertEqual(len(records), 1)

        record = records[0]

        self.assertEqual(record["year"], 2020)
        self.assertEqual(record["quarter"], "Q1")
        self.assertEqual(record["zone"], self.zone)
        self.assertEqual(record["source_scene_count"], 2)
        self.assertEqual(record["contributing_scene_count"], 2)
        self.assertEqual(record["minimum_clear_observations"], 2)
        self.assertEqual(record["eligible_pixel_count"], 2)

        reflectance_path = Path(record["reflectance_file"])
        counts_path = Path(record["observation_counts_file"])

        self.assertTrue(reflectance_path.is_file())
        self.assertTrue(counts_path.is_file())

        with rasterio.open(reflectance_path) as dataset:
            self.assertEqual(dataset.count, 4)
            self.assertEqual(dataset.crs.to_string(), self.crs)
            self.assertEqual(dataset.transform, self.transform)
            self.assertEqual(
                dataset.descriptions,
                ("SR_B2", "SR_B3", "SR_B4", "SR_B5"),
            )

            values = dataset.read()

            # Both clear scenes contribute: median of 0.2 and 0.4.
            self.assertAlmostEqual(
                float(values[0, 0, 0]),
                0.3,
                places=6,
            )
            self.assertAlmostEqual(
                float(values[0, 0, 1]),
                0.3,
                places=6,
            )

            # Pixels without two clear observations remain NoData.
            self.assertEqual(
                float(values[0, 1, 0]),
                landsat_compositing.REFLECTANCE_NODATA,
            )

        with rasterio.open(counts_path) as dataset:
            counts = dataset.read(1)

            self.assertEqual(int(counts[0, 0]), 2)
            self.assertEqual(int(counts[0, 1]), 2)
            self.assertEqual(int(counts[1, 0]), 0)

    def test_single_clear_observation_does_not_produce_composite_pixel(self):
        self._write_scene(
            "LC08_L2SP_166063_20200301_20200823_02_T1",
            reflectance_value=0.8,
            clear=np.array(
                [
                    [0, 0],
                    [1, 0],
                ],
                dtype=np.uint8,
            ),
        )

        # Only one source scene has a clear observation at [1, 0].
        # The second scene has no clear observation there either.
        records = landsat_compositing.create_landsat_quarterly_composites(
            self.input_dir,
            self.output_dir,
        )

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["eligible_pixel_count"], 2)

        with rasterio.open(records[0]["reflectance_file"]) as dataset:
            values = dataset.read(1)

            self.assertEqual(
                float(values[1, 0]),
                landsat_compositing.REFLECTANCE_NODATA,
            )

        with rasterio.open(records[0]["observation_counts_file"]) as dataset:
            counts = dataset.read(1)

            self.assertEqual(int(counts[1, 0]), 1)

    def test_outside_zone_is_preserved_as_count_nodata(self):
        valid = np.array(
            [
                [1, 1],
                [255, 1],
            ],
            dtype=np.uint8,
        )
        clear = np.array(
            [
                [1, 1],
                [255, 1],
            ],
            dtype=np.uint8,
        )

        # Recreate both scenes with one pixel outside the zone.
        for product_id, value in zip(self.product_ids, (0.2, 0.4)):
            scene_dir = self.input_dir / product_id / self.zone

            for filename in ("surface_reflectance.tif", "observation_masks.tif"):
                (scene_dir / filename).unlink()

            self._write_scene(
                product_id,
                reflectance_value=value,
                clear=clear,
                valid=valid,
            )

        records = landsat_compositing.create_landsat_quarterly_composites(
            self.input_dir,
            self.output_dir,
        )

        self.assertEqual(len(records), 1)

        with rasterio.open(records[0]["observation_counts_file"]) as dataset:
            counts = dataset.read(1)

        self.assertEqual(
            int(counts[1, 0]),
            landsat_compositing.COUNT_NODATA,
        )

    def test_mismatched_scene_grids_are_rejected(self):
        self._write_scene(
            "LC08_L2SP_166063_20200301_20200823_02_T1",
            reflectance_value=0.4,
            clear=np.ones((2, 2), dtype=np.uint8),
            transform=from_origin(565030, 9550000, 30, 30),
        )

        with self.assertRaisesRegex(ValueError, "grid does not match"):
            landsat_compositing.create_landsat_quarterly_composites(
                self.input_dir,
                self.output_dir,
            )

    def test_provenance_is_written(self):
        landsat_compositing.create_landsat_quarterly_composites(
            self.input_dir,
            self.output_dir,
        )

        provenance_path = self.output_dir / "composite_provenance.json"

        self.assertTrue(provenance_path.is_file())

        with provenance_path.open(encoding="utf-8") as source:
            provenance = json.load(source)

        self.assertEqual(
            provenance["temporal_grouping"],
            "calendar quarters",
        )
        self.assertEqual(
            provenance["minimum_clear_observations_per_pixel"],
            2,
        )
        self.assertEqual(len(provenance["records"]), 1)
