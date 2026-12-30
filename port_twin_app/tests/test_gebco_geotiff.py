import tempfile
from pathlib import Path

import numpy as np
import rasterio
from django.test import SimpleTestCase
from rasterio.transform import from_origin

from port_twin_app.services.marine_data.sources.bathymetry import (
    BathymetryRequest,
)
from port_twin_app.services.marine_data.sources.gebco import (
    GEBCOBathymetrySource,
)


class GEBCOGeoTIFFTests(SimpleTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

        self.elevation_path = self.root / "elevation.tif"
        self.tid_path = self.root / "tid.tif"

        self.transform = from_origin(
            39.5,
            -3.8,
            0.01,
            0.01,
        )

        self.elevation = np.arange(25, dtype=np.int16).reshape(5, 5)
        self.tid = np.array(
            [
                [0, 10, 10, 14, 16],
                [0, 10, 40, 44, 16],
                [10, 10, 40, 44, 16],
                [14, 40, 40, 44, 16],
                [14, 40, 40, 44, 16],
            ],
            dtype=np.int16,
        )

        self._write_raster(
            self.elevation_path,
            self.elevation,
            self.transform,
        )
        self._write_raster(
            self.tid_path,
            self.tid,
            self.transform,
        )

        self.request = BathymetryRequest(
            west=39.5,
            south=-3.85,
            east=39.55,
            north=-3.8,
        )

    @staticmethod
    def _write_raster(path, values, transform):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=values.shape[0],
            width=values.shape[1],
            count=1,
            dtype=values.dtype,
            crs="EPSG:4326",
            transform=transform,
        ) as destination:
            destination.write(values, 1)

    def test_reads_geotiff_and_flips_rows_to_ascending_latitude(self):
        source = GEBCOBathymetrySource(
            file_path=self.elevation_path,
            dataset_version="GEBCO_2026",
        )

        dataset = source.fetch(self.request)

        self.assertEqual(dataset.elevation_m.shape, (5, 5))
        self.assertTrue(
            np.array_equal(
                dataset.elevation_m.values,
                np.flipud(self.elevation).astype(np.float64),
            )
        )
        self.assertTrue(np.all(np.diff(dataset.latitude.values) > 0))
        self.assertTrue(np.all(np.diff(dataset.longitude.values) > 0))
        self.assertEqual(dataset.attrs["provider"], "GEBCO")
        self.assertEqual(
            dataset.attrs["source_dataset_version"],
            "GEBCO_2026",
        )

    def test_reads_tid_and_preserves_zero_classification(self):
        source = GEBCOBathymetrySource(
            file_path=self.elevation_path,
            dataset_version="GEBCO_2026",
            tid_file_path=self.tid_path,
        )

        dataset = source.fetch(self.request)

        expected_tid = np.flipud(self.tid)

        self.assertIn("tid", dataset)
        self.assertEqual(dataset.tid.dtype, np.int16)
        self.assertTrue(np.array_equal(dataset.tid.values, expected_tid))
        self.assertEqual(int(dataset.tid.values[0, 0]), 14)
        self.assertEqual(int(dataset.tid.values[-1, 0]), 0)

    def test_rejects_tid_raster_with_mismatched_transform(self):
        mismatched_path = self.root / "mismatched_tid.tif"

        self._write_raster(
            mismatched_path,
            self.tid,
            from_origin(39.51, -3.8, 0.01, 0.01),
        )

        source = GEBCOBathymetrySource(
            file_path=self.elevation_path,
            dataset_version="GEBCO_2026",
            tid_file_path=mismatched_path,
        )

        with self.assertRaisesRegex(ValueError, "do not match"):
            source.fetch(self.request)
