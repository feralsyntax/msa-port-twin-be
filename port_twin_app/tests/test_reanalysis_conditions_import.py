from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xarray as xr
from django.core.management import call_command
from django.test import TestCase

from port_twin_app.models import MarineCondition


class CopernicusReanalysisImportTests(TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)

        # The requested reference point is nearest to longitude 39.7,
        # latitude -4.0.
        self.dataset = xr.Dataset(
            {
                "zos": (
                    ("time", "latitude", "longitude"),
                    np.array(
                        [
                            [
                                [0.45, 0.50],
                                [0.55, 0.60],
                            ],
                            [
                                [0.46, 0.51],
                                [0.56, 0.61],
                            ],
                        ]
                    ),
                    {"units": "m"},
                ),
                "uo": (
                    ("time", "depth", "latitude", "longitude"),
                    np.array(
                        [
                            [[[0.10, 0.12], [0.14, 0.16]]],
                            [[[0.20, 0.22], [0.24, 0.26]]],
                        ]
                    ),
                    {"units": "m s-1"},
                ),
                "vo": (
                    ("time", "depth", "latitude", "longitude"),
                    np.array(
                        [
                            [[[0.20, 0.24], [0.28, 0.32]]],
                            [[[0.30, 0.33], [0.36, 0.39]]],
                        ]
                    ),
                    {"units": "m s-1"},
                ),
            },
            coords={
                "time": np.array(
                    ["2020-01-01", "2020-01-02"],
                    dtype="datetime64[ns]",
                ),
                "depth": [0.494],
                "latitude": [-4.1, -4.0],
                "longitude": [39.6, 39.7],
            },
        )

        self.file_path = self.directory / "copernicus_test.nc"
        self.dataset.to_netcdf(self.file_path)

    def tearDown(self):
        self.dataset.close()
        self.temp_dir.cleanup()

    def run_import(self, **kwargs):
        call_command(
            "import_reanalysis_conditions",
            directory=str(self.directory),
            longitude=39.69,
            latitude=-4.01,
            **kwargs,
        )

    def test_imports_nearest_grid_cell_and_derives_current(self):
        self.run_import()

        records = MarineCondition.objects.filter(
            source=MarineCondition.DataSource.EXTERNAL
        ).order_by("recorded_at")

        self.assertEqual(records.count(), 2)

        first = records.first()
        self.assertEqual(first.water_level, Decimal("0.600"))
        self.assertAlmostEqual(float(first.current_speed), 0.358, places=3)
        self.assertAlmostEqual(
            float(first.current_direction),
            26.57,
            places=2,
        )
        self.assertAlmostEqual(first.location.x, 39.7, places=5)
        self.assertAlmostEqual(first.location.y, -4.0, places=5)

    def test_rerun_updates_instead_of_creating_duplicates(self):
        self.run_import()
        self.run_import()

        self.assertEqual(
            MarineCondition.objects.filter(
                source=MarineCondition.DataSource.EXTERNAL
            ).count(),
            2,
        )

    def test_date_filter_is_inclusive(self):
        self.run_import(start="2020-01-02", end="2020-01-02")

        records = MarineCondition.objects.filter(
            source=MarineCondition.DataSource.EXTERNAL
        )

        self.assertEqual(records.count(), 1)
        self.assertEqual(
            records.get().recorded_at,
            datetime(2020, 1, 2, tzinfo=UTC),
        )

    def test_limit_restricts_number_of_time_records_examined(self):
        self.run_import(limit=1)

        self.assertEqual(
            MarineCondition.objects.filter(
                source=MarineCondition.DataSource.EXTERNAL
            ).count(),
            1,
        )
