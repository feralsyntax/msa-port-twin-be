import csv
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from django.core.management import call_command
from django.test import TestCase

from port_twin_app.management.commands.import_tide_gauge_observations import (
    parse_observation,
)
from port_twin_app.models import MarineCondition


class TideGaugeObservationParsingTests(TestCase):
    def test_converts_millimetres_to_metres(self):
        row = [
            "2020-01-01T00:00:00Z",
            "1250",
            "4",
            "101",
            "A",
            "station zero",
            "-4.06999",
            "39.65732",
        ]

        observation, error = parse_observation(row)

        self.assertIsNone(error)
        self.assertEqual(observation["water_level"].as_tuple().exponent, -3)
        self.assertEqual(str(observation["water_level"]), "1.250")
        self.assertEqual(
            observation["recorded_at"],
            datetime(2020, 1, 1, tzinfo=UTC),
        )

    def test_skips_missing_reading(self):
        row = [
            "2020-01-01T00:00:00Z",
            "NaN",
            "4",
            "101",
            "A",
            "station zero",
            "-4.06999",
            "39.65732",
        ]

        observation, error = parse_observation(row)

        self.assertIsNone(observation)
        self.assertEqual(error, "missing")

    def test_skips_invalid_quality_flag(self):
        row = [
            "2020-01-01T00:00:00Z",
            "1250",
            "2",
            "101",
            "A",
            "station zero",
            "-4.06999",
            "39.65732",
        ]

        observation, error = parse_observation(row)

        self.assertIsNone(observation)
        self.assertEqual(error, "invalid_quality")

    def test_skips_malformed_row(self):
        observation, error = parse_observation(["2020-01-01", "100"])

        self.assertIsNone(observation)
        self.assertEqual(error, "malformed")


class TideGaugeImportCommandTests(TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.csv_path = Path(self.temp_dir.name) / "observations.csv"

        rows = [
            [
                "2020-01-01T00:00:00Z",
                "1250",
                "4",
                "101",
                "A",
                "station zero",
                "-4.06999",
                "39.65732",
            ],
            [
                "2020-01-01T01:00:00Z",
                "NaN",
                "4",
                "101",
                "A",
                "station zero",
                "-4.06999",
                "39.65732",
            ],
        ]

        with self.csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            csv.writer(csv_file).writerows(rows)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_imports_valid_observations_and_skips_missing(self):
        call_command(
            "import_tide_gauge_observations",
            file=str(self.csv_path),
        )

        records = MarineCondition.objects.filter(
            source=MarineCondition.DataSource.OBSERVED
        )

        self.assertEqual(records.count(), 1)

        record = records.get()
        self.assertEqual(record.water_level, 1.250)
        self.assertAlmostEqual(record.location.x, 39.65732, places=5)
        self.assertAlmostEqual(record.location.y, -4.06999, places=5)

    def test_rerun_does_not_create_duplicates(self):
        call_command(
            "import_tide_gauge_observations",
            file=str(self.csv_path),
        )
        call_command(
            "import_tide_gauge_observations",
            file=str(self.csv_path),
        )

        self.assertEqual(
            MarineCondition.objects.filter(
                source=MarineCondition.DataSource.OBSERVED
            ).count(),
            1,
        )

    def test_date_filter_is_inclusive(self):
        call_command(
            "import_tide_gauge_observations",
            file=str(self.csv_path),
            start="2020-01-01",
            end="2020-01-01",
        )

        self.assertEqual(
            MarineCondition.objects.filter(
                source=MarineCondition.DataSource.OBSERVED
            ).count(),
            1,
        )
