"""Import hourly UHSLC tide-gauge observations into MarineCondition."""

import csv
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from django.conf import settings
from django.contrib.gis.geos import Point
from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from port_twin_app.models import MarineCondition

# UHSLC Mombasa CSV: all available records currently use quality flag 4.
VALID_QUALITY_FLAGS = {"4"}

GAUGE_LATITUDE = -4.06999
GAUGE_LONGITUDE = 39.65732
MISSING_SENTINELS = {"", "nan", "NaN", "-32767"}


def parse_observation(row):
    """Return a validated observation, or None when it cannot be imported."""

    if len(row) < 8:
        return None, "malformed"

    timestamp_text, level_text, quality_flag = (
        row[0].strip(),
        row[1].strip(),
        row[2].strip(),
    )

    if quality_flag not in VALID_QUALITY_FLAGS:
        return None, "invalid_quality"

    if level_text in MISSING_SENTINELS:
        return None, "missing"

    try:
        timestamp = datetime.fromisoformat(timestamp_text.replace("Z", "+00:00"))
        if timezone.is_naive(timestamp):
            timestamp = timezone.make_aware(
                timestamp,
                timezone=timezone.get_current_timezone(),
            )

        level_mm = Decimal(level_text)
        if not level_mm.is_finite():
            return None, "missing"

        # Source readings are millimetres; MarineCondition stores metres.
        level_m = (level_mm / Decimal("1000")).quantize(Decimal("0.001"))
    except (ValueError, InvalidOperation, OverflowError):
        return None, "malformed"

    return {
        "recorded_at": timestamp,
        "water_level": level_m,
        "location": Point(
            GAUGE_LONGITUDE,
            GAUGE_LATITUDE,
            srid=4326,
        ),
    }, None


class Command(BaseCommand):
    help = "Import UHSLC hourly Mombasa tide-gauge observations."

    def add_arguments(self, parser):
        parser.add_argument(
            "--file",
            default=str(
                Path(settings.BASE_DIR)
                / "data/raw/observations/mombasa_uhslc_hourly_2020_2024.csv"
            ),
            help="Path to the UHSLC CSV file.",
        )
        parser.add_argument(
            "--start",
            help="Inclusive start date (YYYY-MM-DD).",
        )
        parser.add_argument(
            "--end",
            help="Inclusive end date (YYYY-MM-DD).",
        )
        parser.add_argument(
            "--limit",
            type=int,
            help="Maximum number of CSV data rows to examine.",
        )

    def handle(self, *args, **options):
        file_path = Path(options["file"])

        if not file_path.is_file():
            raise CommandError(f"Observation file not found: {file_path}")

        if options["limit"] is not None and options["limit"] < 1:
            raise CommandError("--limit must be greater than zero.")

        try:
            start_date = (
                date.fromisoformat(options["start"]) if options["start"] else None
            )
            end_date = date.fromisoformat(options["end"]) if options["end"] else None
        except ValueError as exc:
            raise CommandError("--start and --end must use YYYY-MM-DD.") from exc

        if start_date and end_date and start_date > end_date:
            raise CommandError("--start cannot be after --end.")

        counts = {
            "created": 0,
            "updated": 0,
            "skipped_missing": 0,
            "skipped_invalid_quality": 0,
            "skipped_malformed": 0,
            "skipped_outside_date_range": 0,
        }

        examined = 0

        with file_path.open("r", newline="", encoding="utf-8-sig") as csv_file:
            reader = csv.reader(csv_file)

            for row in reader:
                if options["limit"] is not None and examined >= options["limit"]:
                    break

                examined += 1
                observation, error = parse_observation(row)

                if error:
                    counts[f"skipped_{error}"] += 1
                    continue

                recorded_at = observation["recorded_at"]
                observation_date = recorded_at.date()

                if (start_date and observation_date < start_date) or (
                    end_date and observation_date > end_date
                ):
                    counts["skipped_outside_date_range"] += 1
                    continue

                location = observation.pop("location")

                _, created = MarineCondition.objects.update_or_create(
                    source=MarineCondition.DataSource.OBSERVED,
                    recorded_at=recorded_at,
                    location=location,
                    defaults={
                        "water_level": observation["water_level"],
                        "current_speed": None,
                        "current_direction": None,
                        "wind_speed": None,
                    },
                )

                counts["created" if created else "updated"] += 1

        skipped = sum(
            value for key, value in counts.items() if key.startswith("skipped_")
        )

        self.stdout.write(
            self.style.SUCCESS(
                "Tide-gauge import complete: "
                f"examined={examined}, "
                f"created={counts['created']}, "
                f"updated={counts['updated']}, "
                f"skipped={skipped}"
            )
        )

        for key, value in counts.items():
            self.stdout.write(f"  {key}: {value}")
