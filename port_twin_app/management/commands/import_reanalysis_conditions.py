"""Import Copernicus GLORYS conditions at a port reference point."""

from datetime import date, datetime
from datetime import timezone as datetime_timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import xarray as xr
from django.conf import settings
from django.contrib.gis.geos import Point
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction
from django.utils import timezone

from port_twin_app.models import MarineCondition
from port_twin_app.services.marine_data.normalization import (
    normalize_copernicus_dataset,
)


def _parse_date(value, option_name):
    if not value:
        return None

    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise CommandError(f"{option_name} must use YYYY-MM-DD.") from exc


def _as_aware_datetime(value):
    """Convert an xarray/numpy timestamp into an aware Python datetime."""

    timestamp = np.datetime64(value, "us").astype(datetime)

    if timezone.is_naive(timestamp):
        return timestamp.replace(tzinfo=datetime_timezone.utc)

    return timestamp


def _quantize(value, places):
    return Decimal(str(float(value))).quantize(Decimal(places))


def extract_nearest_cell_records(
    dataset,
    *,
    longitude,
    latitude,
    start_date=None,
    end_date=None,
):
    """Normalize a Copernicus dataset and extract valid nearest-cell records."""

    normalized = normalize_copernicus_dataset(dataset)

    nearest_longitude_index = int(
        np.abs(normalized.longitude.values - longitude).argmin()
    )
    nearest_latitude_index = int(np.abs(normalized.latitude.values - latitude).argmin())

    selected = normalized.isel(
        longitude=nearest_longitude_index,
        latitude=nearest_latitude_index,
    )

    records = []

    for index, raw_time in enumerate(selected.time.values):
        recorded_at = _as_aware_datetime(raw_time)
        recorded_date = recorded_at.date()

        if start_date and recorded_date < start_date:
            continue

        if end_date and recorded_date > end_date:
            continue

        water_level = float(selected["sea_surface_height_m"].values[index])
        current_u = float(selected["current_u_ms"].values[index])
        current_v = float(selected["current_v_ms"].values[index])

        if not all(np.isfinite(value) for value in (water_level, current_u, current_v)):
            continue

        current_speed = float(np.hypot(current_u, current_v))
        current_direction = float(np.degrees(np.arctan2(current_u, current_v)) % 360)

        records.append(
            {
                "recorded_at": recorded_at,
                "water_level": _quantize(water_level, "0.001"),
                "current_speed": _quantize(current_speed, "0.001"),
                "current_direction": _quantize(
                    current_direction,
                    "0.01",
                ),
            }
        )

    return records, {
        "nearest_longitude": float(
            normalized.longitude.values[nearest_longitude_index]
        ),
        "nearest_latitude": float(normalized.latitude.values[nearest_latitude_index]),
    }


class Command(BaseCommand):
    help = "Import Copernicus GLORYS conditions at a port reference point."

    def add_arguments(self, parser):
        parser.add_argument(
            "--directory",
            default=str(Path(settings.BASE_DIR) / "data/raw/copernicus"),
            help="Directory containing monthly copernicus_*.nc files.",
        )
        parser.add_argument(
            "--longitude",
            type=float,
            required=True,
            help="Port reference longitude in EPSG:4326.",
        )
        parser.add_argument(
            "--latitude",
            type=float,
            required=True,
            help="Port reference latitude in EPSG:4326.",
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
            help="Maximum number of valid time records to import.",
        )

    def handle(self, *args, **options):
        directory = Path(options["directory"])
        longitude = options["longitude"]
        latitude = options["latitude"]

        if not directory.is_dir():
            raise CommandError(f"Copernicus directory not found: {directory}")

        if not -180 <= longitude <= 180:
            raise CommandError("--longitude must be between -180 and 180.")

        if not -90 <= latitude <= 90:
            raise CommandError("--latitude must be between -90 and 90.")

        if options["limit"] is not None and options["limit"] < 1:
            raise CommandError("--limit must be greater than zero.")

        start_date = _parse_date(options["start"], "--start")
        end_date = _parse_date(options["end"], "--end")

        if start_date and end_date and start_date > end_date:
            raise CommandError("--start cannot be after --end.")

        files = sorted(directory.glob("copernicus_*.nc"))

        if not files:
            raise CommandError(f"No copernicus_*.nc files found in {directory}.")

        counts = {
            "created": 0,
            "updated": 0,
            "skipped_missing": 0,
            "skipped_outside_date_range": 0,
            "failed_files": 0,
        }
        examined = 0
        nearest_cell = None

        self.stdout.write(
            "Starting Copernicus import: "
            f"files={len(files)}, "
            f"reference=({longitude}, {latitude})"
        )

        for file_path in files:
            if options["limit"] is not None and examined >= options["limit"]:
                break

            try:
                with xr.open_dataset(file_path) as raw_dataset:
                    normalized = normalize_copernicus_dataset(raw_dataset)

                    lon_index = int(
                        np.abs(normalized.longitude.values - longitude).argmin()
                    )
                    lat_index = int(
                        np.abs(normalized.latitude.values - latitude).argmin()
                    )

                    selected = normalized.isel(
                        longitude=lon_index,
                        latitude=lat_index,
                    ).load()

                    cell = (
                        float(normalized.longitude.values[lon_index]),
                        float(normalized.latitude.values[lat_index]),
                    )

                    if nearest_cell is None:
                        nearest_cell = cell

                    for index, raw_time in enumerate(selected.time.values):
                        if (
                            options["limit"] is not None
                            and examined >= options["limit"]
                        ):
                            break

                        examined += 1
                        recorded_at = _as_aware_datetime(raw_time)
                        recorded_date = recorded_at.date()

                        if (start_date and recorded_date < start_date) or (
                            end_date and recorded_date > end_date
                        ):
                            counts["skipped_outside_date_range"] += 1
                            continue

                        water_level = float(
                            selected["sea_surface_height_m"].values[index]
                        )
                        current_u = float(selected["current_u_ms"].values[index])
                        current_v = float(selected["current_v_ms"].values[index])

                        if not all(
                            np.isfinite(value)
                            for value in (
                                water_level,
                                current_u,
                                current_v,
                            )
                        ):
                            counts["skipped_missing"] += 1
                            continue

                        current_speed = float(np.hypot(current_u, current_v))
                        current_direction = float(
                            np.degrees(np.arctan2(current_u, current_v)) % 360
                        )

                        location = Point(
                            cell[0],
                            cell[1],
                            srid=4326,
                        )

                        with transaction.atomic():
                            _, created = MarineCondition.objects.update_or_create(
                                source=MarineCondition.DataSource.EXTERNAL,
                                recorded_at=recorded_at,
                                location=location,
                                defaults={
                                    "water_level": _quantize(
                                        water_level,
                                        "0.001",
                                    ),
                                    "current_speed": _quantize(
                                        current_speed,
                                        "0.001",
                                    ),
                                    "current_direction": _quantize(
                                        current_direction,
                                        "0.01",
                                    ),
                                    "wind_speed": None,
                                },
                            )

                        counts["created" if created else "updated"] += 1

            except (OSError, ValueError, KeyError) as exc:
                counts["failed_files"] += 1
                self.stderr.write(
                    self.style.WARNING(
                        f"Skipped {file_path.name}: {type(exc).__name__}: {exc}"
                    )
                )

        skipped = counts["skipped_missing"] + counts["skipped_outside_date_range"]

        summary = (
            "Copernicus import complete: "
            f"examined={examined}, "
            f"created={counts['created']}, "
            f"updated={counts['updated']}, "
            f"skipped={skipped}, "
            f"failed_files={counts['failed_files']}"
        )

        self.stdout.write(self.style.SUCCESS(summary))

        if nearest_cell:
            self.stdout.write(
                "Nearest grid cell: "
                f"longitude={nearest_cell[0]}, "
                f"latitude={nearest_cell[1]}"
            )

        for key, value in counts.items():
            self.stdout.write(f"  {key}: {value}")
