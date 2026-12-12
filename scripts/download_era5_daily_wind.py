import calendar
import csv
import hashlib
import io
import zipfile

import numpy as np
import xarray as xr
from datetime import date, datetime, timezone
from pathlib import Path

import cdsapi

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data/raw/era5_daily_wind"
MANIFEST_PATH = OUTPUT_DIR / "download_manifest.csv"

DATASET = "derived-era5-single-levels-daily-statistics"

START_DATE = date(2019, 12, 26)
END_DATE = date(2025, 12, 31)

VARIABLES = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
]

AREA = [-3, 39, -5, 41]  # North, West, South, East

MANIFEST_FIELDS = [
    "month",
    "status",
    "filename",
    "size_bytes",
    "sha256",
    "downloaded_at",
    "error",
]


def checksum(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_manifest():
    if not MANIFEST_PATH.exists():
        return {}

    with MANIFEST_PATH.open(newline="") as file:
        return {row["month"]: row for row in csv.DictReader(file)}


def save_manifest(records):
    with MANIFEST_PATH.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()

        for key in sorted(records):
            writer.writerow(records[key])


def valid_archive(path, expected_dates):
    if not path.is_file() or path.stat().st_size == 0:
        return False

    try:
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                return False

            netcdf_files = [
                name for name in archive.namelist()
                if name.lower().endswith(".nc")
            ]

            if len(netcdf_files) != 2:
                return False

            components = {}

            for name in netcdf_files:
                with archive.open(name) as member:
                    dataset = xr.open_dataset(io.BytesIO(member.read()))
                    dataset.load()

                variables = set(dataset.data_vars)

                if "u10" in variables:
                    component = "u10"
                elif "v10" in variables:
                    component = "v10"
                else:
                    dataset.close()
                    return False

                if component in components:
                    dataset.close()
                    return False

                if "valid_time" not in dataset.coords:
                    dataset.close()
                    return False

                actual_dates = np.datetime_as_string(
                    dataset["valid_time"].values.astype("datetime64[D]"),
                    unit="D",
                ).tolist()

                if actual_dates != expected_dates:
                    dataset.close()
                    return False

                values = dataset[component].values

                if not np.isfinite(values).all():
                    dataset.close()
                    return False

                components[component] = {
                    "dates": actual_dates,
                    "latitude": dataset["latitude"].values.copy(),
                    "longitude": dataset["longitude"].values.copy(),
                }

                dataset.close()

            if set(components) != {"u10", "v10"}:
                return False

            u = components["u10"]
            v = components["v10"]

            return (
                u["dates"] == v["dates"]
                and np.array_equal(u["latitude"], v["latitude"])
                and np.array_equal(u["longitude"], v["longitude"])
            )

    except Exception:
        return False


def month_dates(year, month):
    first_day = date(year, month, 1)
    last_day = date(year, month, calendar.monthrange(year, month)[1])

    first_day = max(first_day, START_DATE)
    last_day = min(last_day, END_DATE)

    return first_day, last_day


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = load_manifest()
    client = cdsapi.Client()

    current = date(START_DATE.year, START_DATE.month, 1)

    total = 0
    downloaded = 0
    skipped = 0

    while current <= END_DATE:
        year = current.year
        month = current.month
        month_key = f"{year}-{month:02d}"

        first_day, last_day = month_dates(year, month)

        filename = f"era5_daily_wind_{year}_{month:02d}.zip"
        target = OUTPUT_DIR / filename
        temporary = OUTPUT_DIR / f"{filename}.part"

        total += 1

        expected_dates = [
            day.isoformat()
            for day in (
                first_day.fromordinal(first_day.toordinal() + offset)
                for offset in range((last_day - first_day).days + 1)
            )
        ]

        if valid_archive(target, expected_dates):
            print(f"[SKIP] {month_key}: existing archive is valid")

            records[month_key] = {
                "month": month_key,
                "status": "downloaded",
                "filename": filename,
                "size_bytes": target.stat().st_size,
                "sha256": checksum(target),
                "downloaded_at": "",
                "error": "",
            }

            skipped += 1
            save_manifest(records)

        else:
            if target.exists():
                raise RuntimeError(
                    f"Existing archive is invalid; refusing to overwrite: {target}"
                )

            if temporary.exists():
                temporary.unlink()

            days = [
                f"{day:02d}"
                for day in range(
                    first_day.day,
                    last_day.day + 1,
                )
            ]

            request = {
                "product_type": "reanalysis",
                "variable": VARIABLES,
                "year": str(year),
                "month": [f"{month:02d}"],
                "day": days,
                "daily_statistic": "daily_mean",
                "time_zone": "utc+00:00",
                "frequency": "1_hourly",
                "area": AREA,
            }

            print(f"[DOWNLOAD] {month_key}: {first_day} to {last_day}")

            try:
                result = client.retrieve(DATASET, request)
                result.download(str(temporary))

                if not valid_archive(temporary, expected_dates):
                    raise RuntimeError(
                        "Downloaded archive failed ZIP/NetCDF validation"
                    )

                temporary.replace(target)

                records[month_key] = {
                    "month": month_key,
                    "status": "downloaded",
                    "filename": filename,
                    "size_bytes": target.stat().st_size,
                    "sha256": checksum(target),
                    "downloaded_at": datetime.now(timezone.utc).isoformat(),
                    "error": "",
                }

                downloaded += 1
                print(
                    f"[DONE] {month_key}: "
                    f"{target.stat().st_size / (1024 * 1024):.2f} MB"
                )

                save_manifest(records)

            except Exception as error:
                if temporary.exists():
                    temporary.unlink()

                records[month_key] = {
                    "month": month_key,
                    "status": "failed",
                    "filename": filename,
                    "size_bytes": "",
                    "sha256": "",
                    "downloaded_at": "",
                    "error": str(error),
                }

                save_manifest(records)
                raise RuntimeError(
                    f"Download failed for {month_key}. "
                    "Fix the issue and rerun the script to resume."
                ) from error

        current = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)

    print("\nERA5 download process finished.")
    print(f"Monthly requests: {total}")
    print(f"Newly downloaded: {downloaded}")
    print(f"Already available: {skipped}")
    print(f"Manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
