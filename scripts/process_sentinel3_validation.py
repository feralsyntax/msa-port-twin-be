import csv
import json
from pathlib import Path

import numpy as np
import xarray as xr


INPUT_DIR = Path("data/raw/sentinel3")
OUTPUT_DIR = Path("data/processed/sentinel3")

# Only samples with the dedicated SSHA quality flag.
SAMPLE_FILES = {
    2019: "S3A_20190422_enhanced_measurement.nc",
    2020: "S3B_20200926_enhanced_measurement.nc",
    2021: "S3_2021_enhanced_measurement.nc",
    2023: "S3_2023_enhanced_measurement.nc",
    2024: "S3A_20241202_enhanced_measurement.nc",
    2025: "S3_2025_enhanced_measurement.nc",
}

BOUNDS = {
    "west": 39.0,
    "east": 41.0,
    "south": -5.0,
    "north": -3.0,
}

DIAGNOSTIC_VARIABLES = (
    "dist_coast_01",
    "range_ocean_rms_01_ku",
    "agc_rms_01_ku",
    "sig0_ocean_rms_01_ku",
    "swh_ocean_rms_01_ku",
    "range_ocean_numval_01_ku",
    "rain_flag_01_ku",
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

observation_path = OUTPUT_DIR / "sentinel3_regional_observations.csv"
summary_path = OUTPUT_DIR / "sentinel3_qc_summary.json"

summary = {
    "region": BOUNDS,
    "quality_control": {
        "finite_ssha_01_ku": True,
        "quality_ssha_01_ku": 0,
        "surf_type_01": 0,
        "surf_class_01": 0,
    },
    "excluded_years": {
        "2022": "The inspected sample lacks quality_ssha_01_ku."
    },
    "products": {},
}

fieldnames = [
    "year",
    "source_file",
    "time",
    "latitude",
    "longitude",
    "ssha_01_ku",
    "quality_ssha_01_ku",
    "surf_type_01",
    "surf_class_01",
    *DIAGNOSTIC_VARIABLES,
    "accepted",
    "rejection_reason",
]


def value_at(values, index):
    value = values[index]

    if isinstance(value, np.datetime64):
        if np.isnat(value):
            return ""
        return np.datetime_as_string(value, unit="ns")

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, float) and not np.isfinite(value):
        return ""

    return value


with observation_path.open("w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()

    for year, filename in SAMPLE_FILES.items():
        input_path = INPUT_DIR / filename

        if not input_path.exists():
            raise FileNotFoundError(f"Missing input file: {input_path}")

        with xr.open_dataset(input_path) as ds:
            required = (
                "time_01",
                "lat_01",
                "lon_01",
                "ssha_01_ku",
                "quality_ssha_01_ku",
                "surf_type_01",
                "surf_class_01",
            )
            missing = [name for name in required if name not in ds]

            if missing:
                raise ValueError(
                    f"{filename} is missing required variables: {missing}"
                )

            times = ds["time_01"].values
            latitudes = ds["lat_01"].values
            longitudes = ds["lon_01"].values
            ssha = ds["ssha_01_ku"].values
            quality = ds["quality_ssha_01_ku"].values
            surface_type = ds["surf_type_01"].values
            surface_class = ds["surf_class_01"].values

            # Convert longitudes from 0–360 to -180–180 where necessary.
            normalized_longitudes = np.where(
                longitudes > 180,
                longitudes - 360,
                longitudes,
            )

            regional = (
                np.isfinite(latitudes)
                & np.isfinite(normalized_longitudes)
                & (latitudes >= BOUNDS["south"])
                & (latitudes <= BOUNDS["north"])
                & (normalized_longitudes >= BOUNDS["west"])
                & (normalized_longitudes <= BOUNDS["east"])
            )

            regional_indices = np.flatnonzero(regional)

            finite_ssha = np.isfinite(ssha[regional])
            good_flag = quality[regional] == 0
            bad_flag = quality[regional] == 1

            surface_ok = (
                (surface_type[regional] == 0)
                & (surface_class[regional] == 0)
            )

            accepted = finite_ssha & good_flag & surface_ok

            product_summary = {
                "source_file": filename,
                "regional_observations": int(len(regional_indices)),
                "finite_ssha": int(finite_ssha.sum()),
                "good_ssha_flag": int((finite_ssha & good_flag).sum()),
                "bad_ssha_flag": int((finite_ssha & bad_flag).sum()),
                "surface_filter_excluded": int(
                    (finite_ssha & good_flag & ~surface_ok).sum()
                ),
                "accepted_observations": int(accepted.sum()),
            }

            for position, index in enumerate(regional_indices):
                reasons = []

                if not np.isfinite(ssha[index]):
                    reasons.append("missing_ssha")
                if quality[index] != 0:
                    reasons.append("ssha_quality_not_good")
                if surface_type[index] != 0:
                    reasons.append("surface_type_not_0")
                if surface_class[index] != 0:
                    reasons.append("surface_class_not_0")

                row = {
                    "year": year,
                    "source_file": filename,
                    "time": value_at(times, index),
                    "latitude": value_at(latitudes, index),
                    "longitude": value_at(normalized_longitudes, index),
                    "ssha_01_ku": value_at(ssha, index),
                    "quality_ssha_01_ku": value_at(quality, index),
                    "surf_type_01": value_at(surface_type, index),
                    "surf_class_01": value_at(surface_class, index),
                    "accepted": bool(accepted[position]),
                    "rejection_reason": ";".join(reasons),
                }

                for name in DIAGNOSTIC_VARIABLES:
                    if name in ds:
                        row[name] = value_at(ds[name].values, index)
                    else:
                        row[name] = ""

                writer.writerow(row)

            summary["products"][str(year)] = product_summary

            print(
                f"{year}: regional={product_summary['regional_observations']}, "
                f"finite={product_summary['finite_ssha']}, "
                f"good={product_summary['good_ssha_flag']}, "
                f"accepted={product_summary['accepted_observations']}"
            )

with summary_path.open("w", encoding="utf-8") as json_file:
    json.dump(summary, json_file, indent=2)

print(f"\nObservations: {observation_path}")
print(f"QC summary:   {summary_path}")
