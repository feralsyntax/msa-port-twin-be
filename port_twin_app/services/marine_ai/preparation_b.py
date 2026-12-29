"""Prepare Copernicus, GEBCO and ERA5 data for marine FNO Experiment B."""

import csv
import io
from calendar import monthrange
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import rasterio
import xarray as xr

from .preparation_real import (
    FORECAST_STEPS,
    TEST_YEARS,
    TRAIN_YEARS,
    VALIDATION_YEARS,
    _coordinate_channels,
    _load_reanalysis,
)

DATASET_VERSION = "copernicus-gebco-era5-2020-2025"
MODEL_INPUT_CHANNELS = 9
OUTPUT_CHANNELS = 3

INPUT_CHANNEL_ORDER = (
    "initial_zos",
    "initial_uo",
    "initial_vo",
    "ocean_mask",
    "normalized_longitude",
    "normalized_latitude",
    "bathymetry_m",
    "era5_u10_ms",
    "era5_v10_ms",
)

OUTPUT_CHANNEL_ORDER = ("zos", "uo", "vo")

ERA5_START_MONTH = "2019-12"
ERA5_END_MONTH = "2025-12"

ERA5_U_VARIABLE = "u10"
ERA5_V_VARIABLE = "v10"

ERA5_U_MEMBER = "10m_u_component_of_wind_stream-oper_daily-mean.nc"
ERA5_V_MEMBER = "10m_v_component_of_wind_0_daily-mean.nc"


@dataclass(frozen=True)
class MarineFNOBSample:
    """One initial state, preceding-day winds and six daily targets."""

    sample_id: str
    start_time: np.datetime64
    wind_time: np.datetime64
    inputs: np.ndarray
    target: np.ndarray


@dataclass(frozen=True)
class MarineFNOBSplit:
    """Chronologically separated Experiment B samples."""

    train: tuple[MarineFNOBSample, ...]
    validation: tuple[MarineFNOBSample, ...]
    test: tuple[MarineFNOBSample, ...]
    longitude: np.ndarray
    latitude: np.ndarray
    water_mask: np.ndarray
    bathymetry: np.ndarray

    @property
    def total_samples(self) -> int:
        return len(self.train) + len(self.validation) + len(self.test)


def _read_era5_manifest(
    manifest_path: Path,
    project_root: Path,
) -> tuple[tuple[str, Path], ...]:
    """Read the ERA5 download manifest and locate required archives."""

    if not manifest_path.is_file():
        raise FileNotFoundError(f"ERA5 manifest not found: {manifest_path}")

    with manifest_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {"month", "status", "filename"}

        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"ERA5 manifest must contain columns: {sorted(required)}")

        records = list(reader)

    record_by_month = {}

    for record in records:
        month = record["month"]

        if month in record_by_month:
            raise ValueError(f"Duplicate ERA5 manifest month: {month}")

        record_by_month[month] = record

    required_months = [
        ERA5_START_MONTH,
        *(
            f"{year}-{month:02d}"
            for year in range(2020, 2026)
            for month in range(1, 13)
        ),
    ]

    result = []

    for month in required_months:
        record = record_by_month.get(month)

        if record is None:
            raise ValueError(f"ERA5 manifest is missing month {month}.")

        if record["status"] != "downloaded":
            raise ValueError(f"ERA5 manifest month {month} is not marked downloaded.")

        filename = record["filename"]

        if not filename:
            raise ValueError(f"ERA5 manifest month {month} has no filename.")

        archive_path = Path(filename)

        if not archive_path.is_absolute():
            archive_path = project_root / "data/raw/era5_daily_wind" / archive_path

        if not archive_path.is_file():
            raise FileNotFoundError(
                f"ERA5 archive for {month} does not exist: {archive_path}"
            )

        result.append((month, archive_path))

    return tuple(result)


def _load_era5_member(
    archive: ZipFile,
    member_name: str,
    variable_name: str,
    archive_label: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and validate one ERA5 wind variable from a ZIP member."""

    if member_name not in archive.namelist():
        raise ValueError(f"{archive_label} is missing required member {member_name}.")

    with archive.open(member_name) as member:
        content = member.read()

    with xr.open_dataset(io.BytesIO(content)) as source:
        dataset = source.load()

    try:
        if variable_name not in dataset.data_vars:
            raise ValueError(f"{member_name} does not contain {variable_name}.")

        if dataset[variable_name].attrs.get("units") != "m s**-1":
            raise ValueError(
                f"{member_name} has unexpected wind units: "
                f"{dataset[variable_name].attrs.get('units')!r}."
            )

        required_coordinates = {"valid_time", "latitude", "longitude"}
        missing = required_coordinates.difference(dataset.coords)

        if missing:
            raise ValueError(
                f"{member_name} is missing coordinates: {sorted(missing)}."
            )

        variable = dataset[variable_name]

        if set(variable.dims) != {
            "valid_time",
            "latitude",
            "longitude",
        }:
            raise ValueError(
                f"{member_name} has unexpected dimensions: {variable.dims}."
            )

        variable = variable.transpose(
            "valid_time",
            "latitude",
            "longitude",
        )

        times = dataset["valid_time"].values.astype("datetime64[ns]")
        latitude = np.asarray(dataset["latitude"].values, dtype=np.float64)
        longitude = np.asarray(dataset["longitude"].values, dtype=np.float64)
        values = np.asarray(variable.values, dtype=np.float32)

        if times.ndim != 1 or times.size == 0:
            raise ValueError(f"{member_name} has invalid timestamps.")

        if (
            latitude.ndim != 1
            or longitude.ndim != 1
            or not np.isfinite(latitude).all()
            or not np.isfinite(longitude).all()
        ):
            raise ValueError(f"{member_name} has invalid spatial coordinates.")

        if len(np.unique(times)) != len(times):
            raise ValueError(f"{member_name} contains duplicate timestamps.")

        if not np.isfinite(values).all() or values.shape != (
            len(times),
            len(latitude),
            len(longitude),
        ):
            raise ValueError(f"{member_name} contains invalid wind values.")

        return times, latitude, longitude, values

    finally:
        dataset.close()


def _load_era5_month(
    archive_path: Path,
    expected_month: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a monthly pair of ERA5 daily-mean wind fields."""

    try:
        with ZipFile(archive_path) as archive:
            u_times, u_lat, u_lon, u_values = _load_era5_member(
                archive,
                ERA5_U_MEMBER,
                ERA5_U_VARIABLE,
                archive_path.name,
            )

            v_times, v_lat, v_lon, v_values = _load_era5_member(
                archive,
                ERA5_V_MEMBER,
                ERA5_V_VARIABLE,
                archive_path.name,
            )

    except BadZipFile as exc:
        raise ValueError(
            f"ERA5 archive is not a valid ZIP file: {archive_path}"
        ) from exc

    if not (
        np.array_equal(u_times, v_times)
        and np.array_equal(u_lat, v_lat)
        and np.array_equal(u_lon, v_lon)
    ):
        raise ValueError(f"ERA5 u10 and v10 coordinates differ in {archive_path.name}.")

    month_start = np.datetime64(f"{expected_month}-01", "D")

    if expected_month == ERA5_START_MONTH:
        expected_times = np.arange(
            np.datetime64("2019-12-26"),
            np.datetime64("2020-01-01"),
            np.timedelta64(1, "D"),
        )
    else:
        year, month = map(int, expected_month.split("-"))
        expected_days = monthrange(year, month)[1]
        expected_times = month_start + np.arange(expected_days).astype("timedelta64[D]")

    if not np.array_equal(
        u_times.astype("datetime64[D]"),
        expected_times,
    ):
        raise ValueError(f"ERA5 archive {archive_path.name} has unexpected dates.")

    return (
        u_times,
        u_lat,
        u_lon,
        u_values,
        v_values,
    )


def _load_era5_winds(
    manifest_path: Path,
    project_root: Path,
    target_longitude: np.ndarray,
    target_latitude: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load daily ERA5 winds and interpolate them to the Copernicus grid."""

    monthly_files = _read_era5_manifest(manifest_path, project_root)

    wind_by_date = {}
    reference_latitude = None
    reference_longitude = None

    for month, archive_path in monthly_files:
        times, latitude, longitude, u_values, v_values = _load_era5_month(
            archive_path,
            month,
        )

        if reference_latitude is None:
            reference_latitude = latitude
            reference_longitude = longitude
        elif not (
            np.array_equal(latitude, reference_latitude)
            and np.array_equal(longitude, reference_longitude)
        ):
            raise ValueError(f"ERA5 spatial grid changes in {archive_path.name}.")

        # xarray interpolation requires ascending coordinates.
        u_field = (
            xr.DataArray(
                u_values,
                dims=("valid_time", "latitude", "longitude"),
                coords={
                    "valid_time": times,
                    "latitude": latitude,
                    "longitude": longitude,
                },
            )
            .sortby("latitude")
            .sortby("longitude")
        )

        v_field = (
            xr.DataArray(
                v_values,
                dims=("valid_time", "latitude", "longitude"),
                coords={
                    "valid_time": times,
                    "latitude": latitude,
                    "longitude": longitude,
                },
            )
            .sortby("latitude")
            .sortby("longitude")
        )

        u_sampled = u_field.interp(
            latitude=target_latitude,
            longitude=target_longitude,
            method="linear",
        ).values.astype(np.float32)

        v_sampled = v_field.interp(
            latitude=target_latitude,
            longitude=target_longitude,
            method="linear",
        ).values.astype(np.float32)

        if not (np.isfinite(u_sampled).all() and np.isfinite(v_sampled).all()):
            raise ValueError(
                f"ERA5 interpolation produced non-finite values in {month}."
            )

        for index, timestamp in enumerate(times):
            date = np.datetime_as_string(
                timestamp.astype("datetime64[D]"),
                unit="D",
            )

            if date in wind_by_date:
                raise ValueError(f"Duplicate ERA5 wind date: {date}")

            wind_by_date[date] = (
                u_sampled[index],
                v_sampled[index],
            )

    return wind_by_date


def _load_bathymetry(
    path: Path,
    longitude: np.ndarray,
    latitude: np.ndarray,
    water_mask: np.ndarray,
) -> np.ndarray:
    """Interpolate GEBCO elevation and apply the agreed ocean-mask policy."""

    if not path.is_file():
        raise FileNotFoundError(f"GEBCO bathymetry file not found: {path}")

    if path.suffix.lower() in {".tif", ".tiff"}:
        with rasterio.open(path) as source:
            if source.count != 1:
                raise ValueError("GEBCO elevation GeoTIFF must contain one band.")

            if source.crs is None or source.crs.to_epsg() != 4326:
                raise ValueError("GEBCO elevation GeoTIFF must use EPSG:4326.")

            transform = source.transform

            if (
                not np.isclose(transform.b, 0.0)
                or not np.isclose(transform.d, 0.0)
                or transform.a <= 0
                or transform.e >= 0
            ):
                raise ValueError("GEBCO elevation GeoTIFF must be north-up.")

            source_longitude = (
                transform.c
                + (np.arange(source.width, dtype=np.float64) + 0.5) * transform.a
            )
            source_latitude = (
                transform.f
                + (np.arange(source.height, dtype=np.float64) + 0.5) * transform.e
            )

            values = np.ma.asarray(
                source.read(1, masked=True),
                dtype=np.float64,
            )
            values = np.asarray(
                np.ma.filled(values, np.nan),
                dtype=np.float64,
            )

        elevation = xr.DataArray(
            np.flipud(values),
            dims=("lat", "lon"),
            coords={
                "lat": source_latitude[::-1].copy(),
                "lon": source_longitude,
            },
            name="elevation",
        )

    else:
        with xr.open_dataset(path) as source:
            dataset = source.load()

        try:
            if "elevation" not in dataset.data_vars:
                raise ValueError("GEBCO file must contain an elevation variable.")

            if not {"lat", "lon"}.issubset(dataset.coords):
                raise ValueError("GEBCO file must contain lat and lon coordinates.")

            elevation = dataset["elevation"]

            if elevation.dims != ("lat", "lon"):
                raise ValueError(
                    f"Unexpected GEBCO elevation dimensions: {elevation.dims}."
                )

            elevation = elevation.sortby("lat").sortby("lon")

        finally:
            dataset.close()

    elevation = elevation.sortby("lat").sortby("lon")

    sampled = elevation.interp(
        lat=latitude,
        lon=longitude,
        method="linear",
    ).values.astype(np.float32)

    if sampled.shape != water_mask.shape:
        raise ValueError("Interpolated GEBCO grid does not match Copernicus.")

    if not np.isfinite(sampled).all():
        raise ValueError("GEBCO interpolation contains non-finite values.")

    # Copernicus defines the experiment's ocean mask.
    # Positive elevations within that mask are clipped to zero.
    # Land cells are also zeroed.
    bathymetry = np.where(
        water_mask,
        np.minimum(sampled, 0.0),
        0.0,
    ).astype(np.float32)

    if not np.isfinite(bathymetry).all():
        raise ValueError("Processed bathymetry contains non-finite values.")

    return bathymetry


def _extract_partition_samples(
    times: np.ndarray,
    fields: np.ndarray,
    water_mask: np.ndarray,
    longitude_grid: np.ndarray,
    latitude_grid: np.ndarray,
    bathymetry: np.ndarray,
    wind_by_date: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[MarineFNOBSample, ...]:
    """Build six-day samples using winds from the preceding UTC day."""

    if len(times) <= FORECAST_STEPS:
        raise ValueError("Partition is shorter than the forecast horizon.")

    mask_channel = water_mask.astype(np.float32)
    bathymetry_channel = bathymetry[None, :, :]
    samples = []

    for start in range(len(times) - FORECAST_STEPS):
        initial_time = times[start]
        wind_time = initial_time.astype("datetime64[D]") - np.timedelta64(1, "D")
        wind_date = np.datetime_as_string(wind_time, unit="D")

        if wind_date not in wind_by_date:
            raise ValueError(f"Missing preceding-day ERA5 wind data for {wind_date}.")

        initial_state = fields[start]

        initial_inputs = np.where(
            water_mask[None, :, :],
            initial_state,
            0.0,
        )

        u10, v10 = wind_by_date[wind_date]

        wind_inputs = np.stack((u10, v10), axis=0)

        # Winds and bathymetry are zeroed over land.
        wind_inputs = np.where(
            water_mask[None, :, :],
            wind_inputs,
            0.0,
        )

        inputs = np.concatenate(
            (
                initial_inputs,
                mask_channel[None, :, :],
                longitude_grid[None, :, :],
                latitude_grid[None, :, :],
                bathymetry_channel,
                wind_inputs,
            ),
            axis=0,
        ).astype(np.float32, copy=False)

        if inputs.shape[0] != MODEL_INPUT_CHANNELS:
            raise ValueError("Experiment B input channel count is incorrect.")

        # Preserve NaN land targets for masked training loss.
        target = fields[start + 1 : start + 1 + FORECAST_STEPS].copy()

        date_label = np.datetime_as_string(initial_time, unit="D")

        samples.append(
            MarineFNOBSample(
                sample_id=f"experiment_b_{date_label}",
                start_time=initial_time,
                wind_time=wind_time.astype("datetime64[ns]"),
                inputs=inputs,
                target=target,
            )
        )

    return tuple(samples)


def prepare_marine_fno_b_dataset(
    copernicus_manifest_path: str | Path = (
        "data/raw/copernicus/mombasa_reanalysis_2020_2025_manifest.csv"
    ),
    era5_manifest_path: str | Path = ("data/raw/era5_daily_wind/download_manifest.csv"),
    bathymetry_path: str | Path = (
        "data/processed/marine/gebco_2026/gebco_2026_elevation.tif"
    ),
    project_root: str | Path | None = None,
) -> MarineFNOBSplit:
    """Prepare Experiment B with Copernicus, GEBCO and preceding-day ERA5."""

    root = Path(project_root) if project_root is not None else Path.cwd()

    def resolve(path: str | Path) -> Path:
        result = Path(path)
        return result if result.is_absolute() else root / result

    times, longitude, latitude, fields, water_mask = _load_reanalysis(
        resolve(copernicus_manifest_path),
        root,
    )

    bathymetry = _load_bathymetry(
        resolve(bathymetry_path),
        longitude,
        latitude,
        water_mask,
    )

    wind_by_date = _load_era5_winds(
        resolve(era5_manifest_path),
        root,
        longitude,
        latitude,
    )

    longitude_grid, latitude_grid = _coordinate_channels(
        longitude,
        latitude,
    )

    years = times.astype("datetime64[Y]").astype(int) + 1970

    partition_years = {
        "train": TRAIN_YEARS,
        "validation": VALIDATION_YEARS,
        "test": TEST_YEARS,
    }

    partitions = {}

    for name, selected_years in partition_years.items():
        selected = np.isin(years, selected_years)

        partitions[name] = _extract_partition_samples(
            times[selected],
            fields[selected],
            water_mask,
            longitude_grid,
            latitude_grid,
            bathymetry,
            wind_by_date,
        )

    result = MarineFNOBSplit(
        train=partitions["train"],
        validation=partitions["validation"],
        test=partitions["test"],
        longitude=longitude.copy(),
        latitude=latitude.copy(),
        water_mask=water_mask.copy(),
        bathymetry=bathymetry.copy(),
    )

    expected_counts = {
        "train": 1455,
        "validation": 360,
        "test": 359,
    }

    actual_counts = {
        "train": len(result.train),
        "validation": len(result.validation),
        "test": len(result.test),
    }

    if actual_counts != expected_counts:
        raise ValueError(
            f"Unexpected Experiment B sample counts: {actual_counts}; "
            f"expected {expected_counts}."
        )

    return result
