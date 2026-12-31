"""Preparation of assembled environmental datasets for shallow-water forcing."""

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import xarray as xr
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator

from port_twin_app.services.marine_data.shallow_water.domain import (
    ShallowWaterDomain,
)
from port_twin_app.services.marine_data.shallow_water.forcing import (
    ShallowWaterForcing,
)

DEFAULT_ERA5_PATH = Path("data/processed/marine/assembled/marine_era5_daily.nc")

SECONDS_PER_DAY = 86400


def _utc_datetime(value: datetime | str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("start_time must be a valid ISO-8601 datetime.") from exc

    if not isinstance(value, datetime):
        raise TypeError("start_time must be a datetime or ISO-8601 string.")

    if value.tzinfo is None:
        raise ValueError("start_time must include an explicit timezone.")

    value = value.astimezone(UTC)

    if value.hour or value.minute or value.second or value.microsecond:
        raise ValueError(
            "ERA5 daily forcing must start at 00:00 UTC to match daily timestamps."
        )

    return value


def _normalise_coordinates(
    dataset: xr.Dataset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    for coordinate in ("latitude", "longitude"):
        if coordinate not in dataset.coords:
            raise ValueError(f"ERA5 dataset is missing {coordinate!r}.")

    latitude = np.asarray(dataset.latitude.values, dtype=np.float64)
    longitude = np.asarray(dataset.longitude.values, dtype=np.float64)

    if latitude.ndim != 1 or longitude.ndim != 1:
        raise ValueError("ERA5 latitude and longitude must be 1D coordinates.")

    if latitude.size < 2 or longitude.size < 2:
        raise ValueError("ERA5 requires at least two latitude and longitude points.")

    if not np.isfinite(latitude).all() or not np.isfinite(longitude).all():
        raise ValueError("ERA5 coordinates contain non-finite values.")

    lat_order = np.argsort(latitude)
    lon_order = np.argsort(longitude)

    latitude = latitude[lat_order]
    longitude = longitude[lon_order]

    if np.any(np.diff(latitude) <= 0) or np.any(np.diff(longitude) <= 0):
        raise ValueError("ERA5 latitude and longitude coordinates must be unique.")

    return latitude, longitude, np.array([lat_order, lon_order], dtype=object)


def _interpolate_to_domain(
    values: np.ndarray,
    latitude: np.ndarray,
    longitude: np.ndarray,
    lat_order: np.ndarray,
    lon_order: np.ndarray,
    target_latitude: np.ndarray,
    target_longitude: np.ndarray,
    water_mask: np.ndarray,
) -> np.ndarray:
    """Bilinearly interpolate one geographic field without extrapolation."""

    ordered = values[np.ix_(lat_order, lon_order)]

    if not np.isfinite(ordered).all():
        raise ValueError(
            "Selected ERA5 wind field contains missing or non-finite data."
        )

    interpolator = RegularGridInterpolator(
        (latitude, longitude),
        ordered,
        method="linear",
        bounds_error=False,
        fill_value=np.nan,
    )

    query_points = np.column_stack((target_latitude.ravel(), target_longitude.ravel()))

    interpolated = interpolator(query_points).reshape(water_mask.shape)

    unsupported = water_mask & ~np.isfinite(interpolated)

    if unsupported.any():
        count = int(unsupported.sum())
        percentage = count / int(water_mask.sum()) * 100
        raise ValueError(
            "ERA5 does not spatially cover the complete computational water "
            f"domain: {count} cells ({percentage:.2f}%) are unsupported. "
            "Spatial extrapolation is disabled."
        )

    # The solver's forcing arrays require finite values on land too.
    # Land values are physically unused by the solver.
    interpolated[~water_mask] = 0.0

    return interpolated


def prepare_era5_wind_forcing(
    domain: ShallowWaterDomain,
    start_time: datetime | str,
    duration_seconds: float,
    dataset_path: str | Path = DEFAULT_ERA5_PATH,
) -> ShallowWaterForcing:
    """Prepare daily ERA5 wind fields on the supplied solver grid.

    ERA5 values are daily means. They are treated as piecewise-constant
    daily forcing, not interpolated into synthetic hourly observations.

    The requested start must exactly match a daily ERA5 timestamp at
    00:00 UTC. Spatial interpolation is bilinear in geographic coordinates.
    No spatial extrapolation or missing-water-cell filling is performed.

    The returned forcing contains wind only. It deliberately does not set
    initial currents or water levels from GLORYS or incompatible datums.
    """

    if not np.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("duration_seconds must be finite and positive.")

    duration_seconds = float(duration_seconds)
    start = _utc_datetime(start_time)
    dataset_path = Path(dataset_path)

    if not dataset_path.is_file():
        raise FileNotFoundError(f"ERA5 dataset not found: {dataset_path}")

    water_mask = np.asarray(domain.water_mask, dtype=bool)

    if water_mask.ndim != 2 or not water_mask.any():
        raise ValueError("Domain must contain a non-empty 2D water mask.")

    easting = np.asarray(domain.easting_m, dtype=np.float64)
    northing = np.asarray(domain.northing_m, dtype=np.float64)

    if easting.ndim != 1 or northing.ndim != 1:
        raise ValueError("Domain easting and northing coordinates must be 1D.")

    if water_mask.shape != (northing.size, easting.size):
        raise ValueError("Domain coordinates do not match its water-mask shape.")

    if not np.isfinite(easting).all() or not np.isfinite(northing).all():
        raise ValueError("Domain coordinates contain non-finite values.")

    source_crs = getattr(domain, "projected_crs", None)
    if not source_crs:
        raise ValueError("Domain must declare its projected CRS.")

    transformer = Transformer.from_crs(
        source_crs,
        "EPSG:4326",
        always_xy=True,
    )

    target_x, target_y = np.meshgrid(easting, northing)
    target_lon, target_lat = transformer.transform(target_x, target_y)

    if not np.isfinite(target_lon).all() or not np.isfinite(target_lat).all():
        raise ValueError(
            "Transforming the solver grid to geographic coordinates failed."
        )

    with xr.open_dataset(dataset_path) as source:
        time_name = (
            "valid_time"
            if "valid_time" in source.coords
            else "time"
            if "time" in source.coords
            else None
        )

        if time_name is None:
            raise ValueError("ERA5 dataset must contain valid_time or time.")

        for variable in ("u10", "v10"):
            if variable not in source.data_vars:
                raise ValueError(f"ERA5 dataset is missing {variable!r}.")

        latitude, longitude, orders = _normalise_coordinates(source)
        lat_order, lon_order = orders

        source_times = np.asarray(source[time_name].values).astype("datetime64[ns]")

        if source_times.ndim != 1 or source_times.size == 0:
            raise ValueError("ERA5 time coordinate must be a non-empty 1D axis.")

        if np.any(
            np.diff(source_times).astype("timedelta64[ns]").astype(np.int64) <= 0
        ):
            raise ValueError("ERA5 time coordinate must be strictly increasing.")

        start64 = np.datetime64(start.replace(tzinfo=None), "ns")
        start_indices = np.flatnonzero(source_times == start64)

        if start_indices.size != 1:
            raise ValueError(
                f"ERA5 has no unique daily record at {start.isoformat()}. "
                "Choose an available daily timestamp."
            )

        # Daily samples are indexed at midnight. Include every daily record
        # needed by the simulation, then append a held final sample at the
        # endpoint so the RK2 endpoint evaluation cannot switch to a new day.
        number_of_days = int(np.ceil(duration_seconds / SECONDS_PER_DAY))
        required_indices = int(start_indices[0]) + np.arange(number_of_days, dtype=int)

        if required_indices[-1] >= source_times.size:
            raise ValueError(
                "ERA5 dataset does not cover every day required by the "
                "requested simulation duration."
            )

        selected_times = source_times[required_indices]

        expected_times = start64 + (np.arange(number_of_days).astype("timedelta64[D]"))

        if not np.array_equal(selected_times, expected_times):
            raise ValueError(
                "ERA5 daily records are not consecutive; missing dates prevent "
                "continuous piecewise-constant forcing."
            )

        u_data = (
            source["u10"]
            .transpose(time_name, "latitude", "longitude")
            .isel({time_name: required_indices})
            .values
        )

        v_data = (
            source["v10"]
            .transpose(time_name, "latitude", "longitude")
            .isel({time_name: required_indices})
            .values
        )

        if u_data.shape != v_data.shape:
            raise ValueError("ERA5 u10 and v10 dimensions do not match.")

        wind_u = []
        wind_v = []

        for index in range(number_of_days):
            wind_u.append(
                _interpolate_to_domain(
                    u_data[index],
                    latitude,
                    longitude,
                    lat_order,
                    lon_order,
                    target_lat,
                    target_lon,
                    water_mask,
                )
            )
            wind_v.append(
                _interpolate_to_domain(
                    v_data[index],
                    latitude,
                    longitude,
                    lat_order,
                    lon_order,
                    target_lat,
                    target_lon,
                    water_mask,
                )
            )

        source_attrs = dict(source.attrs)
        source_period_start = str(source_times[0])
        source_period_end = str(source_times[-1])
        source_grid_shape = [
            int(latitude.size),
            int(longitude.size),
        ]

    # Build elapsed times from daily boundaries. The final field is repeated
    # at the simulation endpoint, preserving the last day's daily mean.
    elapsed_times = np.arange(number_of_days, dtype=np.float64) * SECONDS_PER_DAY

    wind_u = np.stack(wind_u, axis=0)
    wind_v = np.stack(wind_v, axis=0)

    if elapsed_times[-1] < duration_seconds:
        elapsed_times = np.append(elapsed_times, duration_seconds)
        wind_u = np.concatenate((wind_u, wind_u[-1:]), axis=0)
        wind_v = np.concatenate((wind_v, wind_v[-1:]), axis=0)
    elif elapsed_times[-1] == duration_seconds:
        # The final sample is already the final day's field. No next-day
        # sample is included at the endpoint.
        pass

    metadata = {
        "source_dataset": dataset_path.name,
        "source_period_start": source_period_start,
        "source_period_end": source_period_end,
        "source_product": source_attrs.get("source_product", "ERA5"),
        "source_temporal_semantics": "daily mean",
        "source_grid_shape": source_grid_shape,
        "source_grid_resolution": "native ERA5 grid; no downscaling",
        "source_variables": ["u10", "v10"],
        "source_units": "m s-1",
        "simulation_start_time_utc": start.isoformat(),
        "simulation_duration_seconds": duration_seconds,
        "temporal_interpolation": "previous; piecewise constant daily means",
        "spatial_interpolation": "bilinear in EPSG:4326",
        "spatial_extrapolation": False,
        "target_crs": str(source_crs),
        "target_grid_shape": list(water_mask.shape),
        "target_grid_spacing_m": float(domain.grid_spacing_m),
        "target_water_cells": int(water_mask.sum()),
        "initial_water_level_supplied": False,
        "initial_currents_supplied": False,
    }

    return ShallowWaterForcing(
        wind_time_seconds=elapsed_times,
        wind_u_ms=wind_u,
        wind_v_ms=wind_v,
        wind_interpolation_method="previous",
        source_metadata_json=json.dumps(metadata, sort_keys=True),
    )
