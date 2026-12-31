"""Historical ERA5-forced shallow-water hindcast dataset generation."""

import json
from dataclasses import asdict, replace
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from port_twin_app.services.marine_data.shallow_water.config import (
    ShallowWaterConfig,
)
from port_twin_app.services.marine_data.shallow_water.domain import (
    load_shallow_water_domain,
)
from port_twin_app.services.marine_data.shallow_water.preparation import (
    prepare_era5_wind_forcing,
)
from port_twin_app.services.marine_data.shallow_water.solver import (
    run_shallow_water_simulation,
)

from .dataset import (
    DEFAULT_OUTPUT_DIRECTORY,
    SOLVER_VERSION,
    _prepare_netcdf_dataset,
)


def _normalise_start_date(value: datetime | date | str) -> datetime:
    """Return a UTC-midnight timestamp compatible with daily ERA5 records."""

    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"Invalid hindcast start date: {value!r}") from exc
    elif isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime(value.year, value.month, value.day, tzinfo=UTC)
    else:
        raise TypeError("Start dates must be date, datetime, or ISO date strings.")

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    else:
        parsed = parsed.astimezone(UTC)

    if any((parsed.hour, parsed.minute, parsed.second, parsed.microsecond)):
        raise ValueError(
            "ERA5 hindcast start dates must be at 00:00 UTC because "
            "the source dataset contains daily records."
        )

    return parsed


def _build_hindcast_provenance(
    start_time: datetime,
    config: ShallowWaterConfig,
    domain,
    dataset,
    forcing_metadata: dict,
) -> dict:
    """Build reproducibility metadata for one ERA5-forced hindcast."""

    return {
        "data_classification": "simulated_hindcast",
        "is_observed": False,
        "is_ground_truth": False,
        "simulation_start_time_utc": start_time.isoformat(),
        "simulation_duration_seconds": config.duration_seconds,
        "forcing": {
            "wind": forcing_metadata,
            "tide": {
                "type": "idealized sinusoidal M2-like boundary condition",
                "boundary": config.tidal_boundary,
                "amplitude_m": config.tide_amplitude_m,
                "period_seconds": config.tide_period_seconds,
                "phase_radians": config.tide_phase_radians,
                "calibrated_to_local_observations": False,
            },
            "initial_conditions": {
                "water_level": "zero anomaly relative to solver vertical reference",
                "depth_averaged_currents": "zero",
            },
        },
        "solver": {
            "name": "2D nonlinear shallow-water equations",
            "version": SOLVER_VERSION,
            "numerical_scheme": dataset.attrs.get("numerical_flux"),
            "time_integrator": dataset.attrs.get("time_integrator"),
        },
        "configuration": asdict(config),
        "bathymetry": {
            "source_file": domain.source_file,
            "source_sha256": domain.source_sha256,
            "source_dataset_version": domain.source_dataset_version,
            "source_vertical_reference": domain.source_vertical_reference,
            "projected_crs": domain.projected_crs,
            "grid_spacing_m": domain.grid_spacing_m,
            "total_water_cells": domain.total_water_cells,
            "excluded_water_cells": domain.excluded_water_cells,
        },
        "diagnostics": {
            "mass_balance_residual_variable": "mass_balance_residual_m3",
            "mass_balance_residual_definition": (
                "water_volume_m3 - initial_water_volume_m3 "
                "- boundary_volume_exchange_m3"
            ),
        },
        "output": {
            "format": "NetCDF",
            "engine": "h5netcdf",
            "dimensions": {
                name: int(size) for name, size in dataset.sizes.items()
            },
            "variables": list(dataset.data_vars),
        },
        "generated_at": datetime.now(UTC).isoformat(),
    }


def generate_era5_hindcast_datasets(
    start_dates: tuple[datetime | date | str, ...] | list[datetime | date | str],
    output_directory: str | Path = DEFAULT_OUTPUT_DIRECTORY / "era5_hindcasts",
    duration_seconds: float = 24 * 3600,
    output_interval_seconds: float = 3600,
    domain=None,
    config: ShallowWaterConfig | None = None,
    era5_dataset_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Generate historical ERA5-wind-forced shallow-water simulations.

    Each start date produces an independent simulation. ERA5 daily-mean
    winds are applied as piecewise-constant fields. The east boundary
    continues to use the explicitly documented idealized tidal condition.

    The default initial state is zero water-level anomaly and zero
    depth-averaged currents. These are model assumptions, not observations.

    Returns a mapping from YYYYMMDD identifiers to NetCDF paths.
    """

    if not start_dates:
        raise ValueError("At least one hindcast start date must be supplied.")

    if not np.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("duration_seconds must be finite and positive.")

    if (
        not np.isfinite(output_interval_seconds)
        or output_interval_seconds <= 0
    ):
        raise ValueError("output_interval_seconds must be finite and positive.")

    normalised_dates = tuple(_normalise_start_date(value) for value in start_dates)
    date_keys = tuple(value.strftime("%Y%m%d") for value in normalised_dates)

    if len(set(date_keys)) != len(date_keys):
        raise ValueError("Hindcast start dates must be unique.")

    base_config = config or ShallowWaterConfig()
    run_config = replace(
        base_config,
        duration_seconds=float(duration_seconds),
        output_interval_seconds=float(output_interval_seconds),
    )

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    domain = domain or load_shallow_water_domain()
    generated_files: dict[str, Path] = {}

    for start_time, date_key in zip(normalised_dates, date_keys):
        netcdf_path = output_directory / f"era5_hindcast_{date_key}.nc"
        provenance_path = (
            output_directory / f"era5_hindcast_{date_key}.provenance.json"
        )

        if not overwrite and (netcdf_path.exists() or provenance_path.exists()):
            raise FileExistsError(
                f"Hindcast output already exists for {date_key}. "
                "Set overwrite=True to replace it."
            )

        forcing_kwargs = {}
        if era5_dataset_path is not None:
            forcing_kwargs["dataset_path"] = era5_dataset_path

        forcing = prepare_era5_wind_forcing(
            domain=domain,
            start_time=start_time,
            duration_seconds=run_config.duration_seconds,
            **forcing_kwargs,
        )

        dataset = run_shallow_water_simulation(
            domain=domain,
            config=run_config,
            forcing=forcing,
        )

        try:
            forcing_metadata = json.loads(forcing.source_metadata_json or "{}")

            volume = np.asarray(dataset["water_volume_m3"].values, dtype=np.float64)
            boundary_exchange = np.asarray(
                dataset["boundary_volume_exchange_m3"].values,
                dtype=np.float64,
            )

            if volume.ndim != 1 or boundary_exchange.shape != volume.shape:
                raise ValueError(
                    "Solver returned incompatible water-volume diagnostics."
                )

            mass_balance_residual = (
                volume - volume[0] - boundary_exchange
            )

            dataset["mass_balance_residual_m3"] = (
                ("time_seconds",),
                mass_balance_residual,
                {
                    "units": "m3",
                    "long_name": (
                        "Water-volume conservation residual after accounting "
                        "for net boundary exchange"
                    ),
                },
            )

            dataset.attrs.update(
                {
                    "dataset_version": "era5-hindcast-v1",
                    "scenario_name": f"era5_hindcast_{date_key}",
                    "data_classification": "simulated_hindcast",
                    "is_observed": 0,
                    "is_ground_truth": 0,
                    "simulation_start_time_utc": start_time.isoformat(),
                    "wind_source": "ERA5 daily-mean 10m wind components",
                    "wind_temporal_interpolation": "previous; piecewise constant",
                    "tide_boundary_assumption": (
                        "uncalibrated idealized sinusoidal M2-like tide"
                    ),
                    "initial_conditions_assumption": (
                        "zero water-level anomaly and zero depth-averaged currents"
                    ),
                    "configuration_json": json.dumps(
                        asdict(run_config),
                        sort_keys=True,
                    ),
                    "forcing_metadata_json": json.dumps(
                        forcing_metadata,
                        sort_keys=True,
                    ),
                }
            )

            provenance = _build_hindcast_provenance(
                start_time=start_time,
                config=run_config,
                domain=domain,
                dataset=dataset,
                forcing_metadata=forcing_metadata,
            )

            netcdf_dataset = _prepare_netcdf_dataset(dataset)
            try:
                netcdf_dataset.to_netcdf(
                    netcdf_path,
                    engine="h5netcdf",
                )
            finally:
                netcdf_dataset.close()

            provenance_path.write_text(
                json.dumps(provenance, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        finally:
            dataset.close()

        generated_files[date_key] = netcdf_path

    return generated_files
