"""Preparation of scenario-separated samples for Harbour FNO training."""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import xarray as xr

DEFAULT_DATASET_PATH = Path(
    "data/processed/marine/assembled/marine_shallow_water_scenarios.nc"
)

STATE_VARIABLES = (
    "water_level_m",
    "current_u_ms",
    "current_v_ms",
)

REQUIRED_VARIABLES = (
    *STATE_VARIABLES,
    "bathymetry_m",
    "water_mask",
)

TRAIN_SCENARIOS = 12
VALIDATION_SCENARIOS = 3
TEST_SCENARIOS = 3

FORECAST_INTERVAL_SECONDS = 3600
EXPECTED_FORECAST_STEPS = 12
EXPECTED_CRS = "EPSG:32737"
EXPECTED_GRID_SPACING_M = 250.0


@dataclass
class HarbourScenario:
    """One complete shallow-water simulation scenario."""

    name: str
    configuration: dict
    times_seconds: np.ndarray
    states: np.ndarray
    bathymetry: np.ndarray
    water_mask: np.ndarray
    easting: np.ndarray
    northing: np.ndarray

    @property
    def height(self) -> int:
        return int(self.water_mask.shape[0])

    @property
    def width(self) -> int:
        return int(self.water_mask.shape[1])

    @property
    def wind_u_ms(self) -> float:
        return float(self.configuration["wind_u_ms"])

    @property
    def wind_v_ms(self) -> float:
        return float(self.configuration["wind_v_ms"])

    @property
    def tide_amplitude_m(self) -> float:
        return float(self.configuration["tide_amplitude_m"])

    @property
    def tide_period_seconds(self) -> float:
        return float(self.configuration["tide_period_seconds"])

    @property
    def tide_phase_radians(self) -> float:
        return float(self.configuration["tide_phase_radians"])


@dataclass
class HarbourTransition:
    """One teacher-forced transition from hour t to hour t+1."""

    inputs: np.ndarray
    target: np.ndarray
    water_mask: np.ndarray
    scenario_name: str
    step_index: int
    time_seconds: float


@dataclass
class HarbourDatasetSplit:
    """Scenario-separated one-hour transition samples."""

    train: list[HarbourTransition]
    validation: list[HarbourTransition]
    test: list[HarbourTransition]
    train_scenarios: list[str]
    validation_scenarios: list[str]
    test_scenarios: list[str]
    grid_metadata: dict


def _parse_configuration(raw: object) -> dict:
    """Parse configuration stored as JSON or Python dictionary text."""

    if isinstance(raw, dict):
        return raw

    value = str(raw).strip()

    try:
        configuration = json.loads(value)
    except json.JSONDecodeError:
        configuration = ast.literal_eval(value)

    if not isinstance(configuration, dict):
        raise ValueError("Scenario configuration must be a dictionary.")

    return configuration


def _validate_configuration(configuration: dict, scenario_name: str) -> None:
    required = (
        "wind_u_ms",
        "wind_v_ms",
        "tide_amplitude_m",
        "tide_period_seconds",
        "tide_phase_radians",
        "tidal_boundary",
    )

    missing = [key for key in required if key not in configuration]
    if missing:
        raise ValueError(
            f"Scenario {scenario_name!r} is missing configuration keys: {missing}"
        )

    if configuration["tidal_boundary"] != "east":
        raise ValueError(
            f"Scenario {scenario_name!r} does not use the expected "
            "eastern tidal boundary."
        )

    if float(configuration["tide_period_seconds"]) <= 0:
        raise ValueError(f"Scenario {scenario_name!r} has an invalid tide period.")


def _classify_scenario(configuration: dict) -> Literal["train", "validation", "test"]:
    """Assign a complete scenario to one partition based on wind direction."""

    wind_u = float(configuration["wind_u_ms"])
    wind_v = float(configuration["wind_v_ms"])
    tolerance = 1e-8

    if abs(wind_u) <= tolerance and abs(wind_v) <= tolerance:
        return "train"

    if wind_u > tolerance and abs(wind_v) <= tolerance:
        return "train"

    if wind_v > tolerance and abs(wind_u) <= tolerance:
        return "train"

    if wind_v < -tolerance and abs(wind_u) <= tolerance:
        return "validation"

    if wind_u < -tolerance and abs(wind_v) <= tolerance:
        return "test"

    raise ValueError(
        "Unexpected wind configuration; refusing to assign scenario "
        f"to a partition: wind_u_ms={wind_u}, wind_v_ms={wind_v}."
    )


def _normalise_coordinate(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)

    minimum = float(np.min(values))
    maximum = float(np.max(values))

    if maximum <= minimum:
        raise ValueError("Spatial coordinate axis has zero extent.")

    return (2.0 * (values - minimum) / (maximum - minimum) - 1.0).astype(np.float32)


def _build_coordinate_channels(
    easting: np.ndarray,
    northing: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    x = _normalise_coordinate(easting)
    y = _normalise_coordinate(northing)

    normalized_easting = np.broadcast_to(
        x[None, :],
        (len(northing), len(easting)),
    ).copy()

    normalized_northing = np.broadcast_to(
        y[:, None],
        (len(northing), len(easting)),
    ).copy()

    return normalized_easting, normalized_northing


def _build_input(
    scenario: HarbourScenario,
    step_index: int,
    normalized_easting: np.ndarray,
    normalized_northing: np.ndarray,
    east_boundary_indicator: np.ndarray,
) -> np.ndarray:
    """Build the 13-channel model input for a given scenario time."""

    current_state = scenario.states[step_index]
    elapsed_seconds = float(scenario.times_seconds[step_index])

    phase = (
        scenario.tide_phase_radians
        + 2.0 * np.pi * elapsed_seconds / scenario.tide_period_seconds
    )

    shape = scenario.water_mask.shape

    wind_u = np.full(shape, scenario.wind_u_ms, dtype=np.float32)
    wind_v = np.full(shape, scenario.wind_v_ms, dtype=np.float32)
    tide_amplitude = np.full(
        shape,
        scenario.tide_amplitude_m,
        dtype=np.float32,
    )
    phase_sin = np.full(shape, np.sin(phase), dtype=np.float32)
    phase_cos = np.full(shape, np.cos(phase), dtype=np.float32)

    channels = np.stack(
        (
            current_state[0],
            current_state[1],
            current_state[2],
            scenario.bathymetry,
            scenario.water_mask.astype(np.float32),
            normalized_easting,
            normalized_northing,
            wind_u,
            wind_v,
            tide_amplitude,
            phase_sin,
            phase_cos,
            east_boundary_indicator,
        ),
        axis=0,
    ).astype(np.float32)

    # Land is excluded from the loss. Replace land NaNs before passing
    # tensors into convolution and FFT operations.
    channels = np.nan_to_num(
        channels,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    return channels


def _build_scenario_transitions(
    scenario: HarbourScenario,
) -> list[HarbourTransition]:
    normalized_easting, normalized_northing = _build_coordinate_channels(
        scenario.easting,
        scenario.northing,
    )

    east_boundary_indicator = np.zeros(
        scenario.water_mask.shape,
        dtype=np.float32,
    )
    east_boundary_indicator[:, -1] = scenario.water_mask[:, -1].astype(np.float32)

    transitions = []

    for step_index in range(len(scenario.times_seconds) - 1):
        inputs = _build_input(
            scenario,
            step_index,
            normalized_easting,
            normalized_northing,
            east_boundary_indicator,
        )

        target = scenario.states[step_index + 1].copy()
        target = np.nan_to_num(
            target,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).astype(np.float32)

        transitions.append(
            HarbourTransition(
                inputs=inputs,
                target=target,
                water_mask=scenario.water_mask.copy(),
                scenario_name=scenario.name,
                step_index=step_index,
                time_seconds=float(scenario.times_seconds[step_index]),
            )
        )

    return transitions


def _load_scenarios(dataset_path: Path) -> tuple[list[HarbourScenario], dict]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Harbour scenario dataset not found: {dataset_path}")

    scenarios: list[HarbourScenario] = []

    with xr.open_dataset(dataset_path) as source:
        missing_variables = [
            name for name in REQUIRED_VARIABLES if name not in source.data_vars
        ]
        if missing_variables:
            raise ValueError(
                f"Dataset is missing required variables: {missing_variables}"
            )

        required_dimensions = {
            "scenario",
            "time_seconds",
            "northing",
            "easting",
        }
        missing_dimensions = required_dimensions - set(source.dims)
        if missing_dimensions:
            raise ValueError(
                f"Dataset is missing dimensions: {sorted(missing_dimensions)}"
            )

        crs = str(source.attrs.get("grid_crs", ""))
        if crs != EXPECTED_CRS:
            raise ValueError(f"Expected {EXPECTED_CRS}; dataset reports {crs!r}.")

        spacing = float(source.attrs.get("grid_spacing_m", np.nan))
        if not np.isclose(spacing, EXPECTED_GRID_SPACING_M):
            raise ValueError(
                f"Expected {EXPECTED_GRID_SPACING_M} m grid spacing; "
                f"dataset reports {spacing}."
            )

        scenario_names = [str(value) for value in source["scenario"].values]
        times = np.asarray(
            source["time_seconds"].values,
            dtype=np.float32,
        )
        easting = np.asarray(
            source["easting"].values,
            dtype=np.float32,
        )
        northing = np.asarray(
            source["northing"].values,
            dtype=np.float32,
        )

        if len(times) != EXPECTED_FORECAST_STEPS + 1:
            raise ValueError(
                "Expected 13 hourly snapshots (initial state plus "
                f"{EXPECTED_FORECAST_STEPS} transitions); found {len(times)}."
            )

        expected_times = np.arange(
            0,
            (EXPECTED_FORECAST_STEPS + 1) * FORECAST_INTERVAL_SECONDS,
            FORECAST_INTERVAL_SECONDS,
            dtype=np.float32,
        )

        if not np.allclose(times, expected_times):
            raise ValueError(
                "Unexpected time coordinate. Expected hourly snapshots "
                "from 0 through 43200 elapsed seconds."
            )

        loaded = source.load()

        for index, scenario_name in enumerate(scenario_names):
            configuration = _parse_configuration(loaded["configuration"].values[index])
            _validate_configuration(configuration, scenario_name)

            state_arrays = [
                np.asarray(
                    loaded[name].isel(scenario=index).values,
                    dtype=np.float32,
                )
                for name in STATE_VARIABLES
            ]

            states = np.stack(state_arrays, axis=1)

            bathymetry = np.asarray(
                loaded["bathymetry_m"].isel(scenario=index).values,
                dtype=np.float32,
            )

            raw_mask = np.asarray(loaded["water_mask"].isel(scenario=index).values)
            water_mask = np.isfinite(raw_mask) & (raw_mask > 0)

            if states.shape != (
                len(times),
                3,
                len(northing),
                len(easting),
            ):
                raise ValueError(
                    f"Unexpected state shape in scenario {scenario_name!r}: "
                    f"{states.shape}"
                )

            if bathymetry.shape != water_mask.shape:
                raise ValueError(
                    f"Bathymetry and mask shapes differ in {scenario_name!r}."
                )

            if not np.isfinite(bathymetry[water_mask]).all():
                raise ValueError(
                    f"Non-finite water-cell bathymetry in {scenario_name!r}."
                )

            if not np.isfinite(states[:, :, water_mask]).all():
                raise ValueError(
                    f"Non-finite hydrodynamic state in water cells for "
                    f"{scenario_name!r}."
                )

            # The model sees zero-valued land cells; the mask determines
            # which cells contribute to the supervised objective.
            states = np.nan_to_num(
                states,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            bathymetry = np.nan_to_num(
                bathymetry,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            scenarios.append(
                HarbourScenario(
                    name=scenario_name,
                    configuration=configuration,
                    times_seconds=times.copy(),
                    states=states,
                    bathymetry=bathymetry,
                    water_mask=water_mask,
                    easting=easting.copy(),
                    northing=northing.copy(),
                )
            )

    if not scenarios:
        raise ValueError("No scenarios were found in the dataset.")

    reference_mask = scenarios[0].water_mask
    reference_bathymetry = scenarios[0].bathymetry

    for scenario in scenarios[1:]:
        if not np.array_equal(scenario.water_mask, reference_mask):
            raise ValueError(
                "Water mask differs between scenarios; shared-grid "
                "assumption is invalid."
            )

        if not np.allclose(
            scenario.bathymetry,
            reference_bathymetry,
            atol=1e-6,
        ):
            raise ValueError(
                "Bathymetry differs between scenarios; shared-grid "
                "assumption is invalid."
            )

    metadata = {
        "crs": EXPECTED_CRS,
        "grid_spacing_m": EXPECTED_GRID_SPACING_M,
        "easting_min_m": float(easting.min()),
        "easting_max_m": float(easting.max()),
        "northing_min_m": float(northing.min()),
        "northing_max_m": float(northing.max()),
        "width": int(len(easting)),
        "height": int(len(northing)),
        "water_cell_count": int(reference_mask.sum()),
        "scenario_count": len(scenarios),
        "time_steps": len(times),
        "forecast_steps": len(times) - 1,
        "forecast_interval_seconds": FORECAST_INTERVAL_SECONDS,
    }

    return scenarios, metadata


def prepare_harbour_dataset(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
) -> HarbourDatasetSplit:
    """Load and split the 18 BE77 scenarios into transition samples."""

    path = Path(dataset_path)
    scenarios, grid_metadata = _load_scenarios(path)

    partitions: dict[str, list[HarbourScenario]] = {
        "train": [],
        "validation": [],
        "test": [],
    }

    for scenario in scenarios:
        partition = _classify_scenario(scenario.configuration)
        partitions[partition].append(scenario)

    expected_counts = {
        "train": TRAIN_SCENARIOS,
        "validation": VALIDATION_SCENARIOS,
        "test": TEST_SCENARIOS,
    }

    for partition, expected in expected_counts.items():
        actual = len(partitions[partition])
        if actual != expected:
            raise ValueError(
                f"Expected {expected} {partition} scenarios, found {actual}. "
                "Check scenario forcing metadata and split rules."
            )

    # Scenario-level partitioning happens before transitions are created.
    transitions = {
        partition: [
            transition
            for scenario in partition_scenarios
            for transition in _build_scenario_transitions(scenario)
        ]
        for partition, partition_scenarios in partitions.items()
    }

    expected_transition_counts = {
        "train": TRAIN_SCENARIOS * EXPECTED_FORECAST_STEPS,
        "validation": VALIDATION_SCENARIOS * EXPECTED_FORECAST_STEPS,
        "test": TEST_SCENARIOS * EXPECTED_FORECAST_STEPS,
    }

    for partition, expected in expected_transition_counts.items():
        actual = len(transitions[partition])
        if actual != expected:
            raise ValueError(
                f"Expected {expected} {partition} transitions, found {actual}."
            )

    grid_metadata["dataset_path"] = str(path)
    grid_metadata["dataset_version"] = "v2"
    grid_metadata["split_method"] = "Scenario-level split by cardinal wind direction"

    return HarbourDatasetSplit(
        train=transitions["train"],
        validation=transitions["validation"],
        test=transitions["test"],
        train_scenarios=[scenario.name for scenario in partitions["train"]],
        validation_scenarios=[scenario.name for scenario in partitions["validation"]],
        test_scenarios=[scenario.name for scenario in partitions["test"]],
        grid_metadata=grid_metadata,
    )
