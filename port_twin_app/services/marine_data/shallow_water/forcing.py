"""Validated environmental forcing for shallow-water simulations."""

import json
from dataclasses import dataclass

import numpy as np


def _array(name: str, values: np.ndarray, ndim: int) -> np.ndarray:
    result = np.array(values, dtype=np.float64, copy=True)

    if result.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}D array.")

    if result.size == 0 or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite, non-empty values.")

    result.setflags(write=False)
    return result


def _time_axis(name: str, values: np.ndarray) -> np.ndarray:
    result = _array(name, values, 1)

    if np.any(np.diff(result) <= 0):
        raise ValueError(f"{name} must be strictly increasing.")

    return result


@dataclass(frozen=True)
class ShallowWaterForcing:
    """Initial conditions and environmental forcing for a simulation.

    Initial conditions are 2D fields on the solver grid.
    Wind fields have dimensions (time, northing, easting).
    East-boundary water levels have dimensions (time, northing).

    Times are elapsed seconds from simulation start. Water levels are
    anomalies relative to the solver's vertical reference. Current fields
    are depth-averaged velocities in m/s.

    Wind interpolation can be linear or previous-sample (piecewise constant).
    East-boundary water levels always use linear interpolation.
    """

    initial_water_level_m: np.ndarray | None = None
    initial_current_u_ms: np.ndarray | None = None
    initial_current_v_ms: np.ndarray | None = None

    wind_time_seconds: np.ndarray | None = None
    wind_u_ms: np.ndarray | None = None
    wind_v_ms: np.ndarray | None = None
    wind_interpolation_method: str = "linear"

    east_boundary_time_seconds: np.ndarray | None = None
    east_boundary_water_level_m: np.ndarray | None = None

    source_metadata_json: str | None = None

    def __post_init__(self):
        if self.wind_interpolation_method not in {"linear", "previous"}:
            raise ValueError(
                "wind_interpolation_method must be 'linear' or 'previous'."
            )

        if self.source_metadata_json is not None:
            try:
                metadata = json.loads(self.source_metadata_json)
            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError(
                    "source_metadata_json must contain valid JSON."
                ) from exc

            if not isinstance(metadata, dict):
                raise ValueError("Source metadata must be a JSON object.")

        for name in (
            "initial_water_level_m",
            "initial_current_u_ms",
            "initial_current_v_ms",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _array(name, value, 2))

        if (self.initial_current_u_ms is None) != (self.initial_current_v_ms is None):
            raise ValueError(
                "Initial eastward and northward currents must be supplied together."
            )

        wind_fields = (
            self.wind_time_seconds,
            self.wind_u_ms,
            self.wind_v_ms,
        )

        if any(value is not None for value in wind_fields):
            if any(value is None for value in wind_fields):
                raise ValueError(
                    "Wind times and both wind components must be supplied together."
                )

            times = _time_axis("wind_time_seconds", self.wind_time_seconds)
            wind_u = _array("wind_u_ms", self.wind_u_ms, 3)
            wind_v = _array("wind_v_ms", self.wind_v_ms, 3)

            if wind_u.shape != wind_v.shape or wind_u.shape[0] != times.size:
                raise ValueError(
                    "Wind fields must have matching shapes and match the time axis."
                )

            object.__setattr__(self, "wind_time_seconds", times)
            object.__setattr__(self, "wind_u_ms", wind_u)
            object.__setattr__(self, "wind_v_ms", wind_v)

        boundary_fields = (
            self.east_boundary_time_seconds,
            self.east_boundary_water_level_m,
        )

        if any(value is not None for value in boundary_fields):
            if any(value is None for value in boundary_fields):
                raise ValueError(
                    "East-boundary times and water levels must be supplied together."
                )

            times = _time_axis(
                "east_boundary_time_seconds",
                self.east_boundary_time_seconds,
            )
            levels = _array(
                "east_boundary_water_level_m",
                self.east_boundary_water_level_m,
                2,
            )

            if levels.shape[0] != times.size:
                raise ValueError(
                    "Boundary water levels must match the boundary time axis."
                )

            object.__setattr__(self, "east_boundary_time_seconds", times)
            object.__setattr__(self, "east_boundary_water_level_m", levels)

    @staticmethod
    def _check_time_coverage(
        name: str,
        times: np.ndarray,
        duration_seconds: float,
    ) -> None:
        if times[0] > 0 or times[-1] < duration_seconds:
            raise ValueError(
                f"{name} must cover the complete simulation interval "
                f"[0, {duration_seconds}] seconds."
            )

    @staticmethod
    def _interpolate(
        query_time: float,
        times: np.ndarray,
        values: np.ndarray,
        method: str = "linear",
    ) -> np.ndarray:
        if query_time < times[0] or query_time > times[-1]:
            raise ValueError(
                "Requested forcing time lies outside the available time range."
            )

        if method not in {"linear", "previous"}:
            raise ValueError("Interpolation method must be 'linear' or 'previous'.")

        if times.size == 1:
            return values[0].copy()

        if method == "previous":
            index = int(np.searchsorted(times, query_time, side="right")) - 1
            return values[index].copy()

        right = int(np.searchsorted(times, query_time, side="right"))

        if right == 0:
            return values[0].copy()

        if right >= times.size:
            return values[-1].copy()

        left = right - 1
        fraction = (query_time - times[left]) / (times[right] - times[left])

        return values[left] * (1.0 - fraction) + values[right] * fraction

    def validate_for_domain(
        self,
        water_mask: np.ndarray,
        duration_seconds: float,
    ) -> None:
        """Validate forcing fields against a computational domain."""

        mask = np.asarray(water_mask, dtype=bool)

        if mask.ndim != 2 or not mask.any():
            raise ValueError("Forcing requires a non-empty 2D water mask.")

        if not np.isfinite(duration_seconds) or duration_seconds <= 0:
            raise ValueError("Simulation duration must be finite and positive.")

        for name in (
            "initial_water_level_m",
            "initial_current_u_ms",
            "initial_current_v_ms",
        ):
            values = getattr(self, name)
            if values is not None and values.shape != mask.shape:
                raise ValueError(f"{name} shape must match the computational domain.")

        if self.wind_u_ms is not None:
            if self.wind_u_ms.shape[1:] != mask.shape:
                raise ValueError(
                    "Wind field dimensions must match the computational domain."
                )

            self._check_time_coverage(
                "Wind forcing",
                self.wind_time_seconds,
                duration_seconds,
            )

        if self.east_boundary_water_level_m is not None:
            if self.east_boundary_water_level_m.shape[1] != mask.shape[0]:
                raise ValueError(
                    "East-boundary water levels must have one value per northing."
                )

            self._check_time_coverage(
                "East-boundary forcing",
                self.east_boundary_time_seconds,
                duration_seconds,
            )

    def wind_at(
        self,
        time_seconds: float,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Return wind fields using the configured temporal interpolation."""

        if self.wind_u_ms is None:
            return None

        return (
            self._interpolate(
                time_seconds,
                self.wind_time_seconds,
                self.wind_u_ms,
                self.wind_interpolation_method,
            ),
            self._interpolate(
                time_seconds,
                self.wind_time_seconds,
                self.wind_v_ms,
                self.wind_interpolation_method,
            ),
        )

    def east_boundary_at(self, time_seconds: float) -> np.ndarray | None:
        """Return linearly interpolated east-boundary water levels."""

        if self.east_boundary_water_level_m is None:
            return None

        return self._interpolate(
            time_seconds,
            self.east_boundary_time_seconds,
            self.east_boundary_water_level_m,
        )
