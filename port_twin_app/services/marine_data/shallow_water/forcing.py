"""Validated environmental forcing for shallow-water simulations."""

from dataclasses import dataclass

import numpy as np


def _validate_time_axis(name: str, values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)

    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array.")

    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values.")

    if values.size > 1 and np.any(np.diff(values) <= 0):
        raise ValueError(f"{name} must be strictly increasing.")

    return values


def _validate_field(name: str, values: np.ndarray, ndim: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)

    if values.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}D array.")

    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values.")

    return values


@dataclass(frozen=True)
class ShallowWaterForcing:
    """Environmental initial conditions and time-dependent model forcing.

    Initial conditions are spatial 2D fields. Wind fields have dimensions
    (time, northing, easting). East-boundary water levels have dimensions
    (time, northing).

    All times are elapsed seconds from the beginning of the simulation.
    Wind components are 10-metre eastward and northward wind speeds in m/s.
    Water levels are anomalies in metres relative to the solver's vertical
    reference.
    """

    initial_water_level_m: np.ndarray | None = None
    initial_current_u_ms: np.ndarray | None = None
    initial_current_v_ms: np.ndarray | None = None

    wind_time_seconds: np.ndarray | None = None
    wind_u_ms: np.ndarray | None = None
    wind_v_ms: np.ndarray | None = None

    east_boundary_time_seconds: np.ndarray | None = None
    east_boundary_water_level_m: np.ndarray | None = None

    def __post_init__(self):
        initial_fields = (
            ("initial_water_level_m", self.initial_water_level_m),
            ("initial_current_u_ms", self.initial_current_u_ms),
            ("initial_current_v_ms", self.initial_current_v_ms),
        )

        for name, values in initial_fields:
            if values is not None:
                _validate_field(name, values, 2)

        if (self.initial_current_u_ms is None) != (
            self.initial_current_v_ms is None
        ):
            raise ValueError(
                "Initial eastward and northward currents must be supplied together."
            )

        wind_values = (
            self.wind_time_seconds,
            self.wind_u_ms,
            self.wind_v_ms,
        )

        if any(value is not None for value in wind_values):
            if any(value is None for value in wind_values):
                raise ValueError(
                    "Wind times and both wind components must be supplied together."
                )

            times = _validate_time_axis(
                "wind_time_seconds",
                self.wind_time_seconds,
            )
            wind_u = _validate_field("wind_u_ms", self.wind_u_ms, 3)
            wind_v = _validate_field("wind_v_ms", self.wind_v_ms, 3)

            if wind_u.shape != wind_v.shape:
                raise ValueError("Wind component arrays must have matching shapes.")

            if wind_u.shape[0] != times.size:
                raise ValueError(
                    "Wind time axis must match the first wind-field dimension."
                )

        boundary_values = (
            self.east_boundary_time_seconds,
            self.east_boundary_water_level_m,
        )

        if any(value is not None for value in boundary_values):
            if any(value is None for value in boundary_values):
                raise ValueError(
                    "East-boundary times and water levels must be supplied together."
                )

            times = _validate_time_axis(
                "east_boundary_time_seconds",
                self.east_boundary_time_seconds,
            )
            levels = _validate_field(
                "east_boundary_water_level_m",
                self.east_boundary_water_level_m,
                2,
            )

            if levels.shape[0] != times.size:
                raise ValueError(
                    "Boundary time axis must match the first water-level dimension."
                )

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
    def _interpolate_fields(
        query_time: float,
        times: np.ndarray,
        values: np.ndarray,
    ) -> np.ndarray:
        if query_time < times[0] or query_time > times[-1]:
            raise ValueError(
                "Requested forcing time lies outside the available time range."
            )

        if times.size == 1:
            return values[0].copy()

        right = int(np.searchsorted(times, query_time, side="right"))

        if right == 0:
            return values[0].copy()

        if right >= times.size:
            return values[-1].copy()

        left = right - 1
        fraction = (query_time - times[left]) / (times[right] - times[left])

        return (
            values[left] * (1.0 - fraction)
            + values[right] * fraction
        )

    def validate_for_domain(
        self,
        water_mask: np.ndarray,
        duration_seconds: float,
    ) -> None:
        """Validate field dimensions, wet-cell coverage and time coverage."""

        mask = np.asarray(water_mask, dtype=bool)

        if mask.ndim != 2 or not mask.any():
            raise ValueError("Forcing requires a non-empty 2D water mask.")

        shape = mask.shape

        for name in (
            "initial_water_level_m",
            "initial_current_u_ms",
            "initial_current_v_ms",
        ):
            values = getattr(self, name)

            if values is not None:
                if values.shape != shape:
                    raise ValueError(
                        f"{name} shape must match the computational domain."
                    )

                if not np.isfinite(values[mask]).all():
                    raise ValueError(f"{name} must be finite in all water cells.")

        if self.wind_u_ms is not None:
            if self.wind_u_ms.shape[1:] != shape:
                raise ValueError(
                    "Wind field dimensions must match the computational domain."
                )

            self._check_time_coverage(
                "Wind forcing",
                self.wind_time_seconds,
                duration_seconds,
            )

        if self.east_boundary_water_level_m is not None:
            if self.east_boundary_water_level_m.shape[1] != shape[0]:
                raise ValueError(
                    "East-boundary water levels must have one value per northing."
                )

            self._check_time_coverage(
                "East-boundary forcing",
                self.east_boundary_time_seconds,
                duration_seconds,
            )

    def wind_at(self, time_seconds: float) -> tuple[np.ndarray, np.ndarray] | None:
        """Return interpolated wind components at a simulation time."""

        if self.wind_u_ms is None:
            return None

        return (
            self._interpolate_fields(
                time_seconds,
                self.wind_time_seconds,
                self.wind_u_ms,
            ),
            self._interpolate_fields(
                time_seconds,
                self.wind_time_seconds,
                self.wind_v_ms,
            ),
        )

    def east_boundary_at(self, time_seconds: float) -> np.ndarray | None:
        """Return the east-boundary water level at a simulation time."""

        if self.east_boundary_water_level_m is None:
            return None

        return self._interpolate_fields(
            time_seconds,
            self.east_boundary_time_seconds,
            self.east_boundary_water_level_m,
        )
