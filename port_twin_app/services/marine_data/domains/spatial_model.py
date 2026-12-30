"""Common computational grid and functional spatial zones for Mombasa.

Functional zones describe the intended spatial organisation of the harbour.
Their rectangular extents are not navigational boundaries or fairway polygons.

The common computational grid uses EPSG:32737 at 250 m spacing. Bathymetric
source resolution and provenance must remain separate from grid resolution.
"""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from port_twin_app.services.marine_data.domains.mombasa_channel import (
    APPROACHES,
    GEOGRAPHIC_CRS,
    PORT_OPERATIONS,
    PROJECTED_CRS,
    GeographicBounds,
)


@dataclass(frozen=True)
class ComputationalGrid:
    """Regular projected grid described by cell-centre coordinates."""

    crs: str
    resolution_m: int
    easting_first: float
    easting_last: float
    easting_count: int
    northing_first: float
    northing_last: float
    northing_count: int
    alignment_origin_m: int = 0

    def __post_init__(self):
        if self.resolution_m <= 0:
            raise ValueError("Grid resolution must be positive.")

        if self.easting_count < 2 or self.northing_count < 2:
            raise ValueError("Grid dimensions must each contain at least two cells.")

        if self.easting_first >= self.easting_last:
            raise ValueError("Easting coordinates must increase.")

        if self.northing_first >= self.northing_last:
            raise ValueError("Northing coordinates must increase.")

        expected_east = (
            self.easting_first + (self.easting_count - 1) * self.resolution_m
        )
        expected_north = (
            self.northing_first + (self.northing_count - 1) * self.resolution_m
        )

        if not isfinite(expected_east) or not isfinite(expected_north):
            raise ValueError("Grid coordinates must be finite.")

        if not np.isclose(expected_east, self.easting_last):
            raise ValueError("Easting extent does not match resolution and count.")

        if not np.isclose(expected_north, self.northing_last):
            raise ValueError("Northing extent does not match resolution and count.")

    @property
    def width(self) -> int:
        return self.easting_count

    @property
    def height(self) -> int:
        return self.northing_count

    @property
    def shape(self) -> tuple[int, int]:
        """Return array shape in (northing, easting) order."""
        return self.height, self.width

    @property
    def cell_edge_bounds(self) -> tuple[float, float, float, float]:
        """Return left, bottom, right, top outer cell edges in metres."""
        half_cell = self.resolution_m / 2
        return (
            self.easting_first - half_cell,
            self.northing_first - half_cell,
            self.easting_last + half_cell,
            self.northing_last + half_cell,
        )


COMMON_GRID = ComputationalGrid(
    crs=PROJECTED_CRS,
    resolution_m=250,
    easting_first=561500.0,
    easting_last=594000.0,
    easting_count=131,
    northing_first=9521250.0,
    northing_last=9570750.0,
    northing_count=199,
)


@dataclass(frozen=True)
class FunctionalZone:
    """Functional area within the Mombasa marine computational domain.

    extent is an existing rectangular computational extent only. It must not
    be interpreted as a polygon or a navigational boundary.
    """

    name: str
    purpose: str
    extent: GeographicBounds | None
    extent_status: str
    source_reference: str | None = None

    def __post_init__(self):
        if self.extent_status not in {
            "computational_extent_only",
            "boundary_not_defined",
        }:
            raise ValueError(f"Unsupported extent status: {self.extent_status}")

        if self.extent_status == "boundary_not_defined" and self.extent is not None:
            raise ValueError(
                "A zone without a defined boundary must not have an extent."
            )

        if self.extent_status == "computational_extent_only" and self.extent is None:
            raise ValueError(
                "A computational extent must provide geographic bounds."
            )


APPROACHES_AREA = FunctionalZone(
    name="approaches",
    purpose="Outer approaches to the Port of Mombasa.",
    extent=APPROACHES.bounds,
    extent_status="computational_extent_only",
    source_reference="BA Chart 616",
)

ENTRANCE_CHANNEL = FunctionalZone(
    name="entrance_channel",
    purpose="Entrance channel corridor connecting the approaches to Kilindini Harbour.",
    extent=None,
    extent_status="boundary_not_defined",
    source_reference="JICA Mombasa Port Master Plan 2015 (historical reference only)",
)

KILINDINI_HARBOUR = FunctionalZone(
    name="kilindini_harbour",
    purpose="Kilindini Harbour basin and associated harbour waters.",
    extent=None,
    extent_status="boundary_not_defined",
    source_reference="BA Chart 666 (reference; boundary not digitised)",
)

PORT_OPERATIONS_AREA = FunctionalZone(
    name="port_operations",
    purpose="Port operations subarea within the harbour.",
    extent=PORT_OPERATIONS.bounds,
    extent_status="computational_extent_only",
    source_reference="BA Chart 666",
)

FUNCTIONAL_ZONES = (
    APPROACHES_AREA,
    ENTRANCE_CHANNEL,
    KILINDINI_HARBOUR,
    PORT_OPERATIONS_AREA,
)

FUNCTIONAL_ZONES_BY_NAME = {
    zone.name: zone for zone in FUNCTIONAL_ZONES
}


def get_functional_zone(name: str) -> FunctionalZone:
    """Return a functional zone by name."""
    try:
        return FUNCTIONAL_ZONES_BY_NAME[name]
    except KeyError:
        raise ValueError(f"Unknown Mombasa functional zone: {name}") from None


def validate_functional_zones() -> None:
    """Validate functional-zone registry without implying boundary completeness."""
    names = [zone.name for zone in FUNCTIONAL_ZONES]

    if len(names) != len(set(names)):
        raise ValueError("Functional-zone names must be unique.")

    required = {
        "approaches",
        "entrance_channel",
        "kilindini_harbour",
        "port_operations",
    }

    if set(names) != required:
        raise ValueError("Functional-zone registry does not match required zones.")


@dataclass(frozen=True)
class GebcoMasks:
    """Distinct preliminary masks derived from GEBCO elevation and TID."""

    land: np.ndarray
    water: np.ndarray
    unclassified: np.ndarray
    source_supported_water: np.ndarray


def derive_gebco_masks(
    elevation_m: np.ndarray,
    tid: np.ndarray,
    source_coverage: np.ndarray,
) -> GebcoMasks:
    """Derive preliminary land/water and source-support masks.

    Water is provisionally identified by non-land TID and negative elevation.
    This is not a shoreline, navigability, or fairway determination.

    source_coverage is retained as a separate constraint. TID values are
    provenance classifications, not confidence scores.
    """
    elevation = np.asarray(elevation_m)
    tid_values = np.asarray(tid)
    coverage = np.asarray(source_coverage, dtype=bool)

    if elevation.shape != tid_values.shape or elevation.shape != coverage.shape:
        raise ValueError(
            "Elevation, TID, and source coverage arrays must have equal shapes."
        )

    finite_elevation = np.isfinite(elevation)
    finite_tid = np.isfinite(tid_values)

    land = finite_tid & (tid_values == 0)

    water = (
        finite_elevation
        & finite_tid
        & (tid_values != 0)
        & (elevation < 0)
    )

    unclassified = ~(land | water)
    source_supported_water = water & coverage

    return GebcoMasks(
        land=land,
        water=water,
        unclassified=unclassified,
        source_supported_water=source_supported_water,
    )


validate_functional_zones()
