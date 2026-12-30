"""Common computational grid and functional spatial zones for Mombasa.

Functional zones describe the intended spatial organisation of the harbour.
Their rectangular extents are not navigational boundaries or fairway polygons.

The common computational grid uses EPSG:32737 at 250 m spacing. Bathymetric
source resolution and provenance must remain separate from grid resolution.
"""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.ndimage import label

from port_twin_app.services.marine_data.domains.mombasa_channel import (
    APPROACHES,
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
    def width(self):
        return self.easting_count

    @property
    def height(self):
        return self.northing_count

    @property
    def shape(self):
        return self.height, self.width

    @property
    def cell_edge_bounds(self):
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
    """Functional area; an extent is not necessarily a navigational boundary."""

    name: str
    purpose: str
    extent: GeographicBounds | None
    extent_status: str
    source_reference: str | None = None
    parent_zone: str | None = None
    connects_zones: tuple[str, ...] = ()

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
            raise ValueError("A computational extent must provide geographic bounds.")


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
    connects_zones=("approaches", "kilindini_harbour"),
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
    parent_zone="kilindini_harbour",
)

FUNCTIONAL_ZONES = (
    APPROACHES_AREA,
    ENTRANCE_CHANNEL,
    KILINDINI_HARBOUR,
    PORT_OPERATIONS_AREA,
)
FUNCTIONAL_ZONES_BY_NAME = {zone.name: zone for zone in FUNCTIONAL_ZONES}


def get_functional_zone(name):
    try:
        return FUNCTIONAL_ZONES_BY_NAME[name]
    except KeyError:
        raise ValueError(f"Unknown Mombasa functional zone: {name}") from None


def validate_functional_zones():
    names = [zone.name for zone in FUNCTIONAL_ZONES]
    required = {
        "approaches",
        "entrance_channel",
        "kilindini_harbour",
        "port_operations",
    }
    if len(names) != len(set(names)) or set(names) != required:
        raise ValueError("Functional-zone registry does not match required zones.")

    by_name = {zone.name: zone for zone in FUNCTIONAL_ZONES}

    for zone in FUNCTIONAL_ZONES:
        if zone.parent_zone is not None:
            if zone.parent_zone not in by_name:
                raise ValueError(
                    f"Unknown parent zone {zone.parent_zone!r} for {zone.name!r}."
                )

        for connected_zone in zone.connects_zones:
            if connected_zone not in by_name:
                raise ValueError(
                    f"Unknown connected zone {connected_zone!r} for {zone.name!r}."
                )
            if connected_zone == zone.name:
                raise ValueError(f"Zone {zone.name!r} cannot connect to itself.")


@dataclass(frozen=True)
class GebcoMasks:
    land: np.ndarray
    water: np.ndarray
    unclassified: np.ndarray
    source_classification_coverage: np.ndarray
    source_supported_water: np.ndarray


def derive_gebco_masks(
    elevation_m,
    tid,
    classification_coverage,
    bathymetry_coverage=None,
):
    """Derive preliminary GEBCO land/water and independent support masks."""
    elevation = np.asarray(elevation_m)
    tid_values = np.asarray(tid)
    supplied_coverage = np.asarray(classification_coverage, dtype=bool)

    if bathymetry_coverage is None:
        # Backward compatibility: the original third argument represented
        # bathymetry source coverage, not classification coverage.
        finite = np.isfinite(elevation) & np.isfinite(tid_values)
        classification = finite
        bathymetry = supplied_coverage
    else:
        classification = supplied_coverage
        bathymetry = np.asarray(bathymetry_coverage, dtype=bool)

    shapes = {
        elevation.shape,
        tid_values.shape,
        classification.shape,
        bathymetry.shape,
    }
    if len(shapes) != 1:
        raise ValueError("GEBCO arrays and coverage masks must have equal shapes.")

    finite = np.isfinite(elevation) & np.isfinite(tid_values)

    land = classification & finite & (tid_values == 0)
    water = classification & finite & (tid_values != 0) & (elevation < 0)
    unclassified = ~(land | water)

    return GebcoMasks(
        land=land,
        water=water,
        unclassified=unclassified,
        source_classification_coverage=classification,
        source_supported_water=water & bathymetry,
    )


validate_functional_zones()


def derive_connected_water_mask(source_supported_water):
    """Retain the largest four-neighbour-connected supported-water component.

    This is a computational connectivity rule, not a navigability test.
    """
    water = np.asarray(source_supported_water, dtype=bool)

    if water.ndim != 2:
        raise ValueError("Supported-water mask must be a two-dimensional array.")

    if not water.any():
        raise ValueError("Supported-water mask contains no water cells.")

    components, component_count = label(
        water,
        structure=np.array(
            [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
            dtype=np.uint8,
        ),
    )

    if component_count == 0:
        raise ValueError("No connected water component was found.")

    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    largest_component = int(np.argmax(sizes))

    return components == largest_component
