"""Build the common Mombasa marine spatial-domain product."""

from pathlib import Path

import numpy as np
import xarray as xr
from pyproj import Transformer

from port_twin_app.services.marine_data.domains.spatial_model import (
    APPROACHES_AREA,
    COMMON_GRID,
    PORT_OPERATIONS_AREA,
    derive_gebco_masks,
)
from port_twin_app.services.marine_data.preparation.projected_bathymetry import (
    PROJECTED_OUTPUT_DIR,
)

SOURCE_PATH = PROJECTED_OUTPUT_DIR / "approaches_gebco_2026_utm37s_250m.nc"

OUTPUT_PATH = PROJECTED_OUTPUT_DIR / "mombasa_common_spatial_domain_utm37s_250m.nc"


def _computational_extent_mask(dataset, zone):
    """Classify grid-cell centres inside a rectangular computational extent."""
    if zone.extent is None:
        raise ValueError(f"Zone {zone.name!r} has no defined computational extent.")

    east, north = np.meshgrid(
        dataset.easting.values,
        dataset.northing.values,
    )

    transformer = Transformer.from_crs(
        COMMON_GRID.crs,
        "EPSG:4326",
        always_xy=True,
    )

    longitude, latitude = transformer.transform(east, north)
    bounds = zone.extent

    return (
        (longitude >= bounds.west)
        & (longitude <= bounds.east)
        & (latitude >= bounds.south)
        & (latitude <= bounds.north)
    )


def build_common_spatial_domain(source_dataset=None):
    """Build masks on the established common computational grid."""
    if source_dataset is None:
        if not SOURCE_PATH.is_file():
            raise FileNotFoundError(
                f"Projected approaches bathymetry not found: {SOURCE_PATH}"
            )

        with xr.open_dataset(SOURCE_PATH) as source:
            dataset = source.load()
    else:
        dataset = source_dataset.copy(deep=True)

    required = {
        "elevation_m",
        "bathymetry_m",
        "tid",
        "source_coverage",
    }
    missing = required - set(dataset.data_vars)

    if missing:
        raise ValueError(
            f"Projected bathymetry is missing variables: {sorted(missing)}"
        )

    if dataset.elevation_m.dims != ("northing", "easting"):
        raise ValueError("Elevation must use northing/easting dimensions.")

    if dataset.tid.dims != ("northing", "easting"):
        raise ValueError("TID must use northing/easting dimensions.")

    if dataset.source_coverage.dims != ("northing", "easting"):
        raise ValueError("Source coverage must use northing/easting dimensions.")

    if dataset.attrs.get("projected_crs") != COMMON_GRID.crs:
        raise ValueError("Source dataset does not use the common grid CRS.")

    if dataset.attrs.get("grid_resolution_m") != COMMON_GRID.resolution_m:
        raise ValueError("Source dataset does not use the common grid resolution.")

    expected_easting = (
        COMMON_GRID.easting_first
        + np.arange(COMMON_GRID.easting_count) * COMMON_GRID.resolution_m
    )
    expected_northing = (
        COMMON_GRID.northing_first
        + np.arange(COMMON_GRID.northing_count) * COMMON_GRID.resolution_m
    )

    if not np.array_equal(dataset.easting.values, expected_easting):
        raise ValueError("Source easting coordinates do not match the common grid.")

    if not np.array_equal(dataset.northing.values, expected_northing):
        raise ValueError("Source northing coordinates do not match the common grid.")

    masks = derive_gebco_masks(
        elevation_m=dataset.elevation_m.values,
        tid=dataset.tid.values,
        source_coverage=dataset.source_coverage.values,
    )

    dataset["land_mask"] = (
        ("northing", "easting"),
        masks.land,
        {
            "long_name": "Preliminary GEBCO land mask",
            "description": "Cells classified as land by GEBCO TID zero.",
        },
    )

    dataset["preliminary_water_mask"] = (
        ("northing", "easting"),
        masks.water,
        {
            "long_name": "Preliminary GEBCO water mask",
            "description": (
                "Non-land TID cells with negative elevation. "
                "Not a shoreline or navigability determination."
            ),
        },
    )

    dataset["unclassified_mask"] = (
        ("northing", "easting"),
        masks.unclassified,
        {
            "long_name": "Unclassified GEBCO cells",
            "description": (
                "Cells not classified as land or preliminary water, "
                "including missing data and ambiguous elevation/TID combinations."
            ),
        },
    )

    dataset["source_supported_water_mask"] = (
        ("northing", "easting"),
        masks.source_supported_water,
        {
            "long_name": "Source-supported preliminary water mask",
            "description": (
                "Preliminary water cells with existing projected "
                "bathymetry source coverage."
            ),
        },
    )

    dataset["approaches_extent_mask"] = (
        ("northing", "easting"),
        _computational_extent_mask(dataset, APPROACHES_AREA),
        {
            "long_name": "Approaches computational extent mask",
            "description": (
                "Grid-cell centres within the provisional approaches "
                "geographic rectangle; not a navigational boundary."
            ),
        },
    )

    dataset["port_operations_extent_mask"] = (
        ("northing", "easting"),
        _computational_extent_mask(dataset, PORT_OPERATIONS_AREA),
        {
            "long_name": "Port operations computational extent mask",
            "description": (
                "Grid-cell centres within the provisional port operations "
                "geographic rectangle; not a navigational boundary."
            ),
        },
    )

    dataset.attrs.update(
        {
            "spatial_domain_name": "mombasa_common_spatial_domain",
            "projected_crs": COMMON_GRID.crs,
            "grid_resolution_m": COMMON_GRID.resolution_m,
            "grid_width": COMMON_GRID.width,
            "grid_height": COMMON_GRID.height,
            "grid_alignment_origin_m": COMMON_GRID.alignment_origin_m,
            "grid_cell_edge_bounds_m": str(COMMON_GRID.cell_edge_bounds),
            "land_water_mask_method": (
                "GEBCO TID zero for land; non-zero TID and negative elevation "
                "for preliminary water."
            ),
            "navigability_assessment": "not_established",
            "fairway_geometry_status": "not_digitised",
            "entrance_channel_boundary_status": "not_defined",
            "kilindini_harbour_boundary_status": "not_defined",
            "zone_extent_method": "geographic_rectangle_tested_at_cell_centres",
        }
    )

    return dataset


def prepare_common_spatial_domain(output_path=None):
    """Build and save the common spatial-domain NetCDF product."""
    output_path = Path(output_path or OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = build_common_spatial_domain()
    dataset.to_netcdf(output_path, engine="scipy")

    return {
        "dataset": dataset,
        "output_path": output_path,
    }
