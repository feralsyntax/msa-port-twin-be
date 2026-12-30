"""Build the common Mombasa marine spatial-domain product."""

import json
from pathlib import Path

import numpy as np
import xarray as xr
from pyproj import Transformer
from scipy.spatial import cKDTree

from port_twin_app.services.marine_data.domains.spatial_model import (
    APPROACHES_AREA,
    COMMON_GRID,
    FUNCTIONAL_ZONES,
    PORT_OPERATIONS_AREA,
    derive_connected_water_mask,
    derive_gebco_masks,
)
from port_twin_app.services.marine_data.preparation.projected_bathymetry import (
    PROJECTED_OUTPUT_DIR,
    SOURCE_FILES,
)

PROJECTED_SOURCE_PATH = PROJECTED_OUTPUT_DIR / "approaches_gebco_2026_utm37s_250m.nc"
CLASSIFICATION_SOURCE_PATH = SOURCE_FILES["approaches"]
OUTPUT_PATH = PROJECTED_OUTPUT_DIR / "mombasa_common_spatial_domain_utm37s_250m.nc"


def _grid_coordinates():
    east, north = np.meshgrid(
        COMMON_GRID.easting_first
        + np.arange(COMMON_GRID.width) * COMMON_GRID.resolution_m,
        COMMON_GRID.northing_first
        + np.arange(COMMON_GRID.height) * COMMON_GRID.resolution_m,
    )
    return east, north


def _computational_extent_mask(dataset, zone):
    """Test cell centres against a provisional geographic rectangle."""
    if zone.extent is None:
        raise ValueError(f"Zone {zone.name!r} has no defined computational extent.")

    east, north = np.meshgrid(
        dataset.easting.values,
        dataset.northing.values,
    )
    transformer = Transformer.from_crs(COMMON_GRID.crs, "EPSG:4326", always_xy=True)
    longitude, latitude = transformer.transform(east, north)
    bounds = zone.extent

    return (
        (longitude >= bounds.west)
        & (longitude <= bounds.east)
        & (latitude >= bounds.south)
        & (latitude <= bounds.north)
    )


def _resample_source_classification(source):
    """Nearest-neighbour transfer of original GEBCO TID/elevation to COMMON_GRID.

    Only source cells with both finite TID and finite elevation participate.
    Targets farther than 1.5 times the largest median source-grid spacing are
    left unclassified.
    """
    required = {"tid", "elevation_m"}
    missing = required - set(source.data_vars)
    if missing:
        raise ValueError(
            f"Original GEBCO source is missing variables: {sorted(missing)}"
        )

    if "longitude" not in source.coords or "latitude" not in source.coords:
        raise ValueError(
            "Original GEBCO source must have latitude/longitude coordinates."
        )

    longitude, latitude = np.meshgrid(
        source.longitude.values,
        source.latitude.values,
    )
    transformer = Transformer.from_crs("EPSG:4326", COMMON_GRID.crs, always_xy=True)
    source_east, source_north = transformer.transform(longitude, latitude)

    source_tid = np.asarray(source.tid.values)
    source_elevation = np.asarray(source.elevation_m.values)

    valid = (
        np.isfinite(source_east)
        & np.isfinite(source_north)
        & np.isfinite(source_tid)
        & np.isfinite(source_elevation)
    )
    if not valid.any():
        raise ValueError("Original GEBCO source has no valid TID/elevation cells.")

    # Estimate source-grid spacing in projected coordinates.
    dx = np.hypot(
        np.diff(source_east, axis=1),
        np.diff(source_north, axis=1),
    )
    dy = np.hypot(
        np.diff(source_east, axis=0),
        np.diff(source_north, axis=0),
    )
    spacing_x = float(np.nanmedian(dx[np.isfinite(dx) & (dx > 0)]))
    spacing_y = float(np.nanmedian(dy[np.isfinite(dy) & (dy > 0)]))
    distance_limit = 1.5 * max(spacing_x, spacing_y)

    source_points = np.column_stack((source_east[valid], source_north[valid]))
    tree = cKDTree(source_points)

    target_east, target_north = _grid_coordinates()
    target_points = np.column_stack((target_east.ravel(), target_north.ravel()))
    distances, indices = tree.query(target_points)

    covered = distances <= distance_limit
    output_tid = np.full(target_points.shape[0], np.nan, dtype=np.float32)
    output_elevation = np.full(target_points.shape[0], np.nan, dtype=np.float32)

    valid_tid = source_tid[valid]
    valid_elevation = source_elevation[valid]
    output_tid[covered] = valid_tid[indices[covered]]
    output_elevation[covered] = valid_elevation[indices[covered]]

    shape = COMMON_GRID.shape
    return (
        output_tid.reshape(shape),
        output_elevation.reshape(shape),
        covered.reshape(shape),
        spacing_x,
        spacing_y,
        distance_limit,
    )


def _validate_projected_grid(dataset):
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

    for variable in (
        "elevation_m",
        "bathymetry_m",
        "tid",
        "source_coverage",
    ):
        if dataset[variable].dims != ("northing", "easting"):
            raise ValueError(f"{variable} must use northing/easting dimensions.")

    if dataset.attrs.get("projected_crs") != COMMON_GRID.crs:
        raise ValueError("Source dataset does not use the common grid CRS.")
    if dataset.attrs.get("grid_resolution_m") != COMMON_GRID.resolution_m:
        raise ValueError("Source dataset does not use the common grid resolution.")

    expected_easting = (
        COMMON_GRID.easting_first
        + np.arange(COMMON_GRID.width) * COMMON_GRID.resolution_m
    )
    expected_northing = (
        COMMON_GRID.northing_first
        + np.arange(COMMON_GRID.height) * COMMON_GRID.resolution_m
    )
    if not np.array_equal(dataset.easting.values, expected_easting):
        raise ValueError("Source easting coordinates do not match the common grid.")
    if not np.array_equal(dataset.northing.values, expected_northing):
        raise ValueError("Source northing coordinates do not match the common grid.")


def build_common_spatial_domain(
    source_dataset=None,
    classification_dataset=None,
):
    """Build masks on the established common computational grid.

    Production builds load original geographic GEBCO classifications
    independently of the projected bathymetry product.

    Supplying only source_dataset is retained for isolated synthetic tests;
    production preparation must use the original classification source.
    """
    if source_dataset is None:
        if not PROJECTED_SOURCE_PATH.is_file():
            raise FileNotFoundError(
                f"Projected approaches bathymetry not found: {PROJECTED_SOURCE_PATH}"
            )
        with xr.open_dataset(PROJECTED_SOURCE_PATH) as source:
            dataset = source.load()
    else:
        dataset = source_dataset.copy(deep=True)

    _validate_projected_grid(dataset)

    if classification_dataset is None:
        if source_dataset is not None:
            # Test/fixture compatibility only. Real preparation loads the
            # original geographic GEBCO source below.
            tid = np.asarray(dataset.tid.values)
            elevation = np.asarray(dataset.elevation_m.values)
            classification_coverage = np.isfinite(tid) & np.isfinite(elevation)
            spacing_x = spacing_y = distance_limit = np.nan
        else:
            if not CLASSIFICATION_SOURCE_PATH.is_file():
                raise FileNotFoundError(
                    "Original GEBCO classification source not found: "
                    f"{CLASSIFICATION_SOURCE_PATH}"
                )
            with xr.open_dataset(CLASSIFICATION_SOURCE_PATH) as source:
                (
                    tid,
                    elevation,
                    classification_coverage,
                    spacing_x,
                    spacing_y,
                    distance_limit,
                ) = _resample_source_classification(source)
    else:
        (
            tid,
            elevation,
            classification_coverage,
            spacing_x,
            spacing_y,
            distance_limit,
        ) = _resample_source_classification(classification_dataset)

    bathymetry_coverage = np.asarray(dataset.source_coverage.values, dtype=bool)
    masks = derive_gebco_masks(
        elevation_m=elevation,
        tid=tid,
        classification_coverage=classification_coverage,
        bathymetry_coverage=bathymetry_coverage,
    )

    connected_water = derive_connected_water_mask(masks.source_supported_water)
    disconnected_water = masks.source_supported_water & ~connected_water

    dims = ("northing", "easting")
    dataset["gebco_source_tid"] = (
        dims,
        tid,
        {
            "long_name": "Nearest original GEBCO source TID",
            "description": (
                "Original geographic-source TID transferred to the common "
                "grid by nearest neighbour; NaN outside classification coverage."
            ),
        },
    )
    dataset["gebco_source_elevation_m"] = (
        dims,
        elevation,
        {
            "long_name": "Nearest original GEBCO source elevation",
            "units": "m",
            "description": (
                "Original geographic-source elevation transferred by nearest "
                "neighbour for preliminary land/water classification."
            ),
        },
    )

    dataset["source_classification_coverage_mask"] = (
        dims,
        masks.source_classification_coverage,
        {
            "long_name": "Original GEBCO classification coverage",
            "description": (
                "Target cells within 1.5 times the largest median projected "
                "source-grid spacing of a valid original TID/elevation cell."
            ),
        },
    )
    dataset["land_mask"] = (
        dims,
        masks.land,
        {
            "long_name": "Preliminary GEBCO land mask",
            "description": "Original GEBCO TID zero within classification coverage.",
        },
    )
    dataset["preliminary_water_mask"] = (
        dims,
        masks.water,
        {
            "long_name": "Preliminary GEBCO water mask",
            "description": (
                "Original non-zero TID with negative elevation within "
                "classification coverage. Not a shoreline or navigability determination."
            ),
        },
    )
    dataset["unclassified_mask"] = (
        dims,
        masks.unclassified,
        {
            "long_name": "Unclassified GEBCO cells",
            "description": (
                "Cells not classified as land or preliminary water, including "
                "missing source classifications and ambiguous elevation/TID combinations."
            ),
        },
    )
    dataset["source_supported_water_mask"] = (
        dims,
        masks.source_supported_water,
        {
            "long_name": "Bathymetry-source-supported preliminary water mask",
            "description": (
                "Preliminary water cells intersected with existing projected "
                "bathymetry source_coverage."
            ),
        },
    )

    dataset["connected_computational_water_mask"] = (
        dims,
        connected_water,
        {
            "long_name": "Largest connected computational water component",
            "description": (
                "Largest four-neighbour-connected component of "
                "source-supported preliminary water. This is the "
                "computational water domain used by the shallow-water "
                "solver; it is not a navigability or fairway mask."
            ),
        },
    )

    dataset["disconnected_source_supported_water_mask"] = (
        dims,
        disconnected_water,
        {
            "long_name": "Disconnected source-supported water cells",
            "description": (
                "Source-supported preliminary water cells excluded from "
                "the largest four-neighbour-connected computational "
                "component."
            ),
        },
    )

    dataset["approaches_extent_mask"] = (
        dims,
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
        dims,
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
            "classification_resampling_method": "nearest_neighbour",
            "classification_resampling": (
                "nearest_neighbour_from_original_gebco_geographic_grid"
            ),
            "classification_source": str(CLASSIFICATION_SOURCE_PATH),
            "classification_median_spacing_x_m": float(spacing_x),
            "classification_median_spacing_y_m": float(spacing_y),
            "classification_distance_limit_m": float(distance_limit),
            "land_water_mask_method": (
                "Original GEBCO TID zero for land; original non-zero TID "
                "and negative elevation for preliminary water."
            ),
            "navigability_assessment": "not_established",
            "fairway_geometry_status": "not_digitised",
            "entrance_channel_boundary_status": "not_defined",
            "kilindini_harbour_boundary_status": "not_defined",
            "zone_extent_method": "geographic_rectangle_tested_at_cell_centres",
            "computational_water_mask_method": (
                "largest_four_neighbour_connected_component"
            ),
            "computational_water_mask_source": ("source_supported_water_mask"),
            "source_supported_water_cell_count": int(
                masks.source_supported_water.sum()
            ),
            "connected_computational_water_cell_count": int(connected_water.sum()),
            "disconnected_source_supported_water_cell_count": int(
                disconnected_water.sum()
            ),
            "functional_zones": json.dumps(
                [
                    {
                        "name": zone.name,
                        "purpose": zone.purpose,
                        "extent_status": zone.extent_status,
                        "source_reference": zone.source_reference,
                        "parent_zone": zone.parent_zone,
                        "connects_zones": list(zone.connects_zones),
                        "geographic_bounds": (
                            {
                                "west": zone.extent.west,
                                "south": zone.extent.south,
                                "east": zone.extent.east,
                                "north": zone.extent.north,
                            }
                            if zone.extent is not None
                            else None
                        ),
                    }
                    for zone in FUNCTIONAL_ZONES
                ],
                sort_keys=True,
            ),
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
