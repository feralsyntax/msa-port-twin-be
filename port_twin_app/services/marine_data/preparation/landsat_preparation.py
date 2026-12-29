import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds, transform_geom
from rasterio.windows import transform as window_transform

from port_twin_app.services.marine_data.domains.mombasa_channel import (
    GEOGRAPHIC_CRS,
    PROJECTED_CRS,
    ZONES,
)
from port_twin_app.services.marine_data.preparation.landsat_quality import (
    REFLECTANCE_BANDS,
    REQUIRED_FILES,
    _read_zone_arrays,
    _validate_scene_datasets,
    _zone_geometry,
    build_observation_masks,
    discover_scenes,
)

TARGET_RESOLUTION_M = 30.0
REFLECTANCE_NODATA = -9999.0
MASK_NODATA = 255

MASK_BANDS = ("valid_observation", "clear_observation")


def _reflectance_scaling(metadata, band_name):
    """Read and validate the Collection 2 surface-reflectance scale factors."""
    band_number = band_name.removeprefix("SR_B")

    multiplier_key = f"REFLECTANCE_MULT_BAND_{band_number}"
    offset_key = f"REFLECTANCE_ADD_BAND_{band_number}"

    try:
        multiplier = float(metadata[multiplier_key])
        offset = float(metadata[offset_key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Missing or invalid reflectance scaling metadata for {band_name}"
        ) from exc

    if not math.isfinite(multiplier) or not math.isfinite(offset):
        raise ValueError(f"Non-finite reflectance scaling metadata for {band_name}")

    if multiplier <= 0:
        raise ValueError(f"Reflectance multiplier must be positive for {band_name}")

    return multiplier, offset


def _target_grid(zone):
    """Create a 30 m EPSG:32737 grid covering the projected zone extent."""
    west, south, east, north = transform_bounds(
        GEOGRAPHIC_CRS,
        PROJECTED_CRS,
        zone.bounds.west,
        zone.bounds.south,
        zone.bounds.east,
        zone.bounds.north,
        densify_pts=21,
    )

    width = math.ceil((east - west) / TARGET_RESOLUTION_M)
    height = math.ceil((north - south) / TARGET_RESOLUTION_M)

    transform = from_origin(
        west,
        north,
        TARGET_RESOLUTION_M,
        TARGET_RESOLUTION_M,
    )

    return transform, width, height


def _projected_zone_mask(zone, transform, width, height):
    geometry = transform_geom(
        GEOGRAPHIC_CRS,
        PROJECTED_CRS,
        _zone_geometry(zone),
    )

    return geometry_mask(
        [geometry],
        out_shape=(height, width),
        transform=transform,
        invert=True,
    )


def _open_scene_datasets(scene):
    missing = [name for name, path in scene["bands"].items() if path is None]

    if missing:
        raise ValueError(
            f"{scene['product_id']}: missing required files: {', '.join(missing)}"
        )

    reference = rasterio.open(scene["bands"]["SR_B2"])
    opened = {"SR_B2": reference}

    try:
        for name in REQUIRED_FILES:
            if name == "SR_B2":
                continue

            opened[name] = rasterio.open(scene["bands"][name])

        _validate_scene_datasets(opened)

        return opened

    except Exception:
        for dataset in opened.values():
            dataset.close()
        raise


def _prepare_zone(scene, zone, output_dir):
    datasets = _open_scene_datasets(scene)

    try:
        result = _read_zone_arrays(datasets, zone, return_window=True)

        if result is None:
            raise ValueError(
                f"{scene['product_id']} has no raster overlap with {zone.name}"
            )

        arrays, inside_zone, source_window = result

        valid, clear = build_observation_masks(arrays, inside_zone)

        source_reference = datasets["SR_B2"]

        source_transform = window_transform(
            source_window,
            source_reference.transform,
        )

        target_transform, width, height = _target_grid(zone)
        target_inside_zone = _projected_zone_mask(
            zone,
            target_transform,
            width,
            height,
        )

        if not target_inside_zone.any():
            raise ValueError(
                f"Projected target grid contains no pixels for {zone.name}"
            )

        target_valid = np.full((height, width), MASK_NODATA, dtype=np.uint8)
        target_clear = np.full((height, width), MASK_NODATA, dtype=np.uint8)

        # Categorical masks must use nearest-neighbour resampling.
        reproject(
            source=valid.astype(np.uint8),
            destination=target_valid,
            src_transform=source_transform,
            src_crs=source_reference.crs,
            dst_transform=target_transform,
            dst_crs=PROJECTED_CRS,
            resampling=Resampling.nearest,
            src_nodata=None,
            dst_nodata=MASK_NODATA,
        )

        reproject(
            source=clear.astype(np.uint8),
            destination=target_clear,
            src_transform=source_transform,
            src_crs=source_reference.crs,
            dst_transform=target_transform,
            dst_crs=PROJECTED_CRS,
            resampling=Resampling.nearest,
            src_nodata=None,
            dst_nodata=MASK_NODATA,
        )

        target_valid[~target_inside_zone] = MASK_NODATA
        target_clear[~target_inside_zone] = MASK_NODATA

        # Clear observations cannot exist without valid observations.
        invalid_clear = (target_clear == 1) & (target_valid != 1)
        target_clear[invalid_clear] = 0

        target_valid_bool = target_valid == 1

        # Reproject scaled reflectance separately from the categorical masks.
        reflectance = np.full(
            (len(REFLECTANCE_BANDS), height, width),
            REFLECTANCE_NODATA,
            dtype=np.float32,
        )

        for index, band_name in enumerate(REFLECTANCE_BANDS):
            multiplier, offset = _reflectance_scaling(
                scene["metadata"],
                band_name,
            )

            source = arrays[band_name].astype(np.float32).filled(REFLECTANCE_NODATA)

            source_valid = valid & np.isfinite(source)

            scaled = np.full(
                source.shape,
                REFLECTANCE_NODATA,
                dtype=np.float32,
            )

            scaled[source_valid] = source[source_valid] * multiplier + offset

            reproject(
                source=scaled,
                destination=reflectance[index],
                src_transform=source_transform,
                src_crs=source_reference.crs,
                src_nodata=REFLECTANCE_NODATA,
                dst_transform=target_transform,
                dst_crs=PROJECTED_CRS,
                dst_nodata=REFLECTANCE_NODATA,
                resampling=Resampling.bilinear,
            )

        # Never retain reflectance outside the projected zone or where
        # the projected valid-observation mask has no support.
        reflectance[:, ~target_valid] = REFLECTANCE_NODATA
        reflectance[:, ~target_valid_bool] = REFLECTANCE_NODATA
        reflectance[:, ~target_inside_zone] = REFLECTANCE_NODATA

        scene_dir = output_dir / scene["product_id"] / zone.name
        scene_dir.mkdir(parents=True, exist_ok=True)

        reflectance_path = scene_dir / "surface_reflectance.tif"
        masks_path = scene_dir / "observation_masks.tif"

        reflectance_profile = {
            "driver": "GTiff",
            "width": width,
            "height": height,
            "count": len(REFLECTANCE_BANDS),
            "dtype": "float32",
            "crs": PROJECTED_CRS,
            "transform": target_transform,
            "nodata": REFLECTANCE_NODATA,
            "compress": "deflate",
            "predictor": 3,
            "tiled": True,
        }

        with rasterio.open(
            reflectance_path,
            "w",
            **reflectance_profile,
        ) as destination:
            destination.write(reflectance)

            for index, band_name in enumerate(REFLECTANCE_BANDS, start=1):
                destination.set_band_description(index, band_name)

            destination.update_tags(
                product_id=scene["product_id"],
                zone=zone.name,
                reflectance_units="unitless surface reflectance",
                source_level="Landsat Collection 2 Level-2",
                resampling="bilinear",
            )

        mask_profile = {
            "driver": "GTiff",
            "width": width,
            "height": height,
            "count": 2,
            "dtype": "uint8",
            "crs": PROJECTED_CRS,
            "transform": target_transform,
            "nodata": MASK_NODATA,
            "compress": "deflate",
            "tiled": True,
        }

        with rasterio.open(
            masks_path,
            "w",
            **mask_profile,
        ) as destination:
            destination.write(target_valid.astype(np.uint8), 1)
            destination.write(target_clear.astype(np.uint8), 2)

            destination.set_band_description(1, MASK_BANDS[0])
            destination.set_band_description(2, MASK_BANDS[1])

            destination.update_tags(
                product_id=scene["product_id"],
                zone=zone.name,
                mask_values="0=excluded, 1=included, 255=no source observation or outside zone",
                clear_mask_definition=(
                    "Valid observations excluding fill, cloud, cirrus, "
                    "dilated cloud, cloud shadow, snow, reflectance "
                    "saturation and terrain occlusion."
                ),
            )

        return {
            "product_id": scene["product_id"],
            "zone": zone.name,
            "status": "prepared",
            "width": width,
            "height": height,
            "crs": PROJECTED_CRS,
            "resolution_m": TARGET_RESOLUTION_M,
            "valid_pixels": int(target_valid.sum()),
            "clear_pixels": int(target_clear.sum()),
            "reflectance_file": str(reflectance_path),
            "masks_file": str(masks_path),
            "source_mtl": str(scene["mtl_path"]),
        }

    finally:
        for dataset in datasets.values():
            dataset.close()


def prepare_landsat_collection(source_dir, output_dir, limit=None):
    """
    Prepare Landsat surface reflectance and observation masks for each zone.

    Returns a list of per-scene, per-zone preparation records.
    """
    source_dir = Path(source_dir).expanduser()
    output_dir = Path(output_dir).expanduser()

    scenes = discover_scenes(source_dir)

    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be a positive integer")
        scenes = scenes[:limit]

    if not scenes:
        raise ValueError(f"No Landsat scenes discovered in {source_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    records = []

    for scene in scenes:
        for zone in ZONES:
            records.append(_prepare_zone(scene, zone, output_dir))

    provenance = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_directory": str(source_dir.resolve()),
        "output_directory": str(output_dir.resolve()),
        "scene_count": len(scenes),
        "prepared_zone_count": len(records),
        "target_crs": PROJECTED_CRS,
        "target_resolution_m": TARGET_RESOLUTION_M,
        "reflectance_bands": list(REFLECTANCE_BANDS),
        "reflectance_scaling": (
            "Per-band REFLECTANCE_MULT_BAND_* and "
            "REFLECTANCE_ADD_BAND_* values from each scene MTL."
        ),
        "reflectance_resampling": "bilinear",
        "mask_resampling": "nearest",
        "mask_bands": list(MASK_BANDS),
        "limitations": [
            "Outputs are surface-reflectance observations, not bathymetry.",
            "Zone extents are rectangular model extents, not navigational boundaries.",
            "No validated water-only mask is applied.",
            "QA_PIXEL water flags are not treated as a validated water classification.",
            "The projected 30 m grid is not a claim of 30 m bathymetric accuracy.",
        ],
        "records": records,
    }

    provenance_path = output_dir / "preparation_provenance.json"
    temporary_path = provenance_path.with_suffix(".json.tmp")

    temporary_path.write_text(
        json.dumps(provenance, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(provenance_path)

    return records
