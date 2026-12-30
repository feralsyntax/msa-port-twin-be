import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import WindowError
from rasterio.features import geometry_mask, geometry_window
from rasterio.warp import transform_geom
from rasterio.windows import transform as window_transform

from port_twin_app.services.marine_data.domains.mombasa_channel import (
    GEOGRAPHIC_CRS,
    ZONES,
)

REFLECTANCE_BANDS = ("SR_B2", "SR_B3", "SR_B4", "SR_B5")
REQUIRED_FILES = (*REFLECTANCE_BANDS, "QA_PIXEL", "QA_RADSAT")

QA_PIXEL_FLAGS = {
    "dilated_cloud": 1 << 1,
    "cirrus": 1 << 2,
    "cloud": 1 << 3,
    "cloud_shadow": 1 << 4,
    "snow": 1 << 5,
    "water": 1 << 7,
}

# QA_RADSAT bits 1–4 represent saturation in SR_B2–SR_B5.
REFLECTANCE_SATURATION_MASK = sum(1 << bit for bit in (1, 2, 3, 4))
TERRAIN_OCCLUSION_MASK = 1 << 11

ATMOSPHERIC_FLAGS_MASK = sum(1 << bit for bit in (1, 2, 3, 4, 5))

MTL_VALUE_PATTERN = re.compile(r'^\s*([A-Z0-9_]+)\s*=\s*"?([^"]*?)"?\s*$')


def parse_mtl(path):
    """Read MTL metadata while preserving the first occurrence of each key."""
    metadata = {}

    with path.open(encoding="utf-8", errors="replace") as source:
        for line in source:
            match = MTL_VALUE_PATTERN.match(line)

            if match:
                key = match.group(1)
                value = match.group(2).strip()

                # Preserve PRODUCT_CONTENTS values instead of allowing
                # nested Level-1 metadata to overwrite Level-2 values.
                metadata.setdefault(key, value)

    return metadata


def discover_scenes(source_dir):
    """
    Discover Level-2 scenes by LANDSAT_PRODUCT_ID.

    Files may be stored in individual scene folders or together in a flat
    directory. Matching by product ID supports both layouts.
    """
    source_dir = Path(source_dir).expanduser()

    if not source_dir.is_dir():
        raise ValueError(f"Landsat source directory does not exist: {source_dir}")

    files = [path for path in source_dir.rglob("*") if path.is_file()]
    metadata_files = [
        path
        for path in files
        if "MTL" in path.stem.upper() and path.suffix.lower() == ".txt"
    ]

    grouped = defaultdict(list)

    for mtl_path in metadata_files:
        metadata = parse_mtl(mtl_path)
        product_id = metadata.get("LANDSAT_PRODUCT_ID")

        if product_id:
            grouped[product_id].append((mtl_path, metadata))

    scenes = []

    for product_id, entries in sorted(grouped.items()):
        # Assess each product once, even if duplicate MTL files exist.
        mtl_path, metadata = sorted(entries, key=lambda item: str(item[0]))[0]

        product_files = [path for path in files if product_id in path.name]

        bands = {}

        for required_file in REQUIRED_FILES:
            suffix = f"_{required_file}.TIF"
            matches = sorted(
                path for path in product_files if path.name.upper().endswith(suffix)
            )
            bands[required_file] = matches[0] if matches else None

        scenes.append(
            {
                "product_id": product_id,
                "mtl_path": mtl_path,
                "metadata": metadata,
                "bands": bands,
                "duplicate_mtl_count": len(entries) - 1,
            }
        )

    return scenes


def _zone_geometry(zone):
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [zone.bounds.west, zone.bounds.south],
                [zone.bounds.east, zone.bounds.south],
                [zone.bounds.east, zone.bounds.north],
                [zone.bounds.west, zone.bounds.north],
                [zone.bounds.west, zone.bounds.south],
            ]
        ],
    }


def _validate_scene_datasets(datasets):
    """Ensure all required rasters share the same pixel grid."""
    reference = datasets["SR_B2"]

    for name, dataset in datasets.items():
        if dataset.crs != reference.crs:
            raise ValueError(f"{name} has a different CRS from SR_B2")

        if dataset.width != reference.width or dataset.height != reference.height:
            raise ValueError(f"{name} has different dimensions from SR_B2")

        if dataset.transform != reference.transform:
            raise ValueError(f"{name} has a different pixel grid from SR_B2")


def _read_zone_arrays(datasets, zone, return_window=False):
    reference = datasets["SR_B2"]

    geometry = transform_geom(
        GEOGRAPHIC_CRS,
        reference.crs,
        _zone_geometry(zone),
    )

    try:
        window = geometry_window(reference, [geometry])
    except WindowError:
        return None

    arrays = {
        name: dataset.read(1, window=window, masked=True)
        for name, dataset in datasets.items()
    }

    inside_zone = geometry_mask(
        [geometry],
        out_shape=arrays["SR_B2"].shape,
        transform=window_transform(window, reference.transform),
        invert=True,
    )

    if return_window:
        return arrays, inside_zone, window

    return arrays, inside_zone


def _valid_pixels(arrays, inside_zone):
    """Return pixels with valid reflectance and usable QA observations."""
    valid = inside_zone.copy()

    for band in REFLECTANCE_BANDS:
        data = arrays[band]

        values = data.astype(np.float32).filled(np.nan)
        valid &= np.isfinite(values)
        valid &= values != 0

    qa_pixel = arrays["QA_PIXEL"]
    qa_radsat = arrays["QA_RADSAT"]

    # Both QA layers must contain actual observations.
    valid &= ~np.ma.getmaskarray(qa_pixel)
    valid &= ~np.ma.getmaskarray(qa_radsat)

    qa_pixel_values = qa_pixel.filled(0).astype(np.uint16)

    # QA_PIXEL bit 0 indicates fill.
    valid &= (qa_pixel_values & 1) == 0

    return valid


def build_observation_masks(arrays, inside_zone):
    """
    Build valid-observation and clear-observation masks.

    Water is deliberately not part of clear-pixel eligibility:
    QA_PIXEL's water bit is retained as an auxiliary observation flag.
    """
    valid = _valid_pixels(arrays, inside_zone)

    qa_pixel = arrays["QA_PIXEL"].filled(0).astype(np.uint16)
    qa_radsat = arrays["QA_RADSAT"].filled(0).astype(np.uint16)

    saturated = (qa_radsat & REFLECTANCE_SATURATION_MASK) != 0
    terrain_occlusion = (qa_radsat & TERRAIN_OCCLUSION_MASK) != 0

    clear = (
        valid
        & ((qa_pixel & ATMOSPHERIC_FLAGS_MASK) == 0)
        & ~saturated
        & ~terrain_occlusion
    )

    return valid, clear


def _percentage(numerator, denominator):
    if denominator == 0:
        return None

    return round(100.0 * numerator / denominator, 3)


def assess_scene_zone(scene, zone):
    """Assess one Landsat scene against one configured Mombasa zone."""
    missing = [name for name, path in scene["bands"].items() if path is None]

    if missing:
        raise ValueError(f"Missing required files: {', '.join(missing)}")

    with rasterio.open(scene["bands"]["SR_B2"]) as reference:
        datasets = {"SR_B2": reference}
        opened = {}

        try:
            for name in REQUIRED_FILES:
                if name == "SR_B2":
                    continue

                opened[name] = rasterio.open(scene["bands"][name])

            datasets.update(opened)
            _validate_scene_datasets(datasets)

            result = _read_zone_arrays(datasets, zone)

            if result is None:
                return {
                    "product_id": scene["product_id"],
                    "zone": zone.name,
                    "status": "no_overlap",
                    "domain_pixels": 0,
                    "valid_data_pixels": 0,
                    "clear_pixels": 0,
                }

            arrays, inside_zone = result
            domain_pixels = int(inside_zone.sum())

            if domain_pixels == 0:
                return {
                    "product_id": scene["product_id"],
                    "zone": zone.name,
                    "status": "no_overlap",
                    "domain_pixels": 0,
                    "valid_data_pixels": 0,
                    "clear_pixels": 0,
                }

            valid, clear = build_observation_masks(arrays, inside_zone)

            qa_pixel = arrays["QA_PIXEL"].filled(0).astype(np.uint16)
            qa_radsat = arrays["QA_RADSAT"].filled(0).astype(np.uint16)

            qa_valid = inside_zone & ~np.ma.getmaskarray(arrays["QA_PIXEL"])
            radsat_valid = inside_zone & ~np.ma.getmaskarray(arrays["QA_RADSAT"])

            flag_counts = {
                f"{name}_pixels": int((qa_valid & ((qa_pixel & bit) != 0)).sum())
                for name, bit in QA_PIXEL_FLAGS.items()
            }

            saturated = (qa_radsat & REFLECTANCE_SATURATION_MASK) != 0
            terrain_occlusion = (qa_radsat & TERRAIN_OCCLUSION_MASK) != 0

            saturated_pixels = int((radsat_valid & saturated).sum())
            terrain_occlusion_pixels = int((radsat_valid & terrain_occlusion).sum())

            valid_pixels = int(valid.sum())
            clear_pixels = int(clear.sum())

            clear_pixels = int(clear.sum())

            clear_water_pixels = int(
                (clear & ((qa_pixel & QA_PIXEL_FLAGS["water"]) != 0)).sum()
            )

            metadata = scene["metadata"]

            try:
                metadata_cloud_cover = float(metadata["CLOUD_COVER"])
            except (KeyError, TypeError, ValueError):
                metadata_cloud_cover = None

            return {
                "product_id": scene["product_id"],
                "zone": zone.name,
                "status": "assessed",
                "scene_cloud_cover_pct": metadata_cloud_cover,
                "domain_pixels": domain_pixels,
                "valid_data_pixels": valid_pixels,
                "clear_pixels": clear_pixels,
                "clear_water_pixels": clear_water_pixels,
                "valid_data_pct_of_domain": _percentage(valid_pixels, domain_pixels),
                "clear_pct_of_valid_data": _percentage(clear_pixels, valid_pixels),
                "clear_pct_of_domain": _percentage(clear_pixels, domain_pixels),
                "clear_water_pct_of_clear": _percentage(
                    clear_water_pixels, clear_pixels
                ),
                "saturated_pixels_b2_b5": saturated_pixels,
                "terrain_occlusion_pixels": terrain_occlusion_pixels,
                **flag_counts,
            }

        finally:
            for dataset in opened.values():
                dataset.close()


def assess_landsat_collection(source_dir, limit=None):
    """Return per-zone quality rows and a scene-level inventory."""
    scenes = discover_scenes(source_dir)

    if limit is not None:
        scenes = scenes[:limit]

    inventory = []
    quality = []

    for scene in scenes:
        missing = [name for name, path in scene["bands"].items() if path is None]

        inventory_row = {
            "product_id": scene["product_id"],
            "spacecraft_id": scene["metadata"].get("SPACECRAFT_ID"),
            "date_acquired": scene["metadata"].get("DATE_ACQUIRED"),
            "wrs_path": scene["metadata"].get("WRS_PATH"),
            "wrs_row": scene["metadata"].get("WRS_ROW"),
            "scene_cloud_cover_pct": scene["metadata"].get("CLOUD_COVER"),
            "duplicate_mtl_count": scene["duplicate_mtl_count"],
            "missing_files": ",".join(missing),
            "status": "incomplete" if missing else "pending",
        }

        if missing:
            inventory.append(inventory_row)
            continue

        try:
            for zone in ZONES:
                quality.append(assess_scene_zone(scene, zone))

            inventory_row["status"] = "assessed"

        except Exception as exc:
            inventory_row["status"] = "error"
            inventory_row["error"] = str(exc)

        inventory.append(inventory_row)

    return quality, inventory
