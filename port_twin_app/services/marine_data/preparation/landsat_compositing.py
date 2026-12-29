import json
import re
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from port_twin_app.services.marine_data.preparation.landsat_preparation import (
    MASK_NODATA,
    REFLECTANCE_BANDS,
    REFLECTANCE_NODATA,
)

MIN_OBSERVATIONS = 2
COUNT_NODATA = 65535
BLOCK_SIZE = 256

ACQUISITION_DATE_PATTERN = re.compile(r"_(\d{8})_")


def _acquisition_date(product_id):
    """Extract the acquisition date from a Landsat product ID."""
    match = ACQUISITION_DATE_PATTERN.search(product_id)

    if not match:
        raise ValueError(
            f"Cannot extract acquisition date from Landsat product ID: {product_id}"
        )

    try:
        return datetime.strptime(match.group(1), "%Y%m%d").date()
    except ValueError as exc:
        raise ValueError(
            f"Invalid acquisition date in Landsat product ID: {product_id}"
        ) from exc


def _quarter_for_date(acquisition_date):
    quarter = ((acquisition_date.month - 1) // 3) + 1
    return acquisition_date.year, quarter


def _discover_prepared_scenes(input_dir):
    """Discover prepared scene directories and their acquisition dates."""
    input_dir = Path(input_dir).expanduser()

    if not input_dir.is_dir():
        raise ValueError(f"Prepared Landsat directory does not exist: {input_dir}")

    scenes = []

    for scene_dir in sorted(path for path in input_dir.iterdir() if path.is_dir()):
        product_id = scene_dir.name
        acquisition_date = _acquisition_date(product_id)

        zones = {}

        for zone_dir in sorted(path for path in scene_dir.iterdir() if path.is_dir()):
            reflectance_path = zone_dir / "surface_reflectance.tif"
            masks_path = zone_dir / "observation_masks.tif"

            if reflectance_path.is_file() and masks_path.is_file():
                zones[zone_dir.name] = {
                    "reflectance": reflectance_path,
                    "masks": masks_path,
                }

        if zones:
            scenes.append(
                {
                    "product_id": product_id,
                    "acquisition_date": acquisition_date,
                    "zones": zones,
                }
            )

    if not scenes:
        raise ValueError(f"No prepared Landsat scenes found in {input_dir}")

    return scenes


def _validate_raster_pair(reflectance, masks, product_id, zone):
    """Validate the structure and spatial alignment of a prepared scene."""
    if reflectance.count != len(REFLECTANCE_BANDS):
        raise ValueError(
            f"{product_id}/{zone}: expected {len(REFLECTANCE_BANDS)} reflectance bands."
        )

    if masks.count != 2:
        raise ValueError(f"{product_id}/{zone}: expected two observation-mask bands.")

    if reflectance.crs != masks.crs:
        raise ValueError(f"{product_id}/{zone}: reflectance and mask CRS differ.")

    if (
        reflectance.width != masks.width
        or reflectance.height != masks.height
        or reflectance.transform != masks.transform
    ):
        raise ValueError(f"{product_id}/{zone}: reflectance and mask grids differ.")

    if reflectance.nodata != REFLECTANCE_NODATA:
        raise ValueError(f"{product_id}/{zone}: unexpected reflectance NoData value.")

    if masks.nodata != MASK_NODATA:
        raise ValueError(
            f"{product_id}/{zone}: unexpected observation-mask NoData value."
        )

    if reflectance.dtypes != ("float32",) * len(REFLECTANCE_BANDS):
        raise ValueError(f"{product_id}/{zone}: reflectance bands must be float32.")

    if masks.dtypes != ("uint8", "uint8"):
        raise ValueError(f"{product_id}/{zone}: observation masks must be uint8.")


def _validate_matching_grid(reference, candidate, product_id, zone):
    """Ensure all scenes in a zone/quarter share the exact same grid."""
    if (
        reference.width != candidate.width
        or reference.height != candidate.height
        or reference.crs != candidate.crs
        or reference.transform != candidate.transform
    ):
        raise ValueError(
            f"{product_id}/{zone}: prepared raster grid does not match "
            "the other scenes in this quarter."
        )


def _block_windows(width, height):
    for row_off in range(0, height, BLOCK_SIZE):
        for col_off in range(0, width, BLOCK_SIZE):
            yield Window(
                col_off=col_off,
                row_off=row_off,
                width=min(BLOCK_SIZE, width - col_off),
                height=min(BLOCK_SIZE, height - row_off),
            )


def _composite_zone(
    scenes,
    zone,
    output_dir,
    year,
    quarter,
    min_observations,
):
    """Create a windowed median composite for one quarter and one zone."""
    opened = []
    scene_sources = []

    try:
        reference = None

        for scene in scenes:
            zone_files = scene["zones"].get(zone)

            if zone_files is None:
                continue

            reflectance = rasterio.open(zone_files["reflectance"])
            masks = rasterio.open(zone_files["masks"])

            opened.extend((reflectance, masks))

            _validate_raster_pair(
                reflectance,
                masks,
                scene["product_id"],
                zone,
            )

            if reference is None:
                reference = reflectance
            else:
                _validate_matching_grid(
                    reference,
                    reflectance,
                    scene["product_id"],
                    zone,
                )

            _validate_matching_grid(
                reference,
                masks,
                scene["product_id"],
                zone,
            )

            scene_sources.append(
                {
                    "product_id": scene["product_id"],
                    "acquisition_date": scene["acquisition_date"].isoformat(),
                    "reflectance": reflectance,
                    "masks": masks,
                    "contributed": False,
                }
            )

        if not scene_sources:
            return None

        quarter_name = f"Q{quarter}"
        composite_dir = output_dir / str(year) / quarter_name / zone
        composite_dir.mkdir(parents=True, exist_ok=True)

        reflectance_path = composite_dir / "surface_reflectance.tif"
        counts_path = composite_dir / "observation_counts.tif"

        reflectance_profile = {
            "driver": "GTiff",
            "width": reference.width,
            "height": reference.height,
            "count": len(REFLECTANCE_BANDS),
            "dtype": "float32",
            "crs": reference.crs,
            "transform": reference.transform,
            "nodata": REFLECTANCE_NODATA,
            "compress": "deflate",
            "predictor": 3,
            "tiled": True,
        }

        counts_profile = {
            "driver": "GTiff",
            "width": reference.width,
            "height": reference.height,
            "count": 1,
            "dtype": "uint16",
            "crs": reference.crs,
            "transform": reference.transform,
            "nodata": COUNT_NODATA,
            "compress": "deflate",
            "tiled": True,
        }

        eligible_pixel_count = 0
        maximum_observations = 0
        minimum_observations_seen = None

        with (
            rasterio.open(
                reflectance_path,
                "w",
                **reflectance_profile,
            ) as composite,
            rasterio.open(
                counts_path,
                "w",
                **counts_profile,
            ) as counts,
        ):
            for index, band_name in enumerate(REFLECTANCE_BANDS, start=1):
                composite.set_band_description(index, band_name)

            counts.set_band_description(1, "clear_observation_count")

            for window in _block_windows(reference.width, reference.height):
                block_height = int(window.height)
                block_width = int(window.width)
                scene_count = len(scene_sources)

                stack = np.full(
                    (
                        scene_count,
                        len(REFLECTANCE_BANDS),
                        block_height,
                        block_width,
                    ),
                    np.nan,
                    dtype=np.float32,
                )

                observation_count = np.zeros(
                    (block_height, block_width),
                    dtype=np.uint16,
                )

                inside_zone = np.zeros(
                    (block_height, block_width),
                    dtype=bool,
                )

                for scene_index, source in enumerate(scene_sources):
                    valid_mask = source["masks"].read(1, window=window)
                    clear_mask = source["masks"].read(2, window=window)

                    inside_zone |= valid_mask != MASK_NODATA

                    clear = (clear_mask == 1) & (valid_mask == 1)

                    band_values = source["reflectance"].read(
                        window=window,
                    )

                    usable = clear.copy()

                    for band_index in range(len(REFLECTANCE_BANDS)):
                        values = band_values[band_index]
                        usable &= np.isfinite(values) & (values != REFLECTANCE_NODATA)

                    if usable.any():
                        source["contributed"] = True
                        observation_count += usable.astype(np.uint16)

                        for band_index in range(len(REFLECTANCE_BANDS)):
                            stack[scene_index, band_index, usable] = band_values[
                                band_index, usable
                            ]

                eligible = observation_count >= min_observations
                eligible_pixel_count += int(np.count_nonzero(eligible))

                if eligible.any():
                    maximum_observations = max(
                        maximum_observations,
                        int(observation_count[eligible].max()),
                    )
                    current_minimum = int(observation_count[eligible].min())

                    if minimum_observations_seen is None:
                        minimum_observations_seen = current_minimum
                    else:
                        minimum_observations_seen = min(
                            minimum_observations_seen,
                            current_minimum,
                        )

                # Count raster distinguishes zero clear observations from
                # pixels outside the source zone.
                output_counts = np.full(
                    (block_height, block_width),
                    COUNT_NODATA,
                    dtype=np.uint16,
                )
                output_counts[inside_zone] = observation_count[inside_zone]

                composite.write(
                    np.full(
                        (
                            len(REFLECTANCE_BANDS),
                            block_height,
                            block_width,
                        ),
                        REFLECTANCE_NODATA,
                        dtype=np.float32,
                    ),
                    window=window,
                )

                if eligible.any():
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        medians = np.nanmedian(stack, axis=0)

                    medians[:, ~eligible] = REFLECTANCE_NODATA

                    composite.write(
                        medians.astype(np.float32),
                        window=window,
                    )

                counts.write(output_counts, 1, window=window)

            composite.update_tags(
                year=str(year),
                quarter=quarter_name,
                zone=zone,
                method="per-pixel median of clear observations",
                minimum_clear_observations=str(min_observations),
                source_scene_count=str(len(scene_sources)),
            )

            counts.update_tags(
                year=str(year),
                quarter=quarter_name,
                zone=zone,
                count_definition="Number of clear source observations per pixel.",
                minimum_composite_observations=str(min_observations),
                nodata_definition=f"{COUNT_NODATA}=outside source zone",
            )

        if eligible_pixel_count == 0:
            reflectance_path.unlink(missing_ok=True)
            counts_path.unlink(missing_ok=True)

            try:
                composite_dir.rmdir()
            except OSError:
                pass

            return None

        contributing_scenes = [
            {
                "product_id": source["product_id"],
                "acquisition_date": source["acquisition_date"],
            }
            for source in scene_sources
            if source["contributed"]
        ]

        return {
            "year": year,
            "quarter": quarter_name,
            "zone": zone,
            "source_scene_count": len(scene_sources),
            "contributing_scene_count": len(contributing_scenes),
            "contributing_scenes": contributing_scenes,
            "minimum_clear_observations": min_observations,
            "eligible_pixel_count": eligible_pixel_count,
            "minimum_observations_at_eligible_pixels": minimum_observations_seen,
            "maximum_observations_at_eligible_pixels": maximum_observations,
            "width": reference.width,
            "height": reference.height,
            "crs": reference.crs.to_string(),
            "transform": list(reference.transform),
            "reflectance_file": str(reflectance_path),
            "observation_counts_file": str(counts_path),
        }

    finally:
        for dataset in opened:
            dataset.close()


def create_landsat_quarterly_composites(
    input_dir,
    output_dir,
    min_observations=MIN_OBSERVATIONS,
):
    """
    Build independent quarterly median composites for each prepared zone.

    Pixels require at least min_observations clear scenes in that quarter.
    """
    if min_observations < 1:
        raise ValueError("min_observations must be a positive integer.")

    if min_observations > COUNT_NODATA - 1:
        raise ValueError("min_observations exceeds the supported count range.")

    input_dir = Path(input_dir).expanduser()
    output_dir = Path(output_dir).expanduser()

    scenes = _discover_prepared_scenes(input_dir)

    grouped = defaultdict(list)

    for scene in scenes:
        year, quarter = _quarter_for_date(scene["acquisition_date"])
        grouped[(year, quarter)].append(scene)

    output_dir.mkdir(parents=True, exist_ok=True)

    records = []

    for (year, quarter), quarter_scenes in sorted(grouped.items()):
        zones = sorted({zone for scene in quarter_scenes for zone in scene["zones"]})

        for zone in zones:
            record = _composite_zone(
                scenes=quarter_scenes,
                zone=zone,
                output_dir=output_dir,
                year=year,
                quarter=quarter,
                min_observations=min_observations,
            )

            if record is not None:
                records.append(record)

    provenance = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_directory": str(input_dir.resolve()),
        "output_directory": str(output_dir.resolve()),
        "method": "per-pixel median of clear Landsat surface-reflectance observations",
        "temporal_grouping": "calendar quarters",
        "minimum_clear_observations_per_pixel": min_observations,
        "reflectance_bands": list(REFLECTANCE_BANDS),
        "reflectance_nodata": REFLECTANCE_NODATA,
        "observation_count_nodata": COUNT_NODATA,
        "observation_count_definition": (
            "Number of source scenes with a clear observation and valid "
            "reflectance in all four bands at the pixel."
        ),
        "mask_definition": (
            "Only pixels with clear_observation == 1 are eligible. "
            "Pixels require the configured minimum number of clear observations."
        ),
        "records": records,
    }

    provenance_path = output_dir / "composite_provenance.json"
    temporary_path = provenance_path.with_suffix(".json.tmp")

    temporary_path.write_text(
        json.dumps(provenance, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(provenance_path)

    return records
