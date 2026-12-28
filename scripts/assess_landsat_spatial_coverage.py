import csv
import math
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import mean, median

import numpy as np
import rasterio
from decouple import config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from port_twin_app.services.marine_data.domains.mombasa_channel import ZONES  # noqa: E402
from port_twin_app.services.marine_data.preparation.landsat_quality import (  # noqa: E402
    REFLECTANCE_SATURATION_MASK,
    REQUIRED_FILES,
    TERRAIN_OCCLUSION_MASK,
    _read_zone_arrays,
    _valid_pixels,
    _validate_scene_datasets,
    discover_scenes,
)

QUALITY_DIR = Path("data/processed/marine/landsat_quality")
OUTPUT_FILE = QUALITY_DIR / "spatial_coverage.csv"

GRID_SIZE = 10
MIN_CLEAR_PCT = 50.0
ZONES_BY_NAME = {zone.name: zone for zone in ZONES}


def build_clear_mask(arrays, inside):
    """Use exactly the clear-pixel eligibility policy from the assessment."""
    qa_pixel = arrays["QA_PIXEL"]
    qa_radsat = arrays["QA_RADSAT"]

    qa_values = qa_pixel.filled(0).astype(np.uint16)
    radsat_values = qa_radsat.filled(0).astype(np.uint16)

    valid = _valid_pixels(arrays, inside)

    atmospheric_flags = sum(1 << bit for bit in (1, 2, 3, 4, 5))

    return (
        valid
        & ((qa_values & atmospheric_flags) == 0)
        & ((radsat_values & REFLECTANCE_SATURATION_MASK) == 0)
        & ((radsat_values & TERRAIN_OCCLUSION_MASK) == 0)
    )


def assess_grid(clear, inside):
    """Calculate spatial coverage using only pixels inside the zone."""
    height, width = inside.shape
    cells = []

    row_edges = np.linspace(0, height, GRID_SIZE + 1, dtype=int)
    col_edges = np.linspace(0, width, GRID_SIZE + 1, dtype=int)

    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            r0, r1 = row_edges[row], row_edges[row + 1]
            c0, c1 = col_edges[col], col_edges[col + 1]

            zone_pixels = inside[r0:r1, c0:c1]
            clear_pixels = clear[r0:r1, c0:c1]

            denominator = int(zone_pixels.sum())

            if denominator == 0:
                continue

            clear_count = int((clear_pixels & zone_pixels).sum())
            clear_pct = 100 * clear_count / denominator

            cells.append({
                "grid_row": row + 1,
                "grid_col": col + 1,
                "zone_pixels": denominator,
                "clear_pixels": clear_count,
                "clear_pct": clear_pct,
            })

    return cells


def assess_scene_zone(scene, zone):
    with ExitStack() as stack:
        datasets = {
            name: stack.enter_context(
                rasterio.open(scene["bands"][name])
            )
            for name in REQUIRED_FILES
        }

        _validate_scene_datasets(datasets)

        result = _read_zone_arrays(datasets, zone)

        if result is None:
            raise ValueError(
                f"No raster intersection: {scene['product_id']}, {zone.name}"
            )

        arrays, inside = result
        clear = build_clear_mask(arrays, inside)

    cells = assess_grid(clear, inside)

    occupied = len(cells)
    clear_cells = [cell for cell in cells if cell["clear_pixels"] > 0]
    clear_percentages = [cell["clear_pct"] for cell in cells]

    total_zone_pixels = int(inside.sum())
    total_clear_pixels = int(clear.sum())

    top_quartile_count = max(1, math.ceil(occupied * 0.25))
    top_cells = sorted(
        cells,
        key=lambda cell: cell["clear_pixels"],
        reverse=True,
    )[:top_quartile_count]

    top_quartile_clear = sum(
        cell["clear_pixels"] for cell in top_cells
    )

    concentration_pct = (
        100 * top_quartile_clear / total_clear_pixels
        if total_clear_pixels else 0.0
    )

    result = {
        "product_id": scene["product_id"],
        "zone": zone.name,
        "zone_pixels": total_zone_pixels,
        "clear_pixels": total_clear_pixels,
        "clear_pct_of_zone": (
            100 * total_clear_pixels / total_zone_pixels
            if total_zone_pixels else 0.0
        ),
        "occupied_grid_cells": occupied,
        "cells_with_clear_pixels": len(clear_cells),
        "cells_at_least_25_pct": sum(
            cell["clear_pct"] >= 25 for cell in cells
        ),
        "cells_at_least_50_pct": sum(
            cell["clear_pct"] >= 50 for cell in cells
        ),
        "cells_at_least_75_pct": sum(
            cell["clear_pct"] >= 75 for cell in cells
        ),
        "median_cell_clear_pct": median(clear_percentages),
        "top_quartile_clear_concentration_pct": concentration_pct,
    }

    return result, cells


def load_candidates():
    candidates = defaultdict(dict)

    with (QUALITY_DIR / "scene_quality.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            candidates[row["product_id"]][row["zone"]] = float(
                row["clear_pct_of_domain"]
            )

    return {
        product_id
        for product_id, zones in candidates.items()
        if all(
            zones.get(zone, 0) >= MIN_CLEAR_PCT
            for zone in ("approaches", "port_operations")
        )
    }


def main():
    candidate_ids = load_candidates()

    scenes = {
        scene["product_id"]: scene
        for scene in discover_scenes(config("LANDSAT_DATA_DIR"))
        if scene["product_id"] in candidate_ids
    }

    missing = candidate_ids - scenes.keys()

    if missing:
        raise ValueError(
            f"{len(missing)} candidate scenes missing from source directory: "
            f"{sorted(missing)}"
        )

    print(f"Candidate scenes: {len(candidate_ids)}")
    print(f"Spatial grid: {GRID_SIZE} x {GRID_SIZE}")
    print(f"Zones: {', '.join(ZONES_BY_NAME)}")

    results = []
    cell_results = []

    for product_id in sorted(candidate_ids):
        for zone_name, zone in ZONES_BY_NAME.items():
            result, cells = assess_scene_zone(scenes[product_id], zone)
            results.append(result)

            for cell in cells:
                cell_results.append({
                    "product_id": product_id,
                    "zone": zone_name,
                    **cell,
                })

    fields = list(results[0].keys())

    with OUTPUT_FILE.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    cell_output = QUALITY_DIR / "spatial_coverage_cells.csv"

    with cell_output.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(cell_results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(cell_results)

    for zone_name in ZONES_BY_NAME:
        zone_results = [
            row for row in results if row["zone"] == zone_name
        ]

        print(f"\n{'=' * 75}")
        print(f"{zone_name.upper()} — {len(zone_results)} scenes")

        for field, label in (
            ("cells_with_clear_pixels", "Cells containing clear pixels"),
            ("cells_at_least_25_pct", "Cells >= 25% clear"),
            ("cells_at_least_50_pct", "Cells >= 50% clear"),
            ("cells_at_least_75_pct", "Cells >= 75% clear"),
        ):
            values = [row[field] for row in zone_results]
            print(
                f"{label:30s}: "
                f"mean={mean(values):5.1f}/100, "
                f"median={median(values):5.1f}/100"
            )

        for field, label in (
            ("median_cell_clear_pct", "Median cell clear coverage"),
            (
                "top_quartile_clear_concentration_pct",
                "Clear pixels in top 25% of cells",
            ),
        ):
            values = [row[field] for row in zone_results]
            print(
                f"{label:30s}: "
                f"mean={mean(values):6.2f}%, "
                f"median={median(values):6.2f}%"
            )

        print("\nLOWEST SPATIAL DISTRIBUTION")
        ranked = sorted(
            zone_results,
            key=lambda row: (
                row["cells_at_least_50_pct"],
                row["cells_with_clear_pixels"],
            ),
        )

        for row in ranked[:5]:
            print(
                f"{row['product_id']} | "
                f"clear={row['clear_pct_of_zone']:.2f}% | "
                f"cells >=50%={row['cells_at_least_50_pct']}/"
                f"{row['occupied_grid_cells']} | "
                f"top-quartile concentration="
                f"{row['top_quartile_clear_concentration_pct']:.2f}%"
            )

    print(f"\nSaved scene summary: {OUTPUT_FILE}")
    print(f"Saved grid-cell details: {cell_output}")


if __name__ == "__main__":
    main()
