import sys
from contextlib import ExitStack
from pathlib import Path

import matplotlib.pyplot as plt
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

TARGETS = [
    "LC08_L2SP_166063_20240507_20240514_02_T2",
    "LC09_L2SP_166063_20250518_20250520_02_T2",
]

OUTPUT_DIR = Path("data/processed/marine/landsat_eligibility_inspection")

PANELS = [
    "clear",
    "cirrus",
    "snow",
    "cloud",
    "cloud_shadow",
    "saturation_terrain",
    "invalid",
]


def build_masks(arrays, inside):
    """Reproduce the assessment eligibility logic and diagnostic masks."""
    qa_pixel = arrays["QA_PIXEL"]
    qa_radsat = arrays["QA_RADSAT"]

    qa_values = qa_pixel.filled(0).astype(np.uint16)
    radsat_values = qa_radsat.filled(0).astype(np.uint16)

    qa_valid = inside & ~np.ma.getmaskarray(qa_pixel)
    radsat_valid = inside & ~np.ma.getmaskarray(qa_radsat)

    valid = _valid_pixels(arrays, inside)

    cirrus = qa_valid & ((qa_values & (1 << 2)) != 0)
    snow = qa_valid & ((qa_values & (1 << 5)) != 0)

    cloud = qa_valid & (((qa_values & (1 << 1)) != 0) | ((qa_values & (1 << 3)) != 0))

    cloud_shadow = qa_valid & ((qa_values & (1 << 4)) != 0)

    saturated = radsat_valid & ((radsat_values & REFLECTANCE_SATURATION_MASK) != 0)

    terrain = radsat_valid & ((radsat_values & TERRAIN_OCCLUSION_MASK) != 0)

    atmospheric_flags = sum(1 << bit for bit in (1, 2, 3, 4, 5))

    # This is intentionally identical to assess_scene_zone().
    clear = (
        valid
        & ((qa_values & atmospheric_flags) == 0)
        & ~((radsat_values & REFLECTANCE_SATURATION_MASK) != 0)
        & ~((radsat_values & TERRAIN_OCCLUSION_MASK) != 0)
    )

    return {
        "clear": clear,
        "cirrus": cirrus,
        "snow": snow,
        "cloud": cloud,
        "cloud_shadow": cloud_shadow,
        "saturation_terrain": saturated | terrain,
        "invalid": inside & ~valid,
    }


def plot_zone(zone, scene_masks):
    fig, axes = plt.subplots(
        len(TARGETS),
        len(PANELS),
        figsize=(21, 7),
        squeeze=False,
    )

    for row, product_id in enumerate(TARGETS):
        masks = scene_masks[product_id]

        for column, panel in enumerate(PANELS):
            axis = axes[row, column]

            # Mask pixels outside the study-zone geometry.
            display = np.ma.masked_where(
                ~masks["inside"],
                masks[panel],
            )

            axis.imshow(
                display,
                cmap="gray",
                vmin=0,
                vmax=1,
                interpolation="nearest",
            )

            axis.set_title(panel.replace("_", " ").title())
            axis.set_xticks([])
            axis.set_yticks([])

            if column == 0:
                axis.set_ylabel(
                    "2024 Landsat 8" if row == 0 else "2025 Landsat 9",
                    fontsize=10,
                )

            count = int(masks[panel].sum())
            denominator = int(masks["inside"].sum())

            percentage = 100 * count / denominator if denominator else 0

            axis.set_xlabel(
                f"{count:,} pixels\n{percentage:.2f}% of zone",
                fontsize=8,
            )

    fig.suptitle(
        f"Landsat eligibility masks — {zone.name}",
        fontsize=15,
    )

    fig.tight_layout()

    output = OUTPUT_DIR / f"{zone.name}_eligibility_comparison.png"

    fig.savefig(
        output,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    scenes = {
        scene["product_id"]: scene
        for scene in discover_scenes(config("LANDSAT_DATA_DIR"))
        if scene["product_id"] in TARGETS
    }

    for product_id in TARGETS:
        if product_id not in scenes:
            raise ValueError(f"Scene not found: {product_id}")

    for zone in ZONES:
        scene_masks = {}

        for product_id in TARGETS:
            scene = scenes[product_id]

            with ExitStack() as stack:
                datasets = {
                    name: stack.enter_context(rasterio.open(scene["bands"][name]))
                    for name in REQUIRED_FILES
                }

                _validate_scene_datasets(datasets)

                result = _read_zone_arrays(datasets, zone)

                if result is None:
                    raise ValueError(
                        f"No raster intersection: {product_id}, {zone.name}"
                    )

                arrays, inside = result
                masks = build_masks(arrays, inside)
                masks["inside"] = inside

                scene_masks[product_id] = masks

                print(f"\n{product_id} — {zone.name}")

                for name in PANELS:
                    print(f"  {name:22s}: {int(masks[name].sum()):,}")

                print(f"  {'domain_pixels':22s}: {int(inside.sum()):,}")

        plot_zone(zone, scene_masks)


if __name__ == "__main__":
    main()
