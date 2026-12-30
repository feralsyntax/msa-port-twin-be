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
    REQUIRED_FILES,
    _read_zone_arrays,
    _validate_scene_datasets,
    discover_scenes,
)

TARGETS = {
    "LC08_L2SP_166063_20240507_20240514_02_T2",
    "LC09_L2SP_166063_20250518_20250520_02_T2",
}

OUTPUT_DIR = Path("data/processed/marine/landsat_visual_inspection")

# Landsat 8/9 surface-reflectance band combinations.
COMPOSITES = {
    "true_colour": ("SR_B4", "SR_B3", "SR_B2"),
    "false_colour": ("SR_B5", "SR_B4", "SR_B3"),
}

SNOW_BIT = 1 << 5
CIRRUS_BIT = 1 << 2


def stretch_band(array, valid):
    """Apply a robust percentile stretch for visual inspection."""
    values = array[valid]

    if values.size == 0:
        return np.zeros(array.shape, dtype=np.float32)

    low, high = np.percentile(values, (2, 98))

    if high <= low:
        return np.zeros(array.shape, dtype=np.float32)

    return np.clip((array - low) / (high - low), 0, 1)


def make_rgb(arrays, inside, band_names):
    bands = [arrays[name] for name in band_names]

    valid = inside.copy()

    for band in bands:
        valid &= ~np.ma.getmaskarray(band)
        valid &= np.isfinite(band.data)
        valid &= band.data != 0

    rgb = np.stack(
        [stretch_band(band.data.astype(np.float32), valid) for band in bands],
        axis=-1,
    )

    rgb[~valid] = 0

    return rgb, valid


def inspect_zone(product_id, zone, arrays, inside, output_dir):
    qa = arrays["QA_PIXEL"]
    qa_valid = inside & ~np.ma.getmaskarray(qa)
    qa_values = qa.data.astype(np.uint16)

    snow = qa_valid & ((qa_values & SNOW_BIT) != 0)
    cirrus = qa_valid & ((qa_values & CIRRUS_BIT) != 0)

    fig, axes = plt.subplots(1, 3, figsize=(21, 8))

    for axis, (name, band_names) in zip(axes[:2], COMPOSITES.items()):
        rgb, _ = make_rgb(arrays, inside, band_names)

        axis.imshow(rgb)
        axis.set_title(
            f"{name.replace('_', ' ').title()}\nRGB: {', '.join(band_names)}"
        )
        axis.axis("off")

    # True-colour background with QA flags overlaid.
    true_rgb, _ = make_rgb(arrays, inside, COMPOSITES["true_colour"])

    overlay = np.zeros((*inside.shape, 4), dtype=np.float32)

    # Snow: red; cirrus: blue; overlapping flags: magenta.
    overlay[snow & ~cirrus] = (1, 0, 0, 0.55)
    overlay[cirrus & ~snow] = (0, 0.4, 1, 0.55)
    overlay[snow & cirrus] = (1, 0, 1, 0.7)

    axes[2].imshow(true_rgb)
    axes[2].imshow(overlay)
    axes[2].set_title("QA overlay\nRed: snow | Blue: cirrus | Magenta: both")
    axes[2].axis("off")

    fig.suptitle(
        f"{product_id}\nZone: {zone.name}",
        fontsize=13,
    )
    fig.tight_layout()

    filename = f"{product_id}_{zone.name}.png"
    output_path = output_dir / filename

    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"  Saved: {output_path}")

    print(
        f"    Snow flagged: {int(snow.sum()):,} "
        f"({snow.sum() / max(qa_valid.sum(), 1) * 100:.2f}%)"
    )
    print(
        f"    Cirrus flagged: {int(cirrus.sum()):,} "
        f"({cirrus.sum() / max(qa_valid.sum(), 1) * 100:.2f}%)"
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    scenes = {
        scene["product_id"]: scene
        for scene in discover_scenes(config("LANDSAT_DATA_DIR"))
        if scene["product_id"] in TARGETS
    }

    for product_id in sorted(TARGETS):
        scene = scenes.get(product_id)

        if scene is None:
            print(f"Scene not found: {product_id}")
            continue

        print(f"\n{product_id}")

        with ExitStack() as stack:
            datasets = {
                name: stack.enter_context(rasterio.open(scene["bands"][name]))
                for name in REQUIRED_FILES
            }

            _validate_scene_datasets(datasets)

            for zone in ZONES:
                result = _read_zone_arrays(datasets, zone)

                if result is None:
                    print(f"  No raster intersection: {zone.name}")
                    continue

                arrays, inside = result

                inspect_zone(
                    product_id,
                    zone,
                    arrays,
                    inside,
                    OUTPUT_DIR,
                )

    print(f"\nInspection images written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
