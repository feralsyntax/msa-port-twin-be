import csv
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from port_twin_app.services.marine_data.preparation.landsat_quality import (
    assess_landsat_collection,
)
from port_twin_app.services.marine_data.domains.mombasa_channel import ZONES


def write_csv(path, rows):
    if not rows:
        return

    fieldnames = list(dict.fromkeys(key for row in rows for key in row))

    path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        suffix=".tmp",
        delete=False,
    ) as temporary:
        writer = csv.DictWriter(
            temporary,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
        temporary_path = Path(temporary.name)

    temporary_path.replace(path)


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        suffix=".tmp",
        delete=False,
    ) as temporary:
        json.dump(payload, temporary, indent=2)
        temporary.write("\n")
        temporary_path = Path(temporary.name)

    temporary_path.replace(path)


class Command(BaseCommand):
    help = (
        "Assess Landsat Level-2 pixel quality and spatial coverage "
        "within the configured Mombasa marine zones."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--source-dir",
            default=os.environ.get("LANDSAT_DATA_DIR"),
            help="Root directory containing Landsat Level-2 scene files.",
        )
        parser.add_argument(
            "--output-dir",
            default="data/processed/marine/landsat_quality",
            help="Directory for CSV reports and provenance JSON.",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=None,
            help="Assess only the first N discovered scenes.",
        )

    def handle(self, *args, **options):
        source_dir = options["source_dir"]
        output_dir = Path(options["output_dir"])
        limit = options["limit"]

        if not source_dir:
            raise CommandError("Provide --source-dir or set LANDSAT_DATA_DIR.")

        if limit is not None and limit < 1:
            raise CommandError("--limit must be greater than zero.")

        try:
            quality_rows, inventory_rows = assess_landsat_collection(
                source_dir,
                limit=limit,
            )
        except (OSError, ValueError) as exc:
            raise CommandError(str(exc)) from exc

        if not inventory_rows:
            raise CommandError(
                f"No Landsat Level-2 MTL files found under {source_dir}."
            )

        write_csv(output_dir / "scene_quality.csv", quality_rows)
        write_csv(output_dir / "scene_inventory.csv", inventory_rows)

        status_counts = {}
        for row in inventory_rows:
            status = row["status"]
            status_counts[status] = status_counts.get(status, 0) + 1

        provenance = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "assessment_type": "derived_pixel_level_quality_assessment",
            "source_directory": str(Path(source_dir).expanduser().resolve()),
            "scene_count": len(inventory_rows),
            "quality_record_count": len(quality_rows),
            "scene_status_counts": status_counts,
            "zones": [
                {
                    "name": zone.name,
                    "target_resolution_m": zone.target_resolution_m,
                    "geographic_bounds": {
                        "west": zone.bounds.west,
                        "south": zone.bounds.south,
                        "east": zone.bounds.east,
                        "north": zone.bounds.north,
                    },
                }
                for zone in ZONES
            ],
            "source_pixel_policy": (
                "Assessment uses native source pixels. No reprojection "
                "or resampling is performed."
            ),
            "reflectance_validity_policy": (
                "SR_B2 through SR_B5 must be unmasked, finite, and "
                "non-zero. QA_PIXEL fill pixels are excluded."
            ),
            "qa_pixel_flags": {
                "bit_0": "fill",
                "bit_1": "dilated cloud",
                "bit_2": "cirrus",
                "bit_3": "cloud",
                "bit_4": "cloud shadow",
                "bit_5": "snow",
                "bit_7": "water classification",
            },
            "qa_radsat_policy": {
                "bits_1_to_4": "saturation in SR_B2 through SR_B5",
                "bit_11": "terrain occlusion",
            },
            "clear_pixel_policy": (
                "Valid SR_B2-SR_B5 data excluding QA_PIXEL dilated cloud, "
                "cirrus, cloud, cloud shadow and snow flags, plus QA_RADSAT "
                "SR_B2-SR_B5 saturation and terrain occlusion."
            ),
            "limitations": [
                "QA classifications are derived flags, not ground truth.",
                "Water classification is not a validated water mask.",
                "Scene cloud-cover metadata is retained for comparison; "
                "it is not used as a pixel-level filter.",
                "Domain pixel counts represent the zone portion intersecting "
                "each scene raster, not the entire configured zone.",
                "This assessment does not estimate bathymetry or produce "
                "navigation or safety information.",
            ],
        }

        write_json(output_dir / "provenance.json", provenance)

        self.stdout.write(
            self.style.SUCCESS(
                f"Assessed {len(inventory_rows)} scenes; "
                f"wrote {len(quality_rows)} zone records to {output_dir}."
            )
        )

        for status, count in sorted(status_counts.items()):
            self.stdout.write(f"{status}: {count}")
