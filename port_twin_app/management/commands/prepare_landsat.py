from pathlib import Path
from decouple import config

import rasterio
from django.core.management.base import BaseCommand, CommandError

from port_twin_app.services.marine_data.preparation.landsat_preparation import (
    prepare_landsat_collection,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "marine" / "landsat_prepared"


class Command(BaseCommand):
    help = (
        "Prepare Landsat surface reflectance and observation masks "
        "for the configured Mombasa zones."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--source-dir",
            default=config("LANDSAT_DATA_DIR"),
            help="Directory containing Landsat Collection 2 Level-2 scenes.",
        )
        parser.add_argument(
            "--output-dir",
            default=str(DEFAULT_OUTPUT_DIR),
            help="Directory for prepared rasters and provenance.",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=None,
            help="Optional maximum number of scenes to prepare.",
        )

    def handle(self, *args, **options):
        source_dir = options["source_dir"]

        if not source_dir:
            raise CommandError("Provide --source-dir or configure LANDSAT_DATA_DIR.")

        if options["limit"] is not None and options["limit"] < 1:
            raise CommandError("--limit must be a positive integer.")

        try:
            records = prepare_landsat_collection(
                source_dir=source_dir,
                output_dir=options["output_dir"],
                limit=options["limit"],
            )
        except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
            raise CommandError(str(exc)) from exc

        prepared = sum(record["status"] == "prepared" for record in records)

        self.stdout.write(
            self.style.SUCCESS(
                f"Prepared {prepared} zone products from "
                f"{len({record['product_id'] for record in records})} scenes."
            )
        )
        self.stdout.write(f"Output directory: {options['output_dir']}")
