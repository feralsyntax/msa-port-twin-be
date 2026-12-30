from pathlib import Path

import rasterio
from django.core.management.base import BaseCommand, CommandError

from port_twin_app.services.marine_data.preparation.landsat_compositing import (
    MIN_OBSERVATIONS,
    create_landsat_quarterly_composites,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "marine" / "landsat_prepared"

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "marine" / "landsat_quarterly"
)


class Command(BaseCommand):
    help = (
        "Create quarterly Landsat surface-reflectance composites "
        "for the prepared Mombasa zones."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--input-dir",
            default=str(DEFAULT_INPUT_DIR),
            help="Directory containing prepared Landsat scene products.",
        )
        parser.add_argument(
            "--output-dir",
            default=str(DEFAULT_OUTPUT_DIR),
            help="Directory for quarterly composites and provenance.",
        )
        parser.add_argument(
            "--min-observations",
            type=int,
            default=MIN_OBSERVATIONS,
            help=(
                "Minimum number of clear observations required per pixel "
                "for a composite pixel."
            ),
        )

    def handle(self, *args, **options):
        min_observations = options["min_observations"]

        if min_observations < 1:
            raise CommandError("--min-observations must be positive.")

        try:
            records = create_landsat_quarterly_composites(
                input_dir=options["input_dir"],
                output_dir=options["output_dir"],
                min_observations=min_observations,
            )
        except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
            raise CommandError(str(exc)) from exc

        self.stdout.write(
            self.style.SUCCESS(f"Created {len(records)} quarterly zone composites.")
        )
        self.stdout.write(f"Output directory: {options['output_dir']}")
        self.stdout.write(f"Minimum clear observations per pixel: {min_observations}")
