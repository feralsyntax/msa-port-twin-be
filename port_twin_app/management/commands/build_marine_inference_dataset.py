import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import xarray as xr
from django.core.management.base import BaseCommand, CommandError

from port_twin_app.services.marine_data.normalization import (
    normalize_copernicus_dataset,
)


class Command(BaseCommand):
    help = (
        "Build a consolidated historical Copernicus NetCDF dataset "
        "for marine FNO inference."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--source-dir",
            default="data/raw/copernicus",
        )
        parser.add_argument(
            "--output",
            default="data/processed/marine/offshore_inference_dataset.nc",
        )

    def handle(self, *args, **options):
        source_dir = Path(options["source_dir"])
        output_path = Path(options["output"])

        files = sorted(source_dir.glob("copernicus_*.nc"))

        if not files:
            raise CommandError(f"No monthly Copernicus files found in {source_dir}.")

        datasets = []
        reference_coordinates = None
        source_metadata = None

        try:
            for index, path in enumerate(files, start=1):
                self.stdout.write(f"Validating {index}/{len(files)}: {path.name}")

                with xr.open_dataset(path) as source:
                    dataset = source.load()

                # Validate variables, units, dimensions, depth and missing-data masks.
                normalize_copernicus_dataset(dataset)

                coordinates = {
                    name: np.asarray(dataset[name].values)
                    for name in ("latitude", "longitude", "depth")
                }

                if reference_coordinates is None:
                    reference_coordinates = coordinates

                    source_metadata = {
                        "provider": "Copernicus Marine",
                        "dataset_id": dataset.attrs.get(
                            "source",
                            "MERCATOR GLORYS12V1",
                        ),
                        "dataset_version": "GLORYS12V1",
                        "source_version": dataset.attrs.get(
                            "copernicusmarine_version",
                            "unknown",
                        ),
                    }
                else:
                    for name, values in coordinates.items():
                        if not np.array_equal(
                            values,
                            reference_coordinates[name],
                        ):
                            raise CommandError(
                                f"{path.name} has inconsistent {name} coordinates."
                            )

                datasets.append(dataset)

            combined = xr.concat(
                datasets,
                dim="time",
                data_vars="all",
                coords="minimal",
                compat="equals",
                combine_attrs="override",
            )

            combined = combined.sortby("time")

            times = np.asarray(combined.time.values)

            if times.size == 0:
                raise CommandError("The combined dataset contains no timestamps.")

            if np.isnat(times).any():
                raise CommandError("The combined dataset contains invalid timestamps.")

            # Check every duplicate timestamp before removing anything.
            unique_times, first_indices, counts = np.unique(
                times,
                return_index=True,
                return_counts=True,
            )

            duplicate_times = unique_times[counts > 1]

            if duplicate_times.size:
                self.stdout.write(
                    f"Checking {duplicate_times.size} duplicated timestamps..."
                )

                for timestamp in duplicate_times:
                    matching_indices = np.flatnonzero(times == timestamp)
                    reference_index = matching_indices[0]

                    for variable in ("zos", "uo", "vo"):
                        reference_values = np.asarray(
                            combined[variable].isel(time=reference_index).values
                        )

                        for duplicate_index in matching_indices[1:]:
                            duplicate_values = np.asarray(
                                combined[variable].isel(time=duplicate_index).values
                            )

                            if not np.array_equal(
                                reference_values,
                                duplicate_values,
                                equal_nan=True,
                            ):
                                raise CommandError(
                                    "Conflicting duplicate observations found: "
                                    f"timestamp={timestamp}, variable={variable}. "
                                    "Resolve the source data before building the dataset."
                                )

                # All duplicate observations are identical. Keep their first occurrence.
                keep_indices = np.sort(first_indices)
                removed_count = times.size - keep_indices.size

                combined = combined.isel(time=keep_indices)
                times = np.asarray(combined.time.values)

                self.stdout.write(
                    self.style.SUCCESS(
                        f"Removed {removed_count} identical duplicate observations."
                    )
                )

            # The source archive is expected to contain uninterrupted daily data.
            if times.size > 1:
                differences = np.diff(times)

                if not np.all(differences == np.timedelta64(1, "D")):
                    raise CommandError(
                        "The combined dataset has missing or non-daily timestamps. "
                        "Resolve the source archive before building inference data."
                    )

            # Validate the combined dataset too, not just its individual files.
            normalize_copernicus_dataset(combined)

            combined.attrs.update(
                {
                    "title": "Mombasa offshore historical marine inference dataset",
                    "provider": "Copernicus Marine",
                    "dataset_id": source_metadata["dataset_id"],
                    "dataset_version": source_metadata["dataset_version"],
                    "source_version": source_metadata["source_version"],
                    "data_mode": "historical_reanalysis",
                    "time_coverage_start": str(times[0]),
                    "time_coverage_end": str(times[-1]),
                    "source_file_count": len(files),
                }
            )

            output_path.parent.mkdir(parents=True, exist_ok=True)

            temporary_path = output_path.with_name(f".{output_path.name}.tmp")

            try:
                combined.to_netcdf(
                    temporary_path,
                    engine="netcdf4",
                    encoding={
                        variable: {
                            "zlib": True,
                            "complevel": 4,
                        }
                        for variable in ("zos", "uo", "vo")
                    },
                )

                temporary_path.replace(output_path)
            finally:
                if temporary_path.exists():
                    temporary_path.unlink()

            # Do not fabricate retrieved_at. We know when the archive was
            # assembled, not necessarily when each original source file
            # was downloaded.
            provenance = {
                **source_metadata,
                "data_mode": "historical_reanalysis",
                "assembled_at": datetime.now(UTC).isoformat(),
                "start_time": str(times[0]),
                "end_time": str(times[-1]),
                "observation_count": int(times.size),
                "source_file_count": len(files),
                "source_files": [path.name for path in files],
                "file_path": str(output_path),
                "variables": ["zos", "uo", "vo"],
                "depth_m": float(reference_coordinates["depth"][0]),
            }

            provenance_path = output_path.with_suffix(".provenance.json")
            temporary_provenance = provenance_path.with_name(
                f".{provenance_path.name}.tmp"
            )

            try:
                temporary_provenance.write_text(
                    json.dumps(provenance, indent=2),
                    encoding="utf-8",
                )
                temporary_provenance.replace(provenance_path)
            finally:
                if temporary_provenance.exists():
                    temporary_provenance.unlink()

        except CommandError:
            raise
        except Exception as exc:
            raise CommandError(
                f"Could not build marine inference dataset: {exc}"
            ) from exc
        finally:
            for dataset in datasets:
                dataset.close()

        self.stdout.write(
            self.style.SUCCESS(
                f"Built {output_path}: "
                f"{len(files)} files, "
                f"{times.size} daily observations, "
                f"{times[0]} to {times[-1]}"
            )
        )
        self.stdout.write(f"Provenance: {provenance_path}")
