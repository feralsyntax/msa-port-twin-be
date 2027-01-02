"""Train and evaluate the Harbour FNO experiment.

The shallow-water scenarios are the supervised learning source. The other
assembled products are inventoried and validated as supporting context; they
are deliberately not concatenated into the baseline model inputs.
"""

import argparse
import json
import logging
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from port_twin_app.services.marine_ai.harbour_evaluation import (  # noqa: E402
    evaluate_autoregressive,
    load_harbour_checkpoint,
)
from port_twin_app.services.marine_ai.harbour_preparation import (  # noqa: E402
    prepare_harbour_dataset,
)
from port_twin_app.services.marine_ai.harbour_training import (  # noqa: E402
    HarbourTrainingConfig,
    train_harbour_model,
)

logger = logging.getLogger("harbour_fno")

PRODUCTS = {
    "hydrodynamic_scenarios": {
        "filename": "marine_shallow_water_scenarios.nc",
        "role": "Sole supervised source for training, validation and testing.",
        "required_variables": (
            "water_level_m",
            "current_u_ms",
            "current_v_ms",
            "bathymetry_m",
            "water_mask",
        ),
    },
    "static_spatial": {
        "filename": "marine_static_spatial.nc",
        "role": (
            "Independent static-grid, bathymetry and water-mask consistency "
            "checks; not additional model input channels."
        ),
        "required_variables": [
            "bathymetry_m",
            "connected_computational_water_mask",
            "elevation_m",
        ],
    },
    "wind_daily": {
        "filename": "marine_era5_daily.nc",
        "role": (
            "External regional wind-forcing context. Calendar dates cannot "
            "be aligned to elapsed-time simulation scenarios."
        ),
        "required_variables": ("u10", "v10"),
    },
    "ocean_daily": {
        "filename": "marine_glorys_daily.nc",
        "role": (
            "External regional hydrodynamic context; not event-matched "
            "validation because grids and time semantics differ."
        ),
        "required_variables": ("zos", "uo", "vo"),
    },
    "ocean_hourly": {
        "filename": "marine_glorys_hourly.nc",
        "role": (
            "Higher-frequency regional hydrodynamic context; not "
            "event-matched validation."
        ),
        "required_variables": ("zos", "uo", "vo"),
    },
    "optical_quarterly": {
        "filename": "marine_landsat_quarterly.nc",
        "role": (
            "Independent optical and observation-coverage context. Its "
            "quarterly 30 m grids are not baseline FNO inputs."
        ),
        "required_variables": (),
    },
    "tide_gauge": {
        "filename": "marine_uhslc_observations.nc",
        "role": (
            "Independent point sea-level context. Temporal and vertical "
            "datum compatibility with simulations is not established."
        ),
        "required_variables": ("sea_level",),
    },
}

LIMITATIONS = [
    "Only the shallow-water scenario product supplies supervised labels. "
    "These are simulated states, not observations or independently verified "
    "ground truth.",
    "The scenario timestamps represent elapsed seconds from independent "
    "scenario starts, not calendar timestamps. ERA5, GLORYS and UHSLC "
    "therefore cannot provide event-matched validation.",
    "ERA5 and GLORYS are regional products whose grids do not resolve "
    "harbour-scale hydrodynamic features.",
    "The UHSLC tide-gauge series contains substantial missing periods, and "
    "compatibility of its station tide-staff zero with the model vertical "
    "reference has not been established.",
    "Landsat reflectance scaling provenance requires confirmation. The "
    "quarterly composites have different native grids and cadence.",
    "The shallow-water simulations have not been independently validated "
    "against measured harbour hydrodynamics.",
    "Training uses teacher-forced one-step transitions, whereas evaluation "
    "uses a 12-step autoregressive rollout. Error accumulation is therefore "
    "part of the evaluation.",
    "Results measure generalisation across the held-out westward-wind "
    "scenarios, not operational reliability, navigational suitability or "
    "real-world predictive accuracy.",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and evaluate the Harbour FNO experiment."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing assembly_manifest.json and the seven "
            "assembled products. Defaults to the local assembled-data "
            "directory, or auto-discovery under /kaggle/input."
        ),
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional explicit shallow-water scenario NetCDF path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Experiment output directory. Defaults to /kaggle/working on Kaggle.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--metrics", type=Path, default=None)

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--modes-x", type=int, default=8)
    parser.add_argument("--modes-y", type=int, default=8)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--padding", type=int, default=8)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def resolve_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(requested)


def _find_manifest(data_dir):
    """Resolve a manifest without depending on original source archives."""
    if data_dir is not None:
        candidates = [
            data_dir / "assembly_manifest.json",
            data_dir / "assembled" / "assembly_manifest.json",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        matches = list(data_dir.rglob("assembly_manifest.json"))
        if matches:
            return matches[0]
        raise FileNotFoundError(f"No assembly_manifest.json found under {data_dir}")

    local_manifest = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "marine"
        / "assembled"
        / "assembly_manifest.json"
    )
    if local_manifest.is_file():
        return local_manifest

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        matches = list(kaggle_input.rglob("assembly_manifest.json"))
        if matches:
            return matches[0]

    raise FileNotFoundError(
        "Could not locate assembly_manifest.json. Supply --data-dir."
    )


def _manifest_product_records(manifest):
    products = manifest.get("assembly_products")

    if isinstance(products, dict):
        return products

    if isinstance(products, list):
        records = {}
        for item in products:
            if isinstance(item, dict):
                key = (
                    item.get("id")
                    or item.get("name")
                    or item.get("product")
                    or item.get("key")
                )
                if key:
                    records[str(key)] = item
        return records

    raise ValueError("Manifest has no usable assembly_products section.")


def _resolve_product_path(manifest_path, record, filename):
    raw_path = None
    if isinstance(record, dict):
        raw_path = (
            record.get("path") or record.get("relative_path") or record.get("file")
        )

    candidates = []
    if raw_path:
        supplied = Path(raw_path)
        candidates.append(
            supplied if supplied.is_absolute() else manifest_path.parent / supplied
        )

    candidates.append(manifest_path.parent / filename)

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    # Kaggle datasets sometimes retain an extra directory level.
    matches = list(manifest_path.parent.rglob(filename))
    if matches:
        return matches[0].resolve()

    raise FileNotFoundError(
        f"Manifest product {filename!r} was not found. "
        f"Checked its manifest path and directories under "
        f"{manifest_path.parent}."
    )


def _portable_path(path, base_dir):
    """Represent a resolved path relative to a stable directory."""
    import os

    return Path(
        os.path.relpath(
            Path(path).resolve(),
            Path(base_dir).resolve(),
        )
    ).as_posix()


def _extract_crs(dataset):
    """Extract a CRS identifier from declared NetCDF metadata."""
    candidates = (
        "horizontal_crs",
        "projected_crs",
        "grid_crs",
        "crs",
    )

    for attribute in candidates:
        value = dataset.attrs.get(attribute)
        if value:
            match = re.search(r"EPSG\s*:\s*(\d+)", str(value), re.IGNORECASE)
            if match:
                return {
                    "identifier": f"EPSG:{match.group(1)}",
                    "source": f"global_attribute:{attribute}",
                }

    for variable_name, variable in dataset.variables.items():
        mapping_name = variable.attrs.get("grid_mapping")
        mapping_names = [mapping_name] if mapping_name else []
        if variable_name == "spatial_ref":
            mapping_names.append(variable_name)

        for mapping in mapping_names:
            if mapping not in dataset.variables:
                continue

            mapping_variable = dataset[mapping]
            for attribute in ("crs_wkt", "spatial_ref"):
                value = mapping_variable.attrs.get(attribute)
                if not value:
                    continue

                match = re.search(
                    r'ID\["EPSG"\s*,\s*(\d+)\]',
                    str(value),
                    re.IGNORECASE,
                )
                if match:
                    return {
                        "identifier": f"EPSG:{match.group(1)}",
                        "source": f"variable:{mapping}.{attribute}",
                    }

    return None


def _inspect_netcdf(path, required_variables):
    """Read a product's root schema and return compact metadata."""
    import xarray as xr

    with xr.open_dataset(path) as dataset:
        variables = sorted(dataset.data_vars)
        missing = sorted(set(required_variables) - set(variables))
        if missing:
            raise ValueError(f"{path.name} is missing required variables: {missing}")

        return {
            "dimensions": {name: int(size) for name, size in dataset.sizes.items()},
            "variables": variables,
            "crs": _extract_crs(dataset),
            "attributes": {
                key: str(dataset.attrs[key])
                for key in (
                    "title",
                    "institution",
                    "source",
                    "grid_mapping",
                    "time_semantics",
                )
                if key in dataset.attrs
            },
        }


def _inspect_landsat(path):
    """Inspect the two grouped Landsat products without flattening them."""
    import h5py

    groups = {}
    with h5py.File(path, "r") as dataset:
        for group_name in ("approaches", "port_operations"):
            if group_name not in dataset:
                raise ValueError(f"{path.name} is missing NetCDF group {group_name!r}.")
            group = dataset[group_name]
            variables = sorted(group.keys())
            if "surface_reflectance" not in variables:
                raise ValueError(
                    f"Landsat group {group_name!r} has no surface_reflectance variable."
                )
            groups[group_name] = {
                "variables": variables,
                "dimensions": {
                    name: int(size)
                    for name, size in group.attrs.items()
                    if name in ("time", "band", "y", "x")
                    and isinstance(size, (int, float))
                },
            }
    return {"groups": groups, "format": "grouped NetCDF/HDF5"}


def inspect_assembled_products(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = _manifest_product_records(manifest)

    inventory = {
        "manifest": _portable_path(manifest_path, manifest_path.parent),
        "manifest_status": manifest.get("status"),
        "assembly_validation": manifest.get("validation", {}),
        "products": {},
    }

    resolved = {}
    for product_key, specification in PRODUCTS.items():
        record = records.get(product_key)
        if record is None:
            # Match by expected filename when manifest keys differ.
            record = next(
                (
                    item
                    for item in records.values()
                    if isinstance(item, dict)
                    and Path(
                        item.get("path")
                        or item.get("relative_path")
                        or item.get("file")
                        or ""
                    ).name
                    == specification["filename"]
                ),
                None,
            )
        if record is None:
            raise ValueError(
                f"Manifest does not describe required product "
                f"{product_key!r} ({specification['filename']})."
            )

        path = _resolve_product_path(manifest_path, record, specification["filename"])
        if product_key == "optical_quarterly":
            schema = _inspect_landsat(path)
        else:
            schema = _inspect_netcdf(path, specification["required_variables"])

        resolved[product_key] = path
        inventory["products"][product_key] = {
            "filename": path.name,
            "path": _portable_path(path, manifest_path.parent),
            "size_bytes": path.stat().st_size,
            "role": specification["role"],
            "schema": schema,
            "validation": "passed",
        }

    inventory["product_count"] = len(inventory["products"])
    if inventory["product_count"] != 7:
        raise ValueError(
            f"Expected seven assembled products; found {inventory['product_count']}."
        )

    _check_static_scenario_compatibility(
        resolved["static_spatial"],
        resolved["hydrodynamic_scenarios"],
        inventory,
    )
    return inventory, resolved


def _check_static_scenario_compatibility(static_path, scenario_path, inventory):
    """Check shared grid and static fields where matching variables exist."""
    import numpy as np
    import xarray as xr

    checks = {
        "easting_coordinates_match": None,
        "northing_coordinates_match": None,
        "bathymetry_matches": None,
        "water_mask_matches": None,
    }

    with (
        xr.open_dataset(static_path) as static,
        xr.open_dataset(scenario_path) as scenarios,
    ):
        for coordinate in ("easting", "northing"):
            if coordinate in static and coordinate in scenarios:
                checks[f"{coordinate}_coordinates_match"] = bool(
                    np.array_equal(
                        static[coordinate].values,
                        scenarios[coordinate].values,
                    )
                )

        static_bathy_name = next(
            (name for name in ("bathymetry", "bathymetry_m") if name in static),
            None,
        )
        if static_bathy_name and "bathymetry_m" in scenarios:
            static_bathy = static[static_bathy_name].values
            scenario_bathy = scenarios["bathymetry_m"].isel(scenario=0).values

            same_shape = static_bathy.shape == scenario_bathy.shape
            same_finite_values = same_shape and np.array_equal(
                static_bathy[np.isfinite(scenario_bathy)],
                scenario_bathy[np.isfinite(scenario_bathy)],
            )

            checks["bathymetry_matches"] = bool(same_finite_values)
            checks["scenario_bathymetry_finite_cells_within_static"] = bool(
                same_shape
                and np.all(~np.isfinite(scenario_bathy) | np.isfinite(static_bathy))
            )

        static_mask_name = next(
            (
                name
                for name in (
                    "connected_computational_water_mask",
                    "water_mask",
                )
                if name in static
            ),
            None,
        )
        if static_mask_name and "water_mask" in scenarios:
            static_mask = static[static_mask_name].values.astype(bool)
            scenario_mask = scenarios["water_mask"].isel(scenario=0).values.astype(bool)
            checks["water_mask_matches"] = bool(
                static_mask.shape == scenario_mask.shape
                and np.array_equal(static_mask, scenario_mask)
            )

    failed = [name for name, value in checks.items() if value is False]
    inventory["static_scenario_compatibility"] = {
        "checks": checks,
        "status": "failed"
        if failed
        else "passed_with_unavailable_checks"
        if any(value is None for value in checks.values())
        else "passed",
    }
    if failed:
        raise ValueError(
            "Static/scenario consistency checks failed: " + ", ".join(failed)
        )


def collect_runtime_info(device):
    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_count": torch.cuda.device_count(),
        "gpus": [],
    }
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            info["gpus"].append(
                {
                    "index": index,
                    "name": properties.name,
                    "total_memory_bytes": properties.total_memory,
                    "compute_capability": (f"{properties.major}.{properties.minor}"),
                }
            )
    return info


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, default=str),
        encoding="utf-8",
    )


def write_experiment_report(path, inventory, runtime, training, evaluation):
    overall = evaluation["overall"]
    lines = [
        "# Harbour FNO Training and Evaluation Report",
        "",
        f"- Generated: {datetime.now(timezone.utc).isoformat()}",
        f"- Model: `{training.get('model_version', 'harbour-fno-0.1.0')}`",
        f"- Device: `{runtime['device']}`",
        f"- Assembled products inventoried: {inventory['product_count']}",
        f"- Assembly validation: `{inventory.get('assembly_validation', {}).get('outcome', 'not recorded')}`",
        "",
        "## Experiment design",
        "",
        "The baseline uses 13 input channels and predicts water level and "
        "the two horizontal current components. The shallow-water scenario "
        "product supplies all supervised transitions. The other six products "
        "are inventoried as independent context and are not concatenated "
        "into the model input.",
        "",
        "| Split | Wind directions | Scenarios | Transitions |",
        "|---|---|---:|---:|",
        "| Training | Calm, eastward, northward | 12 | 144 |",
        "| Validation | Southward | 3 | 36 |",
        "| Testing | Westward | 3 | 36 |",
        "",
        "Splits are scenario-level, so transitions from a scenario do not "
        "cross split boundaries. Normalization is fitted on training data.",
        "",
        "## Training",
        "",
        f"- Best epoch: `{training.get('best_epoch')}`",
        f"- Best validation loss: `{training.get('best_validation_loss')}`",
        "",
        "Training uses teacher-forced one-step transitions.",
        "",
        "## Autoregressive test evaluation",
        "",
        "The test evaluation rolls each held-out scenario forward for 12 "
        "steps, feeding predictions back into subsequent steps.",
        "",
        "### Overall model metrics",
        "",
        "```json",
        json.dumps(overall.get("model", {}), indent=2, default=str),
        "```",
        "",
        "### Persistence baseline",
        "",
        "```json",
        json.dumps(overall.get("persistence", {}), indent=2, default=str),
        "```",
        "",
        "## Assembled product inventory",
        "",
        "| Product | File | Experiment role |",
        "|---|---|---|",
    ]
    for key, product in inventory["products"].items():
        lines.append(f"| `{key}` | `{product['filename']}` | {product['role']} |")

    lines.extend(
        [
            "",
            "## Limitations",
            "",
            *[f"- {limitation}" for limitation in LIMITATIONS],
            "",
            "The assembly manifest's validation result concerns dataset "
            "assembly, not predictive model validation.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("--epochs and --batch-size must be at least 1.")

    manifest_path = _find_manifest(args.data_dir)
    inventory, products = inspect_assembled_products(manifest_path)

    dataset_path = (
        args.dataset.resolve() if args.dataset else products["hydrodynamic_scenarios"]
    )
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Harbour scenario dataset not found: {dataset_path}")
    if dataset_path.resolve() != products["hydrodynamic_scenarios"]:
        logger.warning(
            "Explicit training dataset differs from the manifest's "
            "hydrodynamic_scenarios product: %s",
            dataset_path,
        )

    if args.output_dir:
        output_dir = args.output_dir
    elif Path("/kaggle/working").is_dir():
        output_dir = Path("/kaggle/working/harbour-fno")
    else:
        output_dir = PROJECT_ROOT / "artifacts" / "marine_ai" / "harbour-fno"

    checkpoint_path = args.checkpoint or (
        output_dir / "checkpoint" / "harbour-fno-best.pt"
    )
    metrics_path = args.metrics or (output_dir / "evaluation" / "metrics.json")
    history_path = output_dir / "evaluation" / "training_history.json"
    inventory_path = output_dir / "diagnostics" / "dataset_inventory.json"
    runtime_path = output_dir / "diagnostics" / "runtime.json"
    report_path = output_dir / "report" / "experiment_report.md"

    device = resolve_device(args.device)
    runtime = collect_runtime_info(device)

    write_json(inventory_path, inventory)
    write_json(runtime_path, runtime)

    logger.info("Using device: %s", device)
    logger.info("Using assembly manifest: %s", manifest_path)
    logger.info("Validated seven assembled products.")
    logger.info("Preparing supervised scenario data: %s", dataset_path)

    split = prepare_harbour_dataset(dataset_path)
    logger.info(
        "Prepared transitions: train=%d validation=%d test=%d",
        len(split.train),
        len(split.validation),
        len(split.test),
    )

    config = HarbourTrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.seed,
        width=args.width,
        modes_x=args.modes_x,
        modes_y=args.modes_y,
        layers=args.layers,
        padding=args.padding,
    )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Starting Harbour FNO training.")
    training_result = train_harbour_model(
        split=split,
        checkpoint_path=checkpoint_path,
        config=config,
        device=str(device),
    )

    model, normalization, checkpoint = load_harbour_checkpoint(
        checkpoint_path,
        device=str(device),
    )
    logger.info("Evaluating autoregressive 12-hour rollout.")
    evaluation = evaluate_autoregressive(
        model=model,
        split=split,
        normalization=normalization,
        device=str(device),
    )

    results = {
        "model_version": checkpoint["model_version"],
        "dataset": _portable_path(dataset_path, manifest_path.parent),
        "assembly_manifest": _portable_path(manifest_path, manifest_path.parent),
        "checkpoint": _portable_path(checkpoint_path, output_dir),
        "device": str(device),
        "training_config": vars(config),
        "training": training_result,
        "evaluation": evaluation,
        "dataset_inventory": _portable_path(inventory_path, output_dir),
        "runtime_diagnostics": _portable_path(runtime_path, output_dir),
        "limitations": LIMITATIONS,
    }
    write_json(metrics_path, results)

    history = training_result.get("history", checkpoint.get("history", []))
    write_json(history_path, history)

    write_experiment_report(
        report_path,
        inventory,
        runtime,
        training_result,
        evaluation,
    )

    logger.info("Checkpoint: %s", checkpoint_path)
    logger.info("Metrics: %s", metrics_path)
    logger.info("Training history: %s", history_path)
    logger.info("Dataset inventory: %s", inventory_path)
    logger.info("Runtime diagnostics: %s", runtime_path)
    logger.info("Experiment report: %s", report_path)
    logger.info(
        "Overall model metrics: %s",
        json.dumps(evaluation["overall"]["model"], indent=2),
    )
    logger.info(
        "Persistence baseline: %s",
        json.dumps(evaluation["overall"]["persistence"], indent=2),
    )


if __name__ == "__main__":
    main()
