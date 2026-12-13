"""Compare real-world marine FNO Experiments A and B by forecast lead."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from port_twin_app.services.marine_ai.model_b import (  # noqa: E402
    load_checkpoint as load_checkpoint_b,
)
from port_twin_app.services.marine_ai.model_real import (  # noqa: E402
    FORECAST_STEPS,
)
from port_twin_app.services.marine_ai.model_real import (  # noqa: E402
    load_checkpoint as load_checkpoint_a,
)
from port_twin_app.services.marine_ai.preparation_b import (  # noqa: E402
    prepare_marine_fno_b_dataset,
)
from port_twin_app.services.marine_ai.preparation_real import (  # noqa: E402
    prepare_marine_fno_real_dataset,
)

VARIABLES = ("zos", "uo", "vo")
BATCH_SIZE = 16


def validate_alignment(samples_a, samples_b):
    """Ensure both experiments use identical evaluation observations."""

    if len(samples_a) != len(samples_b):
        raise ValueError("Experiments have different test sample counts.")

    for index, (sample_a, sample_b) in enumerate(zip(samples_a, samples_b)):
        if sample_a.start_time != sample_b.start_time:
            raise ValueError(f"Test timestamps differ at index {index}.")

        if not np.allclose(
            sample_a.target,
            sample_b.target,
            rtol=0,
            atol=1e-7,
            equal_nan=True,
        ):
            raise ValueError(f"Test targets differ at index {index}.")

        if not np.array_equal(
            sample_a.inputs[3] > 0.5,
            sample_b.inputs[3] > 0.5,
        ):
            raise ValueError(f"Ocean masks differ at index {index}.")

        if not np.allclose(
            sample_a.inputs[4:6],
            sample_b.inputs[4:6],
            rtol=0,
            atol=1e-7,
        ):
            raise ValueError(
                f"Ocean masks or coordinate channels differ at index {index}."
            )

        if not np.allclose(
            sample_a.inputs[:3],
            sample_b.inputs[:3],
            rtol=0,
            atol=1e-7,
        ):
            raise ValueError(f"Initial Copernicus fields differ at index {index}.")

    return True


def predict(model, samples, checkpoint, device, batch_size):
    """Run inference and return predictions in physical units."""

    input_mean = checkpoint["input_mean"].to(device)
    input_std = checkpoint["input_std"].to(device)
    target_mean = checkpoint["target_mean"].to(device)
    target_std = checkpoint["target_std"].to(device)

    predictions = []
    model.eval()

    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]

            inputs = torch.from_numpy(np.stack([sample.inputs for sample in batch])).to(
                device
            )

            normalized_inputs = (inputs - input_mean) / input_std
            normalized_predictions = model(normalized_inputs)

            physical_predictions = normalized_predictions * target_std + target_mean

            if not torch.isfinite(physical_predictions).all():
                raise ValueError("Model produced non-finite predictions.")

            predictions.append(physical_predictions.cpu().numpy())

    return np.concatenate(predictions, axis=0)


def calculate_metrics(predictions, targets, masks):
    """Calculate MAE and RMSE per forecast day and output variable."""

    rows = []

    for day in range(FORECAST_STEPS):
        for channel, variable in enumerate(VARIABLES):
            errors = predictions[:, day, channel] - targets[:, day, channel]

            selected = errors[:, masks]

            if selected.size == 0 or not np.isfinite(selected).all():
                raise ValueError(
                    f"Invalid evaluation errors for {variable}, day {day + 1}."
                )

            rows.append(
                {
                    "forecast_day": day + 1,
                    "variable": variable,
                    "mae": float(np.mean(np.abs(selected))),
                    "rmse": float(np.sqrt(np.mean(selected**2))),
                }
            )

    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Compare real-world FNO Experiments A and B."
    )
    parser.add_argument(
        "--copernicus-manifest",
        default="data/raw/copernicus/mombasa_reanalysis_2020_2025_manifest.csv",
    )
    parser.add_argument(
        "--era5-manifest",
        default="data/raw/era5_daily_wind/download_manifest.csv",
    )
    parser.add_argument(
        "--bathymetry",
        default="data/raw/gebco/gebco_2026_mombasa_extended.nc",
    )
    parser.add_argument(
        "--checkpoint-a",
        default="artifacts/experiments/experiment_a/marine_fno_real.pt",
    )
    parser.add_argument(
        "--checkpoint-b",
        default="artifacts/experiments/experiment_b/marine_fno_b.pt",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/experiments/experiment_comparison",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation device: {device}")

    print("Preparing Experiment A test dataset...")
    dataset_a = prepare_marine_fno_real_dataset(manifest_path=args.copernicus_manifest)

    print("Preparing Experiment B test dataset...")
    dataset_b = prepare_marine_fno_b_dataset(
        copernicus_manifest_path=args.copernicus_manifest,
        era5_manifest_path=args.era5_manifest,
        bathymetry_path=args.bathymetry,
    )

    samples_a = dataset_a.test
    samples_b = dataset_b.test

    if len(samples_a) != 359:
        raise ValueError(f"Expected 359 test samples, received {len(samples_a)}.")

    validate_alignment(samples_a, samples_b)
    print(f"Verified {len(samples_a)} aligned test windows.")

    print("Loading Experiment A checkpoint...")
    model_a, checkpoint_a = load_checkpoint_a(
        args.checkpoint_a,
        device=str(device),
    )

    print("Loading Experiment B checkpoint...")
    model_b, checkpoint_b = load_checkpoint_b(
        args.checkpoint_b,
        device=str(device),
    )

    for name, checkpoint in (
        ("A", checkpoint_a),
        ("B", checkpoint_b),
    ):
        required = (
            "input_mean",
            "input_std",
            "target_mean",
            "target_std",
        )
        if any(checkpoint.get(key) is None for key in required):
            raise ValueError(
                f"Experiment {name} checkpoint is missing normalization statistics."
            )

    print("Generating Experiment A forecasts...")
    predictions_a = predict(model_a, samples_a, checkpoint_a, device, args.batch_size)

    print("Generating Experiment B forecasts...")
    predictions_b = predict(model_b, samples_b, checkpoint_b, device, args.batch_size)

    targets = np.stack([sample.target for sample in samples_a])
    masks = np.stack([sample.inputs[3] > 0.5 for sample in samples_a])

    for index, mask in enumerate(masks):
        if not np.array_equal(mask, masks[0]):
            raise ValueError(f"Ocean mask changes at test sample {index}.")

        if not np.isfinite(targets[index, :, :, mask]).all():
            raise ValueError(
                f"Test targets contain invalid ocean values at sample {index}."
            )

        if np.isfinite(targets[index, :, :, ~mask]).any():
            raise ValueError(f"Land targets must be NaN at test sample {index}.")

    # Persistence repeats the initial Copernicus state for all six days.
    persistence = np.repeat(
        np.stack([sample.inputs[:3] for sample in samples_a])[:, None],
        FORECAST_STEPS,
        axis=1,
    )

    metrics_a = calculate_metrics(predictions_a, targets, masks[0])
    metrics_b = calculate_metrics(predictions_b, targets, masks[0])
    metrics_p = calculate_metrics(persistence, targets, masks[0])

    rows = []

    for metric_a, metric_b, metric_p in zip(metrics_a, metrics_b, metrics_p):
        row = {
            "forecast_day": metric_a["forecast_day"],
            "variable": metric_a["variable"],
            "a_mae": metric_a["mae"],
            "a_rmse": metric_a["rmse"],
            "b_mae": metric_b["mae"],
            "b_rmse": metric_b["rmse"],
            "persistence_mae": metric_p["mae"],
            "persistence_rmse": metric_p["rmse"],
            "a_rmse_improvement_pct": (1 - metric_a["rmse"] / metric_p["rmse"]) * 100,
            "b_rmse_improvement_pct": (1 - metric_b["rmse"] / metric_p["rmse"]) * 100,
        }

        if metric_a["rmse"] < metric_b["rmse"]:
            row["better_fno"] = "A"
        elif metric_b["rmse"] < metric_a["rmse"]:
            row["better_fno"] = "B"
        else:
            row["better_fno"] = "Tie"

        rows.append(row)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "lead_time_comparison.csv"
    json_path = output_dir / "lead_time_comparison.json"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    result = {
        "evaluation": "real-world-fno-six-day-lead-time-comparison",
        "samples_evaluated": len(samples_a),
        "forecast_steps": FORECAST_STEPS,
        "variables": list(VARIABLES),
        "device": str(device),
        "models": {
            "experiment_a": checkpoint_a["model_version"],
            "experiment_b": checkpoint_b["model_version"],
            "baseline": "persistence",
        },
        "method": {
            "test_period": "2025",
            "ocean_cells_only": True,
            "same_test_windows": True,
            "persistence": "Repeat initial Copernicus state for six days.",
            "metrics": "MAE and RMSE in physical units.",
        },
        "lead_time_metrics": rows,
    }

    json_path.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print("\nLead-time RMSE comparison")
    print("-" * 90)

    for row in rows:
        print(
            f"Day {row['forecast_day']} | {row['variable']:>3} | "
            f"A: {row['a_rmse']:.6f} | "
            f"B: {row['b_rmse']:.6f} | "
            f"Persistence: {row['persistence_rmse']:.6f} | "
            f"Better FNO: {row['better_fno']}"
        )

    print(f"\nCSV:  {csv_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
