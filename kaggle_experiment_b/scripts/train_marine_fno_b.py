"""Train the real-data marine FNO Experiment B model."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402

from port_twin_app.services.marine_ai.model_b import (  # noqa: E402
    MarineFNOB,
    load_checkpoint,
)
from port_twin_app.services.marine_ai.preparation_b import (  # noqa: E402
    prepare_marine_fno_b_dataset,
)
from port_twin_app.services.marine_ai.training_b import (  # noqa: E402
    TrainingBConfig,
    train_model_b,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train real-data marine FNO Experiment B."
    )

    parser.add_argument(
        "--copernicus-manifest",
        type=Path,
        default=Path("data/raw/copernicus/mombasa_reanalysis_2020_2025_manifest.csv"),
    )
    parser.add_argument(
        "--era5-manifest",
        type=Path,
        default=Path("data/raw/era5_daily_wind/download_manifest.csv"),
    )
    parser.add_argument(
        "--bathymetry",
        type=Path,
        default=Path("data/raw/gebco/gebco_2026_mombasa_extended.nc"),
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/marine_fno_b.pt"),
    )
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def main():
    args = parse_args()

    print("Preparing Experiment B dataset...")

    dataset = prepare_marine_fno_b_dataset(
        copernicus_manifest_path=args.copernicus_manifest,
        era5_manifest_path=args.era5_manifest,
        bathymetry_path=args.bathymetry,
        project_root=PROJECT_ROOT,
    )

    print(f"Total samples:      {dataset.total_samples}")
    print(f"Training samples:   {len(dataset.train)}")
    print(f"Validation samples: {len(dataset.validation)}")
    print(f"Test samples:       {len(dataset.test)}")
    print("Test samples will not be used for training or model selection.")

    expected_counts = (1455, 360, 359)
    actual_counts = (
        len(dataset.train),
        len(dataset.validation),
        len(dataset.test),
    )

    if actual_counts != expected_counts:
        raise ValueError(
            f"Unexpected dataset partition counts: {actual_counts}; "
            f"expected {expected_counts}."
        )

    # Seed before model construction for reproducible initial weights.
    torch.manual_seed(args.seed)
    model = MarineFNOB()

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    config = TrainingBConfig(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        device=args.device,
        checkpoint_path=str(args.checkpoint),
        seed=args.seed,
    )

    print("\nStarting Experiment B training...")
    print(f"Device: {config.device}")
    print(f"Epochs: {config.epochs}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Batch size: {config.batch_size}")
    print(f"Seed: {config.seed}")
    print(f"Checkpoint: {config.checkpoint_path}")

    result = train_model_b(
        model=model,
        dataset=dataset,
        config=config,
    )

    print("\nTraining completed.")
    print(f"Model version: {result.model_version}")
    print(f"Epochs completed: {result.epochs_completed}")
    print(f"Best epoch: {result.best_epoch}")
    print(f"Best validation loss: {result.best_validation_loss:.8f}")

    print("\nEpoch loss history:")
    print("Epoch | Training loss | Validation loss")

    for index in range(result.epochs_completed):
        print(
            f"{index + 1:5d} | "
            f"{result.training_losses[index]:13.6f} | "
            f"{result.validation_losses[index]:15.6f}"
        )

    # Verify that the saved best checkpoint can be loaded.
    loaded_model, checkpoint = load_checkpoint(
        result.checkpoint_path,
        device=config.device,
    )

    print("\nCheckpoint verification:")
    print(f"Loaded model: {type(loaded_model).__name__}")
    print(f"Checkpoint model version: {checkpoint['model_version']}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Checkpoint exists: {Path(result.checkpoint_path).is_file()}")

    print("\nPASS")


if __name__ == "__main__":
    main()
