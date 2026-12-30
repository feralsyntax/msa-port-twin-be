"""Train and evaluate the Harbour FNO model."""

import argparse
import json
import logging
import sys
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
    DEFAULT_DATASET_PATH,
    prepare_harbour_dataset,
)
from port_twin_app.services.marine_ai.harbour_training import (  # noqa: E402
    HarbourTrainingConfig,
    train_harbour_model,
)

logger = logging.getLogger("harbour_fno")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and evaluate the Harbour FNO model."
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the assembled harbour NetCDF dataset.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/marine_ai/harbour-fno-0.1.0.pt"),
        help="Output path for the best model checkpoint.",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("artifacts/marine_ai/harbour-fno-0.1.0-evaluation.json"),
        help="Output path for evaluation metrics.",
    )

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


def main():
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if not args.dataset.is_file():
        raise FileNotFoundError(f"Harbour dataset not found: {args.dataset}")

    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")

    device = resolve_device(args.device)

    logger.info("Using device: %s", device)
    logger.info("Preparing dataset: %s", args.dataset)

    split = prepare_harbour_dataset(args.dataset)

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

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Starting Harbour FNO training.")

    training_result = train_harbour_model(
        split=split,
        checkpoint_path=args.checkpoint,
        config=config,
        device=str(device),
    )

    logger.info(
        "Training complete. Best epoch: %s; validation loss: %.8f",
        training_result["best_epoch"],
        training_result["best_validation_loss"],
    )

    model, normalization, checkpoint = load_harbour_checkpoint(
        args.checkpoint,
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
        "dataset": str(args.dataset),
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "training": training_result,
        "evaluation": evaluation,
    }

    with args.metrics.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    logger.info("Evaluation saved to: %s", args.metrics)

    logger.info("Overall test metrics:")
    logger.info(
        "Model: %s",
        json.dumps(evaluation["overall"]["model"], indent=2),
    )
    logger.info(
        "Persistence: %s",
        json.dumps(evaluation["overall"]["persistence"], indent=2),
    )


if __name__ == "__main__":
    main()
