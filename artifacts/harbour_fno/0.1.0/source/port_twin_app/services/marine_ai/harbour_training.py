"""Training utilities for the Harbour FNO."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .harbour_model import (
    INPUT_CHANNELS,
    MODEL_VERSION,
    OUTPUT_CHANNELS,
    HarbourFNO,
)
from .harbour_preparation import HarbourDatasetSplit, HarbourTransition


@dataclass
class HarbourTrainingConfig:
    epochs: int = 100
    batch_size: int = 4
    learning_rate: float = 1e-3
    weight_decay: float = 1e-6
    patience: int = 15
    seed: int = 42
    width: int = 24
    modes_x: int = 8
    modes_y: int = 8
    layers: int = 4
    padding: int = 8
    num_workers: int = 0


@dataclass
class Normalization:
    input_mean: np.ndarray
    input_std: np.ndarray
    target_mean: np.ndarray
    target_std: np.ndarray

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "input_mean": self.input_mean.reshape(-1).tolist(),
            "input_std": self.input_std.reshape(-1).tolist(),
            "target_mean": self.target_mean.reshape(-1).tolist(),
            "target_std": self.target_std.reshape(-1).tolist(),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Normalization":
        return cls(
            input_mean=np.asarray(value["input_mean"], dtype=np.float32).reshape(
                1, INPUT_CHANNELS, 1, 1
            ),
            input_std=np.asarray(value["input_std"], dtype=np.float32).reshape(
                1, INPUT_CHANNELS, 1, 1
            ),
            target_mean=np.asarray(value["target_mean"], dtype=np.float32).reshape(
                1, OUTPUT_CHANNELS, 1, 1
            ),
            target_std=np.asarray(value["target_std"], dtype=np.float32).reshape(
                1, OUTPUT_CHANNELS, 1, 1
            ),
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_normalization(
    transitions: list[HarbourTransition],
) -> Normalization:
    """Fit per-channel statistics using only wet cells in training data."""

    if not transitions:
        raise ValueError("Cannot fit normalization on an empty dataset.")

    input_values = [[] for _ in range(INPUT_CHANNELS)]
    target_values = [[] for _ in range(OUTPUT_CHANNELS)]

    for sample in transitions:
        mask = sample.water_mask.astype(bool)

        for channel in range(INPUT_CHANNELS):
            values = sample.inputs[channel][mask]
            if values.size:
                input_values[channel].append(values.astype(np.float64))

        for channel in range(OUTPUT_CHANNELS):
            values = sample.target[channel][mask]
            if values.size:
                target_values[channel].append(values.astype(np.float64))

    def statistics(values_by_channel: list[list[np.ndarray]]) -> tuple:
        means, stds = [], []
        for channel_values in values_by_channel:
            if not channel_values:
                means.append(0.0)
                stds.append(1.0)
                continue

            values = np.concatenate(channel_values)
            mean = float(np.mean(values))
            std = float(np.std(values))
            means.append(mean)
            # Constant channels remain valid and are not amplified.
            stds.append(std if std > 1e-8 else 1.0)

        return (
            np.asarray(means, dtype=np.float32),
            np.asarray(stds, dtype=np.float32),
        )

    input_mean, input_std = statistics(input_values)
    target_mean, target_std = statistics(target_values)

    return Normalization(
        input_mean=input_mean.reshape(1, INPUT_CHANNELS, 1, 1),
        input_std=input_std.reshape(1, INPUT_CHANNELS, 1, 1),
        target_mean=target_mean.reshape(1, OUTPUT_CHANNELS, 1, 1),
        target_std=target_std.reshape(1, OUTPUT_CHANNELS, 1, 1),
    )


def normalize_inputs(
    values: torch.Tensor,
    normalization: Normalization,
) -> torch.Tensor:
    mean = torch.as_tensor(normalization.input_mean, device=values.device)
    std = torch.as_tensor(normalization.input_std, device=values.device)
    normalized = (values - mean) / std

    # Land cells are excluded from the loss and kept neutral in the input.
    mask = values[:, 4:5] > 0.5
    return normalized * mask


def normalize_targets(
    values: torch.Tensor,
    normalization: Normalization,
) -> torch.Tensor:
    mean = torch.as_tensor(normalization.target_mean, device=values.device)
    std = torch.as_tensor(normalization.target_std, device=values.device)
    return (values - mean) / std


def denormalize_targets(
    values: torch.Tensor,
    normalization: Normalization,
) -> torch.Tensor:
    mean = torch.as_tensor(normalization.target_mean, device=values.device)
    std = torch.as_tensor(normalization.target_std, device=values.device)
    return values * std + mean


class HarbourTransitionDataset(Dataset):
    def __init__(
        self,
        transitions: list[HarbourTransition],
        normalization: Normalization,
    ) -> None:
        self.transitions = transitions
        self.normalization = normalization

    def __len__(self) -> int:
        return len(self.transitions)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.transitions[index]

        inputs = torch.from_numpy(sample.inputs.copy()).unsqueeze(0)
        target = torch.from_numpy(sample.target.copy()).unsqueeze(0)
        mask = (
            torch.from_numpy(sample.water_mask.astype(np.float32))
            .unsqueeze(0)
            .unsqueeze(0)
        )

        inputs = normalize_inputs(inputs, self.normalization)[0]
        target = normalize_targets(target, self.normalization)[0]

        return {
            "inputs": inputs,
            "target": target,
            "mask": mask[0],
        }


def masked_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Equal-weight average of the three channel MSEs over wet cells."""

    if prediction.shape != target.shape:
        raise ValueError("Prediction and target shapes do not match.")

    expanded_mask = mask.expand(-1, prediction.shape[1], -1, -1)
    denominator = expanded_mask.sum()

    if denominator.item() == 0:
        raise ValueError("Loss mask contains no water cells.")

    squared_error = (prediction - target).square() * expanded_mask
    per_channel = squared_error.sum(dim=(0, 2, 3)) / mask.sum(dim=(0, 2, 3)).clamp_min(
        1.0
    )

    return per_channel.mean()


@torch.no_grad()
def validation_loss(
    model: HarbourFNO,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    losses = []

    for batch in loader:
        inputs = batch["inputs"].to(device)
        target = batch["target"].to(device)
        mask = batch["mask"].to(device)

        prediction = model(inputs)
        losses.append(masked_mse(prediction, target, mask).item())

    if not losses:
        raise ValueError("Validation loader is empty.")

    return float(np.mean(losses))


def train_harbour_model(
    split: HarbourDatasetSplit,
    checkpoint_path: str | Path,
    config: HarbourTrainingConfig | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Train the one-step model and save its best validation checkpoint."""

    config = config or HarbourTrainingConfig()
    if config.epochs < 1 or config.batch_size < 1:
        raise ValueError("epochs and batch_size must be positive.")

    set_seed(config.seed)

    selected_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    normalization = fit_normalization(split.train)

    train_loader = DataLoader(
        HarbourTransitionDataset(split.train, normalization),
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=selected_device.type == "cuda",
    )
    validation_loader = DataLoader(
        HarbourTransitionDataset(split.validation, normalization),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=selected_device.type == "cuda",
    )

    model = HarbourFNO(
        width=config.width,
        modes_x=config.modes_x,
        modes_y=config.modes_y,
        layers=config.layers,
        padding=config.padding,
    ).to(selected_device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        batch_losses = []

        for batch in train_loader:
            inputs = batch["inputs"].to(selected_device)
            target = batch["target"].to(selected_device)
            mask = batch["mask"].to(selected_device)

            optimizer.zero_grad(set_to_none=True)
            prediction = model(inputs)
            loss = masked_mse(prediction, target, mask)
            loss.backward()
            optimizer.step()

            batch_losses.append(float(loss.detach().cpu()))

        train_loss = float(np.mean(batch_losses))
        val_loss = validation_loss(
            model,
            validation_loader,
            selected_device,
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": val_loss,
            }
        )

        print(
            f"Epoch {epoch:03d}/{config.epochs} "
            f"train={train_loss:.6f} val={val_loss:.6f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            checkpoint = {
                "model_version": MODEL_VERSION,
                "model_config": {
                    "width": config.width,
                    "modes_x": config.modes_x,
                    "modes_y": config.modes_y,
                    "layers": config.layers,
                    "padding": config.padding,
                },
                "model_state_dict": model.state_dict(),
                "normalization": normalization.to_dict(),
                "input_channel_order": list(model_input_channel_order()),
                "output_channel_order": [
                    "water_level_m",
                    "current_u_ms",
                    "current_v_ms",
                ],
                "grid_metadata": split.grid_metadata,
                "scenario_split": {
                    "train": split.train_scenarios,
                    "validation": split.validation_scenarios,
                    "test": split.test_scenarios,
                },
                "training_config": asdict(config),
                "best_epoch": best_epoch,
                "best_validation_loss": best_loss,
                "history": history.copy(),
            }
            torch.save(checkpoint, checkpoint_path)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= config.patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    return {
        "checkpoint_path": str(checkpoint_path),
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "epochs_completed": len(history),
        "history": history,
    }


def model_input_channel_order() -> tuple[str, ...]:
    from .harbour_model import INPUT_CHANNEL_ORDER

    return INPUT_CHANNEL_ORDER
