"""Evaluation utilities for real-data marine FNO Experiment B."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .model_b import (
    INPUT_CHANNELS,
    INPUT_STATISTICS_SHAPE,
    MODEL_VERSION,
    OUTPUT_CHANNELS,
    TARGET_STATISTICS_SHAPE,
    MarineFNOB,
    load_checkpoint,
)
from .preparation_b import (
    OUTPUT_CHANNEL_ORDER,
    MarineFNOBSample,
)

OUTPUT_FIELDS = OUTPUT_CHANNEL_ORDER
FORECAST_STEPS = 6


@dataclass(frozen=True)
class RegressionMetrics:
    """MAE and RMSE aggregated over ocean cells and forecast steps."""

    mae: float
    rmse: float


@dataclass(frozen=True)
class EvaluationBResult:
    """Held-out comparison of Experiment B against persistence."""

    model_version: str
    samples_evaluated: int
    fno_metrics: dict[str, RegressionMetrics]
    persistence_metrics: dict[str, RegressionMetrics]
    rmse_improvement_percent: dict[str, float]
    fno_beats_persistence: bool
    evaluation_note: str = (
        "Evaluation uses the supplied real-data samples and ocean cells only. "
        "Persistence repeats the initial Copernicus state across all six "
        "forecast days. Results do not establish operational navigation "
        "or safety-system accuracy."
    )


def _validate_sample(
    sample: MarineFNOBSample,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and extract inputs, targets and ocean mask."""

    inputs = np.asarray(sample.inputs, dtype=np.float32)
    target = np.asarray(sample.target, dtype=np.float32)

    if inputs.ndim != 3 or inputs.shape[0] != INPUT_CHANNELS:
        raise ValueError(f"Sample {sample.sample_id!r} has invalid input dimensions.")

    _, ny, nx = inputs.shape

    if target.shape != (FORECAST_STEPS, OUTPUT_CHANNELS, ny, nx):
        raise ValueError(f"Sample {sample.sample_id!r} has invalid target dimensions.")

    if not np.isfinite(inputs).all():
        raise ValueError(f"Sample {sample.sample_id!r} contains non-finite inputs.")

    mask = inputs[3] > 0.5

    if not mask.any():
        raise ValueError(f"Sample {sample.sample_id!r} has no ocean cells.")

    if not np.isfinite(target[:, :, mask]).all():
        raise ValueError(f"Sample {sample.sample_id!r} has non-finite ocean targets.")

    if np.isfinite(target[:, :, ~mask]).any():
        raise ValueError(f"Sample {sample.sample_id!r} must have NaN land targets.")

    return inputs, target, mask


def _persistence_prediction(initial: np.ndarray) -> np.ndarray:
    """Repeat the initial Copernicus state over six forecast days."""

    if initial.shape[0] != OUTPUT_CHANNELS:
        raise ValueError("Initial state must contain three output channels.")

    return np.broadcast_to(
        initial[None, ...],
        (FORECAST_STEPS, *initial.shape),
    ).copy()


def _metrics(
    predictions: list[np.ndarray],
    targets: list[np.ndarray],
    masks: list[np.ndarray],
) -> dict[str, RegressionMetrics]:
    """Calculate MAE and RMSE over ocean cells only."""

    if not predictions or len(predictions) != len(targets):
        raise ValueError("Predictions and targets must be non-empty and aligned.")

    if len(predictions) != len(masks):
        raise ValueError("Predictions and masks must have equal lengths.")

    results = {}

    for channel, field_name in enumerate(OUTPUT_FIELDS):
        errors = []

        for prediction, target, mask in zip(
            predictions,
            targets,
            masks,
        ):
            expected_shape = (
                FORECAST_STEPS,
                OUTPUT_CHANNELS,
                *mask.shape,
            )

            if prediction.shape != expected_shape:
                raise ValueError("Prediction has an invalid shape.")

            if target.shape != expected_shape:
                raise ValueError("Target has an invalid shape.")

            field_errors = (
                prediction[:, channel, :, :][:, mask]
                - target[:, channel, :, :][:, mask]
            )

            if not np.isfinite(field_errors).all():
                raise ValueError("Evaluation errors contain non-finite values.")

            errors.append(field_errors.reshape(-1))

        values = np.concatenate(errors)

        results[field_name] = RegressionMetrics(
            mae=float(np.mean(np.abs(values))),
            rmse=float(np.sqrt(np.mean(np.square(values)))),
        )

    return results


def _predict_fno(
    model: MarineFNOB,
    inputs: np.ndarray,
    device: str,
    input_mean: torch.Tensor,
    input_std: torch.Tensor,
    target_mean: torch.Tensor,
    target_std: torch.Tensor,
) -> np.ndarray:
    """Run inference and return forecasts in physical units."""

    input_tensor = torch.from_numpy(inputs).unsqueeze(0).to(device)

    normalized_inputs = (input_tensor - input_mean) / input_std

    with torch.no_grad():
        normalized_outputs = model(normalized_inputs)

    outputs = normalized_outputs * target_std + target_mean

    if not torch.isfinite(outputs).all():
        raise ValueError("Experiment B produced non-finite predictions.")

    prediction = outputs[0].detach().cpu().numpy()

    expected_shape = (
        FORECAST_STEPS,
        OUTPUT_CHANNELS,
        *inputs.shape[-2:],
    )

    if prediction.shape != expected_shape:
        raise ValueError("Experiment B output shape does not match the sample.")

    return prediction


def evaluate_model_b(
    model: MarineFNOB,
    samples: tuple[MarineFNOBSample, ...],
    input_mean: torch.Tensor,
    input_std: torch.Tensor,
    target_mean: torch.Tensor,
    target_std: torch.Tensor,
    device: str = "cpu",
) -> EvaluationBResult:
    """Evaluate Experiment B against persistence on held-out samples."""

    if not isinstance(model, MarineFNOB):
        raise TypeError("model must be a MarineFNOB instance.")

    if not samples:
        raise ValueError("Evaluation samples cannot be empty.")

    model = model.to(device)
    model.eval()

    input_mean = torch.as_tensor(
        input_mean,
        dtype=torch.float32,
        device=device,
    )
    input_std = torch.as_tensor(
        input_std,
        dtype=torch.float32,
        device=device,
    )
    target_mean = torch.as_tensor(
        target_mean,
        dtype=torch.float32,
        device=device,
    )
    target_std = torch.as_tensor(
        target_std,
        dtype=torch.float32,
        device=device,
    )

    expected_statistics = (
        (input_mean, INPUT_STATISTICS_SHAPE, "input_mean"),
        (input_std, INPUT_STATISTICS_SHAPE, "input_std"),
        (target_mean, TARGET_STATISTICS_SHAPE, "target_mean"),
        (target_std, TARGET_STATISTICS_SHAPE, "target_std"),
    )

    for tensor, expected_shape, name in expected_statistics:
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}.")

        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name} contains non-finite values.")

    if torch.any(input_std <= 0) or torch.any(target_std <= 0):
        raise ValueError("Normalization standard deviations must be positive.")

    fno_predictions = []
    persistence_predictions = []
    targets = []
    masks = []

    for sample in samples:
        inputs, target, mask = _validate_sample(sample)

        initial_state = inputs[:OUTPUT_CHANNELS]

        fno_predictions.append(
            _predict_fno(
                model,
                inputs,
                device,
                input_mean,
                input_std,
                target_mean,
                target_std,
            )
        )

        persistence_predictions.append(_persistence_prediction(initial_state))

        targets.append(target)
        masks.append(mask)

    fno_metrics = _metrics(fno_predictions, targets, masks)
    persistence_metrics = _metrics(
        persistence_predictions,
        targets,
        masks,
    )

    improvements = {}

    for field in OUTPUT_FIELDS:
        baseline_rmse = persistence_metrics[field].rmse
        fno_rmse = fno_metrics[field].rmse

        if baseline_rmse == 0:
            improvements[field] = 0.0 if fno_rmse == 0 else float("-inf")
        else:
            improvements[field] = ((baseline_rmse - fno_rmse) / baseline_rmse) * 100.0

    fno_beats_persistence = all(
        fno_metrics[field].rmse < persistence_metrics[field].rmse
        for field in OUTPUT_FIELDS
    )

    return EvaluationBResult(
        model_version=MODEL_VERSION,
        samples_evaluated=len(samples),
        fno_metrics=fno_metrics,
        persistence_metrics=persistence_metrics,
        rmse_improvement_percent=improvements,
        fno_beats_persistence=fno_beats_persistence,
    )


def evaluate_checkpoint_b(
    checkpoint_path: str | Path,
    samples: tuple[MarineFNOBSample, ...],
    device: str = "cpu",
) -> EvaluationBResult:
    """Load an Experiment B checkpoint and evaluate its performance."""

    model, checkpoint = load_checkpoint(
        checkpoint_path,
        device=device,
    )

    required_statistics = (
        "input_mean",
        "input_std",
        "target_mean",
        "target_std",
    )

    missing = [key for key in required_statistics if checkpoint.get(key) is None]

    if missing:
        raise ValueError(f"Checkpoint is missing normalization statistics: {missing}.")

    return evaluate_model_b(
        model=model,
        samples=samples,
        input_mean=checkpoint["input_mean"],
        input_std=checkpoint["input_std"],
        target_mean=checkpoint["target_mean"],
        target_std=checkpoint["target_std"],
        device=device,
    )
