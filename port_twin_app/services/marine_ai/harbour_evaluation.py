"""Physical-unit autoregressive evaluation for the Harbour FNO."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .harbour_model import (
    FORECAST_STEPS,
    HarbourFNO,
)
from .harbour_preparation import HarbourDatasetSplit
from .harbour_training import (
    Normalization,
    denormalize_targets,
    normalize_inputs,
)

METRIC_CHANNELS = (
    "water_level_m",
    "current_u_ms",
    "current_v_ms",
)


def _metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    metrics = {}
    for channel, name in enumerate(METRIC_CHANNELS):
        error = (prediction[channel][mask] - target[channel][mask]).astype(np.float64)

        metrics[f"{name}_mae"] = float(np.mean(np.abs(error)))
        metrics[f"{name}_rmse"] = float(np.sqrt(np.mean(np.square(error))))

    return metrics


def _aggregate_metrics(
    predictions: list[np.ndarray],
    targets: list[np.ndarray],
    masks: list[np.ndarray],
) -> dict[str, float]:
    if not predictions:
        raise ValueError("Cannot aggregate an empty evaluation set.")

    metrics = {}

    for channel, name in enumerate(METRIC_CHANNELS):
        errors = []

        for prediction, target, mask in zip(
            predictions,
            targets,
            masks,
        ):
            errors.append(
                (prediction[channel][mask] - target[channel][mask]).astype(np.float64)
            )

        values = np.concatenate(errors)

        metrics[f"{name}_mae"] = float(np.mean(np.abs(values)))
        metrics[f"{name}_rmse"] = float(np.sqrt(np.mean(np.square(values))))

    return metrics


@torch.no_grad()
def evaluate_autoregressive(
    model: HarbourFNO,
    split: HarbourDatasetSplit,
    normalization: Normalization,
    device: str | torch.device,
) -> dict[str, Any]:
    """Evaluate the held-out test scenarios using 12-step rollouts."""

    device = torch.device(device)
    model = model.to(device)
    model.eval()

    grouped = defaultdict(list)
    for transition in split.test:
        grouped[transition.scenario_name].append(transition)

    if not grouped:
        raise ValueError("Test split contains no transitions.")

    per_scenario = {}
    per_lead = {}

    all_model_predictions = []
    all_model_targets = []
    all_persistence_predictions = []
    all_masks = []

    for scenario_name, transitions in sorted(grouped.items()):
        transitions.sort(key=lambda item: item.step_index)

        if len(transitions) != FORECAST_STEPS:
            raise ValueError(
                f"Scenario {scenario_name!r} has {len(transitions)} "
                f"transitions; expected {FORECAST_STEPS}."
            )

        predicted_state = transitions[0].inputs[:3].copy()
        initial_state = predicted_state.copy()

        scenario_predictions = []
        scenario_targets = []
        scenario_persistence = []
        scenario_masks = []

        for lead_index, transition in enumerate(transitions):
            model_input = transition.inputs.copy()
            model_input[:3] = predicted_state

            input_tensor = torch.from_numpy(model_input).unsqueeze(0).to(device)

            input_tensor = normalize_inputs(
                input_tensor,
                normalization,
            )

            normalized_prediction = model(input_tensor)
            physical_prediction = (
                denormalize_targets(
                    normalized_prediction,
                    normalization,
                )[0]
                .cpu()
                .numpy()
            )

            physical_prediction = np.nan_to_num(
                physical_prediction,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            predicted_state = physical_prediction.copy()

            target = transition.target.copy()
            mask = transition.water_mask.astype(bool)

            persistence = initial_state.copy()

            scenario_predictions.append(physical_prediction)
            scenario_targets.append(target)
            scenario_persistence.append(persistence)
            scenario_masks.append(mask)

            lead_number = lead_index + 1
            per_lead.setdefault(
                lead_number,
                {
                    "predictions": [],
                    "targets": [],
                    "persistence": [],
                    "masks": [],
                },
            )

            per_lead[lead_number]["predictions"].append(physical_prediction)
            per_lead[lead_number]["targets"].append(target)
            per_lead[lead_number]["persistence"].append(persistence)
            per_lead[lead_number]["masks"].append(mask)

        model_metrics = _aggregate_metrics(
            scenario_predictions,
            scenario_targets,
            scenario_masks,
        )
        persistence_metrics = _aggregate_metrics(
            scenario_persistence,
            scenario_targets,
            scenario_masks,
        )

        per_scenario[scenario_name] = {
            "model": model_metrics,
            "persistence": persistence_metrics,
        }

        all_model_predictions.extend(scenario_predictions)
        all_model_targets.extend(scenario_targets)
        all_persistence_predictions.extend(scenario_persistence)
        all_masks.extend(scenario_masks)

    lead_metrics = {}
    for lead, values in sorted(per_lead.items()):
        lead_metrics[str(lead)] = {
            "model": _aggregate_metrics(
                values["predictions"],
                values["targets"],
                values["masks"],
            ),
            "persistence": _aggregate_metrics(
                values["persistence"],
                values["targets"],
                values["masks"],
            ),
        }

    overall_model = _aggregate_metrics(
        all_model_predictions,
        all_model_targets,
        all_masks,
    )
    overall_persistence = _aggregate_metrics(
        all_persistence_predictions,
        all_model_targets,
        all_masks,
    )

    return {
        "model_version": "harbour-fno-0.1.0",
        "test_scenarios": list(sorted(grouped)),
        "forecast_steps": FORECAST_STEPS,
        "overall": {
            "model": overall_model,
            "persistence": overall_persistence,
        },
        "per_lead_time": lead_metrics,
        "per_scenario": per_scenario,
    }


def load_harbour_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[HarbourFNO, Normalization, dict]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if checkpoint.get("model_version") != "harbour-fno-0.1.0":
        raise ValueError("Checkpoint is not a supported Harbour FNO model.")

    model = HarbourFNO(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    normalization = Normalization.from_dict(checkpoint["normalization"])

    return model, normalization, checkpoint
