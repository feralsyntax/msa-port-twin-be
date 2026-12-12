"""Tests for real-data marine FNO Experiment B evaluation."""

import tempfile
from pathlib import Path

import numpy as np
import torch
from django.test import SimpleTestCase

from port_twin_app.services.marine_ai.evaluation_b import (
    RegressionMetrics,
    _metrics,
    _persistence_prediction,
    evaluate_checkpoint_b,
    evaluate_model_b,
)
from port_twin_app.services.marine_ai.model_b import (
    MarineFNOB,
    save_checkpoint,
)
from port_twin_app.services.marine_ai.preparation_b import (
    MarineFNOBSample,
)


def make_sample(name="sample", offset=0.0):
    ny, nx = 5, 5

    mask = np.ones((ny, nx), dtype=bool)
    mask[0, 0] = False

    inputs = np.zeros((9, ny, nx), dtype=np.float32)
    inputs[0] = offset
    inputs[1] = 0.1
    inputs[2] = 0.05
    inputs[3] = mask.astype(np.float32)
    inputs[4] = np.linspace(-1.0, 1.0, nx)[None, :]
    inputs[5] = np.linspace(-1.0, 1.0, ny)[:, None]
    inputs[6] = -100.0
    inputs[7] = 2.0
    inputs[8] = 1.0

    target = np.zeros((6, 3, ny, nx), dtype=np.float32)
    target[:, 0] = offset + 0.01
    target[:, 1] = 0.1
    target[:, 2] = 0.05
    target[:, :, ~mask] = np.nan

    return MarineFNOBSample(
        sample_id=name,
        start_time="2025-01-01T00:00",
        wind_time="2024-12-31T00:00",
        inputs=inputs,
        target=target,
    )


class MarineFNOBEvaluationTests(SimpleTestCase):
    def setUp(self):
        torch.manual_seed(7)

        self.sample = make_sample()

        self.model = MarineFNOB(
            width=4,
            modes_x=2,
            modes_y=2,
            layers=1,
        )

        self.input_mean = torch.zeros((1, 9, 1, 1))
        self.input_std = torch.ones((1, 9, 1, 1))
        self.target_mean = torch.zeros((1, 1, 3, 1, 1))
        self.target_std = torch.ones((1, 1, 3, 1, 1))

    def test_persistence_repeats_initial_state(self):
        initial_state = self.sample.inputs[:3]

        prediction = _persistence_prediction(initial_state)

        self.assertEqual(prediction.shape, (6, 3, 5, 5))

        for step in prediction:
            np.testing.assert_allclose(step, initial_state)

    def test_metrics_ignore_land_cells(self):
        mask = self.sample.inputs[3] > 0.5

        prediction = np.zeros((6, 3, 5, 5), dtype=np.float32)
        target = np.ones_like(prediction)

        target[:, :, ~mask] = np.nan
        prediction[:, :, ~mask] = 9999.0

        metrics = _metrics([prediction], [target], [mask])

        for result in metrics.values():
            self.assertEqual(
                result,
                RegressionMetrics(mae=1.0, rmse=1.0),
            )

    def test_evaluation_returns_all_three_variable_comparisons(self):
        result = evaluate_model_b(
            self.model,
            (self.sample,),
            self.input_mean,
            self.input_std,
            self.target_mean,
            self.target_std,
        )

        self.assertEqual(result.samples_evaluated, 1)

        for field in ("zos", "uo", "vo"):
            self.assertIn(field, result.fno_metrics)
            self.assertIn(field, result.persistence_metrics)
            self.assertIn(field, result.rmse_improvement_percent)

    def test_evaluation_rejects_empty_samples(self):
        with self.assertRaises(ValueError):
            evaluate_model_b(
                self.model,
                (),
                self.input_mean,
                self.input_std,
                self.target_mean,
                self.target_std,
            )

    def test_evaluation_rejects_invalid_normalization_shape(self):
        with self.assertRaises(ValueError):
            evaluate_model_b(
                self.model,
                (self.sample,),
                torch.zeros((1, 6, 1, 1)),
                self.input_std,
                self.target_mean,
                self.target_std,
            )

    def test_checkpoint_evaluation_uses_saved_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "marine_fno_b.pt"

            save_checkpoint(
                self.model,
                checkpoint_path,
                input_mean=self.input_mean,
                input_std=self.input_std,
                target_mean=self.target_mean,
                target_std=self.target_std,
            )

            result = evaluate_checkpoint_b(
                checkpoint_path,
                (self.sample,),
            )

            self.assertEqual(result.samples_evaluated, 1)
            self.assertEqual(result.model_version, "fno-real-b-0.1.0")
