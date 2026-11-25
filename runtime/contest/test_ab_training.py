"""Tests for the bounded A/B gradient policies."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from trainer_harness.executor.ab_training import _class_weights, _fit
from trainer_harness.executor.train import run


class GradientPolicyTests(unittest.TestCase):
    def test_missing_minority_examples_use_plain_policy(self):
        labels = np.array([0] * 30 + [1] * 4)
        counts, weights = _class_weights(labels, ["Ethanol", "Acetaldehyde"])
        np.testing.assert_array_equal(counts, [30, 4])
        self.assertIsNone(weights)

    def test_weights_boost_rarest_class_and_preserve_global_average(self):
        labels = np.array([0] * 100 + [1] * 5 + [2] * 12)
        counts, weights = _class_weights(labels, ["Ethanol", "Acetaldehyde", "Toluene"])
        self.assertGreater(weights[1], weights[2])
        self.assertGreater(weights[2], weights[0])
        self.assertAlmostEqual(float(np.average(weights, weights=counts)), 1.0)

    def test_l2_updates_only_weights_when_prediction_error_is_zero(self):
        params = {
            "w1": np.array([[0.2]]), "b1": np.zeros(1),
            "w2": np.array([[0.4]]), "b2": np.zeros(1),
        }
        model = SimpleNamespace(
            params=params,
            first={key: np.zeros_like(value) for key, value in params.items()},
            second={key: np.zeros_like(value) for key, value in params.items()},
            meta={"seed": 42, "epochs": 30, "steps": 80, "learning_rate": .003,
                  "batch_size": 2, "target_mean": 0.0, "target_scale": 1.0},
            forward=lambda batch: (np.zeros_like(batch), np.zeros_like(batch)),
            normalized=lambda x: x, validate=lambda: None,
        )
        _fit(model, np.zeros((2, 1)), np.zeros(2), 1, weight_decay=1.0)
        np.testing.assert_allclose(model.first["w1"], [[0.02]])
        np.testing.assert_allclose(model.first["w2"], [[0.04]])
        for bias in ("b1", "b2"):
            np.testing.assert_array_equal(model.first[bias], [0])
            np.testing.assert_array_equal(model.params[bias], [0])
        self.assertEqual((model.meta["epochs"], model.meta["steps"]), (31, 81))

    def test_a_weighted_policy_is_rejected_after_round_six(self):
        runner = Mock()
        result = run({
            "task_id": "A", "schema_version": 1, "from_baseline": False,
            "candidate_id": "late", "attempt_id": "late", "round_id": 7,
            "training_policy": "a_weighted_ce",
        }, "unused", runner)
        self.assertEqual(result["status"], "failed")
        self.assertIn("rounds 1–6", result["error"])
        runner.assert_not_called()
