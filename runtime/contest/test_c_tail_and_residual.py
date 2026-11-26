"""Focused regressions for C tail gates and the optional lineage extension."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from trainer_harness.evaluation.c_tail import protect_c_tail, tail_metrics
from trainer_harness.executor.c_residual import (BASE_FORMAT, BASE_PARAMETERS, FEATURE_PATHS, FORMAT,
                                                  ConditionResidual, fit_normalizer)
from trainer_harness.executor.checkpoint import inspect, validate_lineage


def _record(predictions, answers):
    return {"rows": len(answers), "selection_sha256": "a" * 64,
            "metrics": tail_metrics(predictions, answers)}


class TailTests(unittest.TestCase):
    def test_nasa_is_asymmetric_and_rejects_unpaired_or_nonfinite(self):
        self.assertGreater(tail_metrics([60], [50])["nasa_mean"],
                           tail_metrics([40], [50])["nasa_mean"])
        for predictions in ([], [float("nan")], [1e12]):
            with self.subTest(predictions=predictions), self.assertRaises(ValueError):
                tail_metrics(predictions, [50])

    def test_low_rul_guard_can_reject_even_when_overall_nasa_improves(self):
        actual = [50] * 30 + [110] * 30
        parent = _record([60] * 30 + [400] * 30, actual)
        candidate = _record([61] * 30 + [110] * 30, actual)
        decision = {"decision": "adopt_candidate", "primary_reason": "adopt"}
        self.assertEqual(protect_c_tail(decision, parent, candidate)["primary_reason"],
                         "c_low_rul_tail_worsened")
        self.assertEqual(protect_c_tail(decision, candidate, parent)["primary_reason"],
                         "c_nasa_mean_worsened")
        self.assertEqual(protect_c_tail(decision, candidate, candidate), decision)
        candidate["selection_sha256"] = "b" * 64
        self.assertEqual(protect_c_tail(decision, parent, candidate)["primary_reason"],
                         "c_tail_evidence_invalid")

    def test_small_low_rul_group_is_reported_as_unavailable(self):
        metrics = tail_metrics([0] * 29 + [105], [50] * 29 + [105])
        self.assertEqual(metrics["low_rul_rows"], 29)
        self.assertIsNone(metrics["low_rul_positive_error_p95"])


def _original():
    rng = np.random.default_rng(42)
    shapes = {"w1": (24, 32), "b1": (32,), "w2": (32, 1), "b2": (1,)}
    return SimpleNamespace(
        params={name: rng.normal(0, .01, shape) for name, shape in shapes.items()},
        first={name: rng.normal(0, .0001, shape) for name, shape in shapes.items()},
        second={name: np.full(shape, .000001) for name, shape in shapes.items()},
        mean=np.zeros(24), scale=np.ones(24),
        meta=dict(format=BASE_FORMAT, device="cpu", profile="C", task="regression",
                  classes=[], paths=FEATURE_PATHS, hidden=32, seed=42, parameter_count=833,
                  target_mean=50., target_scale=10., learning_rate=.002, batch_size=128,
                  epochs=3, steps=9),
    )


def _save(model, path):
    np.savez(path, **model.params, **{"adam_first_" + k: v for k, v in model.first.items()},
             **{"adam_second_" + k: v for k, v in model.second.items()},
             mean=model.mean, scale=model.scale, metadata=np.array(json.dumps(model.meta)))


class ResidualTests(unittest.TestCase):
    def test_zero_output_migration_and_immutable_state_on_resume(self):
        original = _original()
        with tempfile.TemporaryDirectory() as temporary:
            paths = [Path(temporary) / f"{name}.npz" for name in ("original", "first", "second")]
            _save(original, paths[0])
            initial = inspect(paths[0], "C")
            rng = np.random.default_rng(7)
            x = rng.normal(0, .1, (18, 24))
            x[:, 21] += np.tile(np.arange(6) * 5, 3)
            y = np.linspace(1, 80, len(x))

            candidate = ConditionResidual.migrate(original, fit_normalizer(x), initial["sha256"], "a" * 64)
            for group in ("params", "first", "second"):
                for key in BASE_PARAMETERS:
                    self.assertTrue(np.array_equal(getattr(original, group)[key], getattr(candidate, group)[key]))
            hidden = np.tanh(np.clip(x, -10, 10) @ original.params["w1"] + original.params["b1"])
            expected = np.maximum(0, (hidden @ original.params["w2"] + original.params["b2"])[:, 0] * 10 + 50)
            np.testing.assert_array_equal(candidate.predict(x), expected)
            self.assertEqual(len(list(candidate.fit(x, y, 1))), 1)
            _save(candidate, paths[1])
            first = inspect(paths[1], "C")
            self.assertEqual(first["metadata"]["format"], FORMAT)
            validate_lineage(initial, first, 1, 1)
            resumed = ConditionResidual.load(paths[1])
            np.testing.assert_array_equal(resumed.predict(x), candidate.predict(x))
            self.assertEqual(len(list(resumed.fit(x, y, 1))), 1)
            _save(resumed, paths[2])
            second = inspect(paths[2], "C")
            validate_lineage(first, second, 1, 1)
            with self.assertRaises(ValueError):
                validate_lineage(first, initial, 1, 1)
            tampered = deepcopy(second)
            tampered["metadata"]["normalizer_train_sha256"] = "b" * 64
            with self.assertRaises(ValueError):
                validate_lineage(first, tampered, 1, 1)
            with self.assertRaises(ValueError):
                inspect(paths[1], "B")


if __name__ == "__main__":
    unittest.main()
