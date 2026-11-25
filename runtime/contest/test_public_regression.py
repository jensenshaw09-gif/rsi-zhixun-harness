"""Policy-level tests for paired public-validation regression panels."""

from copy import deepcopy
import unittest

from trainer_harness.evaluation.api import POLICY, gate
from trainer_harness.evaluation.public_regression import PUBLIC_REGRESSION_MIN_ROWS, public_regression_gate


_CONTEXT = {"artifact_valid": True, "data_legal": True, "selection_legal": True, "budget_ok": True}


def _evidence(task_id, rmse, secondary, checkpoint, prediction, *, rows=64):
    field = "mae" if task_id == "B" else "positive_error_p95"
    metrics = {"rmse": rmse, field: secondary}
    return {
        "task_id": task_id, "status": "ok", "label_status": "available", "entity_count": None,
        "rows": rows, "units": {"A": "class", "B": "minutes", "C": "cycles"}[task_id],
        "checkpoint_sha256": checkpoint * 64, "prediction_sha256": prediction * 64,
        "selection_sha256": "e" * 64, "metrics": metrics,
        "panels": [{"rows": (rows + 1) // 2, "metrics": dict(metrics)},
                   {"rows": rows // 2, "metrics": dict(metrics)}],
    }


def _pair(task_id="B", *, rows=64, parent_secondary=10, candidate_secondary=10.1):
    return (_evidence(task_id, 100, parent_secondary, "a", "c", rows=rows),
            _evidence(task_id, 99.5, candidate_secondary, "b", "d", rows=rows))


class PublicRegressionGateTest(unittest.TestCase):
    def test_valid_ungrouped_pair_meets_exact_rmse_and_mae_boundaries(self):
        self.assertEqual(PUBLIC_REGRESSION_MIN_ROWS, 64)
        parent, candidate = _pair()
        snapshot = deepcopy((parent, candidate))
        frozen = gate("B", parent, candidate, _CONTEXT, POLICY)
        result = self._call("B", parent, candidate, "adopt", decision="adopt_candidate")
        self.assertEqual(result["mode"], "public_rows")
        self.assertRegex(result["gate_config_sha256"], r"^[0-9a-f]{64}$")
        self.assertNotEqual(result["gate_config_sha256"], frozen["gate_config_sha256"])
        self.assertEqual(result["parent_checkpoint_sha256"], parent["checkpoint_sha256"])
        self.assertEqual(result["candidate_checkpoint_sha256"], candidate["checkpoint_sha256"])
        self.assertEqual((parent, candidate), snapshot)

    def test_32_public_rows_cannot_adopt_despite_improvement(self):
        for rows in (32, 63):
            parent, candidate = _pair("C", rows=rows)
            with self.subTest(rows=rows):
                result = self._call("C", parent, candidate, "insufficient_public_rows")
                self.assertEqual(result["mode"], "public_rows")

    def test_new_public_row_floor_does_not_change_grouped_adoption(self):
        parent, candidate = _pair(rows=32)
        parent["entity_count"] = candidate["entity_count"] = 2
        result = self._call("B", parent, candidate, "adopt", decision="adopt_candidate")
        self.assertNotIn("mode", result)

    def test_positive_regression_panels_cannot_pass_for_classification(self):
        parent, candidate = _pair("A")
        result = self._call("A", parent, candidate, "insufficient_evidence")
        self.assertNotIn("mode", result)

    def test_at_least_half_percent_global_improvement_required(self):
        parent, candidate = _pair()
        candidate["metrics"]["rmse"] = 99.51
        self._call("B", parent, candidate, "primary_gain_too_small")

    def test_either_panel_rmse_increase_prevents_adoption(self):
        for index in range(2):
            parent, candidate = _pair()
            candidate["panels"][index]["metrics"]["rmse"] = 100.001
            with self.subTest(panel=index):
                self._call("B", parent, candidate, "panel_primary_regressed")

    def test_mae_limit_applies_globally_and_to_each_panel(self):
        parent, candidate = _pair(candidate_secondary=10.11)
        self._call("B", parent, candidate, "protection_failed")
        for index in range(2):
            parent, candidate = _pair()
            candidate["panels"][index]["metrics"]["mae"] = 10.11
            with self.subTest(panel=index):
                self._call("B", parent, candidate, "panel_protection_failed")

    def test_c_p95_absolute_or_relative_allowances_apply_globally_and_to_panels(self):
        for before, boundary in ((80, 81), (150, 151.5)):
            parent, candidate = _pair("C", parent_secondary=before, candidate_secondary=boundary)
            with self.subTest(parent_p95=before):
                result = self._call("C", parent, candidate, "adopt", decision="adopt_candidate")
                self.assertEqual(result["mode"], "public_rows")
                candidate["panels"][1]["metrics"]["positive_error_p95"] = boundary + 0.01
                self._call("C", parent, candidate, "panel_protection_failed")
                candidate["metrics"]["positive_error_p95"] = boundary + 0.01
                self._call("C", parent, candidate, "protection_failed")

    def test_incomplete_unbalanced_and_unpaired_panels_fail_closed(self):
        for rows, before, after in ((64, [33, 31], [33, 31]), (65, [33, 32], [32, 33]),
                                     (66, [34, 32], [34, 32]), (66, [33, 33], [32, 33]),
                                     (64, [32, 32], [64]), (64, [32, 32], [32, True])):
            parent, candidate = _pair(rows=rows)
            parent["panels"] = [{"rows": count, "metrics": parent["metrics"]} for count in before]
            candidate["panels"] = [{"rows": count, "metrics": candidate["metrics"]} for count in after]
            with self.subTest(rows=rows, before=before, after=after):
                self._call("B", parent, candidate, "invalid_public_panels")

    def test_invalid_metrics_fail_closed(self):
        for invalid in (None, True, "99", float("nan"), float("inf"), -1, 10 ** 1000):
            parent, candidate = _pair()
            candidate["panels"][1]["metrics"]["mae"] = invalid
            with self.subTest(value=invalid):
                self._call("B", parent, candidate, "invalid_public_metrics")

    def test_wrong_digests_fail_the_frozen_validation_before_row_gate(self):
        for field, value in (("checkpoint_sha256", "invalid"), ("prediction_sha256", "invalid"),
                             ("selection_sha256", "9" * 64)):
            parent, candidate = _pair()
            candidate[field] = value
            with self.subTest(field=field):
                result = self._call("B", parent, candidate, "invalid_artifact")
                self.assertNotIn("mode", result)

    def test_known_single_entity_cannot_use_row_fallback(self):
        parent, candidate = _pair()
        parent["entity_count"] = candidate["entity_count"] = 1
        result = self._call("B", parent, candidate, "insufficient_evidence")
        self.assertNotIn("mode", result)

    def test_bad_flags_block_fallback_even_with_strong_panel_metrics(self):
        for field, value, reason in (("artifact_valid", False, "invalid_artifact"),
                                     ("data_legal", False, "illegal_data"),
                                     ("selection_legal", False, "illegal_data"),
                                     ("budget_ok", False, "budget_exceeded"),
                                     ("insufficiency", True, "insufficient_evidence"),
                                     ("insufficiency", 0, "insufficient_evidence")):
            parent, candidate = _pair()
            with self.subTest(field=field, value=value):
                result = self._call("B", parent, candidate, reason, context=dict(_CONTEXT, **{field: value}))
                self.assertNotIn("mode", result)

    def _call(self, task_id, parent, candidate, reason, *, decision="keep_current", context=None):
        result = public_regression_gate(task_id, parent, candidate, _CONTEXT if context is None else context)
        self.assertEqual(result["decision"], decision)
        self.assertEqual(result["primary_reason"], reason)
        return result


if __name__ == "__main__":
    unittest.main()
