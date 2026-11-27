"""V12 regression checks for candidate selection, net-gain gating, and host receipt."""

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from trainer_harness.evaluation.v12_gate import (
    compute_validation_metrics,
    net_primary_gain,
    v12_gate,
)
from trainer_harness.executor.hybrid_features import CLASSES


class V12GatingSelectionTest(unittest.TestCase):
    def test_net_primary_gain_drops_rigid_v10_cliff(self):
        # V10 rejected +0.001 macro_f1 on A and -0.4% RMSE on B/C; V12 adopts any net improvement.
        self.assertTrue(net_primary_gain("A", 0.7140, 0.7150))
        self.assertFalse(net_primary_gain("A", 0.7140, 0.7140))
        self.assertTrue(net_primary_gain("B", 600.0, 598.5))
        self.assertFalse(net_primary_gain("B", 600.0, 600.0))
        self.assertTrue(net_primary_gain("C", 50.0, 49.9))
        self.assertFalse(net_primary_gain("C", 50.0, 50.0))

    def test_v12_gate_enforces_task_protections_and_baseline_floor(self):
        # Task A: small +0.001 gain passes when class_f1 drop <= 0.02, fails if drop > 0.02.
        y_a = np.array([i % 6 for i in range(60)], dtype=np.int64)
        p_probs = np.full((60, 6), 0.05)
        for i in range(60):
            p_probs[i, y_a[i]] = 0.75
        c_probs_ok = p_probs.copy()
        c_probs_ok[0] = np.full(6, 0.05)
        c_probs_ok[0, y_a[0]] = 0.80  # Slight shift, no class drop > 0.02

        p_eval_a = compute_validation_metrics("A", p_probs, y_a)
        p_eval_a["metrics"]["macro_f1"] = 0.80
        c_eval_a_ok = compute_validation_metrics("A", c_probs_ok, y_a)
        c_eval_a_ok["metrics"]["macro_f1"] = 0.801
        res = v12_gate("A", p_eval_a, c_eval_a_ok, baseline_eval=p_eval_a)
        self.assertEqual(res["decision"], "adopt_candidate")

        c_eval_a_drop = compute_validation_metrics("A", c_probs_ok, y_a)
        c_eval_a_drop["metrics"]["macro_f1"] = 0.805
        c_eval_a_drop["metrics"]["class_f1"][CLASSES[0]] = p_eval_a["metrics"]["class_f1"][CLASSES[0]] - 0.03
        res_drop = v12_gate("A", p_eval_a, c_eval_a_drop, baseline_eval=p_eval_a)
        self.assertEqual(res_drop["decision"], "keep_current")
        self.assertIn("a_class_f1_drop", res_drop["primary_reason"])

        # Task B: odd/even panel guard + MAE guard + baseline floor.
        y_b = np.linspace(100.0, 200.0, 64)
        p_pred_b = y_b + 20.0
        c_pred_b = y_b + 19.8  # -0.2 RMSE (< 0.5% old cliff) -> accepted!
        p_eval_b = compute_validation_metrics("B", p_pred_b, y_b)
        c_eval_b = compute_validation_metrics("B", c_pred_b, y_b)
        self.assertEqual(v12_gate("B", p_eval_b, c_eval_b, baseline_eval=p_eval_b)["decision"], "adopt_candidate")

        # Regress one panel -> rejected
        c_pred_b_bad_panel = c_pred_b.copy()
        c_pred_b_bad_panel[0::2] = y_b[0::2] + 25.0
        c_eval_b_bad = compute_validation_metrics("B", c_pred_b_bad_panel, y_b)
        res_b_bad = v12_gate("B", p_eval_b, c_eval_b_bad, baseline_eval=p_eval_b)
        self.assertEqual(res_b_bad["decision"], "keep_current")

        # Task C: NASA mean and low-RUL P95 guard
        y_c = np.concatenate([np.full(40, 50.0), np.full(40, 150.0)])
        p_pred_c = y_c + 10.0
        c_pred_c_ok = y_c + 9.8
        p_eval_c = compute_validation_metrics("C", p_pred_c, y_c)
        c_eval_c_ok = compute_validation_metrics("C", c_pred_c_ok, y_c)
        self.assertEqual(v12_gate("C", p_eval_c, c_eval_c_ok, baseline_eval=p_eval_c)["decision"], "adopt_candidate")

        c_pred_c_nasa_bad = c_pred_c_ok.copy()
        c_pred_c_nasa_bad[0] = 200.0  # Huge overestimate spikes NASA mean
        c_eval_c_bad = compute_validation_metrics("C", c_pred_c_nasa_bad, y_c)
        res_c_bad = v12_gate("C", p_eval_c, c_eval_c_bad, baseline_eval=p_eval_c)
        self.assertEqual(res_c_bad["decision"], "keep_current")

    def test_v13_entity_group_mean_and_worst_entity_guards(self):
        # Simulate 3 engines/bearings where global row RMSE improves slightly,
        # but one entity blows up (+40% RMSE) -> blocked by entity_regressed guard.
        y_val = np.full(300, 100.0)
        groups = ["E1"] * 30 + ["E2"] * 30 + ["E3"] * 240
        p_pred = y_val + 20.0
        c_pred = np.concatenate([
            np.full(30, 100.0 + 18.0),
            np.full(30, 100.0 + 35.0),  # +75% on E2 (> +8.0 / +12%)
            np.full(240, 100.0 + 10.0),  # Dominates row-weighted RMSE (15.33 < 20.0)
        ])
        p_eval = compute_validation_metrics("B", p_pred, y_val, group_keys=groups)
        c_eval = compute_validation_metrics("B", c_pred, y_val, group_keys=groups)
        self.assertLess(c_eval["metrics"]["rmse"], p_eval["metrics"]["rmse"])
        res = v12_gate("B", p_eval, c_eval, entity_count=3, baseline_eval=p_eval)
        self.assertEqual(res["decision"], "keep_current")
        self.assertTrue(
            res["primary_reason"] in ("entity_group_mean_regressed", "entity_regressed:E2"),
            msg=res["primary_reason"],
        )

    def test_v165_conditional_nasa_tail_slack_guards(self):
        # Strictly requires allow_nasa_tail_slack=True, >=5% & >=2000 NASA drop, gp95 non-worse, and low_p95 delta <=0.5.
        y = np.concatenate([np.full(40, 20.0), np.full(40, 150.0)])
        p_pred = y + np.concatenate([np.full(36, 40.0), np.full(4, 59.0), np.full(40, 150.0)])  # big NASA spike on high RUL
        c_pred = y + np.concatenate([np.full(36, 40.0), np.full(4, 59.4), np.full(40, 10.0)])  # slashes NASA, +0.4 low_p95, drops gp95
        p_eval = compute_validation_metrics("C", p_pred, y)
        c_eval = compute_validation_metrics("C", c_pred, y)
        # Default strict gate (e.g. same-data epoch rerun) rejects.
        strict_res = v12_gate("C", p_eval, c_eval, baseline_eval=p_eval, allow_nasa_tail_slack=False)
        self.assertEqual(strict_res["decision"], "keep_current")
        self.assertEqual(strict_res["primary_reason"], "c_low_rul_tail_worsened")
        # Bounded conditional slack on new data adopts.
        cond_res = v12_gate("C", p_eval, c_eval, baseline_eval=p_eval, allow_nasa_tail_slack=True)
        self.assertEqual(cond_res["decision"], "adopt_candidate")
        self.assertEqual(cond_res["primary_reason"], "adopt_cond_nasa_tail")
        # Exceeding +0.5 low_p95 still rejects even with massive NASA improvement.
        c_pred_too_high = y + np.concatenate([np.full(36, 40.0), np.full(4, 60.0), np.full(40, 10.0)])
        c_eval_too_high = compute_validation_metrics("C", c_pred_too_high, y)
        fail_res = v12_gate("C", p_eval, c_eval_too_high, baseline_eval=p_eval, allow_nasa_tail_slack=True)
        self.assertEqual(fail_res["decision"], "keep_current")
        self.assertEqual(fail_res["primary_reason"], "c_low_rul_tail_worsened")


if __name__ == "__main__":
    unittest.main()
