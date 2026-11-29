"""V17 unit and regression tests: 3600s budget unthrottling, SDK 1.0.5 parity, parent residuals, and cross-blends."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

_CONTEST_DIR = Path(__file__).resolve().parent
_SOURCE_ROOT = _CONTEST_DIR.parents[1]
for _p in (str(_SOURCE_ROOT / "src"), str(_CONTEST_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from trainer_harness.evaluation.v12_gate import compute_validation_metrics  # noqa: E402
from trainer_harness.executor.hybrid_features import extract_dataset  # noqa: E402
from trainer_harness.executor.hybrid_models import (  # noqa: E402
    MAX_COMPONENTS,
    blend_bundles,
    load_bundle,
    predict_batch,
    predict_one,
    race_candidates,
    save_bundle,
)

import contest_submission as cs  # noqa: E402
from test_hybrid_models import (  # noqa: E402
    _make_dummy_a_rows,
    _make_dummy_b_rows,
    _make_dummy_c_rows,
    _write_dummy_mlp,
)


class V17UpgradesTests(unittest.TestCase):
    def test_max_components_and_3600s_budget_window(self):
        self.assertGreaterEqual(MAX_COMPONENTS, 8)
        b48_norm, _, _ = cs._compute_race_window(48.0, 45.0, False)
        b120_ref, _, _ = cs._compute_race_window(120.0, 110.0, True)
        b3600_norm, _, _ = cs._compute_race_window(3600.0, 3570.0, False)
        b3600_ref, _, _ = cs._compute_race_window(3600.0, 3570.0, True)
        self.assertAlmostEqual(b48_norm, 16.0, places=6)
        self.assertAlmostEqual(b120_ref, cs.RACE_BUDGET_REFRESH_CAP, places=6)
        self.assertAlmostEqual(b3600_norm, 32.0, places=6)
        self.assertAlmostEqual(b3600_ref, 20.0, places=6)
        self.assertIn(0.30, cs.BLEND_REFINEMENT_ALPHAS)
        self.assertIn(0.04, cs.COMPLEMENT_BLEND_ALPHAS)

    def _dummy_base_bundle(self, key: str):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoint.npz"
            _write_dummy_mlp(ckpt, key, seed=42)
            return load_bundle(key, ckpt)

    def test_v17_candidates_roundtrip_and_batch_one_parity(self):
        # Task A
        rows_a_tr = _make_dummy_a_rows(180, seed=1)
        rows_a_va = _make_dummy_a_rows(60, seed=2)
        x_a_tr, y_a_tr, *_ = extract_dataset("A", rows_a_tr)
        x_a_va, y_a_va, *_ = extract_dataset("A", rows_a_va)
        base_a = self._dummy_base_bundle("A")
        recs_a = race_candidates("A", 2, base_a, x_a_tr, y_a_tr, None, x_a_va, y_a_va, cpu_budget_s=12.0)
        self.assertIn("a_ens_log_sensorz_30", {r["candidate_id"] for r in recs_a})
        rec_sz = next(r for r in recs_a if r["candidate_id"] == "a_ens_log_sensorz_30")
        with tempfile.TemporaryDirectory() as tmp:
            save_bundle(rec_sz["model_obj"], tmp)
            rel_a = load_bundle("A", tmp)
            bp = predict_batch(rel_a, x_a_va[:5])
            for i in range(5):
                op = [o["score"] for o in predict_one(rel_a, rows_a_va[i]["inputs"])["outputs"]]
                self.assertLess(float(np.max(np.abs(bp[i] - np.array(op)))), 1e-8)

        # Task B round 1 -> round 2 parent residual & recency/reg trees
        rows_b_tr = _make_dummy_b_rows(240, seed=3)
        rows_b_va = _make_dummy_b_rows(80, seed=4)
        x_b_tr, y_b_tr, *_ = extract_dataset("B", rows_b_tr)
        x_b_va, y_b_va, *_ = extract_dataset("B", rows_b_va)
        base_b = self._dummy_base_bundle("B")
        recs_b1 = race_candidates("B", 1, base_b, x_b_tr, y_b_tr, None, x_b_va, y_b_va, cpu_budget_s=12.0)
        r1_parent = next(r for r in recs_b1 if r["candidate_id"] == "b_dimless_sqrt")["model_obj"]
        recs_b2 = race_candidates("B", 2, r1_parent, x_b_tr, y_b_tr, None, x_b_va, y_b_va, cpu_budget_s=12.0)
        cids_b2 = {r["candidate_id"] for r in recs_b2}
        for expected in (
            "b_dimless_sqrt_recency",
            "b_dimless_sqrt_reg",
            "b_resid_parent_ridge_g40",
            "b_resid_parent_hgb_g40",
        ):
            self.assertIn(expected, cids_b2)
            rec = next(r for r in recs_b2 if r["candidate_id"] == expected)
            with tempfile.TemporaryDirectory() as tmp:
                save_bundle(rec["model_obj"], tmp)
                rel = load_bundle("B", tmp)
                bp = predict_batch(rel, x_b_va[:5])
                for i in range(5):
                    op = predict_one(rel, rows_b_va[i]["inputs"])["outputs"]["value"]
                    self.assertLess(abs(float(bp[i]) - float(op)), 1e-7)

        # Task C round 1 -> round 2 (sqrt_d5, nasa_guard, parent residual)
        rows_c_tr = _make_dummy_c_rows(360, seed=5)
        rows_c_va = _make_dummy_c_rows(90, seed=6)
        x_c_tr, y_c_tr, *_ = extract_dataset("C", rows_c_tr)
        x_c_va, y_c_va, *_ = extract_dataset("C", rows_c_va)
        base_c = self._dummy_base_bundle("C")
        recs_c1 = race_candidates("C", 1, base_c, x_c_tr, y_c_tr, None, x_c_va, y_c_va, cpu_budget_s=16.0)
        c1_parent = next(r for r in recs_c1 if r["candidate_id"] == "c_ens_d5_balanced")["model_obj"]
        recs_c2 = race_candidates("C", 2, c1_parent, x_c_tr, y_c_tr, None, x_c_va, y_c_va, cpu_budget_s=20.0)
        cids_c2 = {r["candidate_id"] for r in recs_c2}
        for expected in ("c_hgb_sqrt_d5", "c_ens_d5_nasa_guard", "c_ens_sqrt_log_d5", "c_resid_parent_hgb_g35"):
            self.assertIn(expected, cids_c2)
            rec = next(r for r in recs_c2 if r["candidate_id"] == expected)
            with tempfile.TemporaryDirectory() as tmp:
                save_bundle(rec["model_obj"], tmp)
                rel = load_bundle("C", tmp)
                bp = predict_batch(rel, x_c_va[:5])
                for i in range(5):
                    op = predict_one(rel, rows_c_va[i]["inputs"])["outputs"]["value"]
                    self.assertLess(abs(float(bp[i]) - float(op)), 1e-7)

    def test_cross_blend_evaluates_for_task_c_pareto_candidates(self):
        rng = np.random.default_rng(7)
        rows_va = _make_dummy_c_rows(80, seed=9)
        x_va, y_va, *_ = extract_dataset("C", rows_va)
        base = self._dummy_base_bundle("C")
        parent_preds = y_va + rng.normal(scale=12.0, size=80)
        parent_eval = compute_validation_metrics("C", parent_preds, y_va)

        pred_a = np.maximum(0.0, y_va - 2.0 + rng.normal(scale=8.0, size=80))
        pred_b = np.maximum(0.0, y_va - 4.0 + rng.normal(scale=9.0, size=80))
        cand_a = {
            "candidate_id": "c_rmse_strong",
            "family": "hgb",
            "params": {},
            "val_preds": pred_a,
            "train_wall_s": 0.1,
            "model_obj": blend_bundles(base, base, 0.5, candidate_id="c_rmse_strong"),
        }
        cand_b = {
            "candidate_id": "c_nasa_strong",
            "family": "hgb_log1p",
            "params": {},
            "val_preds": pred_b,
            "train_wall_s": 0.1,
            "model_obj": blend_bundles(base, base, 0.5, candidate_id="c_nasa_strong"),
        }
        evaluated = cs._evaluate_and_refine_candidates(
            "C",
            base,
            parent_preds,
            parent_eval,
            parent_eval,
            [cand_a, cand_b],
            x_va,
            y_va,
            entity_count=None,
        )
        self.assertTrue(len(evaluated) >= 2)
        self.assertTrue(any("_x_" in c.get("candidate_id", "") or c["gate"]["decision"] == "adopt_candidate" for c in evaluated))


if __name__ == "__main__":
    unittest.main()
