"""V18.6 unit & compliance tests:
1. Task A SDK-strict training-only chronological shift weighting (x_va + y_val tamper invariance at atol=1e-12).
2. Task C rescue pipeline unification across screening, disk-reload verification, and host adoption.
3. Task C positive drift heterogeneous-ensemble rescue (including parent-child NASA-best pool) + negative single-tree rejection.
4. Task C clean batch/single-row parity and bundle size compliance.
"""

from __future__ import annotations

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

from contest_submission import _evaluate_and_refine_candidates, _gate_candidate_eval  # noqa: E402
from trainer_harness.evaluation.v12_gate import (  # noqa: E402
    compute_validation_metrics,
    host_primary_gain_ok,
    is_pareto_rescue_eligible_family,
    is_pareto_rescue_reason,
    v12_gate,
)
from trainer_harness.executor.hybrid_features import (  # noqa: E402
    extract_dataset,
    task_a_aligned_shift_transform,
    train_only_chronological_shift,
)
from trainer_harness.executor.hybrid_models import (  # noqa: E402
    HYBRID_MODEL_FILENAME,
    MAX_BUNDLE_PICKLE_BYTES,
    HybridBundle,
    HybridComponent,
    load_bundle,
    predict_batch,
    predict_one,
    race_candidates,
    save_bundle,
)

from test_hybrid_models import (  # noqa: E402
    _make_dummy_a_rows,
    _make_dummy_c_rows,
    _write_dummy_mlp,
)


class V186UpgradesTests(unittest.TestCase):
    def _dummy_base_bundle(self, key: str, seed: int = 42) -> HybridBundle:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoint.npz"
            _write_dummy_mlp(ckpt, key, seed=seed)
            return load_bundle(key, ckpt)

    def test_task_a_x_val_and_y_val_tamper_invariance(self):
        """Mutate BOTH x_va and y_val and assert all fitted Task A candidates are invariant on a fixed probe batch."""
        rows_tr = _make_dummy_a_rows(240, seed=901)
        rows_va = _make_dummy_a_rows(80, seed=902)
        rows_probe = _make_dummy_a_rows(40, seed=903)

        x_tr, y_tr, *_ = extract_dataset("A", rows_tr)
        # Inject chronological drift into the late 30% of x_tr so train_only_chronological_shift triggers
        split_i = int(len(x_tr) * 0.70)
        x_tr_drift = x_tr.copy()
        x_tr_drift[split_i:] = x_tr_drift[split_i:] * 3.5 + 2.0

        x_va, y_va, *_ = extract_dataset("A", rows_va)
        x_probe, *_ = extract_dataset("A", rows_probe)

        shift = train_only_chronological_shift(
            x_tr_drift, seed=42, transform_fn=task_a_aligned_shift_transform
        )
        self.assertEqual(shift["source"], "train_only_chronological")
        self.assertTrue(shift["triggered"])
        self.assertIsNotNone(shift["weights"])
        self.assertEqual(len(shift["weights"]), len(x_tr_drift))
        self.assertAlmostEqual(float(np.mean(shift["weights"])), 1.0, places=6)

        rng = np.random.default_rng(999)
        x_va_tampered = x_va * 8.0 - 15.0 + rng.normal(0.0, 4.0, size=x_va.shape)
        y_va_tampered = (y_va + 3) % 6

        base_a = self._dummy_base_bundle("A", seed=42)
        recs_clean = race_candidates(
            "A", 1, base_a, x_tr_drift, y_tr, None, x_va, y_va, cpu_budget_s=8.0, seed=42,
            phase1_config={"enable_a_train_only_chrono_shift": True, "enable_a_hgb": True},
        )
        recs_tamp = race_candidates(
            "A", 1, base_a, x_tr_drift, y_tr, None, x_va_tampered, y_va_tampered, cpu_budget_s=8.0, seed=42,
            phase1_config={"enable_a_train_only_chrono_shift": True, "enable_a_hgb": True},
        )
        by_clean = {r["candidate_id"]: r for r in recs_clean}
        by_tamp = {r["candidate_id"]: r for r in recs_tamp}

        expected_fitted = (
            "a_lr_bal_c0.3",
            "a_lr_bal_c1.0",
            "a_lr_sensor_z_c0.5",
            "a_lr_recency_c0.3",
            "a_lr_recency_c1.0",
            "a_lr_iw",
            "a_hgb_log",
            "a_hgb_dual",
            "a_hgb_iw",
        )
        for cid in expected_fitted:
            self.assertIn(cid, by_clean, f"Missing {cid} in clean run")
            self.assertIn(cid, by_tamp, f"Missing {cid} in tampered run")
            comp_c = next(c for c in by_clean[cid]["model_obj"].components if c.family in ("logreg", "hgb_clf"))
            comp_t = next(c for c in by_tamp[cid]["model_obj"].components if c.family in ("logreg", "hgb_clf"))
            p_clean = comp_c.estimator.predict_proba(comp_c.transformer.transform(x_probe))
            p_tamp = comp_t.estimator.predict_proba(comp_t.transformer.transform(x_probe))
            np.testing.assert_allclose(p_clean, p_tamp, atol=1e-12)

        # Also ensure a_ens_hgb_lr is built and retains valid probabilities + parity
        self.assertIn("a_ens_hgb_lr", by_clean)
        ens_bundle = by_clean["a_ens_hgb_lr"]["model_obj"]
        with tempfile.TemporaryDirectory() as tmp:
            save_bundle(ens_bundle, tmp)
            reloaded = load_bundle("A", tmp)
        bp = predict_batch(reloaded, x_probe[:10])
        for i in range(10):
            one = predict_one(reloaded, rows_probe[i]["inputs"])
            op = np.array([item["score"] for item in one["outputs"]], dtype=np.float64)
            np.testing.assert_allclose(op, bp[i], atol=1e-10)

    def test_task_c_rescue_pipeline_unification_and_single_tree_block(self):
        """Screening, disk-reload verification, and Stage-3 host adoption share unified rescue predicates."""
        self.assertTrue(is_pareto_rescue_eligible_family("ensemble", "c_ens_asym_man"))
        self.assertFalse(is_pareto_rescue_eligible_family("hgb", "c_hgb_log1p"))
        self.assertFalse(is_pareto_rescue_eligible_family("et", "c_et_man"))
        self.assertFalse(is_pareto_rescue_eligible_family("ensemble", "c_ens_resid_mix"))

        self.assertTrue(is_pareto_rescue_reason("adopt_pareto_nasa_rescue"))
        self.assertTrue(is_pareto_rescue_reason("adopt_pareto_major_rescue"))
        self.assertFalse(is_pareto_rescue_reason("adopt"))

        parent_eval = {
            "rows": 200,
            "metrics": {
                "rmse": 50.0,
                "mae": 36.0,
                "positive_error_p95": 70.0,
                "nasa_mean": 300_000.0,
                "low_rul_rows": 60,
                "low_rul_positive_error_p95": 65.0,
                "pseudo_group_rmse_mean": 48.0,
            },
            "panels": [
                {"rows": 100, "metrics": {"rmse": 50.0, "positive_error_p95": 70.0}},
                {"rows": 100, "metrics": {"rmse": 50.0, "positive_error_p95": 70.0}},
            ],
            "pseudo_groups": {
                "pg0": {"rows": 100, "rmse": 48.0},
                "pg1": {"rows": 100, "rmse": 48.0},
            },
        }
        cand_eval = {
            "rows": 200,
            "metrics": {
                "rmse": 50.12,
                "mae": 35.8,
                "positive_error_p95": 69.5,
                "nasa_mean": 140_000.0,
                "low_rul_rows": 60,
                "low_rul_positive_error_p95": 64.5,
                "pseudo_group_rmse_mean": 48.10,
            },
            "panels": [
                {"rows": 100, "metrics": {"rmse": 50.12, "positive_error_p95": 69.5}},
                {"rows": 100, "metrics": {"rmse": 50.12, "positive_error_p95": 69.5}},
            ],
            "pseudo_groups": {
                "pg0": {"rows": 100, "rmse": 48.10},
                "pg1": {"rows": 100, "rmse": 48.10},
            },
        }

        # Negative case: single-tree c_hgb_log1p strictly rejected
        dec_tree = _gate_candidate_eval(
            "C", parent_eval, cand_eval,
            entity_count=None, baseline_eval=None,
            candidate_family="hgb", candidate_id="c_hgb_log1p",
            allow_cond_nasa_tail=True, allow_pareto_nasa_rescue=True,
        )
        self.assertEqual(dec_tree["decision"], "keep_current")
        self.assertEqual(dec_tree["primary_reason"], "no_primary_gain")

        # Direct v12_gate also enforces family block when candidate_family is passed
        dec_tree_direct = v12_gate(
            "C", parent_eval, cand_eval,
            allow_pareto_nasa_rescue=True, candidate_family="hgb", candidate_id="c_hgb_log1p",
        )
        self.assertEqual(dec_tree_direct["decision"], "keep_current")

        # Positive case: heterogeneous ensemble rescued & accepted by Stage-3 host adoption
        dec_ens = _gate_candidate_eval(
            "C", parent_eval, cand_eval,
            entity_count=None, baseline_eval=None,
            candidate_family="ensemble", candidate_id="c_ens_asym_man",
            allow_cond_nasa_tail=True, allow_pareto_nasa_rescue=True,
        )
        self.assertEqual(dec_ens["decision"], "adopt_candidate")
        self.assertEqual(dec_ens["primary_reason"], "adopt_pareto_nasa_rescue")
        self.assertTrue(
            host_primary_gain_ok(
                "C", 50.0, 50.12, local_primary=50.12, verified_reason=dec_ens["primary_reason"]
            )
        )
        # Unified host adoption also accepts adopt_pareto_major_rescue (no dead-end mismatch)
        self.assertTrue(
            host_primary_gain_ok(
                "C", 50.0, 50.12, local_primary=50.12, verified_reason="adopt_pareto_major_rescue"
            )
        )
        # Normal adopt reason still requires strict RMSE improvement
        self.assertFalse(
            host_primary_gain_ok("C", 50.0, 50.12, local_primary=50.12, verified_reason="adopt")
        )

    def test_task_c_positive_drift_blend_rescue_and_parity(self):
        """NASA-best heterogeneous ensemble is included in parent-child blend pool, survives reload, and keeps parity."""
        rows_tr = _make_dummy_c_rows(260, seed=911, n_regimes=3)
        rows_va = _make_dummy_c_rows(120, seed=912, n_regimes=3)
        x_tr, y_tr, *_ = extract_dataset("C", rows_tr)
        x_va, y_va, *_ = extract_dataset("C", rows_va)

        base_c = self._dummy_base_bundle("C", seed=42)
        parent_preds = predict_batch(base_c, x_va)
        parent_eval = compute_validation_metrics("C", parent_preds, y_va, x_val=x_va)

        raw = race_candidates("C", 1, base_c, x_tr, y_tr, None, x_va, y_va, cpu_budget_s=10.0, seed=42)
        evaluated = _evaluate_and_refine_candidates(
            "C", base_c, parent_preds, parent_eval, parent_eval,
            raw, x_va, y_va, None,
            allow_cond_nasa_tail=True, allow_pareto_nasa_rescue=True,
        )
        eligible = [c for c in evaluated if c["gate"]["decision"] == "adopt_candidate"]
        self.assertTrue(eligible, "Expected at least one eligible Task C candidate")

        chosen = eligible[0]
        with tempfile.TemporaryDirectory() as tmp:
            save_bundle(chosen["model_obj"], tmp)
            pkl_bytes = (Path(tmp) / HYBRID_MODEL_FILENAME).stat().st_size
            self.assertLessEqual(pkl_bytes, MAX_BUNDLE_PICKLE_BYTES)
            reloaded = load_bundle("C", tmp)

        rel_preds = predict_batch(reloaded, x_va)
        rel_eval = compute_validation_metrics("C", rel_preds, y_va, x_val=x_va)
        ver_gate = _gate_candidate_eval(
            "C", parent_eval, rel_eval,
            entity_count=None, baseline_eval=parent_eval,
            candidate_family=reloaded.family, candidate_id=chosen["candidate_id"],
            allow_cond_nasa_tail=True, allow_pareto_nasa_rescue=True,
        )
        self.assertEqual(ver_gate["decision"], "adopt_candidate")
        self.assertTrue(
            host_primary_gain_ok(
                "C",
                parent_eval["metrics"]["rmse"],
                rel_eval["metrics"]["rmse"],
                local_primary=rel_eval["metrics"]["rmse"],
                verified_reason=ver_gate["primary_reason"],
            )
        )

        # Strict batch vs predict_one parity
        for i in range(15):
            one = predict_one(reloaded, rows_va[i]["inputs"])["outputs"]["value"]
            self.assertLess(abs(float(one) - float(rel_preds[i])), 1e-10)


if __name__ == "__main__":
    unittest.main()
