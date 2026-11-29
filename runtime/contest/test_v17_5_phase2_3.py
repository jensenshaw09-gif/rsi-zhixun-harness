"""V17.5 Phase 2 & 3 tests: GDRO/pure-dimless B, IW drift, pseudo-groups gate, simplex opt, anti-overfit & C ordering."""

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

from trainer_harness.evaluation.v12_gate import (  # noqa: E402
    compute_validation_metrics,
    v12_gate,
)
from trainer_harness.executor.hybrid_features import (  # noqa: E402
    B_PURE_DIMLESS_IDX,
    TaskBFeatureTransformer,
    build_pseudo_group_keys,
    extract_dataset,
    feature_drift_summary,
    unlabeled_covariate_shift,
)
from trainer_harness.executor.hybrid_models import (  # noqa: E402
    HYBRID_MODEL_FILENAME,
    MAX_ACTIVE_TREES,
    MAX_BUNDLE_PICKLE_BYTES,
    MAX_COMPONENTS,
    HybridBundle,
    HybridComponent,
    blend_bundles,
    load_bundle,
    predict_batch,
    predict_one,
    race_candidates,
    save_bundle,
)
from trainer_harness.planner.v9_decision import CANDIDATE_SYSTEM  # noqa: E402

import contest_submission as cs  # noqa: E402
from test_hybrid_models import (  # noqa: E402
    _make_dummy_a_rows,
    _make_dummy_b_rows,
    _make_dummy_c_rows,
    _write_dummy_mlp,
)


class V175Phase2And3Tests(unittest.TestCase):
    def _dummy_base_bundle(self, key: str, seed: int = 42) -> HybridBundle:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoint.npz"
            _write_dummy_mlp(ckpt, key, seed=seed)
            return load_bundle(key, ckpt)

    def test_pure_dimless_scale_invariance_and_parity(self):
        rows_b = _make_dummy_b_rows(40, seed=101)
        x_b, *_ = extract_dataset("B", rows_b)
        tb = TaskBFeatureTransformer().fit(x_b)
        pure = tb.transform_pure_dimless(x_b)
        self.assertEqual(pure.shape, (40, 52))
        self.assertTrue(np.isfinite(pure).all())
        for i in range(len(x_b)):
            np.testing.assert_allclose(tb.transform_pure_dimless_list(x_b[i].tolist()), pure[i], atol=1e-12)

        # Scaling all absolute energy/amplitude columns by 10x should preserve pure dimensionless features
        # (only keeping log-ratios of same-scaled H/V pairs).
        x_scaled = x_b.copy()
        pure_set = set(B_PURE_DIMLESS_IDX)
        for col in range(17):
            if col not in pure_set:
                x_scaled[:, col] *= 10.0
                x_scaled[:, col + 17] *= 10.0
        pure_scaled = tb.transform_pure_dimless(x_scaled)
        np.testing.assert_allclose(pure_scaled[:, :27], pure[:, :27], atol=1e-12)
        np.testing.assert_allclose(pure_scaled[:, 44:50], pure[:, 44:50], atol=1e-5)

    def test_unlabeled_covariate_shift_low_vs_high_drift_and_iw_candidates(self):
        rng = np.random.default_rng(202)
        x_tr = rng.normal(0.0, 1.0, (120, 24))
        x_va_low = rng.normal(0.0, 1.0, (60, 24))
        low_res = unlabeled_covariate_shift(x_tr, x_va_low, seed=42)
        self.assertFalse(low_res["triggered"])
        self.assertIsNone(low_res["weights"])

        x_va_high = rng.normal(2.5, 1.0, (60, 24))
        high_res = unlabeled_covariate_shift(x_tr, x_va_high, seed=42)
        self.assertTrue(high_res["triggered"])
        self.assertGreaterEqual(high_res["domain_auc"], 0.65)
        w = high_res["weights"]
        self.assertIsNotNone(w)
        self.assertEqual(w.shape, (120,))
        self.assertTrue(np.all((w >= 0.249) & (w <= 4.001)))

        # Tiny sample fallback
        tiny_res = unlabeled_covariate_shift(x_tr[:10], x_va_low[:10], seed=42)
        self.assertIsNone(tiny_res["weights"])

        # Task A: low drift produces no a_lr_iw; high drift produces a_lr_iw with batch/one parity
        rows_a_tr = _make_dummy_a_rows(120, seed=11)
        rows_a_va_low = _make_dummy_a_rows(60, seed=12)
        x_a_tr, y_a_tr, *_ = extract_dataset("A", rows_a_tr)
        x_a_va_low, y_a_va_low, *_ = extract_dataset("A", rows_a_va_low)
        base_a = self._dummy_base_bundle("A")
        low_shift_a = {"domain_auc": 0.52, "mean_abs_z_shift": 0.05, "triggered": False, "weights": None}
        recs_a_low = race_candidates(
            "A", 1, base_a, x_a_tr, y_a_tr, None, x_a_va_low, y_a_va_low,
            cpu_budget_s=10.0, seed=42, shift_info=low_shift_a,
        )
        self.assertNotIn("a_lr_iw", {r["candidate_id"] for r in recs_a_low})

        rows_a_va_hi = _make_dummy_a_rows(60, seed=13)
        x_a_tr_hi = x_a_tr.copy()
        split_i = int(len(x_a_tr_hi) * 0.70)
        x_a_tr_hi[split_i:] = x_a_tr_hi[split_i:] + 3.0
        x_a_va_hi, y_a_va_hi, *_ = extract_dataset("A", rows_a_va_hi)
        recs_a_hi = race_candidates(
            "A", 1, base_a, x_a_tr_hi, y_a_tr, None, x_a_va_hi, y_a_va_hi, cpu_budget_s=10.0, seed=42,
            phase1_config={"enable_a_train_only_chrono_shift": True},
        )
        self.assertIn("a_lr_iw", {r["candidate_id"] for r in recs_a_hi})
        rec_a_iw = next(r for r in recs_a_hi if r["candidate_id"] == "a_lr_iw")
        with tempfile.TemporaryDirectory() as tmp:
            save_bundle(rec_a_iw["model_obj"], tmp)
            rel = load_bundle("A", tmp)
            bp = predict_batch(rel, x_a_va_hi[:5])
            for i in range(5):
                op = [o["score"] for o in predict_one(rel, rows_a_va_hi[i]["inputs"])["outputs"]]
                self.assertLess(float(np.max(np.abs(bp[i] - np.array(op)))), 1e-10)

    def test_pseudo_group_gate_blocks_subgroup_collapse_without_meta(self):
        rows_b = _make_dummy_b_rows(240, seed=303)
        x_b, y_b, *_ = extract_dataset("B", rows_b)
        pg = build_pseudo_group_keys("B", x_b, y_b, seed=42)
        self.assertIsNotNone(pg)
        self.assertGreaterEqual(len(set(pg)), 2)

        # Parent has uniform +30 error; candidate collapses the smallest pseudo-group to +48 (+18 > max(15, 0.25*30))
        # while improving the remaining rows to +8 so global RMSE and both odd/even panels improve!
        least_pg = min(set(pg), key=lambda g: pg.count(g))
        is_first = np.array([g == least_pg for g in pg], dtype=bool)
        p_pred = y_b + 30.0
        c_pred = y_b + np.where(is_first, 48.0, 8.0)
        p_ev = compute_validation_metrics("B", p_pred, y_b, x_val=x_b)
        c_ev = compute_validation_metrics("B", c_pred, y_b, x_val=x_b)
        self.assertIsNotNone(p_ev["pseudo_groups"])
        self.assertIsNotNone(p_ev["panels"])
        self.assertLess(c_ev["metrics"]["rmse"], p_ev["metrics"]["rmse"])
        res = v12_gate("B", p_ev, c_ev, entity_count=None, baseline_eval=p_ev)
        self.assertEqual(res["decision"], "keep_current")
        self.assertTrue(
            res["primary_reason"].startswith("pseudo_group_"),
            msg=res["primary_reason"],
        )

        # Balanced improvement passes both panel & pseudo-group guards
        c_good = y_b + 23.0
        c_good_ev = compute_validation_metrics("B", c_good, y_b, x_val=x_b)
        res_good = v12_gate("B", p_ev, c_good_ev, entity_count=None, baseline_eval=p_ev)
        self.assertEqual(res_good["decision"], "adopt_candidate")

    def test_task_b_gdro_pure_dimless_simplex_and_anti_overfit_guards(self):
        rows_tr = _make_dummy_b_rows(240, seed=401)
        rows_va = _make_dummy_b_rows(70, seed=402)
        for r in rows_va:
            for ch in ("horizontal", "vertical"):
                r["inputs"]["features"][ch]["rms"] *= 8.0
                r["inputs"]["features"][ch]["peak"] *= 8.0
        x_tr, y_tr, *_ = extract_dataset("B", rows_tr)
        x_va, y_va, *_ = extract_dataset("B", rows_va)
        base_b = self._dummy_base_bundle("B")

        recs = race_candidates("B", 1, base_b, x_tr, y_tr, None, x_va, y_va, cpu_budget_s=12.0, seed=42)
        by_id = {r["candidate_id"]: r for r in recs}
        self.assertNotIn("b_dimless_sqrt_iw", by_id)
        for cid in ("b_dimless_sqrt_gdro", "b_pure_dimless_sqrt", "b_ens_simplex"):
            self.assertIn(cid, by_id)
            b = by_id[cid]["model_obj"]
            self.assertLessEqual(len(b.components), MAX_COMPONENTS)
            self.assertLessEqual(sum(1 for c in b.components if c.family.startswith("hgb")), MAX_ACTIVE_TREES)
            with tempfile.TemporaryDirectory() as tmp:
                save_bundle(b, tmp)
                rel = load_bundle("B", tmp)
                bp = predict_batch(rel, x_va[:6])
                np.testing.assert_allclose(bp, by_id[cid]["val_preds"][:6], atol=1e-10)
                for i in range(6):
                    op = predict_one(rel, rows_va[i]["inputs"])["outputs"]["value"]
                    self.assertLess(abs(float(bp[i]) - float(op)), 1e-9)

        # Chained residual stacking MUST be blocked when parent already has any residual component
        res_parent = next(r["model_obj"] for r in recs if r["candidate_id"] == "b_resid_hgb_mse_d4")
        self.assertTrue(any(c.is_residual for c in res_parent.components))
        recs_r2_from_res = race_candidates("B", 2, res_parent, x_tr, y_tr, None, x_va, y_va, cpu_budget_s=12.0, seed=43)
        r2_ids = {r["candidate_id"] for r in recs_r2_from_res}
        self.assertNotIn("b_resid_parent_ridge_g40", r2_ids)
        self.assertNotIn("b_resid_parent_hgb_g40", r2_ids)

        # compute_drift_profile must block b_resid_parent_* on same-window and tiny-delta (+16 rows)
        p_eval = compute_validation_metrics("B", predict_batch(by_id["b_dimless_sqrt"]["model_obj"], x_va), y_va, x_val=x_va)
        drift = feature_drift_summary(x_tr, x_va)
        shift = unlabeled_covariate_shift(x_tr, x_va, seed=42)
        dp_same = cs.compute_drift_profile(
            "B", 2, by_id["b_dimless_sqrt"]["model_obj"], p_eval,
            {"round_index": 1, "train_sha256": "h1", "train_rows": 7032},
            {"sha256": "h1", "rows": 7032},
            drift, shift, new_entities_seen=True, tail_regressed=True, wall_limit=120.0, race_budget=16.0,
        )
        self.assertFalse(dp_same["allow_b_parent_residual"])

        dp_tiny = cs.compute_drift_profile(
            "B", 5, by_id["b_dimless_sqrt"]["model_obj"], p_eval,
            {"round_index": 1, "train_sha256": "h1", "train_rows": 7032},
            {"sha256": "h2", "rows": 7048},
            drift, shift, new_entities_seen=True, tail_regressed=True, wall_limit=120.0, race_budget=16.0,
        )
        self.assertFalse(dp_tiny["allow_b_parent_residual"])

        dp_grow = cs.compute_drift_profile(
            "B", 5, by_id["b_dimless_sqrt"]["model_obj"], p_eval,
            {"round_index": 1, "train_sha256": "h1", "train_rows": 7032},
            {"sha256": "h2", "rows": 7800},
            drift, shift, new_entities_seen=False, tail_regressed=False, wall_limit=120.0, race_budget=16.0,
        )
        self.assertTrue(dp_grow["allow_b_parent_residual"])

        # Enforce 1.2 MB soft budget & duplicate non-tree component cap across multi-round blends
        self.assertLessEqual(MAX_BUNDLE_PICKLE_BYTES, 1_200_000)
        b_cur = by_id["b_ens_simplex"]["model_obj"]
        for k in range(4):
            b_cur = blend_bundles(by_id["b_dimless_ridge_sqrt"]["model_obj"], b_cur, 0.5, candidate_id=f"dup_{k}")
        ridge_copies = sum(1 for c in b_cur.components if c.name == "b_dimless_ridge_sqrt")
        self.assertLessEqual(ridge_copies, 2)
        with tempfile.TemporaryDirectory() as tmp:
            save_bundle(b_cur, tmp)
            self.assertLess((Path(tmp) / HYBRID_MODEL_FILENAME).stat().st_size, 1_200_000)

        # Outlier <3-row cluster in Task B GDRO must not crash or disable OOF DRO
        rows_out = _make_dummy_b_rows(180, seed=409)
        for ch in ("horizontal", "vertical"):
            rows_out[0]["inputs"]["features"][ch]["rms"] *= 1e4
            rows_out[0]["inputs"]["features"][ch]["kurtosis"] += 50.0
        x_out, y_out, *_ = extract_dataset("B", rows_out)
        recs_out = race_candidates("B", 1, base_b, x_out, y_out, None, x_va, y_va, cpu_budget_s=12.0, seed=42)
        self.assertIn("b_dimless_sqrt_gdro", {r["candidate_id"] for r in recs_out})

    def test_task_c_priority_ordering_simplex_and_prompt_contract(self):
        rows_tr = _make_dummy_c_rows(240, seed=501, n_regimes=3)
        rows_va = _make_dummy_c_rows(70, seed=502, n_regimes=3)
        x_tr, y_tr, *_ = extract_dataset("C", rows_tr)
        x_va, y_va, *_ = extract_dataset("C", rows_va)
        base_c = self._dummy_base_bundle("C")

        recs = race_candidates("C", 1, base_c, x_tr, y_tr, None, x_va, y_va, cpu_budget_s=16.0, seed=42)
        cids = [r["candidate_id"] for r in recs]
        self.assertIn("c_ens_simplex", cids)
        # Dual-tail & q42 must run ahead of legacy c_resid_ridge_quad and ahead of c_hgb_log1p_d5
        self.assertLess(cids.index("c_hgb_log1p"), cids.index("c_hgb_dual_tail_d5"))
        self.assertLess(cids.index("c_hgb_dual_tail_d5"), cids.index("c_hgb_q42_d5"))
        self.assertLess(cids.index("c_hgb_q42_d5"), cids.index("c_hgb_log1p_d5"))
        self.assertLess(cids.index("c_hgb_log1p_d5"), cids.index("c_resid_ridge_quad"))

        rec_s = next(r for r in recs if r["candidate_id"] == "c_ens_simplex")
        b_s = rec_s["model_obj"]
        self.assertLessEqual(sum(1 for c in b_s.components if c.family.startswith("hgb")), MAX_ACTIVE_TREES)
        self.assertAlmostEqual(sum(c.weight for c in b_s.components if not c.is_residual), 1.0, places=9)
        with tempfile.TemporaryDirectory() as tmp:
            save_bundle(b_s, tmp)
            rel = load_bundle("C", tmp)
            bp = predict_batch(rel, x_va[:6])
            np.testing.assert_allclose(bp, rec_s["val_preds"][:6], atol=1e-10)
            for i in range(6):
                op = predict_one(rel, rows_va[i]["inputs"])["outputs"]["value"]
                self.assertLess(abs(float(bp[i]) - float(op)), 1e-9)

        # Prompt contract unchanged
        self.assertIn("V13 training selector", CANDIDATE_SYSTEM)
        self.assertNotIn("next_round_directive", CANDIDATE_SYSTEM)


if __name__ == "__main__":
    unittest.main()
