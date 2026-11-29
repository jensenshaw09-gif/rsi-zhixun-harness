"""V17.5 Phase 1 unit tests: C manifold, y_cap, quantile/dual-tail HGB, piecewise risk_adjuster, Pareto rescue gate, and tree bloat guard."""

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
    pareto_nasa_rescue_rmse_tol,
    v12_gate,
)
from trainer_harness.executor.hybrid_features import (  # noqa: E402
    TaskCFeatureTransformer,
    extract_dataset,
)
from trainer_harness.executor.hybrid_models import (  # noqa: E402
    HYBRID_MODEL_FILENAME,
    MAX_ACTIVE_TREES,
    MAX_BUNDLE_PICKLE_BYTES,
    MAX_COMPONENTS,
    HybridBundle,
    HybridComponent,
    _parent_residual_bundle,
    blend_bundles,
    load_bundle,
    predict_batch,
    predict_one,
    race_candidates,
    save_bundle,
)

import contest_submission as cs  # noqa: E402
from test_hybrid_models import (  # noqa: E402
    _make_dummy_b_rows,
    _make_dummy_c_rows,
    _write_dummy_mlp,
)


class _Slice2Transformer:
    def transform_hgb(self, x):
        return np.asarray(x, dtype=np.float64)[:, :2]

    def transform_hgb_list(self, row):
        return [float(row[0]), float(row[1])]


class V175Phase1Tests(unittest.TestCase):
    def _dummy_base_bundle(self, key: str, seed: int = 42) -> HybridBundle:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoint.npz"
            _write_dummy_mlp(ckpt, key, seed=seed)
            return load_bundle(key, ckpt)

    def test_task_c_manifold_dims_parity_and_edge_cases(self):
        rng = np.random.default_rng(11)
        x_tr = rng.normal(0.0, 1.0, (120, 24))
        x_tr[:, 21:] = rng.integers(0, 3, size=(120, 3)).astype(np.float64) * 10.0
        y_tr = np.linspace(5.0, 350.0, 120)
        x_va = rng.normal(0.2, 1.2, (24, 24))
        x_va[:, 21:] = rng.integers(0, 3, size=(24, 3)).astype(np.float64) * 10.0

        tc = TaskCFeatureTransformer(seed=42).fit(x_tr, y_tr)
        self.assertEqual(tc.transform_hgb_hi(x_va).shape, (24, 28))
        self.assertEqual(tc.transform_quad_hi(x_va).shape, (24, 49))

        h_m = tc.transform_hgb_manifold(x_va)
        q_m = tc.transform_quad_manifold(x_va)
        h_j, q_j = tc.transform_hgb_and_quad_manifold(x_va)
        self.assertEqual(h_m.shape, (24, 35))
        self.assertEqual(q_m.shape, (24, 56))
        np.testing.assert_allclose(h_m, h_j, atol=1e-12)
        np.testing.assert_allclose(q_m, q_j, atol=1e-12)
        np.testing.assert_allclose(h_m[:, :28], tc.transform_hgb_hi(x_va), atol=1e-12)
        np.testing.assert_allclose(q_m[:, :49], tc.transform_quad_hi(x_va), atol=1e-12)

        sig_r, sig_d = tc.manifold_signals(x_va)
        for i in range(len(x_va)):
            row = x_va[i].tolist()
            np.testing.assert_allclose(tc.transform_hgb_manifold_list(row), h_m[i], atol=1e-12)
            np.testing.assert_allclose(tc.transform_quad_manifold_list(row), q_m[i], atol=1e-12)
            r_one, d_one = tc.manifold_signals_list(row)
            self.assertAlmostEqual(r_one, float(sig_r[i]), places=11)
            self.assertAlmostEqual(d_one, float(sig_d[i]), places=11)

        # Single-regime + tiny sample (<5 rows) edge case
        tc_tiny = TaskCFeatureTransformer(max_regimes=1, seed=7).fit(x_tr[:3], y_tr[:3])
        h_tiny = tc_tiny.transform_hgb_manifold(x_va[:4])
        self.assertEqual(h_tiny.shape, (4, 35))
        self.assertTrue(np.isfinite(h_tiny).all())
        for i in range(4):
            np.testing.assert_allclose(tc_tiny.transform_hgb_manifold_list(x_va[i].tolist()), h_tiny[i], atol=1e-12)

        # Backward compatibility when manifold attributes are absent (legacy pickle)
        tc_old = TaskCFeatureTransformer(seed=42).fit(x_tr)
        del tc_old.manifold_mean_
        del tc_old.manifold_basis_
        del tc_old.manifold_sigma_
        h_old = tc_old.transform_hgb_manifold(x_va[:3])
        self.assertEqual(h_old.shape, (3, 35))
        np.testing.assert_allclose(h_old[:, 28:34], 0.0, atol=1e-12)
        np.testing.assert_allclose(tc_old.transform_hgb_manifold_list(x_va[0].tolist()), h_old[0], atol=1e-12)

    def test_c_phase1_models_y_cap_and_roundtrip_parity(self):
        rows_tr = _make_dummy_c_rows(360, seed=15, n_regimes=3)
        rows_va = _make_dummy_c_rows(90, seed=16, n_regimes=3)
        x_tr, y_tr, *_ = extract_dataset("C", rows_tr)
        x_va, y_va, *_ = extract_dataset("C", rows_va)
        base_c = self._dummy_base_bundle("C")

        recs = race_candidates("C", 1, base_c, x_tr, y_tr, None, x_va, y_va, cpu_budget_s=20.0, seed=42)
        by_id = {r["candidate_id"]: r for r in recs}

        for cid in (
            "c_ridge_quad_man",
            "c_hgb_dual_tail_d5",
            "c_hgb_q42_d5",
            "c_ens_dual_tail_man",
            "c_ens_d5_dual_guard",
            "c_ens_nasa_shield_man",
            "c_ens_d5_manifold",
        ):
            self.assertIn(cid, by_id)
            rec = by_id[cid]
            b = rec["model_obj"]
            self.assertIsNotNone(b.y_cap)
            with tempfile.TemporaryDirectory() as tmp:
                save_bundle(b, tmp)
                rel = load_bundle("C", tmp)
                bp = predict_batch(rel, x_va[:10])
                np.testing.assert_allclose(bp, rec["val_preds"][:10], atol=1e-10)
                for i in range(10):
                    op = predict_one(rel, rows_va[i]["inputs"])["outputs"]["value"]
                    self.assertLess(abs(float(bp[i]) - float(op)), 1e-10)

        # Extreme OOD input must stay clamped <= y_cap on c_ridge_quad_a100
        ridge_b = by_id["c_ridge_quad_a100"]["model_obj"]
        x_ood = x_va[:5].copy()
        x_ood[:, :21] *= 15.0
        x_ood[:, 21:] += 500.0
        ood_preds = predict_batch(ridge_b, x_ood)
        self.assertTrue(np.all(ood_preds <= float(ridge_b.y_cap) + 1e-12))
        for i in range(5):
            op = predict_one(ridge_b, {"sensors": x_ood[i, :21].tolist(), "settings": x_ood[i, 21:].tolist()})["outputs"]["value"]
            self.assertLessEqual(float(op), float(ridge_b.y_cap) + 1e-12)

    def test_piecewise_risk_adjuster_ignores_residuals_and_clears_on_blend(self):
        rng = np.random.default_rng(21)
        rows_tr = _make_dummy_c_rows(240, seed=21, n_regimes=3)
        rows_va = _make_dummy_c_rows(40, seed=22, n_regimes=3)
        x_tr, y_tr, *_ = extract_dataset("C", rows_tr)
        x_va, y_va, *_ = extract_dataset("C", rows_va)
        tc = TaskCFeatureTransformer(seed=42).fit(x_tr, y_tr)
        base_c = self._dummy_base_bundle("C")

        # 1. With only 1 convex component + 1 residual component (constant shift), sigma_ens MUST be 0 (Trap 2).
        # Set lambda_recon=0 so only sigma_ens could shift mu<180 -> total shift must be exactly 0.
        res_comp = HybridComponent(
            name="const_res",
            family="ridge",
            weight=0.5,
            transformer=tc,
            transform_mode="quad_hi",
            coef=np.zeros(49, dtype=np.float64),
            intercept=40.0,
            is_residual=True,
        )
        ra_sigma_only = {
            "split_threshold": 180.0,
            "lambda_sigma": 0.5,
            "lambda_recon": 0.0,
            "delta_max": 12.0,
            "d_regime_ood_thr": 50.0,
            "ood_upper_slope": 0.0,
            "ood_max_pull": 20.0,
            "transformer": tc,
        }
        b_no_ra = HybridBundle(
            dataset_key="C",
            task="regression",
            family="test",
            round_index=1,
            base_mlp=base_c.base_mlp,
            base_mlp_bytes=base_c.base_mlp_bytes,
            components=[HybridComponent(name="base_mlp", family="base_mlp", weight=1.0), res_comp],
            risk_adjuster=None,
        )
        b_with_ra = HybridBundle(
            dataset_key="C",
            task="regression",
            family="test",
            round_index=1,
            base_mlp=base_c.base_mlp,
            base_mlp_bytes=base_c.base_mlp_bytes,
            components=[HybridComponent(name="base_mlp", family="base_mlp", weight=1.0), res_comp],
            risk_adjuster=ra_sigma_only,
        )
        np.testing.assert_allclose(predict_batch(b_with_ra, x_va), predict_batch(b_no_ra, x_va), atol=1e-12)

        # 2. With 2 divergent convex components: mu < 180 shifts down (<= delta_max), mu >= 180 does NOT shift down
        c1 = HybridComponent(
            name="c_low", family="ridge", weight=0.5, transformer=tc, transform_mode="quad_hi",
            coef=np.zeros(49, dtype=np.float64), intercept=80.0,
        )
        c2 = HybridComponent(
            name="c_high", family="ridge", weight=0.5, transformer=tc, transform_mode="quad_hi",
            coef=np.zeros(49, dtype=np.float64), intercept=140.0,
        )  # mu = 110 < 180, sigma_ens = 30
        b_low_raw = HybridBundle(
            dataset_key="C", task="regression", family="test", round_index=1,
            base_mlp=base_c.base_mlp, base_mlp_bytes=base_c.base_mlp_bytes, components=[c1, c2],
        )
        b_low_cal = HybridBundle(
            dataset_key="C", task="regression", family="test", round_index=1,
            base_mlp=base_c.base_mlp, base_mlp_bytes=base_c.base_mlp_bytes, components=[c1, c2],
            risk_adjuster=ra_sigma_only,
        )
        # shift = min(0.5 * 30, 12.0) = 12.0 -> 110 - 12 = 98.0
        np.testing.assert_allclose(predict_batch(b_low_cal, x_va[:5]), 98.0, atol=1e-12)

        c1_hi = HybridComponent(
            name="c_h1", family="ridge", weight=0.5, transformer=tc, transform_mode="quad_hi",
            coef=np.zeros(49, dtype=np.float64), intercept=180.0,
        )
        c2_hi = HybridComponent(
            name="c_h2", family="ridge", weight=0.5, transformer=tc, transform_mode="quad_hi",
            coef=np.zeros(49, dtype=np.float64), intercept=260.0,
        )  # mu = 220 in [180, 250) -> NO downward shift when d_regime <= d_ood_thr
        b_hi_cal = HybridBundle(
            dataset_key="C", task="regression", family="test", round_index=1,
            base_mlp=base_c.base_mlp, base_mlp_bytes=base_c.base_mlp_bytes, components=[c1_hi, c2_hi],
            risk_adjuster=ra_sigma_only,
        )
        np.testing.assert_allclose(predict_batch(b_hi_cal, x_va[:5]), 220.0, atol=1e-12)

        # 3. For mu >= 250, lambda_hi_sigma pulls down overprediction variance bounded by delta_hi_max
        c1_top = HybridComponent(
            name="c_t1", family="ridge", weight=0.5, transformer=tc, transform_mode="quad_hi",
            coef=np.zeros(49, dtype=np.float64), intercept=230.0,
        )
        c2_top = HybridComponent(
            name="c_t2", family="ridge", weight=0.5, transformer=tc, transform_mode="quad_hi",
            coef=np.zeros(49, dtype=np.float64), intercept=310.0,
        )  # mu = 270 >= 250, sigma_ens = 40
        ra_hi = {
            **ra_sigma_only,
            "high_threshold": 250.0,
            "lambda_hi_sigma": 0.35,
            "delta_hi_max": 20.0,
        }
        b_top_cal = HybridBundle(
            dataset_key="C", task="regression", family="test", round_index=1,
            base_mlp=base_c.base_mlp, base_mlp_bytes=base_c.base_mlp_bytes, components=[c1_top, c2_top],
            risk_adjuster=ra_hi,
        )
        # shift = min(0.35 * 40, 20.0) = 14.0 -> 270 - 14 = 256.0
        np.testing.assert_allclose(predict_batch(b_top_cal, x_va[:5]), 256.0, atol=1e-12)
        for i in range(5):
            op = predict_one(b_top_cal, rows_va[i]["inputs"])["outputs"]["value"]
            self.assertAlmostEqual(float(op), 256.0, places=10)

        # Roundtrip + predict_one parity with risk_adjuster
        with tempfile.TemporaryDirectory() as tmp:
            save_bundle(b_low_cal, tmp)
            rel = load_bundle("C", tmp)
            self.assertIsNotNone(rel.risk_adjuster)
            bp = predict_batch(rel, x_va[:5])
            for i in range(5):
                op = predict_one(rel, rows_va[i]["inputs"])["outputs"]["value"]
                self.assertLess(abs(float(bp[i]) - float(op)), 1e-12)

        # blend_bundles clears risk_adjuster on non-trivial alpha>0, while alpha=0 preserves parent_bundle;
        # _parent_residual_bundle inherits parent_bundle.risk_adjuster consistently with L3668 training residuals.
        blended = blend_bundles(b_low_cal, base_c, 0.5, candidate_id="b_clear")
        self.assertIsNone(blended.risk_adjuster)
        blended_zero = blend_bundles(base_c, b_low_cal, 0.0, candidate_id="b_zero")
        self.assertIsNotNone(blended_zero.risk_adjuster)
        np.testing.assert_allclose(predict_batch(blended_zero, x_va), predict_batch(b_low_cal, x_va), atol=1e-12)
        res_b = _parent_residual_bundle(b_low_cal, [(res_comp, 0.2)], family="residual_ridge")
        self.assertIsNotNone(res_b.risk_adjuster)
        self.assertEqual(res_b.risk_adjuster["lambda_sigma"], b_low_cal.risk_adjuster["lambda_sigma"])
        res_zero = _parent_residual_bundle(b_low_cal, [(res_comp, 0.0)], family="residual_ridge")
        np.testing.assert_allclose(predict_batch(res_zero, x_va), predict_batch(b_low_cal, x_va), atol=1e-12)

    def test_pareto_nasa_rescue_gate_and_tol(self):
        y_real = np.concatenate([np.full(40, 50.0), np.full(40, 300.0)])
        p_real = y_real + np.concatenate([np.full(40, 20.0), np.full(38, -20.0), np.full(2, -210.0)])
        # Parent RMSE ~ 38.63, tol ~ 0.193; choose -36.4 on 38 rows so d_rmse is ~ +0.11 <= tol while NASA drops >90%
        c_real = y_real + np.concatenate([np.full(40, 19.5), np.full(38, -36.4), np.full(2, -165.0)])
        base_ev = compute_validation_metrics("C", y_real + 45.0, y_real)
        p_ev = compute_validation_metrics("C", p_real, y_real)
        c_ev = compute_validation_metrics("C", c_real, y_real)
        d_rmse = c_ev["metrics"]["rmse"] - p_ev["metrics"]["rmse"]
        tol = pareto_nasa_rescue_rmse_tol(p_ev["metrics"]["rmse"])
        self.assertGreater(d_rmse, 0.0)
        self.assertLessEqual(d_rmse, tol)
        self.assertLess(c_ev["metrics"]["nasa_mean"], p_ev["metrics"]["nasa_mean"] * 0.5)

        # Default gate rejects with no_primary_gain
        res_def = v12_gate("C", p_ev, c_ev, baseline_eval=base_ev, allow_pareto_nasa_rescue=False)
        self.assertEqual(res_def["decision"], "keep_current")
        self.assertEqual(res_def["primary_reason"], "no_primary_gain")

        # Baseline floor is non-negotiable even with allow_pareto_nasa_rescue=True
        res_floor = v12_gate("C", p_ev, c_ev, baseline_eval=p_ev, allow_pareto_nasa_rescue=True)
        self.assertEqual(res_floor["decision"], "keep_current")
        self.assertEqual(res_floor["primary_reason"], "below_baseline_floor")

        # Pareto rescue gate adopts
        res_par = v12_gate("C", p_ev, c_ev, baseline_eval=base_ev, allow_pareto_nasa_rescue=True)
        self.assertEqual(res_par["decision"], "adopt_candidate")
        self.assertEqual(res_par["primary_reason"], "adopt_pareto_nasa_rescue")

        # If positive_error_p95 worsens even slightly, Pareto rescue MUST reject
        c_bad_gp95 = c_real.copy()
        c_bad_gp95[0:5] += 2.0
        c_ev_bad_gp95 = compute_validation_metrics("C", c_bad_gp95, y_real)
        res_bad_gp95 = v12_gate("C", p_ev, c_ev_bad_gp95, baseline_eval=base_ev, allow_pareto_nasa_rescue=True)
        self.assertEqual(res_bad_gp95["decision"], "keep_current")
        self.assertEqual(res_bad_gp95["primary_reason"], "c_p95_regressed")

        # If low_rul_p95 worsens even when global positive_error_p95 is non-worse, Pareto rescue MUST reject
        y_mix = np.concatenate([np.full(40, 50.0), np.full(40, 300.0)])
        p_mix = y_mix + np.concatenate([np.full(36, 10.0), np.full(4, 15.0), np.full(6, 25.0), np.full(32, -20.0), np.full(2, -210.0)])
        c_mix_low = y_mix + np.concatenate([np.full(36, 9.5), np.full(4, 15.8), np.full(6, 24.5), np.full(32, -36.5), np.full(2, -165.0)])
        p_mix_ev = compute_validation_metrics("C", p_mix, y_mix)
        c_mix_ev = compute_validation_metrics("C", c_mix_low, y_mix)
        res_bad_low = v12_gate("C", p_mix_ev, c_mix_ev, baseline_eval=base_ev, allow_pareto_nasa_rescue=True)
        self.assertEqual(res_bad_low["decision"], "keep_current")
        self.assertEqual(res_bad_low["primary_reason"], "c_low_rul_tail_worsened")

        # If RMSE rise exceeds pareto_tol, Pareto rescue MUST reject
        c_too_high_rmse = y_real + np.concatenate([np.full(40, 19.5), np.full(38, -42.0), np.full(2, -165.0)])
        c_ev_high = compute_validation_metrics("C", c_too_high_rmse, y_real)
        res_high = v12_gate("C", p_ev, c_ev_high, baseline_eval=base_ev, allow_pareto_nasa_rescue=True)
        self.assertEqual(res_high["decision"], "keep_current")
        self.assertEqual(res_high["primary_reason"], "no_primary_gain")

    def test_tree_bloat_guard_bounds_active_trees_and_pickle_size(self):
        rows_tr = _make_dummy_b_rows(240, seed=31)
        rows_va = _make_dummy_b_rows(60, seed=32)
        x_tr, y_tr, *_ = extract_dataset("B", rows_tr)
        x_va, y_va, *_ = extract_dataset("B", rows_va)
        base_b = self._dummy_base_bundle("B")

        b_cur = base_b
        for r in range(1, 11):
            recs = race_candidates("B", r, b_cur, x_tr, y_tr, None, x_va, y_va, cpu_budget_s=12.0, seed=42 + r)
            cand_tree = next(rec["model_obj"] for rec in recs if rec["candidate_id"] == "b_dimless_sqrt")
            b_cur = cand_tree if r == 1 else blend_bundles(cand_tree, b_cur, 0.55, candidate_id=f"r{r}")
            # Attach residual tree on alternating rounds to mimic B-candidate-10 bloat path
            if r in (4, 8):
                cand_res = next(
                    (rec["model_obj"] for rec in recs if rec["candidate_id"] == "b_resid_parent_hgb_g40"),
                    None,
                )
                if cand_res is not None:
                    b_cur = blend_bundles(cand_res, b_cur, 0.55, candidate_id=f"r{r}_res")

            tree_count = sum(1 for c in b_cur.components if c.family.startswith("hgb"))
            self.assertLessEqual(len(b_cur.components), MAX_COMPONENTS)
            self.assertLessEqual(tree_count, MAX_ACTIVE_TREES)
            self.assertAlmostEqual(sum(c.weight for c in b_cur.components if not c.is_residual), 1.0, places=9)

        with tempfile.TemporaryDirectory() as tmp:
            save_bundle(b_cur, tmp)
            pkl_size = (Path(tmp) / HYBRID_MODEL_FILENAME).stat().st_size
            self.assertLessEqual(pkl_size, MAX_BUNDLE_PICKLE_BYTES)
            rel = load_bundle("B", tmp)
            bp = predict_batch(rel, x_va[:5])
            for i in range(5):
                op = predict_one(rel, rows_va[i]["inputs"])["outputs"]["value"]
                self.assertLess(abs(float(bp[i]) - float(op)), 1e-10)

    def test_c_high_mlp_ood_val_preds_exact_parity(self):
        rows_tr = _make_dummy_c_rows(200, seed=41, n_regimes=3)
        rows_va = _make_dummy_c_rows(60, seed=42, n_regimes=3)
        x_tr, y_tr, *_ = extract_dataset("C", rows_tr)
        x_va, y_va, *_ = extract_dataset("C", rows_va)
        base_c = self._dummy_base_bundle("C")
        last_b = sorted(k for k in base_c.base_mlp.params if k.startswith("b"))[-1]
        base_c.base_mlp.params[last_b][:] = 800.0

        recs = race_candidates("C", 1, base_c, x_tr, y_tr, None, x_va, y_va, cpu_budget_s=20.0, seed=42)
        self.assertGreater(len(recs), 10)
        for rec in recs:
            b = rec["model_obj"]
            bp = predict_batch(b, x_va)
            np.testing.assert_allclose(rec["val_preds"], bp, atol=1e-10)
            self.assertTrue(np.all(bp <= float(b.y_cap) + 1e-12))
            for i in range(3):
                op = predict_one(b, rows_va[i]["inputs"])["outputs"]["value"]
                self.assertLess(abs(float(bp[i]) - float(op)), 1e-10)

    def test_task_b_phase1_config_bloat_guard_toggle(self):
        rows_tr = _make_dummy_b_rows(200, seed=51)
        rows_va = _make_dummy_b_rows(60, seed=52)
        x_tr, y_tr, *_ = extract_dataset("B", rows_tr)
        x_va, y_va, *_ = extract_dataset("B", rows_va)
        base_b = self._dummy_base_bundle("B")

        b_unbounded = base_b
        for r in range(1, 7):
            recs = race_candidates(
                "B", r, b_unbounded, x_tr, y_tr, None, x_va, y_va,
                cpu_budget_s=10.0, seed=42 + r, phase1_config={"enable_tree_bloat_guard": False},
            )
            cand_tree = next(rec["model_obj"] for rec in recs if rec["candidate_id"] == "b_dimless_sqrt")
            b_unbounded = (
                cand_tree
                if r == 1
                else blend_bundles(cand_tree, b_unbounded, 0.55, candidate_id=f"u{r}", enable_tree_bloat_guard=False)
            )
        tree_count_unbounded = sum(1 for c in b_unbounded.components if c.family.startswith("hgb"))
        self.assertGreater(tree_count_unbounded, MAX_ACTIVE_TREES)

        recs_guarded = race_candidates(
            "B", 7, b_unbounded, x_tr, y_tr, None, x_va, y_va,
            cpu_budget_s=10.0, seed=49, phase1_config={"enable_tree_bloat_guard": True},
        )
        blended_guarded = next(rec["model_obj"] for rec in recs_guarded if rec["candidate_id"] == "b_blend_parent_50")
        tree_count_guarded = sum(1 for c in blended_guarded.components if c.family.startswith("hgb"))
        self.assertLessEqual(tree_count_guarded, MAX_ACTIVE_TREES)

    def test_contest_submission_pareto_nasa_rescue_host_receipt(self):
        from unittest.mock import patch
        from sklearn.linear_model import Ridge
        from test_v12_harness import _make_round

        # Construct validation rows where parent has a large high-RUL tail spike (huge NASA),
        # and candidate cuts NASA >=12% with small +d_rmse <= pareto_tol and non-worse P95 / low_p95.
        rows_tr = _make_dummy_c_rows(120, seed=61, n_regimes=1)
        rows_va = _make_dummy_c_rows(80, seed=62, n_regimes=1)
        for i in range(40):
            rows_va[i]["answer"] = 50.0
        for i in range(40, 80):
            rows_va[i]["answer"] = 300.0
        for i, r in enumerate(rows_va):
            if i < 40:
                r["inputs"]["sensors"][0] = 0.0
                r["inputs"]["sensors"][1] = 0.0
            elif i < 78:
                r["inputs"]["sensors"][0] = 1.0
                r["inputs"]["sensors"][1] = 0.0
            else:
                r["inputs"]["sensors"][0] = 0.0
                r["inputs"]["sensors"][1] = 1.0
        x_va_ctrl, y_va_ctrl, *_ = extract_dataset("C", rows_va)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            work = tmp_path / "workspace"
            work.mkdir()
            parent_dir = tmp_path / "parent"
            parent_dir.mkdir()
            _write_dummy_mlp(parent_dir / "checkpoint.npz", "C", seed=63)
            base_c = load_bundle("C", parent_dir / "checkpoint.npz")

            # Use a huge baseline_floor (predicting y + 45) so candidate easily clears meets_baseline_floor
            floor_reg = Ridge(alpha=1e-6).fit(
                x_va_ctrl[:, :2],
                np.concatenate([np.full(40, 95.0), np.full(38, 345.0), np.full(2, 345.0)]),
            )
            p_reg = Ridge(alpha=1e-6).fit(x_va_ctrl[:, :2], np.concatenate([np.full(40, 70.0), np.full(38, 280.0), np.full(2, 90.0)]))
            c_reg = Ridge(alpha=1e-6).fit(x_va_ctrl[:, :2], np.concatenate([np.full(40, 69.5), np.full(38, 263.6), np.full(2, 135.0)]))

            sl_tr = _Slice2Transformer()
            floor_b = HybridBundle(
                dataset_key="C", task="regression", family="ridge_floor", round_index=0,
                base_mlp=base_c.base_mlp, base_mlp_bytes=base_c.base_mlp_bytes,
                components=[HybridComponent(
                    name="f_lin", family="ridge", weight=1.0, estimator=floor_reg, transformer=sl_tr,
                    transform_mode="hgb", coef=floor_reg.coef_.copy(), intercept=float(floor_reg.intercept_),
                )],
            )
            parent_b = HybridBundle(
                dataset_key="C", task="regression", family="ridge", round_index=1,
                base_mlp=base_c.base_mlp, base_mlp_bytes=base_c.base_mlp_bytes,
                components=[HybridComponent(
                    name="p_lin", family="ridge", weight=1.0, estimator=p_reg, transformer=sl_tr,
                    transform_mode="hgb", coef=p_reg.coef_.copy(), intercept=float(p_reg.intercept_),
                )],
            )
            from sklearn.ensemble import ExtraTreesRegressor

            c_targets = np.concatenate([np.full(40, 69.5), np.full(38, 263.6), np.full(2, 135.0)])
            c_et = ExtraTreesRegressor(n_estimators=8, max_depth=4, random_state=42).fit(x_va_ctrl[:, :2], c_targets)
            save_bundle(parent_b, parent_dir)
            cand_b = HybridBundle(
                dataset_key="C", task="regression", family="ensemble", round_index=2,
                base_mlp=base_c.base_mlp, base_mlp_bytes=base_c.base_mlp_bytes,
                components=[
                    HybridComponent(
                        name="c_lin", family="ridge", weight=0.85, estimator=c_reg, transformer=sl_tr,
                        transform_mode="hgb", coef=c_reg.coef_.copy(), intercept=float(c_reg.intercept_),
                    ),
                    HybridComponent(
                        name="c_et_ctrl", family="et", weight=0.15, estimator=c_et, transformer=sl_tr,
                        transform_mode="hgb",
                    ),
                ],
            )
            p_preds = predict_batch(parent_b, x_va_ctrl)
            c_preds = predict_batch(cand_b, x_va_ctrl)
            p_eval = compute_validation_metrics("C", p_preds, y_va_ctrl)
            c_eval = compute_validation_metrics("C", c_preds, y_va_ctrl)
            local_rmse = float(c_eval["metrics"]["rmse"])
            self.assertGreater(local_rmse, float(p_eval["metrics"]["rmse"]))

            def _fake_race(*args, **kwargs):
                return [{
                    "candidate_id": "c_pareto_ctrl",
                    "family": "ensemble",
                    "params": {},
                    "val_preds": c_preds,
                    "train_wall_s": 0.05,
                    "model_obj": cand_b,
                }]

            mounted = {
                "schema": 1,
                "dataset_key": "C",
                "run_id": "run-C",
                "experiments": [],
                "last_race": {
                    "round_index": 1,
                    "result_bundle_sha256": "old",
                    "train_sha256": "old_tr",
                    "validation_sha256": "old_va",
                    "train_rows": 120,
                    "validation_rows": 80,
                },
            }

            with (
                patch.object(cs, "WORKSPACE", work),
                patch.object(cs, "race_candidates", side_effect=_fake_race),
                patch.object(cs, "_resolve_baseline_floor_bundle", return_value=floor_b),
            ):
                # 1. Exact local-host match -> adopt_pareto_nasa_rescue accepted
                rnd_ok = _make_round(
                    "C", parent_dir, rows_tr, rows_va, round_index=2,
                    checkpoint_paths=["checkpoint.npz", "hybrid_model.pkl"],
                    mounted_state=mounted,
                    host_metric_value=local_rmse,
                    candidate_id="C-candidate-pareto-ok",
                )
                cs.train(rnd_ok)
                finish_ok = rnd_ok.finish.call_args.kwargs["configuration"]["iteration"]["candidate"]
                self.assertEqual(finish_ok["gate_reason"], "adopt_pareto_nasa_rescue")
                self.assertTrue(finish_ok["gate_passed"])
                self.assertEqual(finish_ok["selected_artifact_id"], "C-candidate-pareto-ok")

                # 2. Host metric drifts > 1e-4 from reloaded local RMSE -> rejected as host_no_net_gain
                rnd_drift = _make_round(
                    "C", parent_dir, rows_tr, rows_va, round_index=2,
                    checkpoint_paths=["checkpoint.npz", "hybrid_model.pkl"],
                    mounted_state=mounted,
                    host_metric_value=local_rmse + 5e-4,
                    candidate_id="C-candidate-pareto-drift",
                )
                cs.train(rnd_drift)
                finish_drift = rnd_drift.finish.call_args.kwargs["configuration"]["iteration"]["candidate"]
                self.assertFalse(finish_drift["gate_passed"])
                self.assertEqual(finish_drift["gate_reason"], "host_no_net_gain")
                self.assertEqual(finish_drift["selected_artifact_id"], "parent-C-1")

                # 3. Host metric breaches baseline floor -> rejected as host_below_baseline_floor
                rnd_floor = _make_round(
                    "C", parent_dir, rows_tr, rows_va, round_index=2,
                    checkpoint_paths=["checkpoint.npz", "hybrid_model.pkl"],
                    mounted_state=mounted,
                    host_metric_value=float(p_eval["metrics"]["rmse"]) + 100.0,
                    candidate_id="C-candidate-pareto-floor",
                )
                cs.train(rnd_floor)
                finish_floor = rnd_floor.finish.call_args.kwargs["configuration"]["iteration"]["candidate"]
                self.assertFalse(finish_floor["gate_passed"])
                self.assertEqual(finish_floor["selected_artifact_id"], "parent-C-1")


if __name__ == "__main__":
    unittest.main()
