"""V18.5 unit & compliance tests: Task A HGB/dual_space/aligned shift, ExtraTrees compiler, C asym OOF, risk_adjuster sigma gate, v12_gate L373."""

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

from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier  # noqa: E402
from trainer_harness.evaluation.v12_gate import v12_gate  # noqa: E402
from trainer_harness.executor.hybrid_features import (  # noqa: E402
    TaskAFeatureTransformer,
    TaskCFeatureTransformer,
    extract_dataset,
    task_a_aligned_shift_transform,
    unlabeled_covariate_shift,
)
from trainer_harness.executor.hybrid_models import (  # noqa: E402
    DEFAULT_PHASE1_CONFIG,
    HYBRID_MODEL_FILENAME,
    MAX_BUNDLE_PICKLE_BYTES,
    HybridBundle,
    HybridComponent,
    _calibrate_c_risk_bundle,
    _compile_et_trees,
    _compile_hgb_clf_trees,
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


class V185UpgradesTests(unittest.TestCase):
    def _dummy_base_bundle(self, key: str, seed: int = 42) -> HybridBundle:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoint.npz"
            _write_dummy_mlp(ckpt, key, seed=seed)
            return load_bundle(key, ckpt)

    def test_task_a_dual_space_and_aligned_shift_zero_y_val_leakage(self):
        rows_tr = _make_dummy_a_rows(180, seed=801)
        rows_va = _make_dummy_a_rows(60, seed=802)
        x_tr, y_tr, *_ = extract_dataset("A", rows_tr)
        x_va, y_va, *_ = extract_dataset("A", rows_va)

        tf_dual = TaskAFeatureTransformer(mode="dual_space").fit(x_tr)
        z_batch = tf_dual.transform(x_va)
        self.assertEqual(z_batch.shape, (len(x_va), 256))
        for i in range(15):
            z_one = tf_dual.transform_one_list(x_va[i].tolist())
            np.testing.assert_allclose(z_one, z_batch[i], atol=1e-12)

        shift = unlabeled_covariate_shift(x_tr, x_va * 10.0 + 5.0, seed=42, transform_fn=task_a_aligned_shift_transform)
        self.assertTrue(0.0 <= shift["domain_auc"] <= 1.0)
        self.assertTrue(shift["triggered"])
        self.assertIsNotNone(shift["weights"])
        self.assertTrue(np.all(shift["weights"] >= 0.25 - 1e-12))
        self.assertTrue(np.all(shift["weights"] <= 4.0 + 1e-12))

        # y_val tamper isolation for Task A HGB models (explicit opt-in)
        base_a = self._dummy_base_bundle("A")
        y_va_tamp = (y_va + 3) % 6
        recs_clean = race_candidates("A", 1, base_a, x_tr, y_tr, None, x_va, y_va, cpu_budget_s=6.0, seed=42, phase1_config={"enable_a_hgb": True})
        recs_tamp = race_candidates("A", 1, base_a, x_tr, y_tr, None, x_va, y_va_tamp, cpu_budget_s=6.0, seed=42, phase1_config={"enable_a_hgb": True})
        by_clean = {r["candidate_id"]: r for r in recs_clean}
        by_tamp = {r["candidate_id"]: r for r in recs_tamp}
        for cid in ("a_hgb_log", "a_hgb_dual"):
            self.assertIn(cid, by_clean)
            self.assertIn(cid, by_tamp)
            comp_c = next(c for c in by_clean[cid]["model_obj"].components if c.family == "hgb_clf")
            comp_t = next(c for c in by_tamp[cid]["model_obj"].components if c.family == "hgb_clf")
            np.testing.assert_allclose(
                comp_c.estimator.predict_proba(comp_c.transformer.transform(x_va)),
                comp_t.estimator.predict_proba(comp_t.transformer.transform(x_va)),
                atol=1e-12,
            )

    def test_hgb_classifier_and_extratrees_compiled_predict_one_parity(self):
        # 1. Multiclass + binary HGBClassifier compiled predict_one parity
        rows_tr = _make_dummy_a_rows(180, seed=803)
        rows_va = _make_dummy_a_rows(30, seed=804)
        x_tr, y_tr, *_ = extract_dataset("A", rows_tr)
        x_va, *_ = extract_dataset("A", rows_va)
        base_a = self._dummy_base_bundle("A")

        for mode, y_sub in (("multiclass", y_tr), ("binary", np.where(y_tr % 2 == 0, 1, 4))):
            with self.subTest(hgb_clf_mode=mode):
                tf = TaskAFeatureTransformer(mode="dual_space").fit(x_tr)
                clf = HistGradientBoostingClassifier(
                    max_iter=25, max_depth=3, learning_rate=0.1, l2_regularization=4.0, random_state=42
                ).fit(tf.transform(x_tr), y_sub)
                self.assertIsNotNone(_compile_hgb_clf_trees(clf))
                comp = HybridComponent(
                    name=f"a_hgb_{mode}",
                    family="hgb_clf",
                    weight=0.95,
                    estimator=clf,
                    transformer=tf,
                    classes=tuple(int(c) for c in clf.classes_),
                )
                bundle = HybridBundle(
                    dataset_key="A",
                    task="classification",
                    family="hgb_clf",
                    round_index=1,
                    base_mlp=base_a.base_mlp,
                    base_mlp_bytes=base_a.base_mlp_bytes,
                    components=[comp, HybridComponent(name="base_mlp", family="base_mlp", weight=0.05)],
                )
                with tempfile.TemporaryDirectory() as tmp:
                    save_bundle(bundle, tmp)
                    reloaded = load_bundle("A", tmp)
                batch_p = predict_batch(reloaded, x_va)
                for i in range(len(x_va)):
                    one = predict_one(reloaded, rows_va[i]["inputs"])
                    one_p = np.array([item["score"] for item in one["outputs"]], dtype=np.float64)
                    np.testing.assert_allclose(one_p, batch_p[i], atol=1e-10)

        # 2. ExtraTreesRegressor compiled predict_one parity
        rows_c_tr = _make_dummy_c_rows(220, seed=805, n_regimes=3)
        rows_c_va = _make_dummy_c_rows(30, seed=806, n_regimes=3)
        x_c_tr, y_c_tr, *_ = extract_dataset("C", rows_c_tr)
        x_c_va, *_ = extract_dataset("C", rows_c_va)
        tc = TaskCFeatureTransformer(seed=42).fit(x_c_tr, y_c_tr)
        et = ExtraTreesRegressor(n_estimators=16, max_depth=8, min_samples_leaf=5, n_jobs=1, random_state=42)
        et.fit(tc.transform_hgb_manifold(x_c_tr), y_c_tr)
        self.assertIsNotNone(_compile_et_trees(et))
        base_c = self._dummy_base_bundle("C")
        comp_et = HybridComponent(
            name="c_et_man",
            family="et",
            weight=0.75,
            estimator=et,
            transformer=tc,
            transform_mode="hgb_manifold",
        )
        bundle_et = HybridBundle(
            dataset_key="C",
            task="regression",
            family="ensemble",
            round_index=1,
            base_mlp=base_c.base_mlp,
            base_mlp_bytes=base_c.base_mlp_bytes,
            components=[comp_et, HybridComponent(name="base_mlp", family="base_mlp", weight=0.25)],
        )
        with tempfile.TemporaryDirectory() as tmp:
            save_bundle(bundle_et, tmp)
            reloaded_et = load_bundle("C", tmp)
        batch_et = predict_batch(reloaded_et, x_c_va)
        for i in range(len(x_c_va)):
            one_et = predict_one(reloaded_et, rows_c_va[i]["inputs"])["outputs"]["value"]
            self.assertLess(abs(float(one_et) - float(batch_et[i])), 1e-10)

    def test_c_asym_oof_y_val_tamper_isolation_and_parity(self):
        rows_tr = _make_dummy_c_rows(280, seed=807, n_regimes=3)
        rows_va = _make_dummy_c_rows(60, seed=808, n_regimes=3)
        x_tr, y_tr, *_ = extract_dataset("C", rows_tr)
        x_va, y_va, *_ = extract_dataset("C", rows_va)
        y_va_tamp = np.flip(y_va) * 0.25 + 333.0
        base_c = self._dummy_base_bundle("C")

        recs_clean = race_candidates("C", 1, base_c, x_tr, y_tr, None, x_va, y_va, cpu_budget_s=18.0, seed=42)
        recs_tamp = race_candidates("C", 1, base_c, x_tr, y_tr, None, x_va, y_va_tamp, cpu_budget_s=18.0, seed=42)
        by_clean = {r["candidate_id"]: r for r in recs_clean}
        by_tamp = {r["candidate_id"]: r for r in recs_tamp}

        for cid in ("c_hgb_asym_oof_d5", "c_ens_asym_man", "c_ens_asym_dual_guard", "c_ens_asym_dual_shield"):
            self.assertIn(cid, by_clean)
            self.assertIn(cid, by_tamp)
            b1, b2 = by_clean[cid]["model_obj"], by_tamp[cid]["model_obj"]
            np.testing.assert_allclose(predict_batch(b1, x_va), predict_batch(b2, x_va), atol=1e-12)
            with tempfile.TemporaryDirectory() as tmp:
                save_bundle(b1, tmp)
                pkl_bytes = (Path(tmp) / HYBRID_MODEL_FILENAME).stat().st_size
                self.assertLessEqual(pkl_bytes, MAX_BUNDLE_PICKLE_BYTES)
                reloaded = load_bundle("C", tmp)
            bp = predict_batch(reloaded, x_va[:15])
            for i in range(15):
                op = predict_one(reloaded, rows_va[i]["inputs"])["outputs"]["value"]
                self.assertLess(abs(float(op) - float(bp[i])), 1e-10)

    def test_c_risk_adjuster_sigma_hi_thr_batch_one_parity(self):
        rows_tr = _make_dummy_c_rows(180, seed=809, n_regimes=3)
        rows_va = _make_dummy_c_rows(30, seed=810, n_regimes=3)
        x_tr, y_tr, *_ = extract_dataset("C", rows_tr)
        x_va, *_ = extract_dataset("C", rows_va)
        tc = TaskCFeatureTransformer(seed=42).fit(x_tr, y_tr)
        base_c = self._dummy_base_bundle("C")
        c1 = HybridComponent(
            name="r1", family="ridge", weight=0.45, transformer=tc, transform_mode="quad_hi",
            coef=np.ones(49, dtype=np.float64) * 0.2, intercept=260.0,
        )
        c2 = HybridComponent(
            name="r2", family="ridge", weight=0.45, transformer=tc, transform_mode="quad_hi",
            coef=np.ones(49, dtype=np.float64) * -0.15, intercept=310.0,
        )
        ra = {
            "split_threshold": 180.0,
            "high_threshold": 250.0,
            "lambda_sigma": 0.08,
            "lambda_recon": 0.20,
            "delta_max": 8.0,
            "lambda_hi_sigma": 0.35,
            "delta_hi_max": 20.0,
            "d_regime_ood_thr": 3.5,
            "ood_upper_slope": 8.0,
            "ood_max_pull": 25.0,
            "sigma_hi_thr": 18.0,
            "transformer": tc,
        }
        bundle = HybridBundle(
            dataset_key="C",
            task="regression",
            family="ensemble",
            round_index=1,
            base_mlp=base_c.base_mlp,
            base_mlp_bytes=base_c.base_mlp_bytes,
            components=[c1, c2, HybridComponent(name="base_mlp", family="base_mlp", weight=0.10)],
            risk_adjuster=ra,
            y_cap=420.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            save_bundle(bundle, tmp)
            reloaded = load_bundle("C", tmp)
        bp = predict_batch(reloaded, x_va)
        for i in range(len(x_va)):
            op = predict_one(reloaded, rows_va[i]["inputs"])["outputs"]["value"]
            self.assertLess(abs(float(op) - float(bp[i])), 1e-12)

    def test_v12_gate_pareto_pgmean_tol_not_inverted(self):
        parent_eval = {
            "rows": 200,
            "metrics": {
                "rmse": 50.0,
                "mae": 36.0,
                "positive_error_p95": 70.0,
                "nasa_mean": 200_000.0,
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
        # Candidate has slight RMSE +0.10 (within pareto_rmse_tol=0.25), massive NASA drop (-80,000),
        # and pseudo_group_rmse_mean +0.42 (within normal base_pg_tol=0.50, > old inverted 0.25!)
        cand_eval = {
            "rows": 200,
            "metrics": {
                "rmse": 50.10,
                "mae": 35.8,
                "positive_error_p95": 69.5,
                "nasa_mean": 120_000.0,
                "low_rul_rows": 60,
                "low_rul_positive_error_p95": 64.8,
                "pseudo_group_rmse_mean": 48.42,
            },
            "panels": [
                {"rows": 100, "metrics": {"rmse": 50.10, "positive_error_p95": 69.5}},
                {"rows": 100, "metrics": {"rmse": 50.10, "positive_error_p95": 69.5}},
            ],
            "pseudo_groups": {
                "pg0": {"rows": 100, "rmse": 48.42},
                "pg1": {"rows": 100, "rmse": 48.42},
            },
        }
        res = v12_gate("C", parent_eval, cand_eval, allow_pareto_nasa_rescue=True)
        self.assertEqual(res["decision"], "adopt_candidate")
        self.assertEqual(res["primary_reason"], "adopt_pareto_nasa_rescue")

        # Verify default allow_pareto_major_low_p95_slack=False still guards low_p95
        cand_low_up = {
            **cand_eval,
            "metrics": {**cand_eval["metrics"], "low_rul_positive_error_p95": 66.0},
        }
        res_strict = v12_gate("C", parent_eval, cand_low_up, allow_pareto_nasa_rescue=True)
        self.assertEqual(res_strict["decision"], "keep_current")
        self.assertEqual(res_strict["primary_reason"], "c_low_rul_tail_worsened")

        res_major = v12_gate(
            "C", parent_eval, cand_low_up, allow_pareto_nasa_rescue=True, allow_pareto_major_low_p95_slack=True
        )
        self.assertEqual(res_major["decision"], "adopt_candidate")
        self.assertEqual(res_major["primary_reason"], "adopt_pareto_major_rescue")

    def test_dual_space_non_128d_transform_one_list_parity(self):
        rng = np.random.default_rng(77)
        x32 = rng.normal(size=(16, 32))
        tf = TaskAFeatureTransformer(mode="dual_space")
        z_raw = tf._base_transform(x32)
        self.assertEqual(z_raw.shape, (16, 64))
        tf.mean_ = z_raw.mean(axis=0)
        tf.scale_ = np.where(z_raw.std(axis=0) < 1e-12, 1.0, z_raw.std(axis=0))
        z_batch = np.clip((z_raw - tf.mean_) / tf.scale_, -tf.clip_value, tf.clip_value)
        for i in range(5):
            z_one = tf.transform_one_list(x32[i].tolist())
            self.assertEqual(len(z_one), 64)
            np.testing.assert_allclose(z_one, z_batch[i], atol=1e-12)

    def test_a_hgb_iw_tamper_isolation_and_multiround_parent_blend_parity(self):
        rows_tr = _make_dummy_a_rows(180, seed=811)
        rows_va = _make_dummy_a_rows(40, seed=812)
        x_tr, y_tr, *_ = extract_dataset("A", rows_tr)
        x_va, y_va, *_ = extract_dataset("A", rows_va)
        base_a = self._dummy_base_bundle("A")

        # 1. a_hgb_iw estimator must be bit-identical under x_va & y_val tampering when train-only shift triggers
        x_tr_shift = x_tr.copy()
        x_tr_shift[int(len(x_tr_shift) * 0.70):] = x_tr_shift[int(len(x_tr_shift) * 0.70):] * 8.0 + 3.0
        x_va_shift = x_va * 8.0 + 3.0
        y_va_tamp = (y_va + 2) % 6
        by_c = {
            r["candidate_id"]: r
            for r in race_candidates(
                "A", 1, base_a, x_tr_shift, y_tr, None, x_va_shift, y_va,
                cpu_budget_s=6.0, seed=42, phase1_config={"enable_a_train_only_chrono_shift": True, "enable_a_hgb": True},
            )
        }
        by_t = {
            r["candidate_id"]: r
            for r in race_candidates(
                "A", 1, base_a, x_tr_shift, y_tr, None, x_va_shift, y_va_tamp,
                cpu_budget_s=6.0, seed=42, phase1_config={"enable_a_train_only_chrono_shift": True, "enable_a_hgb": True},
            )
        }
        self.assertIn("a_hgb_iw", by_c)
        self.assertIn("a_hgb_iw", by_t)
        c_c = next(c for c in by_c["a_hgb_iw"]["model_obj"].components if c.family == "hgb_clf")
        c_t = next(c for c in by_t["a_hgb_iw"]["model_obj"].components if c.family == "hgb_clf")
        np.testing.assert_allclose(
            c_c.estimator.predict_proba(c_c.transformer.transform(x_va_shift)),
            c_t.estimator.predict_proba(c_t.transformer.transform(x_va_shift)),
            atol=1e-12,
        )

        # 2. Multi-round blend_bundles when parent contains HGBClassifier + post_refiner
        recs1 = race_candidates("A", 1, base_a, x_tr, y_tr, None, x_va, y_va, cpu_budget_s=6.0, seed=42, phase1_config={"enable_a_hgb": True})
        by1 = {r["candidate_id"]: r for r in recs1}
        parent_hgb = by1.get("a_hgb_lr_pair_r1") or by1["a_ens_hgb_lr"]
        recs2 = race_candidates("A", 2, parent_hgb["model_obj"], x_tr, y_tr, None, x_va, y_va, cpu_budget_s=6.0, seed=43, phase1_config={"enable_a_hgb": True})
        blends = [r for r in recs2 if "blend_parent" in r["candidate_id"]]
        self.assertTrue(len(blends) >= 1)
        for rec in blends:
            with tempfile.TemporaryDirectory() as tmp:
                save_bundle(rec["model_obj"], tmp)
                rb = load_bundle("A", tmp)
            bp = predict_batch(rb, x_va[:10])
            for i in range(10):
                op = np.array([o["score"] for o in predict_one(rb, rows_va[i]["inputs"])["outputs"]], dtype=np.float64)
                np.testing.assert_allclose(op, bp[i], atol=1e-10)

    def test_live_c_risk_adjuster_activation_and_locked_defaults(self):
        # Verify rejected modules stay OFF in DEFAULT_PHASE1_CONFIG
        self.assertFalse(DEFAULT_PHASE1_CONFIG["enable_b_pure_cluster"])
        self.assertFalse(DEFAULT_PHASE1_CONFIG["enable_b_regime_pure_cluster"])
        self.assertFalse(DEFAULT_PHASE1_CONFIG["enable_c_extratrees"])

        rows_c = _make_dummy_c_rows(200, seed=813, n_regimes=3)
        x_c, y_c, *_ = extract_dataset("C", rows_c)
        y_c = y_c * 1.5
        tc = TaskCFeatureTransformer(seed=42).fit(x_c, y_c)
        base_c = self._dummy_base_bundle("C")
        c1 = HybridComponent(
            name="r1", family="ridge", weight=0.5, transformer=tc, transform_mode="quad_hi",
            coef=np.ones(49, dtype=np.float64) * 0.1, intercept=260.0,
        )
        c2 = HybridComponent(
            name="r2", family="ridge", weight=0.5, transformer=tc, transform_mode="quad_hi",
            coef=np.ones(49, dtype=np.float64) * -0.1, intercept=300.0,
        )
        b_c = HybridBundle(
            dataset_key="C", task="regression", family="ensemble", round_index=1,
            base_mlp=base_c.base_mlp, base_mlp_bytes=base_c.base_mlp_bytes, components=[c1, c2],
        )
        rng = np.random.default_rng(123)
        p1 = y_c + rng.normal(0.0, 5.0, len(y_c))
        p2 = y_c + rng.normal(0.0, 5.0, len(y_c))
        spike_idx = np.where(y_c > 240.0)[0][:15]
        p1[spike_idx] += 130.0
        p2[spike_idx] += 30.0
        mu_oof = 0.5 * p1 + 0.5 * p2
        r_rec, d_reg = tc.manifold_signals(x_c)
        cal_res = _calibrate_c_risk_bundle(
            b_c, mu_oof, [(0.5, p1), (0.5, p2)], r_rec, d_reg, 4.0, y_c, tc, x_c[:20], relax_oof_gate=True
        )
        self.assertIsNotNone(cal_res)
        cb, cp, _ = cal_res
        self.assertIsNotNone(cb.risk_adjuster)
        self.assertGreater(float(cb.risk_adjuster.get("sigma_hi_thr", 0.0)), 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            save_bundle(cb, tmp)
            rb = load_bundle("C", tmp)
        bp = predict_batch(rb, x_c[:20])
        np.testing.assert_allclose(cp, bp, atol=1e-12)
        for i in range(20):
            op = predict_one(rb, rows_c[i]["inputs"])["outputs"]["value"]
            self.assertLess(abs(float(op) - float(bp[i])), 1e-12)


if __name__ == "__main__":
    unittest.main()
