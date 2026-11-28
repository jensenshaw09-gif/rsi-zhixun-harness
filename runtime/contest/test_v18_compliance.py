"""V18 compliance and correctness tests: y_val tamper isolation, C inheritance/alpha=0 invariance, contiguous OOF, B regime corr."""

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

from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from trainer_harness.executor.hybrid_features import (  # noqa: E402
    TaskCFeatureTransformer,
    extract_dataset,
)
from trainer_harness.executor.hybrid_models import (  # noqa: E402
    HYBRID_MODEL_FILENAME,
    MAX_ACTIVE_TREES,
    MAX_BUNDLE_PICKLE_BYTES,
    HybridBundle,
    HybridComponent,
    TaskBRegimeCorrRegressor,
    _contiguous_block_splits,
    _parent_residual_bundle,
    blend_bundles,
    load_bundle,
    predict_batch,
    predict_one,
    race_candidates,
    save_bundle,
)

from test_hybrid_models import (  # noqa: E402
    _make_dummy_b_rows,
    _make_dummy_c_rows,
    _write_dummy_mlp,
)


class V18ComplianceTests(unittest.TestCase):
    def _dummy_base_bundle(self, key: str, seed: int = 42) -> HybridBundle:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoint.npz"
            _write_dummy_mlp(ckpt, key, seed=seed)
            return load_bundle(key, ckpt)

    def test_contiguous_block_splits_order_preserving_and_edge_cases(self):
        self.assertEqual(_contiguous_block_splits(0), [])
        self.assertEqual(_contiguous_block_splits(23, max_splits=3, min_block_rows=12), [])
        splits = _contiguous_block_splits(95, max_splits=3, min_block_rows=12)
        self.assertEqual(len(splits), 3)
        seen_va: list[int] = []
        for tr_idx, va_idx in splits:
            # Validation indices must be contiguous and strictly increasing
            self.assertTrue(np.array_equal(va_idx, np.arange(va_idx[0], va_idx[-1] + 1)))
            self.assertEqual(len(np.intersect1d(tr_idx, va_idx)), 0)
            self.assertEqual(len(tr_idx) + len(va_idx), 95)
            seen_va.extend(va_idx.tolist())
        self.assertEqual(seen_va, list(range(95)))

    def test_y_val_tamper_isolation_for_b_and_c_continuous_params(self):
        # Task B: b_ens_simplex, b_dimless_sqrt_gdro, and b_shared_regime_corr must be invariant to y_val tampering
        rows_b_tr = _make_dummy_b_rows(210, seed=701)
        rows_b_va = _make_dummy_b_rows(60, seed=702)
        x_b_tr, y_b_tr, *_ = extract_dataset("B", rows_b_tr)
        x_b_va, y_b_va, *_ = extract_dataset("B", rows_b_va)
        y_b_tampered = np.flip(y_b_va) * 0.1 + 777.0
        base_b = self._dummy_base_bundle("B")

        recs_b_clean = race_candidates("B", 1, base_b, x_b_tr, y_b_tr, None, x_b_va, y_b_va, cpu_budget_s=14.0, seed=42)
        recs_b_tamp = race_candidates("B", 1, base_b, x_b_tr, y_b_tr, None, x_b_va, y_b_tampered, cpu_budget_s=14.0, seed=42)
        by_b_clean = {r["candidate_id"]: r for r in recs_b_clean}
        by_b_tamp = {r["candidate_id"]: r for r in recs_b_tamp}

        for cid in ("b_ens_simplex", "b_dimless_sqrt_gdro", "b_shared_regime_corr"):
            self.assertIn(cid, by_b_clean)
            self.assertIn(cid, by_b_tamp)
            b1 = by_b_clean[cid]["model_obj"]
            b2 = by_b_tamp[cid]["model_obj"]
            self.assertEqual([(c.name, round(c.weight, 10)) for c in b1.components], [(c.name, round(c.weight, 10)) for c in b2.components])
            np.testing.assert_allclose(predict_batch(b1, x_b_va), predict_batch(b2, x_b_va), atol=1e-12)

        # Task C: c_ens_simplex and all *_riskcal models & risk_adjuster params must be invariant to y_val tampering
        rows_c_tr = _make_dummy_c_rows(300, seed=703, n_regimes=3)
        rows_c_va = _make_dummy_c_rows(80, seed=704, n_regimes=3)
        x_c_tr, y_c_tr, *_ = extract_dataset("C", rows_c_tr)
        x_c_va, y_c_va, *_ = extract_dataset("C", rows_c_va)
        y_c_tampered = np.flip(y_c_va) * 0.2 + 500.0
        base_c = self._dummy_base_bundle("C")

        recs_c_clean = race_candidates("C", 1, base_c, x_c_tr, y_c_tr, None, x_c_va, y_c_va, cpu_budget_s=20.0, seed=42)
        recs_c_tamp = race_candidates("C", 1, base_c, x_c_tr, y_c_tr, None, x_c_va, y_c_tampered, cpu_budget_s=20.0, seed=42)
        by_c_clean = {r["candidate_id"]: r for r in recs_c_clean}
        by_c_tamp = {r["candidate_id"]: r for r in recs_c_tamp}

        self.assertIn("c_ens_simplex", by_c_clean)
        self.assertIn("c_ens_simplex", by_c_tamp)
        c1, c2 = by_c_clean["c_ens_simplex"]["model_obj"], by_c_tamp["c_ens_simplex"]["model_obj"]
        self.assertEqual([(c.name, round(c.weight, 10)) for c in c1.components], [(c.name, round(c.weight, 10)) for c in c2.components])
        np.testing.assert_allclose(predict_batch(c1, x_c_va), predict_batch(c2, x_c_va), atol=1e-12)

        rc_ids_clean = sorted(k for k in by_c_clean if k.endswith("_riskcal"))
        rc_ids_tamp = sorted(k for k in by_c_tamp if k.endswith("_riskcal"))
        self.assertEqual(rc_ids_clean, rc_ids_tamp)
        for rcid in rc_ids_clean:
            rb1, rb2 = by_c_clean[rcid]["model_obj"], by_c_tamp[rcid]["model_obj"]
            self.assertEqual(
                {k: v for k, v in rb1.risk_adjuster.items() if k != "transformer"},
                {k: v for k, v in rb2.risk_adjuster.items() if k != "transformer"},
            )
            np.testing.assert_allclose(predict_batch(rb1, x_c_va), predict_batch(rb2, x_c_va), atol=1e-12)

    def test_c_parent_residual_weight_zero_and_alpha_zero_exact_roundtrip(self):
        rows_tr = _make_dummy_c_rows(200, seed=705, n_regimes=3)
        rows_va = _make_dummy_c_rows(30, seed=706, n_regimes=3)
        x_tr, y_tr, *_ = extract_dataset("C", rows_tr)
        x_va, *_ = extract_dataset("C", rows_va)
        tc = TaskCFeatureTransformer(seed=42).fit(x_tr, y_tr)
        base_c = self._dummy_base_bundle("C")
        other_c = self._dummy_base_bundle("C", seed=99)

        c1 = HybridComponent(
            name="r1", family="ridge", weight=0.45, transformer=tc, transform_mode="quad_hi",
            coef=np.ones(49, dtype=np.float64) * 0.05, intercept=90.0,
        )
        c2 = HybridComponent(
            name="r2", family="ridge", weight=0.45, transformer=tc, transform_mode="quad_hi",
            coef=np.ones(49, dtype=np.float64) * -0.02, intercept=160.0,
        )
        c_base = HybridComponent(name="base_mlp", family="base_mlp", weight=0.10)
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
            "transformer": tc,
        }
        parent_ra = HybridBundle(
            dataset_key="C",
            task="regression",
            family="ensemble",
            round_index=1,
            base_mlp=base_c.base_mlp,
            base_mlp_bytes=base_c.base_mlp_bytes,
            components=[c1, c2, c_base],
            risk_adjuster=ra,
            y_cap=420.0,
        )
        res_comp = HybridComponent(
            name="res_probe", family="ridge", weight=0.0, transformer=tc, transform_mode="quad_hi",
            coef=np.ones(49, dtype=np.float64) * 5.0, intercept=30.0, is_residual=True,
        )
        other_comp = HybridComponent(
            name="other_r", family="ridge", weight=1.0, transformer=tc, transform_mode="quad_hi",
            coef=np.zeros(49, dtype=np.float64), intercept=220.0,
        )
        other_b = HybridBundle(
            dataset_key="C",
            task="regression",
            family="ridge",
            round_index=2,
            base_mlp=other_c.base_mlp,
            base_mlp_bytes=other_c.base_mlp_bytes,
            components=[other_comp],
            y_cap=500.0,
        )

        p_ref = predict_batch(parent_ra, x_va)

        for label, bundle_cand in (
            ("plain_parent_res_w0", _parent_residual_bundle(base_c, [(res_comp, 0.0)], family="residual_ridge")),
            ("ra_parent_res_w0", _parent_residual_bundle(parent_ra, [(res_comp, 0.0)], family="residual_ridge")),
            ("ra_parent_res_submin", _parent_residual_bundle(parent_ra, [(res_comp, 0.01)], family="residual_ridge")),
            ("ra_parent_blend_a0", blend_bundles(other_b, parent_ra, 0.0, candidate_id="a0")),
            ("ra_parent_blend_submin", blend_bundles(other_b, parent_ra, 0.005, candidate_id="a_tiny")),
        ):
            ref_bundle = base_c if label == "plain_parent_res_w0" else parent_ra
            ref_preds = predict_batch(base_c, x_va) if label == "plain_parent_res_w0" else p_ref
            with self.subTest(label=label):
                with tempfile.TemporaryDirectory() as tmp:
                    save_bundle(bundle_cand, tmp)
                    reloaded = load_bundle("C", tmp)
                    np.testing.assert_allclose(predict_batch(reloaded, x_va), ref_preds, atol=1e-12)
                    for i in range(len(x_va)):
                        op_re = predict_one(reloaded, rows_va[i]["inputs"])["outputs"]["value"]
                        op_ref = predict_one(ref_bundle, rows_va[i]["inputs"])["outputs"]["value"]
                        self.assertLess(abs(float(op_re) - float(op_ref)), 1e-12)

        # Non-zero residual inherits risk_adjuster and preserves batch/one parity after reload
        nonzero_res = _parent_residual_bundle(parent_ra, [(res_comp, 0.25)], family="residual_ridge")
        self.assertIsNotNone(nonzero_res.risk_adjuster)
        with tempfile.TemporaryDirectory() as tmp:
            save_bundle(nonzero_res, tmp)
            rel = load_bundle("C", tmp)
            self.assertIsNotNone(rel.risk_adjuster)
            bp = predict_batch(rel, x_va)
            for i in range(len(x_va)):
                op = predict_one(rel, rows_va[i]["inputs"])["outputs"]["value"]
                self.assertLess(abs(float(bp[i]) - float(op)), 1e-10)

        # Parent already at MAX_ACTIVE_TREES must NOT lose convex trees when attaching a tree residual
        xh_tr, _ = tc.transform_hgb_and_quad_hi(x_tr)
        tree_comps = []
        for idx_t, w_t in enumerate((0.35, 0.25, 0.20, 0.10)):
            h_t = HistGradientBoostingRegressor(max_iter=5, max_depth=2, random_state=42 + idx_t).fit(xh_tr[:, :28], y_tr)
            tree_comps.append(
                HybridComponent(
                    name=f"pt_{idx_t}", family="hgb", weight=w_t, estimator=h_t, transformer=tc, transform_mode="hgb_hi"
                )
            )
        parent_4trees = HybridBundle(
            dataset_key="C",
            task="regression",
            family="ensemble",
            round_index=1,
            base_mlp=base_c.base_mlp,
            base_mlp_bytes=base_c.base_mlp_bytes,
            components=[*tree_comps, HybridComponent(name="base_mlp", family="base_mlp", weight=0.10)],
            risk_adjuster=ra,
            y_cap=420.0,
        )
        h_res_tree = HistGradientBoostingRegressor(max_iter=5, max_depth=2, random_state=99).fit(xh_tr[:, :28], np.zeros(len(y_tr)))
        res_tree_comp = HybridComponent(
            name="res_tree", family="hgb", weight=0.35, estimator=h_res_tree, transformer=tc, transform_mode="hgb_hi", is_residual=True
        )
        guarded = _parent_residual_bundle(parent_4trees, [(res_tree_comp, 0.35)], family="residual_hgb", enable_tree_bloat_guard=True)
        self.assertEqual([c.name for c in guarded.components], [c.name for c in parent_4trees.components])
        np.testing.assert_allclose(predict_batch(guarded, x_va), predict_batch(parent_4trees, x_va), atol=1e-12)

        # blend_bundles at alpha=0.02 where new_bundle's distinct components AND base_mlp both prune < MIN_COMPONENT_WEIGHT
        # must preserve parent_bundle intact (including risk_adjuster)
        new_with_same_mlp = HybridBundle(
            dataset_key="C",
            task="regression",
            family="ensemble",
            round_index=2,
            base_mlp=base_c.base_mlp,
            base_mlp_bytes=base_c.base_mlp_bytes,
            components=[
                HybridComponent(name="new_r", family="ridge", weight=0.90, transformer=tc, transform_mode="quad_hi", coef=np.zeros(49), intercept=50.0),
                HybridComponent(name="base_mlp", family="base_mlp", weight=0.10),
            ],
            y_cap=420.0,
        )
        tiny_same_blend = blend_bundles(new_with_same_mlp, parent_ra, 0.02, candidate_id="tiny_same")
        self.assertIsNotNone(tiny_same_blend.risk_adjuster)
        np.testing.assert_allclose(predict_batch(tiny_same_blend, x_va), p_ref, atol=1e-12)

    def test_b_shared_regime_corr_roundtrip_parity_and_tiny_fallback(self):
        rows_tr = _make_dummy_b_rows(180, seed=707)
        rows_va = _make_dummy_b_rows(40, seed=708)
        x_tr, y_tr, *_ = extract_dataset("B", rows_tr)
        x_va, y_va, *_ = extract_dataset("B", rows_va)
        base_b = self._dummy_base_bundle("B")

        recs = race_candidates("B", 1, base_b, x_tr, y_tr, None, x_va, y_va, cpu_budget_s=12.0, seed=42)
        by_id = {r["candidate_id"]: r for r in recs}
        self.assertIn("b_shared_regime_corr", by_id)
        rec = by_id["b_shared_regime_corr"]
        b_rc = rec["model_obj"]
        rc_comp = next(c for c in b_rc.components if c.name == "b_shared_regime_corr")
        self.assertIsInstance(rc_comp.estimator, TaskBRegimeCorrRegressor)
        self.assertLessEqual(sum(1 for c in b_rc.components if c.family.startswith("hgb")), MAX_ACTIVE_TREES)

        with tempfile.TemporaryDirectory() as tmp:
            save_bundle(b_rc, tmp)
            self.assertLess((Path(tmp) / HYBRID_MODEL_FILENAME).stat().st_size, MAX_BUNDLE_PICKLE_BYTES)
            rel = load_bundle("B", tmp)
            bp = predict_batch(rel, x_va)
            np.testing.assert_allclose(bp, rec["val_preds"], atol=1e-10)
            for i in range(len(x_va)):
                op = predict_one(rel, rows_va[i]["inputs"])["outputs"]["value"]
                self.assertLess(abs(float(bp[i]) - float(op)), 1e-7)

            # Extreme OOD input parity
            x_ood = x_va[:4].copy()
            x_ood *= 25.0
            bp_ood = predict_batch(rel, x_ood)
            self.assertTrue(np.isfinite(bp_ood).all())
            for i in range(4):
                feat_h = {k: float(x_ood[i, j]) for j, k in enumerate(sorted(rows_va[i]["inputs"]["features"]["horizontal"]))}
                feat_v = {k: float(x_ood[i, 17 + j]) for j, k in enumerate(sorted(rows_va[i]["inputs"]["features"]["vertical"]))}
                op_ood = predict_one(rel, {"features": {"horizontal": feat_h, "vertical": feat_v}})["outputs"]["value"]
                self.assertLess(abs(float(bp_ood[i]) - float(op_ood)), 1e-7)

        # Tiny training set (< 60 rows) gracefully skips b_shared_regime_corr without crashing
        recs_tiny = race_candidates("B", 1, base_b, x_tr[:40], y_tr[:40], None, x_va, y_va, cpu_budget_s=10.0, seed=42)
        self.assertNotIn("b_shared_regime_corr", {r["candidate_id"] for r in recs_tiny})


if __name__ == "__main__":
    unittest.main()
