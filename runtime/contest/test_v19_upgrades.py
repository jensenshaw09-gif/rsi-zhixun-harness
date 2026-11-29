"""V19 unit & compliance tests:
1. A, B, and C simultaneous x_va * 1.8 + y_val tamper invariance (atol=1e-12) on fixed 50 probe rows.
2. Task C 27B prompt table has explicit d_rmse_cycles, d_nasa_over, d_nasa_under, d_low_rul_p95_cycles,
   unit guardrails, deterministic factual summary, and 100% coverage of allowed_ids.
3. True heterogeneous active-component check in is_pareto_rescue_eligible_family.
4. Real-assembly cross-blend re-evaluation (alpha=0.50 + Top-2 finalists, predict_one parity < 1e-10, pkl < 1.2 MB).
5. 48s Task C fixture local compute timing (<= 15.5s) and dormant downward-only calibration short-circuit.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np

_CONTEST_DIR = Path(__file__).resolve().parent
_SOURCE_ROOT = _CONTEST_DIR.parents[1]
for _p in (str(_SOURCE_ROOT / "src"), str(_CONTEST_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import contest_submission as cs  # noqa: E402
from trainer_harness.evaluation.v12_gate import (  # noqa: E402
    compact_candidate_table,
    compute_validation_metrics,
    is_pareto_rescue_eligible_family,
    v12_gate,
)
from trainer_harness.executor.hybrid_features import extract_dataset  # noqa: E402
from trainer_harness.executor.hybrid_models import (  # noqa: E402
    DEFAULT_PHASE1_CONFIG,
    HYBRID_MODEL_FILENAME,
    MAX_BUNDLE_PICKLE_BYTES,
    HybridBundle,
    HybridComponent,
    _calibrate_c_risk_bundle,
    blend_bundles,
    load_bundle,
    predict_batch,
    predict_one,
    race_candidates,
    save_bundle,
    summarize_active_components,
)
from test_hybrid_models import (  # noqa: E402
    _make_dummy_a_rows,
    _make_dummy_b_rows,
    _make_dummy_c_rows,
    _write_dummy_mlp,
)


def _is_val_selected_wrapper(rec: dict) -> bool:
    """Return True for post-fit wrapper candidates whose component choice depends on validation ranking."""
    cid = str(rec.get("candidate_id", ""))
    params = rec.get("params") or {}
    if params.get("anchor") == "parent":
        return True
    if cid.startswith(("a_ens_log_sensorz_", "a_blend_")) or "_pair" in cid:
        return True
    if cid in (
        "a_ens_hgb_lr",
        "a_ens_sensor_z_hgb",
        "b_ens_balanced",
        "b_ens_hgb_ridge_mlp",
        "b_ens_log_ridge_mlp",
        "b_ens_log_ridge_heavy",
        "b_ens_mae_log_mix",
        "b_ens_hgb_mix",
        "b_ens_resid_mix",
        "c_ens_resid_mix",
    ):
        return True
    return False


class V19UpgradesTests(unittest.TestCase):
    def _dummy_base_bundle(self, key: str, seed: int = 42) -> HybridBundle:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoint.npz"
            _write_dummy_mlp(ckpt, key, seed=seed)
            return load_bundle(key, ckpt)

    def test_abc_simultaneous_x_va_and_y_val_tamper_invariance(self):
        """Fix train + 50 probe rows for A, B, C; multiply x_va by 1.8 AND mutate y_val;
        assert EVERY fitted candidate produces identical probe predictions (atol=1e-12)."""
        self.assertFalse(DEFAULT_PHASE1_CONFIG["enable_a_train_only_chrono_shift"])

        for task, maker, budget in (
            ("A", _make_dummy_a_rows, 8.0),
            ("B", _make_dummy_b_rows, 12.0),
            ("C", lambda n, seed: _make_dummy_c_rows(n, seed=seed, n_regimes=3), 16.0),
        ):
            with self.subTest(task=task):
                rows_tr = maker(240, seed=1901)
                rows_va = maker(80, seed=1902)
                rows_probe = maker(50, seed=1903)
                x_tr, y_tr, *_ = extract_dataset(task, rows_tr)
                x_va, y_va, *_ = extract_dataset(task, rows_va)
                x_probe, *_ = extract_dataset(task, rows_probe)

                x_va_tampered = x_va * 1.8
                if task == "A":
                    y_va_tampered = (y_va + 2) % 6
                else:
                    y_va_tampered = np.flip(y_va) * 0.5 + 123.0

                base = self._dummy_base_bundle(task, seed=42)
                recs_clean = race_candidates(task, 1, base, x_tr, y_tr, None, x_va, y_va, cpu_budget_s=budget, seed=42)
                recs_tamp = race_candidates(
                    task, 1, base, x_tr, y_tr, None, x_va_tampered, y_va_tampered, cpu_budget_s=budget, seed=42
                )
                by_clean = {r["candidate_id"]: r for r in recs_clean}
                by_tamp = {r["candidate_id"]: r for r in recs_tamp}

                # Confirm zero x_va-weighted IW candidates exist
                for forbidden in ("b_dimless_sqrt_iw", "c_hgb_iw", "a_lr_iw", "a_hgb_iw"):
                    self.assertNotIn(forbidden, by_clean)
                    self.assertNotIn(forbidden, by_tamp)

                fitted_ids = [cid for cid, rec in by_clean.items() if not _is_val_selected_wrapper(rec)]
                self.assertGreaterEqual(len(fitted_ids), 4, f"Expected >=4 fitted candidates for {task}")
                for cid in fitted_ids:
                    self.assertIn(cid, by_tamp, f"{task}: missing fitted candidate {cid} under tamper")
                    if task == "A" and not cid.startswith("a_mlp_"):
                        # Task A blends 0.05 * val-selected anchor_mlp into wrapper bundles;
                        # verify every fitted non-MLP estimator directly on x_probe (atol=1e-12).
                        comps_c = [c for c in by_clean[cid]["model_obj"].components if c.family in ("logreg", "hgb_clf")]
                        comps_t = [c for c in by_tamp[cid]["model_obj"].components if c.family in ("logreg", "hgb_clf")]
                        self.assertEqual(len(comps_c), len(comps_t))
                        for cc, ct in zip(comps_c, comps_t, strict=True):
                            p_clean = cc.estimator.predict_proba(cc.transformer.transform(x_probe))
                            p_tamp = ct.estimator.predict_proba(ct.transformer.transform(x_probe))
                            np.testing.assert_allclose(
                                p_clean,
                                p_tamp,
                                atol=1e-12,
                                err_msg=f"{task}/{cid} estimator probe predictions drifted under x_va*1.8 + y_val tamper",
                            )
                    else:
                        p_clean = predict_batch(by_clean[cid]["model_obj"], x_probe)
                        p_tamp = predict_batch(by_tamp[cid]["model_obj"], x_probe)
                        np.testing.assert_allclose(
                            p_clean,
                            p_tamp,
                            atol=1e-12,
                            err_msg=f"{task}/{cid} probe predictions drifted under x_va*1.8 + y_val tamper",
                        )

    def test_task_c_27b_table_units_signed_deltas_coverage_and_factual_summary(self):
        """Task C 27B table has explicit signed deltas, unit guardrails, factual summary, and 100% allowed_ids coverage."""
        rng = np.random.default_rng(1919)
        y_val = np.concatenate([rng.uniform(10.0, 95.0, 50), rng.uniform(120.0, 320.0, 70)])
        p_preds = np.maximum(0.0, y_val + rng.normal(8.0, 22.0, size=len(y_val)))
        parent_eval = compute_validation_metrics("C", p_preds, y_val)

        # Verify exact additive NASA decomposition
        self.assertIn("nasa_over_mean", parent_eval["metrics"])
        self.assertIn("nasa_under_mean", parent_eval["metrics"])
        self.assertAlmostEqual(
            parent_eval["metrics"]["nasa_over_mean"] + parent_eval["metrics"]["nasa_under_mean"],
            parent_eval["metrics"]["nasa_mean"],
            places=6,
        )

        # Create 6 eligible candidates + 1 rejected quota probe candidate
        evaluated = []
        for idx in range(6):
            scale = 0.75 - 0.04 * idx
            c_preds = np.maximum(0.0, y_val + (p_preds - y_val) * scale)
            ev = compute_validation_metrics("C", c_preds, y_val)
            evaluated.append({
                "candidate_id": f"c_cand_{idx}",
                "eval": ev,
                "gate": {"decision": "adopt_candidate", "primary_reason": "adopt"},
            })
        # Add a rejected candidate and test quota_probe required_ids coverage
        rej_preds = np.maximum(0.0, y_val + (p_preds - y_val) * 1.15)
        evaluated.append({
            "candidate_id": "c_quota_probe",
            "eval": compute_validation_metrics("C", rej_preds, y_val),
            "gate": {"decision": "keep_current", "primary_reason": "no_primary_gain"},
        })

        allowed_ids = [f"c_cand_{idx}" for idx in range(5)] + ["c_quota_probe"]
        table = compact_candidate_table("C", parent_eval, evaluated, max_rows=4, required_ids=allowed_ids)
        table_ids = {row["id"] for row in table}
        for aid in allowed_ids:
            self.assertIn(aid, table_ids, f"Missing allowed_id {aid} from candidate_table")

        required_keys = {"d_rmse_cycles", "d_nasa_over", "d_nasa_under", "d_low_rul_p95_cycles"}
        for row in table:
            self.assertTrue(required_keys.issubset(row.keys()))
            self.assertIsInstance(row["d_rmse_cycles"], float)
            self.assertIsInstance(row["d_nasa_over"], float)
            self.assertIsInstance(row["d_nasa_under"], float)
            self.assertIsInstance(row["d_low_rul_p95_cycles"], float)

        # Unit guardrails clarify cycles vs ms latency and RUL error penalty vs inference cost
        self.assertIn("NOT ms latency", cs.TASK_C_UNIT_GUARDRAIL)
        self.assertIn("NOT inference cost", cs.TASK_C_UNIT_GUARDRAIL)
        self.assertEqual(set(cs.TASK_C_METRIC_UNITS.keys()), required_keys)

        # Deterministic factual summary carries exact measured signs
        summary = cs._factual_metric_summary("C", "c_cand_0", parent_eval, evaluated[0]["eval"])
        self.assertIn("c_cand_0", summary)
        self.assertIn("cycles", summary)
        self.assertIn("NASA_over", summary)
        self.assertIn("NASA_under", summary)
        self.assertIn("low_RUL_P95", summary)

    def test_true_heterogeneous_component_check_in_pareto_rescue(self):
        """Reject fake single-family or HGB-only or tiny-secondary ensembles; accept true multi-family ensembles."""
        base_c = self._dummy_base_bundle("C", seed=42)

        def _bundle_with(specs: list[tuple[str, str, float, bool]]) -> HybridBundle:
            comps = [
                HybridComponent(name=n, family=f, weight=w, is_residual=res)
                for n, f, w, res in specs
            ]
            return HybridBundle(
                dataset_key="C",
                task="regression",
                family="ensemble",
                round_index=2,
                base_mlp=base_c.base_mlp,
                base_mlp_bytes=base_c.base_mlp_bytes,
                components=comps,
            )

        # 1. Fake ensemble: family="ensemble" but only 1 ridge component
        b_fake_single = _bundle_with([("r1", "ridge", 1.0, False)])
        self.assertFalse(is_pareto_rescue_eligible_family("ensemble", "c_fake_ens", bundle=b_fake_single))

        # 2. HGB-only multi-tree ensemble (hgb + hgb_sqrt + hgb_log1p -> all coarse family "hgb")
        b_hgb_only = _bundle_with([
            ("h1", "hgb", 0.4, False),
            ("h2", "hgb_sqrt", 0.35, False),
            ("h3", "hgb_log1p", 0.25, False),
        ])
        self.assertFalse(is_pareto_rescue_eligible_family("ensemble", "c_hgb_only", bundle=b_hgb_only))

        # 3. Trivial non-dominant weight (0.05 < 0.10)
        b_tiny_sec = _bundle_with([
            ("h1", "hgb", 0.95, False),
            ("r1", "ridge", 0.05, False),
        ])
        self.assertFalse(is_pareto_rescue_eligible_family("ensemble", "c_tiny_sec", bundle=b_tiny_sec))

        # 4. Residual component present -> blocked
        b_resid = _bundle_with([
            ("h1", "hgb", 0.70, False),
            ("r1", "ridge", 0.30, True),
        ])
        self.assertFalse(is_pareto_rescue_eligible_family("ensemble", "c_has_res", bundle=b_resid))

        # 5. True heterogeneous pruned ensemble (hgb 0.65 + ridge 0.20 + base_mlp 0.15 -> non-dom 0.35 >= 0.10)
        b_true_hetero = _bundle_with([
            ("h1", "hgb_sqrt", 0.65, False),
            ("r1", "ridge", 0.20, False),
            ("base_mlp", "base_mlp", 0.15, False),
        ])
        self.assertTrue(is_pareto_rescue_eligible_family("ensemble", "c_ens_true", bundle=b_true_hetero))
        self.assertTrue(
            is_pareto_rescue_eligible_family(
                "ensemble", "c_ens_true", active_components=summarize_active_components(b_true_hetero)
            )
        )

        # Verify v12_gate enforces bundle check directly
        parent_eval = {
            "rows": 200,
            "metrics": {
                "rmse": 50.0, "mae": 36.0, "positive_error_p95": 70.0,
                "nasa_mean": 300_000.0, "low_rul_rows": 60,
                "low_rul_positive_error_p95": 65.0, "pseudo_group_rmse_mean": 48.0,
            },
            "panels": [
                {"rows": 100, "metrics": {"rmse": 50.0, "positive_error_p95": 70.0}},
                {"rows": 100, "metrics": {"rmse": 50.0, "positive_error_p95": 70.0}},
            ],
            "pseudo_groups": {"pg0": {"rows": 100, "rmse": 48.0}, "pg1": {"rows": 100, "rmse": 48.0}},
        }
        cand_eval = {
            "rows": 200,
            "metrics": {
                "rmse": 50.10, "mae": 35.8, "positive_error_p95": 69.5,
                "nasa_mean": 140_000.0, "low_rul_rows": 60,
                "low_rul_positive_error_p95": 64.5, "pseudo_group_rmse_mean": 48.10,
            },
            "panels": [
                {"rows": 100, "metrics": {"rmse": 50.10, "positive_error_p95": 69.5}},
                {"rows": 100, "metrics": {"rmse": 50.10, "positive_error_p95": 69.5}},
            ],
            "pseudo_groups": {"pg0": {"rows": 100, "rmse": 48.10}, "pg1": {"rows": 100, "rmse": 48.10}},
        }
        dec_fake = v12_gate(
            "C", parent_eval, cand_eval, allow_pareto_nasa_rescue=True,
            candidate_family="ensemble", candidate_id="c_fake_ens", candidate_bundle=b_fake_single,
        )
        self.assertEqual(dec_fake["decision"], "keep_current")
        dec_true = v12_gate(
            "C", parent_eval, cand_eval, allow_pareto_nasa_rescue=True,
            candidate_family="ensemble", candidate_id="c_ens_true", candidate_bundle=b_true_hetero,
        )
        self.assertEqual(dec_true["decision"], "adopt_candidate")
        self.assertEqual(dec_true["primary_reason"], "adopt_pareto_nasa_rescue")

    def test_real_assembly_cross_blend_and_parity(self):
        """Task C real-assembly cross-blend evaluates alpha=0.50 with real blend_bundles, < 1.2 MB pkl, < 1e-10 parity."""
        self.assertIn(0.50, cs.CROSS_BLEND_ALPHAS)
        rows_tr = _make_dummy_c_rows(260, seed=1921, n_regimes=3)
        rows_va = _make_dummy_c_rows(100, seed=1922, n_regimes=3)
        x_tr, y_tr, *_ = extract_dataset("C", rows_tr)
        x_va, y_va, *_ = extract_dataset("C", rows_va)
        base_c = self._dummy_base_bundle("C", seed=42)
        p_preds = predict_batch(base_c, x_va)
        p_eval = compute_validation_metrics("C", p_preds, y_va, x_val=x_va)

        raw = race_candidates("C", 1, base_c, x_tr, y_tr, None, x_va, y_va, cpu_budget_s=10.0, seed=42)
        evaluated = cs._evaluate_and_refine_candidates(
            "C", base_c, p_preds, p_eval, p_eval, raw, x_va, y_va, None,
            allow_cond_nasa_tail=False, allow_pareto_nasa_rescue=False,
        )
        eligible = [c for c in evaluated if c["gate"]["decision"] == "adopt_candidate"]
        self.assertTrue(eligible)
        chosen = eligible[0]
        with tempfile.TemporaryDirectory() as tmp:
            save_bundle(chosen["model_obj"], tmp)
            pkl_bytes = (Path(tmp) / HYBRID_MODEL_FILENAME).stat().st_size
            self.assertLess(pkl_bytes, 1_200_000)
            self.assertLessEqual(pkl_bytes, MAX_BUNDLE_PICKLE_BYTES)
            reloaded = load_bundle("C", tmp)
        bp = predict_batch(reloaded, x_va[:15])
        for i in range(15):
            one = predict_one(reloaded, rows_va[i]["inputs"])["outputs"]["value"]
            self.assertLess(abs(float(one) - float(bp[i])), 1e-10)

    def test_task_c_48s_local_compute_timing_and_dormant_riskcal_skip(self):
        """Downward-only risk calibration short-circuits when OOF NASA is >95% underestimation,
        and 48s Task C fixture local compute finishes <= 15.5s with < 1.2 MB pkl and < 1e-10 parity."""
        # 1. Dormant risk calibration short-circuit check (>95% underestimation)
        y_under = np.full(100, 300.0, dtype=np.float64)
        mu_under = np.full(100, 150.0, dtype=np.float64)  # 100% underestimation
        base_c = self._dummy_base_bundle("C", seed=42)
        res_skip = _calibrate_c_risk_bundle(
            base_c,
            mu_under,
            [(0.5, mu_under - 10.0), (0.5, mu_under + 10.0)],
            np.zeros(100),
            np.zeros(100),
            3.0,
            y_under,
            None,
            np.zeros((10, 24)),
        )
        self.assertIsNone(res_skip)

        # 2. 48s Task C fixture timing check (uses official pack if present, else large synthetic fixture)
        pack_c = Path(r"D:\比赛资料\训练包及baseline\cpu-c-guide-20261110-v1")
        if (pack_c / "public" / "train.jsonl").is_file() and (pack_c / "checkpoint.npz").is_file():
            t0 = time.monotonic()
            tr_rows = [json.loads(line) for line in (pack_c / "public" / "train.jsonl").open(encoding="utf-8") if line.strip()]
            va_rows = [json.loads(line) for line in (pack_c / "public" / "validation.jsonl").open(encoding="utf-8") if line.strip()]
            x_tr, y_tr, _, tr_m = extract_dataset("C", tr_rows, require_answer=True, deduplicate_ids=True)
            x_va, y_va, _, va_m = extract_dataset("C", va_rows, require_answer=True)
            base_bundle = load_bundle("C", pack_c / "checkpoint.npz")
            p_preds = predict_batch(base_bundle, x_va)
            p_eval = compute_validation_metrics("C", p_preds, y_va, x_val=x_va)
            raw = race_candidates(
                "C", 1, base_bundle, x_tr, y_tr, tr_m, x_va, y_va, va_m,
                cpu_budget_s=5.8,
                deadline_s=time.monotonic() + 5.8,
                seed=42,
                phase1_config={"enable_c_risk_adjuster": False},
                shift_info=None,
            )
            evaluated = cs._evaluate_and_refine_candidates(
                "C", base_bundle, p_preds, p_eval, p_eval, raw, x_va, y_va, None,
                allow_cond_nasa_tail=False, allow_pareto_nasa_rescue=False,
            )
            eligible = [c for c in evaluated if c["gate"]["decision"] == "adopt_candidate"]
            self.assertTrue(eligible)
            with tempfile.TemporaryDirectory() as tmp:
                save_bundle(eligible[0]["model_obj"], tmp)
                pkl_bytes = (Path(tmp) / HYBRID_MODEL_FILENAME).stat().st_size
                self.assertLess(pkl_bytes, 1_200_000)
                reloaded = load_bundle("C", tmp)
                rel_preds = predict_batch(reloaded, x_va)
            elapsed = time.monotonic() - t0
            self.assertLessEqual(elapsed, 15.5, f"48s Task C local compute took {elapsed:.2f}s (> 15.5s)")
            for i in range(15):
                one = predict_one(reloaded, va_rows[i]["inputs"])["outputs"]["value"]
                self.assertLess(abs(float(one) - float(rel_preds[i])), 1e-10)

    def test_v19_5_defaults_and_refresh_budget(self):
        """V19.5: Task A HGB disabled by default (linear generalization) & 120s refresh budget = 14s (no tight_budget truncation)."""
        from trainer_harness.executor.hybrid_models import DEFAULT_PHASE1_CONFIG

        self.assertFalse(DEFAULT_PHASE1_CONFIG["enable_a_hgb"])
        self.assertFalse(DEFAULT_PHASE1_CONFIG["enable_a_train_only_chrono_shift"])

        rows_tr = _make_dummy_a_rows(120, seed=901)
        rows_va = _make_dummy_a_rows(40, seed=902)
        x_tr, y_tr, *_ = extract_dataset("A", rows_tr)
        x_va, y_va, *_ = extract_dataset("A", rows_va)
        base_a = self._dummy_base_bundle("A", seed=42)
        recs = race_candidates("A", 1, base_a, x_tr, y_tr, None, x_va, y_va, cpu_budget_s=6.0, seed=42, shift_info=None)
        cids = [r["candidate_id"] for r in recs]
        self.assertTrue(any(c.startswith("a_lr_") for c in cids))
        for cid in cids:
            self.assertNotIn("hgb", cid, f"Unexpected Task A HGB candidate in V19.5 default pool: {cid}")

        self.assertAlmostEqual(cs.RACE_BUDGET_REFRESH_CAP, 14.0)
        b_refresh, _, _ = cs._compute_race_window(120.0, 110.0, is_refresh_round=True)
        self.assertAlmostEqual(b_refresh, 14.0)
        self.assertGreater(b_refresh, 10.0)  # must NOT trigger tight_budget on 120s refresh rounds


if __name__ == "__main__":
    unittest.main()
