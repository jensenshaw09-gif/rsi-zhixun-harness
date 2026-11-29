"""V20 regression tests: self-blend exactness, parent load safety, state recovery,
decision receipt & 27B parser fidelity, strict in-fold OOF zero-leak, budget decoupling,
and fallback data fingerprint sensitivity.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

import contest_submission as submission
from trainer_harness.evaluation.v12_gate import V12_GATE_POLICY, V12_GATE_SHA256
from trainer_harness.executor.checkpoint import sha256
from trainer_harness.executor.hybrid_features import TaskCFeatureTransformer
from trainer_harness.executor.hybrid_models import (
    BASE_CHECKPOINT_FILENAME,
    DEFAULT_PHASE1_CONFIG,
    HYBRID_MODEL_FILENAME,
    HybridBundle,
    HybridComponent,
    _compute_c_asym_oof_predictions,
    _contiguous_block_splits,
    blend_bundles,
    bundle_sha256,
    load_bundle,
    predict_batch,
    predict_one,
    race_candidates,
    save_bundle,
)
from trainer_harness.planner.v9_decision import parse_candidate_choice_with_fallback
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge


import shutil

_OFFICIAL_C_CKPT = Path(r"D:\比赛资料\训练包及baseline\cpu-c-guide-20261110-v1\checkpoint.npz")


def _write_dummy_mlp(path: Path, dataset_key: str) -> None:
    if dataset_key == "C" and _OFFICIAL_C_CKPT.is_file():
        shutil.copy2(_OFFICIAL_C_CKPT, path)
        return
    dim = {"A": 128, "B": 52, "C": 24}[dataset_key]
    out_dim = 6 if dataset_key == "A" else 1
    rng = np.random.default_rng(7)
    w1 = rng.normal(0.0, 0.05, size=(dim, 16)).astype(np.float32)
    b1 = np.zeros(16, dtype=np.float32)
    w2 = rng.normal(0.0, 0.05, size=(16, out_dim)).astype(np.float32)
    b2 = np.array([120.0] if dataset_key != "A" else [0.0] * 6, dtype=np.float32)
    mean = np.zeros(dim, dtype=np.float32)
    scale = np.ones(dim, dtype=np.float32)
    meta = json.dumps({"dataset_key": dataset_key, "epochs": 1, "steps": 10}).encode("utf-8")
    np.savez(path, w1=w1, b1=b1, w2=w2, b2=b2, mean=mean, scale=scale, meta=np.frombuffer(meta, dtype=np.uint8))


def _make_dummy_c_data(n: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n, 24)).astype(np.float64)
    y = np.clip(120.0 - 18.0 * x[:, 0] + 12.0 * x[:, 1] + rng.normal(0.0, 5.0, size=n), 1.0, 350.0)
    rows = []
    for i in range(n):
        rows.append(
            {
                "id": f"c-{seed}-{i}",
                "inputs": {"sensors": x[i, :21].tolist(), "settings": x[i, 21:].tolist()},
                "answer": float(y[i]),
                "meta": {"source_subset": f"FD00{(i % 2) + 1}", "unit": int(i % 6) + 1},
            }
        )
    return x, y, rows


class _FakeRound:
    def __init__(
        self,
        *,
        dataset_key: str,
        round_index: int,
        parent_dir: Path,
        checkpoint_paths: list[str],
        tr_rows: list[dict],
        va_rows: list[dict],
        reply_text: str,
        state_dir: Path | None = None,
        history_entries: list[dict] | None = None,
        wall_seconds: float = 120.0,
    ):
        self.dataset_key = dataset_key
        self.round_index = round_index
        self.wall_seconds = wall_seconds
        self.max_output_tokens = 1024
        self.task = {
            "task": "classification" if dataset_key == "A" else "regression",
            "metric": "macro_f1" if dataset_key == "A" else "rmse",
            "metric_direction": "higher" if dataset_key == "A" else "lower",
        }
        self.limits = {"artifact_upload_protocol": "chunked-v1"}
        self.frame = {"run_id": "test-v20-run"}
        self.history_ids = ["h1"]
        self.call_ids = []
        self._history = list(history_entries or [])
        self._reply_text = reply_text
        self.state_path = str(state_dir) if state_dir is not None else None
        self.state_sha256 = "0" * 64 if state_dir is not None else None
        self.saved_state_dir = None
        self.submitted_calls = []
        self.finish_call = None

        ckpt_sha = sha256(parent_dir / BASE_CHECKPOINT_FILENAME)
        self.parent = SimpleNamespace(
            artifact_id=f"{dataset_key}-parent-r{round_index - 1}",
            checkpoint_sha256=f"sha256:{ckpt_sha}",
            descriptor={"checkpoint_paths": list(checkpoint_paths)},
            path=lambda rel: parent_dir / rel,
        )
        self.data = SimpleNamespace(
            training_rows=lambda: list(tr_rows),
            validation_rows=lambda: list(va_rows),
            train_path=None,
            validation_path=None,
        )

    def history(self):
        return list(self._history)

    def state_workspace(self, target: Path):
        target.mkdir(parents=True, exist_ok=True)
        if self.state_path and Path(self.state_path).is_dir():
            for item in Path(self.state_path).iterdir():
                if item.is_file():
                    (target / item.name).write_bytes(item.read_bytes())
        return target

    def save_state(self, directory: Path):
        self.saved_state_dir = Path(directory)

    def model(self, messages, **kwargs):
        cid = f"call-{len(self.call_ids) + 1}"
        self.call_ids.append(cid)
        return SimpleNamespace(text=self._reply_text, call_id=cid)

    def submit_candidate(self, cand_dir, **kwargs):
        self.submitted_calls.append({"cand_dir": Path(cand_dir), **kwargs})
        metric_name = "macro_f1" if self.dataset_key == "A" else "rmse"
        metric_val = 0.9 if self.dataset_key == "A" else 20.0
        return {
            "artifact_id": f"{self.dataset_key}-cand-{self.round_index}",
            "evaluation": {"metrics": {metric_name: metric_val}},
        }

    def finish(self, **kwargs):
        self.finish_call = kwargs
        return kwargs


class V20UpgradesTests(unittest.TestCase):
    def setUp(self):
        submission._prediction_bundle.cache_clear()

    def test_v20_task_a_linear_default_and_task_b_frozen(self):
        self.assertFalse(DEFAULT_PHASE1_CONFIG["enable_a_hgb"])
        self.assertFalse(DEFAULT_PHASE1_CONFIG["enable_a_train_only_chrono_shift"])
        self.assertTrue(DEFAULT_PHASE1_CONFIG["enable_b_gdro"])
        self.assertTrue(DEFAULT_PHASE1_CONFIG["enable_b_pure_dimless"])
        self.assertTrue(DEFAULT_PHASE1_CONFIG["enable_b_regime_corr"])
        self.assertFalse(DEFAULT_PHASE1_CONFIG["enable_b_pure_cluster"])
        self.assertFalse(DEFAULT_PHASE1_CONFIG["enable_b_regime_pure_cluster"])

    def test_v20_self_blend_exact_reuse_and_duplicate_component_merge(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt = tmp_path / BASE_CHECKPOINT_FILENAME
            _write_dummy_mlp(ckpt, "C")
            base_bundle = load_bundle("C", ckpt, baseline_dir=tmp_path)
            x_tr, y_tr, _ = _make_dummy_c_data(160, seed=101)
            x_va, _, _ = _make_dummy_c_data(40, seed=102)

            tf = TaskCFeatureTransformer(seed=42).fit(x_tr, y_tr)
            xm_tr = tf.transform_hgb_manifold(x_tr)
            xq_tr = tf.transform_quad_manifold(x_tr)

            trees = []
            for idx, l2_val in enumerate((1.0, 6.0, 20.0)):
                est = HistGradientBoostingRegressor(
                    max_iter=15, max_depth=4, l2_regularization=l2_val, random_state=42
                ).fit(xm_tr, y_tr)
                trees.append(
                    HybridComponent(
                        name=f"c_tree_{idx}",
                        family="hgb",
                        weight=0.25,
                        estimator=est,
                        transformer=tf,
                        transform_mode="hgb_manifold",
                        y_cap=400.0,
                    )
                )
            ridge = Ridge(alpha=100.0).fit(xq_tr, y_tr)
            r_comp = HybridComponent(
                name="c_ridge_man",
                family="ridge",
                weight=0.15,
                estimator=ridge,
                transformer=tf,
                transform_mode="quad_manifold",
                coef=ridge.coef_.copy(),
                intercept=float(ridge.intercept_),
                y_cap=400.0,
            )
            m_bundle = HybridBundle(
                dataset_key="C",
                task="regression",
                family="ensemble",
                round_index=1,
                base_mlp=base_bundle.base_mlp,
                base_mlp_bytes=base_bundle.base_mlp_bytes,
                components=[
                    *trees,
                    r_comp,
                    HybridComponent(name="base_mlp", family="base_mlp", weight=0.10, y_cap=400.0),
                ],
                y_cap=400.0,
            )

            # Save and reload M to get a distinct Python object representing the same model
            m_dir = tmp_path / "m_saved"
            save_bundle(m_bundle, m_dir)
            m_reloaded = load_bundle("C", m_dir, baseline_dir=tmp_path)
            ref_batch = predict_batch(m_reloaded, x_va)

            # 1) Self-blend across multiple alphas (including 0.50) must match per-sample atol=1e-12 after save+reload
            for alpha in (0.0, 0.25, 0.50, 0.75, 1.0):
                blended = blend_bundles(m_bundle, m_reloaded, alpha, candidate_id=f"self_{int(alpha * 100)}")
                b_dir = tmp_path / f"b_{int(alpha * 100)}"
                save_bundle(blended, b_dir)
                b_reloaded = load_bundle("C", b_dir, baseline_dir=tmp_path)
                got_batch = predict_batch(b_reloaded, x_va)
                np.testing.assert_allclose(got_batch, ref_batch, atol=1e-12, rtol=0.0)
                for row_i in range(5):
                    p_one = predict_one(
                        b_reloaded,
                        {"sensors": x_va[row_i, :21].tolist(), "settings": x_va[row_i, 21:].tolist()},
                    )["outputs"]["value"]
                    self.assertAlmostEqual(p_one, float(ref_batch[row_i]), places=10)

            # 2) Blending two different bundles that share an identical tree merges the shared tree before pruning,
            #    while same-name different-parameter trees remain separate.
            est_alt = HistGradientBoostingRegressor(
                max_iter=15, max_depth=3, l2_regularization=50.0, random_state=42
            ).fit(xm_tr, y_tr)
            same_name_diff_param = HybridComponent(
                name="c_tree_0",  # same name as trees[0], different estimator!
                family="hgb",
                weight=0.50,
                estimator=est_alt,
                transformer=tf,
                transform_mode="hgb_manifold",
                y_cap=400.0,
            )
            two_tree_m = HybridBundle(
                dataset_key="C",
                task="regression",
                family="ensemble",
                round_index=1,
                base_mlp=base_bundle.base_mlp,
                base_mlp_bytes=base_bundle.base_mlp_bytes,
                components=[
                    copy.copy(trees[0]),
                    copy.copy(trees[1]),
                    HybridComponent(name="base_mlp", family="base_mlp", weight=0.50, y_cap=400.0),
                ],
                y_cap=400.0,
            )
            other_bundle = HybridBundle(
                dataset_key="C",
                task="regression",
                family="ensemble",
                round_index=1,
                base_mlp=base_bundle.base_mlp,
                base_mlp_bytes=base_bundle.base_mlp_bytes,
                components=[
                    copy.copy(trees[1]),  # identical to trees[1] in two_tree_m
                    same_name_diff_param,
                    HybridComponent(name="base_mlp", family="base_mlp", weight=0.25, y_cap=400.0),
                ],
                y_cap=400.0,
            )
            cross = blend_bundles(other_bundle, two_tree_m, 0.50, candidate_id="cross_dedup")
            tree_names = [c.name for c in cross.components if c.family == "hgb"]
            # trees[1] was merged into 1 slot (not duplicated), and both c_tree_0 variants stayed distinct!
            self.assertEqual(tree_names.count("c_tree_1"), 1)
            self.assertEqual(tree_names.count("c_tree_0"), 2)
            self.assertEqual(len(tree_names), 3)

    def test_v20_declared_hybrid_parent_load_failure_keeps_parent_safely(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            work = tmp_path / "workspace"
            work.mkdir()
            parent_dir = tmp_path / "parent_r1"
            parent_dir.mkdir()
            _write_dummy_mlp(parent_dir / BASE_CHECKPOINT_FILENAME, "C")
            # Corrupt the declared hybrid_model.pkl
            (parent_dir / HYBRID_MODEL_FILENAME).write_bytes(b"corrupted-not-a-pickle")

            _, _, tr_rows = _make_dummy_c_data(80, seed=201)
            _, _, va_rows = _make_dummy_c_data(40, seed=202)
            rnd = _FakeRound(
                dataset_key="C",
                round_index=2,
                parent_dir=parent_dir,
                checkpoint_paths=[BASE_CHECKPOINT_FILENAME, HYBRID_MODEL_FILENAME],
                tr_rows=tr_rows,
                va_rows=va_rows,
                reply_text='{"candidate_id":"keep","evidence_refs":[],"hypothesis":"Keep parent.","expected_evidence":"n/a"}',
            )
            with (
                mock.patch.object(submission, "WORKSPACE", work),
                mock.patch.object(submission, "BASELINE_ROOT", tmp_path),
            ):
                submission.train(rnd)

            result = rnd.finish_call
            self.assertIsNotNone(result)
            self.assertEqual(result["selected_artifact_id"], rnd.parent.artifact_id)
            self.assertEqual(len(rnd.submitted_calls), 0)
            self.assertEqual(len(rnd.call_ids), 1)
            it = result["configuration"]["iteration"]
            self.assertEqual(it["status"], "parent_hybrid_load_failed")
            self.assertIn("parent_load_error", it)
            self.assertFalse(it["decision_receipt"]["trained"])
            self.assertFalse(it["decision_receipt"]["uploaded_for_measurement"])
            self.assertFalse(it["decision_receipt"]["host_adopted"])

    def test_v20_state_recovery_matches_mounted_rescue_and_handles_non_upload_history(self):
        parent_sha = "a" * 64
        cand_sha = "b" * 64
        old_tr_sha = "c" * 64
        old_va_sha = "d" * 64
        new_tr_sha = "e" * 64
        new_va_sha = "f" * 64

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            parent_dir = tmp_path / "parent"
            parent_dir.mkdir()
            _write_dummy_mlp(parent_dir / BASE_CHECKPOINT_FILENAME, "C")

            # Case 1: Legacy measured history (adopted R1) with missing mounted state
            legacy_history = [
                {
                    "selected_artifact_id": "C-cand-1",
                    "configuration": {
                        "iteration": {
                            "status": "measured",
                            "training_rows": 500,
                            "validation_rows": 100,
                            "candidate": {
                                "round": 1,
                                "candidate_id": "C-cand-1",
                                "selected_artifact_id": "C-cand-1",
                                "host_primary_metric": 47.7,
                                "parent_sha256": parent_sha,
                                "candidate_sha256": cand_sha,
                                "train_sha256": old_tr_sha,
                                "validation_sha256": old_va_sha,
                                "training_rows": 500,
                                "parent_metrics": {"rmse": 51.8, "nasa_mean": 171921.0, "low_rul_positive_error_p95": 35.0},
                                "candidate_metrics": {"rmse": 47.7, "nasa_mean": 65765.0, "low_rul_positive_error_p95": 24.0, "group_rmse_max": 58.0},
                            },
                        }
                    },
                }
            ]
            rnd_missing = _FakeRound(
                dataset_key="C",
                round_index=9,
                parent_dir=parent_dir,
                checkpoint_paths=[BASE_CHECKPOINT_FILENAME],
                tr_rows=[],
                va_rows=[],
                reply_text="{}",
                state_dir=None,
                history_entries=legacy_history,
            )
            _, rec_state, origin = submission._iteration_progress(
                rnd_missing, tmp_path / "r_missing", legacy_history, expected_parent_bundle_sha=cand_sha
            )
            self.assertEqual(origin, "history")
            self.assertIn("last_race", rec_state)
            lr = rec_state["last_race"]
            self.assertEqual(lr["result_bundle_sha256"], cand_sha)
            self.assertEqual(lr["parent_nasa"], 65765.0)
            self.assertEqual(lr["parent_low_rul_p95"], 24.0)
            self.assertEqual(lr["train_sha256"], old_tr_sha)
            # Verify rescue eligibility matches normal mounted state
            allow_cond_rec = bool(lr) and (new_tr_sha != lr.get("train_sha256") or new_va_sha != lr.get("validation_sha256"))
            self.assertTrue(allow_cond_rec)

            # Case 2: Latest race had NO upload (V20 last_race snapshot in configuration.iteration.last_race)
            non_upload_history = [
                *legacy_history,
                {
                    "selected_artifact_id": "C-cand-1",
                    "configuration": {
                        "iteration": {
                            "status": "no_improving_candidate",
                            "last_race": {
                                "round_index": 8,
                                "result_bundle_sha256": cand_sha,
                                "train_sha256": new_tr_sha,
                                "train_rows": 700,
                                "validation_sha256": old_va_sha,
                                "validation_rows": 120,
                                "released_entity_signatures": ["sig1"],
                                "parent_nasa": 80000.0,
                                "parent_low_rul_p95": 25.0,
                                "parent_group_rmse_max": 62.0,
                            },
                        }
                    },
                },
            ]
            _, rec_state2, _ = submission._iteration_progress(
                rnd_missing, tmp_path / "r_nonup", non_upload_history, expected_parent_bundle_sha=cand_sha
            )
            self.assertEqual(rec_state2["last_race"]["round_index"], 8)
            self.assertEqual(rec_state2["last_race"]["parent_nasa"], 80000.0)

            # Case 3: Mismatched parent bundle digest -> conservative None
            _, rec_state3, _ = submission._iteration_progress(
                rnd_missing, tmp_path / "r_mismatch", non_upload_history, expected_parent_bundle_sha="9" * 64
            )
            self.assertNotIn("last_race", rec_state3)

    def test_v20_27b_parser_no_silent_backfill_and_strict_keep_on_error(self):
        refs = ["current_release", "prev-1"]
        allowed = ["c1", "c2"]

        # Valid selection with empty evidence_refs: MUST NOT silently backfill refs!
        parsed_empty_refs = parse_candidate_choice_with_fallback(
            '{"candidate_id":"c1","evidence_refs":[],"hypothesis":"Try c1.","expected_evidence":"Gain."}',
            allowed,
            refs,
            fallback_id="keep",
            strict_keep_on_error=True,
        )
        self.assertEqual(parsed_empty_refs["kind"], "select")
        self.assertEqual(parsed_empty_refs["evidence_refs"], [])
        self.assertEqual(parsed_empty_refs["raw_evidence_refs"], [])
        self.assertFalse(parsed_empty_refs["evidence_refs_valid"])
        self.assertFalse(parsed_empty_refs["fallback_used"])

        # Invalid evidence_refs: raw preserved, valid filtered without backfill
        parsed_bad_refs = parse_candidate_choice_with_fallback(
            '{"candidate_id":"c2","evidence_refs":["bogus_ref"],"hypothesis":"Try c2."}',
            allowed,
            refs,
            fallback_id="keep",
            strict_keep_on_error=True,
        )
        self.assertEqual(parsed_bad_refs["raw_evidence_refs"], ["bogus_ref"])
        self.assertEqual(parsed_bad_refs["evidence_refs"], [])
        self.assertFalse(parsed_bad_refs["evidence_refs_valid"])

        # Malformed or invalid candidate_id with strict_keep_on_error=True -> explicitly keep parent
        for bad in ("not json at all", '{"candidate_id":"nonexistent"}', ""):
            res = parse_candidate_choice_with_fallback(
                bad, allowed, refs, fallback_id="c1", strict_keep_on_error=True
            )
            self.assertEqual(res["kind"], "keep")
            self.assertEqual(res["candidate_id"], "keep")
            self.assertTrue(res["fallback_used"])
            self.assertEqual(res["parse_status"], "parse_error")
            self.assertEqual(res["evidence_refs"], [])

    def test_v20_strict_infold_oof_zero_heldout_label_leak(self):
        x_tr, y_tr, _ = _make_dummy_c_data(180, seed=303)
        splits = _contiguous_block_splits(len(x_tr), max_splits=2, min_block_rows=15)
        self.assertEqual(len(splits), 2)
        _, va0 = splits[0]
        rng = np.random.default_rng(777)
        y_perm = y_tr.copy()
        y_perm[va0] = rng.permutation(y_perm[va0])

        oof_orig, _ = _compute_c_asym_oof_predictions(
            x_tr, y_tr, use_manifold=True, strict_infold=True, is_large_c=False, seed=42
        )
        oof_perm, _ = _compute_c_asym_oof_predictions(
            x_tr, y_perm, use_manifold=True, strict_infold=True, is_large_c=False, seed=42
        )
        max_diff = float(np.max(np.abs(oof_orig[va0] - oof_perm[va0])))
        self.assertEqual(max_diff, 0.0)

    def test_v20_budget_decoupling_and_windows(self):
        # 120s refresh vs official >=600s tier vs 48s
        b_120_ref, _, _ = submission._compute_race_window(120.0, 118.0, True)
        self.assertAlmostEqual(b_120_ref, 14.0, places=3)
        b_600_norm, _, _ = submission._compute_race_window(600.0, 595.0, False)
        self.assertAlmostEqual(b_600_norm, 32.0, places=3)
        b_600_ref, _, _ = submission._compute_race_window(600.0, 595.0, True)
        self.assertAlmostEqual(b_600_ref, 20.0, places=3)
        self.assertEqual(len(V12_GATE_SHA256), 64)
        self.assertEqual(len(submission.EFFECTIVE_POLICY_SHA256), 64)
        self.assertEqual(V12_GATE_POLICY["schema_version"], 5)

    def test_v20_fallback_data_fingerprint_sensitive_to_features_and_groups(self):
        ids = ["a", "b", "c", "d"]
        y = np.array([10.0, 20.0, 30.0, 40.0])
        x1 = np.ones((4, 6), dtype=np.float64)
        x2 = x1.copy()
        x2[2, 3] = 2.0
        g1 = ["FD001/1", "FD001/1", "FD001/2", "FD001/2"]
        g2 = ["FD001/1", "FD001/2", "FD001/2", "FD001/2"]

        h_base = submission._split_sha256(None, ids, y, x=x1, group_keys=g1)
        h_feat = submission._split_sha256(None, ids, y, x=x2, group_keys=g1)
        h_grp = submission._split_sha256(None, ids, y, x=x1, group_keys=g2)
        self.assertNotEqual(h_base, h_feat)
        self.assertNotEqual(h_base, h_grp)

    def test_v20_unparseable_27b_reply_explicitly_keeps_parent_in_train(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            work = tmp_path / "workspace"
            work.mkdir()
            parent_dir = tmp_path / "parent_r2"
            parent_dir.mkdir()
            _write_dummy_mlp(parent_dir / BASE_CHECKPOINT_FILENAME, "C")

            _, _, tr_rows = _make_dummy_c_data(120, seed=401)
            _, _, va_rows = _make_dummy_c_data(60, seed=402)
            rnd = _FakeRound(
                dataset_key="C",
                round_index=2,
                parent_dir=parent_dir,
                checkpoint_paths=[BASE_CHECKPOINT_FILENAME],
                tr_rows=tr_rows,
                va_rows=va_rows,
                reply_text="<<<UNPARSEABLE GARBAGE FROM 27B>>>",
            )
            with (
                mock.patch.object(submission, "WORKSPACE", work),
                mock.patch.object(submission, "BASELINE_ROOT", tmp_path),
            ):
                submission.train(rnd)

            result = rnd.finish_call
            self.assertIsNotNone(result)
            self.assertEqual(result["selected_artifact_id"], rnd.parent.artifact_id)
            self.assertEqual(len(rnd.submitted_calls), 0)
            it = result["configuration"]["iteration"]
            rcpt = it["decision_receipt"]
            self.assertTrue(rcpt["fallback_used"])
            self.assertEqual(rcpt["parse_status"], "parse_error")
            self.assertFalse(rcpt["uploaded_for_measurement"])
            self.assertFalse(rcpt["host_adopted"])
            self.assertIn(result["configuration"]["v12_race"]["outcome"], ("llm_parse_error_kept_parent", "gate_rejected_all"))

    def test_v20_quota_probe_failed_reload_gate_receipt_is_truthful(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            work = tmp_path / "workspace"
            work.mkdir()
            parent_dir = tmp_path / "parent_r2"
            parent_dir.mkdir()
            _write_dummy_mlp(parent_dir / BASE_CHECKPOINT_FILENAME, "C")

            _, _, tr_rows = _make_dummy_c_data(120, seed=501)
            _, _, va_rows = _make_dummy_c_data(60, seed=502)

            def _select_first(messages, **kwargs):
                ctx = json.loads(messages[-1]["content"])
                allowed = ctx.get("allowed_candidate_ids") or []
                cid = allowed[0] if allowed else "keep"
                return SimpleNamespace(
                    text=json.dumps({
                        "candidate_id": cid,
                        "evidence_refs": ["current_release"],
                        "hypothesis": "Run mandatory measurement probe.",
                        "expected_evidence": "Measure on host.",
                    }),
                    call_id="call-probe",
                )

            rnd = _FakeRound(
                dataset_key="C",
                round_index=2,
                parent_dir=parent_dir,
                checkpoint_paths=[BASE_CHECKPOINT_FILENAME],
                tr_rows=tr_rows,
                va_rows=va_rows,
                reply_text="{}",
            )
            rnd.model = _select_first

            # Force every candidate to fail the mandatory protection gate so quota_probe triggers
            rejected_gate = {
                "decision": "keep_parent",
                "primary_reason": "nasa_worsened",
                "mode": "v20_test",
                "gate_config_sha256": V12_GATE_SHA256,
            }
            with (
                mock.patch.object(submission, "WORKSPACE", work),
                mock.patch.object(submission, "BASELINE_ROOT", tmp_path),
                mock.patch.object(submission, "_gate_candidate_eval", return_value=rejected_gate),
            ):
                submission.train(rnd)

            result = rnd.finish_call
            self.assertIsNotNone(result)
            self.assertEqual(len(rnd.submitted_calls), 1)
            self.assertEqual(result["selected_artifact_id"], rnd.parent.artifact_id)
            change_summary = rnd.submitted_calls[0]["change_summary"]
            self.assertNotIn("落盘回读通过完整保护门", change_summary)
            self.assertIn("仅用于最低测量次数探针上传", change_summary)
            rcpt = result["configuration"]["iteration"]["decision_receipt"]
            self.assertTrue(rcpt["trained"])
            self.assertTrue(rcpt["uploaded_for_measurement"])
            self.assertTrue(rcpt["quota_probe"])
            self.assertFalse(rcpt["reload_gate_passed"])
            self.assertFalse(rcpt["host_adopted"])

    def test_v20_memo_free_digest_hgbc_extratrees_and_guard_off_merge(self):
        import pickle
        from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier
        from trainer_harness.executor.hybrid_models import (
            _canonical_dict_digest,
            _component_semantic_digest,
        )

        rng = np.random.default_rng(77)
        x = rng.normal(size=(180, 8))
        y_cls = rng.integers(0, 3, size=180)
        y_reg = rng.uniform(0.0, 250.0, size=180)

        hgb_c = HistGradientBoostingClassifier(max_iter=12, max_depth=3, random_state=42).fit(x, y_cls)
        comp_c1 = HybridComponent(name="a_hgb", family="hgb", weight=0.5, estimator=hgb_c, classes=np.array([0, 1, 2]))
        comp_c2 = pickle.loads(pickle.dumps(comp_c1))
        self.assertEqual(_component_semantic_digest(comp_c1), _component_semantic_digest(comp_c2))
        _ = comp_c2.estimator.predict_proba(x[:4])
        self.assertEqual(_component_semantic_digest(comp_c1), _component_semantic_digest(comp_c2))

        et = ExtraTreesRegressor(n_estimators=8, max_depth=4, random_state=42).fit(x, y_reg)
        comp_e1 = HybridComponent(name="c_et", family="extratrees", weight=0.5, estimator=et)
        comp_e2 = pickle.loads(pickle.dumps(comp_e1))
        self.assertEqual(_component_semantic_digest(comp_e1), _component_semantic_digest(comp_e2))

        d_a = {"kind": "risk", "weights": np.array([1.0, 2.0, 3.0]), "scale": np.float64(0.5)}
        d_b = {"kind": "risk", "weights": np.array([0.0, 1.0, 2.0, 3.0])[1:], "scale": 0.5}
        self.assertEqual(_canonical_dict_digest(d_a), _canonical_dict_digest(d_b))

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt = tmp_path / BASE_CHECKPOINT_FILENAME
            _write_dummy_mlp(ckpt, "C")
            base = load_bundle("C", ckpt, baseline_dir=tmp_path)
            h1 = HistGradientBoostingRegressor(max_iter=12, max_depth=3, l2_regularization=1.0, random_state=1).fit(x, y_reg)
            h2 = HistGradientBoostingRegressor(max_iter=12, max_depth=4, l2_regularization=25.0, random_state=2).fit(x, y_reg)
            b1 = HybridBundle(
                dataset_key="C",
                task="regression",
                family="f1",
                round_index=1,
                base_mlp=base.base_mlp,
                base_mlp_bytes=base.base_mlp_bytes,
                components=[
                    HybridComponent(name="c1", family="hgb", weight=0.6, estimator=h1),
                    HybridComponent(name="base_mlp", family="base_mlp", weight=0.4),
                ],
            )
            b2 = HybridBundle(
                dataset_key="C",
                task="regression",
                family="f2",
                round_index=2,
                base_mlp=base.base_mlp,
                base_mlp_bytes=base.base_mlp_bytes,
                components=[
                    HybridComponent(name="c1_dup", family="hgb", weight=0.5, estimator=pickle.loads(pickle.dumps(h1))),
                    HybridComponent(name="c2", family="hgb", weight=0.5, estimator=h2),
                ],
            )
            bl_on = blend_bundles(b1, b2, 0.5)
            self.assertEqual(len(bl_on.components), 3)
            # Self-blend of ExtraTrees bundle across save+reload must reuse identically
            et_bundle = HybridBundle(
                dataset_key="C",
                task="regression",
                family="et_ens",
                round_index=1,
                base_mlp=base.base_mlp,
                base_mlp_bytes=base.base_mlp_bytes,
                components=[
                    HybridComponent(name="c_et", family="extratrees", weight=0.6, estimator=et),
                    HybridComponent(name="base_mlp", family="base_mlp", weight=0.4),
                ],
                risk_adjuster=d_a,
            )
            et_reloaded = pickle.loads(pickle.dumps(et_bundle))
            et_reloaded.risk_adjuster = d_b
            self.assertIs(blend_bundles(et_bundle, et_reloaded, 0.5), et_reloaded)


if __name__ == "__main__":
    unittest.main()
