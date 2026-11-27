"""V12 round-level harness tests: hybrid race, 1-RPC 27B, selective upload, predict cache, and SwanLab export."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

_CONTEST_DIR = Path(__file__).resolve().parent
_SOURCE_ROOT = _CONTEST_DIR.parents[1]
for p in (str(_CONTEST_DIR), str(_SOURCE_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import contest_submission as submission  # noqa: E402
from test_hybrid_models import (  # noqa: E402
    _make_dummy_a_rows,
    _make_dummy_b_rows,
    _make_dummy_c_rows,
    _write_dummy_mlp,
)
from trainer_harness.executor.checkpoint import sha256  # noqa: E402
from trainer_harness.executor.hybrid_models import BASE_CHECKPOINT_FILENAME, HYBRID_MODEL_FILENAME  # noqa: E402
from trainer_harness.planner.v9_decision import parse_candidate_choice_with_fallback  # noqa: E402
from trainer_harness.tracking.offline import export_contest_iterations  # noqa: E402


class UnknownOutcome(RuntimeError):
    code = "RPC_OUTCOME_UNKNOWN"


def _make_round(
    dataset_key: str,
    prev_dir: Path,
    train_rows: list[dict],
    val_rows: list[dict],
    *,
    round_index: int = 1,
    checkpoint_paths: list[str] | None = None,
    wall_seconds: float = 120.0,
    can_upload: bool = True,
    mounted_state: dict | None = None,
    model_reply_fn=None,
    host_metric_value: float | None = None,
    candidate_id: str = "host-cand-1",
):
    checkpoint_paths = checkpoint_paths or [BASE_CHECKPOINT_FILENAME]
    ckpt_sha = sha256(prev_dir / BASE_CHECKPOINT_FILENAME)
    call_ids: list[str] = []
    saved: list[dict] = []

    def model_side_effect(messages, **kwargs):
        call_id = f"call-{len(call_ids) + 1}"
        call_ids.append(call_id)
        assert kwargs.get("enable_thinking") is False
        ctx = json.loads(messages[-1]["content"])
        if model_reply_fn is not None:
            text = model_reply_fn(ctx)
        else:
            allowed = ctx.get("allowed_candidate_ids") or []
            cid = allowed[0] if allowed else "keep"
            text = json.dumps({
                "candidate_id": cid,
                "evidence_refs": ctx.get("evidence_refs", []),
                "hypothesis": "Select strongest eligible candidate from local race.",
                "expected_evidence": "Host confirms primary improvement with protections.",
            })
        return SimpleNamespace(text=text, call_id=call_id)

    def parent_path(rel):
        if rel not in checkpoint_paths:
            raise ValueError(f"undeclared parent path: {rel}")
        return prev_dir / rel

    def state_workspace(path):
        path.mkdir(parents=True, exist_ok=True)
        if mounted_state is not None:
            (path / submission.ITERATION_STATE_FILE).write_text(json.dumps(mounted_state), encoding="utf-8")
        return path

    def save_state(path):
        saved.append(json.loads((path / submission.ITERATION_STATE_FILE).read_text(encoding="utf-8")))

    metric_name = submission.CONTRACTS[dataset_key][1]
    if host_metric_value is None:
        host_metric_value = 0.95 if dataset_key == "A" else 1.0

    def submit_candidate(directory, **kwargs):
        return {
            "artifact_id": candidate_id,
            "summary": {"metrics": {metric_name: host_metric_value}},
            "submitted_dir": str(directory),
            "submitted_kwargs": kwargs,
        }

    return SimpleNamespace(
        dataset_key=dataset_key,
        task={
            "task": submission.CONTRACTS[dataset_key][0],
            "metric": metric_name,
            "metric_direction": submission.CONTRACTS[dataset_key][2],
        },
        round_index=round_index,
        frame={"run_id": f"run-{dataset_key}"},
        wall_seconds=wall_seconds,
        max_output_tokens=1024,
        limits={"artifact_upload_protocol": "chunked-v1"} if can_upload else {},
        state_path=str(prev_dir) if mounted_state is not None else None,
        state_sha256="sha256:" + "a" * 64 if mounted_state is not None else "",
        artifacts=[],
        parent=SimpleNamespace(
            artifact_id=f"parent-{dataset_key}-{round_index - 1}",
            checkpoint_sha256="sha256:" + ckpt_sha,
            descriptor={"checkpoint_paths": checkpoint_paths},
            path=parent_path,
        ),
        history=lambda: [],
        history_ids=[],
        call_ids=call_ids,
        model=Mock(side_effect=model_side_effect),
        data=SimpleNamespace(
            training_rows=lambda: iter(train_rows),
            validation_rows=lambda: iter(val_rows),
        ),
        submit_candidate=Mock(side_effect=submit_candidate),
        state_workspace=Mock(side_effect=state_workspace),
        save_state=Mock(side_effect=save_state),
        saved_states=saved,
        finish=Mock(),
    )


class V12HarnessTests(unittest.TestCase):
    def setUp(self):
        submission._prediction_bundle.cache_clear()

    def test_parse_candidate_choice_with_deterministic_fallback(self):
        refs = ["current_release", "prev-1"]
        allowed = ["c1", "c2"]
        # Valid JSON
        ok = parse_candidate_choice_with_fallback(
            '{"candidate_id":"c2","evidence_refs":["current_release"],"hypothesis":"Try c2.","expected_evidence":"Lower RMSE."}',
            allowed, refs, fallback_id="c1",
        )
        self.assertEqual(ok["candidate_id"], "c2")
        self.assertFalse(ok["fallback_used"])

        # Malformed / truncated / invalid ID falls back to deterministic best candidate c1
        for bad in ("not json", '{"candidate_id":"unknown"}', "```json\n{bad"):
            fb = parse_candidate_choice_with_fallback(bad, allowed, refs, fallback_id="c1")
            self.assertEqual(fb["kind"], "select")
            self.assertEqual(fb["candidate_id"], "c1")
            self.assertTrue(fb["fallback_used"])

        # Fallback to keep when no eligible candidate
        fb_keep = parse_candidate_choice_with_fallback("bad", [], refs, fallback_id="keep")
        self.assertEqual(fb_keep["kind"], "keep")
        self.assertTrue(fb_keep["fallback_used"])

    def test_round1_to_round2_hybrid_persistence_1_rpc_and_predict_cache(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            work = tmp_path / "workspace"
            work.mkdir()
            prev1 = tmp_path / "prev1"
            prev1.mkdir()
            ckpt1 = prev1 / BASE_CHECKPOINT_FILENAME
            _write_dummy_mlp(ckpt1, "B")
            base_sha = sha256(ckpt1)

            tr_rows = _make_dummy_b_rows(120, seed=10)
            va_rows = _make_dummy_b_rows(70, seed=11)

            uploaded_copy = tmp_path / "uploaded_r1"
            uploaded_copy.mkdir()

            with (
                patch.object(submission, "WORKSPACE", work),
                patch.dict(submission.BASELINES, {"B": base_sha}),
            ):
                rnd1 = _make_round("B", prev1, tr_rows, va_rows, round_index=1, host_metric_value=5.0)
                orig_submit = rnd1.submit_candidate.side_effect

                def capture_submit(directory, **kwargs):
                    for rel in kwargs["checkpoint_paths"]:
                        src = Path(directory) / rel
                        (uploaded_copy / rel).write_bytes(src.read_bytes())
                    return orig_submit(directory, **kwargs)

                rnd1.submit_candidate.side_effect = capture_submit
                submission.train(rnd1)

                # Exactly 1 LLM RPC call, 1 submit_candidate with all produced checkpoint paths.
                self.assertEqual(rnd1.model.call_count, 1)
                rnd1.submit_candidate.assert_called_once()
                ckpt_paths = rnd1.submit_candidate.call_args.kwargs["checkpoint_paths"]
                self.assertIn(BASE_CHECKPOINT_FILENAME, ckpt_paths)
                self.assertIn(HYBRID_MODEL_FILENAME, ckpt_paths)
                rnd1.finish.assert_called_once()
                finish_kw = rnd1.finish.call_args.kwargs
                self.assertEqual(finish_kw["selected_artifact_id"], "host-cand-1")
                self.assertEqual(len(finish_kw["model_call_ids"]), 1)

                # Verify predict(sample, model_dir) works on both Round 1 plain baseline and Round 1 hybrid artifact.
                sample = SimpleNamespace(task="regression", inputs=va_rows[0]["inputs"], dataset_key="B")
                with patch.dict(os.environ, {"CONTEST_ARTIFACT_PATH": str(prev1 / BASE_CHECKPOINT_FILENAME)}):
                    pred_base = submission.predict(sample, prev1)
                self.assertGreaterEqual(pred_base["outputs"]["value"], 0.0)

                with patch.dict(os.environ, {"CONTEST_ARTIFACT_PATH": str(uploaded_copy / BASE_CHECKPOINT_FILENAME)}):
                    pred_hyb1 = submission.predict(sample, uploaded_copy)
                    pred_hyb2 = submission.predict(sample, uploaded_copy)
                self.assertEqual(pred_hyb1, pred_hyb2)
                self.assertGreaterEqual(pred_hyb1["outputs"]["value"], 0.0)

                # Round 4 (after quota >= 3) with identical uploaded hybrid parent & same data:
                # skip redundant race & upload cleanly, making 1 RPC call.
                quota_state = dict(
                    rnd1.saved_states[0],
                    experiments=[
                        dict(rnd1.saved_states[0]["experiments"][0], round=1, candidate_id="host-cand-1"),
                        dict(rnd1.saved_states[0]["experiments"][0], round=2, candidate_id="host-cand-2"),
                        dict(rnd1.saved_states[0]["experiments"][0], round=3, candidate_id="host-cand-3"),
                    ],
                )
                rnd4 = _make_round(
                    "B",
                    uploaded_copy,
                    tr_rows,
                    va_rows,
                    round_index=4,
                    checkpoint_paths=ckpt_paths,
                    mounted_state=quota_state,
                    candidate_id="host-cand-4",
                )
                submission.train(rnd4)
                self.assertEqual(rnd4.model.call_count, 1)
                rnd4.submit_candidate.assert_not_called()
                self.assertEqual(rnd4.finish.call_args.kwargs["selected_artifact_id"], rnd4.parent.artifact_id)
                self.assertEqual(rnd4.finish.call_args.kwargs["configuration"]["iteration"]["status"], "no_improving_candidate")

                # Offline SwanLab export helper test
                export_dir = tmp_path / "swan_export"
                exported = export_contest_iterations(rnd1.saved_states[0]["experiments"], export_dir, task_id="B")
                self.assertEqual(exported["records_exported"], 1)
                self.assertTrue(Path(exported["events_path"]).is_file())
                self.assertTrue((export_dir / "contest-swan-export.json").is_file())

    def test_skipped_rounds_make_exactly_one_rpc_and_no_upload(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            work = tmp_path / "workspace"
            work.mkdir()
            prev = tmp_path / "prev"
            prev.mkdir()
            _write_dummy_mlp(prev / BASE_CHECKPOINT_FILENAME, "A")
            base_sha = sha256(prev / BASE_CHECKPOINT_FILENAME)
            tr_rows = _make_dummy_a_rows(30, seed=1)
            va_rows = _make_dummy_a_rows(20, seed=2)  # < 30 -> insufficient_validation

            with (
                patch.object(submission, "WORKSPACE", work),
                patch.dict(submission.BASELINES, {"A": base_sha}),
            ):
                rnd = _make_round("A", prev, tr_rows, va_rows, round_index=1)
                submission.train(rnd)
                self.assertEqual(rnd.model.call_count, 1)
                rnd.submit_candidate.assert_not_called()
                rnd.finish.assert_called_once()
                self.assertEqual(rnd.finish.call_args.kwargs["configuration"]["iteration"]["status"], "insufficient_validation")

    def test_host_regression_keeps_parent_without_extra_model_call(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            work = tmp_path / "workspace"
            work.mkdir()
            prev = tmp_path / "prev"
            prev.mkdir()
            _write_dummy_mlp(prev / BASE_CHECKPOINT_FILENAME, "B")
            base_sha = sha256(prev / BASE_CHECKPOINT_FILENAME)
            tr_rows = _make_dummy_b_rows(120, seed=5)
            va_rows = _make_dummy_b_rows(70, seed=6)

            with (
                patch.object(submission, "WORKSPACE", work),
                patch.dict(submission.BASELINES, {"B": base_sha}),
            ):
                rnd = _make_round("B", prev, tr_rows, va_rows, round_index=1, host_metric_value=1e9)
                submission.train(rnd)
                self.assertEqual(rnd.model.call_count, 1)
                rnd.submit_candidate.assert_called_once()
                self.assertEqual(rnd.finish.call_args.kwargs["selected_artifact_id"], rnd.parent.artifact_id)
                self.assertEqual(
                    rnd.finish.call_args.kwargs["configuration"]["iteration"]["candidate"]["gate_reason"],
                    "host_no_net_gain",
                )

    def test_unknown_upload_outcome_propagates_cleanly(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            work = tmp_path / "workspace"
            work.mkdir()
            prev = tmp_path / "prev"
            prev.mkdir()
            _write_dummy_mlp(prev / BASE_CHECKPOINT_FILENAME, "B")
            base_sha = sha256(prev / BASE_CHECKPOINT_FILENAME)
            tr_rows = _make_dummy_b_rows(120, seed=7)
            va_rows = _make_dummy_b_rows(70, seed=8)

            with (
                patch.object(submission, "WORKSPACE", work),
                patch.dict(submission.BASELINES, {"B": base_sha}),
            ):
                rnd = _make_round("B", prev, tr_rows, va_rows, round_index=1)
                rnd.submit_candidate.side_effect = UnknownOutcome("rpc unknown")
                with self.assertRaises(UnknownOutcome):
                    submission.train(rnd)
                rnd.finish.assert_not_called()

    def test_prompt_exposes_quota_probe_and_retrain_flags(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            work = tmp_path / "workspace"
            work.mkdir()
            prev = tmp_path / "prev"
            prev.mkdir()
            _write_dummy_mlp(prev / BASE_CHECKPOINT_FILENAME, "B")
            base_sha = sha256(prev / BASE_CHECKPOINT_FILENAME)
            tr_rows = _make_dummy_b_rows(120, seed=13)
            va_rows = _make_dummy_b_rows(70, seed=14)
            seen_ctx = {}

            def capture_reply(ctx):
                seen_ctx.update(ctx)
                allowed = ctx.get("allowed_candidate_ids") or []
                return json.dumps({
                    "candidate_id": allowed[0] if allowed else "keep",
                    "evidence_refs": ctx.get("evidence_refs", []),
                    "hypothesis": "Capture prompt fields.",
                    "expected_evidence": "Host checks protections.",
                })

            with (
                patch.object(submission, "WORKSPACE", work),
                patch.dict(submission.BASELINES, {"B": base_sha}),
            ):
                rnd = _make_round("B", prev, tr_rows, va_rows, round_index=1, model_reply_fn=capture_reply)
                submission.train(rnd)
                self.assertTrue(seen_ctx.get("candidates_retrained_on_current_release"))
                quota = seen_ctx.get("measurement_quota")
                self.assertIsInstance(quota, dict)
                self.assertEqual(quota["measured_attempts"], 0)
                self.assertEqual(quota["minimum_required"], submission.MINIMUM_ATTEMPTS)
                self.assertIsInstance(quota["quota_probe_required"], bool)

    def test_v13_continuation_lineage_and_residual_roundtrip(self):
        from trainer_harness.executor.hybrid_features import extract_dataset
        from trainer_harness.executor.hybrid_models import load_bundle, predict_batch, predict_one, race_candidates, save_bundle

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for ds, rows_fn in (("B", _make_dummy_b_rows), ("C", _make_dummy_c_rows)):
                prev = tmp_path / f"prev_{ds}"
                prev.mkdir()
                _write_dummy_mlp(prev / BASE_CHECKPOINT_FILENAME, ds)
                parent_sha = sha256(prev / BASE_CHECKPOINT_FILENAME)
                parent_bundle = load_bundle(ds, prev)
                parent_steps = int(parent_bundle.base_mlp.meta["steps"])

                tr_rows = rows_fn(120, seed=10 + (1 if ds == "C" else 0))
                va_rows = rows_fn(70, seed=20 + (1 if ds == "C" else 0))
                x_tr, y_tr, _, m_tr = extract_dataset(ds, tr_rows)
                x_va, y_va, _, m_va = extract_dataset(ds, va_rows)
                cands = race_candidates(ds, 1, parent_bundle, x_tr, y_tr, m_tr, x_va, y_va, m_va, seed=42)
                self.assertTrue(any(c["family"].startswith("residual") for c in cands))
                for cand in cands:
                    b = cand["model_obj"]
                    self.assertGreater(int(b.base_mlp.meta["steps"]), parent_steps)
                    self.assertTrue(any(comp.family == "base_mlp" and comp.weight > 0 for comp in b.components))
                    d = tmp_path / f"out_{ds}_{cand['candidate_id']}"
                    save_bundle(b, d)
                    self.assertNotEqual(sha256(d / BASE_CHECKPOINT_FILENAME), parent_sha)

                res_cand = next(c for c in cands if c["family"] == "residual_hgb")
                res_dir = tmp_path / f"res_{ds}"
                save_bundle(res_cand["model_obj"], res_dir)
                reloaded = load_bundle(ds, res_dir)
                batch_preds = predict_batch(reloaded, x_va)
                np.testing.assert_allclose(batch_preds, res_cand["val_preds"], atol=1e-12)
                for idx in range(min(10, len(va_rows))):
                    one = predict_one(reloaded, va_rows[idx]["inputs"])["outputs"]["value"]
                    np.testing.assert_allclose(one, float(batch_preds[idx]), atol=1e-12)

    def test_v14_resolves_frozen_baseline_with_missing_state_and_artifacts(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            work = tmp_path / "workspace"
            work.mkdir()
            # Official baseline in BASELINE_ROOT / pack_name / checkpoint.npz
            packs = tmp_path / "official"
            b_pack = packs / "cpu-b-rul-20261110-v1"
            b_pack.mkdir(parents=True)
            official_ckpt = b_pack / BASE_CHECKPOINT_FILENAME
            _write_dummy_mlp(official_ckpt, "B")
            official_sha = sha256(official_ckpt)

            # Create a DIFFERENT stepped parent bundle (round 2) with no state and empty rnd.artifacts
            prev2 = tmp_path / "prev2"
            prev2.mkdir()
            _write_dummy_mlp(prev2 / BASE_CHECKPOINT_FILENAME, "B")
            stepped = submission.load_bundle("B", prev2)
            stepped.base_mlp.meta["steps"] += 10
            stepped.base_mlp.params["b2"] = stepped.base_mlp.params["b2"] + 50.0
            stepped_dir = tmp_path / "stepped_dir"
            stepped_paths = submission.save_bundle(
                submission.HybridBundle(
                    dataset_key="B",
                    task="regression",
                    family="base_mlp",
                    round_index=1,
                    base_mlp=stepped.base_mlp,
                    components=[submission.HybridComponent(name="base_mlp", family="base_mlp", weight=1.0)],
                ),
                stepped_dir,
            )
            stepped_sha = sha256(stepped_dir / BASE_CHECKPOINT_FILENAME)
            self.assertNotEqual(stepped_sha, official_sha)

            tr_rows = _make_dummy_b_rows(120, seed=41)
            va_rows = _make_dummy_b_rows(70, seed=42)
            with (
                patch.object(submission, "WORKSPACE", work),
                patch.object(submission, "BASELINE_ROOT", packs),
                patch.dict(submission.BASELINES, {"B": official_sha}),
            ):
                rnd = _make_round("B", stepped_dir, tr_rows, va_rows, round_index=2, checkpoint_paths=stepped_paths)
                parent_bundle = submission.load_bundle("B", stepped_dir, baseline_dir=packs)
                floor = submission._resolve_baseline_floor_bundle(
                    rnd, work, parent_bundle, {"is_plain_base_mlp": True, "sha256": stepped_sha}, {}
                )
                self.assertEqual(hashlib.sha256(floor.base_mlp_bytes).hexdigest(), official_sha)

    def test_v14_reopen_race_on_new_entity_and_tail_regression(self):
        attempts = [{"round": 1}, {"round": 2}, {"round": 3}]
        last_race = {
            "result_bundle_sha256": "b1",
            "train_sha256": "t1",
            "validation_sha256": "v1",
            "train_rows": 55_000,
            "validation_rows": 10_000,
            "released_entity_signatures": ["FD001/1", "FD001/2"],
            "parent_nasa": 100_000.0,
            "parent_low_rul_p95": 30.0,
            "parent_group_rmse_max": 90.0,
        }
        identity = {"is_plain_base_mlp": False, "bundle_sha256": "b1"}
        training = {"rows": 57_000, "sha256": "t2", "released_entity_signatures": ["FD001/1", "FD001/2"]}
        selection = {"rows": 10_200, "sha256": "v2"}
        parent_eval = {"metrics": {"nasa_mean": 102_000.0, "low_rul_positive_error_p95": 31.0, "group_rmse_max": 92.0}}

        skip, new_ent, tail_reg = submission._should_skip_race(
            attempts, 4, last_race, identity, training, selection, parent_eval
        )
        self.assertTrue(skip)
        self.assertFalse(new_ent)
        self.assertFalse(tail_reg)

        # New entity signature reopens racing even with <15% row growth.
        training_new_ent = {**training, "released_entity_signatures": ["FD001/1", "FD001/2", "FD003/73"]}
        skip_ent, new_ent_flag, _ = submission._should_skip_race(
            attempts, 4, last_race, identity, training_new_ent, selection, parent_eval
        )
        self.assertFalse(skip_ent)
        self.assertTrue(new_ent_flag)

        # Parent tail regression (>5% NASA increase) also reopens racing.
        regressed_eval = {"metrics": {"nasa_mean": 106_000.0, "low_rul_positive_error_p95": 31.0, "group_rmse_max": 92.0}}
        skip_tail, _, tail_flag = submission._should_skip_race(
            attempts, 4, last_race, identity, training, selection, regressed_eval
        )
        self.assertFalse(skip_tail)
        self.assertTrue(tail_flag)

    def test_v15_should_skip_race_drift_and_periodic_refresh_reopening(self):
        attempts = [{"round": 1}, {"round": 2}, {"round": 3}]
        last_race = {
            "round_index": 3,
            "result_bundle_sha256": "b1",
            "train_sha256": "t1",
            "validation_sha256": "v1",
            "train_rows": 55_000,
            "validation_rows": 10_000,
            "released_entity_signatures": ["FD001/1", "FD001/2"],
            "parent_nasa": 100_000.0,
            "parent_low_rul_p95": 30.0,
            "parent_group_rmse_max": 90.0,
        }
        identity = {"is_plain_base_mlp": False, "bundle_sha256": "b1"}
        training = {"rows": 57_000, "sha256": "t2", "released_entity_signatures": ["FD001/1", "FD001/2"]}
        selection = {"rows": 10_200, "sha256": "v2"}
        parent_eval = {"metrics": {"nasa_mean": 102_000.0, "low_rul_positive_error_p95": 31.0, "group_rmse_max": 92.0}}

        # Within 2 rounds of last race and unlabeled drift < 0.25 -> skip.
        skip_low, new_ent, tail_reg = submission._should_skip_race(
            attempts, 4, last_race, identity, training, selection, parent_eval,
            drift={"mean_abs_z_shift": 0.12},
        )
        self.assertTrue(skip_low)
        self.assertFalse(new_ent)
        self.assertFalse(tail_reg)

        # Unlabeled drift >= 0.25 reopens racing even within 1 round.
        skip_drift, _, _ = submission._should_skip_race(
            attempts, 4, last_race, identity, training, selection, parent_eval,
            drift={"mean_abs_z_shift": 0.25},
        )
        self.assertFalse(skip_drift)

        # Periodic refresh (>= 2 rounds since last_race["round_index"]) reopens even with low drift.
        skip_periodic, _, _ = submission._should_skip_race(
            attempts, 5, last_race, identity, training, selection, parent_eval,
            drift={"mean_abs_z_shift": 0.05},
        )
        self.assertFalse(skip_periodic)

        # Exact same parent and data still skips regardless of rounds_since_race or drift.
        same_training = {**training, "sha256": "t1"}
        same_selection = {**selection, "sha256": "v1"}
        skip_same, _, _ = submission._should_skip_race(
            attempts, 6, last_race, identity, same_training, same_selection, parent_eval,
            drift={"mean_abs_z_shift": 0.80},
        )
        self.assertTrue(skip_same)

    def test_round2_resilience_multifile_digest_corrupt_pickle_and_split_overlap(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            work = tmp_path / "workspace"
            work.mkdir()
            prev1 = tmp_path / "prev1"
            prev1.mkdir()
            _write_dummy_mlp(prev1 / BASE_CHECKPOINT_FILENAME, "B")
            base_sha = sha256(prev1 / BASE_CHECKPOINT_FILENAME)
            tr1 = _make_dummy_b_rows(120, seed=31)
            va1 = _make_dummy_b_rows(70, seed=32)
            tr2 = _make_dummy_b_rows(120, seed=33)
            va2 = _make_dummy_b_rows(70, seed=34)
            uploaded = tmp_path / "uploaded_r1"
            uploaded.mkdir()

            with (
                patch.object(submission, "WORKSPACE", work),
                patch.dict(submission.BASELINES, {"B": base_sha}),
            ):
                # Round 1 wrong digest still rejected strictly.
                rnd1_bad = _make_round("B", prev1, tr1, va1, round_index=1)
                rnd1_bad.parent.checkpoint_sha256 = "sha256:" + "0" * 64
                with self.assertRaisesRegex(ValueError, "does not match the start frame"):
                    submission.train(rnd1_bad)

                rnd1 = _make_round("B", prev1, tr1, va1, round_index=1, host_metric_value=5.0)
                orig_submit = rnd1.submit_candidate.side_effect

                def capture_submit(directory, **kwargs):
                    for rel in kwargs["checkpoint_paths"]:
                        (uploaded / rel).write_bytes((Path(directory) / rel).read_bytes())
                    return orig_submit(directory, **kwargs)

                rnd1.submit_candidate.side_effect = capture_submit
                submission.train(rnd1)
                ck_paths = rnd1.submit_candidate.call_args.kwargs["checkpoint_paths"]
                self.assertIn(HYBRID_MODEL_FILENAME, ck_paths)

                # Round 2 with composite/non-matching frame parent_checkpoint_sha256 + duplicate train ID + val overlap
                tr2_dirty = [dict(tr2[0]), dict(va2[0]), *tr2]
                rnd2 = _make_round(
                    "B",
                    uploaded,
                    tr2_dirty,
                    va2,
                    round_index=2,
                    checkpoint_paths=ck_paths,
                    mounted_state=rnd1.saved_states[0],
                    candidate_id="host-cand-2",
                    host_metric_value=4.5,
                )
                rnd2.parent.checkpoint_sha256 = "sha256:" + "f" * 64
                submission.train(rnd2)
                it2 = rnd2.finish.call_args.kwargs["configuration"]["iteration"]
                self.assertEqual(it2["training_rows"], len(tr2))
                self.assertEqual(it2["status"], "measured")

                # Round 2 with corrupt hybrid_model.pkl falls back to base checkpoint.npz cleanly.
                corrupt_dir = tmp_path / "corrupt_r1"
                corrupt_dir.mkdir()
                (corrupt_dir / BASE_CHECKPOINT_FILENAME).write_bytes((uploaded / BASE_CHECKPOINT_FILENAME).read_bytes())
                (corrupt_dir / HYBRID_MODEL_FILENAME).write_bytes(b"not-a-valid-pickle")
                rnd2_corrupt = _make_round(
                    "B",
                    corrupt_dir,
                    tr2,
                    va2,
                    round_index=2,
                    checkpoint_paths=ck_paths,
                    mounted_state=rnd1.saved_states[0],
                    candidate_id="host-cand-2b",
                    host_metric_value=4.4,
                )
                submission.train(rnd2_corrupt)
                rnd2_corrupt.finish.assert_called_once()

                # Complete train/val ID overlap filters all train rows -> clean empty_training skip.
                rnd2_all_overlap = _make_round(
                    "B",
                    uploaded,
                    list(va2),
                    va2,
                    round_index=2,
                    checkpoint_paths=ck_paths,
                    mounted_state=rnd1.saved_states[0],
                )
                submission.train(rnd2_all_overlap)
                self.assertEqual(
                    rnd2_all_overlap.finish.call_args.kwargs["configuration"]["iteration"]["status"],
                    "empty_training",
                )

    def test_v16_race_window_preserves_post_race_reserve_and_skips_double_parent_blend(self):
        # Even at remaining=25s on a 48s round, budget respects full 22s post-race reserve (no 5s leak).
        budget, _, reserve = submission._compute_race_window(48.0, 25.0, is_refresh_round=False)
        self.assertAlmostEqual(reserve, 22.0)
        self.assertAlmostEqual(budget, 3.0)
        budget_tight, _, _ = submission._compute_race_window(48.0, 20.0, is_refresh_round=False)
        self.assertEqual(budget_tight, 0.0)
        budget_refresh, _, _ = submission._compute_race_window(120.0, 90.0, is_refresh_round=True)
        self.assertAlmostEqual(budget_refresh, submission.RACE_BUDGET_REFRESH_CAP)

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            prev = tmp_path / "prev"
            prev.mkdir()
            _write_dummy_mlp(prev / BASE_CHECKPOINT_FILENAME, "C")
            from trainer_harness.executor.hybrid_models import load_bundle, predict_batch
            from trainer_harness.executor.hybrid_features import extract_dataset
            from trainer_harness.evaluation.v12_gate import compute_validation_metrics

            parent_b = load_bundle("C", prev)
            va_rows = _make_dummy_c_rows(64, seed=11, n_regimes=3)
            x_va, y_va, _, _ = extract_dataset("C", va_rows)
            p_preds = predict_batch(parent_b, x_va)
            p_ev = compute_validation_metrics("C", p_preds, y_va)
            raw_only_anchor = [{
                "candidate_id": "c_blend_parent_30",
                "family": "ensemble",
                "params": {"base": "c_hgb_log1p", "alpha": 0.3, "anchor": "parent"},
                "val_preds": p_preds,
                "train_wall_s": 0.001,
                "model_obj": parent_b,
            }]
            ev_list = submission._evaluate_and_refine_candidates(
                "C", parent_b, p_preds, p_ev, p_ev, raw_only_anchor, x_va, y_va, entity_count=None
            )
            self.assertEqual([e["candidate_id"] for e in ev_list], ["c_blend_parent_30"])

    def test_v16_stage2_complementary_blend_and_last_race_sync(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            prev = tmp_path / "prev"
            prev.mkdir()
            _write_dummy_mlp(prev / BASE_CHECKPOINT_FILENAME, "B")
            from trainer_harness.executor.hybrid_models import load_bundle, predict_batch
            from trainer_harness.executor.hybrid_features import extract_dataset
            from trainer_harness.evaluation.v12_gate import compute_validation_metrics

            parent_b = load_bundle("B", prev)
            va_rows = _make_dummy_b_rows(70, seed=71)
            x_va, y_va, _, _ = extract_dataset("B", va_rows)
            p_base_preds = predict_batch(parent_b, x_va)
            # Parent has slight upward bias (+5), candidate has strong downward offset (-18) so cand > parent alone
            # while alpha=0.25 blend cancels +5 bias and beats parent RMSE!
            import copy
            biased_parent = copy.deepcopy(parent_b)
            biased_parent.base_mlp.params["b2"] = biased_parent.base_mlp.params["b2"] + (
                (np.mean(y_va) + 5.0 - float(np.mean(p_base_preds))) / float(biased_parent.base_mlp.meta["target_scale"])
            )
            p_preds = predict_batch(biased_parent, x_va)
            biased_parent.base_mlp_bytes = b"biased-parent"
            neg_cand = copy.deepcopy(parent_b)
            neg_cand.base_mlp.params["b2"] = neg_cand.base_mlp.params["b2"] + (
                (np.mean(y_va) - 18.0 - float(np.mean(p_base_preds))) / float(neg_cand.base_mlp.meta["target_scale"])
            )
            neg_cand.base_mlp_bytes = b"neg-cand"
            comp_preds = predict_batch(neg_cand, x_va)
            p_ev = compute_validation_metrics("B", p_preds, y_va)
            c_ev = compute_validation_metrics("B", comp_preds, y_va)
            self.assertGreater(c_ev["metrics"]["rmse"], p_ev["metrics"]["rmse"])

            raw_cands = [{
                "candidate_id": "b_complementary_raw",
                "family": "base_mlp",
                "params": {},
                "val_preds": comp_preds,
                "train_wall_s": 0.1,
                "model_obj": neg_cand,
            }]
            ev_list = submission._evaluate_and_refine_candidates(
                "B", biased_parent, p_preds, p_ev, p_ev, raw_cands, x_va, y_va, entity_count=None
            )
            adopted_ids = [e["candidate_id"] for e in ev_list if e["gate"]["decision"] == "adopt_candidate"]
            self.assertTrue(any(cid.startswith("b_complementary_raw_p") for cid in adopted_ids))

            # Verify last_race tail metrics update on adoption (Round 1 -> saved_states[0]["last_race"]).
            work = tmp_path / "work"
            work.mkdir()
            tr_rows = _make_dummy_b_rows(120, seed=72)
            base_sha = sha256(prev / BASE_CHECKPOINT_FILENAME)
            with (
                patch.object(submission, "WORKSPACE", work),
                patch.dict(submission.BASELINES, {"B": base_sha}),
            ):
                rnd1 = _make_round("B", prev, tr_rows, va_rows, round_index=1, host_metric_value=1.0)
                submission.train(rnd1)
                lr = rnd1.saved_states[0]["last_race"]
                cand_rmse = rnd1.finish.call_args.kwargs["configuration"]["iteration"]["candidate"]["candidate_metrics"]["rmse"]
                cand_grp_max = rnd1.finish.call_args.kwargs["configuration"]["iteration"]["candidate"]["candidate_metrics"].get("group_rmse_max")
                self.assertEqual(lr.get("parent_group_rmse_max"), cand_grp_max)
                self.assertLess(cand_rmse, 999.0)


if __name__ == "__main__":
    unittest.main()
