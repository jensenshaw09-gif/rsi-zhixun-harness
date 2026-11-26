"""V12 round-level state persistence, budget, and contract tests."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import contest_submission as submission
from test_v12_harness import UnknownOutcome, _make_round
from test_hybrid_models import _make_dummy_b_rows, _write_dummy_mlp
from trainer_harness.executor.checkpoint import sha256
from trainer_harness.executor.hybrid_models import BASE_CHECKPOINT_FILENAME


class ContinuationIterationTest(unittest.TestCase):
    def setUp(self):
        submission._prediction_bundle.cache_clear()

    def test_insufficient_validation_and_upload_unavailable_save_state_and_keep_parent(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            work = tmp_path / "workspace"
            work.mkdir()
            prev = tmp_path / "prev"
            prev.mkdir()
            _write_dummy_mlp(prev / BASE_CHECKPOINT_FILENAME, "B")
            base_sha = sha256(prev / BASE_CHECKPOINT_FILENAME)
            tr_rows = _make_dummy_b_rows(60, seed=1)
            va_rows_small = _make_dummy_b_rows(29, seed=2)
            va_rows_ok = _make_dummy_b_rows(64, seed=3)

            with (
                patch.object(submission, "WORKSPACE", work),
                patch.dict(submission.BASELINES, {"B": base_sha}),
            ):
                r_small = _make_round("B", prev, tr_rows, va_rows_small)
                submission.train(r_small)
                self.assertEqual(r_small.model.call_count, 1)
                r_small.submit_candidate.assert_not_called()
                self.assertEqual(r_small.finish.call_args.kwargs["configuration"]["iteration"]["status"], "insufficient_validation")

                r_no_up = _make_round("B", prev, tr_rows, va_rows_ok, can_upload=False)
                submission.train(r_no_up)
                self.assertEqual(r_no_up.model.call_count, 1)
                r_no_up.submit_candidate.assert_not_called()
                r_no_up.save_state.assert_not_called()
                self.assertEqual(r_no_up.finish.call_args.kwargs["configuration"]["iteration"]["status"], "upload_unavailable")

                r_low_wall = _make_round("B", prev, tr_rows, va_rows_ok, wall_seconds=10)
                submission.train(r_low_wall)
                self.assertEqual(r_low_wall.model.call_count, 1)
                r_low_wall.submit_candidate.assert_not_called()
                self.assertEqual(r_low_wall.finish.call_args.kwargs["configuration"]["iteration"]["status"], "budget_unavailable")

    def test_experiment_state_is_bound_to_the_round_run(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            work = tmp_path / "workspace"
            work.mkdir()
            prev = tmp_path / "prev"
            prev.mkdir()
            _write_dummy_mlp(prev / BASE_CHECKPOINT_FILENAME, "B")
            base_sha = sha256(prev / BASE_CHECKPOINT_FILENAME)
            tr_rows = _make_dummy_b_rows(60, seed=1)
            va_rows = _make_dummy_b_rows(64, seed=2)
            stale_exp = {"round": 1, "candidate_id": "stale-cand", "host_primary_metric": 999.0}
            bad_state = {
                "schema": 1,
                "dataset_key": "B",
                "run_id": "different-run",
                "baseline_artifact_id": "base-b-id",
                "experiments": [stale_exp],
            }
            wrong_task_state = {
                "schema": 1,
                "dataset_key": "A",
                "run_id": "run-B",
                "baseline_artifact_id": "base-a-id",
                "experiments": [stale_exp],
            }

            with (
                patch.object(submission, "WORKSPACE", work),
                patch.dict(submission.BASELINES, {"B": base_sha}),
            ):
                rnd = _make_round("B", prev, tr_rows, va_rows, round_index=2, mounted_state=bad_state)
                submission.train(rnd)
                rnd.model.assert_called_once()
                rnd.finish.assert_called_once()
                it = rnd.finish.call_args.kwargs["configuration"]["iteration"]
                self.assertEqual(it["state_source"], "recovered_reset")
                self.assertTrue(rnd.saved_states)
                saved = rnd.saved_states[-1]
                self.assertEqual(saved["run_id"], "run-B")
                self.assertEqual(saved["baseline_artifact_id"], "base-b-id")
                self.assertNotIn("stale-cand", [e.get("candidate_id") for e in saved["experiments"]])

                rnd_task = _make_round("B", prev, tr_rows, va_rows, round_index=2, mounted_state=wrong_task_state)
                submission.train(rnd_task)
                rnd_task.finish.assert_called_once()
                self.assertEqual(
                    rnd_task.finish.call_args.kwargs["configuration"]["iteration"]["state_source"],
                    "recovered_reset",
                )
                saved_task = rnd_task.saved_states[-1]
                self.assertEqual(saved_task["dataset_key"], "B")
                self.assertNotIn("baseline_artifact_id", saved_task)

    def test_unknown_state_workspace_outcome_propagates_without_retry_or_finish(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            work = tmp_path / "workspace"
            work.mkdir()
            prev = tmp_path / "prev"
            prev.mkdir()
            _write_dummy_mlp(prev / BASE_CHECKPOINT_FILENAME, "B")
            base_sha = sha256(prev / BASE_CHECKPOINT_FILENAME)
            tr_rows = _make_dummy_b_rows(60, seed=1)
            va_rows = _make_dummy_b_rows(64, seed=2)

            with (
                patch.object(submission, "WORKSPACE", work),
                patch.dict(submission.BASELINES, {"B": base_sha}),
            ):
                rnd = _make_round("B", prev, tr_rows, va_rows)
                rnd.state_workspace.side_effect = UnknownOutcome("prior state unavailable")
                with self.assertRaises(UnknownOutcome):
                    submission.train(rnd)
                rnd.model.assert_not_called()
                rnd.finish.assert_not_called()


if __name__ == "__main__":
    unittest.main()
