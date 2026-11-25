"""Focused regressions for the bounded regression diagnostic probe."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import contest_submission as submission


PARENT_SHA256 = "a" * 64
CANDIDATE_SHA256 = "d" * 64
PARENT_ID = "official-parent"
CANDIDATE_ID = "measured-candidate"


class UnknownOutcome(RuntimeError):
    code = "RPC_OUTCOME_UNKNOWN"


def _round(*, round_index=1, validation_rows=30, wall_seconds=120, extra_epochs=1):
    history = [{"id": "prior-round"}] if round_index > 1 else []
    call_ids = []
    action = {"kind": "train", "extra_epochs": extra_epochs, "learning_rate_multiplier": 0.3,
              "batch_size": 128, "hypothesis": "compare continuation",
              "expected_evidence": "public regression metrics"}

    def choose(*args, **kwargs):
        call_ids.append("probe-proposal")
        return SimpleNamespace(text=json.dumps(action))

    def rows(prefix, count):
        return [{"id": f"{prefix}-{index}", "inputs": {"fixture": index}, "answer": 1}
                for index in range(count)]

    return SimpleNamespace(
        dataset_key="B", task={"task": "regression", "metric": "rmse", "metric_direction": "lower"},
        round_index=round_index, wall_seconds=wall_seconds, max_output_tokens=1024,
        parent=SimpleNamespace(artifact_id=PARENT_ID), history=lambda: history,
        history_ids=[item["id"] for item in history], call_ids=call_ids, model=Mock(side_effect=choose),
        data=SimpleNamespace(training_rows=lambda: rows("train", 8),
                             validation_rows=lambda: rows("validation", validation_rows)),
        submit_candidate=Mock(return_value={"artifact_id": CANDIDATE_ID, "summary": {"metrics": {"rmse": 605}}}),
        finish=Mock(),
    )


def _public_evidence(dataset, checkpoint, selection):
    is_child = checkpoint.name == "checkpoint.npz"
    return {
        "task_id": dataset, "status": "ok", "label_status": "available",
        "units": "minutes", "rows": selection["rows"], "entity_count": selection["entity_count"],
        "checkpoint_sha256": CANDIDATE_SHA256 if is_child else PARENT_SHA256,
        "prediction_sha256": ("c" if is_child else "b") * 64,
        "selection_sha256": selection["sha256"],
        "metrics": {"rmse": 610 if is_child else 600, "mae": 301 if is_child else 300},
    }


class DiagnosticProbeTest(unittest.TestCase):
    def setUp(self):
        workspace = Path(self.enterContext(TemporaryDirectory()))
        parent = workspace / "parent.npz"
        identity = {"sha256": PARENT_SHA256, "epochs": 5, "steps": 120}
        artifact = {"status": "completed", "checkpoint_path": str(workspace / "candidate" / "checkpoint.npz"),
                    "parent_checkpoint_sha256": PARENT_SHA256, "checkpoint_sha256": CANDIDATE_SHA256,
                    "initial_epochs": 5, "initial_steps": 120, "final_epochs": 6, "final_steps": 121}
        self.enterContext(patch.object(submission, "WORKSPACE", workspace))
        self.enterContext(patch.object(submission, "_parent", return_value=(parent, identity)))
        self.evaluate = self.enterContext(patch.object(submission, "_public_evidence", side_effect=_public_evidence))
        self.execute = self.enterContext(patch.object(submission, "execute_under_host_limits", return_value=artifact))

    def test_fewer_than_30_validation_rows_skip_probe(self):
        request = _round(validation_rows=29)
        submission.train(request)
        self.assertEqual(self._assert_parent(request, "insufficient_validation")["validation_rows"], 29)
        self._assert_no_measurement(request)
        self.execute.assert_not_called()

    def test_insufficient_wall_budget_keeps_parent_without_training(self):
        request = _round(wall_seconds=1)
        submission.train(request)
        self._assert_parent(request, "budget_unavailable")
        self._assert_no_measurement(request)
        self.execute.assert_not_called()

    def test_training_failure_keeps_parent_without_upload(self):
        self.execute.return_value = {"status": "failed", "error": "fixture failure"}
        request = _round()
        submission.train(request)
        self._assert_parent(request, "training_failed")
        self._assert_no_measurement(request)
        self.execute.assert_called_once()

    def test_budget_exhausted_after_local_evaluation_does_not_upload(self):
        request = _round()
        with patch.object(submission.time, "monotonic", return_value=100) as clock:
            def evaluate(dataset, checkpoint, selection):
                if checkpoint.name == "checkpoint.npz":
                    clock.return_value = 212
                return _public_evidence(dataset, checkpoint, selection)

            self.evaluate.side_effect = evaluate
            submission.train(request)

        self._assert_parent(request, "budget_unavailable")
        self.execute.assert_called_once()
        self.assertEqual(self.evaluate.call_count, 2)
        request.submit_candidate.assert_not_called()

    def test_action_outside_fixed_probe_settings_does_not_train(self):
        request = _round(extra_epochs=3)
        submission.train(request)
        self._assert_parent(request, "invalid_model_action")
        self._assert_no_measurement(request)
        self.execute.assert_not_called()

    def test_missing_or_invalid_host_rmse_keeps_parent(self):
        for metrics in ({}, {"rmse": "605"}, {"rmse": float("nan")}, {"rmse": -1}):
            with self.subTest(metrics=metrics):
                request = _round()
                request.submit_candidate.return_value = {"artifact_id": CANDIDATE_ID, "summary": {"metrics": metrics}}
                submission.train(request)
                request.submit_candidate.assert_called_once()
                self._assert_parent(request, "host_metric_unavailable")

    def test_worse_candidate_is_measured_once_and_parent_is_kept(self):
        request = _round()
        submission.train(request)
        request.submit_candidate.assert_called_once()
        self.execute.assert_called_once()
        diagnostic = self._assert_parent(request, "measured")
        self.assertEqual(diagnostic["candidate_artifact_id"], CANDIDATE_ID)
        self.assertEqual(diagnostic["parent_checkpoint_sha256"], PARENT_SHA256)
        self.assertEqual(diagnostic["candidate_checkpoint_sha256"], CANDIDATE_SHA256)
        self.assertEqual((diagnostic["parent_steps"], diagnostic["candidate_steps"]), (120, 121))
        self.assertEqual(diagnostic["validation_missing_entity_rows"], 30)
        self.assertEqual(diagnostic["parent_public_metrics"]["rmse"], 600)
        self.assertEqual(diagnostic["candidate_public_metrics"]["rmse"], 610)
        self.assertEqual(diagnostic["platform_candidate_metrics"]["rmse"], 605)

        spec = self.execute.call_args.args[0]
        self.assertEqual((spec["extra_epochs"], spec["learning_rate_multiplier"], spec["batch_size"]), (1, 0.3, 128))
        self.assertLessEqual(spec["budget"]["wall_seconds"], 60)
        self.assertEqual(self.evaluate.call_count, 2)

    def test_second_round_without_groups_does_not_repeat_probe(self):
        request = _round(round_index=2)
        submission.train(request)
        self._assert_parent(request, "outside_probe_round")
        self._assert_no_measurement(request)
        self.execute.assert_not_called()

    def test_unknown_upload_outcome_propagates_without_retry_or_finish(self):
        request = _round()
        outcome = UnknownOutcome("candidate receipt unavailable")
        request.submit_candidate.side_effect = outcome
        with self.assertRaises(UnknownOutcome) as raised:
            submission.train(request)
        self.assertIs(raised.exception, outcome)
        self.execute.assert_called_once()
        request.model.assert_called_once()
        request.submit_candidate.assert_called_once()
        request.finish.assert_not_called()

    def _assert_no_measurement(self, request):
        self.evaluate.assert_not_called()
        request.submit_candidate.assert_not_called()

    def _assert_parent(self, request, status):
        request.model.assert_called_once()
        request.finish.assert_called_once()
        receipt = request.finish.call_args.kwargs
        self.assertEqual(receipt["selected_artifact_id"], PARENT_ID)
        self.assertEqual(receipt["model_call_ids"], ["probe-proposal"])
        self.assertEqual(receipt["history_ids"], request.history_ids)
        diagnostic = receipt["configuration"]["diagnostic"]
        self.assertEqual(diagnostic["status"], status)
        return diagnostic


if __name__ == "__main__":
    unittest.main()
