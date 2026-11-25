"""Regression checks for the candidate receipt and task-specific selection."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import contest_submission as submission


def regression_evidence(task, primary, secondary, checkpoint_digest):
    protection = "mae" if task == "B" else "positive_error_p95"
    metrics = {"rmse": primary, protection: secondary}
    if task == "C":
        metrics.update(nasa_mean=1.0, low_rul_rows=0, low_rul_positive_error_p95=None)
    return {
        "task_id": task, "status": "ok", "label_status": "available",
        "units": submission.REGRESSION_UNITS[task], "rows": 64, "entity_count": 2,
        "checkpoint_sha256": checkpoint_digest, "prediction_sha256": "b" * 64,
        "selection_sha256": "c" * 64, "metrics": metrics,
    }


class CandidateReceiptTest(unittest.TestCase):
    def test_regression_candidate_uses_host_rmse_and_keeps_on_insufficient_gain(self):
        for task, parent_rmse, local_rmse, host_values in (
            ("B", 600, 590, (597, 597.1, None)),
            ("C", 50, 49, (49.75, 49.751, None)),
        ):
            for index, value in enumerate(host_values):
                with self.subTest(task=task, host_rmse=value):
                    self._check_receipt(task, parent_rmse, local_rmse, value, adopts=index == 0)

    def _check_receipt(self, task, parent_rmse, local_rmse, host_rmse, *, adopts):
        request = Mock()
        request.dataset_key = task
        request.parent.artifact_id = "parent"
        request.call_ids = ["proposal-call"]
        request.history_ids = []
        metrics = {"macro_f1": 0.9} if host_rmse is None else {"rmse": host_rmse}
        request.submit_candidate.return_value = {"artifact_id": "child", "summary": {"metrics": metrics}}
        parent = regression_evidence(task, parent_rmse, 20, "a" * 64)
        candidate = regression_evidence(task, local_rmse, 20, "d" * 64)
        action = {"extra_epochs": 1, "learning_rate_multiplier": 1,
                  "batch_size": 128, "hypothesis": "fixture test"}
        artifact = {"status": "completed", "checkpoint_path": "candidate/checkpoint.npz"}

        with (patch.object(submission, "_train_candidate", return_value=artifact),
              patch.object(submission, "_public_evidence", side_effect=[parent, candidate]),
              patch.object(submission, "_model", return_value=SimpleNamespace(text='{"selection":"candidate"}')) as choose):
            submission._consider_candidate(request, Path("."), 0, Path("parent.npz"), {}, {}, {}, action)

        request.submit_candidate.assert_called_once()
        self.assertEqual(choose.call_count, 0 if host_rmse is None else 1)
        request.finish.assert_called_once()
        self.assertEqual(request.finish.call_args.kwargs["selected_artifact_id"], "child" if adopts else "parent")


if __name__ == "__main__":
    unittest.main()
