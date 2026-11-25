"""Round-level checks for persisted, bounded continuation iterations."""

import json
import os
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
RUN_ID = "fixture-run"
STATE_FILE = "contest-iterations.json"


class UnknownOutcome(RuntimeError):
    code = "RPC_OUTCOME_UNKNOWN"


def _round(*, round_index=1, training_rows=8, validation_rows=64, wall_seconds=120, recipe=(1, 0.3, 128),
           citation=None, mounted_state=None, candidate_id=CANDIDATE_ID, keep=False, adoption="keep",
           include_run_id=True, can_upload=True, state_path=None, state_sha256="", history_records=None):
    history = (history_records if history_records is not None
               else [{"id": "prior-round"}] if round_index > 1 else [])
    call_ids = []
    saved = []
    epochs, lr, batch_size = recipe
    action = {"kind": "train", "extra_epochs": epochs, "learning_rate_multiplier": lr,
              "batch_size": batch_size, "hypothesis": "compare continuation",
              "expected_evidence": f"compare to {citation}" if citation else "public regression metrics"}
    if keep:
        action = {"kind": "keep", "stop_reason": "no further experiment needed"}

    def choose(*args, **kwargs):
        if not call_ids:
            call_ids.append("probe-proposal")
            return SimpleNamespace(text=json.dumps(action))
        call_ids.append("adoption-decision")
        return SimpleNamespace(text=json.dumps({"selection": adoption}))

    def rows(prefix, count):
        return [{"id": f"{prefix}-{index}", "inputs": {"fixture": index}, "answer": 1}
                for index in range(count)]

    def state_workspace(path):
        path.mkdir()
        if mounted_state is not None:
            (path / STATE_FILE).write_text(json.dumps(mounted_state), encoding="utf-8")
        return path

    def save_state(path):
        saved.append(json.loads((path / STATE_FILE).read_text(encoding="utf-8")))

    return SimpleNamespace(
        dataset_key="B", task={"task": "regression", "metric": "rmse", "metric_direction": "lower"},
        round_index=round_index, frame={"run_id": RUN_ID} if include_run_id else {},
        wall_seconds=wall_seconds, max_output_tokens=1024,
        limits={"artifact_upload_protocol": "chunked-v1"} if can_upload else {},
        state_path=state_path if state_path is not None else str(Path.cwd()) if mounted_state is not None else None,
        state_sha256=state_sha256,
        parent=SimpleNamespace(artifact_id=PARENT_ID), history=lambda: history,
        history_ids=[item["id"] for item in history], call_ids=call_ids, model=Mock(side_effect=choose),
        data=SimpleNamespace(training_rows=lambda: rows("train", training_rows),
                             validation_rows=lambda: rows("validation", validation_rows)),
        submit_candidate=Mock(return_value={"artifact_id": candidate_id, "summary": {"metrics": {"rmse": 605}}}),
        state_workspace=Mock(side_effect=state_workspace), save_state=Mock(side_effect=save_state),
        saved_states=saved, finish=Mock(),
    )


def _public_evidence(dataset, checkpoint, selection, *, improved=False):
    is_child = checkpoint.name == "checkpoint.npz"
    if is_child:
        metrics = {"rmse": 590, "mae": 299} if improved else {"rmse": 610, "mae": 301}
    else:
        metrics = {"rmse": 600, "mae": 300}
    rows = selection["rows"]
    return {
        "task_id": dataset, "status": "ok", "label_status": "available",
        "units": "minutes", "rows": rows, "entity_count": selection["entity_count"],
        "checkpoint_sha256": CANDIDATE_SHA256 if is_child else PARENT_SHA256,
        "prediction_sha256": ("c" if is_child else "b") * 64,
        "selection_sha256": selection["sha256"],
        "metrics": metrics,
        "panels": [{"rows": (rows + 1) // 2, "metrics": dict(metrics)},
                   {"rows": rows // 2, "metrics": dict(metrics)}],
    }


class ContinuationIterationTest(unittest.TestCase):
    def setUp(self):
        # These recorded model replies predate the recipe ID interface.
        self.enterContext(patch.dict(os.environ, {"HARN_V9_PLANNER": "0"}))
        workspace = Path(self.enterContext(TemporaryDirectory()))
        self.workspace = workspace
        parent = workspace / "parent.npz"
        identity = {"sha256": PARENT_SHA256, "epochs": 5, "steps": 120}
        artifact = {"status": "completed", "checkpoint_path": str(workspace / "candidate" / "checkpoint.npz"),
                    "parent_checkpoint_sha256": PARENT_SHA256, "checkpoint_sha256": CANDIDATE_SHA256,
                    "initial_epochs": 5, "initial_steps": 120, "final_epochs": 6, "final_steps": 121}
        self.enterContext(patch.object(submission, "WORKSPACE", workspace))
        self.enterContext(patch.object(submission, "_parent", return_value=(parent, identity)))
        self.evaluate = self.enterContext(patch.object(submission, "_public_evidence", side_effect=_public_evidence))
        self.execute = self.enterContext(patch.object(submission, "execute_under_host_limits", return_value=artifact))

    def test_fewer_than_30_validation_rows_saves_empty_initial_state(self):
        request = _round(validation_rows=29)
        submission.train(request)
        self.assertEqual(self._assert_parent(request, "insufficient_validation")["validation_rows"], 29)
        self._assert_empty_initial_state(request)
        self._assert_no_measurement(request)
        self.execute.assert_not_called()

    def test_optional_run_id_can_be_missing_when_measurement_is_saved(self):
        request = _round(include_run_id=False, wall_seconds=None)
        submission.train(request)
        report = self._assert_parent(request, "measured", completed=1)
        self.assertEqual(report["state_source"], "initial")
        self.assertTrue(report["state_saved"])
        self.assertIsNone(request.saved_states[0]["run_id"])
        self.execute.assert_called_once()
        request.submit_candidate.assert_called_once()

    def test_chunked_upload_marker_is_optional_for_a_safe_completed_round(self):
        request = _round(include_run_id=False, can_upload=False, wall_seconds=None)
        submission.train(request)
        report = self._assert_parent(request, "upload_unavailable")
        self.assertFalse(report["state_saved"])
        self._assert_no_measurement(request)
        self.execute.assert_not_called()
        request.save_state.assert_not_called()

    def test_missing_followup_state_continues_with_verified_parent_and_no_invented_attempts(self):
        request = _round(round_index=2)
        submission.train(request)
        report = self._assert_parent(request, "measured", completed=1)
        self.assertEqual(report["state_source"], "missing")
        self.assertIsNone(report["previous_candidate_id"])
        spec, _ = self.execute.call_args.args
        self.assertFalse(spec["from_baseline"])
        self.assertEqual(spec["parent_checkpoint_sha256"], PARENT_SHA256)

    def test_v9_recipes_keep_missing_context_paths_compatible(self):
        self.enterContext(patch.dict(os.environ, {"HARN_V9_PLANNER": "1"}))

        def configure(request, invalid=False):
            def choose(messages, **options):
                context = json.loads(messages[-1]["content"])
                plan = context["iteration_plan"]
                request.call_ids.append("probe-proposal")
                choice = "unknown" if invalid else plan.get("preferred_recipe_id", "keep")
                return SimpleNamespace(text=json.dumps({
                    "recipe_id": choice, "evidence_refs": plan["evidence_refs"],
                    "hypothesis": "Probe the public release.", "expected_evidence": "Compare public RMSE.",
                }))
            request.model.side_effect = choose
            return request

        first = configure(_round(include_run_id=False, wall_seconds=None))
        submission.train(first)
        result = self._assert_parent(first, "measured", completed=1)
        self.assertTrue(result["state_saved"])
        self.assertIsNone(first.saved_states[0]["run_id"])

        next_release = configure(_round(round_index=2, training_rows=9,
                                        mounted_state=first.saved_states[0], candidate_id="candidate-two"))
        submission.train(next_release)
        self._assert_parent(next_release, "measured", completed=2)
        plan = json.loads(next_release.model.call_args.args[0][1]["content"])["iteration_plan"]
        self.assertEqual(plan["preferred_recipe_id"], "baseline-e1-lr0.1-b128")
        self.assertEqual(plan["evidence_refs"], ["current_release", CANDIDATE_ID])

        missing = configure(_round(round_index=2))
        submission.train(missing)
        self.assertEqual(self._assert_parent(missing, "measured", completed=1)["state_source"], "missing")
        self.assertFalse(self.execute.call_args.args[0]["from_baseline"])

        for request, reason in (
            (configure(_round(can_upload=False)), "upload_unavailable"),
            (configure(_round(wall_seconds=1)), "budget_unavailable"),
            (configure(_round(), invalid=True), "invalid_model_action"),
        ):
            submission.train(request)
            self._assert_parent(request, reason)
            request.submit_candidate.assert_not_called()

    def test_small_state_budget_does_not_discard_a_measured_candidate_or_round(self):
        request = _round()
        request.limits["state_upload_bytes_per_round"] = 1
        submission.train(request)
        report = self._assert_parent(request, "measured", completed=1)
        self.assertFalse(report["state_saved"])
        request.submit_candidate.assert_called_once()
        request.save_state.assert_not_called()

    def test_unmounted_followup_state_recovers_only_verified_history(self):
        first = _round()
        submission.train(first)
        valid = dict(first.finish.call_args.kwargs, id="prior-measurement")
        claimed = first.saved_states[0]["experiments"][0]
        false_measurement = {
            "id": "unverified-measurement", "selected_artifact_id": PARENT_ID,
            "configuration": {"iteration": {"status": "measured", "candidate": {
                **claimed, "round": 2, "candidate_id": "unverified", "parent_sha256": "not-a-digest",
            }}},
        }
        request = _round(round_index=3, training_rows=9, citation=CANDIDATE_ID,
                         candidate_id="new-candidate", history_records=[valid, false_measurement],
                         state_path=str(self.workspace / "absent-state-mount"),
                         state_sha256="sha256:" + "a" * 64)
        submission.train(request)
        report = self._assert_parent(request, "measured", completed=2)
        self.assertEqual(report["state_source"], "history")
        self.assertEqual(report["previous_candidate_id"], CANDIDATE_ID)
        self.assertEqual(report["candidate"]["candidate_id"], "new-candidate")
        self.assertFalse(report["state_saved"])
        request.save_state.assert_not_called()

    def test_insufficient_wall_budget_keeps_parent_without_training(self):
        request = _round(wall_seconds=1)
        submission.train(request)
        self._assert_parent(request, "budget_unavailable")
        self._assert_empty_initial_state(request)
        self._assert_no_measurement(request)
        self.execute.assert_not_called()

    def test_training_failure_keeps_parent_without_upload(self):
        self.execute.return_value = {"status": "failed", "error": "fixture failure"}
        request = _round()
        submission.train(request)
        self._assert_parent(request, "training_failed")
        self._assert_empty_initial_state(request)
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
        self._assert_empty_initial_state(request)
        self.execute.assert_called_once()
        self.assertEqual(self.evaluate.call_count, 2)
        request.submit_candidate.assert_not_called()

    def test_action_outside_fixed_recipe_does_not_train(self):
        request = _round(recipe=(3, 0.3, 128))
        submission.train(request)
        self._assert_parent(request, "invalid_model_action")
        self._assert_empty_initial_state(request)
        self._assert_no_measurement(request)
        self.execute.assert_not_called()

    def test_missing_or_invalid_host_rmse_does_not_count_uploaded_candidate(self):
        for metrics in ({}, {"rmse": "605"}, {"rmse": float("nan")}, {"rmse": -1}):
            with self.subTest(metrics=metrics):
                request = _round()
                request.submit_candidate.return_value = {"artifact_id": CANDIDATE_ID, "summary": {"metrics": metrics}}
                submission.train(request)
                request.submit_candidate.assert_called_once()
                self._assert_parent(request, "host_metric_unavailable")
                self._assert_empty_initial_state(request)

    def test_worse_candidate_is_measured_once_and_parent_is_kept(self):
        request = _round()
        submission.train(request)
        request.submit_candidate.assert_called_once()
        self.execute.assert_called_once()
        report = self._assert_parent(request, "measured", completed=1)
        candidate = report["candidate"]
        self.assertEqual(candidate["candidate_id"], CANDIDATE_ID)
        self.assertEqual(candidate["parent_sha256"], PARENT_SHA256)
        self.assertEqual(candidate["candidate_sha256"], CANDIDATE_SHA256)
        self.assertEqual((candidate["parent_steps"], candidate["candidate_steps"]), (120, 121))
        self.assertEqual(report["validation_missing_entity_rows"], 64)
        self.assertEqual(candidate["parent_metrics"]["rmse"], 600)
        self.assertEqual(candidate["candidate_metrics"]["rmse"], 610)
        self.assertEqual(candidate["host_primary_metric"], 605)
        self.assertEqual(request.saved_states[0]["experiments"], [candidate])
        request.save_state.assert_called_once()

        spec = self.execute.call_args.args[0]
        self.assertEqual((spec["extra_epochs"], spec["learning_rate_multiplier"], spec["batch_size"]), (1, 0.3, 128))
        self.assertEqual(spec["budget"]["wall_seconds"], 60)
        self.assertEqual(self.evaluate.call_count, 2)

    def test_candidate_without_complete_panels_cannot_be_adopted(self):
        def incomplete(dataset, checkpoint, selection):
            evidence = _public_evidence(dataset, checkpoint, selection, improved=True)
            if checkpoint.name == "checkpoint.npz":
                evidence.pop("panels")
            return evidence

        self.evaluate.side_effect = incomplete
        request = _round(adoption="candidate")
        request.submit_candidate.return_value["summary"]["metrics"]["rmse"] = 590
        submission.train(request)
        report = self._assert_parent(request, "measured", completed=1)
        self.assertEqual(report["gate_reason"], "invalid_public_panels")
        self.assertEqual(request.saved_states[0]["experiments"][0]["selected_artifact_id"], PARENT_ID)

    def test_32_public_rows_can_count_a_measurement_but_cannot_adopt(self):
        self.evaluate.side_effect = lambda *args: _public_evidence(*args, improved=True)
        request = _round(validation_rows=32, adoption="candidate")
        request.submit_candidate.return_value["summary"]["metrics"]["rmse"] = 590
        submission.train(request)

        self.execute.assert_called_once()
        request.submit_candidate.assert_called_once()
        report = self._assert_parent(request, "measured", completed=1)
        self.assertEqual(report["gate_reason"], "insufficient_public_rows")
        self.assertEqual(request.saved_states[0]["experiments"][0]["selected_artifact_id"], PARENT_ID)

    def test_candidate_with_valid_public_panels_can_be_adopted_and_recorded(self):
        self.evaluate.side_effect = lambda *args: _public_evidence(*args, improved=True)
        request = _round(adoption="candidate")
        request.submit_candidate.return_value["summary"]["metrics"]["rmse"] = 590
        submission.train(request)

        request.state_workspace.assert_called_once()
        request.submit_candidate.assert_called_once()
        request.save_state.assert_called_once()
        request.finish.assert_called_once()
        receipt = request.finish.call_args.kwargs
        self.assertEqual(receipt["selected_artifact_id"], CANDIDATE_ID)
        self.assertEqual(receipt["model_call_ids"], ["probe-proposal", "adoption-decision"])
        self.assertEqual(receipt["history_ids"], request.history_ids)
        report = receipt["configuration"]["iteration"]
        self.assertEqual((report["status"], report["completed_attempts"], report["gate_mode"]),
                         ("measured", 1, "public_rows"))
        record = request.saved_states[0]["experiments"][0]
        self.assertEqual(record["selected_artifact_id"], CANDIDATE_ID)
        panels = record["paired_panels"]
        for name, rmse in (("parent", 600), ("candidate", 590)):
            self.assertEqual([panel["rows"] for panel in panels[name]], [32, 32])
            self.assertEqual([panel["metrics"]["rmse"] for panel in panels[name]], [rmse, rmse])
        context = json.loads(request.model.call_args.args[0][1]["content"])
        self.assertEqual(context["paired_public_panels"], panels)
        self.assertEqual(context["same_window_checks"], {
            "public_protections_passed": True, "host_gain_passed": True, "metric": "rmse",
            "direction": "lower", "parent": 600, "host_candidate": 590, "absolute_improvement": 10,
        })

    def test_previous_candidate_citation_is_required_and_valid_recipe_advances_count(self):
        first = _round()
        submission.train(first)
        self._assert_parent(first, "measured", completed=1)
        state = first.saved_states[0]
        self.execute.reset_mock()

        missing_citation = _round(round_index=2, training_rows=9, mounted_state=state)
        submission.train(missing_citation)
        self._assert_parent(missing_citation, "invalid_model_action", completed=1)
        self.execute.assert_not_called()
        missing_citation.submit_candidate.assert_not_called()
        missing_citation.save_state.assert_not_called()

        next_id = "measured-candidate-two"
        second = _round(round_index=2, training_rows=9, citation=CANDIDATE_ID,
                        mounted_state=state, candidate_id=next_id)
        submission.train(second)
        report = self._assert_parent(second, "measured", completed=2)
        self.assertEqual(report["previous_candidate_id"], CANDIDATE_ID)
        context = json.loads(second.model.call_args.args[0][1]["content"])
        self.assertEqual(context["previous_experiment"]["candidate_id"], CANDIDATE_ID)
        self.assertEqual(context["iteration_plan"]["preferred_action"],
                         {"extra_epochs": 1, "learning_rate_multiplier": 0.3, "batch_size": 128})
        self.assertEqual([record["candidate_id"] for record in second.saved_states[0]["experiments"]],
                         [CANDIDATE_ID, next_id])
        spec = self.execute.call_args.args[0]
        self.assertFalse(spec["from_baseline"])
        self.assertEqual(spec["parent_checkpoint_sha256"], PARENT_SHA256)

    def test_same_recipe_on_same_parent_and_release_requires_an_alternative(self):
        first = _round()
        submission.train(first)
        self.execute.reset_mock()
        second = _round(round_index=2, citation=CANDIDATE_ID, mounted_state=first.saved_states[0])
        submission.train(second)
        self._assert_parent(second, "invalid_model_action", completed=1)
        self.execute.assert_not_called()
        plan = json.loads(second.model.call_args.args[0][1]["content"])["iteration_plan"]
        self.assertEqual(plan["preferred_action"],
                         {"extra_epochs": 1, "learning_rate_multiplier": 0.1, "batch_size": 128})
        self.assertEqual(plan["already_measured_on_this_parent_and_release"],
                         [{"extra_epochs": 1, "learning_rate_multiplier": 0.3, "batch_size": 128}])

    def test_ungrouped_round_honors_model_keep_after_three_mounted_measurements(self):
        state = {"schema": 1, "dataset_key": "B", "run_id": RUN_ID,
                 "experiments": [{"round": index, "candidate_id": f"candidate-{index}", "host_primary_metric": 605}
                                 for index in (1, 2, 3)]}
        request = _round(round_index=4, mounted_state=state, keep=True)
        submission.train(request)
        request.model.assert_called_once()
        request.finish.assert_called_once()
        receipt = request.finish.call_args.kwargs
        self.assertEqual(receipt["selected_artifact_id"], PARENT_ID)
        self.assertEqual(receipt["model_call_ids"], ["probe-proposal"])
        context = json.loads(request.model.call_args.args[0][1]["content"])
        self.assertTrue(context["protection_coverage_available"])
        self.assertEqual(context["previous_experiment"]["candidate_id"], "candidate-3")
        self._assert_no_measurement(request)
        self.execute.assert_not_called()
        request.save_state.assert_not_called()

    def test_ungrouped_round_can_train_and_adopt_after_three_mounted_measurements(self):
        state = {"schema": 1, "dataset_key": "B", "run_id": RUN_ID,
                 "experiments": [{"round": index, "candidate_id": f"candidate-{index}", "host_primary_metric": 605}
                                 for index in (1, 2, 3)]}
        self.evaluate.side_effect = lambda *args: _public_evidence(*args, improved=True)
        request = _round(round_index=4, citation="candidate-3", mounted_state=state, adoption="candidate")
        request.submit_candidate.return_value["summary"]["metrics"]["rmse"] = 590
        submission.train(request)

        self.execute.assert_called_once()
        spec = self.execute.call_args.args[0]
        self.assertEqual(spec["round_id"], 4)
        self.assertFalse(spec["from_baseline"])
        self.assertEqual(spec["parent_checkpoint_sha256"], PARENT_SHA256)
        self.assertEqual(spec["budget"]["wall_seconds"], 60)
        request.submit_candidate.assert_called_once()
        request.save_state.assert_called_once()
        request.finish.assert_called_once()
        receipt = request.finish.call_args.kwargs
        self.assertEqual(receipt["selected_artifact_id"], CANDIDATE_ID)
        self.assertEqual(receipt["model_call_ids"], ["probe-proposal", "adoption-decision"])
        self.assertEqual(receipt["configuration"]["iteration"]["gate_mode"], "public_rows")
        self.assertEqual(receipt["configuration"]["iteration"]["completed_attempts"], 4)
        selection_context = json.loads(request.model.call_args.args[0][1]["content"])
        self.assertEqual(selection_context["platform_candidate_metric"], {"rmse": 590})

    def test_experiment_state_is_bound_to_the_round_run(self):
        state = {"schema": 1, "dataset_key": "B", "run_id": "different-run", "experiments": []}
        request = _round(round_index=2, mounted_state=state)
        with self.assertRaisesRegex(ValueError, "different run or task"):
            submission.train(request)
        request.model.assert_not_called()
        request.save_state.assert_not_called()
        request.finish.assert_not_called()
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
        request.save_state.assert_not_called()
        request.finish.assert_not_called()

    def test_unknown_state_workspace_outcome_propagates_without_retry_or_finish(self):
        request = _round(state_path=str(self.workspace))
        outcome = UnknownOutcome("prior state unavailable")
        request.state_workspace.side_effect = outcome
        with self.assertRaises(UnknownOutcome) as raised:
            submission.train(request)
        self.assertIs(raised.exception, outcome)
        request.state_workspace.assert_called_once()
        self.execute.assert_not_called()
        request.model.assert_not_called()
        request.submit_candidate.assert_not_called()
        request.save_state.assert_not_called()
        request.finish.assert_not_called()

    def test_unknown_save_state_outcome_propagates_without_retry_or_finish(self):
        request = _round()
        outcome = UnknownOutcome("state write receipt unavailable")
        request.save_state.side_effect = outcome
        with self.assertRaises(UnknownOutcome) as raised:
            submission.train(request)
        self.assertIs(raised.exception, outcome)
        self.execute.assert_called_once()
        request.model.assert_called_once()
        request.submit_candidate.assert_called_once()
        request.save_state.assert_called_once()
        request.finish.assert_not_called()

    def _assert_no_measurement(self, request):
        self.evaluate.assert_not_called()
        request.submit_candidate.assert_not_called()

    def _assert_empty_initial_state(self, request):
        request.save_state.assert_called_once()
        self.assertEqual(request.saved_states, [{"schema": 1, "dataset_key": "B", "run_id": RUN_ID, "experiments": []}])

    def _assert_parent(self, request, status, *, completed=0):
        request.model.assert_called_once()
        request.finish.assert_called_once()
        receipt = request.finish.call_args.kwargs
        self.assertEqual(receipt["selected_artifact_id"], PARENT_ID)
        self.assertEqual(receipt["model_call_ids"], ["probe-proposal"])
        self.assertEqual(receipt["history_ids"], request.history_ids)
        report = receipt["configuration"]["iteration"]
        self.assertEqual(report["status"], status)
        self.assertEqual(report["completed_attempts"], completed)
        return report


if __name__ == "__main__":
    unittest.main()
