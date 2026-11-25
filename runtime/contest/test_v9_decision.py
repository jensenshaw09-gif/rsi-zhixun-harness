import json
import unittest

from trainer_harness.planner.v9_decision import compact_experiment, parse_choice, should_pause


class RecipeChoiceTests(unittest.TestCase):
    def setUp(self):
        self.recipes = {"b_l2-e1-lr0.3-b128": {"extra_epochs": 1,
                        "learning_rate_multiplier": 0.3, "batch_size": 128, "training_policy": "b_l2"}}
        self.refs = ["current_release", "B-candidate-02"]
        self.reply = {"recipe_id": next(iter(self.recipes)), "evidence_refs": self.refs,
                      "hypothesis": "L2 may reduce overfitting.", "expected_evidence": "Pair RMSE on the same rows."}

    def test_only_the_host_defined_recipe_can_supply_executor_parameters(self):
        action = parse_choice(json.dumps(self.reply), self.recipes, self.refs)
        self.assertEqual(action["training_policy"], "b_l2")
        self.assertEqual(action["extra_epochs"], 1)
        for invalid in (
            {**self.reply, "extra_epochs": 5},
            {**self.reply, "recipe_id": "baseline-e5-lr1-b128"},
            {**self.reply, "evidence_refs": ["current_release", "unreleased"]},
            {**self.reply, "evidence_refs": ["current_release"]},
            {**self.reply, "evidence_refs": self.refs + self.refs},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_choice(json.dumps(invalid), self.recipes, self.refs)

    def test_keep_does_not_require_unavailable_references(self):
        reply = {**self.reply, "recipe_id": "keep", "evidence_refs": []}
        self.assertEqual(parse_choice(json.dumps(reply), {}, [])["kind"], "keep")

    def test_single_fenced_object_preserves_recipe_validation(self):
        fenced = "```json\n" + json.dumps(self.reply) + "\n```"
        self.assertEqual(parse_choice(fenced, self.recipes, self.refs)["kind"], "train")
        duplicate_fields = '```json\n{"recipe_id": "keep", ' + json.dumps(self.reply)[1:] + '\n```'
        for invalid in ("Use this:\n" + fenced, fenced + "\n" + fenced, duplicate_fields,
                        fenced.replace("current_release", "unreleased")):
            with self.subTest(reply=invalid), self.assertRaises(ValueError):
                parse_choice(invalid, self.recipes, self.refs)

    def test_context_retains_relative_result_and_drops_old_prose(self):
        item = dict(candidate_id="one", round=2, parent_metrics={"rmse": 10},
                    candidate_metrics={"rmse": 8}, hypothesis="long prior prose", cost={"cpu_seconds": 2})
        summary = compact_experiment(item)
        self.assertEqual(summary["metric_changes"], {"rmse": -2})
        self.assertEqual(summary["cost"], {"cpu_seconds": 2})
        self.assertNotIn("hypothesis", summary)


class OpportunityTests(unittest.TestCase):
    def test_wait_requires_three_measurements_and_two_rejections_on_the_current_parent(self):
        failed = {"parent_sha256": "p", "gate_passed": False, "training_rows": 100,
                  "train_sha256": "before", "released_train_rows": 1000,
                  "released_entity_signatures": ["a", "b"]}
        attempts = [dict(failed, gate_passed=True), failed.copy(), failed.copy()]
        release = {"rows": 109, "released_rows": 1000,
                   "sha256": "selected", "released_entity_signatures": ["a", "b"]}
        self.assertFalse(should_pause(attempts[:2], "p", release))
        self.assertFalse(should_pause(attempts, "new-parent", release))
        self.assertTrue(should_pause(attempts, "p", release))
        self.assertFalse(should_pause(attempts, "p", dict(release, rows=110)))
        self.assertTrue(should_pause(attempts, "p", dict(release, rows=110, sha256="before")))
        self.assertFalse(should_pause(attempts, "p",
                                     dict(release, released_entity_signatures=["a", "c"])))


if __name__ == "__main__":
    unittest.main()
