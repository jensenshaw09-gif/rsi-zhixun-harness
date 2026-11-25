"""Regression tests for train-only curriculum selection."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from trainer_harness.executor import public_curriculum


class PublicCurriculumTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(public_curriculum._FULL_RELEASE_ROWS, {"B": 10}))
        self.destination = self.root / "staged.jsonl"

    def manifest(self, answers):
        path = self.root / "public_train.jsonl"
        rows = [{"id": str(i), "inputs": [0], "answer": answer} for i, answer in enumerate(answers)]
        data = "".join(json.dumps(row) + "\n" for row in rows).encode()
        path.write_bytes(data)
        return {"path": str(path), "rows": len(rows), "sha256": sha256(data).hexdigest()}

    def test_complete_public_release_uses_fair_prefixes_in_release_order(self):
        original = self.manifest([1, 0, 2, 1, 0, 4, 3, 2, 1, 0])
        staged = public_curriculum.curriculum_training("B", original, self.destination, 10)
        rows = [json.loads(line) for line in self.destination.read_text().splitlines()]
        self.assertEqual([row["id"] for row in rows], ["0", "2", "5", "1", "3", "6", "4", "7", "8", "9"])
        self.assertEqual(staged["rows"], 10)
        self.assertEqual(staged["sha256"], sha256(self.destination.read_bytes()).hexdigest())
        self.assertEqual(staged["released_train_sha256"], original["sha256"])

    def test_partial_or_unordered_data_passes_through_without_a_new_file(self):
        for answers in ([1, 0, 2, 1, 0], [1, 0, 2, 0, 1, 4, 3, 2, 1, 0]):
            original = self.manifest(answers)
            self.assertIs(public_curriculum.curriculum_training("B", original, self.destination, 1), original)
            self.assertFalse(self.destination.exists())

    def test_manifest_mismatch_cannot_be_rebound_to_a_new_subset(self):
        original = self.manifest([1, 0, 2, 1, 0, 4, 3, 2, 1, 0])
        original["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "does not match its manifest"):
            public_curriculum.curriculum_training("B", original, self.destination, 1)
        self.assertFalse(self.destination.exists())


if __name__ == "__main__":
    unittest.main()
