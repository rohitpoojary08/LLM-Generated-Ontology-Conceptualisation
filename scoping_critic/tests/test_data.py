"""Regression checks for label validation, connected grouping, and split integrity."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import DatasetValidationError, build_groups, leakage_check, load_saved_splits, prepare, read_and_audit, split_rows
from runtime import HERE, artifact_path, load_config


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (HERE / ".tmp").mkdir(exist_ok=True)
        cls.config = load_config(HERE / "config.json")
        cls.rows, cls.audit = read_and_audit(HERE / cls.config["dataset"])

    def write_rows(self, directory, rows):
        path = Path(directory) / "data.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["subject", "relation", "object", "instance_source_text", "Label"])
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_real_dataset_schema_and_pair_groups(self):
        self.assertEqual(self.audit["errors"], [])
        self.assertEqual(self.audit["label_counts"], {"0": 250, "1": 250})
        groups, near = build_groups(self.rows, self.config["near_duplicate_threshold"])
        self.assertEqual(len(set(groups.values())), 91)
        for index in range(0, len(self.rows), 2):
            self.assertEqual(groups[index], groups[index + 1])
        assignments = split_rows(self.rows, groups, self.config)
        self.assertEqual(assignments, split_rows(self.rows, groups, self.config))
        self.assertTrue(leakage_check(self.rows, assignments, groups, near)["passed"])
        for split in ("train", "validation", "test"):
            labels = [row["Label"] for row in self.rows if assignments[row["row_id"]] == split]
            self.assertEqual(labels.count(0), labels.count(1))

    def test_conflicting_selected_inputs_block_training(self):
        row = dict(subject="Person", relation="isBornIn", object="City", instance_source_text="A person was born in a city.", Label="1")
        with tempfile.TemporaryDirectory(dir=HERE / ".tmp") as directory:
            path = self.write_rows(directory, [row, dict(row, Label="0")])
            _, audit = read_and_audit(path)
            self.assertEqual(audit["status"], "blocked")
            self.assertEqual(audit["contradictory_input_groups"], [[0, 1]])

    def test_missing_evidence_and_nonbinary_label_are_errors(self):
        row = dict(subject="Person", relation="isBornIn", object="City", instance_source_text="", Label="2")
        with tempfile.TemporaryDirectory(dir=HERE / ".tmp") as directory:
            _, audit = read_and_audit(self.write_rows(directory, [row]))
            self.assertEqual(audit["required_invalid_row_ids"], [0])
            self.assertTrue(audit["errors"])

    def test_related_groups_are_transitive_and_not_order_dependent(self):
        rows = [dict(row_id=0, subject="A", relation="r", object="B", instance_source_text="first source", Label=1),
                dict(row_id=1, subject="C", relation="r", object="D", instance_source_text="second source", Label=0),
                dict(row_id=2, subject="A", relation="r", object="B", instance_source_text="second source", Label=0)]
        groups, _ = build_groups(rows, 0.99)
        self.assertEqual(len(set(groups.values())), 1)
        with self.assertRaises(DatasetValidationError):
            split_rows(rows, groups, self.config)

    def test_near_duplicate_evidence_joins_different_claims(self):
        words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
        rows = [dict(row_id=0, subject="A", relation="r", object="B", instance_source_text=words, Label=1),
                dict(row_id=1, subject="C", relation="s", object="D", instance_source_text=words + " nu", Label=0)]
        groups, near = build_groups(rows, 0.85)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(len(near), 1)

    def test_leakage_check_rejects_split_pair(self):
        groups, near = build_groups(self.rows, self.config["near_duplicate_threshold"])
        assignments = split_rows(self.rows, groups, self.config)
        assignments[1] = "test" if assignments[0] != "test" else "train"
        with self.assertRaises(DatasetValidationError):
            leakage_check(self.rows, assignments, groups, near)

    def test_manifest_and_dataset_tampering_are_rejected(self):
        with tempfile.TemporaryDirectory(dir=HERE / ".tmp") as directory:
            output = Path(directory) / "artifacts"
            prepare(self.config, output)
            rows, _ = load_saved_splits(self.config, output)
            self.assertEqual(len(rows), 500)
            manifest = output / "splits.csv"
            original = manifest.read_bytes()
            manifest.write_bytes(original + b"\n")
            with self.assertRaisesRegex(DatasetValidationError, "manifest changed"):
                load_saved_splits(self.config, output)
            manifest.write_bytes(original)
            summary_path = output / "split_summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["dataset_sha256"] = "wrong"
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            with self.assertRaisesRegex(DatasetValidationError, "Dataset changed"):
                load_saved_splits(self.config, output)

    def test_outputs_cannot_escape_pipeline(self):
        with self.assertRaises(ValueError):
            artifact_path(HERE.parent / "outside_artifacts")


if __name__ == "__main__":
    unittest.main()
