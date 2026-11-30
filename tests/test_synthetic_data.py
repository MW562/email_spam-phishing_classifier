import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.synthetic_data import prepare_synthetic_records
from src.train_synthetic_candidate import validate_prepared_synthetic


class SyntheticDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.training_path = self.root / "training.csv"
        self.evaluation_path = self.root / "evaluation.csv"
        pd.DataFrame(
            {"text": ["Historical training message"], "label": [0], "source": ["old"]}
        ).to_csv(self.training_path, index=False)
        pd.DataFrame(
            {
                "subject": ["Protected diagnostic"],
                "body": ["Evaluation-only body"],
                "label": [0],
            }
        ).to_csv(self.evaluation_path, index=False)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def write_synthetic(self, rows):
        path = self.root / "synthetic.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        return path

    def valid_rows(self):
        return [
            {"subject": "Alpha", "body": "First offer", "label": 0, "category": "promotion", "source": "generator_a"},
            {"subject": "Bravo", "body": "Second notice", "label": 0, "category": "notification", "source": "generator_a"},
            {"subject": "Charlie", "body": "Third newsletter", "label": 0, "category": "newsletter", "source": "generator_b"},
            {"subject": "Delta", "body": "Fourth offer", "label": 0, "category": "promotion", "source": "generator_b"},
        ]

    def prepare(self, path, quantity):
        return prepare_synthetic_records(
            input_path=path,
            training_data_path=self.training_path,
            evaluation_exclusion_paths=[self.evaluation_path],
            quantity=quantity,
            seed=42,
        )

    def test_selection_is_deterministic_and_nested(self):
        path = self.write_synthetic(self.valid_rows())
        two = self.prepare(path, 2)
        four = self.prepare(path, 4)
        self.assertEqual(len(two.selected), 2)
        self.assertEqual(len(four.selected), 4)
        self.assertEqual(
            two.selected["record_sha256"].tolist(),
            four.selected["record_sha256"].tolist()[:2],
        )

    def test_internal_exact_and_near_duplicates_are_recorded(self):
        rows = self.valid_rows()
        rows.append(dict(rows[0]))
        rows.append(
            {"subject": "ALPHA!", "body": " first-offer ", "label": 0, "category": "promotion", "source": "generator_a"}
        )
        prepared = self.prepare(self.write_synthetic(rows), 4)
        counts = prepared.manifest["status"].value_counts().to_dict()
        self.assertEqual(counts["excluded_internal_exact_duplicate"], 1)
        self.assertEqual(counts["excluded_internal_near_duplicate"], 1)

    def test_training_overlap_is_rejected(self):
        rows = self.valid_rows()
        rows[0]["subject"] = ""
        rows[0]["body"] = "Historical training message"
        with self.assertRaisesRegex(ValueError, "overlaps protected"):
            self.prepare(self.write_synthetic(rows), 2)

    def test_evaluation_overlap_is_rejected(self):
        rows = self.valid_rows()
        rows[0]["subject"] = "Protected diagnostic"
        rows[0]["body"] = "Evaluation-only body"
        with self.assertRaisesRegex(ValueError, "overlaps protected"):
            self.prepare(self.write_synthetic(rows), 2)

    def test_invalid_label_and_blank_content_are_rejected(self):
        rows = self.valid_rows()
        rows[0]["label"] = ""
        with self.assertRaisesRegex(ValueError, "labels must be explicit"):
            self.prepare(self.write_synthetic(rows), 2)

        rows = self.valid_rows()
        rows[0]["subject"] = "  "
        rows[0]["body"] = "\u200b"
        with self.assertRaisesRegex(ValueError, "content must be nonempty"):
            self.prepare(self.write_synthetic(rows), 2)

    def test_missing_required_column_is_rejected(self):
        rows = self.valid_rows()
        for row in rows:
            row.pop("source")
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            self.prepare(self.write_synthetic(rows), 2)

    def test_training_input_hashes_and_manifest_are_verified(self):
        prepared = self.prepare(self.write_synthetic(self.valid_rows()), 2)
        data_path = self.root / "prepared.csv"
        manifest_path = self.root / "manifest.csv"
        report_path = self.root / "report.json"
        prepared.selected.to_csv(data_path, index=False)
        prepared.manifest.to_csv(manifest_path, index=False)

        import json
        from src.synthetic_data import sha256_file

        report = dict(prepared.report)
        report["outputs"] = {
            "prepared_data": {"sha256": sha256_file(data_path)},
            "manifest": {"sha256": sha256_file(manifest_path)},
        }
        report_path.write_text(json.dumps(report), encoding="utf-8")
        validated, _ = validate_prepared_synthetic(
            data_path, manifest_path, report_path, 2
        )
        self.assertEqual(len(validated), 2)

        with data_path.open("a", encoding="utf-8") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "hash does not match"):
            validate_prepared_synthetic(data_path, manifest_path, report_path, 2)


if __name__ == "__main__":
    unittest.main()
