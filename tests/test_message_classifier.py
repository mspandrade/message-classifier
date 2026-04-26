import csv
import shutil
import unittest
import uuid
from pathlib import Path

import message_classifier


class CsvLoadingTests(unittest.TestCase):
    def write_csv(self, rows, fieldnames=("message", "label")):
        directory = Path.cwd() / ".test_tmp" / uuid.uuid4().hex
        directory.mkdir(parents=True, exist_ok=False)
        self.addCleanup(lambda: shutil.rmtree(directory, ignore_errors=True))
        path = directory / "messages.csv"
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_reads_valid_labeled_csv(self):
        path = self.write_csv(
            [
                {"message": "hello", "label": "trust"},
                {"message": "bad request", "label": "untrust"},
            ]
        )

        messages, labels = message_classifier.read_labeled_csv(path, "message", "label")

        self.assertEqual(messages, ["hello", "bad request"])
        self.assertEqual(labels, ["trust", "untrust"])

    def test_rejects_invalid_label(self):
        path = self.write_csv([{"message": "hello", "label": "unknown"}])

        with self.assertRaisesRegex(ValueError, "invalid label"):
            message_classifier.read_labeled_csv(path, "message", "label")

    def test_rejects_missing_columns(self):
        path = self.write_csv([{"message": "hello"}], fieldnames=("message",))

        with self.assertRaisesRegex(ValueError, "missing required"):
            message_classifier.read_labeled_csv(path, "message", "label")


class ModelPathTests(unittest.TestCase):
    def test_allows_models_directory(self):
        resolved = message_classifier.resolve_model_path(Path("models/test.joblib"))

        self.assertTrue(str(resolved).endswith(str(Path("models/test.joblib"))))

    def test_rejects_model_outside_models_directory(self):
        with self.assertRaisesRegex(ValueError, "must stay inside"):
            message_classifier.resolve_model_path(Path("outside.joblib"))


if __name__ == "__main__":
    unittest.main()
