import unittest

from evaluate_models import calculate_metrics, load_dataset, normalize_label


class EvaluationHelperTests(unittest.TestCase):
    def test_normalizes_model_and_dataset_labels(self):
        self.assertEqual(normalize_label("CLEAN"), "CLEAN")
        self.assertEqual(normalize_label("safe"), "CLEAN")
        self.assertEqual(normalize_label("Khiếm nhã / xúc phạm"), "OFFENSIVE")
        self.assertIsNone(normalize_label("UNKNOWN"))

    def test_counts_api_errors_as_incorrect_and_reports_per_label(self):
        rows = [
            {"expected": "CLEAN"},
            {"expected": "OFFENSIVE"},
            {"expected": "HATE"},
        ]

        metrics = calculate_metrics(rows, ["CLEAN", None, "OFFENSIVE"])

        self.assertEqual(metrics["total"], 3)
        self.assertEqual(metrics["correct"], 1)
        self.assertEqual(metrics["errors"], 1)
        self.assertAlmostEqual(metrics["accuracy"], 1 / 3)
        self.assertEqual(metrics["per_label"]["OFFENSIVE"]["total"], 1)
        self.assertEqual(metrics["per_label"]["HATE"]["correct"], 0)


if __name__ == "__main__":
    unittest.main()
