"""Kiểm thử các hàm chuẩn hóa nhãn và tính kết quả trong evaluate_models."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from evaluate_models import (
    MODEL_KEYS,
    add_timing_metrics,
    calculate_metrics,
    load_dataset,
    normalize_label,
    request_classification,
    write_results,
)


class EvaluationHelperTests(unittest.TestCase):
    """Các kiểm thử không cần gọi server hoặc tải model."""

    def test_normalizes_model_and_dataset_labels(self):
        """Đảm bảo nhãn từ CSV và API được quy về cùng ba nhãn chuẩn."""
        self.assertEqual(normalize_label("CLEAN"), "CLEAN")
        self.assertEqual(normalize_label("safe"), "CLEAN")
        self.assertEqual(normalize_label("Khiếm nhã / xúc phạm"), "OFFENSIVE")
        self.assertIsNone(normalize_label("UNKNOWN"))

    def test_benchmark_includes_both_local_models(self):
        """Đảm bảo benchmark mặc định chỉ gồm Qwen và ViSoBERT cục bộ."""
        self.assertEqual(MODEL_KEYS, ("qwen", "visobert"))

    @patch("evaluate_models.urlopen")
    def test_request_sends_selected_sensitivity(self, open_url):
        """Gửi mức nhận diện đã chọn tới API phân loại."""
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = b'{"label":"safe"}'
        open_url.return_value = response

        result = request_classification(
            "http://127.0.0.1:3000",
            "qwen",
            "Bình luận kiểm thử",
            10,
            "strict",
        )

        request = open_url.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(payload["sensitivity"], "strict")
        self.assertEqual(result, "CLEAN")

    def test_results_csv_records_selected_sensitivity(self):
        """Ghi lại mức nhận diện để kết quả benchmark có thể tái lập."""
        rows = [{"id": "1", "text": "Bình luận", "expected": "CLEAN"}]
        results = [("qwen", ["CLEAN"], [""], [0.25])]
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "results.csv"
            write_results(output_path, rows, results, "strict")
            with output_path.open("r", encoding="utf-8-sig", newline="") as output:
                row = next(csv.DictReader(output))

        self.assertEqual(row["sensitivity"], "strict")

    def test_counts_api_errors_as_incorrect_and_reports_per_label(self):
        """Lỗi API phải bị tính là chưa đúng và vẫn được thống kê theo lớp chuẩn."""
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

    def test_calculates_average_median_and_range_of_response_times(self):
        """Kiểm tra thời gian trung bình, trung vị, lần đầu và min/max."""
        metrics = add_timing_metrics(
            calculate_metrics([{"expected": "CLEAN"}], ["CLEAN"]),
            [1.0, 2.0, 4.0],
        )

        self.assertAlmostEqual(metrics["average_seconds"], 7 / 3)
        self.assertEqual(metrics["first_seconds"], 1.0)
        self.assertEqual(metrics["average_after_first_seconds"], 3.0)
        self.assertEqual(metrics["median_seconds"], 2.0)
        self.assertEqual(metrics["min_seconds"], 1.0)
        self.assertEqual(metrics["max_seconds"], 4.0)


if __name__ == "__main__":
    # Cho phép chạy riêng file test này khi cần kiểm tra nhanh.
    unittest.main()
