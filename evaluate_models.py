"""Chạy benchmark CSV riêng cho Qwen và ViSoBERT qua model_server."""

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from model_server import SENSITIVITY_LEVELS


for output_stream in (sys.stdout, sys.stderr):
    if hasattr(output_stream, "reconfigure"):
        output_stream.reconfigure(encoding="utf-8", errors="backslashreplace")


# Mỗi model được gọi trực tiếp riêng; kết quả đối chiếu phụ của giao diện không tính.
MODEL_KEYS = ("qwen", "visobert")
MODEL_NAMES = {"qwen": "Qwen", "visobert": "ViSoBERT"}
# Nhãn chuẩn trong CSV và bảng quy đổi từ nhãn API sang nhãn chuẩn.
VALID_LABELS = {"CLEAN", "OFFENSIVE", "HATE"}
PREDICTION_LABELS = {
    "safe": "CLEAN",
    "impolite": "OFFENSIVE",
    "insult": "HATE",
    "an toàn / trung tính": "CLEAN",
    "khiếm nhã / xúc phạm": "OFFENSIVE",
    "lăng mạ / thù ghét": "HATE",
}


class ClassificationRequestError(Exception):
    """Lỗi kết nối hoặc phản hồi không hợp lệ khi gọi API phân loại."""

    pass


def normalize_label(label):
    """Chuẩn hóa nhãn CSV/API về một trong CLEAN, OFFENSIVE hoặc HATE."""
    value = str(label).strip()
    upper_value = value.upper()
    if upper_value in VALID_LABELS:
        return upper_value
    return PREDICTION_LABELS.get(value.casefold())


def load_dataset(path):
    """Đọc và kiểm tra CSV; bắt buộc có text,label, còn id là tùy chọn."""
    rows = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as dataset:
        reader = csv.DictReader(dataset)
        if not reader.fieldnames or not {"text", "label"}.issubset(reader.fieldnames):
            raise ValueError("CSV cần có ít nhất hai cột: text,label.")

        for line_number, row in enumerate(reader, start=2):
            text = (row.get("text") or "").strip()
            label = normalize_label(row.get("label"))
            if not text:
                raise ValueError(f"Dòng {line_number}: cột text đang trống.")
            if label is None:
                raise ValueError(
                    f"Dòng {line_number}: nhãn không hợp lệ; dùng CLEAN, OFFENSIVE hoặc HATE."
                )
            rows.append(
                {
                    "id": (row.get("id") or str(line_number - 1)).strip(),
                    "text": text,
                    "expected": label,
                }
            )

    if not rows:
        raise ValueError("CSV không có dòng bình luận nào để kiểm thử.")
    return rows


def request_classification(base_url, model_key, text, timeout, sensitivity="balanced"):
    """Gửi một bình luận tới đúng một model và trả về nhãn chuẩn hóa."""
    body = json.dumps(
        {"model": model_key, "text": text, "sensitivity": sensitivity},
        ensure_ascii=False,
    ).encode("utf-8")
    request = Request(
        f"{base_url.rstrip('/')}/api/classify",
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        try:
            detail = json.loads(error.read().decode("utf-8")).get("error", str(error))
        except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
            detail = str(error)
        raise ClassificationRequestError(detail) from error
    except (URLError, TimeoutError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ClassificationRequestError(str(error)) from error

    if not isinstance(payload, dict):
        raise ClassificationRequestError("API trả về dữ liệu không hợp lệ.")
    label = normalize_label(payload.get("label"))
    if label is None:
        raise ClassificationRequestError(
            f"API trả về nhãn không hỗ trợ: {payload.get('label', 'trống')}."
        )
    return label


def calculate_metrics(rows, predictions):
    """Tính số câu đúng, tỷ lệ chính xác và kết quả theo từng nhãn."""
    total = len(rows)
    correct = 0
    errors = 0
    per_label = {
        label: {"total": 0, "correct": 0}
        for label in sorted(VALID_LABELS)
    }

    for row, prediction in zip(rows, predictions):
        stats = per_label[row["expected"]]
        stats["total"] += 1
        if prediction is None:
            errors += 1
        elif prediction == row["expected"]:
            correct += 1
            stats["correct"] += 1

    return {
        "total": total,
        "correct": correct,
        "errors": errors,
        "accuracy": correct / total if total else 0,
        "average_seconds": 0.0,
        "first_seconds": 0.0,
        "average_after_first_seconds": 0.0,
        "median_seconds": 0.0,
        "min_seconds": 0.0,
        "max_seconds": 0.0,
        "per_label": per_label,
    }


def add_timing_metrics(metrics, durations):
    """Gắn thời gian trung bình, trung vị, biên độ và thời gian sau request đầu."""
    if durations:
        metrics["average_seconds"] = statistics.mean(durations)
        metrics["first_seconds"] = durations[0]
        # Lần gọi đầu có thể gồm thời gian nạp model; tách riêng để dễ so sánh.
        metrics["average_after_first_seconds"] = (
            statistics.mean(durations[1:]) if len(durations) > 1 else durations[0]
        )
        metrics["median_seconds"] = statistics.median(durations)
        metrics["min_seconds"] = min(durations)
        metrics["max_seconds"] = max(durations)
    return metrics


def write_results(path, rows, results, sensitivity):
    """Lưu dự đoán, thời gian phản hồi và mức nhận diện đã dùng."""
    output_path = Path(path)
    with output_path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=(
                "id",
                "model",
                "sensitivity",
                "text",
                "expected",
                "predicted",
                "correct",
                "duration_seconds",
                "error",
            ),
        )
        writer.writeheader()
        for model_key, predictions, errors, durations in results:
            for row, prediction, error, duration in zip(rows, predictions, errors, durations):
                writer.writerow(
                    {
                        "id": row["id"],
                        "model": model_key,
                        "sensitivity": sensitivity,
                        "text": row["text"],
                        "expected": row["expected"],
                        "predicted": prediction or "ERROR",
                        "correct": prediction == row["expected"] if prediction else False,
                        "duration_seconds": f"{duration:.3f}",
                        "error": error or "",
                    }
                )
    return output_path


def print_metrics(model_key, metrics):
    """In tỷ lệ đúng tổng thể, theo nhãn và thống kê độ trễ của một model."""
    print(
        f"{model_key}: {metrics['correct']}/{metrics['total']} đúng "
        f"({metrics['accuracy'] * 100:.2f}%), lỗi API: {metrics['errors']}; "
        f"thời gian trung bình: {metrics['average_seconds']:.2f} giây/câu "
        f"(câu đầu {metrics['first_seconds']:.2f}; "
        f"từ câu 2: {metrics['average_after_first_seconds']:.2f}) "
        f"(trung vị {metrics['median_seconds']:.2f}, "
        f"nhanh nhất {metrics['min_seconds']:.2f}, "
        f"chậm nhất {metrics['max_seconds']:.2f})"
    )
    for label, stats in metrics["per_label"].items():
        if stats["total"]:
            rate = stats["correct"] / stats["total"] * 100
            print(f"  {label}: {stats['correct']}/{stats['total']} đúng ({rate:.2f}%)")


def main(argv=None):
    """Đọc tham số, chạy toàn bộ CSV qua từng model rồi in/lưu báo cáo."""
    parser = argparse.ArgumentParser(
        description=(
            "Chạy từng bình luận qua riêng Qwen và ViSoBERT; "
            "tính tỷ lệ đúng và thời gian phản hồi."
        )
    )
    parser.add_argument("csv_file", help="CSV có các cột text,label; cột id là tùy chọn.")
    parser.add_argument("--url", default="http://127.0.0.1:3000", help="Địa chỉ server model.")
    parser.add_argument("--output", default="evaluation_results.csv", help="CSV lưu từng dự đoán.")
    parser.add_argument("--timeout", type=int, default=300, help="Thời gian chờ tối đa cho mỗi dự đoán.")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_KEYS,
        default=list(MODEL_KEYS),
        help="Chỉ chạy một số model; mặc định chạy Qwen và ViSoBERT.",
    )
    parser.add_argument(
        "--sensitivity",
        choices=SENSITIVITY_LEVELS,
        default="balanced",
        help="Mức nhận diện dùng cho cả hai model (mặc định: balanced).",
    )
    args = parser.parse_args(argv)

    try:
        rows = load_dataset(args.csv_file)
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        parser.error(str(error))

    input_path = Path(args.csv_file).resolve()
    output_path = Path(args.output).resolve()
    if input_path == output_path:
        parser.error("File kết quả không được trùng với file CSV đầu vào.")
    if args.timeout <= 0:
        parser.error("--timeout phải lớn hơn 0.")
    print(f"Đọc {len(rows)} bình luận từ {args.csv_file}.")
    print(f"Mức nhận diện: {args.sensitivity}.")
    print("Mỗi model được gọi trực tiếp riêng; kết quả đối chiếu phụ trên giao diện không được tính.")
    all_results = []
    all_metrics = {}

    # Chạy trọn tập cho từng model để so sánh độc lập trên cùng dữ liệu.
    for model_key in args.models:
        predictions = []
        errors = []
        durations = []
        print(f"\nĐang chạy {model_key}...", flush=True)
        for index, row in enumerate(rows, start=1):
            started_at = time.perf_counter()
            try:
                prediction = request_classification(
                    args.url,
                    model_key,
                    row["text"],
                    args.timeout,
                    args.sensitivity,
                )
                error = ""
                marker = "đúng" if prediction == row["expected"] else "sai"
                print(
                    f"  [{index}/{len(rows)}] {prediction} (chuẩn {row['expected']}) — {marker}",
                    flush=True,
                )
            except ClassificationRequestError as request_error:
                prediction = None
                error = str(request_error)
                print(f"  [{index}/{len(rows)}] LỖI API: {error}", flush=True)
            # Đo trọn thời gian request cục bộ, bao gồm thời gian chờ model trả lời.
            duration = time.perf_counter() - started_at
            predictions.append(prediction)
            errors.append(error)
            durations.append(duration)

        metrics = add_timing_metrics(calculate_metrics(rows, predictions), durations)
        all_results.append((model_key, predictions, errors, durations))
        all_metrics[model_key] = metrics

    try:
        saved_path = write_results(args.output, rows, all_results, args.sensitivity)
    except OSError as error:
        print(f"Không thể lưu CSV kết quả: {error}", file=sys.stderr)
        return 1

    print("\n=== KẾT QUẢ SO SÁNH ===")
    for model_key in args.models:
        print_metrics(MODEL_NAMES[model_key], all_metrics[model_key])
    print(f"\nChi tiết dự đoán đã lưu tại: {saved_path}")
    return 0


if __name__ == "__main__":
    # Cho phép chạy trực tiếp: python evaluate_models.py test_comments_vi.csv
    raise SystemExit(main())
