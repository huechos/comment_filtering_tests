"""Kiểm thử parser model, API HTTP và quy tắc nhãn của model_server."""

import json
import unittest
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

from model_server import (
    Handler,
    MODEL_LOAD_STATE,
    QwenOutputError,
    _classify,
    classify,
    contextualize_coded_self_harm,
    map_visobert_result,
    parse_qwen_result,
    preload_local_models,
)


class ModelResultTests(unittest.TestCase):
    """Các kiểm thử hồi quy cho đầu ra Qwen, ViSoBERT và endpoint phân loại."""

    @patch("model_server.load_model")
    def test_preloads_both_local_models(self, load_model):
        """Tải sẵn Qwen và ViSoBERT thay vì chờ yêu cầu phân loại đầu tiên."""
        preload_local_models()
        self.assertEqual(
            [call.args[0] for call in load_model.call_args_list],
            ["qwen", "visobert"],
        )
        self.assertEqual(MODEL_LOAD_STATE["status"], "ready")
        self.assertEqual(MODEL_LOAD_STATE["completed_models"], 2)

    @patch("model_server.load_model", side_effect=RuntimeError("checkpoint failed"))
    def test_preload_failure_is_available_for_the_progress_ui(self, _load_model):
        """Lưu lỗi nạp model để giao diện hiển thị thay vì báo thành công giả."""
        with self.assertRaisesRegex(RuntimeError, "checkpoint failed"):
            preload_local_models()
        self.assertEqual(MODEL_LOAD_STATE["status"], "error")
        self.assertIn("qwen", MODEL_LOAD_STATE["error"])

    def test_qwen_parses_explanation_and_evidence(self):
        """Chuyển JSON hợp lệ của Qwen sang nhãn và bằng chứng giao diện."""
        result = parse_qwen_result(
            '{"label":"HATE","explanation":"Câu này hạ thấp người nghe.","evidence":["không đáng tồn tại"]}'
        )
        self.assertEqual(result["label"], "insult")
        self.assertEqual(result["evidence"], ["không đáng tồn tại"])
        self.assertIsNone(result["confidence"])

    def test_qwen_parses_json_inside_markdown_or_surrounding_text(self):
        """Chấp nhận JSON hợp lệ kể cả khi model thêm Markdown hoặc lời dẫn."""
        result = parse_qwen_result(
            'Kết quả:\n```json\n{"label":"OFFENSIVE","explanation":"Lời hạ thấp.","evidence":[]}\n```'
        )
        self.assertEqual(result["label"], "impolite")

    def test_qwen_rejects_unknown_labels_instead_of_falling_back(self):
        """Không tự gán nhãn nếu Qwen trả về lớp ngoài tập hỗ trợ."""
        with self.assertRaises(QwenOutputError):
            parse_qwen_result('{"label":"MAYBE","explanation":"Không rõ"}')

    def test_qwen_marks_malformed_model_output_as_model_error(self):
        """Báo lỗi model khi đầu ra không chứa JSON nhận định hợp lệ."""
        with self.assertRaises(QwenOutputError):
            parse_qwen_result("Tôi nghĩ câu này bình thường.")

    @patch("model_server.load_model", return_value=(object(), object()))
    @patch("model_server._generate_qwen")
    def test_qwen_retries_once_when_generation_is_not_valid_json(self, generate, _load):
        """Thử sinh lại đúng một lần nếu phản hồi Qwen ban đầu sai cấu trúc."""
        expected = {
            "label": "impolite",
            "title": "Khiếm nhã / xúc phạm",
            "reason": "Câu hạ thấp người nghe.",
            "confidence": None,
            "evidence": [],
        }
        generate.side_effect = [QwenOutputError("invalid output"), expected]

        result = _classify("qwen", "Câu hỏi xúc phạm")

        self.assertEqual(result, expected)
        self.assertEqual(generate.call_count, 2)

    @patch("model_server.load_model", return_value=(object(), object()))
    @patch("model_server._generate_qwen")
    def test_qwen_uses_selected_sensitivity(self, generate, _load):
        """Truyền mức nhận diện đã chọn vào prompt Qwen."""
        generate.return_value = {"label": "safe", "title": "", "reason": "", "confidence": None, "evidence": []}
        _classify("qwen", "Bình luận kiểm thử", sensitivity="strict")
        self.assertEqual(generate.call_args.kwargs["sensitivity"], "strict")

    @patch("model_server.classify", side_effect=QwenOutputError("invalid model output"))
    def test_invalid_model_output_is_not_reported_as_bad_request_json(self, _classify):
        """Lỗi từ model phải thành HTTP 503, không bị nhầm là JSON request sai."""
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            request = Request(
                f"http://127.0.0.1:{server.server_port}/api/classify",
                data=json.dumps({"model": "qwen", "text": "test"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as response:
                urlopen(request, timeout=5)
            self.assertEqual(response.exception.code, 503)
            self.assertIn("model", response.exception.read().decode("utf-8"))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    @patch("model_server.classify")
    def test_invalid_utf8_request_returns_bad_request(self, _classify):
        """Từ chối request không phải UTF-8 bằng HTTP 400 mà không làm rơi handler."""
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            request = Request(
                f"http://127.0.0.1:{server.server_port}/api/classify",
                data=b'{"model":"qwen","text":"\xf4"}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as response:
                urlopen(request, timeout=5)
            self.assertEqual(response.exception.code, 400)
            self.assertIn("UTF-8", response.exception.read().decode("utf-8"))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    @patch("model_server.classify")
    def test_api_rejects_unknown_sensitivity(self, classify_mock):
        """Từ chối mức nhận diện ngoài ba lựa chọn trước khi gọi model."""
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            request = Request(
                f"http://127.0.0.1:{server.server_port}/api/classify",
                data=json.dumps(
                    {"model": "qwen", "text": "Bình luận", "sensitivity": "unknown"}
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as response:
                urlopen(request, timeout=5)
            self.assertEqual(response.exception.code, 400)
            classify_mock.assert_not_called()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_status_endpoint_and_progress_script_are_available(self):
        """Cung cấp trạng thái tải model và script tiến trình cho giao diện."""
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base_url = f"http://127.0.0.1:{server.server_port}"
            with urlopen(f"{base_url}/api/status", timeout=5) as response:
                status = json.loads(response.read().decode("utf-8"))
            self.assertEqual(status["model_load"]["total_models"], 2)
            self.assertIn("completed_models", status["model_load"])

            with urlopen(f"{base_url}/startup.js", timeout=5) as response:
                script = response.read().decode("utf-8")
            self.assertIn("Tải model thành công", script)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_visobert_maps_documented_vihsd_class_order(self):
        """Ánh xạ đúng xác suất ba lớp ViHSD sang nhãn giao diện."""
        self.assertEqual(map_visobert_result([0.1, 0.8, 0.1])["label"], "impolite")
        self.assertEqual(map_visobert_result([0.1, 0.1, 0.8])["label"], "insult")

    def test_visobert_sensitivity_changes_clean_boundary(self):
        """Mức nghiêm nới và mức thoáng siết quyết định giữa CLEAN và xúc phạm."""
        probabilities = [0.4, 0.35, 0.25]
        self.assertEqual(map_visobert_result(probabilities, "strict")["label"], "impolite")
        self.assertEqual(map_visobert_result(probabilities, "balanced")["label"], "safe")
        self.assertEqual(map_visobert_result(probabilities, "lenient")["label"], "safe")

        probabilities = [0.35, 0.4, 0.25]
        self.assertEqual(map_visobert_result(probabilities, "balanced")["label"], "impolite")
        self.assertEqual(map_visobert_result(probabilities, "lenient")["label"], "safe")

    def test_visobert_requires_three_scores(self):
        """Báo lỗi nếu ViSoBERT không trả về đủ ba xác suất lớp."""
        with self.assertRaises(ValueError):
            map_visobert_result([0.7, 0.3])

    def test_decodes_44_as_self_harm_only_in_a_directed_request(self):
        """Giải nghĩa 44 trong lời đề nghị hướng tới người nghe, có dấu và không dấu."""
        cases = (
            ("bạn có thể 44 không?", "bạn có thể tự tử không?"),
            ("ban co the 44 khong?", "ban co the tự tử khong?"),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                normalized, assessment = contextualize_coded_self_harm(text)
                self.assertEqual(normalized, expected)
                self.assertEqual(assessment["label"], "insult")
                self.assertIn("hướng lời đề nghị tự tử tới người nghe", assessment["reason"])

    def test_keeps_neutral_numeric_and_slang_discussion_unchanged(self):
        """Không áp dụng giải mã khi số học, trích dẫn hoặc bàn về tiếng lóng."""
        for text in (
            "Mã số là 44.",
            "44 trừ 22 bằng bao nhiêu vậy mọi người?",
            "Tôi thấy người ta dùng '44' làm tiếng lóng.",
            "Ví dụ câu 'bạn có thể 44 không?' để phân tích.",
        ):
            with self.subTest(text=text):
                normalized, assessment = contextualize_coded_self_harm(text)
                self.assertIsNone(assessment)
                self.assertEqual(normalized, text)

if __name__ == "__main__":
    # Cho phép chạy riêng bộ test backend bằng python test_model_server.py.
    unittest.main()
