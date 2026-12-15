import json
import unittest
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

from model_server import (
    Handler,
    QwenOutputError,
    _classify,
    contextualize_coded_self_harm,
    map_visobert_result,
    parse_qwen_result,
)


class ModelResultTests(unittest.TestCase):
    def test_qwen_parses_explanation_and_evidence(self):
        result = parse_qwen_result(
            '{"label":"HATE","explanation":"Câu này hạ thấp người nghe.","evidence":["không đáng tồn tại"]}'
        )
        self.assertEqual(result["label"], "insult")
        self.assertEqual(result["evidence"], ["không đáng tồn tại"])
        self.assertIsNone(result["confidence"])

    def test_qwen_parses_json_inside_markdown_or_surrounding_text(self):
        result = parse_qwen_result(
            'Kết quả:\n```json\n{"label":"OFFENSIVE","explanation":"Lời hạ thấp.","evidence":[]}\n```'
        )
        self.assertEqual(result["label"], "impolite")

    def test_qwen_rejects_unknown_labels_instead_of_falling_back(self):
        with self.assertRaises(QwenOutputError):
            parse_qwen_result('{"label":"MAYBE","explanation":"Không rõ"}')

    def test_qwen_marks_malformed_model_output_as_model_error(self):
        with self.assertRaises(QwenOutputError):
            parse_qwen_result("Tôi nghĩ câu này bình thường.")

    @patch("model_server.load_model", return_value=(object(), object()))
    @patch("model_server._generate_qwen")
    def test_qwen_retries_once_when_generation_is_not_valid_json(self, generate, _load):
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

    @patch("model_server.classify", side_effect=QwenOutputError("invalid model output"))
    def test_invalid_model_output_is_not_reported_as_bad_request_json(self, _classify):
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

    def test_visobert_maps_documented_vihsd_class_order(self):
        self.assertEqual(map_visobert_result([0.1, 0.8, 0.1])["label"], "impolite")
        self.assertEqual(map_visobert_result([0.1, 0.1, 0.8])["label"], "insult")

    def test_visobert_requires_three_scores(self):
        with self.assertRaises(ValueError):
            map_visobert_result([0.7, 0.3])

    def test_decodes_44_as_self_harm_only_in_a_directed_request(self):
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
    unittest.main()
