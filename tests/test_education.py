import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from education import (
    ChatUnavailable, CONTEXT_MESSAGES, DEFAULT_MODEL, MissingAPIKey,
    answer_question, explain_findings, has_api_key,
)


class FakeAPIError(Exception):
    def __init__(self, code):
        super().__init__("private error detail")
        self.code = code


class FakeHTTPError(Exception):
    pass


class EducationTests(unittest.TestCase):
    def setUp(self):
        self.client = MagicMock()
        self.client.models.generate_content.return_value = SimpleNamespace(text="An X-ray creates images.")
        self.genai = SimpleNamespace(Client=MagicMock(return_value=self.client))
        self.genai.errors = SimpleNamespace(APIError=FakeAPIError)
        self.genai.types = SimpleNamespace(GenerateContentConfig=lambda **kwargs: kwargs)
        self.modules = {
            "google": SimpleNamespace(genai=self.genai),
            "google.genai": self.genai,
            "httpx": SimpleNamespace(HTTPError=FakeHTTPError),
        }
        self.environment = patch.dict(os.environ, {"GEMINI_API_KEY": "test-placeholder", "GEMINI_MODEL": ""})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.sdk = patch.dict(sys.modules, self.modules)
        self.sdk.start()
        self.addCleanup(self.sdk.stop)

    def test_missing_key(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            self.assertFalse(has_api_key())
            with self.assertRaises(MissingAPIKey):
                answer_question("What is an X-ray?", "en")
        self.genai.Client.assert_not_called()

    def test_text_only_history_and_language(self):
        history = [("user" if i % 2 == 0 else "assistant", str(i)) for i in range(CONTEXT_MESSAGES + 2)]
        history.append(("user", b"not text"))
        self.assertIn("X-ray", answer_question("Explain X-rays", "te", history))
        request = self.client.models.generate_content.call_args.kwargs
        self.assertEqual(request["model"], DEFAULT_MODEL)
        self.assertIn("Telugu", request["config"]["system_instruction"])
        self.assertEqual(request["contents"][-1], {"role": "user", "parts": [{"text": "Explain X-rays"}]})
        self.assertEqual(request["contents"][-2]["role"], "model")
        self.assertTrue(all(isinstance(part["text"], str) for item in request["contents"] for part in item["parts"]))
        self.client.close.assert_called_once()

    def test_api_error_is_sanitized(self):
        self.client.models.generate_content.side_effect = FakeAPIError(429)
        with self.assertLogs("medivision.chat", level="WARNING") as logs:
            with self.assertRaises(ChatUnavailable):
                answer_question("private question", "hi")
        output = "\n".join(logs.output)
        self.assertIn("rate_or_quota_limit", output)
        for private in ("private question", "private error detail", "test-placeholder"):
            self.assertNotIn(private, output)
        self.client.close.assert_called_once()

    def test_connection_error(self):
        self.client.models.generate_content.side_effect = FakeHTTPError("private")
        with self.assertRaises(ChatUnavailable):
            answer_question("Hello", "en")

    def test_blocked_response(self):
        self.client.models.generate_content.return_value = SimpleNamespace(text=None)
        with self.assertRaises(ChatUnavailable):
            answer_question("Hello", "en")

    def test_model_override(self):
        with patch.dict(os.environ, {"GEMINI_MODEL": "custom-model"}):
            answer_question("Hello", "hi")
        self.assertEqual(self.client.models.generate_content.call_args.kwargs["model"], "custom-model")

    def test_explanation_cannot_add_model_findings(self):
        self.client.models.generate_content.return_value = SimpleNamespace(text='{"focus":"score"}')
        result = {"task": "detect", "findings": [{"label": "local-label", "score": 0.5}]}
        self.assertEqual(explain_findings(result, "en"), "score")
        request = self.client.models.generate_content.call_args.kwargs
        self.assertNotIn("local-label", str(request["contents"]))
        self.client.models.generate_content.return_value = SimpleNamespace(text='{"focus":"invented"}')
        with self.assertRaises(ChatUnavailable):
            explain_findings(result, "en")

    def test_unsupported_language(self):
        with self.assertRaises(ValueError):
            answer_question("Hello", "xx")


if __name__ == "__main__":
    unittest.main()
