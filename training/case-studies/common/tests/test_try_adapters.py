"""Offline checks for the hosted-adapter client. No network, no key."""
from pathlib import Path as _TestPath
import sys as _test_sys
_test_sys.path.insert(0, str(_TestPath(__file__).resolve().parents[1]))

import contextlib
import io
import json
import os
import unittest
from unittest.mock import patch
import urllib.error

import try_adapters


def response(content="Bright sun", finish="stop"):
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}, "finish_reason": finish}]}).encode())


class TryAdaptersTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_dry_run_needs_no_key_and_makes_no_call(self):
        out = io.StringIO()
        with patch.object(try_adapters.urllib.request, "urlopen", side_effect=AssertionError("network")), contextlib.redirect_stdout(out):
            self.assertEqual(try_adapters.main(["--dry-run"]), 0)
        bodies = json.loads(out.getvalue())
        self.assertEqual([b["model"] for b in bodies], [a["model"] for a in try_adapters.ADAPTERS.values()])
        for body in bodies:
            self.assertEqual([m["role"] for m in body["messages"]], ["user"])

    def test_missing_key_stops_before_any_call(self):
        with patch.object(try_adapters.urllib.request, "urlopen") as network, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                try_adapters.main([])
            network.assert_not_called()

    def test_environment_override_selects_another_model(self):
        os.environ["CAVEMAN_MODEL"] = "accounts/me/models/mine"
        self.assertEqual(try_adapters.payload("caveman")["model"], "accounts/me/models/mine")

    def test_complete_answer_passes(self):
        with patch.object(try_adapters.urllib.request, "urlopen", return_value=response()):
            self.assertEqual(try_adapters.ask(try_adapters.payload("taste"), "k", 1), (True, "Bright sun"))

    def test_empty_and_truncated_answers_fail(self):
        for content, finish in [("", "stop"), ("Bright sun", "length")]:
            with self.subTest(content=content, finish=finish):
                with patch.object(try_adapters.urllib.request, "urlopen", return_value=response(content, finish)):
                    self.assertFalse(try_adapters.ask(try_adapters.payload("taste"), "k", 1)[0])

    def test_http_error_reports_status_without_service_body_or_key(self):
        os.environ["FIREWORKS_API_KEY"] = "test-key-value"
        error = urllib.error.HTTPError(try_adapters.ENDPOINT, 404, "nope", {}, io.BytesIO(b"service body"))
        out = io.StringIO()
        with patch.object(try_adapters.urllib.request, "urlopen", side_effect=error), contextlib.redirect_stdout(out):
            self.assertEqual(try_adapters.main(["--only", "taste"]), 1)
        self.assertIn("HTTP 404", out.getvalue())
        self.assertNotIn("service body", out.getvalue())
        self.assertNotIn("test-key-value", out.getvalue())


if __name__ == "__main__":
    unittest.main()
