"""Offline checks: a judge that fails must never be scored as a good page."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import httpx

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import factcheck
import judge_design
import reward


class RewardFailureTests(unittest.TestCase):
    def test_missing_reference_fails_before_rendering(self):
        with tempfile.TemporaryDirectory() as d, patch.object(reward.subprocess, "run") as render:
            with self.assertRaisesRegex(ValueError, "reference screenshot"):
                reward.score("page", {}, Path(d), Path(d))
            render.assert_not_called()

    def test_factcheck_failure_never_earns_perfect_fidelity(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "render").mkdir()
            record = {"rendered": True, "checks": {"viewports": {"1440": {"text": "A real page " * 10}}}}
            (root / "render/record.json").write_text(json.dumps(record))
            with patch.object(reward.subprocess, "run"), patch.object(reward.factcheck, "check", return_value={"error": "unparseable"}):
                result = reward.score("page", {}, root / "brief.json", None, workdir=root)
        self.assertTrue(result["judge_error"])
        self.assertEqual(result["fidelity"], 0)
        self.assertEqual(result["reward"], 0)

    def test_permanent_judge_errors_raise_without_retry(self):
        def reject(request):
            return httpx.Response(401, request=request)
        with tempfile.TemporaryDirectory() as d:
            for side in ("a", "b"):
                (Path(d) / side / "shots").mkdir(parents=True)
                for size in (390, 1440):
                    (Path(d) / side / f"shots/{size}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            with httpx.Client(transport=httpx.MockTransport(reject)) as client, patch.dict("os.environ", {"FIREWORKS_API_KEY": "test"}):
                with patch.object(factcheck.time, "sleep", side_effect=AssertionError("retry")):
                    with self.assertRaises(httpx.HTTPStatusError):
                        factcheck.check(client, {}, "hello")
                with patch.object(judge_design.time, "sleep", side_effect=AssertionError("retry")):
                    with self.assertRaises(httpx.HTTPStatusError):
                        judge_design.compare(client, {"brief": "b"}, Path(d) / "a", Path(d) / "b")


if __name__ == "__main__":
    unittest.main()
