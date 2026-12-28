"""The walkthrough notebook runs offline: no API key, no paid calls, paid flags off."""

import contextlib
import io
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent.parent
NOTEBOOK = HERE / "rag_distill_walkthrough.ipynb"


def code_cells():
    nb = json.loads(NOTEBOOK.read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


class NotebookTests(unittest.TestCase):
    def test_paid_flags_default_off(self):
        source = "\n".join(code_cells())
        flags = re.findall(r"^(RUN_\w+) = (\w+)", source, re.M)
        self.assertEqual({f for f, _ in flags}, {"RUN_PAID_DATA", "RUN_TRAINING"})
        self.assertTrue(all(v == "False" for _, v in flags), flags)

    def test_runs_offline_without_a_key(self):
        env = {k: v for k, v in os.environ.items() if k != "FIREWORKS_API_KEY"}
        cwd = os.getcwd()
        out = io.StringIO()
        calls = []
        real_run = subprocess.run

        def recording_run(args, *a, **kw):
            calls.append(list(args))
            return real_run(args, *a, **kw)

        try:
            os.chdir(HERE)
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(subprocess, "run", recording_run),
                contextlib.redirect_stdout(out),
            ):
                ns = {"__name__": "__main__"}
                for i, cell in enumerate(code_cells(), 1):
                    exec(compile(cell, f"<cell {i}>", "exec"), ns)
        finally:
            os.chdir(cwd)
        text = out.getvalue()
        self.assertIn("Skipped. Set RUN_PAID_DATA = True", text)
        self.assertEqual([c[1] for c in calls], ["gen_docs.py", "gen_questions.py"])
        self.assertFalse(
            [c for c in calls if "--yes" in c], "a paid command was started"
        )


    def run_eval_cell(self, run_names):
        """Run the dev-scoring cell against a temporary data folder; return the score.py calls and the output."""
        cells = code_cells()
        cell = next(c for c in cells if "both_seeds" in c)
        calls, out = [], io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            dev = Path(tmp) / "data/outputs/dev"
            dev.mkdir(parents=True)
            for name in run_names:
                (dev / f"{name}.jsonl").write_text("")
            ns = {"HERE": Path(tmp), "run": lambda *args: calls.append(list(args))}
            with contextlib.redirect_stdout(out):
                exec(compile(cell, "<eval cell>", "exec"), ns)
        return calls, out.getvalue()

    def test_eval_cell_waits_for_two_seeds(self):
        calls, text = self.run_eval_cell(["tuned-s1", "base-s1", "base-s2"])
        self.assertEqual(calls, [])
        self.assertIn("Waiting for 2 seeds", text)

    def test_eval_cell_names_an_incomplete_teacher(self):
        calls, text = self.run_eval_cell(["tuned-s1", "tuned-s2", "base-s1", "base-s2", "teacher-s1"])
        self.assertEqual(calls, [["score.py", "tuned", "--vs", "base"]])
        self.assertIn("Teacher runs are incomplete", text)

    def test_eval_cell_scores_a_complete_teacher(self):
        runs = ["tuned-s1", "tuned-s2", "base-s1", "base-s2", "teacher-s1", "teacher-s2"]
        calls, text = self.run_eval_cell(runs)
        self.assertEqual(calls, [["score.py", "tuned", "teacher", "--vs", "base"]])
        self.assertNotIn("incomplete", text)

if __name__ == "__main__":
    unittest.main()
