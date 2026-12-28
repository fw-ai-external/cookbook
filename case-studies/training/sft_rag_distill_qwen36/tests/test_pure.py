"""Offline checks for the study's pure functions. Run from the study folder:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common  # noqa: E402
import filter as filter_mod  # noqa: E402
import gen_docs  # noqa: E402
import judge as judge_mod  # noqa: E402
import teacher as teacher_mod  # noqa: E402
from build_prompts import select_docs  # noqa: E402
from common import STANDARD_SYSTEM, build_messages, estimate_usd, leak_metrics, pick_format, with_reasoning  # noqa: E402
from filter import best_candidate, candidates, parse_scores, passes, review_key  # noqa: E402
from judge import judgment_key  # noqa: E402
from score import find_runs, is_win, load_family, main as score_main, paired_bootstrap  # noqa: E402
from teacher import sample_key  # noqa: E402
from topics import DEV, N_DOCS, SPLIT, TEST, TRAIN  # noqa: E402


class PromptBuilderTest(unittest.TestCase):
    def test_standard_format_is_deterministic(self):
        msgs = build_messages("質問です", ["doc A", "doc B"], "standard")
        self.assertEqual([m["role"] for m in msgs], ["system", "user"])
        self.assertEqual(msgs[0]["content"], STANDARD_SYSTEM)
        self.assertIn('<document id="2">\ndoc B\n</document>', msgs[1]["content"])
        self.assertTrue(msgs[1]["content"].endswith("# 質問\n質問です"))

    def test_every_format_keeps_question_and_docs(self):
        for fmt in ("standard", "minimal", "varied"):
            for seed in range(20):
                msgs = build_messages("Q-TEXT", ["DOC-ONE", "DOC-TWO"], fmt, random.Random(seed))
                user = msgs[-1]["content"]
                self.assertEqual(msgs[-1]["role"], "user")
                for needle in ("Q-TEXT", "DOC-ONE", "DOC-TWO"):
                    self.assertIn(needle, user)

    def test_non_standard_format_needs_rng_and_unknown_format_fails(self):
        with self.assertRaises(ValueError):
            build_messages("q", ["d"], "minimal")
        with self.assertRaises(ValueError):
            build_messages("q", ["d"], "nope", random.Random(0))

    def test_format_mix(self):
        rng = random.Random(0)
        counts = {}
        for _ in range(4000):
            f = pick_format(rng)
            counts[f] = counts.get(f, 0) + 1
        self.assertAlmostEqual(counts["standard"] / 4000, 0.40, delta=0.03)

    def test_select_docs_mixes_relevant_and_distractors(self):
        pool = [t[0] for t in TRAIN]
        for seed in range(50):
            refs = select_docs(random.Random(seed), pool[0], "en", pool)
            topics = [t for t, _ in refs]
            self.assertIn(pool[0], topics)
            self.assertTrue(any(t != pool[0] for t in topics))
            self.assertTrue(all(t in pool for t in topics))
            self.assertTrue(all(0 <= k < N_DOCS["en"] for _, k in refs))
            self.assertEqual(len(refs), len(set(refs)))

    def test_long_prompt_has_all_relevant_docs(self):
        pool = [t[0] for t in TRAIN]
        refs = select_docs(random.Random(1), pool[3], "ja", pool, long=True)
        self.assertTrue(14 <= len(refs) <= 20)
        self.assertEqual({k for t, k in refs if t == pool[3]}, set(range(N_DOCS["ja"])))

    def test_splits_do_not_overlap(self):
        ids = [t[0] for t in TRAIN + DEV + TEST]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(SPLIT), len(ids))


class FilterTest(unittest.TestCase):
    def test_passes(self):
        self.assertTrue(passes({"faithfulness": 9, "overall": 8, "problems": []}))
        self.assertFalse(passes({"faithfulness": 8, "overall": 9, "problems": []}))
        self.assertFalse(passes({"faithfulness": 10, "overall": 9, "problems": [{"type": "unfaithful"}]}))
        self.assertFalse(passes({"faithfulness": "n/a", "overall": 9}))
        self.assertFalse(passes(None))

    def test_best_candidate_ignores_naturalness(self):
        scores = {
            "t1": {"faithfulness": 9, "completeness": 9, "naturalness": 10, "overall": 9, "problems": []},
            "t2": {"faithfulness": 10, "completeness": 7, "naturalness": 6, "overall": 8, "problems": []},
            "t3": {"faithfulness": 10, "completeness": 9, "naturalness": 5, "overall": 9,
                   "problems": [{"type": "unfaithful"}]},
        }
        self.assertEqual(best_candidate(scores), "t2")
        self.assertIsNone(best_candidate({"t1": {"faithfulness": 7, "overall": 9}}))

    def test_leak_metrics(self):
        self.assertEqual(leak_metrics("eGFRが30未満ではHbA1cを確認します。")["en_words"], 0)
        self.assertEqual(leak_metrics("用量はthe same as beforeです。")["en_words"], 2)
        self.assertGreater(leak_metrics("这个药物")["other_script"], 0)


class BootstrapTest(unittest.TestCase):
    def test_interval_brackets_the_mean(self):
        rng = random.Random(3)
        diffs = [0.3 + rng.uniform(-0.5, 0.5) for _ in range(60)]
        gain, lo, hi = paired_bootstrap(diffs)
        self.assertLess(lo, gain)
        self.assertLess(gain, hi)
        self.assertTrue(is_win(gain, lo))

    def test_zero_effect_is_not_a_win(self):
        diffs = [0.5, -0.5] * 30
        gain, lo, _ = paired_bootstrap(diffs)
        self.assertAlmostEqual(gain, 0.0)
        self.assertFalse(is_win(gain, lo))

    def test_small_gain_is_not_a_win(self):
        self.assertFalse(is_win(0.10, 0.02))
        self.assertTrue(is_win(0.15, 0.01))

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            paired_bootstrap([])



class CommonTest(unittest.TestCase):
    def test_unknown_model_has_no_estimate(self):
        self.assertIsNone(estimate_usd("accounts/me/models/x#accounts/me/deployments/y", 1e6, 1e6))
        self.assertGreater(estimate_usd("accounts/fireworks/models/kimi-k3", 1e6, 1e6), 0)

    def test_reasoning_default_omits_the_field(self):
        self.assertNotIn("reasoning_effort", with_reasoning({}, "default"))
        self.assertEqual(with_reasoning({}, "low")["reasoning_effort"], "low")

    def test_no_sleep_after_last_attempt(self):
        err = common.urllib.error.URLError("down")
        with mock.patch.object(common.urllib.request, "urlopen", side_effect=err), \
                mock.patch.object(common.time, "sleep") as sleep, mock.patch.dict("os.environ", {"FIREWORKS_API_KEY": "k"}):
            with self.assertRaises(RuntimeError):
                common.chat({}, tries=3)
        self.assertEqual(sleep.call_count, 2)

    def test_one_json_object_with_prose_is_parsed(self):
        self.assertEqual(common.parse_json_object('Here it is: {"a": {"b": 2}} done'), {"a": {"b": 2}})
        self.assertEqual(common.parse_json_object('note {not json} {"ok": true}'), {"ok": True})

    def test_two_json_objects_are_an_error(self):
        for reply in ('Example: {"overall": 1} then the real one {"overall": 8}', '{"a": 1} {"b": 2}'):
            with self.assertRaises(ValueError):
                common.parse_json_object(reply)

    def test_non_text_reply_is_a_value_error(self):
        for content in (None, [{"type": "text", "text": "{}"}]):
            with self.assertRaises(ValueError):
                common.parse_json_object(content)

    def test_base_url_is_read_at_call_time(self):
        with mock.patch.dict("os.environ", {"FIREWORKS_BASE_URL": "http://localhost:9/"}):
            self.assertEqual(common.api_url(), "http://localhost:9/inference/v1/chat/completions")

    def test_overall_score_must_be_between_1_and_10(self):
        self.assertEqual(common.overall_score({"overall": "8"}), 8.0)
        for bad in ("NaN", "Infinity", 0, 11, None, "x"):
            with self.assertRaises(ValueError):
                common.overall_score({"overall": bad})
        with self.assertRaises(ValueError):
            common.overall_score({})


class GenDocsTest(unittest.TestCase):
    def test_empty_reply_writes_no_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            reply = {"choices": [{"message": {"content": "  "}}], "usage": {}}
            with mock.patch.object(gen_docs, "chat", return_value=reply), \
                    mock.patch.object(gen_docs, "DATA", Path(tmp)):
                _, error, _ = gen_docs.write_doc(("t1", "en", 0, "prompt"), "m")
                self.assertIn("empty", error)
                self.assertFalse(gen_docs.doc_path("t1", "en", 0).exists())


class CacheKeyTest(unittest.TestCase):
    PROMPTS = {"p1": {"messages": [{"role": "user", "content": "v1"}]}}

    def teacher_row(self, messages, k=1, content="回答" * 200):
        return {"pid": "p1", "k": k, "model": "m", "key": sample_key("m", messages, k), "content": content, "finish": "stop"}

    def test_samples_of_an_edited_prompt_are_ignored(self):
        old = [{"role": "user", "content": "v0"}]
        rows = [self.teacher_row(old), self.teacher_row(self.PROMPTS["p1"]["messages"], k=2)]
        self.assertEqual(set(candidates(self.PROMPTS, rows)["p1"]), {"t2"})

    def test_new_candidate_makes_the_review_pending(self):
        prompt = self.PROMPTS["p1"]
        self.assertNotEqual(review_key("j", prompt, {"t1": "a"}), review_key("j", prompt, {"t1": "a", "t2": "b"}))

    def test_reply_without_known_labels_is_an_error(self):
        with self.assertRaises(ValueError):
            parse_scores({"X": {"faithfulness": 9}}, {"A": "t1"})
        self.assertEqual(parse_scores({"A": {"faithfulness": 9}}, {"A": "t1"}), {"t1": {"faithfulness": 9}})


class PaidLoopTest(unittest.TestCase):
    """judge.py, filter.py and teacher.py record bad replies as error rows and exit non-zero."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name)
        self.prompts = [{"pid": "p1", "fmt": "standard", "lang": "en", "len": "normal",
                         "messages": [{"role": "user", "content": "q"}]}]
        (self.data / "train_prompts.jsonl").write_text("".join(json.dumps(p) + "\n" for p in self.prompts))
        self.env = mock.patch.dict("os.environ", {"FIREWORKS_API_KEY": "k"})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_judge_rejects_nan_overall(self):
        items = [{"id": "i1", "messages": [{"role": "user", "content": "q"}]}]
        (self.data / "dev_items.jsonl").write_text(json.dumps(items[0]) + "\n")
        (self.data / "outputs/dev").mkdir(parents=True)
        (self.data / "outputs/dev/t-s1.jsonl").write_text(json.dumps({"id": "i1", "content": "回答"}) + "\n")
        reply = {"choices": [{"message": {"content": '{"overall": "NaN"}'}}], "usage": {}}
        with mock.patch.object(judge_mod, "DATA", self.data), mock.patch.object(judge_mod, "chat", return_value=reply), \
                mock.patch("sys.argv", ["judge.py", "t-s1", "--judges", "a/j1", "--yes"]):
            with self.assertRaises(SystemExit) as ctx:
                judge_mod.main()
        self.assertIn("1 judgments failed", str(ctx.exception))
        rows = common.read_jsonl(self.data / "judge/dev/t-s1.j1.jsonl")
        self.assertIn("error", rows[0])

    def test_filter_judge_exits_non_zero_on_a_null_reply(self):
        teacher_rows = [{"pid": "p1", "k": 1, "model": "m", "key": sample_key("m", self.prompts[0]["messages"], 1),
                         "content": "回答" * 200, "finish": "stop"}]
        reply = {"choices": [{"message": {"content": None}}], "usage": {}}
        scores = self.data / "filter_scores.jsonl"
        with mock.patch.object(filter_mod, "DATA", self.data), mock.patch.object(filter_mod, "SCORES", scores), \
                mock.patch.object(filter_mod, "candidates", return_value={"p1": {"t1": teacher_rows[0]["content"]}}), \
                mock.patch.object(filter_mod, "chat", return_value=reply), \
                mock.patch("sys.argv", ["filter.py", "judge", "--model", "a/m", "--yes"]):
            with self.assertRaises(SystemExit) as ctx:
                filter_mod.main()
        self.assertIn("1 reviews failed", str(ctx.exception))
        self.assertIn("error", common.read_jsonl(scores)[0])

    def test_teacher_exits_non_zero_on_a_failed_sample(self):
        out = self.data / "teacher.jsonl"
        with mock.patch.object(teacher_mod, "DATA", self.data), mock.patch.object(teacher_mod, "OUT", out), \
                mock.patch.object(teacher_mod, "chat", side_effect=RuntimeError("HTTP 500")), \
                mock.patch("sys.argv", ["teacher.py", "--model", "a/m", "--samples", "1", "--yes"]):
            with self.assertRaises(SystemExit) as ctx:
                teacher_mod.main()
        self.assertIn("1 teacher samples failed", str(ctx.exception))


class ScoreLoadingTest(unittest.TestCase):
    JUDGES = ["a/j1", "a/j2"]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name)
        self.items = [{"id": f"i{n}", "messages": [{"role": "user", "content": f"q{n}"}]} for n in range(3)]
        self.write(self.data / "dev_items.jsonl", self.items)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    def add_run(self, run, overall, judged=None, judges=None):
        answers = {it["id"]: f"answer {run} {it['id']}" for it in self.items}
        self.write(self.data / "outputs/dev" / f"{run}.jsonl", [{"id": i, "content": a} for i, a in answers.items()])
        for j in judges or self.JUDGES:
            ids = judged if judged is not None else list(answers)
            byid = {it["id"]: it for it in self.items}
            rows = [{"id": i, "key": judgment_key(j, byid[i], answers[i]), "scores": {"overall": overall}} for i in ids]
            self.write(self.data / "judge/dev" / f"{run}.{j.split('/')[-1]}.jsonl", rows)

    def test_family_matches_seed_runs_only(self):
        self.add_run("tuned-s1", 8)
        self.add_run("tuned-short-s1", 2)
        self.assertEqual(find_runs(self.data / "outputs/dev", "tuned"), ["tuned-s1"])
        d = load_family("tuned", "dev", self.JUDGES, self.data)
        self.assertEqual(d["missing"], [])
        self.assertEqual({v["a/j1"] for v in d["items"].values()}, {8.0})

    def test_unjudged_items_make_the_family_incomplete(self):
        self.add_run("tuned-s1", 9, judged=["i0"])
        self.assertTrue(load_family("tuned", "dev", self.JUDGES, self.data)["missing"])

    def test_missing_judge_file_is_named(self):
        self.add_run("tuned-s1", 9, judges=["a/j1"])
        missing = load_family("tuned", "dev", self.JUDGES, self.data)["missing"]
        self.assertTrue(any("tuned-s1.j2.jsonl does not exist" in m for m in missing))

    def test_stale_judgment_is_ignored(self):
        self.add_run("tuned-s1", 9)
        self.write(self.data / "outputs/dev/tuned-s1.jsonl", [{"id": it["id"], "content": "regenerated"} for it in self.items])
        self.assertTrue(load_family("tuned", "dev", self.JUDGES, self.data)["missing"])

    def test_invalid_saved_judgment_is_judged_again(self):
        self.assertTrue(judge_mod.has_valid_overall({"scores": {"overall": 7}}))
        for row in ({"scores": {"overall": "NaN"}}, {"scores": {}}, {"error": "x"}, {"scores": None}):
            self.assertFalse(judge_mod.has_valid_overall(row))

    def test_judgment_key_ignores_think_blocks(self):
        item = self.items[0]
        self.assertEqual(judgment_key("j", item, "<think>a</think>回答"), judgment_key("j", item, "<think>b</think>回答"))
        self.assertNotEqual(judgment_key("j", item, "回答"), judgment_key("j", item, "別の回答"))

    def test_missing_incumbent_exits_with_its_name(self):
        self.add_run("tuned-s1", 9)
        with self.assertRaises(SystemExit) as ctx:
            score_main(["tuned", "--vs", "base", "--judges", *self.JUDGES, "--data-dir", str(self.data)])
        self.assertIn("base", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
