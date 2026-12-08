"""Model-free test of the emotion predictor DATA pipeline: plan -> work (fake LLM backend, shards,
resume) -> build (filter, dedup, balance, split, reports). Stdlib only, a few seconds on a CPU.

    python -m unittest qwen_avatar.test_emo_pred_pipeline        (from src/niloys)
"""
import json
import random
import re
import shutil
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from qwen_avatar import emo_pred_build as B
from qwen_avatar import emo_pred_data as D
from qwen_avatar.emotion_text import LABELS, clause_prefixes

WORDS = ("apple river window garden yellow quiet music kitchen evening market ticket letter bridge cloud "
         "mountain coffee station pencil morning summer harbor lantern meadow violin forest island").split()


class FakeBackend:
    """Writes a valid JSON example for the target emotion; the 'judge' agrees except for every
    7th example (disagreement) and every 11th (unsure), so the build's filters are exercised."""
    name = "fake"

    def __init__(self):
        self.ids = [[i] for i in range(6)]

    def render(self, messages):
        return messages[-1]["content"]

    def generate(self, prompts, seeds, **_):
        out = []
        for p, s in zip(prompts, seeds):
            emo = re.search(r"Target emotion of Aiden's reply: (\w+)", p).group(1).lower()
            rnd = random.Random(s)
            words = " ".join(rnd.choice(WORDS) for _ in range(8))
            hist = []
            if "Earlier turns: none" not in p:
                hist = [{"user": "Earlier question about " + rnd.choice(WORDS) + ".",
                         "assistant": "Earlier answer about " + rnd.choice(WORDS) + "."}]
            item = {"situation": "test", "history": hist, "user": f"Tell me about the {rnd.choice(WORDS)} please.",
                    "response": f"This is a {emo} reply, {words}. It ends here with {rnd.choice(WORDS)}."}
            out.append("<think>\n\n</think>\n```json\n" + json.dumps(item) + "\n```")
        return out

    def option_probs(self, prompts):
        res = []
        for p in prompts:
            letters = dict(re.findall(r"^([A-F])\) (\w+) - ", p, flags=re.M))
            emo = re.search(r"This is a (\w+) reply", p).group(1)
            h = sum(map(ord, p)) % 77
            want = emo if h % 7 else ("happy" if emo != "happy" else "sad")
            conf = 0.5 if h % 11 == 0 else 0.9
            probs = [conf if letters[L] == want else (1 - conf) / 5 for L in "ABCDEF"]
            res.append((probs, 0.95))
        return res


def work_args(out, shard=0, n=1):
    return Namespace(out=str(out), round=0, shard=shard, num_shards=n, chunk=999, model="/models/Fake-LLM",
                     backend="auto", max_model_len=4096, gpu_mem=0.9, temperature=0.9, top_p=0.95,
                     max_tokens=300, seed=0)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="emo_pred_test_"))
        self._mb = D.make_backend
        D.make_backend = lambda *a, **k: FakeBackend()

    def tearDown(self):
        D.make_backend = self._mb
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_plan_is_deterministic_and_balanced(self):
        a = D.plan_jobs(0, {e: 5 for e in LABELS}, {e: 2 for e in LABELS})
        b = D.plan_jobs(0, {e: 5 for e in LABELS}, {e: 2 for e in LABELS})
        self.assertEqual(a, b)
        self.assertEqual(len(a), 42)
        self.assertEqual(len({j["id"] for j in a}), 42)
        self.assertTrue(all(j["domain"] in D.UNSEEN_DOMAINS for j in a if j["unseen"]))
        self.assertTrue(all(j["domain"] in D.DOMAINS for j in a if not j["unseen"]))
        self.assertFalse(set(D.DOMAINS) & set(D.UNSEEN_DOMAINS))
        for j in a[:12]:
            msgs = D.gen_messages(j)
            self.assertIn(j["emotion"].upper(), msgs[1]["content"])
        self.assertNotEqual([j["id"] for j in D.plan_jobs(1, {"happy": 3})][:1], [a[0]["id"]])

    def test_parse_and_validate(self):
        item, why = D.parse_generation('<think>x</think> ```json\n{"situation": "s", "history": [], '
                                       '"user": "My cat died today.", "response": "Oh, I’m so sorry."}\n```')
        self.assertIsNone(why)
        self.assertEqual(item["response"], "Oh, I'm so sorry.")           # typographic quotes normalised
        self.assertIsNone(D.validate_item(item))
        self.assertEqual(D.parse_generation("no json here")[1], "no_json")
        bad = dict(item, response="Sure <tool_call> here.")
        self.assertEqual(D.validate_item(bad), "format")
        self.assertEqual(D.validate_item(dict(item, response="*sighs* That is sad.")), "stage_or_ai")
        self.assertEqual(D.validate_item(dict(item, response="Yes")), "response_length")
        self.assertEqual(D.validate_item(item, {"history": 1}), "missing_history")

    def test_judge_orders_map_back_to_labels(self):
        item = {"history": [], "user": "u", "response": "This is a angry reply."}
        msgs = [D.judge_messages(item, o)[1]["content"] for o in D.JUDGE_ORDERS]
        for m, order in zip(msgs, D.JUDGE_ORDERS):
            letters = dict(re.findall(r"^([A-F])\) (\w+) - ", m, flags=re.M))
            self.assertEqual([letters[L] for L in "ABCDEF"], [LABELS[i] for i in order])
        jd = D.judge_items(FakeBackend(), [item])[0]
        self.assertEqual(max(range(6), key=lambda i: jd["probs"][i]), LABELS.index("angry"))
        self.assertAlmostEqual(sum(jd["probs"]), 1.0, places=3)

    def test_work_resume_and_build(self):
        D.cmd_plan(Namespace(out=str(self.dir), round=0, needs=json.dumps({e: 40 for e in LABELS}),
                             unseen_needs=json.dumps({e: 8 for e in LABELS}), chunk=50, force=False))
        n_jobs = len(D.read_jsonl(self.dir / "plan" / "r0.jsonl"))
        self.assertEqual(n_jobs, 288)
        for k in range(2):                                         # 2 "GPUs"
            D.cmd_work(work_args(self.dir, k, 2))
        chunks = sorted((self.dir / "gen" / "r0").glob("chunk_*.jsonl"))
        self.assertEqual(len(chunks), 6)                           # chunk size from the plan meta (50)
        chunks[3].unlink()                                         # lost chunk, resumed with 3 "GPUs"
        before = {p.name: p.stat().st_mtime_ns for p in chunks if p.exists()}
        for k in range(3):
            D.cmd_work(work_args(self.dir, k, 3))
        after = sorted((self.dir / "gen" / "r0").glob("chunk_*.jsonl"))
        self.assertEqual(len(after), 6)
        self.assertTrue(all(p.stat().st_mtime_ns == before[p.name] for p in after if p.name in before))
        recs = B.load_generated(self.dir)
        self.assertEqual(len(recs), n_jobs)
        self.assertEqual(len({r["id"] for r in recs}), n_jobs)

        rep = B.build(Namespace(out=str(self.dir), target=25, unseen_target=4, min_p=0.6, min_mass=0.3,
                                opener_cap=0.04, val_pct=10.0, test_pct=10.0, seed=0))
        self.assertEqual(rep["n_validation_errors"], 0)
        ds = self.dir / "dataset"
        rows = {s: D.read_jsonl(ds / f"{s}.jsonl") for s in B.SPLITS}
        ids = [r["id"] for s in rows for r in rows[s]]
        self.assertEqual(len(ids), len(set(ids)))                  # no example in two splits
        self.assertTrue(all(r["domain"] in D.UNSEEN_DOMAINS for r in rows["test_unseen"]))
        self.assertFalse(any(r["domain"] in D.UNSEEN_DOMAINS for s in ("train", "val", "test") for r in rows[s]))
        for e in LABELS:
            n_in = sum(r["emotion"] == e for s in ("train", "val", "test") for r in rows[s])
            self.assertLessEqual(n_in, 25)
            self.assertGreater(n_in, 15)
        for r in rows["train"][:20]:                               # the judge filters worked
            self.assertEqual(max(range(6), key=lambda i: r["judge_probs"][i]), r["label"])
            self.assertGreaterEqual(r["judge_probs"][r["label"]], 0.6)
            self.assertEqual(clause_prefixes(r["response"])[-1], " ".join(r["clauses"]))
        f = rep["funnel"]
        self.assertTrue(any(f[e].get("drop_judge_disagrees", 0) for e in LABELS), f)
        meta = json.loads((ds / "meta.json").read_text())
        self.assertEqual(meta["labels"], list(LABELS))
        deficits = json.loads((self.dir / "deficits.json").read_text())
        self.assertIn("complete", deficits)
        self.assertTrue((self.dir / "reports" / "report.md").exists())


if __name__ == "__main__":
    unittest.main()
