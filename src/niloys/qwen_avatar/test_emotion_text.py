"""Torch-free tests of the emotion predictor's text side and the automatic-emotion controller.

    python -m unittest qwen_avatar.test_emotion_text        (from src/niloys; numpy only)
"""
import ast
import json
import re
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from qwen_avatar import emotion_text as ET
from qwen_avatar import timeline as TL
from qwen_avatar.emotion_auto import AutoEmotion
from qwen_avatar.service import AvatarService

HERE = Path(__file__).resolve().parent
LIVE = HERE.parents[2] / "integration" / "qwen_duplex" / "live_session.py"


def _defs(path, names):
    """name -> ast.dump of the top-level def/class/assignment, docstrings removed."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        name = getattr(node, "name", None)
        if name is None and isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if name not in names:
            continue
        for n in ast.walk(node):
            body = getattr(n, "body", None)
            if (isinstance(body, list) and body and isinstance(body[0], ast.Expr)
                    and isinstance(getattr(body[0], "value", None), ast.Constant)
                    and isinstance(body[0].value.value, str)):
                n.body = body[1:] or [ast.Pass()]
        if isinstance(node, ast.ClassDef):                # per method: extra live methods are fine
            for m in node.body:
                if isinstance(m, ast.FunctionDef):
                    out[f"{name}.{m.name}"] = ast.dump(m, include_attributes=False)
            out[name] = "class"
        else:
            out[name] = ast.dump(node, include_attributes=False)
    return out


class LabelTests(unittest.TestCase):
    def test_labels_match_the_emotion_adapter(self):
        tree = ast.parse((HERE / "emotion.py").read_text(encoding="utf-8"))
        names = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "EMOTION_NAMES":
                names = ast.literal_eval(node.value)
        self.assertIsNotNone(names)
        self.assertEqual(tuple(names[i] for i in range(len(names))), ET.LABELS)

    def test_aliases(self):
        self.assertEqual(ET.label_name("joy"), "happy")
        self.assertEqual(ET.label_name("Sadness"), "sad")
        self.assertEqual(ET.label_name(3), "angry")
        with self.assertRaises(Exception):
            ET.label_name("fear")


class ClauseTests(unittest.TestCase):
    def test_same_code_as_the_live_session(self):
        if not LIVE.is_file():
            self.skipTest(f"{LIVE} not found")
        names = {"lead_cut", "split_lead", "PublicSpeech", "FUNCTION_WORDS"}
        a, b = _defs(HERE / "emotion_text.py", names), _defs(LIVE, names)
        self.assertTrue(names <= set(a))
        self.assertIn("PublicSpeech.feed", a)
        for n in a:
            self.assertEqual(a[n], b.get(n), f"{n} differs from live_session.py: re-copy it")
        src = LIVE.read_text(encoding="utf-8")
        self.assertIn("LEAD_WORDS = int(os.environ.get('AIDEN_LEAD_WORDS', '6'))", src)
        self.assertEqual(ET.LEAD_WORDS, 6)
        self.assertIn("split_lead(text, LEAD_WORDS + 3 if LEAD_WORDS else 8)", src)

    def test_clauses_rebuild_the_reply(self):
        for reply in ["Oh no, I'm so sorry to hear about your dog. He was lucky to have you. Take your time.",
                      "That's fantastic news, congratulations! All that prep paid off.",
                      "Spain won it.",
                      "Wait, what? A twin you never knew existed? That's incredible!"]:
            cl = ET.speech_clauses(reply)
            self.assertTrue(cl)
            self.assertEqual(re.sub(r"\s+", " ", " ".join(cl)), reply)
            pre = ET.clause_prefixes(reply)
            self.assertEqual(len(pre), len(cl))
            self.assertEqual(pre[-1], " ".join(cl))

    def test_first_sentence_is_split(self):
        cl = ET.speech_clauses("I am really so very sorry that your little dog passed away this morning. Rest now.")
        self.assertGreaterEqual(len(cl), 3)
        self.assertLessEqual(len(cl[0].split()), 9)

    def test_code_phrases(self):
        self.assertTrue(ET.is_code_phrase("I’ll check the web."))
        self.assertTrue(ET.is_code_phrase("I'll check the web."))
        self.assertTrue(ET.is_code_phrase("Here’s what I found: the rate is 122 taka."))
        self.assertTrue(ET.is_code_phrase("This is a demo forecast, not live weather."))
        self.assertFalse(ET.is_code_phrase("I'll check on that for you, how exciting!"))

    def test_model_inputs(self):
        a, b = ET.model_inputs("Sorry to hear that.", "My cat died.", "Hello!")
        self.assertEqual(a, "Sorry to hear that.")
        self.assertEqual(b, "User: My cat died. | Aiden before: Hello!")
        self.assertEqual(ET.model_inputs("Hi.")[1], "User: …")
        a, b = ET.model_inputs("word " * 300, "u " * 400)
        self.assertLessEqual(len(a), ET.MAX_RESPONSE_CHARS + 1)
        self.assertLessEqual(len(b), len("User: ") + ET.MAX_USER_CHARS + 1)
        self.assertTrue(a.endswith("…") and b.startswith("User: …"))


def P(**kw):
    p = np.full(6, 0.02, np.float32)
    for k, v in kw.items():
        p[ET.LABEL_INDEX[k]] = v
    return p


class DeciderTests(unittest.TestCase):
    def test_first_low_confidence_is_neutral(self):
        d = ET.EmotionDecider(min_conf=0.5)
        self.assertEqual(d.update(P(sad=0.4, happy=0.35))["emotion"], "neutral")

    def test_hysteresis(self):
        d = ET.EmotionDecider(min_conf=0.5, switch_conf=0.65, margin=0.2)
        self.assertEqual(d.update(P(sad=0.8))["emotion"], "sad")
        r = d.update(P(happy=0.6, sad=0.3))                 # not confident enough to switch
        self.assertEqual((r["emotion"], r["reason"], r["changed"]), ("sad", "hold", False))
        r = d.update(P(happy=0.7, sad=0.55))                # confident but no margin
        self.assertEqual(r["emotion"], "sad")
        r = d.update(P(happy=0.85, sad=0.05))
        self.assertEqual((r["emotion"], r["reason"], r["changed"]), ("happy", "switch", True))
        d.reset()
        self.assertEqual(d.update(P(angry=0.9))["reason"], "first")


class FakePredictor:
    decision = {"min_conf": 0.5, "switch_conf": 0.65, "margin": 0.2}

    def __init__(self, table):
        self.table, self.calls = table, []

    def predict(self, reply, user="", prev=""):
        self.calls.append((reply, user, prev))
        last = re.split(r"(?<=[.!?])\s+", reply.strip())[-1]        # the newest sentence decides
        for key, probs in self.table:
            if key == "*" or key in last:
                return probs
        return P(neutral=0.9)


def tag(epoch, seq, first=True):
    return TL.Tag(epoch, seq, TL.FLAG_SPEECH | (TL.FLAG_FIRST if first else 0))


class AutoTests(unittest.TestCase):
    def make(self, table, **kw):
        sets, notes = [], []
        pred = FakePredictor(table)
        a = AutoEmotion(pred, set_emotion=sets.append, notify=notes.append, initial="neutral",
                        start=False, **kw)
        return a, pred, sets, notes

    def test_emotion_switches_when_its_clause_starts(self):
        a, pred, sets, notes = self.make([("sorry", P(sad=0.9))])
        d = a.handle_text({"epoch": 1, "seq": 1, "text": "Oh, I'm so sorry.", "user": "My dog died.",
                           "prev": "Hi!"})
        self.assertEqual(d["emotion"], "sad")
        self.assertEqual(pred.calls[0], ("Oh, I'm so sorry.", "My dog died.", "Hi!"))
        self.assertEqual(sets, [])                         # nothing before its audio
        a.on_step((TL.SILENT, TL.SILENT), now=0.0)
        self.assertEqual(sets, [])
        a.on_step((tag(1, 1), tag(1, 1, False)), now=0.1)
        self.assertEqual(sets, ["sad"])
        self.assertEqual(notes[0]["type"], "emotion_auto")
        self.assertEqual((notes[0]["epoch"], notes[0]["seq"], notes[0]["late"]), (1, 1, False))

    def test_cumulative_text_and_context(self):
        a, pred, sets, _ = self.make([])
        a.handle_text({"epoch": 2, "seq": 1, "text": "Well,", "user": "u", "prev": "p"})
        a.handle_text({"epoch": 2, "seq": 2, "text": "that is fine."})
        self.assertEqual(pred.calls[-1], ("Well, that is fine.", "u", "p"))

    def test_late_prediction_applies_at_once(self):
        a, _, sets, notes = self.make([("great", P(happy=0.9))])
        a.on_step((tag(3, 1), tag(3, 1, False)), now=0.0)
        a.handle_text({"epoch": 3, "seq": 1, "text": "That's great."})
        self.assertEqual(sets, ["happy"])
        self.assertTrue(notes[-1]["late"])
        self.assertEqual(a.stats["late"], 1)

    def test_code_phrase_keeps_the_emotion(self):
        a, pred, sets, _ = self.make([("*", P(angry=0.95))])
        self.assertIsNone(a.handle_text({"epoch": 1, "seq": 1, "text": "I’ll check the web."}))
        self.assertIsNone(a.handle_text({"epoch": 1, "seq": 2, "text": "Okay then.", "code": True}))
        a.on_step((tag(1, 1), tag(1, 2)), now=0.0)
        self.assertEqual((sets, pred.calls), ([], []))

    def test_hysteresis_within_a_reply_and_reset_between_replies(self):
        a, _, sets, _ = self.make([("bad", P(sad=0.8)), ("bright", P(happy=0.6, sad=0.3)),
                                   ("great", P(happy=0.9))])
        a.handle_text({"epoch": 1, "seq": 1, "text": "That's bad."})
        a.handle_text({"epoch": 1, "seq": 2, "text": "On the bright side."})
        a.on_step((tag(1, 1), tag(1, 1, False)), now=0.0)
        a.on_step((tag(1, 2), tag(1, 2, False)), now=0.1)
        self.assertEqual(sets, ["sad"])                    # held: 0.6 < switch_conf
        a.handle_text({"epoch": 2, "seq": 1, "text": "That's great."})
        a.on_step((tag(2, 1), tag(2, 1, False)), now=0.2)
        self.assertEqual(sets, ["sad", "happy"])           # new reply, new decider

    def test_same_emotion_is_not_reapplied(self):
        a, _, sets, _ = self.make([("*", P(sad=0.9))])
        for s in (1, 2):
            a.handle_text({"epoch": 1, "seq": s, "text": f"Sorry {s}."})
            a.on_step((tag(1, s), tag(1, s, False)), now=0.1 * s)
        self.assertEqual(sets, ["sad"])

    def test_rest_after_silence(self):
        a, _, sets, _ = self.make([("*", P(happy=0.9))], rest_s=2.0)
        a.handle_text({"epoch": 1, "seq": 1, "text": "Yay."})
        a.on_step((tag(1, 1), tag(1, 1, False)), now=10.0)
        a.on_step((TL.SILENT, TL.SILENT), now=11.0)
        self.assertEqual(sets, ["happy"])
        a.on_step((TL.SILENT, TL.SILENT), now=12.1)
        self.assertEqual(sets, ["happy", "neutral"])
        a.on_step((TL.SILENT, TL.SILENT), now=20.0)
        self.assertEqual(sets, ["happy", "neutral"])

    def test_neutral_maps_to_none(self):
        a, _, sets, _ = self.make([("*", P(neutral=0.9))], neutral="none")
        a.handle_text({"epoch": 1, "seq": 1, "text": "It closes at nine."})
        a.on_step((tag(1, 1),), now=0.0)
        self.assertEqual(sets, ["none"])

    def test_cancel_drops_pending_decisions(self):
        a, _, sets, _ = self.make([("*", P(angry=0.9))])
        a.handle_text({"epoch": 4, "seq": 1, "text": "Unacceptable."})
        a.on_cancel(4)
        a.on_step((tag(4, 1),), now=0.0)
        self.assertIsNone(a.handle_text({"epoch": 4, "seq": 2, "text": "Really."}))
        self.assertEqual(sets, [])
        a.reset()                                          # new session: epochs restart
        a.handle_text({"epoch": 1, "seq": 1, "text": "Outrageous."})
        a.on_step((tag(1, 1),), now=0.1)
        self.assertEqual(sets, ["angry"])

    def test_manual_pause_and_resume(self):
        a, _, sets, _ = self.make([("*", P(sad=0.9))])
        a.pause()
        self.assertIsNone(a.handle_text({"epoch": 1, "seq": 1, "text": "Sorry."}))
        a.on_step((tag(1, 1),), now=0.0)
        self.assertEqual(sets, [])
        a.set_enabled(True)
        a.handle_text({"epoch": 1, "seq": 2, "text": "So sorry."})
        a.on_step((tag(1, 2),), now=0.1)
        self.assertEqual(sets, ["sad"])
        self.assertTrue(a.info()["active"])

    def test_thresholds_from_the_pack_unless_given(self):
        a, *_ = self.make([])
        self.assertEqual(a.decision, {"min_conf": 0.5, "switch_conf": 0.65, "margin": 0.2})
        b, *_ = self.make([], min_conf=0.7)
        self.assertEqual(b.decision["min_conf"], 0.7)


class FakeEmoEngine:
    L = 2
    device = SimpleNamespace(type="cpu")
    gain = 1.0

    def __init__(self):
        self.calls, self.sets, self.emo = 0, [], "neutral"

    def reset(self):
        pass

    def step(self, pcm):
        self.calls += 1
        return self.calls

    def force_blend(self):
        pass

    def render(self, motion):
        return np.zeros((2, 1, 1, 3), np.uint8)

    def set_emotion(self, emotion=None, cfg=None, strength=None, offset=None, clamp=None, blend=True):
        # same signature as AudioMotionEngine.set_emotion (AvatarService.set_emotion passes clamp=)
        self.sets.append((self.calls, emotion))           # applied before step number calls+1
        if emotion is not None:
            self.emo = emotion
        return {"emotion": self.emo}

    def emotion_info(self):
        return {"emotion": self.emo}


class ServiceAutoTests(unittest.TestCase):
    def make(self):
        args = SimpleNamespace(max_queue_s=60, lead_steps=1, jpeg_quality=80, max_out_steps=10, report_s=60)
        eng = FakeEmoEngine()
        svc = AvatarService(args, engine=eng)
        svc.jpeg = lambda rgb: b"x"
        svc.pacer = TL.Pacer(lead=10_000)                  # never waits
        pred = FakePredictor([("sorry", P(sad=0.9)), ("great", P(happy=0.9))])
        svc.auto = AutoEmotion(pred, set_emotion=svc._auto_set, notify=None, initial="neutral", start=False)
        svc.attach(object())
        svc.set_viewer(True)
        return svc, eng

    def test_switch_happens_on_the_step_its_clause_enters(self):
        svc, eng = self.make()
        svc.auto.handle_text({"epoch": 1, "seq": 1, "text": "I'm so sorry."})
        svc.auto.handle_text({"epoch": 1, "seq": 2, "text": "That is great though!"})
        svc.on_speech(TL.pack_speech(1, 1, np.ones(1920 * 3, np.int16)))     # 3 steps
        svc.on_speech(TL.pack_speech(1, 2, np.ones(1920 * 2, np.int16)))
        for _ in range(4):
            svc._producer_tick()
        # clause 1 enters with step 1, clause 2 with step 4 (after 3 steps of clause 1)
        self.assertEqual(eng.sets, [(0, "sad"), (3, "happy")])

    def test_post_emotion_auto_toggle_and_manual_pause(self):
        svc, eng = self.make()
        res = svc.set_emotion({"emotion": "angry"})
        self.assertEqual(res["emotion"], "angry")
        self.assertIsNotNone(svc.auto.paused)
        res = svc.set_emotion({"auto": True})
        self.assertTrue(res["auto"]["active"])
        svc.set_emotion({"auto": "0"})
        self.assertFalse(svc.auto.info()["active"])
        self.assertIn("emotion_auto", svc.health())

    def test_without_predictor_nothing_changes(self):
        args = SimpleNamespace(max_queue_s=60, lead_steps=1, jpeg_quality=80, max_out_steps=10, report_s=60)
        svc = AvatarService(args, engine=FakeEmoEngine())
        self.assertIsNone(svc.auto)
        svc.on_text({"epoch": 1, "seq": 1, "text": "Hi."})            # ignored
        self.assertIn("error", svc.set_emotion({"auto": True}))
        self.assertIsNone(svc.health()["emotion_auto"])

    def test_predictor_without_emotion_adapter_is_reported(self):
        args = SimpleNamespace(max_queue_s=60, lead_steps=1, jpeg_quality=80, max_out_steps=10, report_s=60,
                               emotion_predictor="x.pt")
        svc = AvatarService(args, engine=SimpleNamespace(L=2, gain=1.0, device=None))
        self.assertIsNone(svc.auto)
        self.assertEqual(svc.health()["emotion_auto"]["state"], "off")


class ChallengeSetTests(unittest.TestCase):
    def test_challenge_file(self):
        rows = [json.loads(x) for x in (HERE / "emotion_challenge.jsonl").read_text(encoding="utf-8").splitlines()
                if x.strip()]
        self.assertGreaterEqual(len(rows), 120)
        counts = {e: sum(r["emotion"] == e for r in rows) for e in ET.LABELS}
        self.assertEqual(set(counts.values()), {20})
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        for r in rows:
            self.assertTrue(r["response"] and r["user"])
            self.assertNotIn("<", r["response"])
            self.assertTrue(ET.speech_clauses(r["response"]))


if __name__ == "__main__":
    unittest.main()
