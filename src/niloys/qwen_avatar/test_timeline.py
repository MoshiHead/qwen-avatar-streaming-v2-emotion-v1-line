"""Torch-free tests of the avatar service plumbing (run: python -m unittest qwen_avatar.test_timeline)."""
import asyncio
import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np

from qwen_avatar import timeline as TL
from qwen_avatar.service import AvatarService


class FifoTests(unittest.TestCase):
    def test_tags_padding_and_order(self):
        f = TL.SegmentFifo()
        self.assertTrue(f.push(3, 1, np.full(1000, 7, np.int16)))      # pads to 1920
        self.assertTrue(f.push(3, 2, np.full(960, 9, np.int16)))
        pcm, tags = f.take_step()
        self.assertEqual(tags[0], TL.Tag(3, 1, TL.FLAG_SPEECH | TL.FLAG_FIRST))
        self.assertEqual(tags[1], TL.Tag(3, 1, TL.FLAG_SPEECH | TL.FLAG_LAST))
        self.assertTrue((pcm[:1000] == 7).all() and (pcm[1000:] == 0).all())
        pcm, tags = f.take_step()
        self.assertEqual(tags[0], TL.Tag(3, 2, TL.FLAG_SPEECH | TL.FLAG_FIRST | TL.FLAG_LAST))
        self.assertEqual(tags[1], TL.SILENT)
        self.assertTrue((pcm[:960] == 9).all() and (pcm[960:] == 0).all())
        self.assertEqual(f.queued_samples(), 0)

    def test_cancel_refuses_late_audio_of_cancelled_epochs(self):
        f = TL.SegmentFifo()
        f.push(1, 1, np.ones(5000, np.int16))
        f.push(2, 1, np.ones(960, np.int16))
        self.assertEqual(f.cancel(1), 5760)
        self.assertFalse(f.push(1, 2, np.ones(960, np.int16)))
        _pcm, tags = f.take_step()
        self.assertEqual(tags[0].epoch, 2)
        f.reset()                                   # new agent: epochs restart
        self.assertTrue(f.push(1, 1, np.ones(960, np.int16)))

    def test_capacity_and_empty(self):
        f = TL.SegmentFifo(max_queue_s=0.1)
        self.assertFalse(f.push(1, 1, np.zeros(0, np.int16)))
        self.assertFalse(f.push(1, 1, np.ones(TL.SR, np.int16)))
        self.assertEqual(f.rejected, 1)


class DelayAndPacketTests(unittest.TestCase):
    def test_delay_line_and_mute(self):
        d = TL.DelayLine(2)
        tag = (TL.Tag(5, 1, TL.FLAG_SPEECH), TL.SILENT)
        self.assertIsNone(d.push(np.full(1920, 1, np.int16), tag))
        self.assertIsNone(d.push(np.full(1920, 2, np.int16), tag))
        self.assertEqual(d.mute(5), 2)
        pcm, tags = d.push(np.full(1920, 3, np.int16), tag)
        self.assertTrue((pcm[:960] == 0).all())         # the cancelled clause's half
        self.assertTrue((pcm[960:] == 1).all())         # untagged half is left alone
        self.assertEqual(tags, (TL.SILENT, TL.SILENT))

    def test_packet_roundtrip(self):
        p = TL.pack_packet(7, 11, 5, 3, b"jpg", b"\x01\x00" * 960, TL.FLAG_FIRST, 2)
        q = TL.parse_packet(p)
        self.assertEqual((q["epoch"], q["frame"], q["step"], q["flags"], q["seq"]), (7, 11, 5, 1, 2))
        self.assertEqual(q["jpeg"], b"jpg")
        self.assertEqual(len(q["pcm"]), 1920)
        self.assertEqual(p[8:12], b"AV01")                      # the browser's existing offset
        s = TL.parse_speech(TL.pack_speech(4, 9, np.arange(10, dtype=np.int16)))
        self.assertEqual(s[:3], (4, 9, 24000))
        self.assertEqual(s[3].tolist(), list(range(10)))

    def test_pacer_resync(self):
        t = [0.0]
        p = TL.Pacer(lead=1, clock=lambda: t[0])
        self.assertLessEqual(p.wait_s(), 0)
        p.advance()
        self.assertGreater(p.wait_s(), -1e-9)
        t[0] = 5.0
        p.advance()
        self.assertEqual(p.resyncs, 1)
        self.assertEqual(p.next_t, 5.0)


class FakeEngine:
    """step() returns its call index; render() writes it into the frames."""
    L = 2
    device = SimpleNamespace(type="cpu")
    gain = 1.0

    def __init__(self):
        self.calls = 0
        self.blends = 0

    def reset(self):
        self.calls = 0

    def step(self, pcm):
        c = self.calls
        self.calls += 1
        return c

    def force_blend(self):
        self.blends += 1

    def render(self, motion):
        return np.full((2, 1, 1, 3), motion % 251, np.uint8)


class ServiceTests(unittest.TestCase):
    def test_new_browser_session_restarts_epochs(self):
        args = SimpleNamespace(max_queue_s=60, lead_steps=1, jpeg_quality=80, max_out_steps=10,
                               report_s=60)
        svc = AvatarService(args, engine=FakeEngine())
        svc.attach(object())
        svc.set_viewer(True)
        svc.on_cancel(5)
        self.assertFalse(svc.on_speech(TL.pack_speech(3, 1, np.ones(960, np.int16))))
        svc.set_viewer(False)                     # tab closed
        svc.set_viewer(True)                      # new page: Connection epochs start at 1 again
        self.assertTrue(svc.on_speech(TL.pack_speech(1, 1, np.ones(960, np.int16))))

    def test_frames_stay_paired_with_their_audio_and_cancel_mutes(self):
        args = SimpleNamespace(max_queue_s=60, lead_steps=1, jpeg_quality=80, max_out_steps=1000,
                               report_s=60)
        eng = FakeEngine()
        svc = AvatarService(args, engine=eng)
        svc.jpeg = lambda rgb: bytes([int(rgb[0, 0, 0])])
        got = []
        loop = asyncio.new_event_loop()

        async def run():
            svc.loop = asyncio.get_running_loop()
            svc.out_q = asyncio.Queue()
            svc.send_lock = asyncio.Lock()
            svc.attach(object())
            svc.set_viewer(True)
            # audio step s (s = 0..5) has the constant value s+1
            pcm = np.concatenate([np.full(1920, s + 1, np.int16) for s in range(6)])
            self.assertTrue(svc.on_speech(TL.pack_speech(1, 1, pcm)))
            th = threading.Thread(target=svc.producer, daemon=True)
            th.start()
            t_end = time.perf_counter() + 1.3
            cancelled = False
            while time.perf_counter() < t_end:
                try:
                    pk = await asyncio.wait_for(svc.out_q.get(), 0.2)
                except asyncio.TimeoutError:
                    continue
                got.extend(TL.parse_packet(p) for p in pk)
                if not cancelled and len(got) >= 8:            # 4 steps out: cancel epoch 1
                    svc.on_cancel(1)
                    self.assertFalse(svc.on_speech(TL.pack_speech(1, 2, pcm)))
                    cancelled = True
            svc.stop.set()
            th.join(1)

        loop.run_until_complete(run())
        loop.close()
        self.assertGreaterEqual(len(got), 16)
        for i, p in enumerate(got):
            self.assertEqual(p["frame"], i)
            enc = p["jpeg"][0]                    # encoder step that produced this motion
            audio = np.frombuffer(p["pcm"], np.int16)
            if p["epoch"] == 1:
                # the motion of encoder step c is shown with audio step c - L
                self.assertEqual(int(audio[0]), enc - FakeEngine.L + 1)
        first = [p for p in got if p["flags"] & TL.FLAG_FIRST]
        self.assertEqual(len(first), 1)
        self.assertEqual(got[0]["flags"] & TL.FLAG_FIRST, TL.FLAG_FIRST)
        spoken = sum(p["epoch"] == 1 for p in got)
        self.assertLess(spoken, 12)                # cancelled before all 6 steps (12 packets)
        self.assertTrue(all(p["epoch"] == 0 for p in got[spoken:]))
        self.assertGreaterEqual(eng.blends, 1)
        self.assertGreaterEqual(svc.stats["muted_steps"], 1)

    def _run_producer(self, svc, seconds):
        svc.loop = None
        svc.attach(object())
        svc.set_viewer(True)
        svc.thread = threading.Thread(target=svc.producer, daemon=True)
        svc.thread.start()
        svc.thread.join(seconds)
        return svc.health()

    def test_producer_errors_are_reported_not_silent(self):
        class Flaky(FakeEngine):
            total = 0

            def step(self, pcm):
                Flaky.total += 1
                if Flaky.total in (4, 5):         # two failing steps, then it recovers
                    raise RuntimeError("boom")
                return super().step(pcm)
        args = SimpleNamespace(max_queue_s=60, lead_steps=1, jpeg_quality=80, max_out_steps=10,
                               report_s=60, max_errors=5)
        svc = AvatarService(args, engine=Flaky())
        svc.jpeg = lambda rgb: b"j"
        h = self._run_producer(svc, 1.0)
        svc.stop.set()
        self.assertTrue(h["ok"] and h["ready"] and h["producer_alive"])
        self.assertEqual(h["errors"], 2)
        self.assertIn("boom", h["error"])
        self.assertGreater(h["steps"], 0)          # it kept producing after the errors

    def test_producer_startup_failure_is_fatal_and_visible(self):
        class Broken(FakeEngine):
            def render(self, motion):
                raise ValueError("no renderer")
        args = SimpleNamespace(max_queue_s=60, lead_steps=1, jpeg_quality=80, max_out_steps=10,
                               report_s=60)
        svc = AvatarService(args, engine=Broken())
        h = self._run_producer(svc, 2.0)
        self.assertFalse(h["ok"] or h["ready"] or h["producer_alive"])
        self.assertIn("startup: ValueError: no renderer", h["error"])
        self.assertEqual(h["steps"], 0)


if __name__ == "__main__":
    unittest.main()
