"""Real-time avatar service for the Qwen voice assistant (Option C runtime).

The Qwen server connects ONE websocket to /ws/agent, sends each synthesised clause as
QSPK(epoch, seq, PCM), and relays the ADAV packets it receives to the browser unchanged
(protocol: qwen_avatar/timeline.py). PersonaPlex is not loaded: the GPU work per 80 ms step
is a Mimi encoder step, a CUDA-graphed student step and two renderer frames.

Timing
    A producer thread runs at 12.5 Hz on the wall clock (up to --lead_steps early). Each
    tick it takes the next 1920 samples (queued speech, else silence), encodes them, and
    emits the motion for the step L earlier together with that step's audio: the student
    needs L steps (L*80 ms) of audio after a frame before drawing it. While clauses are
    queued this costs nothing; after silence, new speech starts (L+1) steps after it
    arrives. Each video frame travels in the packet carrying its own 40 ms of audio, and
    the browser plays the audio and shows each frame when its audio sounds, so A/V cannot
    drift.
Barge-in
    {"type":"cancel","epoch":E}: queued clauses of epochs <= E are dropped and refused if
    they arrive later, held audio in the lookahead line is muted, and motion crossfades from
    the last shown pose. The browser drops packets of epochs <= E on its own.
Emotion (optional, --emotion_pack; notebooks/05 + 06)
    The emotion adapter runs inside the same CUDA-graphed student step. Change it live with a
    websocket text message {"type":"emotion","emotion":"happy","cfg":1.5,"strength":1.0,"offset":0}
    (any field optional; emotion none = the original adapter) or HTTP POST /emotion with the same
    JSON; GET /emotion reports it. Applied by the producer between steps with a crossfade.
Automatic emotion (optional, --emotion_predictor; notebooks/07 + 08, qwen_avatar/emotion_auto.py)
    The Qwen side sends {"type":"text","epoch","seq","text","user","prev"} for each clause
    before its TTS; a text classifier predicts the tone of Aiden's reply so far, and the producer
    switches the emotion exactly when that clause's audio enters the student. POST /emotion
    {"auto": false|true} turns it off/on; a manual emotion pauses it until {"auto": true}.
Idle
    Silence is a normal input (the student was trained on PersonaPlex's silences), so the
    face keeps its idle motion. Nothing is rendered while no browser is watching
    ({"type":"viewer","on":false}), so the GPU is free for Qwen.

    python -m qwen_avatar.service --student runs/audio_student/best.pt \
        --renderer weights/renderer_narrow.pt --mimi weights/mimi.safetensors --port 8999
"""
from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from qwen_avatar import timeline as TL

# Module level ON PURPOSE: with `from __future__ import annotations` FastAPI resolves the
# handler's "WebSocket" annotation from module globals; a local import inside build_app()
# leaves it unresolved, FastAPI then treats `ws` as a query parameter and rejects every
# connection with HTTP 403. The same applies to the "request: Request" annotation of POST /emotion:
# a local import left it unresolved and every POST /emotion answered HTTP 422 (found in the 05c smoke
# run). (Optional so the torch/fastapi-free unit tests can import this.)
try:
    from fastapi import Request, WebSocket, WebSocketDisconnect
except ImportError:                                    # pragma: no cover
    Request = WebSocket = WebSocketDisconnect = None


class JpegEncoder:
    def __init__(self, quality: int):
        self.q = int(quality)
        try:
            import cv2
            self.cv2 = cv2
        except Exception:
            self.cv2 = None

    def __call__(self, rgb: np.ndarray) -> bytes:
        if self.cv2 is not None:
            ok, enc = self.cv2.imencode(".jpg", self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR),
                                        [int(self.cv2.IMWRITE_JPEG_QUALITY), self.q])
            if not ok:
                raise RuntimeError("JPEG encode failed")
            return enc.tobytes()
        import io
        from PIL import Image
        b = io.BytesIO()
        Image.fromarray(rgb).save(b, format="JPEG", quality=self.q)
        return b.getvalue()


def _resample_i16(pcm: np.ndarray, sr: int) -> np.ndarray:
    """Rare path (Qwen TTS is 24 kHz): linear resampling to 24 kHz."""
    if sr == TL.SR or pcm.size == 0:
        return pcm
    n = int(round(pcm.size * TL.SR / sr))
    x = np.interp(np.linspace(0, pcm.size - 1, n), np.arange(pcm.size), pcm.astype(np.float32))
    return np.clip(x, -32768, 32767).astype(np.int16)


class AvatarService:
    def __init__(self, args, engine=None):
        self.args = args
        if engine is None:
            from qwen_avatar.engine import AudioMotionEngine
            engine = AudioMotionEngine(args.student, args.renderer, args.mimi, args.device,
                                       motion_gain=args.motion_gain, blend_frames=args.blend_frames,
                                       emotion_pack=getattr(args, "emotion_pack", None) or None,
                                       emotion=getattr(args, "emotion", None) or None,
                                       emotion_cfg=getattr(args, "emotion_cfg", None),
                                       emotion_strength=getattr(args, "emotion_strength", None),
                                       emotion_offset=getattr(args, "emotion_offset", None),
                                       emotion_clamp=getattr(args, "emotion_clamp", None))
        self.eng = engine
        self.L = int(engine.L)
        self.fifo = TL.SegmentFifo(args.max_queue_s)
        self.pacer = TL.Pacer(lead=args.lead_steps)
        self.delay = TL.DelayLine(self.L)
        self.jpeg = JpegEncoder(args.jpeg_quality)
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="jpeg")
        self.loop: asyncio.AbstractEventLoop | None = None
        self.out_q: asyncio.Queue | None = None
        self.send_lock: asyncio.Lock | None = None
        self.agent = None
        self.viewer = False
        self.active = threading.Event()
        self.stop = threading.Event()
        self._cancel_lock = threading.Lock()
        self._cancels: list[int] = []
        self._need_reset = threading.Event()
        self._need_reset.set()
        self.frame_no = 0
        self.step_no = 0
        self.stats = {"steps": 0, "speech_steps": 0, "dropped_packets": 0, "cancels": 0,
                      "muted_steps": 0, "segments": 0, "rejected": 0, "late_steps": 0, "errors": 0}
        self.thread: threading.Thread | None = None
        self.ready = False            # producer thread initialised and self-tested
        self.fatal = False            # producer stopped for good (see self.error)
        self.error: str | None = None
        self.last_error_t: float | None = None
        self.last_step_t: float | None = None
        self.self_test_ms: float | None = None
        self.t_step = deque(maxlen=500)
        self.t_jpeg = deque(maxlen=500)
        self.auto = None
        self.auto_error: str | None = None
        self._init_auto()

    def _init_auto(self) -> None:
        """Emotion predictor -> automatic emotion (only with an emotion adapter loaded)."""
        path = getattr(self.args, "emotion_predictor", "") or ""
        if not path:
            return
        if self.emotion_info() is None:
            self.auto_error = "--emotion_predictor needs --emotion_pack (no emotion adapter loaded)"
            print(f"[qwen_avatar] WARNING: {self.auto_error}; auto emotion is off", flush=True)
            return
        from qwen_avatar.emotion_auto import AutoEmotion, make_loader
        dev = getattr(self.args, "emotion_predictor_device", "") or ""
        if not dev:
            d = getattr(self.eng, "device", None)
            dev = str(d) if d is not None else "cuda"
        self.auto = AutoEmotion(
            loader=make_loader(path, dev), set_emotion=self._auto_set, notify=self._auto_notify,
            initial=(self.emotion_info() or {}).get("emotion"),
            min_conf=getattr(self.args, "emotion_auto_min_conf", None),
            switch_conf=getattr(self.args, "emotion_auto_switch_conf", None),
            margin=getattr(self.args, "emotion_auto_margin", None),
            rest_s=getattr(self.args, "emotion_auto_rest_s", 2.5),
            neutral=getattr(self.args, "emotion_auto_neutral", "neutral"),
            enabled=bool(getattr(self.args, "emotion_auto", 1)))
        print(f"[qwen_avatar] auto emotion: predictor {path} on {dev} "
              f"(enabled={self.auto.enabled})", flush=True)

    def _auto_set(self, emotion: str) -> None:
        self.eng.set_emotion(emotion, blend=True)          # thread-safe; applied before the next step
        self.stats["emotion_changes"] = self.stats.get("emotion_changes", 0) + 1

    def _auto_notify(self, msg: dict) -> None:
        ws, loop = self.agent, self.loop
        if ws is None or loop is None or self.send_lock is None:
            return

        async def send():
            try:
                await self.send_json(ws, msg)
            except Exception:                                    # noqa: BLE001 - informational only
                pass
        loop.call_soon_threadsafe(lambda: asyncio.ensure_future(send()))

    def auto_info(self):
        if self.auto is not None:
            return self.auto.info()
        return {"enabled": False, "state": "off", "error": self.auto_error} if self.auto_error else None

    def on_text(self, data: dict) -> None:
        if self.auto is not None:
            self.auto.on_text(data)

    # ------------------------------------------------ called from the event loop
    def attach(self, ws) -> None:
        self.agent = ws
        self.viewer = False
        self.fifo.reset()
        if self.auto is not None:
            self.auto.reset()
        self._need_reset.set()
        self._update_active()

    def detach(self, ws) -> None:
        if self.agent is ws:
            self.agent = None
            self.viewer = False
            self._update_active()

    def set_viewer(self, on: bool) -> None:
        if on and not self.viewer:
            # A new browser session: the Qwen controller's reply epochs restart at 1, so the
            # cancelled-epoch floor of the previous session must not refuse them.
            self.fifo.reset()
            if self.auto is not None:
                self.auto.reset()
            self._need_reset.set()
        self.viewer = bool(on)
        if not on:
            self.fifo.clear()                            # nothing queued survives a closed tab
        self._update_active()

    def _update_active(self) -> None:
        if self.agent is not None and self.viewer:
            self.active.set()
        else:
            self.active.clear()

    def on_speech(self, data: bytes) -> bool:
        parsed = TL.parse_speech(data)
        if parsed is None:
            return False
        epoch, seq, sr, pcm = parsed
        ok = self.fifo.push(epoch, seq, _resample_i16(pcm, sr))
        self.stats["segments" if ok else "rejected"] += 1
        return ok

    def emotion_info(self):
        f = getattr(self.eng, "emotion_info", None)
        return f() if callable(f) else None

    def set_emotion(self, data: dict) -> dict:
        """{"emotion","cfg","strength","offset"} (any subset) -> new emotion state, or {"error"}.
        {"auto": true|false} turns automatic emotion on/off; a manual "emotion" pauses it."""
        auto = data.get("auto")
        if auto is not None and auto != "":
            if self.auto is None:
                return {"error": self.auto_error or "no emotion predictor loaded "
                        "(start with --emotion_predictor / AVATAR_EMOTION_PREDICTOR)"}
            on = auto if isinstance(auto, bool) else str(auto).strip().lower() in ("1", "true", "on", "yes")
            self.auto.set_enabled(on)
            if not any(data.get(k) not in (None, "") for k in ("emotion", "cfg", "strength", "offset", "clamp")):
                return {**(self.emotion_info() or {}), "auto": self.auto.info()}
        elif self.auto is not None and data.get("emotion") not in (None, ""):
            self.auto.pause("manual emotion (POST /emotion {\"auto\": true} resumes)")
        if not callable(getattr(self.eng, "set_emotion", None)) or self.emotion_info() is None:
            return {"error": "no emotion adapter loaded (start with --emotion_pack / AVATAR_EMOTION_PACK)"}
        try:
            def num(k):
                v = data.get(k)
                return None if v is None or v == "" else float(v)
            st = self.eng.set_emotion(data.get("emotion"), cfg=num("cfg"), strength=num("strength"),
                                      offset=num("offset"), clamp=num("clamp"),
                                      blend=bool(data.get("blend", True)))
        except (ValueError, TypeError, RuntimeError) as e:
            return {"error": str(e)}
        # applied by the producer thread before its next step (the only thread that runs the model)
        self.stats["emotion_changes"] = self.stats.get("emotion_changes", 0) + 1
        if self.auto is not None:
            st = {**st, "auto": self.auto.info()}
        return st

    def on_cancel(self, epoch: int) -> None:
        self.fifo.cancel(epoch)
        if self.auto is not None:
            self.auto.on_cancel(epoch)
        with self._cancel_lock:
            self._cancels.append(int(epoch))
        self.stats["cancels"] += 1

    def _enqueue(self, packets) -> None:
        q = self.out_q
        if q is None:
            return
        while q.qsize() >= self.args.max_out_steps:
            try:
                q.get_nowait()
                self.stats["dropped_packets"] += 2
            except asyncio.QueueEmpty:
                break
        q.put_nowait(packets)

    async def send_json(self, ws, obj) -> None:
        async with self.send_lock:
            await ws.send_text(json.dumps(obj))

    async def sender(self) -> None:
        while True:
            packets = await self.out_q.get()
            ws = self.agent
            if ws is None:
                continue
            try:
                async with self.send_lock:
                    for p in packets:
                        await ws.send_bytes(p)
            except Exception:
                pass

    # ------------------------------------------------ producer thread
    def _apply_cancels(self) -> None:
        with self._cancel_lock:
            eps, self._cancels = self._cancels, []
        if eps:
            n = self.delay.mute(max(eps))
            self.stats["muted_steps"] += n
            self.eng.force_blend()

    def _reset_stream(self) -> None:
        self.eng.reset()
        self.delay.clear()
        self.pacer.reset()

    def _producer_init(self) -> None:
        """Runs in the producer thread before serving: bind the engine's GPU to this thread
        and push one step through the exact producer path (encode, student, render, JPEG),
        so a problem shows up at startup, in the log and in /health, not as a silent stall."""
        dev = getattr(self.eng, "device", None)
        if getattr(dev, "type", "") == "cuda":
            import torch
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
            torch.cuda.set_device(idx)
        if getattr(self.args, "self_test", 1):
            t0 = time.perf_counter()
            motion = self.eng.step(np.zeros(TL.STEP, np.float32))
            frames = self.eng.render(motion)
            list(self.pool.map(self.jpeg, [frames[0], frames[1]]))
            self.self_test_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self._need_reset.set()                                 # the self-test step is discarded

    def _fail(self, where: str, exc: BaseException) -> None:
        import traceback
        self.stats["errors"] += 1
        self.error = f"{where}: {type(exc).__name__}: {exc}"
        self.last_error_t = time.time()
        if self.stats["errors"] <= 3 or self.stats["errors"] % 100 == 0:
            print(f"[qwen_avatar] ERROR in the producer ({where}, error #{self.stats['errors']}):",
                  flush=True)
            traceback.print_exc()
        else:
            print(f"[qwen_avatar] ERROR #{self.stats['errors']}: {self.error}", flush=True)

    def producer(self) -> None:
        try:
            self._producer_init()
        except BaseException as e:                       # noqa: BLE001 - reported in /health
            self._fail("startup", e)
            self.fatal = True
            print("[qwen_avatar] FATAL: the producer cannot run; the service will not stream "
                  "(see the traceback above)", flush=True)
            return
        self.ready = True
        print(f"[qwen_avatar] producer ready (self-test step {self.self_test_ms} ms)", flush=True)
        consecutive = 0
        while not self.stop.is_set():
            if not self.active.wait(timeout=0.2):
                continue
            try:
                self._producer_tick()
                consecutive = 0
            except Exception as e:                       # noqa: BLE001 - never die silently
                consecutive += 1
                self._fail("step", e)
                self._need_reset.set()                   # start from a clean stream state
                if consecutive >= getattr(self.args, "max_errors", 25):
                    self.fatal = True
                    print(f"[qwen_avatar] FATAL: {consecutive} failed steps in a row; "
                          "the producer stops (see the tracebacks above)", flush=True)
                    return
                time.sleep(0.05)

    def _producer_tick(self) -> None:
        if self._need_reset.is_set():
            self._need_reset.clear()
            self._reset_stream()
        wait = self.pacer.wait_s()
        if wait > 0:
            time.sleep(min(wait, 0.02))
            return
        if wait < -self.pacer.period:
            self.stats["late_steps"] += 1
        self._apply_cancels()
        t0 = time.perf_counter()
        pcm_i16, tags = self.fifo.take_step()
        if self.auto is not None:
            # A clause whose audio enters the student now gets its predicted emotion now
            # (engine.set_emotion is applied at the start of eng.step, with a crossfade).
            try:
                self.auto.on_step(tags)
            except Exception as e:                       # noqa: BLE001 - never stall the stream
                self.auto.error = f"on_step: {type(e).__name__}: {e}"
        motion = self.eng.step(TL.i16_to_f32(pcm_i16))
        ready = self.delay.push(pcm_i16, tags)
        self.step_no += 1
        if ready is not None:
            self._emit(motion, ready[0], ready[1], t0)
        self.last_step_t = time.time()
        self.pacer.advance()

    def _emit(self, motion, pcm_i16: np.ndarray, tags, t0: float) -> None:
        frames = self.eng.render(motion)                       # [2,H,W,3]
        t1 = time.perf_counter()
        jpegs = list(self.pool.map(self.jpeg, [frames[0], frames[1]]))
        t2 = time.perf_counter()
        gen_ms = int((t2 - t0) * 1000)
        packets = []
        for h in range(2):
            tag = tags[h]
            half = np.ascontiguousarray(pcm_i16[h * TL.HALF:(h + 1) * TL.HALF]).tobytes()
            packets.append(TL.pack_packet(tag.epoch, self.frame_no, self.step_no, gen_ms,
                                          jpegs[h], half, tag.flags, tag.seq))
            self.frame_no += 1
        self.stats["steps"] += 1
        if any(t.flags & TL.FLAG_SPEECH for t in tags):
            self.stats["speech_steps"] += 1
        self.t_step.append((t1 - t0) * 1000.0)
        self.t_jpeg.append((t2 - t1) * 1000.0)
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._enqueue, packets)

    # ------------------------------------------------ reporting
    def health(self) -> dict:
        def pct(d, q):
            return round(float(np.percentile(list(d), q)), 2) if d else None
        alive = self.thread is not None and self.thread.is_alive()
        now = time.time()
        return {"ok": bool(alive and not self.fatal), "producer_alive": alive,
                "ready": self.ready and alive, "error": self.error,
                "error_age_s": round(now - self.last_error_t, 1) if self.last_error_t else None,
                "last_step_age_s": round(now - self.last_step_t, 1) if self.last_step_t else None,
                "self_test_ms": self.self_test_ms,
                "agent": self.agent is not None, "viewer": self.viewer,
                "active": self.active.is_set(), "lookahead_ms": self.L * 80,
                "lead_steps": self.args.lead_steps, "gain": self.eng.gain,
                "fifo_s": round(self.fifo.queued_samples() / TL.SR, 2),
                "gpu_step_ms_p50": pct(self.t_step, 50), "gpu_step_ms_p95": pct(self.t_step, 95),
                "jpeg_ms_p50": pct(self.t_jpeg, 50), "resyncs": self.pacer.resyncs,
                "emotion": self.emotion_info(), "emotion_auto": self.auto_info(), **self.stats}

    def reporter(self) -> None:
        while not self.stop.wait(self.args.report_s):
            if self.active.is_set() or self.fatal:
                print("[qwen_avatar] " + json.dumps(self.health()), flush=True)


def build_app(svc: AvatarService):
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    app = FastAPI(title="Qwen avatar service (audio -> motion student)")

    @app.on_event("startup")
    async def _startup():
        svc.loop = asyncio.get_running_loop()
        svc.out_q = asyncio.Queue()
        svc.send_lock = asyncio.Lock()
        asyncio.create_task(svc.sender())
        svc.thread = threading.Thread(target=svc.producer, name="avatar-producer", daemon=True)
        svc.thread.start()
        threading.Thread(target=svc.reporter, name="avatar-report", daemon=True).start()

    @app.on_event("shutdown")
    async def _shutdown():
        svc.stop.set()

    @app.get("/health")
    async def health():
        return JSONResponse(svc.health())

    @app.get("/emotion")
    async def get_emotion():
        info = svc.emotion_info()
        if info is not None:
            info = {**info, "auto": svc.auto_info()}
        return JSONResponse(info if info is not None else {"error": "no emotion adapter loaded"},
                            status_code=200 if info is not None else 404)

    @app.post("/emotion")
    async def post_emotion(request: Request):
        try:
            data = await request.json()
        except Exception:                                        # noqa: BLE001
            data = dict(request.query_params)
        res = svc.set_emotion(data if isinstance(data, dict) else {})
        return JSONResponse(res, status_code=400 if "error" in res else 200)

    @app.websocket("/ws/agent")
    async def agent(ws: WebSocket):
        await ws.accept()
        old = svc.agent
        if old is not None:
            try:
                await old.close(code=4000)
            except Exception:
                pass
        svc.attach(ws)
        print("[qwen_avatar] agent connected", flush=True)
        try:
            await svc.send_json(ws, {"type": "hello", "sample_rate": TL.SR, "step_ms": 80, "fps": 25,
                                     "lookahead_ms": svc.L * 80, "lead_steps": svc.args.lead_steps,
                                     "gain": svc.eng.gain, "ready": svc.ready,
                                     "emotion": svc.emotion_info(),
                                     "emotion_auto": svc.auto_info(),
                                     "error": svc.error if svc.fatal else None})
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    if not svc.on_speech(msg["bytes"]):
                        await svc.send_json(ws, {"type": "rejected", "bytes": len(msg["bytes"])})
                    continue
                text = msg.get("text")
                if not text:
                    continue
                try:
                    data = json.loads(text)
                except ValueError:
                    continue
                kind = data.get("type")
                if kind == "cancel":
                    svc.on_cancel(int(data.get("epoch", 0)))
                elif kind == "viewer":
                    svc.set_viewer(bool(data.get("on")))
                    print(f"[qwen_avatar] viewer {'on' if svc.viewer else 'off'}", flush=True)
                elif kind == "reset":
                    svc.fifo.reset()
                    if svc.auto is not None:
                        svc.auto.reset()
                    svc._need_reset.set()
                elif kind == "text":
                    svc.on_text(data)                    # clause text before its audio (auto emotion)
                elif kind == "emotion":
                    await svc.send_json(ws, {"type": "emotion", **svc.set_emotion(data)})
                elif kind == "health":
                    await svc.send_json(ws, {"type": "health", **svc.health()})
        except WebSocketDisconnect:
            pass
        finally:
            svc.detach(ws)
            print("[qwen_avatar] agent disconnected", flush=True)

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--renderer", required=True)
    ap.add_argument("--mimi", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8999)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--motion_gain", type=float, default=None,
                    help="default: the checkpoint's suggested_gain")
    ap.add_argument("--blend_frames", type=int, default=6, help="barge-in crossfade (25 fps frames)")
    ap.add_argument("--lead_steps", type=int, default=1, help="produce up to N steps ahead of real time")
    ap.add_argument("--jpeg_quality", type=int, default=85)
    ap.add_argument("--max_queue_s", type=float, default=120.0)
    ap.add_argument("--max_out_steps", type=int, default=25, help="outgoing backlog cap (steps)")
    ap.add_argument("--report_s", type=float, default=10.0)
    ap.add_argument("--max_errors", type=int, default=25,
                    help="stop the producer after this many failed steps in a row")
    ap.add_argument("--emotion_pack", default="",
                    help="emotion adapter (notebooks/05: emotion_adapter.pt); '' = original adapter only")
    ap.add_argument("--emotion", default="", help="start emotion: none|neutral|happy|sad|angry|surprise|disgust")
    ap.add_argument("--emotion_cfg", type=float, default=None, help="emotion guidance (default: the pack's)")
    ap.add_argument("--emotion_strength", type=float, default=None, help="emotion embedding strength (1 = trained)")
    ap.add_argument("--emotion_offset", type=float, default=None,
                    help="additive data-driven expression offset (0 = off, PersonaPlex emotion_offset_scale)")
    ap.add_argument("--emotion_clamp", type=float, default=None,
                    help="override the pack's normalized motion clamp (0 = off). Raise it when "
                         "diagnose_emotion reports the clamp is clipping a raw-safe pack")
    ap.add_argument("--emotion_predictor", default="",
                    help="emotion predictor pack (notebooks/08: emotion_predictor.pt) -> automatic "
                         "emotion from Aiden's reply text; needs --emotion_pack")
    ap.add_argument("--emotion_predictor_device", default="", help="default: the avatar's device")
    ap.add_argument("--emotion_auto", type=int, default=1, help="1: start with automatic emotion on")
    ap.add_argument("--emotion_auto_min_conf", type=float, default=None,
                    help="first clause of a reply: below this confidence -> neutral (default: the pack's)")
    ap.add_argument("--emotion_auto_switch_conf", type=float, default=None,
                    help="later clauses: confidence needed to switch (default: the pack's)")
    ap.add_argument("--emotion_auto_margin", type=float, default=None,
                    help="later clauses: probability lead over the current emotion (default: the pack's)")
    ap.add_argument("--emotion_auto_rest_s", type=float, default=2.5,
                    help="seconds of silence before returning to the rest emotion")
    ap.add_argument("--emotion_auto_neutral", default="neutral", choices=["neutral", "none"],
                    help="what a 'neutral' prediction shows: the neutral emotion or the original adapter")
    ap.add_argument("--self_test", type=int, default=1,
                    help="1: run one step through the producer path at startup")
    a = ap.parse_args()
    if a.port == 8998:
        raise SystemExit("port 8998 is reserved for the production server")
    svc = AvatarService(a)
    import uvicorn
    uvicorn.run(build_app(svc), host=a.host, port=a.port, log_level="warning", ws_max_size=16 * 1024 * 1024)


if __name__ == "__main__":
    main()
