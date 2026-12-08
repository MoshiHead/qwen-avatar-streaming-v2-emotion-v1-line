"""Automatic avatar emotion from Aiden's reply text (the emotion predictor, notebooks/07 + 08).

Flow (all inside the avatar service; the Qwen side only adds one small JSON message):

    Qwen live_session.speak()  --{"type":"text","epoch","seq","text","user","prev"}-->  service
        (sent BEFORE the clause goes to TTS, so the prediction runs while Qwen-TTS synthesises)
    worker thread: cumulative reply text of that epoch + context -> predictor -> calibrated
        probabilities -> EmotionDecider (per reply, hysteresis) -> decision for (epoch, seq)
    producer thread, every 80 ms step, right after SegmentFifo.take_step():
        a tag with FLAG_FIRST for (epoch, seq) = that clause's audio enters the student NOW
        -> engine.set_emotion(decision) is applied at the start of this very step, so the
        emotion changes with the clause it was predicted from (the student's lookahead and
        the engine's crossfade make it start smoothly ~L*80 ms before the words are heard).
    If the prediction is late (clause already playing) it is applied at once instead.
    After --emotion_auto_rest_s of silence the face returns to the rest emotion (neutral).

Code-spoken phrases ("I'll check the web.", search failures, the demo-weather notice, "Here's
what I found: ...") are not Aiden's own words: they keep the current emotion.

Nothing here touches the audio path: a missing / slow / failing predictor only means the
emotion does not change. Torch-free at import (the predictor is loaded lazily by `loader`).
"""
from __future__ import annotations

import queue
import threading
import time
from collections import deque

from qwen_avatar.emotion_text import EmotionDecider, is_code_phrase, label_name

FLAG_FIRST, FLAG_SPEECH = 1, 4                    # == timeline.FLAG_FIRST / FLAG_SPEECH
_MISSING = object()


class AutoEmotion:
    """predictor: object with .predict(response, user, prev) -> probs[6] (or None + loader).
    set_emotion(name): thread-safe request to the engine (name in neutral|happy|...|none).
    notify(dict): optional, called (outside the lock) after every applied change."""

    def __init__(self, predictor=None, *, loader=None, set_emotion, notify=None, initial=None,
                 min_conf=None, switch_conf=None, margin=None, rest_s=2.5, neutral="neutral",
                 enabled=True, clock=time.monotonic, max_keep=4096, start=True):
        if predictor is None and loader is None:
            raise ValueError("predictor or loader required")
        self.pred, self.loader = predictor, loader
        self.set_fn, self.notify = set_emotion, notify
        self.neutral = "none" if str(neutral).lower() == "none" else "neutral"
        self.rest = self.neutral
        self.rest_s = float(rest_s)
        self.clock = clock
        self.max_keep = int(max_keep)
        self._dec_kw = {"min_conf": min_conf, "switch_conf": switch_conf, "margin": margin}
        self.enabled = bool(enabled)
        self.paused = None                         # reason when a manual emotion took over
        self.state = "ready" if predictor is not None else "loading"
        self.error = None
        self.applied = initial                     # what auto last requested (engine name)
        self._lk = threading.Lock()
        self._q: queue.Queue = queue.Queue()
        self._replies: dict[int, dict] = {}
        self._decided: dict[tuple, dict | None] = {}
        self._started: set[tuple] = set()
        self._playing: tuple | None = None
        self._floor = 0                            # cancelled epochs <= floor
        self._last_speech = None
        self.last = None                           # last decision (for /health)
        self.t_pred = deque(maxlen=300)
        self.stats = {"texts": 0, "predictions": 0, "code_phrases": 0, "changes": 0, "late": 0,
                      "rest": 0, "dropped": 0, "errors": 0}
        if predictor is not None:
            self._set_thresholds(predictor)
        self.thread = None
        if start:
            self.thread = threading.Thread(target=self._worker, name="emotion-auto", daemon=True)
            self.thread.start()

    # ------------------------------------------------------------ configuration
    def _set_thresholds(self, pred) -> None:
        """Explicit values win, then the pack's recommended decision, then the defaults."""
        rec = dict(getattr(pred, "decision", None) or {})
        d = {"min_conf": 0.5, "switch_conf": 0.65, "margin": 0.2}
        for k in d:
            v = self._dec_kw.get(k)
            if v is None:
                v = rec.get(k)
            if v is not None:
                d[k] = float(v)
        self.decision = d

    def _decider(self) -> EmotionDecider:
        return EmotionDecider(fallback="neutral", **self.decision)

    def _map(self, label: str) -> str:
        return self.neutral if label == "neutral" else label

    def active(self) -> bool:
        return self.enabled and self.paused is None and self.state == "ready"

    def set_enabled(self, on: bool) -> None:
        with self._lk:
            self.enabled = bool(on)
            self.paused = None
            self.applied = None                    # unknown after manual control: next decision applies
            self._decided.clear()
            self._started.clear()

    def pause(self, reason: str = "manual emotion") -> None:
        with self._lk:
            self.paused = reason

    # ------------------------------------------------------------ inputs (event loop thread)
    def on_text(self, data: dict) -> None:
        self.stats["texts"] += 1
        self._q.put(("text", dict(data)))

    def on_cancel(self, epoch: int) -> None:
        epoch = int(epoch)
        with self._lk:
            self._floor = max(self._floor, epoch)
            self._decided = {k: v for k, v in self._decided.items() if k[0] > epoch}
            self._started = {k for k in self._started if k[0] > epoch}
            for e in [e for e in self._replies if e <= epoch]:
                del self._replies[e]

    def reset(self) -> None:
        """New browser / agent session: reply epochs restart at 1."""
        with self._lk:
            self._floor = 0
            self._replies.clear()
            self._decided.clear()
            self._started.clear()
            self._playing = None

    # ------------------------------------------------------------ producer thread (every step)
    def on_step(self, tags, now: float | None = None) -> None:
        now = self.clock() if now is None else now
        if not self.active():
            return
        speech, apply = False, None
        with self._lk:
            for t in tags:
                if not t.flags & FLAG_SPEECH:
                    continue
                speech = True
                if t.flags & FLAG_FIRST and t.epoch > 0:
                    key = (int(t.epoch), int(t.seq))
                    self._playing = key
                    d = self._decided.pop(key, _MISSING)
                    if d is _MISSING:
                        self._started.add(key)
                        if len(self._started) > 256:
                            self._started = set(sorted(self._started)[-64:])
                    elif d is not None:
                        apply = (d, key, False)
            if speech:
                self._last_speech = now
            elif (apply is None and self._last_speech is not None and self.applied != self.rest
                  and now - self._last_speech >= self.rest_s):
                apply = ({"emotion": self.rest, "reason": "rest"}, None, False)
                self._last_speech = None
        if apply is not None:
            self._apply(*apply)

    # ------------------------------------------------------------ worker thread
    def _worker(self) -> None:
        if self.pred is None:
            try:
                self.pred = self.loader()
                self._set_thresholds(self.pred)
                self.state = "ready"
                info = self.pred.info() if callable(getattr(self.pred, "info", None)) else {}
                print(f"[qwen_avatar] emotion predictor ready {info} decision={self.decision}", flush=True)
            except Exception as e:                                   # noqa: BLE001 - reported in /health
                import traceback
                traceback.print_exc()
                self.state, self.error = "error", f"{type(e).__name__}: {e}"
                print(f"[qwen_avatar] emotion predictor FAILED to load ({self.error}); "
                      "auto emotion is off, everything else runs", flush=True)
                return
        while True:
            kind, data = self._q.get()
            if kind == "stop":
                return
            try:
                self.handle_text(data)
            except Exception as e:                                   # noqa: BLE001
                self.stats["errors"] += 1
                self.error = f"{type(e).__name__}: {e}"
                if self.stats["errors"] <= 3:
                    import traceback
                    traceback.print_exc()

    def stop(self) -> None:
        self._q.put(("stop", None))

    def handle_text(self, data: dict) -> dict | None:
        """One clause text -> decision for (epoch, seq). Runs in the worker (or directly in tests)."""
        try:
            epoch, seq = int(data.get("epoch", 0)), int(data.get("seq", 0))
        except (TypeError, ValueError):
            return None
        text = str(data.get("text") or "").strip()
        if epoch <= 0 or seq <= 0 or not text or not self.active():
            return None
        with self._lk:
            if epoch <= self._floor:
                self.stats["dropped"] += 1
                return None
            rep = self._replies.get(epoch)
            if rep is None:
                rep = {"user": str(data.get("user") or ""), "prev": str(data.get("prev") or ""),
                       "texts": {}, "decider": self._decider()}
                self._replies[epoch] = rep
                for e in sorted(self._replies)[:-4]:
                    del self._replies[e]
            if data.get("code") or is_code_phrase(text):
                self.stats["code_phrases"] += 1
                self._store((epoch, seq), None)
                return None
            rep["texts"][seq] = text
            reply = " ".join(rep["texts"][k] for k in sorted(rep["texts"]) if k <= seq)
            user, prev = rep["user"], rep["prev"]
        t0 = time.perf_counter()
        probs = self.pred.predict(reply, user, prev)
        self.t_pred.append((time.perf_counter() - t0) * 1000.0)
        self.stats["predictions"] += 1
        with self._lk:
            if epoch <= self._floor or self._replies.get(epoch) is not rep:
                self.stats["dropped"] += 1
                return None
            dec = rep["decider"].update(probs)
            d = {"emotion": self._map(dec["emotion"]), "label": dec["emotion"], "top": dec["top"],
                 "p": dec["p"], "reason": dec["reason"], "epoch": epoch, "seq": seq}
            self.last = {**d, "probs": dec["probs"]}
            key = (epoch, seq)
            late = key in self._started
            if late:
                self._started.discard(key)
                if self._playing != key:                         # a later clause already plays
                    return d
            else:
                self._store(key, d)
                return d
        self._apply(d, key, True)
        return d

    def _store(self, key, d) -> None:
        self._decided[key] = d
        if len(self._decided) > self.max_keep:
            for k in sorted(self._decided)[: len(self._decided) - self.max_keep]:
                del self._decided[k]

    # ------------------------------------------------------------ output
    def _apply(self, d: dict, key, late: bool) -> None:
        emo = d["emotion"]
        with self._lk:
            if not self.active() or emo == self.applied:
                return
            self.applied = emo
            self.stats["changes"] += 1
            if late:
                self.stats["late"] += 1
            if d.get("reason") == "rest":
                self.stats["rest"] += 1
        try:
            self.set_fn(emo)
        except Exception as e:                                       # noqa: BLE001
            self.stats["errors"] += 1
            self.error = f"set_emotion: {type(e).__name__}: {e}"
            return
        msg = {"type": "emotion_auto", "emotion": emo, "reason": d.get("reason"), "p": d.get("p"),
               "top": d.get("top"), "epoch": key[0] if key else None, "seq": key[1] if key else None,
               "late": late}
        print(f"[qwen_avatar] auto emotion -> {emo} ({d.get('reason')}, p={d.get('p')}, "
              f"clause={key}{', late' if late else ''})", flush=True)
        if self.notify is not None:
            try:
                self.notify(msg)
            except Exception:                                        # noqa: BLE001
                pass

    def info(self) -> dict:
        ts = sorted(self.t_pred)

        def pct(q):
            return round(ts[min(len(ts) - 1, int(q * len(ts)))], 2) if ts else None
        pi = None
        if self.state == "ready" and callable(getattr(self.pred, "info", None)):
            try:
                pi = self.pred.info()
            except Exception:                                        # noqa: BLE001
                pi = None
        return {"enabled": self.enabled, "active": self.active(), "paused": self.paused,
                "state": self.state, "error": self.error, "applied": self.applied, "rest": self.rest,
                "rest_s": self.rest_s, "decision": getattr(self, "decision", None), "last": self.last,
                "predict_ms_p50": pct(0.5), "predict_ms_p95": pct(0.95), "predictor": pi, **self.stats}


def make_loader(path: str, device: str = "cuda"):
    """Lazy predictor loader (imports torch / transformers only in the worker thread)."""
    def load():
        from qwen_avatar.emotion_predictor import EmotionPredictor
        return EmotionPredictor(path, device=device)
    return load


__all__ = ["AutoEmotion", "make_loader", "label_name"]
