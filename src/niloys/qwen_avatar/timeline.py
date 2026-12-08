"""Torch-free real-time plumbing for the Qwen avatar service.

Units: 24 kHz mono. One STEP = 1920 samples = 80 ms = one Mimi frame = one student step
= two 25 fps video frames. Each video frame travels in its own packet together with the
HALF step (960 samples, 40 ms) of audio it belongs to, so audio and video can never drift
apart on the way to the browser.

Wire formats
------------
agent -> service (binary):  b"QSPK" | u32 epoch | u32 seq | u32 sample_rate | int16 PCM
agent -> service (text):    {"type": "cancel", "epoch": E}
                            {"type": "viewer", "on": true|false}
                            {"type": "reset"}
service -> agent (binary):  b"ADAV" | u32 epoch | AV01 packet
    AV01 (44-byte header '<4s10I', the speech2face ws_av_binary_codec layout):
        magic 'AV01', version 1, frame_number, step, gen_ms, sample_rate,
        jpeg_len, pcm_len, text_len (0), flags (the chunks_done slot), seq (reserved slot)
    then jpeg | pcm_s16le
    epoch = 0 for silence (always shown); otherwise the Qwen reply epoch, so a browser
    can drop everything <= a cancelled epoch.
    flags: FLAG_FIRST (first packet of a clause), FLAG_LAST (last), FLAG_SPEECH.
"""
from __future__ import annotations

import struct
import threading
import time
from collections import deque
from typing import NamedTuple

import numpy as np

SR = 24_000
STEP = 1920
HALF = 960
STEP_S = STEP / SR

FLAG_FIRST = 1
FLAG_LAST = 2
FLAG_SPEECH = 4

AV_HEADER = struct.Struct("<4s10I")
ADAV_HEADER = struct.Struct("<4sI")
QSPK_HEADER = struct.Struct("<4sIII")


class Tag(NamedTuple):
    epoch: int = 0
    seq: int = 0
    flags: int = 0


SILENT = Tag()


# ---------------------------------------------------------------- packets

def pack_packet(epoch: int, frame: int, step: int, gen_ms: int, jpeg: bytes,
                pcm_i16: bytes, flags: int, seq: int, sample_rate: int = SR) -> bytes:
    hdr = AV_HEADER.pack(b"AV01", 1, frame & 0xFFFFFFFF, step & 0xFFFFFFFF,
                         max(0, int(gen_ms)) & 0xFFFFFFFF, sample_rate, len(jpeg),
                         len(pcm_i16), 0, flags & 0xFFFFFFFF, seq & 0xFFFFFFFF)
    return ADAV_HEADER.pack(b"ADAV", epoch & 0xFFFFFFFF) + hdr + jpeg + pcm_i16


def parse_packet(data: bytes) -> dict | None:
    """Inverse of pack_packet (tests, tools). None if malformed."""
    if len(data) < ADAV_HEADER.size + AV_HEADER.size or data[:4] != b"ADAV":
        return None
    _, epoch = ADAV_HEADER.unpack_from(data, 0)
    off = ADAV_HEADER.size
    (magic, ver, frame, step, gen_ms, sr, jl, pl, tl, flags, seq) = AV_HEADER.unpack_from(data, off)
    if magic != b"AV01" or ver != 1:
        return None
    body = off + AV_HEADER.size
    if body + jl + pl + tl > len(data):
        return None
    return {"epoch": epoch, "frame": frame, "step": step, "gen_ms": gen_ms, "sr": sr,
            "flags": flags, "seq": seq, "jpeg": data[body:body + jl],
            "pcm": data[body + jl:body + jl + pl]}


def pack_speech(epoch: int, seq: int, pcm_i16: np.ndarray | bytes, sample_rate: int = SR) -> bytes:
    raw = pcm_i16 if isinstance(pcm_i16, (bytes, bytearray)) else \
        np.ascontiguousarray(pcm_i16, dtype=np.int16).tobytes()
    return QSPK_HEADER.pack(b"QSPK", epoch, seq, sample_rate) + bytes(raw)


def parse_speech(data: bytes):
    """-> (epoch, seq, sample_rate, int16 array) or None."""
    if len(data) < QSPK_HEADER.size or data[:4] != b"QSPK":
        return None
    _, epoch, seq, sr = QSPK_HEADER.unpack_from(data, 0)
    body = data[QSPK_HEADER.size:]
    if len(body) % 2:
        body = body[:-1]
    return epoch, seq, sr, np.frombuffer(body, dtype=np.int16).copy()


# ---------------------------------------------------------------- segment FIFO

class _Segment:
    __slots__ = ("epoch", "seq", "pcm", "pos")

    def __init__(self, epoch, seq, pcm):
        self.epoch, self.seq, self.pcm, self.pos = epoch, seq, pcm, 0


class SegmentFifo:
    """Queued clauses waiting to be spoken. Thread-safe.

    Every clause is zero-padded to a whole number of HALF packets, so each 40 ms packet
    belongs to exactly one clause (or to silence) and can carry one (epoch, seq) tag. That
    adds at most 40 ms of silence after a clause.
    """

    def __init__(self, max_queue_s: float = 120.0):
        self._lock = threading.Lock()
        self._q: deque[_Segment] = deque()
        self.cancelled = 0            # segments with epoch <= this are refused
        self.max_samples = int(max_queue_s * SR)
        self.rejected = 0

    def push(self, epoch: int, seq: int, pcm_i16: np.ndarray) -> bool:
        pcm = np.asarray(pcm_i16, dtype=np.int16).reshape(-1)
        if pcm.size == 0 or epoch <= 0:
            return False
        pad = (-pcm.size) % HALF
        if pad:
            pcm = np.concatenate([pcm, np.zeros(pad, np.int16)])
        with self._lock:
            if epoch <= self.cancelled or self._queued() + pcm.size > self.max_samples:
                self.rejected += 1
                return False
            self._q.append(_Segment(int(epoch), int(seq), pcm))
        return True

    def cancel(self, epoch: int) -> int:
        """Drop queued speech of every epoch <= epoch; refuse it later. -> samples dropped."""
        with self._lock:
            self.cancelled = max(self.cancelled, int(epoch))
            keep = deque(s for s in self._q if s.epoch > self.cancelled)
            dropped = sum(s.pcm.size - s.pos for s in self._q if s.epoch <= self.cancelled)
            self._q = keep
            return dropped

    def clear(self) -> None:
        """Drop everything queued (epoch bookkeeping unchanged)."""
        with self._lock:
            self._q.clear()

    def reset(self) -> None:
        """New agent connection: epochs restart, forget everything."""
        with self._lock:
            self._q.clear()
            self.cancelled = 0

    def _queued(self) -> int:
        return sum(s.pcm.size - s.pos for s in self._q)

    def queued_samples(self) -> int:
        with self._lock:
            return self._queued()

    def take_half(self) -> tuple[np.ndarray, Tag]:
        with self._lock:
            if not self._q:
                return np.zeros(HALF, np.int16), SILENT
            s = self._q[0]
            chunk = s.pcm[s.pos:s.pos + HALF]
            flags = FLAG_SPEECH | (FLAG_FIRST if s.pos == 0 else 0)
            s.pos += HALF
            if s.pos >= s.pcm.size:
                flags |= FLAG_LAST
                self._q.popleft()
            return chunk, Tag(s.epoch, s.seq, flags)

    def take_step(self) -> tuple[np.ndarray, tuple[Tag, Tag]]:
        """-> (int16[1920], (tag of first half, tag of second half))."""
        a, ta = self.take_half()
        b, tb = self.take_half()
        return np.concatenate([a, b]), (ta, tb)


# ---------------------------------------------------------------- pacing

class Pacer:
    """12.5 Hz production clock that may run `lead` steps ahead of the wall clock.

    `next_t` is the wall time at which the next step is due to be *heard* (modulo the
    browser's constant jitter buffer). A step may be produced once next_t - lead*period
    has passed. If production falls more than `max_behind` seconds late (GPU stall), the
    clock re-anchors instead of bursting to catch up; the browser re-buffers once.
    """

    def __init__(self, period: float = STEP_S, lead: int = 1, max_behind: float = 0.5,
                 clock=time.perf_counter):
        self.period, self.lead, self.max_behind, self.clock = period, max(0, lead), max_behind, clock
        self.next_t = clock()
        self.resyncs = 0

    def reset(self) -> None:
        self.next_t = self.clock()

    def wait_s(self) -> float:
        """Seconds until the next step may be produced (<= 0: produce now)."""
        return self.next_t - self.lead * self.period - self.clock()

    def advance(self) -> None:
        self.next_t += self.period
        now = self.clock()
        if self.next_t < now - self.max_behind:
            self.next_t = now
            self.resyncs += 1


class DelayLine:
    """Audio waits here for the L steps of lookahead the student needs.

    The student consumes audio step t and emits the motion of step t-L, so audio step t
    must be held back L steps. push() returns the (pcm, tags) to emit with the motion just
    produced, or None while the line is still filling.
    """

    def __init__(self, lookahead: int):
        self.L = int(lookahead)
        self.items: deque = deque()

    def push(self, pcm: np.ndarray, tags) -> tuple | None:
        self.items.append((pcm, tags))
        if len(self.items) > self.L:
            return self.items.popleft()
        return None

    def mute(self, epoch: int) -> int:
        """Silence held audio of epochs <= epoch (barge-in). -> steps muted."""
        n = 0
        for i, (pcm, tags) in enumerate(self.items):
            if any(t.epoch and t.epoch <= epoch for t in tags):
                new_tags = tuple(SILENT if (t.epoch and t.epoch <= epoch) else t for t in tags)
                pcm = pcm.copy()
                for h, t in enumerate(tags):
                    if t.epoch and t.epoch <= epoch:
                        pcm[h * HALF:(h + 1) * HALF] = 0
                self.items[i] = (pcm, new_tags)
                n += 1
        return n

    def clear(self) -> None:
        self.items.clear()


def i16_to_f32(pcm: np.ndarray) -> np.ndarray:
    return np.asarray(pcm, dtype=np.float32) / 32768.0


def f32_to_i16(pcm: np.ndarray) -> np.ndarray:
    return (np.clip(np.asarray(pcm, dtype=np.float32), -1.0, 1.0) * 32767.0).astype(np.int16)
