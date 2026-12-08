"""Bridge Aiden's TTS to the IMTalker avatar service (speech2face: qwen_avatar/service.py).

The service turns clause audio straight into lip-synced video: Mimi encoder features ->
audio-to-motion student -> distilled renderer. PersonaPlex is not involved at runtime.

This sink
  * keeps ONE websocket to <origin>/ws/agent, reconnecting in the background; start()
    never blocks or fails, so the voice demo runs with or without the avatar;
  * sends each synthesised clause as  b"QSPK" | u32 epoch | u32 seq | u32 rate | PCM16;
  * relays the service's packets to the browser unchanged:
        b"ADAV" | u32 epoch | AV01 (44-byte header, JPEG frame, 40 ms of PCM16 @ 24 kHz)
    AV01's chunks_done slot carries flags (1 first, 2 last packet of a clause, 4 speech)
    and its reserved slot the clause seq; epoch 0 is silence / idle motion;
  * forwards barge-in (cancel epoch) and whether a browser is watching (viewer), so the
    service renders nothing while no one is connected;
  * sends each clause's TEXT before its TTS ({"type":"text",epoch,seq,text,user,prev}) so a
    service with an emotion predictor (AVATAR_EMOTION_PREDICTOR) picks the avatar's emotion
    from Aiden's reply while the audio is synthesised; older services ignore the message.
The browser plays the packets on an audio clock and reports playing/played per clause
exactly as in browser-audio mode, so the controller's pacing and transcript logic are the
same in both modes.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import struct
import wave

import aiohttp

RATE = 24000
QSPK = struct.Struct('<4sIII')
LOG = logging.getLogger('aiden.avatar')


def wav_to_pcm(b64wav: str) -> tuple[bytes, int]:
    """Base64 WAV -> (mono PCM16 bytes, sample rate)."""
    with wave.open(io.BytesIO(base64.b64decode(b64wav))) as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError('TTS audio must be mono PCM16')
        return w.readframes(w.getnframes()), w.getframerate()


class AvatarSink:
    def __init__(self, origin, relay, retry_s=2.0):
        origin = origin.rstrip('/')
        if origin.startswith('http'):
            origin = 'ws' + origin[4:]
        self.origin = origin
        self.relay = relay              # async (packet: bytes) -> None
        self.retry_s = retry_s
        self.session = None
        self.ws = None
        self.task = None
        self.viewer = False
        self.hello = None
        self.clauses = 0
        self._was_up = None

    @property
    def available(self):
        return self.ws is not None and not self.ws.closed

    @property
    def wants_text(self):
        """True when the connected service runs an emotion predictor (its hello has emotion_auto):
        only then is the clause text sent (older services / no predictor: nothing changes)."""
        return bool(self.available and self.hello and self.hello.get('emotion_auto'))

    # ---------------- connection
    async def start(self):
        """Start the background connect loop (returns at once; safe to call repeatedly)."""
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._run())

    async def _run(self):
        while True:
            try:
                if self.session is None or self.session.closed:
                    self.session = aiohttp.ClientSession()
                ws = await self.session.ws_connect(self.origin + '/ws/agent', max_msg_size=0,
                                                   heartbeat=20)
                self.ws = ws
                self._state(True)
                await self._send_json({'type': 'viewer', 'on': self.viewer})
                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.BINARY:
                        try:
                            await self.relay(msg.data)
                        except Exception as exc:
                            LOG.debug('avatar relay failed: %r', exc)
                    elif msg.type == aiohttp.WSMsgType.TEXT:
                        try:
                            data = json.loads(msg.data)
                        except ValueError:
                            continue
                        if data.get('type') == 'hello':
                            self.hello = data
                            print(f'AVATAR_CONNECTED {self.origin} lookahead={data.get("lookahead_ms")}ms '
                                  f'gain={data.get("gain")}', flush=True)
                        elif data.get('type') == 'rejected':
                            LOG.warning('avatar refused a clause (%s bytes)', data.get('bytes'))
                        elif data.get('type') == 'emotion_auto':
                            print(f'AVATAR_EMOTION {data.get("emotion")} reason={data.get("reason")} '
                                  f'p={data.get("p")} epoch={data.get("epoch")} seq={data.get("seq")}'
                                  f'{" late" if data.get("late") else ""}', flush=True)
                    elif msg.type in (aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.CLOSE):
                        break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._was_up is not False:
                    print(f'AVATAR_UNAVAILABLE {self.origin}: {exc!r} (retrying every '
                          f'{self.retry_s:.0f}s; replies use browser audio meanwhile)', flush=True)
            finally:
                self.ws = None
            self._state(False)
            await asyncio.sleep(self.retry_s)

    def _state(self, up):
        if up != self._was_up and up is False and self._was_up:
            print(f'AVATAR_DISCONNECTED {self.origin}', flush=True)
        self._was_up = up

    async def _send_json(self, obj) -> bool:
        ws = self.ws
        if ws is None or ws.closed:
            return False
        try:
            await ws.send_str(json.dumps(obj))
            return True
        except Exception:
            return False

    async def close(self):
        ws = self.ws
        if ws is not None and not ws.closed:
            await ws.close()            # ends the read loop cleanly
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        if self.session is not None and not self.session.closed:
            await self.session.close()

    # ---------------- public API
    async def speak_wav(self, b64wav: str, epoch: int, seq: int) -> bool:
        """Queue one clause. False if the avatar cannot take it (caller falls back)."""
        ws = self.ws
        if ws is None or ws.closed:
            return False
        pcm, rate = wav_to_pcm(b64wav)
        if not pcm:
            return False
        try:
            await ws.send_bytes(QSPK.pack(b'QSPK', int(epoch), int(seq), int(rate)) + pcm)
        except Exception:
            return False
        self.clauses += 1
        return True

    async def speak_text(self, epoch: int, seq: int, text: str, user: str = '', prev: str = '',
                         code: bool = False) -> bool:
        """The clause text, sent BEFORE its audio (auto emotion). Never blocks speech."""
        if not self.wants_text:
            return False
        return await self._send_json({'type': 'text', 'epoch': int(epoch), 'seq': int(seq),
                                      'text': str(text), 'user': str(user or '')[-600:],
                                      'prev': str(prev or '')[-600:], 'code': bool(code)})

    async def cancel(self, epoch: int):
        """Barge-in: drop queued and held audio of this reply and every earlier one."""
        await self._send_json({'type': 'cancel', 'epoch': int(epoch)})

    async def set_viewer(self, on: bool):
        self.viewer = bool(on)
        await self._send_json({'type': 'viewer', 'on': self.viewer})

    async def end_reply(self):
        """Nothing to flush: the service plays silence as soon as its queue drains."""
        return
