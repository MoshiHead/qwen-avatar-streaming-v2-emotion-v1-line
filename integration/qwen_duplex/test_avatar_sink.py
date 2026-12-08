"""Avatar sink and controller contracts against a fake avatar service (no GPU, no models)."""
import asyncio
import base64
import io
import json
import struct
import unittest
import wave
from types import SimpleNamespace

from aiohttp import WSMsgType, web

from avatar_sink import AvatarSink
from live_session import SEARCH_ACK, Connection, Reply, code_spoken, found_line


def wav_b64(samples, rate=24000):
    b = io.BytesIO()
    with wave.open(b, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack(f'<{len(samples)}h', *samples))
    return base64.b64encode(b.getvalue()).decode()


class FakeService:
    """Speaks the qwen_avatar service protocol: hello, then one ADAV packet per QSPK clause."""

    def __init__(self, **hello):
        self.binary, self.text = [], []
        self.ready = asyncio.Event()
        self.hello = hello

    async def handle(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_str(json.dumps({'type': 'hello', 'lookahead_ms': 160, 'gain': 1.1, **self.hello}))
        self.ready.set()
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                self.binary.append(msg.data)
                epoch, seq = struct.unpack_from('<II', msg.data, 4)
                await ws.send_bytes(b'ADAV' + struct.pack('<I', epoch) + b'AV01' + bytes(40) + bytes([seq]))
            elif msg.type == WSMsgType.TEXT:
                self.text.append(json.loads(msg.data))
        return ws

    async def __aenter__(self):
        app = web.Application()
        app.router.add_get('/ws/agent', self.handle)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, '127.0.0.1', 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc):
        await self.runner.cleanup()


async def until(cond, timeout=3.0):
    t = asyncio.get_running_loop().time() + timeout
    while not cond():
        if asyncio.get_running_loop().time() > t:
            raise AssertionError('timed out')
        await asyncio.sleep(0.01)


class SinkTests(unittest.IsolatedAsyncioTestCase):
    async def test_protocol_roundtrip(self):
        relayed = []

        async def relay(packet):
            relayed.append(packet)

        async with FakeService() as svc:
            sink = AvatarSink(f'http://127.0.0.1:{svc.port}', relay, retry_s=0.05)
            await sink.start()
            await until(lambda: sink.available and sink.hello)
            self.assertEqual(sink.hello['lookahead_ms'], 160)
            await sink.set_viewer(True)
            self.assertTrue(await sink.speak_wav(wav_b64([1, -2, 3]), 7, 2))
            await sink.cancel(7)
            await until(lambda: relayed and len(svc.text) >= 3)
            magic, epoch, seq, rate = struct.unpack_from('<4sIII', svc.binary[0])
            self.assertEqual((magic, epoch, seq, rate), (b'QSPK', 7, 2, 24000))
            self.assertEqual(svc.binary[0][16:], struct.pack('<3h', 1, -2, 3))
            self.assertEqual(svc.text[0], {'type': 'viewer', 'on': False})   # sent on connect
            self.assertEqual(svc.text[1], {'type': 'viewer', 'on': True})
            self.assertEqual(svc.text[2], {'type': 'cancel', 'epoch': 7})
            self.assertEqual(relayed[0][:4], b'ADAV')                        # relayed untouched
            self.assertEqual(struct.unpack_from('<I', relayed[0], 4)[0], 7)
            await sink.close()

    async def test_clause_text_message(self):
        async with FakeService() as svc:                       # an older service / no predictor
            sink = AvatarSink(f'http://127.0.0.1:{svc.port}', None, retry_s=0.05)
            await sink.start()
            await until(lambda: sink.available and sink.hello)
            self.assertFalse(sink.wants_text)
            self.assertFalse(await sink.speak_text(4, 1, 'Hello.'))
            await sink.close()
        async with FakeService(emotion_auto={'state': 'ready'}) as svc:
            sink = AvatarSink(f'http://127.0.0.1:{svc.port}', None, retry_s=0.05)
            await sink.start()
            await until(lambda: sink.available and sink.hello)
            self.assertTrue(sink.wants_text)
            self.assertTrue(await sink.speak_text(4, 2, 'Oh no, I am sorry.', user='My cat died.',
                                                  prev='Hi there.'))
            await until(lambda: any(m.get('type') == 'text' for m in svc.text))
            msg = next(m for m in svc.text if m.get('type') == 'text')
            self.assertEqual(msg, {'type': 'text', 'epoch': 4, 'seq': 2, 'text': 'Oh no, I am sorry.',
                                   'user': 'My cat died.', 'prev': 'Hi there.', 'code': False})
            await sink.close()

    async def test_unavailable_service_never_blocks(self):
        sink = AvatarSink('ws://127.0.0.1:9', None, retry_s=0.05)
        await asyncio.wait_for(sink.start(), 0.5)
        await asyncio.sleep(0.1)
        self.assertFalse(sink.available)
        self.assertFalse(await sink.speak_wav(wav_b64([1]), 1, 1))
        self.assertFalse(await sink.speak_text(1, 1, 'Hello.'))
        await sink.cancel(1)                     # no-op, no exception
        await sink.close()


class ControllerAvatarTests(unittest.IsolatedAsyncioTestCase):
    def connection(self, avatar_ok):
        out, avatar = [], SimpleNamespace(calls=[])

        async def speak_wav(b64, epoch, seq):
            avatar.calls.append(('speak', epoch, seq))
            return avatar_ok

        async def cancel(epoch):
            avatar.calls.append(('cancel', epoch))

        avatar.speak_wav, avatar.cancel = speak_wav, cancel

        async def tts(_payload):
            return {'audio_b64': wav_b64([0] * 480), 'dur': 0.02, 'ms': 5, 'rtf': 0.2}

        async def send(data):
            out.append(data)

        demo = SimpleNamespace(avatar=avatar, tts=SimpleNamespace(call=tts))
        return Connection(demo, SimpleNamespace(closed=False, send_json=send)), out, avatar

    async def test_clause_goes_to_avatar_with_text_for_the_page(self):
        c, out, avatar = self.connection(True)
        r = c.reply = Reply(3, 'question')
        r.speech.put_nowait('Hello there.')
        r.speech.put_nowait(None)
        await c.speak(r)
        self.assertEqual(avatar.calls, [('speak', 3, 1)])
        kinds = [m['type'] for m in out]
        self.assertIn('avatar_clause', kinds)
        self.assertNotIn('audio', kinds)
        clause = next(m for m in out if m['type'] == 'avatar_clause')
        self.assertEqual((clause['epoch'], clause['seq'], clause['text']), (3, 1, 'Hello there.'))
        # the browser acknowledges avatar playback exactly like browser audio
        await c.message({'type': 'played', 'seq': 1, 'epoch': 3})
        self.assertEqual(r.heard, {1: 'Hello there.'})

    async def test_falls_back_to_browser_audio(self):
        c, out, _ = self.connection(False)
        r = c.reply = Reply(4, 'question')
        r.speech.put_nowait('Fallback.')
        r.speech.put_nowait(None)
        await c.speak(r)
        self.assertEqual([m['type'] for m in out if m['type'] in ('audio', 'avatar_clause')], ['audio'])

    async def test_clause_text_precedes_its_audio(self):
        c, out, avatar = self.connection(True)

        async def speak_text(epoch, seq, text, user='', prev='', code=False):
            avatar.calls.append(('text', epoch, seq, text, user, prev, code))
            return True

        avatar.speak_text, avatar.wants_text = speak_text, True
        c.history.append([{'role': 'user', 'content': 'Hi'},
                          {'role': 'assistant', 'content': 'Hello! How can I help?'}])
        r = c.reply = Reply(6, 'what is the dollar rate')
        r.speech.put_nowait(SEARCH_ACK)
        r.speech.put_nowait('It is about one hundred twenty taka.')
        r.speech.put_nowait(None)
        await c.speak(r)
        ctx = ('what is the dollar rate', 'Hello! How can I help?')
        self.assertEqual(avatar.calls, [('text', 6, 1, SEARCH_ACK, *ctx, True), ('speak', 6, 1),
                                        ('text', 6, 2, 'It is about one hundred twenty taka.', *ctx, False),
                                        ('speak', 6, 2)])

    async def test_no_text_unless_the_avatar_wants_it(self):
        c, out, avatar = self.connection(True)

        async def speak_text(*a, **k):
            avatar.calls.append(('text',))
            return True

        avatar.speak_text = speak_text                  # no wants_text (e.g. a mock): text is not sent
        r = c.reply = Reply(7, 'question')
        r.speech.put_nowait('Hello there.')
        r.speech.put_nowait(None)
        await c.speak(r)
        self.assertEqual(avatar.calls, [('speak', 7, 1)])

    def test_code_spoken_lines(self):
        self.assertTrue(code_spoken(SEARCH_ACK))
        self.assertTrue(code_spoken(found_line({'answer': 'The rate is 122 taka. More text.'})))
        self.assertTrue(code_spoken('This is a demo forecast, not live weather.'))
        self.assertFalse(code_spoken('I am so sorry to hear that.'))

    async def test_cancel_reaches_the_avatar(self):
        c, out, avatar = self.connection(True)
        c.reply = Reply(5, 'question')
        await c.cancel('new request')
        self.assertIn(('cancel', 5), avatar.calls)
        self.assertEqual(out[0], {'type': 'cancel', 'epoch': 5, 'reason': 'new request'})


if __name__ == '__main__':
    unittest.main()
