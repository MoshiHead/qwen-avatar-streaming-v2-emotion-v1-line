"""Search reuse: intent matching, freshness, and whole turns through the controller.

GPU-free: the thinker, TTS and Tavily are fakes. The conversation cases come from the
v1 RunPod run (logs/version_1), where every one of these questions was searched again.
"""
import asyncio
import json
import time
import unittest
from datetime import date
from types import SimpleNamespace

import live_session
from live_session import (Connection, MicTurn, is_dangling, live_query, needs_live_data,
                          requested_search)
from search_cache import (STALE_GRACE, TTL, SearchCache, compact, earlier_results,
                          search_intent)
from tavily_search import WEB_SEARCH

TODAY = date(2026, 12, 6)


def intent(text, history=(), recent=(), today=TODAY):
    raw = requested_search(text, list(history))
    assert raw, f'not routed to search: {text!r}'
    return search_intent(text, raw, today,
                         live=needs_live_data(text) or needs_live_data(raw), recent=recent)


class IntentTests(unittest.TestCase):
    def test_v1_bitcoin_repeats_are_one_question(self):
        a = intent('so what is the bitcoin market price on 5th december in us dollar')
        b = intent('What is the Bitcoin market price on 5th December in US dollar?')
        c = intent('bitcoin price on December 5 in USD')
        self.assertEqual(a.slot, b.slot)
        self.assertEqual(a.slot, c.slot)
        self.assertEqual(a.when, '2026-12-05')
        self.assertEqual(a.ttl_class, 'historical')          # a past day's price is stable
        self.assertEqual(a.query, 'Bitcoin price in USD on 5 December 2026')

    def test_v1_usd_bdt_phrasings_are_one_question(self):
        phrasings = [
            'Can you tell me what is the exchange rate of USD to BDT?',
            'What is the exchange rate of USD to BDT?',
            'What is the US dollar to BDT exchange rate today?',
            'bdt exchange rates today is what',
            'If I want to exchange US dollar to Bangladesh Itaka then what is the rate is today?',
            "What is the today's dollar rate in Bangladesh?",
            'How much is 1 dollar in taka?',
            'USD to BDT',
        ]
        slots = {intent(p).slot for p in phrasings}
        self.assertEqual(len(slots), 1, slots)
        i = intent('bdt exchange rates today is what')
        self.assertEqual(i.kind, 'fx')
        self.assertEqual(i.ttl_class, 'fx')
        self.assertEqual(i.query, 'USD to BDT exchange rate today 6 December 2026')

    def test_unrelated_questions_never_share_a_slot(self):
        base = intent('What is the exchange rate of USD to BDT?')
        btc = intent('What is the Bitcoin market price on 5th December in US dollar?')
        others = [
            'What is the exchange rate of USD to INR?',            # other pair
            'convert 100 euros to taka',                           # other pair
            'what is the black market dollar rate in bangladesh',  # qualifier
            'what was the USD to BDT exchange rate on 1st December',  # other date
            'bitcoin price today',                                 # other date
            'ethereum price on 5th December',                      # other asset
            'bitcoin closing price on 5th December',               # qualifier
            'bitcoin price on 5th December in euros',              # other currency
            "what's the price of gold today",
            'Who won the match yesterday?',
            'latest bitcoin news',
        ]
        for text in others:
            with self.subTest(text=text):
                slot = intent(text).slot
                self.assertNotEqual(slot, base.slot)
                self.assertNotEqual(slot, btc.slot)

    def test_asset_names_without_a_price_are_topics(self):
        self.assertEqual(intent('who won the gold medal in the 100m').kind, 'topic')
        self.assertEqual(intent('latest bitcoin news').kind, 'topic')
        self.assertEqual(intent("what's the price of gold today").kind, 'price')

    def test_freshness_depends_on_the_question(self):
        self.assertEqual(intent('bitcoin price').ttl, TTL['crypto'])
        self.assertEqual(intent("what's the price of gold today").ttl, TTL['market'])
        self.assertEqual(intent('USD to BDT').ttl, TTL['fx'])
        self.assertLessEqual(intent('what is the dollar rate in bangladesh right now').ttl, 300)
        self.assertEqual(intent('Who won the match yesterday?').ttl_class, 'historical')
        self.assertEqual(intent('what is the live score of the Bangladesh cricket match').ttl_class,
                         'scores')
        self.assertEqual(intent('search the web for the height of the Eiffel Tower').ttl_class,
                         'static')

    def test_follow_ups_resolve_against_the_conversation(self):
        history = [{'role': 'user', 'content': "What is the today's dollar rate in Bangladesh?"},
                   {'role': 'assistant', 'content': 'About 124 taka.'}]
        india = intent('And in India?', history)
        self.assertEqual((india.kind, india.key[0]), ('fx', ('INR', 'USD')))
        euro = intent('what about the euro?', history)
        self.assertEqual(euro.key[0], ('BDT', 'EUR'))
        # "the dollar rate again" after a USD/BDT question means USD/BDT
        prior = intent('What is the exchange rate of USD to BDT?')
        again = intent('What was the dollar rate again?', recent=(prior,))
        self.assertEqual(again.slot, prior.slot)
        self.assertFalse(again.refresh)            # "again" = remind me, not search again

    def test_refresh_requests_bypass_the_cache(self):
        for text in ('Can you check the bitcoin price again?', 'search the dollar rate again',
                     'Is that still right? what is the usd to bdt rate',
                     "that's wrong, what is the USD to BDT exchange rate",
                     'double check the USD to BDT rate'):
            with self.subTest(text=text):
                self.assertTrue(intent(text).refresh)
        self.assertFalse(intent('What is the exchange rate of USD to BDT?').refresh)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.now = 1_000_000.0
        self.cache = SearchCache(clock=lambda: self.now)
        self.ok = {'source': 'tavily', 'status': 'ok', 'query': 'q', 'answer': '1 USD = 124.24 BDT',
                   'results': [{'title': 'Exchange Rates Now', 'url': 'https://www.exchangeratesnow.com/x',
                                'excerpt': '1 U.S. Dollar = 124.24 Bangladeshi Taka'}]}

    def test_hit_within_ttl_miss_after(self):
        i = intent('What is the exchange rate of USD to BDT?')
        self.assertIsNone(self.cache.lookup(i))
        self.cache.store(i, 'USD to BDT exchange rate', self.ok)
        self.now += 60
        hit = self.cache.lookup(intent('bdt exchange rates today is what'))
        self.assertIsNotNone(hit)
        self.assertEqual(hit.match, 'exact')
        result = hit.result()
        self.assertTrue(result['cached'])
        self.assertEqual(result['age_minutes'], 1)
        self.assertEqual(result['results'], self.ok['results'])     # sources preserved
        self.now += TTL['fx']
        self.assertIsNone(self.cache.lookup(i))

    def test_stricter_ttl_of_the_two_questions_wins(self):
        self.cache.store(intent('What is the exchange rate of USD to BDT?'), 'q', self.ok)
        self.now += 400
        self.assertIsNotNone(self.cache.lookup(intent('USD to BDT exchange rate today')))
        self.assertIsNone(self.cache.lookup(intent('what is the dollar rate in bangladesh right now')))

    def test_refresh_never_hits_but_replaces(self):
        i = intent('What is the exchange rate of USD to BDT?')
        self.cache.store(i, 'q', self.ok)
        r = intent('double check the USD to BDT rate')
        self.assertIsNone(self.cache.lookup(r))
        self.cache.store(r, 'q2', dict(self.ok, answer='new'))
        self.assertEqual(self.cache.lookup(i).entry.result['answer'], 'new')
        self.assertEqual(len(self.cache), 1)

    def test_only_successful_results_are_stored(self):
        i = intent('USD to BDT')
        for bad in ({'status': 'error', 'reason': 'HTTP 500'}, {'status': 'no_match'}, None):
            self.cache.store(i, 'q', bad)
        self.assertEqual(len(self.cache), 0)

    def test_stale_result_only_on_request_and_within_grace(self):
        i = intent('USD to BDT')
        self.cache.store(i, 'q', self.ok)
        self.now += TTL['fx'] + 10
        self.assertIsNone(self.cache.lookup(i))
        stale = self.cache.lookup(i, allow_stale=True)
        self.assertTrue(stale.stale)
        self.assertTrue(stale.result()['stale'])
        self.now += STALE_GRACE
        self.assertIsNone(self.cache.lookup(i, allow_stale=True))

    def test_similar_topics_match_and_different_ones_do_not(self):
        a = intent('Who is the current president of the United States?')
        self.cache.store(a, 'q', self.ok)
        self.assertEqual(self.cache.lookup(intent('who is the president of the united states now')).match,
                         'exact')
        for text in ('Who is the current president of France?',
                     'Who is the current vice president of the United States?',
                     'Who won the match yesterday?'):
            with self.subTest(text=text):
                self.assertIsNone(self.cache.lookup(intent(text)))
        # Same words, different numbers: never the same question.
        self.cache.store(intent('search the web for the iPhone 16 pro max launch event'), 'q', self.ok)
        self.assertIsNone(self.cache.lookup(intent('search the web for the iPhone 15 pro max launch event')))

    def test_lru_bound_and_disable_switch(self):
        cache = SearchCache(max_entries=2, clock=lambda: self.now)
        for text in ('USD to BDT', 'USD to INR', 'USD to PKR'):
            cache.store(intent(text), 'q', self.ok)
        self.assertEqual(len(cache), 2)
        self.assertIsNone(cache.lookup(intent('USD to BDT')))
        off = SearchCache(enabled=False)
        off.store(intent('USD to BDT'), 'q', self.ok)
        self.assertIsNone(off.lookup(intent('USD to BDT')))

    def test_compact_history_form_keeps_attribution(self):
        small = compact(dict(self.ok, retrieved_at='07:25'))
        self.assertEqual(small['sources'], [{'title': 'Exchange Rates Now', 'site': 'exchangeratesnow.com'}])
        self.assertNotIn('results', small)
        note = earlier_results([{'role': 'tool', 'content': json.dumps(small)}])
        self.assertIn('07:25', note)
        self.assertIn('exchangeratesnow.com', note)
        self.assertIn('124.24', note)


class QueryAndRoutingTests(unittest.TestCase):
    def test_explicit_date_is_not_replaced_by_today(self):
        """v1 run: '... on 5th december ...' was sent with '6 December 2026' appended."""
        q = live_query('bitcoin market price on 5th december in us dollar', TODAY)
        self.assertNotIn('6 December', q)
        self.assertTrue(q.endswith('2026'))
        self.assertEqual(live_query('bitcoin price on 5 December 2026', TODAY), 'bitcoin price on 5 December 2026')

    def test_dangling_scaffolding_is_removed(self):
        self.assertEqual(live_query('bdt exchange rates today is what', TODAY),
                         'bdt exchange rates 6 December 2026')

    def test_closing_price_questions_are_routed_to_search(self):
        for text in ('what is the bitcoin closing price on December 4th',
                     'what is the bitcoin market price today', 'How much is a bitcoin?'):
            with self.subTest(text=text):
                self.assertTrue(requested_search(text))

    def test_cut_off_sentences_are_dangling(self):
        for text in ('US dollar to', 'what is the price of the', 'compare taka and'):
            self.assertTrue(is_dangling(text), text)
        for text in ('What are you up to?', 'Wait,', 'Thank you.', 'US dollar to BDT', 'to'):
            self.assertFalse(is_dangling(text), text)


# ---------------------------------------------------------------- whole turns, faked models
def search_result(query, answer):
    return {'source': 'tavily', 'query': query, 'status': 'ok', 'answer': answer,
            'results': [{'title': 'StatMuse Money', 'url': 'https://www.statmuse.com/money/x',
                         'excerpt': f'{answer} (table)'}]}


class FakeSearch:
    def __init__(self, fail=False):
        self.queries, self.fail = [], fail

    async def __call__(self, query):
        self.queries.append(query)
        if self.fail:
            return {'source': 'tavily', 'query': query, 'status': 'error', 'reason': 'HTTP 503'}
        return search_result(query, f'Figure for {query}: 124.24.')


class FakeBrain:
    """Streams scripted sentences like Brain.turn; records every prompt it was given."""

    def __init__(self, script=None):
        self.tools = [WEB_SEARCH, {'type': 'function', 'function': {
            'name': 'calculate', 'parameters': {'required': ['expression'],
                                                'properties': {'expression': {}}}}}]
        self.prompts, self.script = [], list(script or [])

    def turn(self, prompt, emit, cancelled, pause=None):
        self.prompts.append(prompt)
        raw = self.script.pop(0) if self.script else None
        if raw is None:
            tool = next((json.loads(m['content']) for m in prompt.tools_ctx if m.get('role') == 'tool'), None)
            raw = (f'According to {tool["results"][0]["title"]}, it is 124.24. Rates change often.'
                   if tool else 'Sure, here is a short joke. Why did the chicken cross the road?')
        speech = live_session.PublicSpeech(lead_words=live_session.LEAD_WORDS)
        for i in range(1, len(raw) + 1):        # token-by-token streaming, as the thinker does
            for clause in speech.feed(raw[:i]):
                emit('sentence', text=clause)
        for clause in speech.feed(raw, final=True):
            emit('sentence', text=clause)
        emit('trace', raw=raw, stop_reason='eos')
        return raw


class FakeTTS:
    busy = False

    async def call(self, payload):
        return {'audios': [{'audio_b64': '', 'dur': 0.1} for _ in payload['texts']], 'ms': 1, 'rtf': 0.1}


class TurnTests(unittest.IsolatedAsyncioTestCase):
    def make(self, script=None, search=None, clock=None):
        self.now = 1_000_000.0
        self.out = []
        brain, search = FakeBrain(script), search or FakeSearch()
        cache = SearchCache(clock=clock or (lambda: self.now))
        demo = SimpleNamespace(brain=brain, tts=FakeTTS(), web_search=search, avatar=None,
                               tool_delay=0, search_cache=cache)

        async def send(data):
            self.out.append(data)
            if data['type'] == 'audio':      # the browser acknowledges playback
                asyncio.get_running_loop().call_soon(lambda: asyncio.ensure_future(
                    c.message({'type': 'played', 'seq': data['seq'], 'epoch': data['epoch']})))

        c = Connection(demo, SimpleNamespace(closed=False, send_json=send))
        return c, brain, search, cache

    async def turn(self, c, text):
        start = len(self.out)
        await c.begin(text, source='typed')
        r = c.reply
        await r.task
        for _ in range(200):
            if c.reply is None:
                break
            await asyncio.sleep(0.005)
        self.assertIsNone(c.reply, 'turn did not finish')
        new = self.out[start:]
        self.assertFalse([e for e in new if e['type'] == 'error'], new)
        spoken = [e['text'] for e in new if e['type'] == 'audio']
        reply = next(e['text'] for e in new if e['type'] == 'reply')
        return r, spoken, reply, new

    async def test_identical_question_three_times_searches_once(self):
        c, brain, search, cache = self.make()
        q = 'What is the Bitcoin market price on 5th December in US dollar?'
        r1, spoken1, reply1, _ = await self.turn(c, q)
        self.assertEqual(len(search.queries), 1)
        self.assertEqual(search.queries[0], 'Bitcoin price in USD on 5 December 2026')
        self.assertEqual(spoken1[0], 'I’ll check the web.')
        for _ in range(2):
            self.now += 60
            r, spoken, reply, events = await self.turn(c, q)
            self.assertEqual(len(search.queries), 1)                 # no new search
            self.assertNotIn('I’ll check the web.', spoken)          # nothing to wait for
            self.assertIn('StatMuse Money', reply)                   # source attribution kept
            tool = json.loads(next(m['content'] for m in r.messages if m['role'] == 'tool'))
            self.assertTrue(tool['cached'])
            self.assertEqual(tool['results'][0]['url'], 'https://www.statmuse.com/money/x')
            ready = [e for e in events if e['type'] == 'tool' and e['stage'] == 'ready']
            self.assertTrue(ready and ready[0]['result']['cached'])
        self.assertEqual(cache.stats['hits'], 2)

    async def test_differently_worded_rate_questions_search_once(self):
        c, brain, search, cache = self.make()
        for text in ('Can you tell me what is the exchange rate of USD to BDT?',
                     'What is the US dollar to BDT exchange rate today?',
                     'If I want to exchange US dollar to Bangladesh Itaka then what is the rate is today?',
                     'bdt exchange rates today is what'):
            self.now += 30
            await self.turn(c, text)
        self.assertEqual(search.queries, ['USD to BDT exchange rate today '
                                          f'{date.today().day} {date.today():%B %Y}'])

    async def test_unrelated_and_expired_questions_search_again(self):
        c, brain, search, cache = self.make()
        await self.turn(c, 'What is the exchange rate of USD to BDT?')
        await self.turn(c, 'What is the exchange rate of USD to INR?')       # unrelated pair
        await self.turn(c, 'what is the ethereum price today')               # unrelated asset
        self.assertEqual(len(search.queries), 3)
        self.now += TTL['fx'] + 1                                            # rate has expired
        await self.turn(c, 'What is the exchange rate of USD to BDT?')
        self.assertEqual(len(search.queries), 4)
        await self.turn(c, 'Can you check the USD to BDT exchange rate again?')   # explicit refresh
        self.assertEqual(len(search.queries), 5)

    async def test_general_conversation_is_untouched(self):
        c, brain, search, cache = self.make()
        r, spoken, reply, events = await self.turn(c, 'Tell me a joke')
        self.assertEqual(search.queries, [])
        self.assertEqual(brain.prompts[0].available_tools, [])
        self.assertTrue(spoken)                                   # streamed to TTS clause by clause
        self.assertEqual(' '.join(spoken).split(), reply.split())
        self.assertFalse(any(e['type'] == 'tool' for e in events))
        self.assertEqual(list(c.history)[-1][-1]['content'], reply)

    async def test_history_keeps_compact_results_but_not_our_announcement(self):
        c, brain, search, cache = self.make()
        await self.turn(c, 'What is the exchange rate of USD to BDT?')
        turn = list(c.history)[-1]
        self.assertFalse(turn[-1]['content'].startswith('I’ll check the web'))
        tool = json.loads(next(m['content'] for m in turn if m['role'] == 'tool'))
        self.assertNotIn('results', tool)
        self.assertEqual(tool['sources'][0]['site'], 'statmuse.com')
        call = next(m for m in turn if m.get('tool_calls'))
        self.assertEqual(call['content'], '')
        # A later chat turn still sees the earlier result through history
        await self.turn(c, 'Thanks, tell me a joke')
        self.assertTrue(any(m.get('role') == 'tool' for m in brain.prompts[-1].history))

    async def test_v1_epoch7_repeat_search_is_recovered(self):
        """The model answered a good result with "I'll check the web." + a second search."""
        again = ("I'll check the web.\n\n<tool_call>\n<function=web_search>\n<parameter=query>\n"
                 'exchange rate of USD to BDT\n</parameter>\n</function>\n</tool_call>')
        c, brain, search, cache = self.make(script=[again])
        r, spoken, reply, events = await self.turn(c, 'Can you tell me what is the exchange rate of USD to BDT?')
        self.assertEqual(spoken.count('I’ll check the web.') + spoken.count("I'll check the web."), 1)
        self.assertNotIn('didn’t turn up', reply)
        self.assertIn('124.24', reply)
        self.assertEqual(len(brain.prompts), 2)
        self.assertEqual(brain.prompts[1].note, live_session.ANSWER_NUDGE)
        self.assertEqual(len(search.queries), 1)

    async def test_repeat_search_twice_falls_back_to_the_summary(self):
        again = ('<tool_call>\n<function=web_search>\n<parameter=query>\nx\n</parameter>\n'
                 '</function>\n</tool_call>')
        c, brain, search, cache = self.make(script=[again, again])
        r, spoken, reply, events = await self.turn(c, 'What is the exchange rate of USD to BDT?')
        self.assertIn('Here’s what I found:', reply)
        self.assertIn('124.24', reply)

    async def test_failed_search_uses_an_earlier_result_marked_stale(self):
        c, brain, search, cache = self.make()
        await self.turn(c, 'What is the exchange rate of USD to BDT?')
        self.now += TTL['fx'] + 60
        search.fail = True
        r, spoken, reply, events = await self.turn(c, 'What is the exchange rate of USD to BDT?')
        tool = json.loads(next(m['content'] for m in r.messages if m['role'] == 'tool'))
        self.assertTrue(tool['stale'])
        self.assertIn('124.24', reply)
        self.assertEqual(len(search.queries), 2)

    async def test_failed_search_without_earlier_result_says_so(self):
        c, brain, search, cache = self.make(search=FakeSearch(fail=True))
        r, spoken, reply, events = await self.turn(c, 'What is the exchange rate of USD to BDT?')
        self.assertIn('couldn’t verify', reply)
        self.assertEqual(len(cache), 0)

    async def test_cancelled_search_result_is_still_reused(self):
        """v1 run, epoch 6: the reply was interrupted; asking again searched again."""
        c, brain, search, cache = self.make()
        await c.begin('What is the Bitcoin market price on 5th December in US dollar?', source='typed')
        r = c.reply
        while not r.messages:
            await asyncio.sleep(0.005)
        await c.cancel('voice interruption')
        await asyncio.sleep(0.01)
        await self.turn(c, 'What is the Bitcoin market price on 5th December in US dollar?')
        self.assertEqual(len(search.queries), 1)


class DanglingJoinTests(unittest.IsolatedAsyncioTestCase):
    async def test_v1_split_sentence_is_joined_into_one_turn(self):
        """v1 run: 'US dollar to' ‖ 'bdt exchange rates today is what' became two turns."""
        out, begun = [], []

        async def send(data):
            out.append(data)

        texts = iter(['US dollar to', 'bdt exchange rates today is what'])

        async def asr(_):
            t = next(texts)
            return {'text': t, 'words': [{'w': w} for w in t.split()]}

        c = Connection(SimpleNamespace(input=SimpleNamespace(call=asr)),
                       SimpleNamespace(closed=False, send_json=send))

        async def begin(text, words=(), *, reason='new request', source='unknown'):
            begun.append(text)
        c.begin = begin
        first = MicTurn(time.monotonic(), None)
        second = MicTurn(time.monotonic(), None)     # continuation began right away
        await c.transcribe(b'\x00\x00', first, 0)
        self.assertEqual(begun, [])
        await c.transcribe(b'\x00\x00', second, 0)
        self.assertEqual(begun, ['US dollar to bdt exchange rates today is what'])
        raw = requested_search(begun[0])
        i = search_intent(begun[0], raw, TODAY, live=True)
        self.assertEqual(i.key[0], ('BDT', 'USD'))

    async def test_dangling_without_continuation_is_still_answered(self):
        hold, live_session.FRAGMENT_HOLD = live_session.FRAGMENT_HOLD, 0.01
        try:
            begun = []

            async def send(_):
                pass

            async def asr(_):
                return {'text': 'compare taka and', 'words': []}

            c = Connection(SimpleNamespace(input=SimpleNamespace(call=asr)),
                           SimpleNamespace(closed=False, send_json=send))

            async def begin(text, words=(), *, reason='new request', source='unknown'):
                begun.append(text)
            c.begin = begin
            await c.transcribe(b'\x00\x00', MicTurn(time.monotonic(), None), 0)
            await asyncio.sleep(0.05)
            self.assertEqual(begun, ['compare taka and'])
            self.assertIsNone(c.fragment)
        finally:
            live_session.FRAGMENT_HOLD = hold


if __name__ == '__main__':
    unittest.main()
