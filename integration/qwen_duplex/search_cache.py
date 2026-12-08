"""Search intent matching and a freshness-aware cache for the live web-search tool.

v1 RunPod run (logs/version_1): every live question went to Tavily again, even the same
question asked three times in two minutes ("What is the Bitcoin market price on 5th
December in US dollar?") and four phrasings of the USD/BDT rate. Each repeat cost Tavily
credits (2 per advanced search) and 2-5 s of waiting.

This module decides whether two questions ask for the *same* information:

* `fx`    currency pair + date        "USD to BDT", "dollar rate in Bangladesh", "bdt exchange rate"
* `price` asset + currency + date     "Bitcoin price on 5th December in US dollar", "gold price"
* `topic` content words + date        anything else ("who won the match yesterday")

`fx` and `price` must match exactly on every field (pair, asset, currency, date and
qualifiers such as "closing" or "black market"). `topic` needs the same date, the same
numbers and a content-word Jaccard similarity >= 0.8. A miss only costs one search; a
false hit gives a wrong answer, so every rule errs towards a miss.

Freshness depends on what was asked: a past day's closing price is stable for a day, an
exchange rate for 30 minutes, a crypto price for 5 minutes, a live score for 2 minutes.
"Check again", "is that still right?", "that's wrong" bypass the cache. Only successful
results are stored; an expired entry is used only if a new search fails, and is then
marked stale so the reply says how old it is.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta


def _seconds(name, default):
    try:
        return max(0.0, float(os.environ.get(name, default)))
    except ValueError:
        return float(default)


# Freshness limits in seconds (environment overrides; 0 disables reuse for that class).
TTL = {
    'crypto': _seconds('AIDEN_CACHE_TTL_CRYPTO', 300),        # BTC/ETH spot price
    'market': _seconds('AIDEN_CACHE_TTL_MARKET', 600),        # gold, oil, other assets
    'fx': _seconds('AIDEN_CACHE_TTL_FX', 1800),               # exchange rates
    'live': _seconds('AIDEN_CACHE_TTL_LIVE', 600),            # news, office holders, "latest"
    'scores': _seconds('AIDEN_CACHE_TTL_SCORES', 120),        # matches in progress
    'historical': _seconds('AIDEN_CACHE_TTL_HISTORICAL', 86400),   # a past day's figure
    'static': _seconds('AIDEN_CACHE_TTL_STATIC', 21600),      # explicit searches for facts
}
REALTIME_TTL = _seconds('AIDEN_CACHE_TTL_REALTIME', 300)      # "right now", "live", "currently"
STALE_GRACE = _seconds('AIDEN_CACHE_STALE_S', 21600)          # used only if a new search fails
MAX_ENTRIES = int(_seconds('AIDEN_CACHE_MAX', 64))
TOPIC_MIN_SIMILARITY = 0.8
ENABLED = os.environ.get('AIDEN_SEARCH_CACHE', '1').strip().lower() not in ('0', 'false', 'off', 'no')

# ---- vocabulary -------------------------------------------------------------------------
# Longest phrases first: a matched span is blanked so "singapore dollar" is not also
# "singapore" (country) and "dollar" (USD).
FIAT = [
    ('bangladeshi taka', 'BDT'), ('bangladesh taka', 'BDT'), ('taka', 'BDT'), ('bdt', 'BDT'),
    ('australian dollar', 'AUD'), ('canadian dollar', 'CAD'), ('singapore dollar', 'SGD'),
    ('hong kong dollar', 'HKD'), ('new zealand dollar', 'NZD'),
    ('us dollar', 'USD'), ('u s dollar', 'USD'), ('american dollar', 'USD'), ('usd', 'USD'),
    ('aud', 'AUD'), ('cad', 'CAD'), ('sgd', 'SGD'), ('hkd', 'HKD'), ('nzd', 'NZD'),
    ('dollar', 'USD'),
    ('euro', 'EUR'), ('eur', 'EUR'),
    ('british pound', 'GBP'), ('pound sterling', 'GBP'), ('sterling', 'GBP'), ('pound', 'GBP'),
    ('gbp', 'GBP'),
    ('japanese yen', 'JPY'), ('yen', 'JPY'), ('jpy', 'JPY'),
    ('chinese yuan', 'CNY'), ('yuan', 'CNY'), ('renminbi', 'CNY'), ('rmb', 'CNY'), ('cny', 'CNY'),
    ('pakistani rupee', 'PKR'), ('sri lankan rupee', 'LKR'), ('nepalese rupee', 'NPR'),
    ('nepali rupee', 'NPR'), ('indian rupee', 'INR'), ('rupee', 'INR'), ('inr', 'INR'),
    ('pkr', 'PKR'), ('lkr', 'LKR'), ('npr', 'NPR'),
    ('qatari riyal', 'QAR'), ('saudi riyal', 'SAR'), ('riyal', 'SAR'), ('sar', 'SAR'), ('qar', 'QAR'),
    ('uae dirham', 'AED'), ('dirham', 'AED'), ('aed', 'AED'),
    ('malaysian ringgit', 'MYR'), ('ringgit', 'MYR'), ('myr', 'MYR'),
    ('swiss franc', 'CHF'), ('franc', 'CHF'), ('chf', 'CHF'),
    ('russian ruble', 'RUB'), ('ruble', 'RUB'), ('rouble', 'RUB'), ('rub', 'RUB'),
    ('turkish lira', 'TRY'), ('lira', 'TRY'),
    ('korean won', 'KRW'), ('krw', 'KRW'),
    ('thai baht', 'THB'), ('baht', 'THB'), ('thb', 'THB'),
    ('kuwaiti dinar', 'KWD'), ('kwd', 'KWD'),
]
# A country names a currency only in an exchange-rate context ("dollar rate in Bangladesh").
COUNTRY = [
    ('united arab emirates', 'AED'), ('united kingdom', 'GBP'), ('united states', 'USD'),
    ('saudi arabia', 'SAR'), ('sri lanka', 'LKR'), ('south korea', 'KRW'), ('new zealand', 'NZD'),
    ('hong kong', 'HKD'),
    ('bangladesh', 'BDT'), ('india', 'INR'), ('pakistan', 'PKR'), ('nepal', 'NPR'),
    ('saudi', 'SAR'), ('uae', 'AED'), ('dubai', 'AED'), ('qatar', 'QAR'), ('kuwait', 'KWD'),
    ('malaysia', 'MYR'), ('singapore', 'SGD'), ('thailand', 'THB'), ('japan', 'JPY'),
    ('china', 'CNY'), ('korea', 'KRW'), ('uk', 'GBP'), ('britain', 'GBP'), ('england', 'GBP'),
    ('europe', 'EUR'), ('germany', 'EUR'), ('france', 'EUR'), ('italy', 'EUR'), ('spain', 'EUR'),
    ('turkey', 'TRY'), ('russia', 'RUB'), ('canada', 'CAD'), ('australia', 'AUD'),
    ('switzerland', 'CHF'), ('usa', 'USD'), ('america', 'USD'),
]
ASSETS = [
    ('bitcoin cash', 'BCH'), ('bitcoin', 'BTC'), ('btc', 'BTC'), ('ethereum', 'ETH'),
    ('ether', 'ETH'), ('eth', 'ETH'), ('solana', 'SOL'), ('dogecoin', 'DOGE'), ('doge', 'DOGE'),
    ('ripple', 'XRP'), ('xrp', 'XRP'), ('litecoin', 'LTC'), ('cardano', 'ADA'), ('tether', 'USDT'),
    ('usdt', 'USDT'), ('binance coin', 'BNB'), ('bnb', 'BNB'),
    ('gold', 'XAU'), ('silver', 'XAG'), ('platinum', 'XPT'),
    # Cooking oils are different products from crude; named so "oil" does not swallow them.
    ('olive oil', 'OLIVE_OIL'), ('palm oil', 'PALM_OIL'), ('soybean oil', 'SOY_OIL'),
    ('cooking oil', 'COOKING_OIL'), ('brent', 'BRENT'), ('wti', 'WTI'), ('crude oil', 'OIL'),
    ('crude', 'OIL'), ('oil', 'OIL'), ('natural gas', 'NATGAS'),
]
CRYPTO = {'BTC', 'BCH', 'ETH', 'SOL', 'DOGE', 'XRP', 'LTC', 'ADA', 'USDT', 'BNB'}
ASSET_NAME = {'BTC': 'Bitcoin', 'BCH': 'Bitcoin Cash', 'ETH': 'Ethereum', 'SOL': 'Solana',
              'DOGE': 'Dogecoin', 'XRP': 'XRP', 'LTC': 'Litecoin', 'ADA': 'Cardano',
              'USDT': 'Tether', 'BNB': 'BNB', 'XAU': 'gold', 'XAG': 'silver', 'XPT': 'platinum',
              'OLIVE_OIL': 'olive oil', 'PALM_OIL': 'palm oil', 'SOY_OIL': 'soybean oil',
              'COOKING_OIL': 'cooking oil', 'BRENT': 'Brent crude oil', 'WTI': 'WTI crude oil',
              'OIL': 'crude oil', 'NATGAS': 'natural gas'}
# Words that make it a different question about the same asset or pair.
QUALIFIERS = [
    'all time high', 'market cap', 'market capitalization', 'black market', 'open market',
    'kerb market', 'bangladesh bank', 'central bank', 'bank rate', 'remittance', 'official',
    'buying', 'selling', 'closing', 'close', 'opening', 'open', 'high', 'low', 'ath', 'volume',
    'forecast', 'prediction', 'predict', 'history', 'historical', 'average', 'chart', 'change',
    'per gram', 'per ounce', 'per kg', 'per barrel', 'per bhori', 'per vori', 'per tola',
    '22 carat', '22 karat', '24 carat', '24 karat', '21 carat', '18 carat',
]
QUALIFIER_CANON = {'close': 'closing', 'open': 'opening', 'ath': 'all time high',
                   'market capitalization': 'market cap', 'predict': 'prediction',
                   'historical': 'history', '22 karat': '22 carat', '24 karat': '24 carat',
                   'per vori': 'per bhori', 'kerb market': 'black market'}
FX_WORDS = re.compile(r'\b(?:exchange|forex|convert|conversion|rates?|worth|equals?|'
                      r'how much is|how many)\b')
FX_SPECIFIC = re.compile(r'\b(?:exchange|forex|convert|conversion)\b')

MONTHS = {m: i for i, names in enumerate(
    (('jan', 'january'), ('feb', 'february'), ('mar', 'march'), ('apr', 'april'), ('may',),
     ('jun', 'june'), ('jul', 'july'), ('aug', 'august'), ('sep', 'sept', 'september'),
     ('oct', 'october'), ('nov', 'november'), ('dec', 'december')), 1) for m in names}
_MONTH = r'(?:' + '|'.join(sorted(MONTHS, key=len, reverse=True)) + r')'
DATE_DM = re.compile(rf'\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH})\b(?:\s+(\d{{4}}))?')
DATE_MD = re.compile(rf'\b({_MONTH})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:\s+(\d{{4}}))?')
DATE_ISO = re.compile(r'\b(\d{4})-(\d{2})-(\d{2})\b')
RELATIVE = re.compile(r'\b(?:day before yesterday|yesterday|tomorrow|last (?:week|month|year|'
                      r'monday|tuesday|wednesday|thursday|friday|saturday|sunday|night)|'
                      r'this (?:week|month|year)|next (?:week|month|year)|(?:19|20)\d{2})\b')
TODAY_WORDS = re.compile(r"\b(?:today|todays|tonight|now|current|currently|latest|newest|"
                         r'live|real time|right now|at the moment|this moment|as of now)\b')
REALTIME = re.compile(r'\b(?:right now|live|real time|at the moment|this moment|this minute|'
                      r'currently|as of now)\b')
SCORES = re.compile(r'\b(?:scores?|scorecard|live match|innings|half ?time|who is (?:winning|leading))\b')
# The user wants a new search: never answer this from the cache. A bare "again" is not
# enough: "what was the rate again?" asks to be reminded, which the cache is for.
REFRESH = re.compile(
    r'\b(?:search|check|look|try|find|google|verify|confirm)\w*\b(?:\s+[a-z0-9.]+){0,6}?\s+'
    r'(?:again|once more|one more time)\b|'
    r'\b(?:re ?check|double ?check|refresh|re ?search|new search|'
    r'fresh (?:search|data|rate|price|figure|number)|still|up to date|latest update|'
    r'is (?:that|it|this) (?:right|correct|accurate|true|current)|'
    r'(?:not|isn t|wasn t) (?:right|correct|accurate)|wrong|incorrect|outdated|out of date|'
    r'old (?:figure|number|data|rate|price))\b')
# An asset name is a price question only with a price word or a currency: "gold medal",
# "bitcoin news" and "who invented Bitcoin" are topics, not prices.
PRICE_CONTEXT = re.compile(r'\b(?:prices?|cost|value|worth|trading|trades?|quotes?|rates?|'
                           r'how much|market|valuation|cap|closing|opening|close|open|high|low|'
                           r'per|sell|selling|buy|buying)\b')

STOP = frozenset("""
a an the of to in on at by for from with and or but so as is are was were be been being am
do does did done can could would will shall should may might must what whats which who whom
whose when where why how much many tell me us please give show get find search searching look
looking up lookup google browse check web internet online net about current currently today
todays now latest newest recent recently right moment just actually actual exactly really
know want need i you your my we our it its this that these those there their they them he she
his her if then than also too some any info information detail details let lets say said okay
ok well hey um uh like kindly quick quickly again one ve ll re s t d m
""".split())
SYNONYM = {'shares': 'stock', 'share': 'stock', 'stocks': 'stock', 'costs': 'price', 'cost': 'price',
           'prices': 'price', 'priced': 'price', 'rates': 'rate', 'won': 'win', 'wins': 'win',
           'winner': 'win', 'winners': 'win', 'winning': 'win', 'matches': 'match',
           'games': 'game', 'elections': 'election', 'presidents': 'president'}


def normalize(text):
    """Lower-case words only; currency symbols spelled out; "U.S." -> "us"."""
    text = (text or '').lower()
    text = re.sub(r'\bu\.\s?s\.?(?=\s|$)', 'us ', text)
    for sym, word in (('$', ' dollar '), ('€', ' euro '), ('£', ' pound '), ('৳', ' taka '),
                      ('¥', ' yen '), ('₹', ' rupee ')):
        text = text.replace(sym, word)
    text = re.sub(r"['’]s\b", '', text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", '', text)            # 1,000 -> 1000
    text = re.sub(r'[^a-z0-9.\s]+', ' ', text)
    text = re.sub(r'(?<!\d)\.|\.(?!\d)', ' ', text)            # keep decimals only
    return re.sub(r'\s+', ' ', text).strip()


def _take(text, table, plural=True):
    """Find table phrases in order of appearance; return (codes, text with spans blanked)."""
    found = []
    for phrase, code in table:
        pattern = re.compile(r'\b' + re.escape(phrase) + (r'(?:e?s)?' if plural else '') + r'\b')
        for m in pattern.finditer(text):
            found.append((m.start(), code))
        text = pattern.sub(lambda m: ' ' * len(m.group()), text)
    seen, codes = set(), []
    for _pos, code in sorted(found):
        if code not in seen:
            seen.add(code)
            codes.append(code)
    return codes, text


def _resolve_date(text, today):
    """(iso date or relative phrase or None, text without the date phrase)."""
    for pattern, order in ((DATE_ISO, 'ymd'), (DATE_DM, 'dmy'), (DATE_MD, 'mdy')):
        m = pattern.search(text)
        if not m:
            continue
        g = m.groups()
        try:
            if order == 'ymd':
                day = date(int(g[0]), int(g[1]), int(g[2]))
            else:
                d, mon = (g[0], g[1]) if order == 'dmy' else (g[1], g[0])
                year = int(g[2]) if g[2] else today.year
                day = date(year, MONTHS[mon], int(d))
                if not g[2] and day > today:     # "December 25" asked on 6 December: last year
                    day = date(year - 1, MONTHS[mon], int(d))
        except ValueError:
            continue
        return day.isoformat(), text[:m.start()] + ' ' + text[m.end():]
    m = RELATIVE.search(text)
    if m:
        phrase = m.group()
        rest = text[:m.start()] + ' ' + text[m.end():]
        if phrase == 'yesterday':
            return (today - timedelta(days=1)).isoformat(), rest
        if phrase == 'day before yesterday':
            return (today - timedelta(days=2)).isoformat(), rest
        return phrase, rest
    if TODAY_WORDS.search(text):
        return today.isoformat(), TODAY_WORDS.sub(' ', text)
    return None, text


def _stem(word):
    word = SYNONYM.get(word, word)
    if len(word) > 3 and word.endswith('s') and not word.endswith(('ss', 'us', 'is')) \
            and word != 'news':
        word = word[:-1]
    return SYNONYM.get(word, word)


@dataclass
class _Parse:
    explicit: list = field(default_factory=list)   # currencies named as currencies
    countries: list = field(default_factory=list)  # currencies implied by a country
    assets: list = field(default_factory=list)
    qualifiers: set = field(default_factory=set)
    when: str | None = None
    fx_word: bool = False
    fx_specific: bool = False
    price_word: bool = False
    tokens: set = field(default_factory=set)
    numbers: set = field(default_factory=set)


def _parse(text, today):
    p = _Parse()
    if not text:
        return p
    norm = normalize(text)
    p.fx_word = bool(FX_WORDS.search(norm))
    p.fx_specific = bool(FX_SPECIFIC.search(norm))
    p.price_word = bool(PRICE_CONTEXT.search(norm))
    p.when, rest = _resolve_date(norm, today)
    for q in QUALIFIERS:
        if re.search(r'\b' + re.escape(q) + r'\b', rest):
            p.qualifiers.add(QUALIFIER_CANON.get(q, q))
    if 'all time high' in p.qualifiers:
        p.qualifiers.discard('high')
    p.assets, rest_a = _take(rest, ASSETS)
    p.explicit, rest_c = _take(rest_a, FIAT)
    p.countries, _ = _take(rest_c, COUNTRY, plural=False)
    words = [_stem(w) for w in rest.split()]
    p.tokens = {w for w in words if w not in STOP and len(w) > 1 or w.isdigit()}
    p.numbers = {w for w in p.tokens if re.fullmatch(r'\d+(?:\.\d+)?', w)}
    return p


@dataclass(frozen=True)
class Intent:
    kind: str                    # 'fx' | 'price' | 'topic'
    key: tuple                   # exact identity (fx/price) or sorted content words (topic)
    when: str | None             # ISO date, a relative phrase, or None (= not dated)
    ttl: float                   # seconds a result for this question stays fresh
    ttl_class: str
    query: str | None            # canonical search query, or None to keep the caller's
    label: str                   # readable form for logs
    refresh: bool = False        # the user asked for a new search
    tokens: frozenset = frozenset()
    numbers: frozenset = frozenset()

    @property
    def slot(self):
        return (self.kind, self.key, self.when)


def _when_text(when, today):
    if when and re.fullmatch(r'\d{4}-\d{2}-\d{2}', when):
        d = date.fromisoformat(when)
        return f'{d.day} {d:%B %Y}', d
    return (when or ''), None


def search_intent(text, raw_query=None, today=None, *, live=False, recent=()):
    """What information a search request asks for. `raw_query` is requested_search()'s
    output (may carry " — topic: <earlier question>" for follow-ups); `live` says whether
    the question is about changeable data (needs_live_data); `recent` holds this
    conversation's earlier intents, newest first, to complete a half-named pair
    ("what was the dollar rate again?" after a USD/BDT question)."""
    today = today or datetime.now().astimezone().date()
    source = raw_query or text or ''
    head, _sep, topic = source.partition(' — topic: ')
    h, t = _parse(head, today), _parse(topic, today)
    # A follow-up's own words win; the earlier topic fills what it leaves out.
    assets = h.assets or t.assets
    explicit = h.explicit or t.explicit
    countries = h.countries or t.countries
    when = h.when or t.when
    qualifiers = frozenset(h.qualifiers | (t.qualifiers if not h.qualifiers else set()))
    fx_context = h.fx_word or t.fx_word
    refresh = bool(REFRESH.search(normalize(text or '')))
    realtime = bool(REALTIME.search(normalize(f'{text} {head}')))
    priced = bool(assets and (h.price_word or t.price_word or explicit))
    when = when or today.isoformat() if (live or priced or explicit) else when
    when_text, when_day = _when_text(when, today)
    past = when_day is not None and when_day < today
    quals = ' '.join(sorted(qualifiers))

    if assets and (h.price_word or t.price_word or explicit):
        fiat = [c for c in explicit + countries if c not in assets]
        currency = fiat[0] if fiat else 'USD'
        ttl_class = 'historical' if past else ('crypto' if set(assets) & CRYPTO else 'market')
        names = ' and '.join(ASSET_NAME.get(a, a) for a in assets)
        query = None
        if when_day is not None:
            query = (f'{names} {quals + " " if quals else ""}price in {currency} '
                     f'{"on " + when_text if past else "today " + when_text}')
        key = (tuple(sorted(assets)), currency, qualifiers)
        return _finish('price', key, when, ttl_class, query, f'{names}/{currency}', refresh,
                       realtime and not past)

    fiat = list(explicit)
    if explicit or h.fx_specific or t.fx_specific:
        fiat += [c for c in countries if c not in fiat]
    if len(fiat) == 1 and fx_context:
        earlier = next((i.key[0] for i in recent if i.kind == 'fx' and len(i.key[0]) == 2
                        and fiat[0] in i.key[0]), None)
        if earlier:                        # the pair this conversation was already about
            other = [c for c in earlier if c != fiat[0]][0]
            fiat = [fiat[0], other] if fiat[0] == 'USD' else [other, fiat[0]]
        elif fiat[0] != 'USD':
            fiat.insert(0, 'USD')          # "BDT exchange rate" is quoted as USD to BDT
    if len(fiat) >= 2 and fx_context or len(fiat) >= 2 and len(explicit) >= 1 and \
            re.search(r'\b(?:to|in|into|vs|versus|against)\b', normalize(source)):
        pair = fiat[:2] if len(fiat) == 2 else fiat
        query = None
        if when_day is not None:
            query = (f'{pair[0]} to {pair[1]} {quals + " " if quals else ""}exchange rate '
                     f'{"on " + when_text if past else "today " + when_text}')
        key = (tuple(sorted(pair)), qualifiers)
        return _finish('fx', key, when, 'historical' if past else 'fx', query,
                       '/'.join(pair), refresh, realtime and not past)

    tokens = frozenset(h.tokens | t.tokens)
    numbers = frozenset(h.numbers | t.numbers)
    norm = normalize(f'{text} {source}')
    ttl_class = ('historical' if past else 'scores' if SCORES.search(norm) else
                 'live' if live or when else 'static')
    return _finish('topic', tuple(sorted(tokens)), when, ttl_class, None,
                   ' '.join(sorted(tokens))[:80], refresh, realtime and not past,
                   tokens=tokens, numbers=numbers)


def _finish(kind, key, when, ttl_class, query, label, refresh, realtime, **extra):
    ttl = TTL[ttl_class]
    if realtime:
        ttl = min(ttl, REALTIME_TTL)
    return Intent(kind, key, when, ttl, ttl_class, query, label, refresh, **extra)


def similarity(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass
class Entry:
    intent: Intent
    query: str
    result: dict
    stored_at: float
    hits: int = 0


@dataclass
class Hit:
    entry: Entry
    age: float
    stale: bool
    match: str            # 'exact' | 'similar'
    score: float = 1.0

    def result(self):
        """The stored result, annotated so the reply can say how old it is."""
        return annotate(self.entry.result, self.entry.stored_at, cached=True, stale=self.stale,
                        age=self.age)


def annotate(result, stored_at, *, cached=False, stale=False, age=0.0):
    out = dict(result)
    out['retrieved_at'] = datetime.fromtimestamp(stored_at).astimezone().strftime('%H:%M')
    if cached:
        out['cached'] = True
        out['age_minutes'] = int(age // 60)
    if stale:
        out['stale'] = True
    return out


class SearchCache:
    """LRU of successful search results keyed by intent. Thread-safe; clock injectable."""

    def __init__(self, max_entries=MAX_ENTRIES, clock=time.time, enabled=ENABLED):
        self.entries = OrderedDict()
        self.max_entries = max(1, int(max_entries))
        self.clock = clock
        self.enabled = enabled
        self.lock = threading.Lock()
        self.stats = {'hits': 0, 'misses': 0, 'stores': 0, 'stale_used': 0, 'refreshes': 0}

    def __len__(self):
        return len(self.entries)

    def _find(self, intent):
        exact = self.entries.get(intent.slot)
        if exact is not None:
            return exact, 'exact', 1.0
        if intent.kind != 'topic' or len(intent.tokens) < 1:
            return None, None, 0.0
        best, score = None, 0.0
        for entry in self.entries.values():
            other = entry.intent
            if other.kind != 'topic' or other.when != intent.when or other.numbers != intent.numbers:
                continue
            s = similarity(intent.tokens, other.tokens)
            if s > score:
                best, score = entry, s
        if best is not None and score >= TOPIC_MIN_SIMILARITY:
            return best, 'similar', score
        return None, None, 0.0

    def lookup(self, intent, *, allow_stale=False):
        """A fresh result for `intent`, or (with allow_stale) an expired one within
        STALE_GRACE. A refresh request never gets a fresh hit."""
        if not self.enabled or intent is None:
            return None
        with self.lock:
            entry, match, score = self._find(intent)
            if entry is None:
                if not allow_stale:
                    self.stats['misses'] += 1
                return None
            age = max(0.0, self.clock() - entry.stored_at)
            limit = min(intent.ttl, entry.intent.ttl)
            fresh = age <= limit and not intent.refresh
            if not fresh and not (allow_stale and age <= STALE_GRACE):
                if not allow_stale:
                    self.stats['misses'] += 1
                return None
            self.entries.move_to_end(entry.intent.slot)
            if fresh:
                entry.hits += 1
                self.stats['hits'] += 1
            else:
                self.stats['stale_used'] += 1
            return Hit(entry, age, not fresh, match, score)

    def store(self, intent, query, result):
        if not self.enabled or intent is None or not isinstance(result, dict) \
                or result.get('status') != 'ok':
            return None
        with self.lock:
            now = self.clock()
            if intent.refresh:
                self.stats['refreshes'] += 1
            # A refreshed or re-worded topic replaces the entry it matched.
            if intent.kind == 'topic':
                old, _match, _score = self._find(intent)
                if old is not None:
                    self.entries.pop(old.intent.slot, None)
            entry = Entry(intent, query, dict(result), now)
            self.entries[intent.slot] = entry
            self.entries.move_to_end(intent.slot)
            self.stats['stores'] += 1
            self._evict(now)
            return entry

    def invalidate(self, intent):
        with self.lock:
            entry, _match, _score = self._find(intent)
            if entry is not None:
                self.entries.pop(entry.intent.slot, None)
            return entry is not None

    def clear(self):
        with self.lock:
            self.entries.clear()

    def _evict(self, now):
        for slot, entry in list(self.entries.items()):
            if now - entry.stored_at > max(entry.intent.ttl, STALE_GRACE):
                del self.entries[slot]
        while len(self.entries) > self.max_entries:
            self.entries.popitem(last=False)


def compact(result, limit=300):
    """A web-search result small enough to keep in conversation history: the summary,
    which sites said it, and when. The full excerpts stay in the cache."""
    if not isinstance(result, dict):
        return result
    out = {k: result[k] for k in ('source', 'query', 'status', 'retrieved_at', 'cached', 'stale')
           if k in result}
    if result.get('answer'):
        out['answer'] = str(result['answer'])[:limit]
    sources = []
    for row in result.get('results') or []:
        if isinstance(row, dict):
            url = str(row.get('url') or '')
            site = re.sub(r'^www\.', '', re.sub(r'^https?://', '', url).split('/')[0])
            sources.append({'title': str(row.get('title') or '')[:90], 'site': site})
    if sources:
        out['sources'] = sources
    return out


EARLIER_RESULTS = 3


def earlier_results(history):
    """Web results already retrieved in this conversation, as a short system addendum.

    History keeps them as compact tool messages (summary, sites, time). The no-tool and
    grounded prompts used to drop them, so "where did you get that?" or "what was the low
    again?" had nothing to go on but the spoken sentence."""
    lines = []
    for m in history:
        if m.get('role') != 'tool':
            continue
        try:
            data = json.loads(m.get('content') or '')
        except ValueError:
            continue
        if not isinstance(data, dict) or data.get('source') != 'tavily' or data.get('status') != 'ok':
            continue
        sites = ', '.join(dict.fromkeys(s.get('site') for s in data.get('sources') or []
                                        if s.get('site')))
        lines.append(f'- at {data.get("retrieved_at", "?")}, “{data.get("query", "")}”: '
                     f'{data.get("answer", "")}' + (f' (sources: {sites})' if sites else ''))
    if not lines:
        return ''
    return ('\nWeb results found earlier in this conversation (use them for follow-up questions '
            'about the same topics; name the site if asked where a figure came from; live figures '
            'may have changed since):\n' + '\n'.join(lines[-EARLIER_RESULTS:]))
