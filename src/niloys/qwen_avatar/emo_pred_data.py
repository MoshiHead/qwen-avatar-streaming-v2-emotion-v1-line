"""Emotion predictor dataset generation (runs in the vLLM env ./env-emogen, one process per GPU).

Each example is one short conversation in Aiden's spoken style - optional earlier turns, the
user's latest message (written like a speech-recognition transcript) and Aiden's reply - with
the reply's emotion as the label (emotion_text.DEFINITIONS: the TONE of Aiden's reply).

Quality controls
  * planned diversity: 48 domains (+6 domains held out for an unseen-topic test), 16 personas,
    message lengths, 0-2 earlier turns, reply lengths, opening styles, banned stock openers;
  * hard cases on purpose: confusable wording (e.g. 'sorry' in a neutral clarification, 'I can't
    believe' as outrage vs astonishment), topic vs tone mismatches (a factual answer about a sad
    topic is neutral), context-dependent short replies, emotion shifts across turns;
  * BLIND second opinion: the same LLM, without the target, picks the expression from the
    conversation as a multiple-choice next-token distribution, under two option orders (removes
    letter bias). An example is kept only if both orders pick the target with enough probability
    (emo_pred_build.py); the averaged distribution becomes the soft label for training.
  * format checks (length, no markdown / emojis / stage directions, English, distinct turns).

Resume / multi-GPU
  The plan (plan/r<round>.jsonl) is cut into fixed chunks; GPU process k of n handles chunks
  k, k+n, ... and writes gen/r<round>/chunk_<i>.jsonl atomically (generation + judging done
  together). Finished chunks are skipped, so a re-run continues, also with another GPU count.

    python -m qwen_avatar.emo_pred_data plan  --out DIR --round 0 --needs '{"happy": 900, ...}' \
        --unseen_needs '{"happy": 60, ...}'
    CUDA_VISIBLE_DEVICES=k python -m qwen_avatar.emo_pred_data work --out DIR --round 0 \
        --shard k --num_shards n --model /path/Qwen3-8B
    python -m qwen_avatar.emo_pred_data smoke --model /path/Qwen3-8B --n 2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_avatar.emotion_text import DEFINITIONS, LABELS, stable_hash   # noqa: E402

# ------------------------------------------------------------------ scenario vocabulary

DOMAINS = [
    "personal finance and budgeting", "cooking and recipes", "travel plans", "health and symptoms", "pets",
    "relationships and dating", "parenting", "school and exams", "jobs and careers", "workplace conflicts",
    "home repair", "gardening", "cars and commuting", "computer problems", "smartphones and apps",
    "video games", "movies and TV shows", "music and concerts", "sports results", "fitness and exercise",
    "weather and seasons", "science facts", "space and astronomy", "history", "geography and trivia",
    "language learning", "shopping and returns", "customer service problems", "neighbours and housing",
    "moving house", "weddings and celebrations", "birthdays and holidays", "grief and loss", "friendship",
    "hobbies and crafts", "books and reading", "news and current events", "scams and online safety",
    "food safety and leftovers", "cleaning and chores", "doctor and dentist visits", "sleep", "stress and wellbeing",
    "animals and wildlife", "art and museums", "public transport", "restaurants and takeaway",
    "weird facts and curiosities",
]
UNSEEN_DOMAINS = ["camping and the outdoors", "plumbing emergencies", "volunteering and charity",
                  "baking contests", "board games", "caring for elderly parents"]

PERSONAS = [
    "a busy parent, brief and practical", "a curious teenager, casual slang", "a retired person, polite and chatty",
    "a university student, informal", "an office worker, a bit stressed", "a small-business owner, direct",
    "a non-native English speaker, simple grammar", "a nurse coming off a night shift", "a gamer, playful",
    "a new homeowner, anxious about details", "a traveller abroad, in a hurry", "a hobby cook, enthusiastic",
    "a grandparent, warm and slightly formal", "a software developer, terse", "a pet owner, emotional",
    "a fitness fan, energetic",
]
NEUTRAL_REQUESTS = [
    "a fact or trivia answer", "a step-by-step how-to explanation", "a recommendation", "a calculation or unit conversion",
    "a weather forecast (Aiden says it is a demo forecast)", "a price, exchange rate or score result with its date",
    "a definition", "a time, date or schedule question", "a short summary of a news item",
    "a clarification of what the user meant", "small talk about how Aiden is doing", "directions or travel logistics",
]
LOADED_TOPICS = ["funeral customs", "the history of a war", "symptoms of an illness", "divorce paperwork",
                 "the statistics of a natural disaster", "how parasites spread", "crime statistics",
                 "side effects of a medication", "what an autopsy involves", "the death toll of a historical event",
                 "how food poisoning happens", "the rules for reporting a scam"]

CONFUSABLE = {
    "neutral": [("sad", "an apology like 'sorry' used only for a routine clarification or a small mix-up"),
                ("happy", "polite words like 'great', 'perfect' or 'sure thing' used routinely"),
                ("surprise", "'actually' or 'interestingly' introducing a fact plainly"),
                ("angry", "firm words like 'never' or 'always' in a plain safety instruction"),
                ("disgust", "a factual mention of mould, germs or spoiled food in a cleaning or food-safety tip")],
    "happy": [("surprise", "'wow' or 'no way', but the dominant tone is joy and celebration"),
              ("sad", "a mention of a past difficulty, but the reply celebrates the happy outcome"),
              ("disgust", "slang like 'sick' or 'wicked' meaning 'awesome'")],
    "sad": [("surprise", "'oh no' or 'I didn't expect that', but the dominant tone is sorrow and sympathy"),
            ("angry", "'that's so unfair' or 'that's terrible', but the tone is sympathy, not outrage"),
            ("happy", "a gentle positive note (e.g. 'she had a good life') inside a consoling reply")],
    "angry": [("surprise", "'I can't believe' or 'seriously?' expressing outrage, not astonishment"),
              ("disgust", "'that's disgraceful' about unfair treatment: moral outrage, not physical revulsion"),
              ("sad", "a mention of the harm done to the user, but the dominant tone is indignation")],
    "surprise": [("happy", "an exclamation about good news where astonishment clearly dominates"),
                 ("angry", "'I can't believe it' expressing disbelief at an unexpected fact, not outrage"),
                 ("sad", "'oh!' about unexpected news where amazement dominates over sympathy"),
                 ("neutral", "an amazing fact delivered with wide-eyed wonder")],
    "disgust": [("angry", "'that's awful' about something physically gross: revulsion, not outrage"),
                ("surprise", "'whoa' reacting to something gross where revulsion dominates"),
                ("sad", "a ruined item or meal where revulsion dominates over disappointment")],
}
AVOID_OPENERS = {
    "neutral": ["Sure", "Great question", "Certainly"],
    "happy": ["That's wonderful", "Congratulations", "That's great", "That's amazing"],
    "sad": ["I'm so sorry", "I'm sorry to hear", "Oh no"],
    "angry": ["That's outrageous", "That's unacceptable", "That's ridiculous"],
    "surprise": ["Wow", "No way", "Really"],
    "disgust": ["Ew", "Ugh", "Yuck", "Gross"],
}
OPENING_STYLES = [
    "Start with a short spoken interjection that fits the tone.",
    "Start directly with the content, without any interjection.",
    "Start by responding to the specific detail the user mentioned.",
    "Start with a short reaction of two to four words, then continue.",
]
INTENSITIES = [("mild", 0.30), ("moderate", 0.45), ("strong", 0.25)]
MODES = {   # target -> [(mode, weight)]
    "neutral": [("request", 0.45), ("standard", 0.15), ("mismatch", 0.20), ("confusable", 0.12), ("context", 0.08)],
    "default": [("standard", 0.50), ("mismatch", 0.12), ("confusable", 0.22), ("context", 0.16)],
}

SYSTEM_GEN = (
    "You create realistic, varied training data for an emotion classifier that drives the facial expression of "
    "a talking-head avatar. The avatar is 'Aiden', a warm, concise voice assistant. Every example is one short "
    "conversation: optional earlier turns, the user's latest message, and Aiden's spoken reply.\n"
    "Aiden's style: natural spoken English, one to three short sentences, contractions, no lists, no markdown, no "
    "emojis, no stage directions or sound effects (no *smiles*, no [laughs]), no URLs, never mentions being an AI. "
    "Aiden can be calm, warm, sympathetic, delighted, astonished, indignant on the user's behalf or grossed out, "
    "but is always kind to the user.\n"
    "The user's messages read like speech-recognition transcripts of someone talking (plain words, simple "
    "punctuation). Vary names, places, numbers and details; avoid clichés. Return ONLY one JSON object.")

SYSTEM_JUDGE = (
    "You decide which facial expression an animated avatar must show while the assistant 'Aiden' speaks its "
    "LATEST reply. Judge the tone of that reply in its conversation - not the topic, not the user's own feelings. "
    "A plain factual answer about a sad or gross topic is neutral; comforting someone is sad; an outraged reaction "
    "to an injustice is angry; astonishment at something unexpected is surprise; revulsion at something gross is "
    "disgust; warmth, joy or celebration is happy.")

JUDGE_ORDERS = ([0, 1, 2, 3, 4, 5], [3, 5, 0, 4, 2, 1])   # option order per pass (each label moves)
LETTERS = "ABCDEF"


def _weighted(rnd, pairs):
    x, acc = rnd.random() * sum(w for _, w in pairs), 0.0
    for v, w in pairs:
        acc += w
        if x <= acc:
            return v
    return pairs[-1][0]


# ------------------------------------------------------------------ plan

def job_spec(job_id: str, emotion: str, unseen: bool) -> dict:
    """Deterministic scenario for one example (same id -> same spec, on any machine)."""
    rnd = random.Random(stable_hash(job_id))
    mode = _weighted(rnd, MODES["neutral" if emotion == "neutral" else "default"])
    spec = {"id": job_id, "emotion": emotion, "mode": mode, "unseen": bool(unseen),
            "domain": rnd.choice(UNSEEN_DOMAINS if unseen else DOMAINS),
            "persona": rnd.choice(PERSONAS),
            "intensity": "calm" if emotion == "neutral" else _weighted(rnd, INTENSITIES),
            "user_len": _weighted(rnd, [("short (3-10 words)", 0.40), ("medium (10-25 words)", 0.45),
                                        ("long (25-50 words)", 0.15)]),
            "history": _weighted(rnd, [(0, 0.50), (1, 0.35), (2, 0.15)]),
            "sentences": _weighted(rnd, [(1, 0.35), (2, 0.40), (3, 0.25)]),
            "opening": rnd.choice(OPENING_STYLES),
            "avoid": rnd.random() < 0.6,
            "explicit_ok": rnd.random() < 0.3,
            "seed": stable_hash(job_id + "/seed") % (2 ** 31 - 1)}
    if mode == "context":
        spec["sentences"] = 1
        spec["history"] = max(spec["history"], 1 if rnd.random() < 0.5 else 0)
    if spec["history"] and rnd.random() < 0.35:
        spec["shift"] = rnd.choice([e for e in LABELS if e != emotion])
    if mode == "confusable":
        spec["other"], spec["cue"] = rnd.choice(CONFUSABLE[emotion])
    if mode == "request":
        spec["request"] = rnd.choice(NEUTRAL_REQUESTS)
    if mode == "mismatch" and emotion == "neutral":
        spec["loaded"] = rnd.choice(LOADED_TOPICS)
    return spec


def plan_jobs(round_idx: int, needs: dict, unseen_needs: dict | None = None) -> list[dict]:
    jobs = []
    for unseen, nd in ((False, needs), (True, unseen_needs or {})):
        for e in LABELS:
            for i in range(int(nd.get(e, 0))):
                jobs.append(job_spec(f"r{round_idx}{'u' if unseen else ''}_{e}_{i:06d}", e, unseen))
    random.Random(1000 + round_idx).shuffle(jobs)          # every chunk mixes emotions (balanced GPU work)
    return jobs


# ------------------------------------------------------------------ prompts

def gen_messages(s: dict) -> list[dict]:
    e = s["emotion"]
    lines = [f"Write one example.\n",
             f"Target emotion of Aiden's reply: {e.upper()} - {DEFINITIONS[e]}.",
             f"Intensity: {s['intensity']}.", f"Domain: {s['domain']}."]
    m = s["mode"]
    if m == "request":
        lines.append(f"The user asks Aiden for {s['request']}; Aiden helps with a calm, factual, friendly-neutral answer "
                     "(no excitement, no sympathy phrases).")
    elif m == "mismatch" and e == "neutral":
        lines.append(f"The topic is emotionally loaded ({s['loaded']}), but the user only wants information, so Aiden "
                     "answers plainly and factually - a neutral reply without sympathy or emotional words.")
    elif m == "mismatch":
        lines.append(f"The user's message is about something everyday, but Aiden's reply reacts with {e} to a detail in "
                     "it (an unexpected fact, an unfair practice, a gross detail, a happy coincidence ...).")
    elif m == "confusable":
        lines.append(f"Make it a HARD example: Aiden's reply contains {s['cue']} - wording that could suggest "
                     f"{s['other'].upper()} - yet anyone hearing it must clearly perceive the reply as {e.upper()}.")
    elif m == "context":
        lines.append("Aiden's reply is short (at most 12 words) and its emotion is clear only together with the "
                     "user's message: the reply alone could be read in more than one way.")
    else:
        lines.append(f"The situation naturally calls for a {e} reply from Aiden.")
    lines.append(f"User: {s['persona']}; the latest message is {s['user_len']}.")
    h = s["history"]
    if h:
        shift = (f" Aiden's earlier reply had a {s['shift']} tone, so the emotion changes in the latest reply."
                 if s.get("shift") else "")
        lines.append(f"Earlier turns: {h} (each a user message and Aiden's short reply) that lead up to the latest "
                     f"message.{shift}")
    else:
        lines.append("Earlier turns: none (history is an empty list).")
    words = {1: 22, 2: 40, 3: 60}[s["sentences"]]
    rule = f"Aiden's latest reply: {s['sentences']} sentence{'s' if s['sentences'] > 1 else ''}, at most {words} words. "
    rule += s["opening"]
    if s["avoid"]:
        rule += " Do not begin with: " + ", ".join(f"'{o}'" for o in AVOID_OPENERS[e]) + "."
    rule += (" Naming the feeling directly is allowed." if s["explicit_ok"] else
             " Express the emotion through natural wording; do not name the emotion itself.")
    lines.append(rule)
    lines.append(f"The label is about the TONE of Aiden's latest reply: hearing only that reply in this conversation, "
                 f"a person must clearly perceive it as {e.upper()}.")
    lines.append('\nJSON format: {"situation": "<one sentence>", "history": [{"user": "...", "assistant": "..."}], '
                 '"user": "...", "response": "..."}')
    return [{"role": "system", "content": SYSTEM_GEN}, {"role": "user", "content": "\n".join(lines)}]


def conversation_text(item: dict) -> str:
    rows = []
    for t in item.get("history") or []:
        rows.append(f"User: {t['user']}")
        rows.append(f"Aiden: {t['assistant']}")
    rows.append(f"User: {item['user']}")
    rows.append(f"Aiden (LATEST reply): {item['response']}")
    return "\n".join(rows)


def judge_messages(item: dict, order) -> list[dict]:
    opts = "\n".join(f"{LETTERS[k]}) {LABELS[i]} - {DEFINITIONS[LABELS[i]]}" for k, i in enumerate(order))
    user = (f"Conversation:\n{conversation_text(item)}\n\nOptions:\n{opts}\n\n"
            "Which expression must the avatar show while Aiden speaks the LATEST reply? Answer with one letter only.")
    return [{"role": "system", "content": SYSTEM_JUDGE}, {"role": "user", "content": user}]


# ------------------------------------------------------------------ parsing / validation

_EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF]")
_STAGE = re.compile(r"\*[^*]{1,40}\*|\[[^\]]{1,40}\]|\((?:laughs|sighs|smiles|gasps|pauses)[^)]*\)", re.I)
_AI = re.compile(r"\b(?:as an ai|language model|i am an ai|i'm an ai|chatbot)\b", re.I)


_TYPO = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "—": " - ", "–": "-", "…": "...", " ": " "})


def _clean(s) -> str:
    return re.sub(r"\s+", " ", str(s or "").translate(_TYPO)).strip()


def parse_generation(text: str):
    """-> (item, None) or (None, reason)."""
    t = re.sub(r"^\s*<think>.*?</think>\s*", "", str(text or ""), flags=re.S)
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.M).strip()
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        return None, "no_json"
    try:
        d = json.loads(t[i:j + 1])
    except ValueError:
        return None, "bad_json"
    if not isinstance(d, dict):
        return None, "bad_json"
    hist = []
    for h in d.get("history") or []:
        if isinstance(h, dict) and _clean(h.get("user")) and _clean(h.get("assistant")):
            hist.append({"user": _clean(h["user"]), "assistant": _clean(h["assistant"])})
    item = {"situation": _clean(d.get("situation")), "history": hist[:3], "user": _clean(d.get("user")),
            "response": _clean(d.get("response"))}
    return item, None


def validate_item(item: dict, spec: dict | None = None) -> str | None:
    """None if usable, else the reason."""
    u, r = item.get("user", ""), item.get("response", "")
    nu, nr = len(u.split()), len(r.split())
    if not u or not r:
        return "empty"
    if nr < 2 or nr > 75:
        return "response_length"
    if nu < 2 or nu > 90:
        return "user_length"
    for s in [u, r] + [x for h in item.get("history", []) for x in (h["user"], h["assistant"])]:
        if _EMOJI.search(s) or "#" in s or "http" in s.lower() or "\n" in s:
            return "format"
        if sum(ch.isascii() for ch in s) < 0.95 * len(s):
            return "non_english"
    if _STAGE.search(r) or _AI.search(r):
        return "stage_or_ai"
    if "<" in r or ">" in r:                 # live_session's PublicSpeech cuts the reply at '<'
        return "format"
    if re.search(r"^\s*(?:-|\d+\.)\s", r) or r.count(":") > 2:
        return "list_like"
    if r.lower() == u.lower() or any(r.lower() == h["assistant"].lower() for h in item.get("history", [])):
        return "repeated_turn"
    if spec is not None and spec.get("history") and not item.get("history"):
        return "missing_history"
    return None


# ------------------------------------------------------------------ backends

def letter_token_ids(tok, letters=LETTERS) -> list[list[int]]:
    out = []
    for L in letters:
        ids = set()
        for v in (L, " " + L):
            enc = tok.encode(v, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(int(enc[0]))
        if not ids:
            raise RuntimeError(f"no single-token encoding for option {L!r}")
        out.append(sorted(ids))
    return out


def letter_probs_from(logprob_of, ids) -> tuple[list[float] | None, float]:
    """logprob_of(token_id) -> float or None. -> (normalised probs over the options, raw mass)."""
    raw = []
    for cand in ids:
        s = 0.0
        for t in cand:
            lp = logprob_of(t)
            if lp is not None:
                s += math.exp(lp)
        raw.append(s)
    mass = sum(raw)
    if mass < 1e-6:
        return None, 0.0
    return [x / mass for x in raw], mass


def render_chat(tok, messages) -> str:
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:                                            # templates without the thinking switch
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


class VLLMBackend:
    name = "vllm"

    def __init__(self, model, max_model_len=4096, gpu_mem=0.88, seed=0, max_num_seqs=256):
        import transformers
        if int(transformers.__version__.split(".")[0]) >= 5:
            # vLLM 0.10.2 calls tokenizer.all_special_tokens_extended, removed in transformers 5
            raise RuntimeError(f"transformers {transformers.__version__} is too new for vLLM 0.10.2 (needs 4.56.x): "
                               "re-run scripts/setup_emogen_env.sh (notebook 07, Section 4) to repair ./env-emogen")
        from vllm import LLM, SamplingParams
        self.SP = SamplingParams
        self.llm = LLM(model=str(model), dtype="bfloat16", gpu_memory_utilization=float(gpu_mem),
                       max_model_len=int(max_model_len), seed=int(seed), max_num_seqs=int(max_num_seqs))
        self.tok = self.llm.get_tokenizer()
        self.ids = letter_token_ids(self.tok)

    def render(self, messages):
        return render_chat(self.tok, messages)

    def generate(self, prompts, seeds, temperature=0.95, top_p=0.95, max_tokens=450):
        sps = [self.SP(temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=int(s)) for s in seeds]
        outs = self.llm.generate(prompts, sps, use_tqdm=False)
        return [o.outputs[0].text if o.outputs else "" for o in outs]

    def option_probs(self, prompts):
        sp = self.SP(temperature=0.0, max_tokens=1, logprobs=20)
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        res = []
        for o in outs:
            lp = (o.outputs[0].logprobs or [{}])[0] if o.outputs else {}
            table = {int(k): float(getattr(v, "logprob", v)) for k, v in (lp or {}).items()}
            res.append(letter_probs_from(table.get, self.ids))
        return res


class HFBackend:
    """Fallback without vLLM (slower): transformers batched generation / one forward pass."""
    name = "hf"

    def __init__(self, model, seed=0, batch=16, **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(str(model))
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(str(model), torch_dtype=torch.bfloat16).cuda().eval()
        self.batch = int(batch)
        self.ids = letter_token_ids(self.tok)
        torch.manual_seed(int(seed))

    def render(self, messages):
        return render_chat(self.tok, messages)

    def generate(self, prompts, seeds, temperature=0.95, top_p=0.95, max_tokens=450):
        out = []
        for i in range(0, len(prompts), self.batch):
            self.torch.manual_seed(int(seeds[i]))
            enc = self.tok(prompts[i:i + self.batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with self.torch.no_grad():
                g = self.model.generate(**enc, do_sample=True, temperature=temperature, top_p=top_p,
                                        max_new_tokens=max_tokens, pad_token_id=self.tok.pad_token_id)
            out += self.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return out

    def option_probs(self, prompts):
        res = []
        for i in range(0, len(prompts), self.batch):
            enc = self.tok(prompts[i:i + self.batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with self.torch.no_grad():
                logits = self.model(**enc).logits[:, -1].float()
            lp = self.torch.log_softmax(logits, -1).cpu()
            for row in lp:
                res.append(letter_probs_from(lambda t, row=row: float(row[t]), self.ids))
        return res


def make_backend(kind, model, **kw):
    if kind in ("auto", "vllm"):
        try:
            return VLLMBackend(model, **kw)
        except ImportError as e:
            if kind == "vllm":
                raise
            print(f"[emo_pred_data] vLLM not importable ({e}); using the transformers backend", flush=True)
    return HFBackend(model, **{k: v for k, v in kw.items() if k == "seed"})


# ------------------------------------------------------------------ work

def judge_items(backend, items) -> list[dict | None]:
    """Blind multiple-choice judgement under both option orders -> {"probs", "orders", "mass"}."""
    prompts = [backend.render(judge_messages(it, o)) for o in JUDGE_ORDERS for it in items]
    res = backend.option_probs(prompts)
    n = len(items)
    out = []
    for k in range(n):
        per, mass = [], []
        for oi, order in enumerate(JUDGE_ORDERS):
            pr, m = res[oi * n + k]
            if pr is None:
                break
            lab = [0.0] * len(LABELS)
            for pos, li in enumerate(order):
                lab[li] = pr[pos]
            per.append(lab)
            mass.append(round(m, 4))
        if len(per) != len(JUDGE_ORDERS):
            out.append(None)
            continue
        avg = [sum(p[i] for p in per) / len(per) for i in range(len(LABELS))]
        out.append({"probs": [round(x, 4) for x in avg], "orders": [[round(x, 4) for x in p] for p in per],
                    "mass": mass})
    return out


def run_chunk(backend, jobs, gen_kw: dict, model_name: str) -> list[dict]:
    prompts = [backend.render(gen_messages(j)) for j in jobs]
    texts = backend.generate(prompts, [j["seed"] for j in jobs], **gen_kw)
    recs, valid = [], []
    for j, t in zip(jobs, texts):
        rec = {"id": j["id"], "emotion": j["emotion"], "mode": j["mode"], "domain": j["domain"], "unseen": j["unseen"],
               "spec": {k: j[k] for k in ("persona", "intensity", "user_len", "history", "sentences", "other", "shift",
                                          "request", "loaded") if k in j},
               "gen_model": model_name}
        item, why = parse_generation(t)
        if item is None:
            rec.update(status="parse_fail", why=why, raw=str(t)[:400])
        else:
            rec.update(item)
            why = validate_item(item, j)
            rec.update(status="invalid" if why else "ok", why=why)
            if not why:
                valid.append(rec)
        recs.append(rec)
    for rec, jd in zip(valid, judge_items(backend, valid) if valid else []):
        if jd is None:
            rec.update(status="invalid", why="judge_unparsable")
        else:
            rec["judge"] = jd
    return recs


def _atomic_lines(path: Path, recs) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_jsonl(path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def cmd_plan(a):
    out = Path(a.out)
    (out / "plan").mkdir(parents=True, exist_ok=True)
    p = out / "plan" / f"r{a.round}.jsonl"
    if p.exists() and not a.force:
        print(f"PLAN exists {p} ({sum(1 for _ in open(p))} jobs): kept (resume)", flush=True)
        return
    jobs = plan_jobs(a.round, json.loads(a.needs), json.loads(a.unseen_needs or "{}"))
    _atomic_lines(p, jobs)
    (out / "plan" / f"r{a.round}.meta.json").write_text(json.dumps(
        {"round": a.round, "jobs": len(jobs), "chunk": a.chunk, "needs": json.loads(a.needs),
         "unseen_needs": json.loads(a.unseen_needs or "{}"), "created": time.strftime("%Y-%m-%d %H:%M:%S")}))
    print(f"PLAN {p}: {len(jobs)} jobs, {math.ceil(len(jobs) / a.chunk)} chunks of {a.chunk}", flush=True)


def cmd_work(a):
    out = Path(a.out)
    plan = out / "plan" / f"r{a.round}.jsonl"
    if not plan.exists():
        raise SystemExit(f"no plan {plan}: run the 'plan' command first")
    jobs = read_jsonl(plan)
    meta = out / "plan" / f"r{a.round}.meta.json"
    if meta.exists():
        a.chunk = int(json.loads(meta.read_text())["chunk"])        # chunk ids must match the plan
    gdir = out / "gen" / f"r{a.round}"
    gdir.mkdir(parents=True, exist_ok=True)
    prog = out / "progress"
    prog.mkdir(exist_ok=True)
    n_chunks = math.ceil(len(jobs) / a.chunk)
    mine = [c for c in range(a.shard, n_chunks, a.num_shards) if not (gdir / f"chunk_{c:05d}.jsonl").exists()]
    print(f"[shard {a.shard}/{a.num_shards}] round {a.round}: {len(mine)} of {n_chunks} chunks to do "
          f"(model {Path(a.model).name}, backend {a.backend})", flush=True)
    if not mine:
        return
    t0 = time.time()
    backend = make_backend(a.backend, a.model, max_model_len=a.max_model_len, gpu_mem=a.gpu_mem, seed=a.seed + a.shard)
    print(f"[shard {a.shard}] backend {backend.name} ready in {time.time() - t0:.0f}s", flush=True)
    gen_kw = {"temperature": a.temperature, "top_p": a.top_p, "max_tokens": a.max_tokens}
    done, items, ok, t1 = 0, 0, 0, time.time()
    for c in mine:
        path = gdir / f"chunk_{c:05d}.jsonl"
        if path.exists():
            continue
        recs = run_chunk(backend, jobs[c * a.chunk:(c + 1) * a.chunk], gen_kw, Path(a.model).name)
        _atomic_lines(path, recs)
        done += 1
        items += len(recs)
        agree = sum(1 for r in recs if r.get("judge") and
                    max(range(len(LABELS)), key=lambda i: r["judge"]["probs"][i]) == LABELS.index(r["emotion"]))
        ok += agree
        rate = items / max(time.time() - t1, 1e-6)
        st = {"shard": a.shard, "round": a.round, "chunks_done": done, "chunks_mine": len(mine), "items": items,
              "judge_agree": ok, "items_per_s": round(rate, 2), "eta_s": round((len(mine) - done) * a.chunk / max(rate, 1e-6)),
              "t": time.strftime("%H:%M:%S")}
        (prog / f"r{a.round}_shard{a.shard}.json").write_text(json.dumps(st))
        print(f"[shard {a.shard}] chunk {c} done: {len(recs)} items, judge agrees with target on {agree} | "
              f"{done}/{len(mine)} chunks, {rate:.1f} items/s", flush=True)
    print(f"[shard {a.shard}] round {a.round} finished: {items} items in {(time.time() - t0) / 60:.1f} min", flush=True)


def cmd_smoke(a):
    """A few examples per emotion through generation + judging; prints them (pipeline check)."""
    backend = make_backend(a.backend, a.model, max_model_len=a.max_model_len, gpu_mem=a.gpu_mem, seed=a.seed)
    jobs = [job_spec(f"smoke_{e}_{i}", e, False) for e in LABELS for i in range(a.n)]
    recs = run_chunk(backend, jobs, {"temperature": a.temperature, "top_p": a.top_p, "max_tokens": a.max_tokens},
                     Path(a.model).name)
    stats = {"items": len(recs), "parsed": sum(r["status"] != "parse_fail" for r in recs),
             "valid": sum(r["status"] == "ok" for r in recs), "judged": sum(bool(r.get("judge")) for r in recs)}
    stats["agree"] = sum(1 for r in recs if r.get("judge") and
                         LABELS[max(range(len(LABELS)), key=lambda i: r["judge"]["probs"][i])] == r["emotion"])
    for r in recs:
        j = r.get("judge")
        top = LABELS[max(range(len(LABELS)), key=lambda i: j["probs"][i])] if j else "-"
        print(f"\n[{r['emotion']:8s} -> judge {top:8s} {max(j['probs']) if j else 0:.2f}] mode={r['mode']} "
              f"status={r['status']} {r.get('why') or ''}")
        for h in r.get("history") or []:
            print(f"   U: {h['user']}\n   A: {h['assistant']}")
        if r.get("user"):
            print(f"   U: {r['user']}\n   A> {r['response']}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        _atomic_lines(Path(a.out), recs)
    print("\nSMOKE " + json.dumps(stats), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--out", required=True)
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--needs", required=True, help='JSON {"happy": 900, ...}: jobs per emotion (in-domain)')
    p.add_argument("--unseen_needs", default="{}", help="JSON: jobs per emotion in the held-out domains")
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--force", action="store_true")
    for name in ("work", "smoke"):
        q = sub.add_parser(name)
        q.add_argument("--model", required=True)
        q.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf"])
        q.add_argument("--max_model_len", type=int, default=4096)
        q.add_argument("--gpu_mem", type=float, default=0.88)
        q.add_argument("--temperature", type=float, default=0.95)
        q.add_argument("--top_p", type=float, default=0.95)
        q.add_argument("--max_tokens", type=int, default=450)
        q.add_argument("--seed", type=int, default=0)
        if name == "work":
            q.add_argument("--out", required=True)
            q.add_argument("--round", type=int, default=0)
            q.add_argument("--shard", type=int, default=0)
            q.add_argument("--num_shards", type=int, default=1)
            q.add_argument("--chunk", type=int, default=256)
        else:
            q.add_argument("--n", type=int, default=2, help="examples per emotion")
            q.add_argument("--out", default="")
    a = ap.parse_args()
    {"plan": cmd_plan, "work": cmd_work, "smoke": cmd_smoke}[a.cmd](a)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
    main()
