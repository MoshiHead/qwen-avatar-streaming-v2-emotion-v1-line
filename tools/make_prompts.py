"""User-question WAVs for the offline teacher (notebook 1, scripts/make_prompts.sh).

The adapter is trained on PersonaPlex's ANSWERS; these files are only the questions PersonaPlex
hears, so they need variety (topics, lengths, voices), not quality. They are spoken by
Qwen3-TTS's preset speakers OTHER than Aiden (the assistant's own voice never reaches the
training labels). Each question is spoken by --per_question different speakers.

    env-tts/bin/python tools/make_prompts.py --out data/prompts --model models/qwen3-tts-0.6b
        [--n 0 (= all questions)] [--per_question 2] [--questions extra.txt]
        [--shard K --num_shards N]          (scripts/make_prompts.sh runs one shard per GPU)

Idempotent: existing files are kept, so an interrupted run just continues.
"""
from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import numpy as np

QUESTIONS = """\
What is Bitcoin and why do people say it is like digital gold?
Can you explain how a blockchain actually works, step by step?
What is the difference between a stock and a bond?
How should a beginner start investing with a small amount of money?
What does diversification mean, and why does it matter?
How do interest rates affect the housing market?
What is inflation, and how does it change the value of my savings?
Explain the difference between Ethereum and Bitcoin.
What is a smart contract?
Is it a good idea to invest in index funds? Why?
What are the risks of trading on margin?
How do central banks fight inflation?
What is dollar cost averaging?
Can you tell me how compound interest works with an example?
What is a recession and how do economists define it?
How does a credit score work?
What is the difference between a Roth IRA and a traditional IRA?
How do stablecoins keep their price stable?
What happened in the 2008 financial crisis, in simple terms?
What are the main differences between growth stocks and value stocks?
How does artificial intelligence learn from data?
What is a large language model?
Explain how a GPU is different from a CPU.
What is cloud computing and why do companies use it?
How does the internet route a message from my phone to a server?
What is quantum computing, and will it break encryption?
How do electric cars compare to petrol cars over ten years?
What is the difference between machine learning and deep learning?
How do solar panels turn sunlight into electricity?
What is cybersecurity, and how can I protect my accounts?
Tell me about the history of the Roman Empire.
Why is the sky blue?
How do vaccines train the immune system?
What causes the seasons on Earth?
Can you recommend a good way to learn a new language?
How do I prepare for a job interview?
What are some healthy habits for better sleep?
How does a mortgage work?
What should I know before buying my first home?
How do I build an emergency fund?
Explain what an ETF is.
What is the price to earnings ratio?
Why do currencies change in value against each other?
What is venture capital?
How do startups raise money?
What is the difference between revenue and profit?
How does the stock market decide prices?
What is a crypto wallet, and how do I keep it safe?
What are non fungible tokens and are they still relevant?
What is decentralized finance?
Hmm, okay. And what about gold? Is it still a safe investment?
Wait, can you explain that again more slowly?
So what would you do with ten thousand dollars right now?
Is it too late to buy Bitcoin?
What are the biggest technology trends this year?
How does a search engine rank web pages?
What is the best way to save for retirement in my thirties?
How do taxes work on investment gains?
Why do some companies pay dividends and others do not?
What is an IPO?
Tell me something interesting about space.
How far away is the Moon, and how did we measure it?
What is climate change and what can individuals do about it?
How do airplanes stay in the air?
Can you give me three tips to manage my monthly budget?
What is the difference between saving and investing?
Why do people say time in the market beats timing the market?
What does a financial advisor actually do?
Explain the concept of risk and reward.
What is a hedge fund?
""".strip().splitlines()

TOPICS = ["Bitcoin", "the stock market", "real estate", "artificial intelligence", "inflation",
          "electric vehicles", "renewable energy", "interest rates", "cryptocurrency regulation",
          "personal budgeting", "retirement planning", "startups", "cybersecurity", "index funds",
          "the global economy", "semiconductors", "online privacy", "gold", "bonds", "taxes"]
TEMPLATES = ["Can you tell me more about {t}?", "What do you think about {t}?",
             "What should a beginner know about {t}?", "What are the risks of {t}?",
             "How will {t} change over the next five years?",
             "Give me a short summary of {t}, please.",
             "Okay, and how does {t} affect ordinary people?"]


def questions(n: int, extra: Path | None, seed: int) -> list[str]:
    qs = list(QUESTIONS)
    if extra:
        qs += [ln.strip() for ln in extra.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(seed)
    gen = [tp.format(t=t) for t in TOPICS for tp in TEMPLATES]
    rng.shuffle(gen)
    qs += gen
    seen, out = set(), []
    for q in qs:
        if q not in seen:
            seen.add(q)
            out.append(q)
    return out[:n] if n > 0 else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.environ.get("AIDEN_TTS_MODEL", "models/qwen3-tts-0.6b"))
    ap.add_argument("--n", type=int, default=0, help="number of questions (0 = all)")
    ap.add_argument("--per_question", type=int, default=2, help="speakers per question")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--questions", default="", help="extra questions, one per line")
    ap.add_argument("--exclude", default="aiden", help="comma list of speakers never used")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tts = Qwen3TTSModel.from_pretrained(a.model, device_map="cuda:0", dtype=torch.bfloat16,
                                        attn_implementation="sdpa", local_files_only=True)
    spk = None
    for name in ("get_supported_speakers", "supported_speakers"):
        attr = getattr(tts, name, None)
        try:
            spk = attr() if callable(attr) else attr
        except Exception:
            spk = None
        if spk:
            break
    excluded = {s.strip().lower() for s in a.exclude.split(",") if s.strip()}
    speakers = [s for s in sorted(map(str, spk or [])) if s.lower() not in excluded]
    if not speakers:
        raise SystemExit(f"no usable speakers (model offers {spk}, excluded {sorted(excluded)})")
    print(f"speakers: {speakers}", flush=True)
    rng = random.Random(a.seed)
    qs = questions(a.n, Path(a.questions) if a.questions else None, a.seed)
    jobs = []
    for i, q in enumerate(qs):
        start = rng.randrange(len(speakers))
        for v in range(min(a.per_question, len(speakers))):
            jobs.append((i, q, speakers[(start + v) % len(speakers)]))
    mine = [j for k, j in enumerate(jobs) if k % a.num_shards == a.shard]
    made = 0
    for k, (i, q, s) in enumerate(mine):
        path = out / f"q{i:04d}_{s.lower()}.wav"
        if path.exists():
            continue
        torch.manual_seed(a.seed * 7919 + i * 31 + len(s))
        wavs, sr = tts.generate_custom_voice(text=q, language="English", speaker=s,
                                             max_new_tokens=512, do_sample=True)
        w = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
        tmp = path.with_name(path.stem + ".tmp.wav")
        sf.write(str(tmp), w, sr, subtype="PCM_16")
        os.replace(tmp, path)
        made += 1
        print(f"[prompts {a.shard}/{a.num_shards}] {k + 1}/{len(mine)} {path.name} {s:<10} "
              f"{len(w) / sr:5.1f}s  {q}", flush=True)
    print(f"[prompts {a.shard}/{a.num_shards}] {made} new, {len(mine)} in this shard, "
          f"{len(jobs)} files for {len(qs)} questions in {out}", flush=True)


if __name__ == "__main__":
    main()
