"""Emotion predictor runtime: one self-contained pack file -> calibrated 6-class probabilities.

Model: a RoBERTa sequence classifier (default init: an English emotion DistilRoBERTa, 6 layers,
82 M parameters) over (Aiden's reply so far, conversation context) - see emotion_text.py for
why the input is text. ~2-4 ms per clause on the GPU in fp16, 15-40 ms on a CPU core pool;
it runs in the avatar service's own thread while Qwen-TTS synthesises the clause, so it adds
no latency to the audio / video path.

The pack (train_emotion_predictor.py writes it) holds everything needed with the project's
pinned transformers 4.30.2 / tokenizers 0.13.3: the model config + fp16 weights, the BPE
vocab/merges text, max length, the temperature / prior-bias calibration and the recommended
decision thresholds. Training and the service build the tokenizer and the model with the SAME
functions below, so their inputs and logits are identical.

    python -m qwen_avatar.emotion_predictor --pack emotion_predictor.pt --user "My cat died" \
        --text "Oh, I'm so sorry. She was lucky to have you." [--bench 200] [--device cuda]
    python -m qwen_avatar.emotion_predictor --pack P --check check_samples.json   # parity check
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_avatar.emotion_text import LABELS, NUM_LABELS, model_inputs   # noqa: E402

PACK_TYPE = "qwen_emotion_predictor"
PACK_VERSION = 1
_TOK_LOCK = threading.Lock()


# ------------------------------------------------------------------ building blocks (train == runtime)

def build_tokenizer(vocab_json: str, merges_txt: str, kind: str = "fast"):
    """RoBERTa byte-level BPE from the vocab/merges TEXT (no tokenizer.json: its format changes
    between tokenizers versions, vocab.json + merges.txt never did)."""
    from transformers import RobertaTokenizer, RobertaTokenizerFast
    with _TOK_LOCK, tempfile.TemporaryDirectory(prefix="emo_tok_") as d:
        v, m = Path(d) / "vocab.json", Path(d) / "merges.txt"
        v.write_text(vocab_json, encoding="utf-8")
        m.write_text(merges_txt, encoding="utf-8")
        if kind == "fast":
            try:
                return RobertaTokenizerFast(vocab_file=str(v), merges_file=str(m))
            except Exception as e:                                   # noqa: BLE001
                print(f"[emotion_predictor] fast tokenizer unavailable ({e!r}); using the slow one", flush=True)
        return RobertaTokenizer(vocab_file=str(v), merges_file=str(m))


def tokenizer_files(model_dir) -> tuple[str, str]:
    d = Path(model_dir)
    v, m = d / "vocab.json", d / "merges.txt"
    if not (v.is_file() and m.is_file()):
        raise FileNotFoundError(f"{d}: vocab.json + merges.txt needed (a RoBERTa-family model)")
    return v.read_text(encoding="utf-8"), m.read_text(encoding="utf-8")


def encode(tok, items, max_len: int, device=None):
    """items: [(response, user, prev)] -> input_ids / attention_mask tensors."""
    a, b = zip(*(model_inputs(r, u, p) for r, u, p in items)) if items else ((), ())
    enc = tok(list(a), list(b), truncation=True, max_length=int(max_len), padding=True, return_tensors="pt")
    out = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
    if device is not None:
        out = {k: v.to(device, non_blocking=True) for k, v in out.items()}
    return out


_CFG_DROP = ("_name_or_path", "architectures", "transformers_version", "torch_dtype", "_commit_hash",
             "finetuning_task", "problem_type")


def config_dict(model) -> dict:
    d = {k: v for k, v in model.config.to_dict().items() if k not in _CFG_DROP}
    d.update(num_labels=NUM_LABELS, id2label={i: n for i, n in enumerate(LABELS)},
             label2id={n: i for i, n in enumerate(LABELS)})
    return d


def build_model(cfg: dict):
    from transformers import RobertaConfig, RobertaForSequenceClassification
    c = dict(cfg)
    c["id2label"] = {int(k): v for k, v in c.get("id2label", {}).items()} or {i: n for i, n in enumerate(LABELS)}
    c["label2id"] = {k: int(v) for k, v in c.get("label2id", {}).items()} or {n: i for i, n in enumerate(LABELS)}
    c["num_labels"] = NUM_LABELS
    return RobertaForSequenceClassification(RobertaConfig(**c))


_BUFFERS = ("position_ids", "embeddings.token_type_ids")   # persistent in some transformers versions only


def load_weights(model, sd: dict) -> None:
    """strict except for the index buffers above."""
    missing, unexpected = model.load_state_dict(
        {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=False)
    bad_m = [k for k in missing if not k.endswith(_BUFFERS)]
    bad_u = [k for k in unexpected if not k.endswith(_BUFFERS)]
    if bad_m or bad_u:
        raise RuntimeError(f"emotion predictor weights do not match the model: missing {bad_m[:6]} "
                           f"unexpected {bad_u[:6]}")


def make_pack(model, vocab_json: str, merges_txt: str, *, max_len: int, tok_kind: str,
              calibration: dict, decision: dict, metrics: dict, base_model: str, train_args: dict) -> dict:
    sd = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()
          for k, v in model.state_dict().items() if not k.endswith(_BUFFERS)}
    return {"type": PACK_TYPE, "version": PACK_VERSION, "labels": list(LABELS), "arch": "roberta-seqcls",
            "config": config_dict(model), "state_dict": sd,
            "tokenizer": {"vocab_json": vocab_json, "merges_txt": merges_txt, "kind": tok_kind},
            "max_len": int(max_len), "input_format": "emotion_text.model_inputs/v1",
            "calibration": calibration, "decision": decision, "metrics": metrics,
            "base_model": base_model, "train": train_args, "created": time.strftime("%Y-%m-%d %H:%M:%S")}


def load_pack(path) -> dict:
    p = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(p, dict) or p.get("type") != PACK_TYPE:
        raise ValueError(f"{path} is not an emotion predictor pack (type {p.get('type') if isinstance(p, dict) else type(p)})")
    if int(p.get("version", 0)) > PACK_VERSION:
        raise ValueError(f"{path}: pack version {p.get('version')} is newer than this code ({PACK_VERSION})")
    if list(p["labels"]) != list(LABELS):
        raise ValueError(f"{path}: labels {p['labels']} != {list(LABELS)}")
    return p


def calibrated_probs(logits: np.ndarray, temperature: float = 1.0, bias=None) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-3)
    if bias is not None:
        z = z + np.asarray(bias, dtype=np.float64)
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(-1, keepdims=True)).astype(np.float32)


# ------------------------------------------------------------------ runtime

class EmotionPredictor:
    """Thread-safe wrapper (one lock): predict(response, user, prev) -> probs [6] (calibrated)."""

    def __init__(self, pack, device="cuda", fp16: bool | None = None, threads: int | None = None):
        self.pack = load_pack(pack) if not isinstance(pack, dict) else pack
        self.path = str(pack) if not isinstance(pack, dict) else None
        want = torch.device(device)
        self.device = want if (want.type != "cuda" or torch.cuda.is_available()) else torch.device("cpu")
        if self.device.type == "cpu" and threads:
            torch.set_num_threads(int(threads))
        t = self.pack["tokenizer"]
        self.tok = build_tokenizer(t["vocab_json"], t["merges_txt"], t.get("kind", "fast"))
        self.max_len = int(self.pack.get("max_len", 160))
        model = build_model(self.pack["config"])
        load_weights(model, self.pack["state_dict"])
        self.fp16 = (self.device.type == "cuda") if fp16 is None else bool(fp16 and self.device.type == "cuda")
        self.model = (model.half() if self.fp16 else model.float()).to(self.device).eval()
        cal = self.pack.get("calibration") or {}
        self.temperature = float(cal.get("temperature", 1.0))
        self.bias = np.asarray(cal.get("bias") or [0.0] * NUM_LABELS, dtype=np.float64)
        self.decision = dict(self.pack.get("decision") or {})
        self.stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self.lock = threading.Lock()
        self.n_params = sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def logits(self, items) -> np.ndarray:
        if not items:
            return np.zeros((0, NUM_LABELS), np.float32)
        with self.lock:
            enc = encode(self.tok, items, self.max_len)
            if self.stream is not None:
                with torch.cuda.stream(self.stream):
                    enc = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}
                    out = self.model(**enc).logits.float()
                    res = out.cpu()                                  # synchronises this stream only
            else:
                res = self.model(**enc).logits.float()
        return res.numpy()

    def predict_batch(self, items) -> np.ndarray:
        return calibrated_probs(self.logits(items), self.temperature, self.bias)

    def predict(self, response: str, user: str = "", prev: str = "") -> np.ndarray:
        return self.predict_batch([(response, user, prev)])[0]

    def label(self, response: str, user: str = "", prev: str = "") -> tuple[str, float, np.ndarray]:
        p = self.predict(response, user, prev)
        i = int(p.argmax())
        return LABELS[i], float(p[i]), p

    def info(self) -> dict:
        return {"pack": Path(self.path).name if self.path else None, "device": str(self.device),
                "fp16": self.fp16, "params_m": round(self.n_params / 1e6, 1), "max_len": self.max_len,
                "temperature": self.temperature, "decision": self.decision,
                "metrics": {k: v for k, v in (self.pack.get("metrics") or {}).items()
                            if isinstance(v, (int, float))}}

    def benchmark(self, n: int = 200, text: str | None = None) -> dict:
        item = (text or "Oh no, I'm really sorry to hear that. Losing a pet is so hard, and it's okay to "
                        "feel sad for a while.", "My dog died this morning.", "")
        for _ in range(10):
            self.predict(*item)
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            self.predict(*item)
            ts.append((time.perf_counter() - t0) * 1000.0)
        return {"device": str(self.device), "fp16": self.fp16, "n": n,
                "p50_ms": round(float(np.percentile(ts, 50)), 2), "p95_ms": round(float(np.percentile(ts, 95)), 2),
                "max_ms": round(float(np.max(ts)), 2)}


def check_parity(pred: EmotionPredictor, samples_path) -> dict:
    """Compare this runtime's probabilities with the trainer's (check_samples.json)."""
    s = json.loads(Path(samples_path).read_text())
    items = [(x["response"], x.get("user", ""), x.get("prev", "")) for x in s["items"]]
    got = np.concatenate([pred.predict_batch(items[i:i + 32]) for i in range(0, len(items), 32)])
    exp = np.asarray([x["probs"] for x in s["items"]], dtype=np.float32)
    diff = float(np.abs(got - exp).max()) if len(items) else 0.0
    agree = float((got.argmax(1) == exp.argmax(1)).mean()) if len(items) else 1.0
    # fp16 (runtime) vs fp32 (trainer reference): near-ties may flip, real mismatches are far larger
    return {"n": len(items), "max_abs_diff": round(diff, 5), "argmax_agreement": round(agree, 4),
            "ok": bool(agree >= 0.97 and diff < 0.1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--text", action="append", default=[], help="Aiden's reply (repeatable)")
    ap.add_argument("--user", default="", help="the user's message before the reply")
    ap.add_argument("--prev", default="", help="Aiden's previous reply")
    ap.add_argument("--bench", type=int, default=0, help="latency benchmark with N predictions")
    ap.add_argument("--check", default="", help="check_samples.json from the trainer (parity check)")
    ap.add_argument("--json", action="store_true", help="print one JSON line per result")
    a = ap.parse_args()
    t0 = time.perf_counter()
    pred = EmotionPredictor(a.pack, a.device)
    info = {**pred.info(), "load_s": round(time.perf_counter() - t0, 2)}
    print("PREDICTOR " + json.dumps(info, default=str), flush=True)
    for t in a.text:
        lab, p, probs = pred.label(t, a.user, a.prev)
        r = {"text": t, "emotion": lab, "p": round(p, 4), "probs": dict(zip(LABELS, [round(float(x), 4) for x in probs]))}
        print(("PRED " + json.dumps(r)) if a.json else f"{lab:9s} {p:.2f}  {t}", flush=True)
    if a.check:
        r = check_parity(pred, a.check)
        print("PARITY " + json.dumps(r), flush=True)
        if not r["ok"]:
            sys.exit(2)
    if a.bench:
        print("BENCH " + json.dumps(pred.benchmark(a.bench)), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
