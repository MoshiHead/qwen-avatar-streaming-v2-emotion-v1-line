"""Train the emotion predictor (6 classes) on the emo_pred_build dataset; single GPU or DDP.

Model: RoBERTa sequence classifier initialised from an English emotion DistilRoBERTa
(--base, default j-hartmann/emotion-english-distilroberta-base: anger/disgust/fear/joy/neutral/
sadness/surprise; its rows for our 6 classes initialise the new head, fear is dropped) or any
RoBERTa-family model (distilroberta-base, roberta-base ...). Input = (Aiden's reply so far,
'User: ... | Aiden before: ...'), emotion_text.model_inputs - the same function the service uses.

Training samples follow the runtime: the reply is cut at Aiden's real clause boundaries
(emotion_text.clause_prefixes: lead-in, clauses) so the model learns to decide from the first
clause (what the avatar knows when it starts speaking) and to refine with later clauses; the
user text gets speech-recognition style variation; context is dropped at random.
Loss = (1 - soft_w) * cross-entropy(label smoothing) + soft_w * cross-entropy(judge soft label).

Evaluation (rank 0): val/test/test_unseen x {full reply, first clause, every clause prefix}
+ the hand-written challenge set (emotion_challenge.jsonl, never generated); accuracy, macro and
per-class precision / recall / F1, confusion matrices (csv + png), ECE; best checkpoint by
mean(macro-F1 full, macro-F1 first clause) on val. Then temperature calibration on val, the
recommended decision thresholds (precision of non-neutral decisions), the exported pack
(emotion_predictor.pt), a runtime parity sample set and a latency benchmark.

    python -m qwen_avatar.train_emotion_predictor --data DATA/dataset --base MODEL_DIR --out RUN
    torchrun --nproc_per_node 4 -m qwen_avatar.train_emotion_predictor ...        (scripts/train_emotion_predictor.sh)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_avatar.emotion_predictor import (EmotionPredictor, build_tokenizer, calibrated_probs,   # noqa: E402
                                           check_parity, config_dict, encode, make_pack, tokenizer_files)
from qwen_avatar.emotion_text import (LABEL_INDEX, LABELS, NUM_LABELS, asr_style, clause_prefixes,  # noqa: E402
                                      label_name)

HERE = Path(__file__).resolve().parent
CHALLENGE = HERE / "emotion_challenge.jsonl"


# ------------------------------------------------------------------ infrastructure

class Dist:
    def __init__(self, device_arg: str):
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.local = int(os.environ.get("LOCAL_RANK", "0"))
        use_cuda = device_arg.startswith("cuda") and torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(self.local)
            self.device = torch.device("cuda", self.local)
        else:
            self.device = torch.device("cpu")
        self.backend = os.environ.get("DIST_BACKEND") or ("nccl" if use_cuda else "gloo")
        if self.world > 1:
            import datetime
            dist.init_process_group(self.backend, timeout=datetime.timedelta(
                minutes=float(os.environ.get("DIST_TIMEOUT_MIN", "30"))))
        self.main = self.rank == 0

    def barrier(self):
        if self.world > 1:
            if self.backend == "nccl":
                dist.barrier(device_ids=[self.local])
            else:
                dist.barrier()

    def mean(self, x: float) -> float:
        if self.world == 1:
            return x
        t = torch.tensor([x], dtype=torch.float64, device=self.device)
        dist.all_reduce(t)
        return float(t.item() / self.world)

    def close(self):
        if self.world > 1 and dist.is_initialized():
            dist.destroy_process_group()


class Log:
    def __init__(self, path, main):
        self.main = main
        self.fh = open(path, "a", buffering=1, encoding="utf-8") if main else None

    def __call__(self, *parts):
        if not self.main:
            return
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [emo-pred] " + " ".join(str(p) for p in parts)
        print(line, flush=True)
        self.fh.write(line + "\n")


def atomic_save(obj, path: Path):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_text(path: Path, text: str):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def fmt_s(s):
    s = int(max(0, s))
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def read_jsonl(path) -> list[dict]:
    rows = []
    if not Path(path).exists():
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ------------------------------------------------------------------ data

def normalise_rows(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        e = label_name(r.get("emotion", r.get("label")))
        out.append({"id": r.get("id", ""), "emotion": e, "label": LABEL_INDEX[e], "user": r.get("user", "") or "",
                    "prev": r.get("prev", "") or "", "response": r["response"],
                    "prefixes": clause_prefixes(r["response"]) or [r["response"]],
                    "soft": r.get("judge_probs"), "mode": r.get("mode", ""), "domain": r.get("domain", ""),
                    "note": r.get("note", "")})
    return out


def eval_items(rows: list[dict], view: str):
    """view: full | first | all -> (items [(response, user, prev)], labels, row index per item)."""
    items, ys, idx = [], [], []
    for k, r in enumerate(rows):
        pf = r["prefixes"]
        seq = [r["response"]] if view == "full" else [pf[0]] if view == "first" else pf
        for t in seq:
            items.append((t, r["user"], r["prev"]))
            ys.append(r["label"])
            idx.append(k)
    return items, np.asarray(ys, np.int64), np.asarray(idx, np.int64)


def train_sample(r: dict, rnd: random.Random, a) -> tuple:
    pf = r["prefixes"]
    resp = rnd.choice(pf[:-1]) if (len(pf) > 1 and rnd.random() < a.prefix_p) else r["response"]
    user = "" if rnd.random() < a.user_drop else (asr_style(r["user"], rnd) if rnd.random() < a.asr_p else r["user"])
    prev = "" if rnd.random() < a.prev_drop else r["prev"]
    soft = r["soft"] if r["soft"] else [1.0 if i == r["label"] else 0.0 for i in range(NUM_LABELS)]
    return resp, user, prev, r["label"], soft


# ------------------------------------------------------------------ metrics

def confusion(y, pred, n=NUM_LABELS):
    cm = np.zeros((n, n), np.int64)
    for t, p in zip(y, pred):
        cm[int(t), int(p)] += 1
    return cm


def prf(cm) -> dict:
    tp = np.diag(cm).astype(np.float64)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    sup = cm.sum(1)
    present = sup > 0
    res = {"accuracy": float(tp.sum() / max(cm.sum(), 1)),
           "macro_precision": float(prec[present].mean()) if present.any() else 0.0,
           "macro_recall": float(rec[present].mean()) if present.any() else 0.0,
           "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
           "weighted_f1": float((f1 * sup).sum() / max(sup.sum(), 1)), "n": int(cm.sum()),
           "per_class": {LABELS[i]: {"precision": round(float(prec[i]), 4), "recall": round(float(rec[i]), 4),
                                     "f1": round(float(f1[i]), 4), "support": int(sup[i])} for i in range(len(sup))}}
    return res


def ece(probs, y, bins=15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(np.float64)
    e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def fit_temperature(logits, y) -> float:
    best, bt = 1e9, 1.0
    for t in np.arange(0.5, 3.01, 0.05):
        p = calibrated_probs(logits, t)
        nll = float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-9)).mean())
        if nll < best:
            best, bt = nll, float(t)
    return round(bt, 2)


def decide(probs, min_conf) -> np.ndarray:
    pred = probs.argmax(1)
    return np.where(probs.max(1) >= min_conf, pred, LABEL_INDEX["neutral"])


def choose_min_conf(probs, y, target_precision) -> float:
    """Smallest threshold at which non-neutral decisions are right >= target_precision of the time
    (wrong emotional faces are worse than a neutral one)."""
    for t in np.arange(0.30, 0.86, 0.02):
        d = decide(probs, t)
        emo = d != LABEL_INDEX["neutral"]
        if emo.sum() < 20:
            break
        if float((d[emo] == y[emo]).mean()) >= target_precision:
            return round(float(t), 2)
    return 0.6


def save_confusion_png(cm, path, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:                                    # noqa: BLE001
        return
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(NUM_LABELS), LABELS, rotation=30)
    ax.set_yticks(range(NUM_LABELS), LABELS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------ model

def init_model(base: Path, log):
    from transformers import RobertaForSequenceClassification
    model = RobertaForSequenceClassification.from_pretrained(
        str(base), num_labels=NUM_LABELS, ignore_mismatched_sizes=True,
        id2label={i: n for i, n in enumerate(LABELS)}, label2id={n: i for i, n in enumerate(LABELS)})
    # copy the source head's rows for our classes (an emotion-trained base starts from its own head)
    try:
        src_cfg = json.loads((base / "config.json").read_text())
        src_labels = {int(k): v for k, v in (src_cfg.get("id2label") or {}).items()}
        names = {}
        for i, n in src_labels.items():
            try:
                names[label_name(n)] = i
            except ValueError:
                pass
        if len(names) >= 4:
            sd = None
            if (base / "model.safetensors").exists():
                from safetensors.torch import load_file
                sd = load_file(str(base / "model.safetensors"))
            elif (base / "pytorch_model.bin").exists():
                sd = torch.load(str(base / "pytorch_model.bin"), map_location="cpu")
            w, b = sd.get("classifier.out_proj.weight"), sd.get("classifier.out_proj.bias")
            if w is not None and b is not None and w.shape[1] == model.classifier.out_proj.weight.shape[1]:
                with torch.no_grad():
                    for j, n in enumerate(LABELS):
                        if n in names:
                            model.classifier.out_proj.weight[j] = w[names[n]]
                            model.classifier.out_proj.bias[j] = b[names[n]]
                log(f"head initialised from the base model's classes {sorted(names)} "
                    f"(dropped: {[v for v in src_labels.values() if v not in names.values() and v not in names]})")
    except Exception as e:                               # noqa: BLE001 - a fresh head is fine too
        log(f"head: fresh initialisation ({e!r})")
    return model


@torch.no_grad()
def predict_logits(model, tok, items, max_len, device, bs=128, amp=True) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(items), bs):
        enc = encode(tok, items[i:i + bs], max_len, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            out.append(model(**enc).logits.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, NUM_LABELS), np.float32)


def score_sets(model, tok, sets, a, device, T=1.0, min_conf=None) -> dict:
    res = {}
    for name, rows in sets.items():
        if not rows:
            continue
        for view in ("full", "first", "all"):
            items, y, _ = eval_items(rows, view)
            p = calibrated_probs(predict_logits(model, tok, items, a.max_len, device), T)
            m = prf(confusion(y, p.argmax(1)))
            m["ece"] = round(ece(p, y), 4)
            if min_conf is not None:
                md = prf(confusion(y, decide(p, min_conf)))
                m["decision"] = {"min_conf": min_conf, "accuracy": md["accuracy"], "macro_f1": md["macro_f1"],
                                 "per_class": md["per_class"]}
            res[f"{name}/{view}"] = m
    return res


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset folder (train/val/test/test_unseen.jsonl)")
    ap.add_argument("--base", required=True, help="local RoBERTa-family model folder (config, weights, vocab, merges)")
    ap.add_argument("--base_name", default="", help="name recorded in the pack (default: folder name)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=5.0)
    ap.add_argument("--max_steps", type=int, default=0, help="stop after N steps (smoke test)")
    ap.add_argument("--batch", type=int, default=64, help="per GPU")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head_lr_mult", type=float, default=5.0)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--max_len", type=int, default=160)
    ap.add_argument("--label_smoothing", type=float, default=0.05)
    ap.add_argument("--soft_w", type=float, default=0.3, help="weight of the judge's soft labels")
    ap.add_argument("--prefix_p", type=float, default=0.5, help="share of samples cut at a clause boundary")
    ap.add_argument("--user_drop", type=float, default=0.05)
    ap.add_argument("--prev_drop", type=float, default=0.4)
    ap.add_argument("--asr_p", type=float, default=0.3)
    ap.add_argument("--class_weights", default="sqrt", choices=["sqrt", "none"])
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--ckpt_every", type=int, default=500)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--limit_train", type=int, default=0, help="use N training rows (smoke test)")
    ap.add_argument("--limit_eval", type=int, default=0, help="use N rows per eval set (smoke test)")
    ap.add_argument("--target_precision", type=float, default=0.85,
                    help="precision of non-neutral decisions used to choose the confidence threshold")
    ap.add_argument("--challenge", default=str(CHALLENGE))
    ap.add_argument("--resume", default="auto", choices=["auto", "never"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()

    D = Dist(a.device)
    out = Path(a.out)
    if D.main:
        for d in ("checkpoints", "eval", "export"):
            (out / d).mkdir(parents=True, exist_ok=True)
    D.barrier()
    log = Log(out / "train.log", D.main)
    random.seed(a.seed + D.rank)
    np.random.seed(a.seed + D.rank)
    torch.manual_seed(a.seed)
    device = D.device
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data = Path(a.data)
    train = normalise_rows(read_jsonl(data / "train.jsonl"))
    if a.limit_train:
        train = random.Random(a.seed).sample(train, min(a.limit_train, len(train)))
    sets = {s: normalise_rows(read_jsonl(data / f"{s}.jsonl")) for s in ("val", "test", "test_unseen")}
    if a.challenge and Path(a.challenge).exists():
        sets["challenge"] = normalise_rows(read_jsonl(a.challenge))
    if a.limit_eval:
        sets = {k: v[:a.limit_eval] for k, v in sets.items()}
    if not train or not sets.get("val"):
        raise SystemExit(f"no train/val data in {data}")
    counts = np.bincount([r["label"] for r in train], minlength=NUM_LABELS)
    log(f"data: train {len(train)} " + str(dict(zip(LABELS, counts.tolist()))) + " | " +
        " ".join(f"{k} {len(v)}" for k, v in sets.items()) + f" | world {D.world} on {device}")

    base = Path(a.base)
    vocab, merges = tokenizer_files(base)
    tok = build_tokenizer(vocab, merges, "fast")
    tok_kind = "fast" if type(tok).__name__.endswith("Fast") else "slow"
    model = init_model(base, log).to(device)
    raw = model
    if D.world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[D.local] if device.type == "cuda" else None)

    head = [p for n, p in raw.named_parameters() if n.startswith("classifier.")]
    body_decay = [p for n, p in raw.named_parameters() if not n.startswith("classifier.")
                  and not any(k in n for k in ("bias", "LayerNorm", "layer_norm"))]
    body_nodecay = [p for n, p in raw.named_parameters() if not n.startswith("classifier.")
                    and any(k in n for k in ("bias", "LayerNorm", "layer_norm"))]
    opt = torch.optim.AdamW([{"params": body_decay, "weight_decay": a.weight_decay, "lr": a.lr},
                             {"params": body_nodecay, "weight_decay": 0.0, "lr": a.lr},
                             {"params": head, "weight_decay": 0.0, "lr": a.lr * a.head_lr_mult}])
    base_lrs = [g["lr"] for g in opt.param_groups]
    spe = math.ceil(len(train) / (a.batch * D.world))
    total = a.max_steps or max(1, int(round(a.epochs * spe)))
    warm = max(1, int(a.warmup_ratio * total))
    if a.class_weights == "sqrt":
        w = np.sqrt(counts.sum() / (NUM_LABELS * np.maximum(counts, 1)))
        cw = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)
    else:
        cw = None

    step, best, hist = 0, -1.0, []
    latest = out / "checkpoints" / "latest.pt"
    if a.resume == "auto" and latest.exists():
        st = torch.load(latest, map_location="cpu", weights_only=False)
        raw.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step, best, hist = int(st["step"]), float(st["best"]), st.get("hist", [])
        log(f"resumed from {latest} at step {step}/{total} (best score {best:.4f})")
    log(f"steps {total} ({spe}/epoch x {a.epochs} epochs, batch {a.batch} x {D.world} GPU) warmup {warm} | "
        f"params {sum(p.numel() for p in raw.parameters()) / 1e6:.1f}M | tokenizer {tok_kind}")

    def lr_at(s):
        return s / warm if s < warm else max(0.0, (total - s) / max(1, total - warm))

    def evaluate_and_save(tag):
        nonlocal best
        if D.main:
            ev = score_sets(raw, tok, {"val": sets["val"]}, a, device)
            score = 0.5 * (ev["val/full"]["macro_f1"] + ev["val/first"]["macro_f1"])
            hist.append({"step": step, "score": round(score, 4), "val_full_f1": round(ev["val/full"]["macro_f1"], 4),
                         "val_first_f1": round(ev["val/first"]["macro_f1"], 4),
                         "val_all_acc": round(ev["val/all"]["accuracy"], 4)})
            is_best = score > best
            if is_best:
                best = score
                atomic_save({"model": {k: v.detach().cpu() for k, v in raw.state_dict().items()}, "step": step,
                             "score": score, "config": config_dict(raw)}, out / "checkpoints" / "best.pt")
            log(f"eval {tag} step {step}: val macro-F1 full {ev['val/full']['macro_f1']:.4f} first-clause "
                f"{ev['val/first']['macro_f1']:.4f} | acc all-prefixes {ev['val/all']['accuracy']:.4f} | "
                f"score {score:.4f}" + (" *best*" if is_best else ""))
            raw.train()
        D.barrier()

    def save_latest():
        if D.main:
            atomic_save({"model": raw.state_dict(), "opt": opt.state_dict(), "step": step, "best": best,
                         "hist": hist}, latest)

    use_amp = device.type == "cuda"
    model.train()
    t0, tl, acc_loss, acc_n = time.time(), time.time(), 0.0, 0
    while step < total:
        epoch = step // spe
        perm = np.random.RandomState(a.seed + epoch).permutation(len(train))
        # every rank runs exactly `spe` full batches per epoch (its shard is cycled to fill the last
        # one): equal step counts keep DDP in lockstep and make the resume offset exact
        mine = np.resize(perm[D.rank::D.world], spe * a.batch)
        start = (step % spe) * a.batch
        rnd = random.Random(f"{a.seed}/{epoch}/{D.rank}/{start}")
        for b0 in range(start, spe * a.batch, a.batch):
            if step >= total:
                break
            idx = mine[b0:b0 + a.batch]
            samples = [train_sample(train[i], rnd, a) for i in idx]
            enc = encode(tok, [(s[0], s[1], s[2]) for s in samples], a.max_len, device)
            y = torch.tensor([s[3] for s in samples], device=device)
            soft = torch.tensor([s[4] for s in samples], dtype=torch.float32, device=device)
            for g, lr0 in zip(opt.param_groups, base_lrs):
                g["lr"] = lr0 * lr_at(step)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(**enc).logits.float()
            hard = F.cross_entropy(logits, y, weight=cw, label_smoothing=a.label_smoothing)
            sl = -(soft / soft.sum(1, keepdim=True) * F.log_softmax(logits, -1)).sum(1).mean()
            loss = (1 - a.soft_w) * hard + a.soft_w * sl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
            opt.step()
            step += 1
            acc_loss += float(loss.detach())
            acc_n += 1
            if step % a.log_every == 0:
                ls = D.mean(acc_loss / max(acc_n, 1))
                sps = a.log_every / max(time.time() - tl, 1e-6)
                tl = time.time()
                log(f"step {step}/{total} epoch {step / spe:.2f} loss {ls:.4f} lr {opt.param_groups[0]['lr']:.2e} "
                    f"{sps:.1f} it/s ETA {fmt_s((total - step) / max(sps, 1e-6))}")
                acc_loss, acc_n = 0.0, 0
            if step % a.eval_every == 0 or step == total:
                evaluate_and_save(f"{step}")
            if step % a.ckpt_every == 0 or step == total:
                save_latest()
    if not (out / "checkpoints" / "best.pt").exists():
        evaluate_and_save("final")
    D.barrier()
    if not D.main:
        D.close()
        return

    # ------------------------------------------------------------ final: calibrate, evaluate, export
    bst = torch.load(out / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    raw.load_state_dict(bst["model"])
    raw.eval()
    log(f"best checkpoint: step {bst['step']} score {bst['score']:.4f}")
    v_items, v_y, _ = eval_items(sets["val"], "all")
    v_logits = predict_logits(raw, tok, v_items, a.max_len, device)
    T = fit_temperature(v_logits, v_y)
    v_p = calibrated_probs(v_logits, T)
    min_conf = choose_min_conf(v_p, v_y, a.target_precision)
    decision = {"min_conf": min_conf, "switch_conf": round(max(min_conf + 0.1, 0.6), 2), "margin": 0.2}
    log(f"calibration: temperature {T} (val ECE {ece(calibrated_probs(v_logits, 1.0), v_y):.3f} -> "
        f"{ece(v_p, v_y):.3f}); decision thresholds {decision}")
    metrics = score_sets(raw, tok, sets, a, device, T=T, min_conf=min_conf)
    for name, m in metrics.items():
        log(f"{name:24s} acc {m['accuracy']:.4f} macro-F1 {m['macro_f1']:.4f} (n {m['n']}) | "
            + " ".join(f"{k[:4]} {v['f1']:.2f}" for k, v in m["per_class"].items()))
    ev = out / "eval"
    for name in [k for k in metrics if k.endswith(("/full", "/first"))]:
        s, view = name.split("/")
        items, y, idx = eval_items(sets[s], view)
        p = calibrated_probs(predict_logits(raw, tok, items, a.max_len, device), T)
        cm = confusion(y, p.argmax(1))
        tag = name.replace("/", "_")
        np.savetxt(ev / f"confusion_{tag}.csv", cm, fmt="%d", delimiter=",", header=",".join(LABELS))
        save_confusion_png(cm, ev / f"confusion_{tag}.png",
                           f"{name}: acc {metrics[name]['accuracy']:.3f}, macro-F1 {metrics[name]['macro_f1']:.3f}")
        if view == "full":
            errs = []
            for k in np.where(p.argmax(1) != y)[0][:300]:
                r = sets[s][int(idx[k])]
                errs.append({"id": r["id"], "true": LABELS[int(y[k])], "pred": LABELS[int(p[k].argmax())],
                             "p": round(float(p[k].max()), 3), "user": r["user"], "prev": r["prev"],
                             "response": r["response"], "mode": r["mode"], "note": r["note"]})
            atomic_text(ev / f"errors_{tag}.jsonl", "".join(json.dumps(e) + "\n" for e in errs))

    # ---- export the pack + parity samples (runtime loader must reproduce these probabilities)
    calibration = {"temperature": T, "bias": [0.0] * NUM_LABELS}
    summary = {k: round(v["macro_f1"], 4) for k, v in metrics.items()}
    summary.update({f"{k}_acc": round(v["accuracy"], 4) for k, v in metrics.items()})
    pack = make_pack(raw, vocab, merges, max_len=a.max_len, tok_kind=tok_kind, calibration=calibration,
                     decision=decision, metrics=summary, base_model=a.base_name or base.name,
                     train_args={k: v for k, v in vars(a).items()})
    pk_path = out / "export" / "emotion_predictor.pt"
    atomic_save(pack, pk_path)
    rows = (sets.get("test") or sets["val"])[:24] + sets.get("challenge", [])[:24]
    items = []
    for r in rows:
        for t in dict.fromkeys([r["prefixes"][0], r["response"]]):
            items.append((t, r["user"], r["prev"]))
    probs = calibrated_probs(predict_logits(raw, tok, items, a.max_len, device, amp=False), T)   # fp32 reference
    samples = {"items": [{"response": t, "user": u, "prev": pv, "probs": [round(float(x), 5) for x in pr]}
                         for (t, u, pv), pr in zip(items, probs)]}
    atomic_text(out / "export" / "check_samples.json", json.dumps(samples))
    pred = EmotionPredictor(pk_path, str(device))
    parity = check_parity(pred, out / "export" / "check_samples.json")
    bench = {"gpu": pred.benchmark(100) if device.type == "cuda" else None}
    del pred
    cpu_pred = EmotionPredictor(pk_path, "cpu", threads=4)
    bench["cpu4"] = cpu_pred.benchmark(30)
    del cpu_pred
    log(f"exported {pk_path} ({pk_path.stat().st_size / 1e6:.0f} MB) | parity {parity} | latency {bench}")
    report = {"best_step": bst["step"], "best_val_score": bst["score"], "calibration": calibration,
              "decision": decision, "metrics": metrics, "parity": parity, "latency": bench, "history": hist,
              "train_counts": dict(zip(LABELS, counts.tolist())), "time_s": round(time.time() - t0, 1),
              "args": vars(a)}
    atomic_text(out / "metrics.json", json.dumps(report, indent=1, default=str))
    if not parity["ok"]:
        log("ERROR: the runtime loader does not reproduce the trainer's probabilities (see parity above)")
        D.close()
        sys.exit(3)
    log(f"done in {fmt_s(time.time() - t0)}")
    D.close()


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
