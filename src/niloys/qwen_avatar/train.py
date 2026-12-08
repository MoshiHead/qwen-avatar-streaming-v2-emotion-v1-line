"""Train the audio -> motion adapter (the audio student): single GPU or multi-GPU DDP, resumable.

Same network as the shipped Helium student (student.model.CausalMotionStudent), with
helium_dim = 520 * (context+1): the input is a stack of the last context+1 audio feature
vectors instead of one PersonaPlex hidden state. The checkpoint therefore loads with the
unchanged try19 `load_student` and runs on the unchanged CUDA-graphed `make_student_sampler`.

Targets. Input step t (audio of step t, plus `context` steps of past) predicts the motion of
step t-L (L = --lookahead): the motion of a step is produced once the audio L steps after it
has been heard. prev_motion is the motion of step t-L-1 (teacher forced, with noise, then a
scheduled-sampling pass on the model's own predictions).

Warm start (--init, the shipped motion_student_38M.pt): every weight except the input
LayerNorm/projection is copied, the motion normalisation is reused, and the new audio
projection is additionally trained to reproduce the OLD student's Helium embedding of the
target step (the dataset stores the Helium hidden that produced every label).

Multi-GPU. Launch with torchrun (scripts/train.sh does): every process draws its own random
crops (different seeds), gradients are averaged by DistributedDataParallel. The schedule is
measured in "base steps" = samples seen / --batch, so N GPUs finish the same --steps in 1/N of
the optimizer steps, and a run can be resumed on a different number of GPUs. The learning rate
is scaled by sqrt(world size) (--lr_scale).

Resuming. Every --ckpt_every base steps OUT/checkpoints/latest.pt (model, optimizer, counters,
best score) is written atomically; --resume auto (default) continues from it.

Outputs (OUT):
    final.pt            the adapter to deploy (best held-out free-running error), for the service
    best.pt / last.pt   deployable packs (same format)
    checkpoints/        latest.pt + the last --keep step_*.pt (full training state)
    train.log           human-readable log;  metrics.jsonl  one JSON record per log/eval
    adapter_info.json   summary of the final adapter

    torchrun --nproc_per_node N -m qwen_avatar.train --data DATA --out runs/adapter --init weights/motion_student_38M.pt
    python -m qwen_avatar.train --data DATA --eval_only runs/adapter/final.pt
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import queue
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from student.model import CausalMotionStudent, StudentConfig
from qwen_avatar.dataset import atomic_save_npy, atomic_write_text, list_sessions, split
from qwen_avatar.features import FEAT_DIM, MIMI_DIM, N_SUB, ENERGY_FLOOR_DB, stack_context
from qwen_avatar.monitor import Log, fmt_s, gpu_line, visible_gpus

NEW_PREFIXES = ("helium_ln.", "helium_proj.")


# ---------------------------------------------------------------- distributed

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
        # DIST_BACKEND (set by scripts/train.sh after qwen_avatar.dist_check) may force gloo on pods
        # where NCCL cannot talk between the GPUs; gloo works with CUDA tensors and DDP too.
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

    def all_mean(self, values: list[float]) -> list[float]:
        if self.world == 1:
            return values
        t = torch.tensor(values, dtype=torch.float64, device=self.device)
        dist.all_reduce(t)
        return (t / self.world).tolist()

    def broadcast_flag(self, flag: bool) -> bool:
        if self.world == 1:
            return flag
        t = torch.tensor([1 if flag else 0], device=self.device)
        dist.broadcast(t, 0)
        return bool(t.item())

    def close(self):
        if self.world > 1 and dist.is_initialized():
            dist.destroy_process_group()


# ---------------------------------------------------------------- data

class Session:
    __slots__ = ("name", "feats", "motion", "he", "speech", "n")


@torch.no_grad()
def teacher_embedding(teacher: CausalMotionStudent, helium: np.ndarray, device, chunk: int = 4096):
    """The OLD student's per-step input embedding helium_proj(helium_ln(norm(h))) -> f16 [n, d_model]."""
    outs = []
    for i in range(0, helium.shape[0], chunk):
        h = torch.from_numpy(np.asarray(helium[i:i + chunk], dtype=np.float32)).to(device)
        h = (h - teacher.helium_mean) / teacher.helium_std
        outs.append(teacher.helium_proj(teacher.helium_ln(h)).half().cpu())
    return torch.cat(outs).numpy()


def file_tag(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def load_teacher(path, device):
    pack = torch.load(path, map_location="cpu", weights_only=False)
    teacher = CausalMotionStudent(StudentConfig(**pack["cfg"])).float()
    teacher.load_state_dict(pack["model"])
    teacher = teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, pack


def build_he_cache(data: Path, names, init: str, D: Dist, log) -> Path | None:
    """Teacher embeddings of every session, computed once (split across ranks) and memory-mapped."""
    if not init:
        return None
    cache = data / ".cache" / f"he_{file_tag(init)}"
    cache.mkdir(parents=True, exist_ok=True)
    mine = [n for i, n in enumerate(names) if i % D.world == D.rank
            and (data / f"{n}.helium.npy").exists() and not (cache / f"{n}.npy").exists()]
    if mine:
        teacher, _ = load_teacher(init, D.device)
        t0 = time.time()
        for n in mine:
            he = teacher_embedding(teacher, np.load(data / f"{n}.helium.npy", mmap_mode="r"), D.device)
            atomic_save_npy(cache / f"{n}.npy", he)
        del teacher
        if D.main:
            log(f"teacher embeddings: {len(mine)} sessions on rank 0 in {time.time() - t0:.0f}s "
                f"(all ranks share the work) -> {cache}")
    D.barrier()
    return cache


def load_sessions(data: Path, names, he_cache: Path | None, variants_needed: int, log) -> list[Session]:
    out, skipped = [], []
    for name in names:
        fp = data / f"{name}.feats.npy"
        if not fp.exists():
            skipped.append(f"{name}: no features")
            continue
        s = Session()
        s.name = name
        s.feats = np.load(fp, mmap_mode="r")
        if s.feats.shape[0] < variants_needed:
            skipped.append(f"{name}: {s.feats.shape[0]} variants < {variants_needed}")
            continue
        s.motion = np.load(data / f"{name}.motion.npy").astype(np.float32)
        s.n = int(min(s.feats.shape[1], s.motion.shape[0]))
        sp = data / f"{name}.speech.npy"
        s.speech = np.load(sp)[: s.n] if sp.exists() else np.ones(s.n, bool)
        s.he = None
        if he_cache is not None and (he_cache / f"{name}.npy").exists():
            s.he = np.load(he_cache / f"{name}.npy", mmap_mode="r")
        out.append(s)
    if skipped and log:
        log(f"skipped {len(skipped)} sessions (run feature extraction): {skipped[:3]}")
    return out


def feature_stats(sessions, stride: int = 4):
    acc, acc2, cnt = np.zeros(FEAT_DIM), np.zeros(FEAT_DIM), 0
    for s in sessions:
        f = np.asarray(s.feats[:, : s.n : stride], dtype=np.float64).reshape(-1, FEAT_DIM)
        acc += f.sum(0)
        acc2 += (f ** 2).sum(0)
        cnt += f.shape[0]
    mean = acc / max(cnt, 1)
    std = np.sqrt(np.maximum(acc2 / max(cnt, 1) - mean ** 2, 1e-10))
    return mean.astype(np.float32), np.maximum(std, 1e-3).astype(np.float32)


def motion_stats(sessions):
    m = np.concatenate([s.motion[: s.n].reshape(-1, 32) for s in sessions])
    return m.mean(0).astype(np.float32), np.maximum(m.std(0), 1e-5).astype(np.float32)


class Batcher:
    def __init__(self, sessions, T, k, L, pad, rng, n_variants):
        self.s = [s for s in sessions if s.n >= T + 1]
        if not self.s:
            raise SystemExit(f"[train] no session has >= {T + 1} steps; lower --crop")
        w = np.array([s.n for s in self.s], dtype=np.float64)
        self.w = w / w.sum()
        self.T, self.k, self.L, self.pad, self.rng, self.V = T, k, L, pad, rng, n_variants
        # width of the teacher's input embedding (its d_model: 768 for motion_student_38M)
        self.he_dim = next((int(s.he.shape[-1]) for s in self.s if s.he is not None), 1)

    def sample(self, B):
        T, k, L = self.T, self.k, self.L
        X = np.empty((B, T + k, FEAT_DIM), np.float32)
        Y = np.empty((B, T, 2, 32), np.float32)
        P = np.empty((B, T, 64), np.float32)
        PV = np.empty((B, T), bool)
        M = np.empty((B, T), bool)
        HE = np.zeros((B, T, self.he_dim), np.float32)
        HM = np.zeros((B, T), bool)
        for b in range(B):
            s = self.s[int(self.rng.choice(len(self.s), p=self.w))]
            v = int(self.rng.integers(self.V))
            i0 = int(self.rng.integers(0, s.n - T + 1))
            lo = i0 - k
            x = np.asarray(s.feats[v, max(lo, 0): i0 + T], dtype=np.float32)
            if lo < 0:
                x = np.concatenate([np.repeat(self.pad[None], -lo, 0), x])
            X[b] = x
            j = np.arange(i0, i0 + T) - L
            M[b] = j >= 0
            jc = np.clip(j, 0, s.n - 1)
            Y[b] = s.motion[jc]
            p = j - 1
            PV[b] = p >= 0
            P[b] = s.motion[np.clip(p, 0, s.n - 1)].reshape(T, 64)
            if s.he is not None:
                HE[b] = s.he[jc]
                HM[b] = M[b]
        return X, Y, P, PV, M, HE, HM


class Prefetcher:
    """Draws batches on a background thread so the GPU never waits for numpy."""

    def __init__(self, batcher: Batcher, B: int, depth: int = 4):
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.batcher, self.B = batcher, B
        self.stop = False
        self.err = None
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        try:
            while not self.stop:
                self.q.put(self.batcher.sample(self.B))
        except Exception as e:      # surfaced by next()
            self.err = e
            self.q.put(None)

    def next(self):
        item = self.q.get()
        if item is None:
            raise RuntimeError(f"batch sampler failed: {self.err!r}")
        return item


def to_inputs(X, k, T, device):
    x = torch.from_numpy(X).to(device, non_blocking=True)
    if k == 0:
        return x
    return torch.cat([x[:, j:j + T] for j in range(k + 1)], dim=-1)


# ---------------------------------------------------------------- model

def build_model(args, feat_mean, feat_std, sessions, device):
    k, L = args.context, args.lookahead
    pack = None
    if args.init:
        pack = torch.load(args.init, map_location="cpu", weights_only=False)
        tcfg = StudentConfig(**pack["cfg"])
        cfg = dataclasses.replace(tcfg, helium_dim=FEAT_DIM * (k + 1), lookahead=L, dropout=args.dropout)
    else:
        cfg = StudentConfig(helium_dim=FEAT_DIM * (k + 1), lookahead=L, dropout=args.dropout)
    model = CausalMotionStudent(cfg)
    copied = []
    if pack is not None:
        own = model.state_dict()
        src = {kk: vv for kk, vv in pack["model"].items()
               if not kk.startswith(NEW_PREFIXES) and kk not in ("helium_mean", "helium_std")
               and kk in own and own[kk].shape == vv.shape}
        own.update(src)
        model.load_state_dict(own)
        copied = sorted(src)
        mm, ms = pack["model"]["motion_mean"].float(), pack["model"]["motion_std"].float()
    else:
        mm_np, ms_np = motion_stats(sessions)
        mm, ms = torch.from_numpy(mm_np), torch.from_numpy(ms_np)
    model.set_stats(torch.from_numpy(np.tile(feat_mean, k + 1)), torch.from_numpy(np.tile(feat_std, k + 1)),
                    mm, ms)
    return model.to(device), cfg, copied


def masked_losses(model, x, prev_n, y_n, m, he, hm, he_var):
    out, _a, _r, _g = model(x, prev_n)
    B, T = m.shape
    mf = m.float()[..., None, None]
    n_el = mf.sum().clamp_min(1.0) * 64
    err = out.float() - y_n
    mse = (err.pow(2) * mf).sum() / n_el
    l1 = (err.abs() * mf).sum() / n_el
    so, sy = out.float().reshape(B, 2 * T, 32), y_n.reshape(B, 2 * T, 32)
    sm = mf.expand(B, T, 2, 1).reshape(B, 2 * T, 1)
    vm = sm[:, 1:] * sm[:, :-1]
    vel = (((so[:, 1:] - so[:, :-1]) - (sy[:, 1:] - sy[:, :-1])).pow(2) * vm).sum() / (vm.sum().clamp_min(1.0) * 32)
    aux = torch.zeros((), device=out.device)
    if hm is not None and bool(hm.any()):
        h = (x - model.helium_mean) / model.helium_std
        ea = model.helium_proj(model.helium_ln(h)).float()
        aux = ((ea - he).pow(2).mean(-1) * hm.float()).sum() / hm.float().sum() / he_var
    return out, {"mse": mse, "l1": l1, "vel": vel, "aux": aux}


class TrainLoss(torch.nn.Module):
    """Both passes (teacher forced + scheduled sampling) in ONE forward, so DDP sees one graph."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, noisy, prev_n, pv, y_n, m, he, hm, he_var: float, aux_w: float, ss_w: float,
                w_l1: float, w_vel: float):
        out, L1 = masked_losses(self.model, x, noisy, y_n, m, he, hm, he_var)
        loss = L1["mse"] + w_l1 * L1["l1"] + w_vel * L1["vel"] + aux_w * L1["aux"]
        if ss_w > 0:
            own = out.detach().float().reshape(out.shape[0], out.shape[1], 64)
            prev2 = prev_n.clone()
            prev2[:, 1:] = own[:, :-1]
            prev2 = prev2 * pv[..., None]
            _o2, L2 = masked_losses(self.model, x, prev2, y_n, m, he, None, he_var)
            loss = loss + ss_w * (L2["mse"] + w_l1 * L2["l1"] + w_vel * L2["vel"])
            L1["ss_mse"] = L2["mse"]
        return loss, L1


def batch_tensors(batch, model, args, device):
    X, Y, P, PV, M, HE, HM = batch
    x = to_inputs(X, args.context, args.crop, device)
    y_n = (torch.from_numpy(Y).to(device) - model.motion_mean) / model.motion_std
    prev_n = (torch.from_numpy(P).to(device) - model.motion_mean.repeat(2)) / model.motion_std.repeat(2)
    pv = torch.from_numpy(PV).to(device)
    prev_n = prev_n * pv[..., None]
    m = torch.from_numpy(M).to(device)
    he = torch.from_numpy(HE).to(device)
    hm = torch.from_numpy(HM).to(device)
    return x, y_n, prev_n, pv, m, he, hm


# ---------------------------------------------------------------- evaluation

SCORE_KIND = "free_nmse_clean_aug_mean_v2"    # how best.pt is chosen (stored in checkpoints)

def _lag_frames(p: np.ndarray, y: np.ndarray, max_lag: int = 8) -> int:
    """Lag (25 fps frames) maximising correlation of motion speed; >0: prediction is late."""
    vp = np.linalg.norm(np.diff(p, axis=0), axis=-1)
    vy = np.linalg.norm(np.diff(y, axis=0), axis=-1)
    vp, vy = vp - vp.mean(), vy - vy.mean()
    best, arg = -2.0, 0
    for lag in range(-max_lag, max_lag + 1):
        a = vp[lag:] if lag >= 0 else vp[:lag]
        b = vy[: len(vy) - lag] if lag >= 0 else vy[-lag:]
        if len(a) < 10:
            continue
        c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        if c > best:
            best, arg = c, lag
    return arg


def _metrics(pred: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:
    """pred/y normalized [n,2,32]; mask [n] bool."""
    p, t = pred[mask].reshape(-1, 32), y[mask].reshape(-1, 32)
    if p.shape[0] < 4:
        return {}
    tc, pc = t - t.mean(0), p - p.mean(0)
    var_t = (tc ** 2).sum(0)
    var_p = (pc ** 2).sum(0)
    cov = (tc * pc).sum(0)
    return {"nmse": float(((p - t) ** 2).sum() / max(var_t.sum(), 1e-9)),
            "corr": float(cov.sum() / math.sqrt(max(var_t.sum() * var_p.sum(), 1e-18))),
            "amp": float(math.sqrt(var_p.sum() / max(var_t.sum(), 1e-9)))}


@torch.no_grad()
def _free_run(model, xs, device, chunk=32):
    """Free-running (runtime-like) motion for several sessions at once.

    xs: list of [n_i, F] inputs. Sessions are run as one batch (padded at the END, which cannot
    change earlier outputs of the causal model), so every validation session can be scored
    without one step() loop per session. Returns a list of [n_i, 2, 32] arrays."""
    outs = []
    for c0 in range(0, len(xs), chunk):
        group = xs[c0:c0 + chunk]
        nmax = max(x.shape[0] for x in group)
        X = torch.zeros(len(group), nmax, group[0].shape[1], device=device)
        for b, x in enumerate(group):
            X[b, :x.shape[0]] = x
        st = model.init_state(len(group), device, torch.float32)
        fr = torch.stack([model.step(X[:, t], st) for t in range(nmax)], 1).float().cpu().numpy()
        outs += [fr[b, :x.shape[0]] for b, x in enumerate(group)]
    return outs


@torch.no_grad()
def evaluate(model, sessions, k, L, pad, device, max_steps=2000, free_sessions=None, variant=0,
             teacher_forced=True):
    """tf_*: teacher-forced (previous TRUE motion fed back); free_*: free-running, exactly as at
    runtime, on every validation session (free_sessions=None) unless limited."""
    was_training = model.training
    model.eval()
    tf_all, fr_all, lags = [], [], []
    free_x, free_lab = [], []
    for si, s in enumerate(sessions):
        n = min(s.n, max_steps)
        if n <= L + 8:
            continue
        f = np.asarray(s.feats[min(variant, s.feats.shape[0] - 1), :n], dtype=np.float32)
        x = torch.from_numpy(stack_context(f, k, pad)).to(device)[None]
        j = np.arange(n) - L
        valid = j >= 0
        y = (torch.from_numpy(s.motion[np.clip(j, 0, s.n - 1)]).to(device) - model.motion_mean) / model.motion_std
        yy = y.cpu().numpy()
        speech = s.speech[np.clip(j, 0, s.n - 1)] & valid
        if teacher_forced:
            prev = torch.from_numpy(s.motion[np.clip(j - 1, 0, s.n - 1)].reshape(n, 64)).to(device)
            prev_n = (prev - model.motion_mean.repeat(2)) / model.motion_std.repeat(2)
            prev_n[torch.from_numpy(j - 1 < 0).to(device)] = 0.0
            out = model(x, prev_n[None])[0][0]
            tf_all.append((out.float().cpu().numpy(), yy, valid, speech))
        if free_sessions is None or len(free_x) < free_sessions:
            free_x.append(x[0])
            free_lab.append((yy, valid, speech))
    for fr, (yy, valid, speech) in zip(_free_run(model, free_x, device), free_lab):
        fr_all.append((fr, yy, valid, speech))
        lags.append(_lag_frames(fr[valid].reshape(-1, 32), yy[valid].reshape(-1, 32)))

    def pool(items, use_speech=False):
        if not items:
            return {}
        P = np.concatenate([a for a, *_ in items])
        Y = np.concatenate([b for _, b, *_ in items])
        Mk = np.concatenate([(sp if use_speech else v) for _, _, v, sp in items])
        return _metrics(P, Y, Mk)

    tf, fr = pool(tf_all), pool(fr_all)
    frs = pool(fr_all, use_speech=True)
    ev = {"tf_nmse": tf.get("nmse", float("nan")), "tf_corr": tf.get("corr", float("nan")),
          "free_nmse": fr.get("nmse", float("nan")), "free_corr": fr.get("corr", float("nan")),
          "free_amp": fr.get("amp", float("nan")),
          "free_speech_nmse": frs.get("nmse", float("nan")),
          "free_speech_amp": frs.get("amp", float("nan")),
          "lag_frames_median": float(np.median(lags)) if lags else float("nan"),
          "sessions": max(len(tf_all), len(fr_all))}
    amp = ev["free_speech_amp"] if math.isfinite(ev["free_speech_amp"]) else ev["free_amp"]
    ev["suggested_gain"] = float(np.clip(1.0 / amp, 1.0, 1.5)) if math.isfinite(amp) and amp > 0 else 1.0
    model.train(was_training)
    return ev


@torch.no_grad()
def val_loss(model, batches, args, device, he_var):
    """Same loss as training (teacher forced, no noise) on fixed held-out crops."""
    was_training = model.training
    model.eval()
    tot = {"loss": 0.0, "mse": 0.0, "l1": 0.0, "vel": 0.0}
    for b in batches:
        x, y_n, prev_n, pv, m, he, hm = batch_tensors(b, model, args, device)
        _o, L = masked_losses(model, x, prev_n, y_n, m, he, None, he_var)
        tot["loss"] += float(L["mse"] + args.w_l1 * L["l1"] + args.w_vel * L["vel"])
        for k_ in ("mse", "l1", "vel"):
            tot[k_] += float(L[k_])
    model.train(was_training)
    return {f"val_{k_}": v / max(len(batches), 1) for k_, v in tot.items()}


# ---------------------------------------------------------------- checkpoints

def deploy_pack(model, cfg, step, ev, args, pad, feat_spec):
    return {"cfg": dataclasses.asdict(cfg), "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "step": step, "eval": ev,
            "audio_features": {"kind": "mimi_latent512+logE8", "feat_dim": FEAT_DIM, "mimi_dim": MIMI_DIM,
                               "sub_frames": N_SUB, "energy_floor_db": ENERGY_FLOOR_DB,
                               "context": args.context, "lookahead": args.lookahead,
                               "pad": [float(v) for v in pad], "variants": feat_spec.get("variants"),
                               "mimi_sha256": feat_spec.get("mimi_sha256")},
            "suggested_gain": ev.get("suggested_gain", 1.0), "init": args.init, "data": str(args.data)}


def atomic_torch_save(obj, path: Path):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def find_resume(args, out_dir: Path):
    if args.resume == "never":
        return None
    if args.resume not in ("auto", ""):
        return Path(args.resume)
    p = out_dir / "checkpoints" / "latest.pt"
    return p if p.exists() else None


# ---------------------------------------------------------------- main

def eval_only(args, D: Dist, data: Path, feat_spec):
    pack = torch.load(args.eval_only, map_location="cpu", weights_only=False)
    cfg = StudentConfig(**pack["cfg"])
    model = CausalMotionStudent(cfg)
    model.load_state_dict(pack["model"])
    model = model.to(D.device).float()
    af = pack["audio_features"]
    _tr, val_names = split(list_sessions(data), args.val_pct)
    val = load_sessions(data, val_names, None, 1, print)
    pad = np.asarray(af["pad"], np.float32)
    for vi, vname in enumerate(feat_spec.get("variants") or ["clean"]):
        ev = evaluate(model, val, af["context"], af["lookahead"], pad, D.device, variant=vi)
        print(f"[eval] variant={vname}: " + json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                                       for k, v in ev.items()}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="runs/adapter")
    ap.add_argument("--init", default="", help="shipped Helium student to warm-start from ('' = scratch)")
    ap.add_argument("--context", type=int, default=2, help="past feature steps stacked into the input")
    ap.add_argument("--lookahead", type=int, default=2, help="L: future audio steps before a motion is emitted")
    ap.add_argument("--steps", type=int, default=30000, help="training length in base steps (x --batch samples)")
    ap.add_argument("--batch", type=int, default=32, help="crops per GPU per optimizer step")
    ap.add_argument("--crop", type=int, default=192)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr_scale", default="sqrt", choices=["sqrt", "linear", "none"],
                    help="learning-rate scaling with the number of GPUs")
    ap.add_argument("--pretrained_lr_mult", type=float, default=0.3)
    ap.add_argument("--freeze_steps", type=int, default=1500,
                    help="warm start: train only the new input layers for this many base steps")
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--ctx_noise", type=float, default=0.1, help="std of noise on teacher-forced prev motion")
    ap.add_argument("--ss_start", type=int, default=3000, help="scheduled sampling starts here (base steps)")
    ap.add_argument("--ss_weight", type=float, default=0.5)
    ap.add_argument("--w_l1", type=float, default=0.5)
    ap.add_argument("--w_vel", type=float, default=2.0)
    ap.add_argument("--w_aux", type=float, default=1.0, help="Helium-embedding distillation (decays to 10%%)")
    ap.add_argument("--val_pct", type=float, default=5.0, help="held-out sessions, %% (stable hash split)")
    ap.add_argument("--val_batches", type=int, default=16)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--ckpt_every", type=int, default=1000)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--keep", type=int, default=3, help="step_*.pt checkpoints to keep")
    ap.add_argument("--resume", default="auto", help="auto | never | path to a checkpoints/*.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_only", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    D = Dist(args.device)
    data = Path(args.data)
    feat_spec = json.loads((data / "features.json").read_text()) if (data / "features.json").exists() else {}
    if args.eval_only:
        if D.main:
            eval_only(args, D, data, feat_spec)
        D.close()
        return
    out_dir = Path(args.out)
    if D.main:
        (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    D.barrier()
    log = Log(out_dir / "train.log" if D.main else None) if D.main else (lambda *a: None)
    metrics_fh = open(out_dir / "metrics.jsonl", "a", buffering=1) if D.main else None

    def metric(rec):
        if metrics_fh:
            metrics_fh.write(json.dumps(rec) + "\n")

    device = D.device
    n_var = len(feat_spec.get("variants") or [1])
    aug_names = [i for i, v in enumerate(feat_spec.get("variants") or []) if str(v).startswith("aug")]
    aug_variant = aug_names[0] if aug_names else None
    names = list_sessions(data)
    train_names, val_names = split(names, args.val_pct)
    resume_path = find_resume(args, out_dir)
    ck = torch.load(resume_path, map_location="cpu", weights_only=False) if resume_path else None
    if ck is not None and ck.get("init") != args.init:
        log(f"WARNING resuming a run started with --init {ck.get('init')!r} (now {args.init!r})")
    he_cache = build_he_cache(data, names, args.init, D, log)
    train_s = load_sessions(data, train_names, he_cache, n_var, log if D.main else None)
    val_s = load_sessions(data, val_names, he_cache, n_var, None)
    if not train_s:
        raise SystemExit(f"[train] no usable training sessions in {data} (features extracted?)")
    if not val_s:
        val_s = train_s[-1:]

    if ck is not None:
        pad = np.asarray(ck["pad"], np.float32)
        feat_mean, feat_std = pad, np.ones_like(pad)          # replaced by the checkpoint's buffers
    else:
        feat_mean, feat_std = feature_stats(train_s)
        pad = feat_mean
    model, cfg, copied = build_model(args, feat_mean, feat_std, train_s, device)
    if ck is not None:
        model.load_state_dict(ck["model"])

    he_var = 1.0
    has_he = sum(s.he is not None for s in train_s)
    if ck is not None:
        he_var = float(ck.get("he_var", 1.0))
    elif has_he:
        he_cat = np.concatenate([np.asarray(s.he[::8], dtype=np.float32) for s in train_s if s.he is not None])
        he_var = float(he_cat.var()) or 1.0
    w_aux = args.w_aux if has_he and args.init else 0.0

    world = D.world
    lr_mult_world = {"sqrt": math.sqrt(world), "linear": float(world), "none": 1.0}[args.lr_scale]
    new_p = [p for n, p in model.named_parameters() if n.startswith(NEW_PREFIXES)]
    old_p = [p for n, p in model.named_parameters() if not n.startswith(NEW_PREFIXES)]
    old_mult = args.pretrained_lr_mult if args.init else 1.0
    opt = torch.optim.AdamW([{"params": new_p, "lr_mult": 1.0, "pretrained": False},
                             {"params": old_p, "lr_mult": old_mult, "pretrained": True}],
                            lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.99))
    samples, opt_step, best, elapsed_prev, best_ev = 0, 0, float("inf"), 0.0, {}
    if ck is not None:
        opt.load_state_dict(ck["opt"])
        samples, opt_step = int(ck["samples"]), int(ck["opt_step"])
        best, elapsed_prev, best_ev = float(ck["best"]), float(ck.get("elapsed", 0.0)), ck.get("best_ev", {})
        if ck.get("score_kind") != SCORE_KIND:      # best was scored differently: let the next eval set it
            best, best_ev = float("inf"), {}

    # find_unused_parameters only if some parameter really gets no gradient
    probe_unused = False
    wrapped = TrainLoss(model)
    if world > 1:
        bt = Batcher(train_s, min(args.crop, 32), args.context, args.lookahead, pad,
                     np.random.default_rng(0), n_var).sample(2)
        a0 = argparse.Namespace(**{**vars(args), "crop": min(args.crop, 32)})
        x, y_n, prev_n, pv, m, he, hm = batch_tensors(bt, model, a0, device)
        loss, _ = wrapped(x, prev_n, prev_n, pv, y_n, m, he, hm, he_var, 1.0, 1.0, args.w_l1, args.w_vel)
        loss.backward()
        probe_unused = any(p.grad is None for p in model.parameters() if p.requires_grad)
        model.zero_grad(set_to_none=True)
        probe_unused = D.broadcast_flag(probe_unused)
        wrapped = torch.nn.parallel.DistributedDataParallel(
            wrapped, device_ids=[D.local] if device.type == "cuda" else None,
            find_unused_parameters=probe_unused)

    rng = np.random.default_rng([args.seed, D.rank, samples])
    batcher = Batcher(train_s, args.crop, args.context, args.lookahead, pad, rng, n_var)
    pre = Prefetcher(batcher, args.batch)
    val_batches = []
    if D.main:
        vb = Batcher(val_s, min(args.crop, min(s.n for s in val_s) - 1), args.context, args.lookahead, pad,
                     np.random.default_rng(12345), n_var) if min(s.n for s in val_s) > 8 else None
        if vb is not None:
            a_val = argparse.Namespace(**{**vars(args), "crop": vb.T})
            val_batches = [vb.sample(min(args.batch, 16)) for _ in range(args.val_batches)]
        else:
            a_val = args

    if D.main:
        hours = sum(s.n for s in train_s) * 0.08 / 3600
        speech_h = sum(float(s.speech.sum()) for s in train_s) * 0.08 / 3600
        log(f"data {data}: {len(names)} sessions -> {len(train_s)} train / {len(val_s)} val, "
            f"{hours:.2f} h ({speech_h:.2f} h assistant speech), {n_var} feature variants, "
            f"helium targets for {has_he} train sessions")
        log(f"model params={model.num_params():,} helium_dim={cfg.helium_dim} context={args.context} "
            f"lookahead={args.lookahead} ({args.lookahead * 80} ms) warm-start tensors={len(copied)}")
        log(f"world={world} ({device.type}) batch/GPU={args.batch} global batch={args.batch * world} "
            f"lr={args.lr * lr_mult_world:.2e} ({args.lr_scale} x{lr_mult_world:.2f}) "
            f"target {args.steps} base steps = {args.steps * args.batch:,} crops = "
            f"{math.ceil(args.steps / world)} optimizer steps; unused-param mode={probe_unused}")
        if ck is not None:
            log(f"RESUMED from {resume_path}: base step {samples / args.batch:.0f}, optimizer step "
                f"{opt_step}, best free_nmse {best:.4f}")
        if feat_spec.get("mimi_sha256"):
            log(f"features: variants {feat_spec.get('variants')}, Mimi sha256 {feat_spec['mimi_sha256'][:12]}")

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    gpus = visible_gpus() if D.main else []
    t0 = time.time()
    run, n_run = {}, 0
    window = [(t0, samples)]
    total = args.steps * args.batch
    model.train()

    def crossed(prev_u, u, every):
        return every > 0 and int(prev_u // every) != int(u // every)

    def save_state(tag_step):
        state = {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                 "opt": opt.state_dict(), "samples": samples, "opt_step": opt_step, "best": best,
                 "best_ev": best_ev, "score_kind": SCORE_KIND, "pad": [float(v) for v in pad], "he_var": he_var,
                 "elapsed": elapsed_prev + time.time() - t0, "world": world, "init": args.init,
                 "args": vars(args), "cfg": dataclasses.asdict(cfg)}
        ckd = out_dir / "checkpoints"
        atomic_torch_save(state, ckd / "latest.pt")
        shutil.copyfile(ckd / "latest.pt", ckd / f"step_{tag_step:07d}.pt")
        old = sorted(ckd.glob("step_*.pt"))[:-args.keep] if args.keep > 0 else []
        for p in old:
            p.unlink(missing_ok=True)
        log(f"checkpoint base step {tag_step} -> {ckd / 'latest.pt'} (kept {min(len(list(ckd.glob('step_*.pt'))), args.keep)})")

    while samples < total:
        u_prev = samples / args.batch
        u = (samples + args.batch * world) / args.batch               # base step after this update
        warm = u / args.warmup if u < args.warmup else \
            0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (u - args.warmup) / max(1, args.steps - args.warmup))))
        frozen = bool(args.init) and u <= args.freeze_steps
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_mult_world * warm * (0.0 if (frozen and g["pretrained"]) else g["lr_mult"])

        x, y_n, prev_n, pv, m, he, hm = batch_tensors(pre.next(), model, args, device)
        noisy = prev_n + args.ctx_noise * torch.randn_like(prev_n) * pv[..., None]
        aux_w = w_aux * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, u / args.steps))))
        ss_w = args.ss_weight * min(1.0, (u - args.ss_start) / max(1, args.ss_start)) \
            if (u >= args.ss_start and args.ss_weight > 0) else 0.0
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss, parts = wrapped(x, noisy, prev_n, pv, y_n, m, he, hm if w_aux > 0 else None, he_var,
                                  aux_w, ss_w, args.w_l1, args.w_vel)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            log(f"WARNING non-finite gradient at base step {u:.0f} - update skipped")
            opt.zero_grad(set_to_none=True)
        else:
            opt.step()
        opt_step += 1
        samples += args.batch * world

        for k_, v_ in parts.items():
            run[k_] = run.get(k_, 0.0) + float(v_.detach())
        run["loss"] = run.get("loss", 0.0) + float(loss.detach())
        n_run += 1

        if crossed(u_prev, u, args.log_every) or samples >= total:
            keys = sorted(run)
            vals = D.all_mean([run[k_] / n_run for k_ in keys])
            avg = dict(zip(keys, vals))
            run, n_run = {}, 0
            if D.main:
                now = time.time()
                window.append((now, samples))
                window[:] = [w for w in window if now - w[0] <= 600] or window[-1:]
                rate = (samples - window[0][1]) / max(now - window[0][0], 1e-6)
                eta = (total - samples) / rate if rate > 0 else float("inf")
                mem = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
                lr0 = opt.param_groups[0]["lr"]
                log(f"step {u:.0f}/{args.steps} ({100 * samples / total:.1f}%) opt {opt_step} | "
                    + " ".join(f"{k_}={v_:.4f}" for k_, v_ in avg.items())
                    + f" | gnorm={float(gn):.2f} lr={lr0:.2e}{' (pretrained frozen)' if frozen else ''}"
                    f" | {rate:.0f} crops/s, elapsed {fmt_s(elapsed_prev + now - t0)}, ETA {fmt_s(eta)}"
                    f" | torch mem {mem:.2f} GiB | {gpu_line(gpus) if gpus else 'cpu'}")
                metric({"type": "train", "time": now, "base_step": u, "opt_step": opt_step, "samples": samples,
                        **avg, "gnorm": float(gn), "lr": lr0, "frozen": frozen, "crops_per_s": rate,
                        "eta_s": eta if math.isfinite(eta) else None, "torch_mem_gib": mem, "world": world})

        do_eval = crossed(u_prev, u, args.eval_every) or samples >= total
        if do_eval:
            if D.main:
                ev = evaluate(model, val_s, args.context, args.lookahead, pad, device)
                if aug_variant is not None:
                    # robustness: the same sessions with a pitch/EQ-changed voice (the runtime voice
                    # is Qwen3-TTS, not the teacher's), free-running only
                    ea = evaluate(model, val_s, args.context, args.lookahead, pad, device,
                                  variant=aug_variant, teacher_forced=False)
                    ev.update({"aug_free_nmse": ea["free_nmse"], "aug_free_corr": ea["free_corr"],
                               "aug_free_amp": ea["free_amp"], "aug_lag_frames_median": ea["lag_frames_median"]})
                ev.update(val_loss(model, val_batches, a_val, device, he_var) if val_batches else {})
                log("eval base step %d %s" % (u, json.dumps({k_: round(v_, 4) if isinstance(v_, float) else v_
                                                             for k_, v_ in ev.items()})))
                metric({"type": "eval", "time": time.time(), "base_step": u, "opt_step": opt_step, **ev})
                pack = deploy_pack(model, cfg, int(u), ev, args, pad, feat_spec)
                atomic_torch_save(pack, out_dir / "last.pt")
                score = ev["free_nmse"] if math.isfinite(ev["free_nmse"]) else ev["tf_nmse"]
                if math.isfinite(ev.get("aug_free_nmse", float("nan"))):
                    score = 0.5 * (score + ev["aug_free_nmse"])      # clean and changed-voice alike
                ev["select_score"] = score
                if score < best:
                    best, best_ev = score, ev
                    atomic_torch_save(pack, out_dir / "best.pt")
                    log(f"new best score={score:.4f} (free_nmse clean {ev['free_nmse']:.4f}"
                        + (f", changed voice {ev['aug_free_nmse']:.4f}" if "aug_free_nmse" in ev else "")
                        + f") -> {out_dir / 'best.pt'}")
            D.barrier()
        if crossed(u_prev, u, args.ckpt_every) or samples >= total:
            if D.main:
                save_state(int(round(u)))
            D.barrier()

    pre.stop = True
    if D.main:
        final = out_dir / "final.pt"
        src = out_dir / "best.pt" if (out_dir / "best.pt").exists() else out_dir / "last.pt"
        shutil.copyfile(src, final)
        info = torch.load(final, map_location="cpu", weights_only=False)
        summary = {"adapter": str(final.resolve()), "from": src.name, "base_step": info["step"],
                   "eval": info["eval"], "suggested_gain": info["suggested_gain"],
                   "audio_features": {k: v for k, v in info["audio_features"].items() if k != "pad"},
                   "train_sessions": len(train_s), "val_sessions": len(val_s),
                   "train_time_s": elapsed_prev + time.time() - t0, "world": world,
                   "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        atomic_write_text(out_dir / "adapter_info.json", json.dumps(summary, indent=1))
        log(f"done: best score={best:.4f} (free_nmse {best_ev.get('free_nmse', float('nan')):.4f}); final adapter -> {final} (gain {info['suggested_gain']:.2f}); "
            f"total training time {fmt_s(summary['train_time_s'])}")
    D.barrier()
    D.close()


if __name__ == "__main__":
    main()
