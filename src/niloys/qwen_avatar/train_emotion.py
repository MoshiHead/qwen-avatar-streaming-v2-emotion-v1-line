"""Train the emotion LoRA adapter of the Qwen audio -> motion adapter (QWEN_EMOTION_V1).

The PersonaPlex recipe (train_emotion_lora.ipynb, EMOTION_V5), mapped onto the causal student
(see emotion.py for the architecture mapping):

  * base adapter FROZEN; LoRA (r32, a64) on attention / MLP / fusion / heads + emotion conditioner
    (input + per-block embedding, zero init) are the only trainable weights
  * CFG null dropout (one draw per sample, p=0.2). The null row is trained to reproduce the FROZEN
    ORIGINAL adapter on the same input (preservation), so emotion "none" == today's avatar and
    guidance null + s*(emo - null) only amplifies the emotion-specific motion
  * per-frame mse / l1 / velocity loss on the emotion clips, retargeted into the avatar's space
  * clip-level expression loss (error of the clip-mean motion = the held brow/eye/mouth-corner
    offset), weight 1.0
  * audio-swap decorrelation (p=0.3): the audio of a DIFFERENT-emotion clip, the label of this one;
    per-frame losses masked, only the clip-level expression loss (weight 2.0) -> the emotion must
    come from the label, not from the voice (Qwen's TTS voice is not acted)
  * --target residual (default, QWEN_EMOTION_V2+V3): the dataset voice never enters the target. The
    fast (lip-sync) part of the target is the FROZEN base adapter's own output on the same audio;
    the emotion label only adds the slow (~1 s) expression displacement, measured against the
    neutral clips' mean residual (voice bias removed). Audio-swap rows train the data-driven
    offset of the label on the swapped audio's lip-sync.
  * neutral-context augmentation (p=0.5): an emotional sample starts from a neutral motion context
    (the runtime start state), so the model has to CREATE the expression from the label instead
    of continuing the expression already present in the teacher-forced context
  * OPEN LOOP (QWEN_EMOTION_V3): at runtime only the frozen base adapter's own (null) trajectory is
    fed back, so the emotion row is a function of (audio, base trajectory) and an emotion error can
    never accumulate through the residual head. Training uses that same free-run base trajectory as
    the motion context (EmotionLoss.base_context) -- train == runtime by construction. (The classic
    scheduled-sampling pass remains for --target full only.)
  * 1/sqrt(freq) class re-weighting, WarmupEMA 0.999, AdamW (LoRA 1e-4, emotion 2e-4, wd 1e-4),
    warmup + cosine, grad clip 1.0, bf16 autocast
  * evaluation: held-out loss, free-running error, the expression probe on neutral held-out audio,
    and the TEST-VOICE evaluation (--test_wav, the streaming pipeline's voice): raw-motion
    stability (renderer-safe limit = the original adapter's raw max + 2x the largest expression
    offset), lip-sync preservation and the expression probe at guidance 1.0/default/2.0
  * best checkpoint by --select_by (default stable_score: the test-voice expression probe, gated
    by raw-motion stability and lip-sync); a pack is saved at EVERY evaluation (packs/stepNNNNNN.pt);
    early stopping after --early_stop evaluations without improvement

Single GPU or DDP (torchrun), resumable (OUT/checkpoints/latest.pt).

Outputs (OUT):
    emotion_adapter.pt   the pack to deploy (best by --select_by) -> AVATAR_EMOTION_PACK at runtime
    best.pt / last.pt    packs (same format);  packs/stepNNNNNN.pt  a pack per evaluation
    checkpoints/latest.pt  training state;  train.log, metrics.jsonl, emotion_info.json, grids/*.mp4

    python -m qwen_avatar.train_emotion --data /workspace/qwen_emotion_data --base weights/adapter/final.pt \
        --out runs/emotion_v1
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_NILOYS = str(Path(__file__).resolve().parent.parent)
if _NILOYS not in sys.path:
    sys.path.insert(0, _NILOYS)

from qwen_avatar.dataset import atomic_write_text                                 # noqa: E402
from qwen_avatar.emotion import (EMOTION_NAMES, LoRALinear, NULL_IDX, NUM_EMOTIONS,  # noqa: E402
                                 apply_emotion_lora, base_model_from_pack, build_from_base,
                                 emotion_state_dict, file_sha256, load_base_pack, load_emotion_pack,
                                 make_pack)
from qwen_avatar.emotion_data import load_index                                   # noqa: E402
from qwen_avatar.features import FEAT_DIM                                          # noqa: E402
from qwen_avatar.monitor import Log, fmt_s, gpu_line                              # noqa: E402
from qwen_avatar.train import Dist, Prefetcher, _metrics, atomic_torch_save, to_inputs  # noqa: E402


# ---------------------------------------------------------------- data

class Clip:
    __slots__ = ("name", "feats", "motion", "speech", "emotion", "speaker", "n")


def load_clips(data: Path, entries, n_variants: int, log=None) -> list[Clip]:
    out, bad = [], []
    for e in entries:
        c = Clip()
        c.name = e["name"]
        fp = data / f"{c.name}.feats.npy"
        if not fp.exists():
            bad.append(c.name)
            continue
        c.feats = np.load(fp, mmap_mode="r")
        if c.feats.shape[0] < n_variants:
            bad.append(c.name)
            continue
        c.motion = np.load(data / f"{c.name}.motion.npy").astype(np.float32)
        c.n = int(min(c.feats.shape[1], c.motion.shape[0]))
        sp = data / f"{c.name}.speech.npy"
        c.speech = np.load(sp)[: c.n] if sp.exists() else np.ones(c.n, bool)
        c.emotion = int(e["emotion"])
        c.speaker = e.get("speaker")
        out.append(c)
    if bad and log:
        log(f"skipped {len(bad)} clips without features (re-run emotion_data): {bad[:3]}")
    return out


class EmotionBatcher:
    """Variable-length clips -> fixed crops (padded + masked). Class-balanced sampling."""

    def __init__(self, clips, T, k, L, pad, rng, n_variants, balance_power=0.5, p_start0=0.3):
        self.c = [c for c in clips if c.n > L + 4]
        if not self.c:
            raise SystemExit("[emotion] no usable training clips")
        cnt = np.bincount([c.emotion for c in self.c], minlength=NUM_EMOTIONS).astype(np.float64)
        # each clip ~ len * count_e^-power  -> class mass ~ count_e^(1-power) (0.5 = 1/sqrt(freq))
        w = np.array([max(c.n, 1) * (cnt[c.emotion] ** -balance_power) for c in self.c])
        self.w = w / w.sum()
        self.class_mass = {EMOTION_NAMES[e]: float(self.w[[i for i, c in enumerate(self.c) if c.emotion == e]].sum())
                           for e in range(NUM_EMOTIONS) if cnt[e] > 0}
        self.T, self.k, self.L, self.pad, self.rng, self.V = T, k, L, pad, rng, n_variants
        self.p_start0 = p_start0

    def sample(self, B):
        T, k, L = self.T, self.k, self.L
        X = np.broadcast_to(self.pad, (B, T + k, FEAT_DIM)).astype(np.float32)   # pad everywhere first
        Y = np.zeros((B, T, 2, 32), np.float32)
        P = np.zeros((B, T, 64), np.float32)
        PV = np.zeros((B, T), bool)
        M = np.zeros((B, T), bool)
        E = np.zeros((B,), np.int64)
        for b in range(B):
            c = self.c[int(self.rng.choice(len(self.c), p=self.w))]
            v = int(self.rng.integers(self.V))
            if c.n > T and self.rng.random() >= self.p_start0:
                i0 = int(self.rng.integers(0, c.n - T + 1))
            else:
                i0 = 0
            nv = min(T, c.n - i0)
            lo = i0 - k
            seg = np.asarray(c.feats[v, max(lo, 0): i0 + nv], dtype=np.float32)
            s0 = max(0, -lo)
            X[b, s0:s0 + seg.shape[0]] = seg
            j = np.arange(i0, i0 + T) - L
            M[b] = (j >= 0) & (np.arange(T) < nv)
            jc = np.clip(j, 0, c.n - 1)
            Y[b] = c.motion[jc]
            p = j - 1
            PV[b] = p >= 0
            P[b] = c.motion[np.clip(p, 0, c.n - 1)].reshape(T, 64)
            E[b] = c.emotion
        return X, Y, P, PV, M, E


def batch_tensors(batch, model, args, device):
    X, Y, P, PV, M, E = batch
    x = to_inputs(X, args.context, args.crop, device)
    y_n = (torch.from_numpy(Y).to(device) - model.motion_mean) / model.motion_std
    prev_n = (torch.from_numpy(P).to(device) - model.motion_mean.repeat(2)) / model.motion_std.repeat(2)
    pv = torch.from_numpy(PV).to(device)
    prev_n = prev_n * pv[..., None]
    m = torch.from_numpy(M).to(device)
    e = torch.from_numpy(E).to(device)
    return x, y_n, prev_n, pv, m, e


# ---------------------------------------------------------------- residual (voice-independent) target
#
# --target residual (QWEN_EMOTION_V2, open loop since V3): lip sync comes from the FROZEN base adapter, the emotion
# label only adds the slow expression displacement:
#
#     target(x, e) = base(x) + slow(m_e - base(x)) - bias           (full rows)
#     target(x, e) = base(x) + offset_mean[e]                        (audio-swapped rows)
#     target(x)    = base(x)                                         (null rows, unchanged)
#
# slow() = a ~1 s masked moving average (the held expression: brows, eyes, mouth corners). The
# fast, frame-to-frame part of the dataset motion -- which carries the DATASET voice's articulation
# style -- is replaced by the base adapter's output on the same audio. bias = the mean slow
# residual over NEUTRAL clips (the dataset-voice / recording-style offset the base would not
# produce on the streaming voice), so the emotion rows learn only the emotion displacement.

def slow_component(x, m, win: int):
    """Centred masked moving average of x [B,T,...] over `win` steps (replicate edges)."""
    if win <= 1:
        return x
    B, T = m.shape
    mf = m.float()
    xs = x.reshape(B, T, -1).transpose(1, 2)
    p, q = win // 2, win - 1 - win // 2
    xs = F.pad(xs, (p, q), mode="replicate")
    mp = F.pad(mf[:, None], (p, q), mode="replicate")
    num = F.avg_pool1d(xs * mp, win, stride=1)
    den = F.avg_pool1d(mp, win, stride=1).clamp_min(1e-6)
    return (num / den).transpose(1, 2).reshape(x.shape)


@torch.no_grad()
def compute_voice_bias(base, clips, args, pad, device, win: int, max_clips: int = 24):
    """bias [64] = mean over neutral clips of slow(motion - base(x)), normalized units, computed
    against the base adapter's FREE RUN on whole clips (the runtime null-row trajectory;
    same alignment as the batcher: motion j = t - lookahead)."""
    from qwen_avatar.features import stack_context
    k, L = args.context, args.lookahead
    neut = [c for c in clips if c.emotion == 0][:max_clips]
    if not neut:
        return torch.zeros(64, device=device)
    mm, ms = base.motion_mean, base.motion_std
    pad_t = torch.as_tensor(pad, device=device, dtype=torch.float32)
    tot, cnt = torch.zeros(64, device=device), 0.0
    for c in neut:
        f = torch.from_numpy(np.asarray(c.feats[0, : c.n], dtype=np.float32)).to(device)
        x = stack_context(f, k, pad_t).unsqueeze(0)                              # [1,n,F]
        y = torch.from_numpy(c.motion).to(device)                                # [n,2,32]
        j = torch.arange(c.n, device=device) - L
        y_n = ((y[j.clamp(0, c.n - 1)] - mm) / ms).unsqueeze(0)                  # [1,n,2,32]
        st = base.init_state(1, device, torch.float32)                           # base FREE-RUN =
        b_out = torch.stack([base.step(x[:, t], st) for t in range(c.n)], 1).float()   # runtime null row
        msk = (j >= 0)
        d = slow_component(y_n - b_out, msk[None], win)[0].reshape(c.n, 64)
        tot += d[msk].sum(0)
        cnt += float(msk.sum())
    return tot / max(cnt, 1.0)


# ---------------------------------------------------------------- losses

def per_sample_losses(out, y, m):
    """out/y [B,T,2,32] normalized, m [B,T] -> dict of [B] tensors."""
    B, T = m.shape
    mf = m.float()[..., None, None]
    cnt = mf.sum((1, 2, 3)).clamp_min(1.0)
    err = out - y
    mse = (err.pow(2) * mf).sum((1, 2, 3)) / (cnt * 64)
    l1 = (err.abs() * mf).sum((1, 2, 3)) / (cnt * 64)
    so, sy = out.reshape(B, 2 * T, 32), y.reshape(B, 2 * T, 32)
    sm = mf.expand(B, T, 2, 1).reshape(B, 2 * T, 1)
    vm = sm[:, 1:] * sm[:, :-1]
    vel = (((so[:, 1:] - so[:, :-1]) - (sy[:, 1:] - sy[:, :-1])).pow(2) * vm).sum((1, 2)) / \
        (vm.sum((1, 2)).clamp_min(1.0) * 32)
    # clip-level expression: error of the clip-mean motion (both frames of a step)
    fm = mf.sum((1, 2)).clamp_min(1.0)                                   # [B,1] -> frames per sample
    mo = (out * mf).sum((1, 2)) / fm
    my = (y * mf).sum((1, 2)) / fm
    expr = (mo - my).abs().mean(-1)
    return {"mse": mse, "l1": l1, "vel": vel, "expr": expr}


def wmean(v, w):
    return (v * w).sum() / w.sum().clamp_min(1.0)


class EmotionLoss(nn.Module):
    """Teacher-forced + scheduled-sampling passes in ONE forward (one DDP graph).

    self.residual (None = --target full, the original loss): dict(win, bias[64], off_norm[7,64],
    ctx_noise) on the training device; set by main() before the DDP wrap. The residual path is
    OPEN LOOP (QWEN_EMOTION_V3): the motion context is the frozen base adapter's own free run
    (base_context), i.e. exactly the null-row trajectory the runtime feeds back."""

    def __init__(self, model, base):
        super().__init__()
        self.model = model
        self._base = [base]                    # frozen original adapter (not a registered module)
        self.residual = None

    @torch.no_grad()
    def base_context(self, x, noise: float = 0.0):
        """The motion context of the RUNTIME: free-run the frozen base adapter over the crop (exactly
        the null-row trajectory the service feeds back). Returns (ctx, traj):
          ctx  [B,T,64]  step t sees output t-1 (step 0 sees zeros), + optional noise
          traj [B,T,2,32] the clean free-run output = what 'none' outputs at runtime (the b_out anchor;
          no extra base forward needed: the parallel teacher-forced pass on this context would
          reproduce it, windowed RoPE makes parallel == sequential).
        No dataset motion (= no emotion) ever enters the context, so the model cannot 'continue the
        expression of the context' and training == runtime."""
        base = self._base[0]
        B, T, _ = x.shape
        st = base.init_state(B, x.device, torch.float32)
        traj = torch.stack([base.step(x[:, t], st).reshape(B, 64) for t in range(T)], 1).float()
        ctx = torch.zeros_like(traj)
        ctx[:, 1:] = traj[:, :-1]
        if noise > 0:
            ctx = ctx + noise * torch.randn_like(ctx)
            ctx[:, :1] = 0.0
        return ctx, traj.view(B, T, 2, 32)

    def _forward_residual(self, x, y_n, m, ids, data_w, null_w, swap_w, a: dict):
        """--target residual (open loop):
             ctx    = base free-run context (runtime context), + small noise
             b_out  = the clean base free-run trajectory     (what 'none' outputs)
             target = b_out + slow(y - b_out) - voice_bias     (label rows)
                      b_out + offset_mean[label]               (audio-swapped rows)
                      b_out                                    (null rows)
        """
        r = self.residual
        ctx, b_out = self.base_context(x, float(r.get("ctx_noise", 0.0)))
        out = self.model(x, ctx, ids)[0].float()
        with torch.no_grad():
            delta = slow_component(y_n - b_out, m, r["win"]) - r["bias"].view(1, 1, 2, 32)
            d_swap = r["off_norm"][ids.clamp(0, NULL_IDX)].view(-1, 1, 2, 32)
            delta = torch.where(swap_w.bool()[:, None, None, None], d_swap, delta)
            delta = delta * (data_w + swap_w)[:, None, None, None]         # null rows: target = base
            target = b_out + delta
        mf = m.float()[..., None, None]
        pres = ((out - b_out).pow(2) * mf).sum((1, 2, 3)) / (mf.sum((1, 2, 3)).clamp_min(1.0) * 64)
        Lt = per_sample_losses(out, target, m)
        frame = Lt["mse"] + a["w_l1"] * Lt["l1"] + a["w_vel"] * Lt["vel"]
        wrow = data_w + a["w_swap"] * swap_w + a["w_preserve"] * null_w
        loss = wmean(frame, wrow) + a["w_expr"] * wmean(Lt["expr"], data_w + swap_w)
        Ly = per_sample_losses(out, y_n, m)                                # logged vs the raw data
        return loss, {"frame": wmean(frame, data_w), "mse": wmean(Ly["mse"], data_w),
                      "expr": wmean(Lt["expr"], data_w), "swap_expr": wmean(Lt["expr"], swap_w),
                      "preserve": wmean(pres, null_w)}

    def forward(self, x, noisy, prev_n, pv, y_n, m, ids, data_w, null_w, swap_w, a: dict):
        if self.residual is not None:
            return self._forward_residual(x, y_n, m, ids, data_w, null_w, swap_w, a)
        base = self._base[0]

        def one_pass(prev):
            out = self.model(x, prev, ids)[0].float()
            with torch.no_grad():
                b_out = base(x, prev)[0].float()
            mf = m.float()[..., None, None]
            pres = ((out - b_out).pow(2) * mf).sum((1, 2, 3)) / (mf.sum((1, 2, 3)).clamp_min(1.0) * 64)
            L = per_sample_losses(out, y_n, m)
            frame = L["mse"] + a["w_l1"] * L["l1"] + a["w_vel"] * L["vel"]
            loss = wmean(frame, data_w) + a["w_expr"] * wmean(L["expr"], data_w) \
                + a["w_swap"] * wmean(L["expr"], swap_w) + a["w_preserve"] * wmean(pres, null_w)
            return out, loss, {"frame": wmean(frame, data_w), "mse": wmean(L["mse"], data_w),
                               "expr": wmean(L["expr"], data_w), "swap_expr": wmean(L["expr"], swap_w),
                               "preserve": wmean(pres, null_w)}, b_out

        out, loss, logs, b_out = one_pass(noisy)
        if a["ss_w"] > 0:
            own = out.detach().reshape(out.shape[0], out.shape[1], 64)
            prev2 = prev_n.clone()
            prev2[:, 1:] = own[:, :-1]
            prev2 = prev2 * pv[..., None]
            _o2, loss2, logs2, _b2 = one_pass(prev2)
            loss = loss + a["ss_w"] * loss2
            logs["ss_frame"] = logs2["frame"]
            logs["ss_expr"] = logs2["expr"]
        return loss, logs


# ---------------------------------------------------------------- EMA (PersonaPlex WarmupEMA)

class WarmupEMA:
    def __init__(self, model, decay=0.999):
        self.decay = float(decay)
        self.n = 0
        self.shadow = {k: p.detach().clone().float() for k, p in model.named_parameters() if p.requires_grad}
        self.backup = None

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1.0 + self.n) / (10.0 + self.n))
        for k, p in model.named_parameters():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def apply(self, model):
        self.backup = {}
        for k, p in model.named_parameters():
            if k in self.shadow:
                self.backup[k] = p.detach().clone()
                p.copy_(self.shadow[k].to(p.dtype))

    @torch.no_grad()
    def restore(self, model):
        for k, p in model.named_parameters():
            if self.backup and k in self.backup:
                p.copy_(self.backup[k])
        self.backup = None


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def val_loss(model, base, batches, args, device):
    was = model.training
    model.eval()
    tot = {"val_loss": 0.0, "val_mse": 0.0, "val_expr": 0.0, "val_preserve": 0.0}
    for b in batches:
        x, y_n, prev_n, pv, m, e = batch_tensors(b, model, args, device)
        out = model(x, prev_n, e)[0].float()
        L = per_sample_losses(out, y_n, m)
        frame = L["mse"] + args.w_l1 * L["l1"] + args.w_vel * L["vel"]
        nul = model(x, prev_n, torch.full_like(e, NULL_IDX))[0].float()
        bo = base(x, prev_n)[0].float()
        mf = m.float()[..., None, None]
        pres = float(((nul - bo).pow(2) * mf).sum() / (mf.sum().clamp_min(1.0) * 64))
        tot["val_loss"] += float(frame.mean() + args.w_expr * L["expr"].mean()) + args.w_preserve * pres
        tot["val_mse"] += float(L["mse"].mean())
        tot["val_expr"] += float(L["expr"].mean())
        tot["val_preserve"] += pres
    model.train(was)
    return {k: v / max(len(batches), 1) for k, v in tot.items()}


@torch.no_grad()
def free_run_ids(model, xs, ids, device, cfg=1.0, chunk=16):
    """Runtime-like free-running motion (normalized [n,2,32]) for sessions with given emotion ids."""
    outs = []
    for c0 in range(0, len(xs), chunk):
        group, gid = xs[c0:c0 + chunk], ids[c0:c0 + chunk]
        nmax = max(x.shape[0] for x in group)
        X = torch.zeros(len(group), nmax, group[0].shape[1], device=device)
        for b, x in enumerate(group):
            X[b, :x.shape[0]] = x
        st = model.init_state(len(group), device, torch.float32)
        e = torch.tensor(gid, device=device)
        fr = torch.stack([model.step_ids(X[:, t], st, e, cfg=cfg) for t in range(nmax)], 1).float().cpu()
        outs += [fr[b, :x.shape[0]] for b, x in enumerate(group)]
    return outs


@torch.no_grad()
def evaluate(model, clips, args, pad, device, offsets_peak, max_clips=48, probe_clips=16):
    """free-run error with the true label + the expression probe on neutral held-out audio."""
    from qwen_avatar.features import stack_context
    was = model.training
    model.eval()
    k, L = args.context, args.lookahead
    ev = {}
    sel = clips[:max_clips]
    xs, labs = [], []
    for c in sel:
        f = torch.from_numpy(np.asarray(c.feats[0, : c.n], dtype=np.float32)).to(device)
        xs.append(stack_context(f, k, torch.as_tensor(pad, device=device)))
        j = np.arange(c.n) - L
        y = (torch.from_numpy(c.motion[np.clip(j, 0, c.n - 1)]) - model.motion_mean.cpu()) / model.motion_std.cpu()
        labs.append((y.numpy(), j >= 0))
    if xs:
        fr = free_run_ids(model, xs, [c.emotion for c in sel], device)
        P = np.concatenate([p.numpy()[v] for p, (_y, v) in zip(fr, labs)])
        Y = np.concatenate([y[v] for (y, v) in labs])
        mt = _metrics(P, Y, np.ones(P.shape[0], bool))
        ev.update({"free_nmse": mt.get("nmse", float("nan")), "free_corr": mt.get("corr", float("nan"))})
    # expression probe: the SAME neutral audio under every label vs the original (null)
    probe = [i for i, c in enumerate(sel) if c.emotion == 0][:probe_clips] or list(range(min(probe_clips, len(sel))))
    if probe:
        px = [xs[i] for i in probe]
        std, mean = model.motion_std.cpu(), model.motion_mean.cpu()
        means = {}
        for e in list(range(NUM_EMOTIONS)) + [NULL_IDX]:
            fr = free_run_ids(model, px, [e] * len(px), device, cfg=1.0)
            means[e] = torch.stack([(f[L:].reshape(-1, 32) * std + mean).mean(0) for f in fr])  # [P,32] raw
        table = {}
        coss, strs = [], []
        for e in range(1, NUM_EMOTIONS):
            d = (means[e] - means[NULL_IDX]).mean(0)
            off = torch.as_tensor(offsets_peak[e]).float()
            if float(off.norm()) < 1e-6:
                continue
            cos = float(torch.nn.functional.cosine_similarity(d, off, dim=0))
            st = float(d.norm() / off.norm())
            table[EMOTION_NAMES[e]] = {"cos": round(cos, 3), "strength": round(st, 3)}
            coss.append(cos)
            strs.append(st)
        d0 = (means[0] - means[NULL_IDX]).mean(0)
        ev["probe"] = table
        ev["probe_cos"] = float(np.mean(coss)) if coss else float("nan")
        ev["probe_strength"] = float(np.mean(strs)) if strs else float("nan")
        ev["probe_neutral_shift"] = float(d0.norm())
    model.train(was)
    return ev


@torch.no_grad()
def test_voice_eval(model, args, pad, device, offsets_peak, mimi, gain: float = 1.0):
    """Free-run the TEST voice (--test_wav: the streaming pipeline's voice, OOD for the dataset)
    with every emotion at cfg 1.0 / default / 2.0. This is the deployment-like check the dataset
    probe cannot give: stability (no renderer-saturating raw motion), lip-sync preservation and
    the expression probe.

    Two corrections versus the first version:
      * The first L outputs are the lookahead warm-up the runtime never displays (DelayLine /
        run_clip discard them); every metric uses the runtime-visible steps [L:] and the warm-up
        maximum is only reported (ood_startup_motion).
      * Stability is judged in RAW motion units, because that is what the renderer receives.
        A normalized value can look large simply because a dimension has a small motion_std.
        The safe raw limit is the ORIGINAL adapter's raw maximum on the same audio plus twice the
        largest data expression offset (the brows/eyes/mouth-corner displacement the label adds).
        The service's motion_gain (the base adapter's suggested_gain) is applied before
        denormalisation, so the measured raw motion is exactly what the renderer would receive.
    """
    from qwen_avatar.emotion_preview import audio_features
    from qwen_avatar.features import load_audio, stack_context
    k, L = args.context, args.lookahead
    feats = audio_features(mimi, load_audio(args.test_wav), L, device)      # [n+L,520]
    x = stack_context(feats.float(), k, torch.as_tensor(pad, device=device))
    std, mean = model.motion_std.cpu(), model.motion_mean.cpu()
    gain = float(gain or 1.0)
    cfgs = sorted({1.0, float(args.default_cfg), 2.0})

    # ---- the ORIGINAL adapter's raw motion on this exact audio = the renderer-safe reference
    # (motion_gain is the service's articulation restoration; the renderer sees the GAINED motion)
    null_fr, norm_max, startup, base_raw_max = {}, 0.0, 0.0, 0.0
    for cfg in cfgs:
        fr = free_run_ids(model, [x], [NULL_IDX], device, cfg=cfg)[0]
        if L > 0:
            startup = max(startup, float(fr[:L].abs().max()))
        fr = fr[L:]                                                        # runtime-visible steps
        null_fr[cfg] = fr
        gfr = fr.reshape(-1, 32) * gain
        norm_max = max(norm_max, float(gfr.abs().max()))
        raw = gfr * std + mean
        base_raw_max = max(base_raw_max, float(raw.abs().max()))
    off_norms = [float(torch.as_tensor(offsets_peak[e]).float().norm()) for e in range(1, NUM_EMOTIONS)]
    off_max = max([o for o in off_norms if o > 1e-6] or [0.0])
    raw_margin = 2.0 * off_max if off_max > 1e-6 else 6.0
    raw_limit = base_raw_max + raw_margin

    lips, coss, strs, raw_max = [], [], [], 0.0
    raw_stable = bool(np.isfinite(base_raw_max))
    for cfg in cfgs:
        b_ = null_fr[cfg].reshape(-1, 64)
        vb = b_[1:] - b_[:-1]
        vb = (vb - vb.mean(0)).flatten()
        for e in range(1, NUM_EMOTIONS):
            fr = free_run_ids(model, [x], [e], device, cfg=cfg)[0]
            if L > 0:
                startup = max(startup, float(fr[:L].abs().max()))
            fr = fr[L:]                                                    # runtime-visible steps
            gfr = fr.reshape(-1, 32) * gain
            norm_max = max(norm_max, float(gfr.abs().max()))
            raw = gfr * std + mean
            rmax = float(raw.abs().max())
            raw_max = max(raw_max, rmax)
            raw_stable = raw_stable and bool(np.isfinite(rmax) and rmax <= raw_limit)
            a_ = fr.reshape(-1, 64)
            va = (a_[1:] - a_[:-1])
            va = (va - va.mean(0)).flatten()
            lips.append(float((va * vb).sum() / (va.norm() * vb.norm()).clamp_min(1e-8)))
            d = ((fr.reshape(-1, 32).mean(0).cpu() -
                  null_fr[cfg].reshape(-1, 32).mean(0).cpu()) * gain) * std
            off = torch.as_tensor(offsets_peak[e]).float()
            if float(off.norm()) > 1e-6:
                coss.append(float(F.cosine_similarity(d, off, dim=0)))
                strs.append(float(d.norm() / off.norm().clamp_min(1e-8)))
    return {"ood_norm_max": norm_max,
            "ood_startup_motion": startup,
            "ood_raw_base": base_raw_max,
            "ood_raw_margin": raw_margin,
            "ood_raw_limit": raw_limit,
            "ood_raw_max": raw_max,
            "ood_stable": bool(raw_stable),
            "ood_lipsync": float(np.mean(lips)),
            "ood_probe_cos": float(np.nanmean(coss)) if coss else float("nan"),
            "ood_probe_strength": float(np.nanmean(strs)) if strs else float("nan"),
            "eval_version": 2}


LIPSYNC_WEIGHT = 0.5        # soft lip-sync term of select_score (see there)


def select_score(ev: dict, select_by: str) -> float:
    """Higher is better. stable_score (default): expression direction on the TEST voice (falls
    back to the dataset probe when no test wav), hard-gated by OOD RAW-motion stability (the
    renderer-relevant gate; a pack whose raw motion leaves the renderer-safe range can never win)
    and lip-sync, so a free-running runaway can never be exported as best. val_loss: the old
    behaviour."""
    if select_by == "val_loss":
        return -float(ev.get("val_loss", float("inf")))
    s = float(ev.get("ood_probe_cos", ev.get("probe_cos", float("nan"))))
    if select_by == "probe_cos":
        return s
    if "ood_stable" in ev and not ev["ood_stable"]:
        return -1e9
    if "ood_lipsync" in ev and not (ev["ood_lipsync"] >= 0.6):
        return -1e9
    st = float(ev.get("ood_probe_strength", ev.get("probe_strength", 1.0)))
    # lip-sync is a hard gate (>= 0.6) AND a soft term: when two packs show the same expression the one whose
    # mouth movement follows the base adapter's more closely wins (the 05b v1 run exported step 1000, lip-sync
    # 0.915, over step 8000, lip-sync 0.948, because the probe differed by 0.001)
    lip = float(ev.get("ood_lipsync", 1.0))
    return s - max(0.0, abs(st - 0.9) - 0.6) - LIPSYNC_WEIGHT * (1.0 - lip if np.isfinite(lip) else 0.0)


# ---------------------------------------------------------------- packs

def pack_from(model, ema, args, base_pack, index, step, ev, data: Path, voice_bias=None):
    if ema is not None:
        ema.apply(model)
    st = emotion_state_dict(model)
    if ema is not None:
        ema.restore(model)
    return make_pack(st, base_path=args.base, base_pack=base_pack,
                     lora={"rank": args.rank, "alpha": args.alpha, "dropout": args.lora_dropout,
                           "targets": sorted({n for n, mm in model.named_modules() if isinstance(mm, LoRALinear)})},
                     step=step, ev=ev,
                     defaults={"emotion": args.default_emotion, "cfg_scale": args.default_cfg,
                               "strength": 1.0, "offset": float(args.default_offset)},
                     offsets=index.get("offsets"), retarget={k: v for k, v in index.get("retarget", {}).items()
                                                             if k not in ("speakers",)},
                     data=str(data), args=vars(args), motion_clamp=args.motion_clamp,
                     extra={"voice_bias": voice_bias} if voice_bias is not None else None)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="output of qwen_avatar.emotion_data")
    ap.add_argument("--base", required=True, help="base Qwen audio adapter (final.pt) the emotion LoRA is for")
    ap.add_argument("--out", default="runs/emotion_v1")
    ap.add_argument("--init_emotion", default="", help="warm start from an emotion pack (same rank)")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--crop", type=int, default=48, help="steps per crop (x 80 ms); shorter clips are padded")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=64.0)
    ap.add_argument("--freeze_res_head", action="store_true",
                    help="exclude head_res from LoRA: the residual head (last + r) accumulates any "
                         "emotion component over a free-running rollout; freezing it forces the "
                         "emotion through the non-accumulating absolute head (stability)")
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4, help="LoRA learning rate")
    ap.add_argument("--lr_emotion", type=float, default=2e-4, help="emotion conditioner learning rate")
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--min_lr_ratio", type=float, default=0.05)
    ap.add_argument("--cfg_drop", type=float, default=0.2, help="null-emotion dropout (CFG), per sample")
    ap.add_argument("--w_l1", type=float, default=0.5)
    ap.add_argument("--w_vel", type=float, default=2.0)
    ap.add_argument("--w_expr", type=float, default=1.0, help="clip-level expression loss")
    ap.add_argument("--p_swap", type=float, default=0.3, help="audio-swap decorrelation probability")
    ap.add_argument("--w_swap", type=float, default=2.0, help="expression loss of audio-swapped samples")
    ap.add_argument("--w_preserve", type=float, default=1.0, help="null row == original adapter")
    ap.add_argument("--p_neutral_ctx", type=float, default=0.5, help="emotional sample starts from neutral context")
    ap.add_argument("--p_start0", type=float, default=0.3, help="crops starting at the clip start")
    ap.add_argument("--ctx_noise", type=float, default=0.1, help="noise on the teacher-forced motion context")
    ap.add_argument("--ss_w", type=float, default=0.5, help="scheduled-sampling pass weight")
    ap.add_argument("--target", default="residual", choices=["residual", "full"],
                    help="residual (QWEN_EMOTION_V2+V3, open loop): emotion = slow displacement on top of the "
                         "frozen base adapter (voice-independent); full: reproduce the dataset motion")
    ap.add_argument("--slow_win", type=int, default=12, help="expression (slow) window in steps (~1 s)")
    ap.add_argument("--ss_cfg_p", type=float, default=0.5,
                    help="LEGACY / --target full only; the residual (open-loop) target ignores this")
    ap.add_argument("--ss_cfg_max", type=float, default=2.5,
                    help="LEGACY / --target full only; the residual (open-loop) target ignores this")
    ap.add_argument("--motion_clamp", type=float, default=8.0,
                    help="runtime clamp on normalized motion stored in the pack (0 = off)")
    ap.add_argument("--select_by", default="stable_score", choices=["stable_score", "probe_cos", "val_loss"],
                    help="best-checkpoint score (stable_score gates on OOD stability + lip-sync)")
    ap.add_argument("--early_stop", type=int, default=0,
                    help="evals without score improvement before stopping (0 = off: train all --steps; a pack is saved at every eval and the best is selected afterwards)")
    ap.add_argument("--default_offset", type=float, default=1.0,
                    help="additive data-driven peak-offset strength stored as the pack default (0 = off)")
    ap.add_argument("--no_save_every_eval", dest="save_every_eval", action="store_false",
                    help="do not keep packs/stepNNNNNN.pt of every evaluation")
    ap.set_defaults(save_every_eval=True)
    ap.add_argument("--balance_power", type=float, default=0.5, help="0 off, 0.5 = 1/sqrt(freq), 1 balanced")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--default_cfg", type=float, default=1.5, help="emotion guidance stored as the pack default")
    ap.add_argument("--default_emotion", default="none")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--ckpt_every", type=int, default=500)
    ap.add_argument("--grid_every", type=int, default=0, help="render a 2x3 emotion grid every N steps (0 = end only)")
    ap.add_argument("--test_wav", default="", help="test audio for the grids (ideally neutral speech, e.g. Aiden)")
    ap.add_argument("--renderer", default="", help="distilled renderer for the grids (renderer_narrow.pt)")
    ap.add_argument("--mimi", default="", help="Mimi weights for the grids")
    ap.add_argument("--resume", default="auto", help="auto | never | path to checkpoints/latest.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers_prefetch", type=int, default=4)
    args = ap.parse_args()

    D = Dist(args.device)
    device = D.device
    out = Path(args.out)
    data = Path(args.data)
    if D.main:
        (out / "checkpoints").mkdir(parents=True, exist_ok=True)
        (out / "grids").mkdir(parents=True, exist_ok=True)
    D.barrier()
    log = Log(str(out / "train.log") if D.main else None, prefix="[emotion] ")
    if not D.main:
        log = lambda *a: None                               # noqa: E731
    metrics_fh = open(out / "metrics.jsonl", "a", encoding="utf-8") if D.main else None

    torch.manual_seed(args.seed + D.rank)
    rng = np.random.default_rng([args.seed, D.rank])

    # ---- base + data
    base_pack = load_base_pack(args.base)
    af = base_pack["audio_features"]
    args.context, args.lookahead = int(af["context"]), int(af["lookahead"])
    args.motion_gain = float(base_pack.get("suggested_gain", 1.0) or 1.0)
    pad = np.asarray(af["pad"], np.float32)
    index = load_index(data)
    spec = index.get("spec", {})
    if af.get("mimi_sha256") and spec.get("mimi_sha256") and af["mimi_sha256"] != spec["mimi_sha256"]:
        raise SystemExit("the emotion features were made with a different Mimi than the base adapter")
    base_sha = file_sha256(args.base)
    if (index.get("base") or {}).get("sha256") not in (None, base_sha):
        log("WARNING: the data was retargeted with another base adapter's motion statistics; "
            "re-run emotion_data with this --base for an exact avatar space")
    V = len(spec.get("variants") or ["clean"])
    tr_e = [c for c in index["clips"] if not c["val"]]
    va_e = [c for c in index["clips"] if c["val"]]
    train_clips = load_clips(data, tr_e, V, log)
    val_clips = load_clips(data, va_e, V, log)
    if not val_clips:                                       # tiny datasets: hold out a few train clips
        val_clips = train_clips[-max(2, len(train_clips) // 25):]
    log(f"data {data}: {len(train_clips)} train / {len(val_clips)} val clips, variants {spec.get('variants')}, "
        f"counts {index.get('counts')}")

    # ---- model
    model = build_from_base(base_pack)
    offs = index.get("offsets") or {}
    if offs.get("peak") is not None:
        model.emotion.latent_offsets.copy_(torch.as_tensor(offs["peak"]).float())
        model.emotion.latent_offsets_mean.copy_(torch.as_tensor(offs["mean"]).float())
    apply_emotion_lora(model, rank=args.rank, alpha=args.alpha, dropout=args.lora_dropout, verbose=D.main,
                       include_res=not args.freeze_res_head)
    if args.init_emotion:
        ep = load_emotion_pack(args.init_emotion)
        own = model.state_dict()
        st = {k: v for k, v in ep["state"].items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(st, strict=False)
        log(f"warm start: {len(st)} emotion/LoRA tensors from {args.init_emotion}")
    model = model.to(device).float()
    base = base_model_from_pack(base_pack).to(device).float().eval()
    for p in base.parameters():
        p.requires_grad_(False)
    model.train()

    lora_p = [p for n, p in model.named_parameters() if p.requires_grad and ".lora_" in n]
    emo_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("emotion.")]
    opt = torch.optim.AdamW([{"params": lora_p, "lr": args.lr}, {"params": emo_p, "lr": args.lr_emotion}],
                            weight_decay=args.weight_decay, betas=(0.9, 0.999))
    base_lrs = [args.lr, args.lr_emotion]

    def lr_at(step):
        if step < args.warmup:
            return (step + 1) / max(1, args.warmup)
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    ema = WarmupEMA(model, args.ema)
    step, best, evals_since_best = 0, -float("inf"), 0
    ck = None
    if args.resume != "never":
        cand = Path(args.resume) if args.resume not in ("auto", "") else out / "checkpoints" / "latest.pt"
        if cand.exists():
            ck = torch.load(cand, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["state"], strict=False)
            opt.load_state_dict(ck["opt"])
            ema.shadow = {k: v.to(device) for k, v in ck["ema"].items()}
            ema.n = int(ck.get("ema_n", 0))
            step, best = int(ck["step"]), float(ck.get("best", best))
            log(f"resumed from {cand} at step {step} (best score {best:.5f})")

    loss_mod = EmotionLoss(model, base)
    if D.world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        loss_ddp = DDP(loss_mod, device_ids=[D.local] if device.type == "cuda" else None,
                       find_unused_parameters=False)
    else:
        loss_ddp = loss_mod

    batcher = EmotionBatcher(train_clips, args.crop, args.context, args.lookahead, pad, rng, V,
                             args.balance_power, args.p_start0)
    log(f"sampling mass per emotion: { {k: round(v, 3) for k, v in batcher.class_mass.items()} }")
    pf = Prefetcher(batcher, args.batch, depth=args.workers_prefetch)
    vrng = np.random.default_rng(1234)
    vb = EmotionBatcher(val_clips, args.crop, args.context, args.lookahead, pad, vrng, 1, 0.0, 0.3)
    val_batches = [vb.sample(min(32, args.batch)) for _ in range(6)]
    offsets_peak = torch.as_tensor(offs.get("peak") or torch.zeros(NULL_IDX + 1, 32).tolist()).float()

    voice_bias = None
    if args.target == "residual":
        voice_bias = compute_voice_bias(base, train_clips, args, pad, device, args.slow_win)
        om = torch.as_tensor(offs.get("mean") or torch.zeros(NULL_IDX + 1, 32).tolist()).float()
        off_norm = (om / base.motion_std.cpu()).to(device)                 # [7,32] normalized
        off_norm = torch.cat([off_norm, off_norm], dim=-1)                 # [7,64] (2 frames/step)
        loss_mod.residual = {"win": int(args.slow_win), "bias": voice_bias,
                             "off_norm": off_norm, "ctx_noise": float(args.ctx_noise)}
        log(f"target=residual: slow_win={args.slow_win} voice-bias |bias|={float(voice_bias.norm()):.3f} "
            f"(neutral slow residual of the dataset vs the BASE FREE-RUN); open-loop: the emotion row "
            f"is trained on the base adapter's own free-run context (== runtime)")

    use_amp = args.amp != "none" and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    a = {"w_l1": args.w_l1, "w_vel": args.w_vel, "w_expr": args.w_expr, "w_swap": args.w_swap,
         "w_preserve": args.w_preserve, "ss_w": args.ss_w}
    params = lora_p + emo_p
    log(f"train: steps={args.steps} batch={args.batch}x{D.world} crop={args.crop} (k={args.context}, "
        f"L={args.lookahead}) lr={args.lr}/{args.lr_emotion} cfg_drop={args.cfg_drop} p_swap={args.p_swap} "
        f"p_neutral_ctx={args.p_neutral_ctx} amp={args.amp if use_amp else 'off'} target={args.target} "
        f"select_by={args.select_by} motion_clamp={args.motion_clamp} device={device}")

    def grid(tag):
        if not (D.main and args.test_wav and args.renderer and args.mimi and Path(args.test_wav).exists()):
            return
        try:
            from qwen_avatar.emotion_preview import load_mimi_encoder, load_renderer, make_grid_video
            if not hasattr(grid, "cache"):
                grid.cache = (load_renderer(args.renderer, device)[0], load_mimi_encoder(args.mimi, device))
            Dr, mimi = grid.cache
            ema.apply(model)
            model.eval()
            for cfg in sorted({1.0, args.default_cfg}):
                p = make_grid_video(model, base_pack, Dr, mimi, args.test_wav,
                                    out / "grids" / f"{tag}_cfg{cfg:g}.mp4", cfg=cfg, device=device)
                log(f"grid -> {p}")
        except Exception as e:                                   # noqa: BLE001
            log(f"grid failed (training continues): {e!r}")
        finally:
            model.train()
            ema.restore(model)

    t0, tl = time.time(), time.time()
    acc, nacc = {}, 0
    while step < args.steps:
        for g, lr0 in zip(opt.param_groups, base_lrs):
            g["lr"] = lr0 * lr_at(step)
        x, y_n, prev_n, pv, m, e = batch_tensors(pf.next(), model, args, device)
        B, T = m.shape
        # audio swap (different emotion, both crops mostly valid)
        swap = torch.zeros(B, dtype=torch.bool, device=device)
        if args.p_swap > 0 and B > 1:
            perm = torch.randperm(B, device=device)
            full = m.float().sum(1) >= 0.6 * T
            swap = (e != e[perm]) & full & full[perm] & (torch.rand(B, device=device) < args.p_swap)
            x = torch.where(swap[:, None, None], x[perm], x)
        drop = (torch.rand(B, device=device) < args.cfg_drop) & ~swap
        ids = torch.where(drop, torch.full_like(e, NULL_IDX), e)
        # neutral context: emotional samples start from the neutral (runtime start) context
        nctx = (e != 0) & ~drop & (torch.rand(B, device=device) < args.p_neutral_ctx)
        if bool(nctx.any()):
            n0 = torch.randint(1, T + 1, (B,), device=device)
            z = (torch.arange(T, device=device)[None] < n0[:, None]) & nctx[:, None]
            prev_n = prev_n.masked_fill(z[..., None], 0.0)
        noisy = prev_n + args.ctx_noise * torch.randn_like(prev_n) * pv[..., None]
        data_w = (~drop & ~swap).float()
        null_w = drop.float()
        swap_w = swap.float()
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            loss, logs = loss_ddp(x, noisy, prev_n, pv, y_n, m, ids, data_w, null_w, swap_w, a)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        scaler.step(opt)
        scaler.update()
        ema.update(model)
        step += 1
        for k_, v_ in logs.items():
            acc[k_] = acc.get(k_, 0.0) + float(v_.detach())
        acc["loss"] = acc.get("loss", 0.0) + float(loss.detach())
        acc["gnorm"] = acc.get("gnorm", 0.0) + float(gn)
        acc["swap_frac"] = acc.get("swap_frac", 0.0) + float(swap.float().mean())
        nacc += 1

        if step % args.log_every == 0 or step == args.steps:
            vals = D.all_mean([acc[k_] / nacc for k_ in sorted(acc)])
            rec = dict(zip(sorted(acc), vals))
            el = time.time() - t0
            sps = args.log_every / max(time.time() - tl, 1e-6)
            tl = time.time()
            log(f"step {step}/{args.steps} " + " ".join(f"{k_}={v_:.4f}" for k_, v_ in rec.items()) +
                f" lr={opt.param_groups[0]['lr']:.2e} {sps:.1f} it/s elapsed {fmt_s(el)} "
                f"ETA {fmt_s((args.steps - step) / max(sps, 1e-6))}")
            if metrics_fh:
                metrics_fh.write(json.dumps({"step": step, "kind": "train", **rec}) + "\n")
                metrics_fh.flush()
            acc, nacc = {}, 0
            if D.main and step % (args.log_every * 10) == 0:
                log(gpu_line())

        if step % args.eval_every == 0 or step == args.steps:
            stop = False
            if D.main:
                ema.apply(model)
                vl = val_loss(model, base, val_batches, args, device)
                ev = evaluate(model, val_clips, args, pad, device, offsets_peak)
                if args.test_wav and args.mimi and Path(args.test_wav).exists() and Path(args.mimi).exists():
                    try:
                        if not hasattr(test_voice_eval, "mimi"):
                            from qwen_avatar.features import load_mimi_encoder as _lme
                            test_voice_eval.mimi = _lme(args.mimi, device)
                        ev.update(test_voice_eval(model, args, pad, device, offsets_peak,
                                                  test_voice_eval.mimi,
                                                  gain=float(args.motion_gain)))
                    except Exception as e_:                               # noqa: BLE001
                        log(f"test-voice evaluation failed (selection falls back to the dataset "
                            f"probe): {e_!r}")
                ema.restore(model)
                ev.update(vl)
                score = select_score(ev, args.select_by)
                is_best = score > best
                if is_best:
                    best, evals_since_best = score, 0
                else:
                    evals_since_best += 1
                ev["best"] = best
                ev["score"] = score
                ev["select_by"] = args.select_by
                probe = ev.pop("probe", {})
                log(f"eval step {step}: " + " ".join(f"{k_}={v_:.4f}" for k_, v_ in ev.items()
                                                     if isinstance(v_, float)) +
                    (f" ood_stable={ev['ood_stable']}" if "ood_stable" in ev else "") +
                    (" *best*" if is_best else ""))
                log(f"  expression probe (neutral audio, label vs original; data offsets as reference): {probe}")
                ev["probe"] = probe
                if metrics_fh:
                    metrics_fh.write(json.dumps({"step": step, "kind": "eval", **ev}) + "\n")
                    metrics_fh.flush()
                pk = pack_from(model, ema, args, base_pack, index, step, ev, data,
                               voice_bias=voice_bias.cpu().tolist() if voice_bias is not None else None)
                atomic_torch_save(pk, out / "last.pt")
                if args.save_every_eval:
                    (out / "packs").mkdir(exist_ok=True)
                    atomic_torch_save(pk, out / "packs" / f"step{step:06d}.pt")
                if is_best and score > -1e8:          # a gate-failed pack is never "best"
                    atomic_torch_save(pk, out / "best.pt")
                elif is_best:
                    log(f"eval step {step}: still gate-failed (score {score:.2f}); best.pt not written yet")
                if 0 < args.early_stop <= evals_since_best:
                    log(f"early stop: no {args.select_by} improvement for {evals_since_best} evaluations "
                        f"(best {best:.4f}); keeping the best checkpoint")
                    stop = True
            stop = D.broadcast_flag(stop)
            if stop:
                break

        if D.main and (step % args.ckpt_every == 0 or step == args.steps):
            st = {k_: v_ for k_, v_ in model.state_dict().items() if k_.startswith("emotion.") or ".lora_" in k_}
            atomic_torch_save({"state": {k_: v_.cpu() for k_, v_ in st.items()}, "opt": opt.state_dict(),
                               "ema": {k_: v_.cpu() for k_, v_ in ema.shadow.items()}, "ema_n": ema.n,
                               "step": step, "best": best, "args": vars(args)},
                              out / "checkpoints" / "latest.pt")
        if args.grid_every > 0 and step % args.grid_every == 0 and step < args.steps:
            grid(f"step{step:06d}")

    pf.stop = True
    if D.main:
        src = out / "best.pt" if (out / "best.pt").exists() else out / "last.pt"
        shutil.copyfile(src, out / "emotion_adapter.pt")
        pk = torch.load(out / "emotion_adapter.pt", map_location="cpu", weights_only=False)
        info = {"emotion_adapter": str(out / "emotion_adapter.pt"), "from": src.name, "step": pk["step"],
                "eval": pk["eval"], "base": pk["base"], "lora": {k: v for k, v in pk["lora"].items() if k != "targets"},
                "defaults": pk["defaults"], "motion_clamp": pk.get("motion_clamp", 0.0),
                "select_by": args.select_by, "train_clips": len(train_clips), "val_clips": len(val_clips),
                "counts": index.get("counts"), "time_s": time.time() - t0}
        atomic_write_text(out / "emotion_info.json", json.dumps(info, indent=1, default=str))
        log(f"done in {fmt_s(time.time() - t0)}: {out / 'emotion_adapter.pt'} ({src.name}, step {pk['step']}, "
            f"{args.select_by} {pk['eval'].get('score', float('nan')):.5f})")
        if best <= -1e8:
            log("WARNING: no checkpoint passed the stability gate -- emotion_adapter.pt is the LAST "
                "pack, exported for diagnosis only. Do NOT stream it; check packs/ or retrain.")
        # final grids with the EXPORTED pack, through the runtime loader (LoRA merged)
        if args.test_wav and args.renderer and args.mimi and Path(args.test_wav).exists():
            try:
                from qwen_avatar.emotion import load_emotion_student
                from qwen_avatar.emotion_preview import load_mimi_encoder, load_renderer, make_grid_video
                rm, _c, _bp, _ep = load_emotion_student(args.base, out / "emotion_adapter.pt", device)
                Dr, _ = load_renderer(args.renderer, device)
                mimi = load_mimi_encoder(args.mimi, device)
                for cfg in sorted({1.0, args.default_cfg, 2.0}):
                    p = make_grid_video(rm, base_pack, Dr, mimi, args.test_wav,
                                        out / "grids" / f"final_cfg{cfg:g}.mp4", cfg=cfg, device=device)
                    log(f"final grid -> {p}")
            except Exception as e:                               # noqa: BLE001
                log(f"final grid failed: {e!r}")
    D.close()


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
