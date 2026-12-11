"""Emotion conditioning for the Qwen audio -> motion adapter (QWEN_EMOTION_V1).

Port of the PersonaPlex/IMTalker emotion-LoRA recipe (train_emotion_lora.ipynb, EMOTION_V5) to
the Qwen runtime. The two pipelines do NOT share a motion generator:

    PersonaPlex:  Helium/wav2vec -> IMTalker FMGenerator (flow matching, FMT + adaLN, CFG, NFE)
    Qwen:         Mimi features   -> CausalMotionStudent (causal transformer, 1 step / 80 ms,
                                     CUDA-graphed, KV cache + prev-motion feedback)

so the FMT patch cannot be copied. The proven concepts are mapped onto the student instead:

    PersonaPlex (FM.py / FMT.py)                        here (EmotionMotionStudent)
    --------------------------------------------------  ------------------------------------------
    one-hot -> 32-d bias added to the conditioning sum  `emotion.inp`: embedding added to the fused
                                                        audio+prev-motion input embedding
    hidden-space embedding into EVERY adaLN block (V3)  `emotion.layers`: one vector per block added
                                                        to the residual stream before each block
    null token 6 + CFG dropout (one mask per sample)    same ids (0-5 + null 6), dropout per sample
    separate emotion guidance  c_a + e*(c_ae - c_a)     out_null + s*(out_emo - out_null), computed
                                                        as a batch of 2 rows inside the graphed step
    LoRA on attn / mlp / adaLN / c_embedder / decoder   LoRA on attn / mlp / fuse (the conditioning
                                                        fusion) / output heads; the audio input
                                                        projection stays frozen (lip-sync)
    latent_offsets (data-driven peak offsets, V4/V5)    `emotion.latent_offsets` [7,32], raw motion
                                                        units of THIS avatar; optional additive
                                                        display offset at runtime
    same-speaker neutral reference (V3)                 identity retargeting with the same speaker's
                                                        neutral statistics (emotion_data.py)

Null-emotion semantics: the null row is trained to reproduce the ORIGINAL adapter (frozen copy),
so emotion "none" is the old avatar, and guidance amplifies only the emotion-specific motion.

Runtime: the trained LoRA is merged into the base weights (no extra cost) and the emotion id /
guidance / strength live in buffers, so the existing try19 CUDA-graph sampler
(`make_student_sampler`) runs this model unchanged and the emotion can be switched live.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import sys
import time
import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_NILOYS = str(Path(__file__).resolve().parent.parent)
if _NILOYS not in sys.path:
    sys.path.insert(0, _NILOYS)

from student.model import CausalMotionStudent, StudentConfig  # noqa: E402

PACK_TYPE = "qwen_avatar_emotion_adapter"
PACK_VERSION = 1
MARKER = "QWEN_EMOTION_V1"

# ---------------------------------------------------------------- vocabulary (= PersonaPlex)
EMOTION_MAP = {
    "neutral": 0, "neutrality": 0,
    "happy": 1, "happiness": 1,
    "sad": 2, "sadness": 2,
    "angry": 3, "anger": 3,
    "surprise": 4, "surprised": 4,
    "disgust": 5, "disgusted": 5,
}
EMOTION_NAMES = {0: "neutral", 1: "happy", 2: "sad", 3: "angry", 4: "surprise", 5: "disgust"}
NUM_EMOTIONS = 6          # real classes 0-5
NULL_IDX = 6              # CFG null token == "the original adapter"
NULL_NAMES = ("none", "null", "off", "original", "base")

_SPEAKER_SKIP = {"level", "lvl", "front", "clip", "video", "audio", "mead"}


def emotion_index(e) -> int:
    """'happy' | 1 | '1' | 'none' -> 0..6 (6 = null/original). ValueError if unknown."""
    if isinstance(e, (int,)) or (isinstance(e, str) and e.strip().isdigit()):
        i = int(e)
        if 0 <= i <= NULL_IDX:
            return i
        raise ValueError(f"emotion id {i} out of range 0..{NULL_IDX}")
    s = str(e).strip().lower()
    if s in NULL_NAMES:
        return NULL_IDX
    if s in EMOTION_MAP:
        return EMOTION_MAP[s]
    raise ValueError(f"unknown emotion {e!r}; use one of {list(EMOTION_NAMES.values()) + ['none']}")


def emotion_name(i: int) -> str:
    return "none" if int(i) == NULL_IDX else EMOTION_NAMES[int(i)]


def parse_emotion_from_stem(stem: str):
    """Same rule as the PersonaPlex emotion_dataset.py: first '_' token that is an emotion word.
    Returns None if no token matches (the caller decides; PersonaPlex defaulted to neutral)."""
    for tok in stem.lower().split("_"):
        if tok in EMOTION_MAP:
            return EMOTION_MAP[tok]
    return None


def parse_speaker_from_stem(stem: str):
    """'M003_sad_level_2_018' -> 'm003'; 'neutral_0001' -> None (same rule as PersonaPlex)."""
    for tok in stem.lower().split("_"):
        if not tok or tok in EMOTION_MAP or tok in _SPEAKER_SKIP or tok.isdigit():
            continue
        return tok
    return None


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- expression offsets (EMOTION_V5)

def compute_expression_offsets(clips, top_frac: float = 0.3, dim: int = 32):
    """clips: iterable of (emotion_id, speaker, motion[T, D]) in ONE identity space.

    mean[e] = average over emotion-e clips of (clip mean - same speaker's neutral mean)
    peak[e] = same, but per clip only the top `top_frac` frames along the emotion direction
    (the plain mean dilutes expressions that are not held for the whole clip).
    Rows 0 (neutral) and 6 (null) are zero. Identical to the PersonaPlex V5 function.
    """
    clips = [(e, s, torch.as_tensor(m).float().reshape(len(m), -1)) for e, s, m in clips if len(m) > 0]
    D = clips[0][2].shape[-1] if clips else dim
    out = {"mean": torch.zeros(NULL_IDX + 1, D), "peak": torch.zeros(NULL_IDX + 1, D), "consistency": {}}
    neutral = {}
    for eid, spk, m in clips:
        if eid == 0:
            neutral.setdefault(spk, []).append(m)
    if not neutral:
        return out
    glob = torch.cat([torch.cat(v) for v in neutral.values()]).mean(0)
    spk_mean = {k: torch.cat(v).mean(0) for k, v in neutral.items() if k is not None}
    for e in range(1, NUM_EMOTIONS):
        devs = [m - spk_mean.get(spk, glob) for eid, spk, m in clips if eid == e]
        if not devs:
            continue
        clip_means = torch.stack([d.mean(0) for d in devs])
        mean_e = clip_means.mean(0)
        out["mean"][e] = mean_e
        out["consistency"][e] = float(F.cosine_similarity(clip_means, mean_e[None], dim=-1).mean())
        u = mean_e / mean_e.norm().clamp(min=1e-8)
        peaks = []
        for d in devs:
            k = max(1, int(round(top_frac * len(d))))
            idx = torch.topk(d @ u, k).indices
            peaks.append(d[idx].mean(0))
        out["peak"][e] = torch.stack(peaks).mean(0)
    return out


# ---------------------------------------------------------------- identity retargeting

def speaker_stats(clips, min_frames: int = 25):
    """clips: (eid, speaker, motion[T,32]). Per-speaker NEUTRAL mean/std (the same-speaker
    neutral reference of PersonaPlex V3) and a global neutral fallback.
    Returns {"speakers": {spk: (mean, std, n)}, "global": (mean, std, n)}."""
    acc, glob = {}, []
    for eid, spk, m in clips:
        if eid != 0:
            continue
        m = torch.as_tensor(m).float().reshape(len(m), -1)
        glob.append(m)
        if spk is not None:
            acc.setdefault(spk, []).append(m)
    if not glob:                      # no neutral clips at all: fall back to every clip
        glob = [torch.as_tensor(m).float().reshape(len(m), -1) for _, _, m in clips]
    g = torch.cat(glob)
    out = {"speakers": {}, "global": (g.mean(0), g.std(0).clamp_min(1e-4), int(g.shape[0]))}
    for spk, ms in acc.items():
        x = torch.cat(ms)
        if x.shape[0] >= min_frames:
            out["speakers"][spk] = (x.mean(0), x.std(0).clamp_min(1e-4), int(x.shape[0]))
    return out


def retarget_motion(m, spk, stats, avatar_mean, avatar_std, mode: str = "std",
                    clamp=(0.5, 2.0)):
    """Map a dataset speaker's motion latents into the avatar's motion space.

    mode "std":  avatar_mean + (m - mu_spk) * clamp(avatar_std / sd_spk)
    mode "mean": avatar_mean + (m - mu_spk)
    mode "none": m unchanged
    mu/sd = the speaker's NEUTRAL statistics, so a neutral clip lands on the avatar's own
    neutral distribution and an emotional clip keeps only its expression displacement.
    """
    m = torch.as_tensor(m).float()
    if mode == "none":
        return m
    mu, sd, _ = stats["speakers"].get(spk, stats["global"])
    am, asd = torch.as_tensor(avatar_mean).float(), torch.as_tensor(avatar_std).float()
    if mode == "mean":
        return am + (m - mu)
    ratio = (asd / sd).clamp(float(clamp[0]), float(clamp[1]))
    return am + (m - mu) * ratio


# ---------------------------------------------------------------- LoRA

class LoRALinear(nn.Module):
    """y = W x + b + (alpha / r) * B(A(dropout(x))); B starts at 0 (= the base model).
    Key names (`.lora_A.weight`, `.lora_B.weight`) follow the PersonaPlex convention."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / max(1, self.rank)
        self.lora_A = nn.Linear(base.in_features, self.rank, bias=False)
        self.lora_B = nn.Linear(self.rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.drop = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()
        self.lora_A.to(device=base.weight.device, dtype=base.weight.dtype)
        self.lora_B.to(device=base.weight.device, dtype=base.weight.dtype)

    @property
    def weight(self):                     # code that reads .weight (e.g. dtype probes) keeps working
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(self.drop(x))) * self.scale

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        lin = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        lin.to(device=self.base.weight.device, dtype=self.base.weight.dtype)
        delta = (self.lora_B.weight.float() @ self.lora_A.weight.float()) * self.scale
        lin.weight.copy_((self.base.weight.float() + delta).to(lin.weight.dtype))
        if self.base.bias is not None:
            lin.bias.copy_(self.base.bias)
        return lin


def _get_child(root, dotted):
    m = root
    for part in dotted.split("."):
        m = getattr(m, part)
    return m


def _set_child(root, dotted, new):
    parent, _, last = dotted.rpartition(".")
    setattr(_get_child(root, parent) if parent else root, last, new)


def lora_target_names(model: CausalMotionStudent, include_res: bool = True) -> list[str]:
    """attention + MLP of every block, the conditioning fusion and the output heads.
    NOT helium_proj / helium_ln (the audio input projection: frozen to keep lip-sync, like the
    frozen audio projections in PersonaPlex) and NOT prev_enc (the motion-context encoder).

    include_res=False (--freeze_res_head) also excludes head_res. The residual head computes
    res = last_frame + r, so any emotion component it learns is ADDED to the previous frame and
    accumulates over a free-running rollout -- this is what makes the large-offset emotions
    (happy / surprise) diverge. Freezing it forces the emotion displacement through head_abs
    (absolute, non-accumulating) and keeps the base adapter's stable residual dynamics."""
    names = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear) or isinstance(mod, LoRALinear) or ".lora_" in name \
                or name.endswith(".base"):
            continue
        if name.startswith("blocks.") and (name.endswith(".attn.qkv") or name.endswith(".attn.proj")
                                           or name.endswith(".mlp.0") or name.endswith(".mlp.3")):
            names.append(name)
        elif name in ("fuse_gate", "fuse_lin", "head_abs", "head_gate") or (include_res and name == "head_res"):
            names.append(name)
    return names


def apply_emotion_lora(model: "EmotionMotionStudent", rank: int = 32, alpha: float | None = None,
                       dropout: float = 0.05, verbose: bool = True, include_res: bool = True,
                       targets: list[str] | None = None) -> list[str]:
    """Freeze the base, add LoRA adapters, unfreeze the emotion conditioner (as PersonaPlex
    apply_emotion_lora_to_model). `targets` (a pack's recorded list) wins over include_res."""
    if alpha is None or float(alpha) <= 0:
        alpha = float(2 * int(rank))
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.emotion.parameters():
        p.requires_grad_(True)
    targets = list(targets) if targets is not None else lora_target_names(model, include_res)
    for name in targets:
        _set_child(model, name, LoRALinear(_get_child(model, name), rank, alpha, dropout))
    if verbose:
        tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        tot = sum(p.numel() for p in model.parameters())
        print(f"[emotion] LoRA targets={len(targets)} rank={rank} alpha={alpha} dropout={dropout} | "
              f"trainable={tr:,} / {tot:,} ({tr / max(1, tot):.4f})", flush=True)
    return targets


def merge_lora(model: nn.Module) -> int:
    """Replace every LoRALinear by a plain nn.Linear with the merged weight (runtime: no cost)."""
    names = [n for n, m in model.named_modules() if isinstance(m, LoRALinear)]
    for n in names:
        _set_child(model, n, _get_child(model, n).merged())
    return len(names)


# ---------------------------------------------------------------- the conditioned student

class EmotionConditioner(nn.Module):
    def __init__(self, d_model: int, n_layers: int, motion_dim: int = 32, n_ids: int = NULL_IDX + 1):
        super().__init__()
        # zero init: before training every emotion == the original adapter
        self.inp = nn.Embedding(n_ids, d_model)
        nn.init.zeros_(self.inp.weight)
        self.layers = nn.Parameter(torch.zeros(n_ids, n_layers, d_model))
        # data-driven expression offsets (raw motion units of this avatar), rows 0 and 6 = 0
        self.register_buffer("latent_offsets", torch.zeros(n_ids, motion_dim))
        self.register_buffer("latent_offsets_mean", torch.zeros(n_ids, motion_dim))
        self.null_idx = n_ids - 1

    def vectors(self, ids: torch.Tensor, strength=1.0):
        """-> ([B,C], [B,L,C]). strength s interpolates from the null vector:
        v = v_null + s * (v_e - v_null), so the null row is never changed and s=1 is the
        trained emotion (s>1 exaggerates, s<1 tones down)."""
        ids = ids.long().reshape(-1)
        e_in, e_l = self.inp(ids), self.layers.index_select(0, ids)
        if not (isinstance(strength, (int, float)) and float(strength) == 1.0):
            n_in = self.inp.weight[self.null_idx]
            n_l = self.layers[self.null_idx]
            s = strength if torch.is_tensor(strength) else torch.as_tensor(float(strength), device=e_in.device)
            s = s.to(e_in.dtype).reshape(-1, 1) if s.ndim else s.to(e_in.dtype)
            e_in = n_in + s * (e_in - n_in)
            e_l = n_l + (s.unsqueeze(-1) if s.ndim else s) * (e_l - n_l)
        return e_in, e_l


class EmotionMotionStudent(CausalMotionStudent):
    """CausalMotionStudent + emotion conditioning. Drop-in for the try19 sampler:
    init_state / step / init_state_fixed / step_fixed / denorm_motion keep their signatures and
    their batch-1 outputs; internally every runtime step runs 2 rows ([null, emotion]) and
    returns  null + cfg * (emotion - null).

    Feedback (QWEN_EMOTION_V3, open-loop): ONLY the null row's output (the frozen base adapter's
    trajectory) is fed back, into BOTH rows, so the emotion row is a function of (audio, base
    trajectory) and never of its own earlier outputs -- an emotion error cannot accumulate through
    the recurrent / residual-head loop (res = last_frame + r), and the fed-back context is exactly
    the one training uses (EmotionLoss.base_context), so train == runtime. Two older schemes broke
    this: V1 fed the GUIDED mixture back into both rows, which contaminated the null row with
    emotion-displaced contexts and compounded the guidance difference step by step until the motion
    exploded and the renderer saturated (flat / disappearing frames); V2 fed each row its own
    output, which left the emotion row's residual-head integrator free to diverge. Only the SHOWN
    motion is the guided combination, bounded by rt_clamp."""

    RT_ROWS = 2

    def __init__(self, cfg: StudentConfig):
        super().__init__(cfg)
        self.emotion = EmotionConditioner(cfg.d_model, cfg.n_layers, cfg.motion_dim)
        # runtime selection: buffers so a captured CUDA graph reads the CURRENT values
        self.register_buffer("rt_emotion", torch.tensor(NULL_IDX, dtype=torch.long), persistent=False)
        self.register_buffer("rt_cfg", torch.tensor(1.0), persistent=False)
        self.register_buffer("rt_strength", torch.tensor(1.0), persistent=False)
        # safety clamp on NORMALIZED motion (0 = off; stored in the pack as "motion_clamp").
        # A buffer (read as a tensor, never via float()) so a captured CUDA graph keeps working.
        self.register_buffer("rt_clamp", torch.tensor(0.0), persistent=False)

    # ---- runtime controls (call from the thread that runs the model, between steps)
    @torch.no_grad()
    def set_runtime(self, emotion=None, cfg_scale=None, strength=None, clamp=None):
        if emotion is not None:
            self.rt_emotion.fill_(emotion_index(emotion))
        if cfg_scale is not None:
            self.rt_cfg.fill_(float(cfg_scale))
        if strength is not None:
            self.rt_strength.fill_(float(strength))
        if clamp is not None:
            self.rt_clamp.fill_(max(0.0, float(clamp)))

    # ---- trunk with emotion
    def _trunk(self, x, ids, strength, run_block):
        e_layers = None
        if ids is not None:
            e_in, e_layers = self.emotion.vectors(ids, strength)
            x = x + e_in.to(x.dtype).unsqueeze(1)
        for i, blk in enumerate(self.blocks):
            if e_layers is not None:
                x = x + e_layers[:, i].to(x.dtype).unsqueeze(1)
            x = run_block(i, blk, x)
        return x

    def forward(self, helium, prev_motion, emotion_ids=None, strength=1.0):
        """Training / teacher-forced: helium [B,T,F], prev [B,T,64], emotion_ids [B] (or None =
        exactly the base model). -> (out, abs, res, gate) each [B,T,2,32]."""
        B, T, _ = helium.shape
        cos, sin = self._rope(T, helium.device, helium.dtype)
        x = self._embed(helium, prev_motion)
        x = self._trunk(x, emotion_ids, strength, lambda i, blk, h: blk(h, cos, sin))
        out, a, r, g = self._heads(x, prev_motion)
        shape = (B, T, self.cfg.frames_per_step, self.cfg.motion_dim)
        return out.view(shape), a.view(shape), r.view(shape), g.view(shape)

    # ---- streaming
    def _runtime_ids(self, B, device):
        null = torch.full((B,), NULL_IDX, dtype=torch.long, device=device)
        return torch.cat([null, self.rt_emotion.view(1).expand(B)])

    def init_state(self, batch_size=1, device="cpu", dtype=torch.float32, rows=None):
        st = super().init_state(batch_size * (rows or self.RT_ROWS), device, dtype)
        st["rows"] = rows or self.RT_ROWS
        return st

    def init_state_fixed(self, batch_size=1, device="cpu", dtype=torch.float32, rows=None):
        st = super().init_state_fixed(batch_size * (rows or self.RT_ROWS), device, dtype)
        st["rows"] = rows or self.RT_ROWS
        return st

    def _guided_step(self, helium_t, state, prev_motion, ids, cfg, strength, fixed: bool):
        if helium_t.ndim == 2:
            helium_t = helium_t.unsqueeze(1)
        R = int(ids.shape[0]) // int(helium_t.shape[0])
        B = int(helium_t.shape[0])
        pm = state["prev_motion"] if prev_motion is None else prev_motion
        if pm.ndim == 2:
            pm = pm.unsqueeze(1)
        if pm.shape[0] == B and R > 1:
            pm = pm.repeat(R, 1, 1)
        h = helium_t.repeat(R, 1, 1) if R > 1 else helium_t
        cos, sin = self._rope(self.cfg.attn_window, h.device, h.dtype)
        x = self._embed(h, pm)
        caches = state["caches"]
        if fixed:
            x = self._trunk(x, ids, strength, lambda i, blk, z: blk.step_fixed(z, caches[i], cos, sin))
        else:
            x = self._trunk(x, ids, strength, lambda i, blk, z: blk.step(z, caches[i], cos, sin))
        out = self._heads(x, pm)[0]                                    # [R*B,1,64]
        if R > 1:
            null, emo = out[:B], out[B:2 * B]
            c = cfg if torch.is_tensor(cfg) else torch.as_tensor(float(cfg), device=out.device)
            g = null + c.to(out.dtype) * (emo - null)                   # [B,1,64]
        else:
            g = out
        # clamp the SHOWN motion to +/- rt_clamp (normalized units) when enabled. Graph-safe:
        # rt_clamp is read as a tensor and both branches of where() are evaluated (no host sync).
        g = torch.where(self.rt_clamp > 0, g.clamp(min=-self.rt_clamp, max=self.rt_clamp), g)
        # OPEN-LOOP emotion (QWEN_EMOTION_V3): only the NULL row's output (the frozen-base
        # trajectory) is fed back, into BOTH rows. The emotion row is a function of (audio, base
        # trajectory) and never of its own earlier outputs, so an emotion error cannot accumulate
        # through the recurrent / residual-head loop (res = last_frame + r). Training builds its
        # context the same way (EmotionLoss.base_context), so train == runtime.
        fb = out[:B].repeat(R, 1, 1) if R > 1 else out
        if fixed:
            state["prev_motion"].copy_(fb.detach())
            state["steps"].add_(1)
        else:
            state["prev_motion"] = fb.detach()
            state["steps"] += 1
        return g.view(B, self.cfg.frames_per_step, self.cfg.motion_dim)

    @torch.no_grad()
    def step(self, helium_t, state, prev_motion=None):
        B = helium_t.shape[0]
        R = int(state.get("rows", self.RT_ROWS)) if isinstance(state, dict) else self.RT_ROWS
        ids = self._runtime_ids(B, helium_t.device) if R == 2 else self.rt_emotion.view(1).expand(B)
        return self._guided_step(helium_t, state, prev_motion, ids, self.rt_cfg, self.rt_strength, False)

    @torch.no_grad()
    def step_fixed(self, helium_t, state, prev_motion=None):
        B = helium_t.shape[0]
        R = int(state.get("rows", self.RT_ROWS)) if isinstance(state, dict) else self.RT_ROWS
        ids = self._runtime_ids(B, helium_t.device) if R == 2 else self.rt_emotion.view(1).expand(B)
        return self._guided_step(helium_t, state, prev_motion, ids, self.rt_cfg, self.rt_strength, True)

    @torch.no_grad()
    def step_ids(self, helium_t, state, emotion_ids, cfg=1.0, strength=1.0):
        """Evaluation: several sessions with DIFFERENT emotions in one batch. emotion_ids [B];
        state from init_state(B) (2 rows each). Same arithmetic as the runtime step."""
        B = helium_t.shape[0]
        e = torch.as_tensor(emotion_ids, device=helium_t.device).long().reshape(B)
        ids = torch.cat([torch.full_like(e, NULL_IDX), e])
        return self._guided_step(helium_t, state, None, ids, cfg, strength, False)


# ---------------------------------------------------------------- building / packs

def load_base_pack(path):
    pack = torch.load(str(path), map_location="cpu", weights_only=False)
    if "cfg" not in pack or "model" not in pack:
        raise SystemExit(f"{path} is not a motion-student pack (keys {sorted(pack)})")
    if not pack.get("audio_features"):
        raise SystemExit(f"{path} has no 'audio_features': it is not the Qwen audio adapter")
    return pack


def build_from_base(base_pack: dict) -> EmotionMotionStudent:
    cfg = StudentConfig(**base_pack["cfg"])
    model = EmotionMotionStudent(cfg)
    missing, unexpected = model.load_state_dict(base_pack["model"], strict=False)
    bad = [k for k in missing if not k.startswith("emotion.")]
    if bad or unexpected:
        raise SystemExit(f"base adapter does not match the student architecture: missing={bad[:5]} "
                         f"unexpected={list(unexpected)[:5]}")
    return model


def base_model_from_pack(base_pack: dict) -> CausalMotionStudent:
    m = CausalMotionStudent(StudentConfig(**base_pack["cfg"]))
    m.load_state_dict(base_pack["model"])
    return m


def emotion_state_dict(model: nn.Module) -> dict:
    """Only what training changes: emotion.* (incl. offset buffers) + lora_A/lora_B."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if k.startswith("emotion.") or ".lora_A." in k or ".lora_B." in k}


def make_pack(state: dict, *, base_path, base_pack, lora: dict, step: int, ev: dict,
              defaults: dict, offsets: dict | None = None, retarget: dict | None = None,
              data: str = "", args: dict | None = None, motion_clamp: float = 0.0,
              extra: dict | None = None) -> dict:
    pack = {
        "type": PACK_TYPE, "version": PACK_VERSION, "marker": MARKER,
        "state": state, "step": int(step), "eval": ev or {},
        "lora": dict(lora),
        "emotion": {"names": dict(EMOTION_NAMES), "num": NUM_EMOTIONS, "null_idx": NULL_IDX,
                    "map": dict(EMOTION_MAP)},
        "base": {"path": str(base_path), "sha256": file_sha256(base_path) if base_path and Path(base_path).exists() else None,
                 "step": base_pack.get("step"), "cfg": dict(base_pack["cfg"]),
                 "audio_features": {k: v for k, v in (base_pack.get("audio_features") or {}).items() if k != "pad"}},
        "defaults": dict(defaults),
        "motion_clamp": float(motion_clamp),
        "offsets": offsets or {}, "retarget": retarget or {},
        "data": str(data), "args": args or {}, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    pack.update(extra or {})
    return pack


def load_emotion_pack(path) -> dict:
    pack = torch.load(str(path), map_location="cpu", weights_only=False)
    if pack.get("type") != PACK_TYPE:
        raise SystemExit(f"{path} is not a Qwen emotion adapter pack (type={pack.get('type')!r}); "
                         "train it with notebooks/05b_train_emotion_lora.ipynb")
    return pack


def load_emotion_student(base_path, emotion_path, device="cpu", merge: bool = True,
                         check_base: bool = True, verbose: bool = True,
                         motion_clamp: float | None = None):
    """Runtime / evaluation loader: base adapter -> EmotionMotionStudent -> LoRA -> trained
    emotion weights -> (merged) -> device, eval, frozen. Returns (model, cfg, base_pack, epack).

    `motion_clamp` overrides the pack's stored clamp (None = use the pack's value, 0 = off).
    The clamp bounds the NORMALIZED motion handed to the renderer; when the raw motion is
    already inside the renderer-safe range (test_emotion 9a / diagnose_emotion) it only clips
    emotional peaks, so callers may raise or disable it for a preview / experiment."""
    base_pack = load_base_pack(base_path)
    epack = load_emotion_pack(emotion_path)
    want = (epack.get("base") or {}).get("sha256")
    if check_base and want:
        have = file_sha256(base_path)
        if have != want:
            warnings.warn(f"emotion adapter {Path(emotion_path).name} was trained on base adapter "
                          f"sha256 {want[:12]}, but {Path(base_path).name} is {have[:12]}: the LoRA deltas "
                          "may not fit this base (retrain the emotion adapter on this base)")
    model = build_from_base(base_pack)
    lo = epack["lora"]
    apply_emotion_lora(model, rank=int(lo["rank"]), alpha=float(lo["alpha"]), dropout=0.0, verbose=False,
                       targets=lo.get("targets"))
    missing, unexpected = model.load_state_dict(epack["state"], strict=False)
    miss = [k for k in missing if k.startswith("emotion.") or ".lora_" in k]
    if miss or unexpected:
        raise SystemExit(f"emotion adapter does not fit: missing={miss[:5]} unexpected={list(unexpected)[:5]}")
    n = merge_lora(model) if merge else 0
    model = model.to(device).float().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    d = epack.get("defaults") or {}
    stored_clamp = float(epack.get("motion_clamp") or 0.0)
    clamp = stored_clamp if motion_clamp is None else max(0.0, float(motion_clamp))
    model.set_runtime(emotion=d.get("emotion", "none"), cfg_scale=d.get("cfg_scale", 1.0),
                      strength=d.get("strength", 1.0),
                      clamp=clamp)
    if verbose:
        clamp_txt = ""
        if stored_clamp or clamp:
            clamp_txt = f" | motion_clamp {clamp:g}"
            if motion_clamp is not None and clamp != stored_clamp:
                clamp_txt += f" (override of the pack's {stored_clamp:g})"
        print(f"[emotion] adapter {Path(emotion_path).name}: step {epack.get('step')} | LoRA r={lo['rank']} "
              f"a={lo['alpha']} ({'merged ' + str(n) + ' layers' if merge else 'unmerged'}) | defaults {d}"
              + clamp_txt,
              flush=True)
    return model, model.cfg, base_pack, epack


def offset_table(model_or_pack, kind: str = "peak", gains=None) -> torch.Tensor:
    """[7,32] expression-offset table (raw avatar motion units) x optional per-emotion gains."""
    if isinstance(model_or_pack, dict):
        offs = (model_or_pack.get("offsets") or {}).get(kind)
        t = torch.as_tensor(offs).float() if offs is not None else torch.zeros(NULL_IDX + 1, 32)
    else:
        buf = model_or_pack.emotion.latent_offsets if kind == "peak" else model_or_pack.emotion.latent_offsets_mean
        t = buf.detach().float().cpu().clone()
    if gains is not None:
        g = torch.ones(t.shape[0])
        g[: len(gains)] = torch.as_tensor(list(gains), dtype=torch.float32)
        t = t * g[:, None]
    return t


OFFSET_EASE = 0.15          # per 80 ms step (time constant ~0.5 s); the engine uses the same value


def eased_offset(target: torch.Tensor, n_steps: int, alpha: float = OFFSET_EASE) -> torch.Tensor:
    """target [E,32] -> [E, 2*n_steps, 32]: the display offset as the live engine shows it, easing in from
    zero (cur <- (1-alpha)*cur + alpha*target once per 80 ms step, 2 frames per step). Previews use this
    so what they show is what streams: no pop at the start of a clip."""
    t = target.float()
    cur = torch.zeros_like(t)
    out = []
    for _ in range(int(n_steps)):
        cur = cur * (1.0 - alpha) + t * alpha
        out.append(cur)
    return torch.stack(out, 1).repeat_interleave(2, dim=1)


def config_dict(cfg) -> dict:
    return dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else dict(cfg)
