"""Emotion-aware runtime renderer: gated, two-stage distillation of the DistilledRenderer (QWEN_EMOTION_V4).

The Qwen service draws frames with the DistilledRenderer (student/renderer.py: 32-d raw motion + blink
phase -> low-res residual on a constant base frame of THE avatar), not with IMTalker's IMTRenderer.
renderer_narrow.pt was distilled on near-neutral talking motion, so it flattens emotional motion into a
faint whole-frame change. This script re-distils it from the avatar-fine-tuned IMTRenderer (the teacher,
notebook 05a stage A) over EMOTIONAL motion:

  --stage early   B1: bank = real retargeted emotion clips + the ORIGINAL adapter's talking motion +
                  strength ramps + (<= 15 %) synthetic peak offsets. Needs no emotion LoRA. Starts from
                  renderer_narrow.pt. Used by the LoRA evaluation (notebook 05b) and as B2's init.
  --stage final   B2: the same plus the REAL output of the trained emotion LoRA, built through the exact
                  runtime path (guidance -> clamp -> motion gain -> denorm -> eased display offset),
                  incl. crossfades between the original and the emotional run of the same clip.
                  Starts from the B1 renderer. Result = the renderer to stream with.

Teacher = IMTRenderer + the avatar's ref.jpeg + blink composite (the inference path). Student = same cfg /
pack format as renderer_narrow.pt (drop-in: AVATAR_RENDERER=...). The student's motion_mean / motion_std /
base_frame buffers are FROZEN at the original renderer's values (asserted at start and before export): its
input space and avatar identity cannot drift. Everything is one avatar; the teacher and the student always
draw the same ref.jpeg.

Loss (PersonaPlex weights): L1 + 10 VGG + 100 face-VGG (eyes + mouth + 1.5 x brows/forehead) + 5 face-L1
+ a TEMPORAL-PAIR loss: the student's frame-to-frame change must equal the teacher's (face mask). It
compares changes with changes, so natural expressive movement is reproduced (not damped) and only
extra student-only flicker is penalised; the gate checks the energy ratio to prove it.

Gates (qwen_avatar.renderer_gate): expression transfer / shape per region, teacher visibility, neutral
talking quality + identity vs the ORIGINAL narrow renderer, frame-to-frame spikes / flicker / energy.
Every evaluation is gated; the best checkpoint is chosen among passing ones. If the final gate fails the
script writes <out>/gate.json with the failing checks and their cause, does NOT write the stage's
renderer file, and exits with code 3: the next stage must not start.

Resumable: <out>/latest_state.pt (model, EMA, optimiser, step, RNG states), per-evaluation packs,
eval_history.json, gate.json.

    python -m qwen_avatar.train_emotion_renderer --stage early --emotion_data <data> --base final.pt \
        --orig weights/renderer_narrow.pt --init weights/renderer_narrow.pt --teacher renderer_avatar_ft.ckpt \
        --ref weights/ref.jpeg --blink weights/blink_motion.pt --require_gate <renderer_ft>/teacher_gate.json \
        --out <work>/renderer_early
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_NILOYS = Path(__file__).resolve().parent.parent
if str(_NILOYS) not in sys.path:
    sys.path.insert(0, str(_NILOYS))
_ROOT = _NILOYS.parent.parent                               # project root
_IMT = _NILOYS.parent / "imtalker"

from qwen_avatar import renderer_gate as RG                                          # noqa: E402
from qwen_avatar.dataset import atomic_write_text                                   # noqa: E402
from qwen_avatar.emotion import NULL_IDX, NUM_EMOTIONS, eased_offset, offset_table   # noqa: E402
from qwen_avatar.monitor import Log, fmt_s, gpu_line                                 # noqa: E402
from qwen_avatar.train import atomic_torch_save                                      # noqa: E402

MARKER = "QWEN_EMOTION_V4"
CAT_NAMES = ["data", "gen", "base", "transition", "offset"]
STAGE_WEIGHTS = {"early": "0.40,0,0.30,0.15,0.15", "final": "0.25,0.30,0.20,0.15,0.10"}
EXIT_GATE_FAILED = 3


# ---------------------------------------------------------------- teacher (unchanged inference path)

def _imt_path(imtalker_dir):
    for p in (str(imtalker_dir), str(Path(imtalker_dir) / "renderer")):
        if p not in sys.path:
            sys.path.insert(0, p)


# ---------------------------------------------------------------- teacher

def _motion_from_payload(payload, dim=32):
    if torch.is_tensor(payload):
        m = payload
    elif isinstance(payload, dict):
        m = None
        for k in ("motion", "motion_latents", "latents", "full_motion", "pred_motion", "x"):
            if torch.is_tensor(payload.get(k)):
                m = payload[k]
                break
        if m is None:
            m = next(v for v in payload.values() if torch.is_tensor(v) and v.ndim >= 2 and v.shape[-1] == dim)
    else:
        raise TypeError(f"unsupported blink payload {type(payload)}")
    m = m.detach().float().cpu()
    if m.ndim == 3 and m.shape[0] == 1:
        m = m[0]
    return m


def _eye_mask(h, w, device, cy=0.405, rx=0.145, ry=0.070, feather=0.10, xs=(0.36, 0.64)):
    """The runtime teacher's soft eye ellipses (imtalker_native_passthrough._make_eye_mask)."""
    yy = torch.linspace(0.0, 1.0, h, device=device).view(1, 1, h, 1)
    xx = torch.linspace(0.0, 1.0, w, device=device).view(1, 1, 1, w)
    mask = torch.zeros(1, 1, h, w, device=device)
    for cx in xs:
        d = ((xx - cx) / rx).square() + ((yy - cy) / ry).square()
        mask = torch.maximum(mask, ((1.0 + feather) - d).clamp(0.0, feather) / feather)
    return mask.clamp(0, 1)


def blink_composite(cur, blink, mask, open_map, mode):
    """Blink composite on ONE feature level of the renderer's motion maps.

    cur / blink [B,C,H,W]: the maps of the current motion / of the blink phase; open_map [1,C,H,W]: the eyes-open
    phase of the blink loop; mask [1,1,H,W]: the soft eye ellipses (0..1).

      replace  blink * mask + cur * (1 - mask)       the runtime's ORIGINAL composite. Inside the ellipses the NEUTRAL
                                                     blink latent overwrites whatever the emotion drew there. The
                                                     ellipse reaches the neutral brow position (y ~ 0.36 of the frame),
                                                     so a raised brow (surprise, happy) is drawn TWICE (the raised one
                                                     outside the mask, a neutral one inside) and every emotion's eyes
                                                     (wide, squinting, drooping) are replaced by neutral open eyes.
      delta    cur + mask * (blink - open_map)       only the eyelid deformation of the blink is added to the current
                                                     eyes; with the eyes open (blink == open_map) it returns cur exactly.
    """
    if mode == "replace":
        return blink * mask + cur * (1 - mask)
    return cur + mask * (blink - open_map)


class Teacher:
    """IMTRenderer on the avatar reference, with the runtime blink composite."""

    def __init__(self, ckpt, ref, blink, device, imtalker_dir=_IMT, blink_mode="delta", tone_fix=False):
        """tone_fix: add ONE constant per-channel colour offset to every rendered frame so that the motion latent of
        ref.jpeg draws ref.jpeg's own mean colour. The stage A fine-tune can drift the global colour of the avatar
        (v3: -11 / 255 on every channel, with identical face geometry); the narrow students are gated against the
        ORIGINAL narrow renderer, which keeps ref.jpeg's colours, so they must not be distilled towards the drift."""
        _imt_path(imtalker_dir)
        self.tone = torch.zeros(1, 3, 1, 1, device=device)
        from PIL import Image
        import torchvision.transforms as T
        from renderer.models import IMTRenderer
        gen = IMTRenderer(Namespace(swin_res_threshold=128, num_heads=8, window_size=8))
        ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        raw = ck.get("state_dict", ck.get("model", ck))
        sd = {k.replace("gen.", "", 1).replace("model.", "", 1): v for k, v in raw.items()
              if not k.startswith("disc.")}
        miss, _unexp = gen.load_state_dict(sd, strict=False)
        if len(miss) > 10:
            raise SystemExit(f"{ckpt}: {len(miss)} renderer weights missing -- not an IMTalker renderer checkpoint")
        self.gen = gen.to(device).eval()
        for p in self.gen.parameters():
            p.requires_grad_(False)
        self.device = device
        img = Image.open(ref).convert("RGB").resize((512, 512), Image.LANCZOS)
        self.ref = T.ToTensor()(img).unsqueeze(0).to(device)
        with torch.no_grad():
            self.f_r, self.g_r = self.gen.dense_feature_encoder(self.ref)
            self.ref_x = self.gen.latent_token_encoder(self.ref)
            self.m_r = self.gen.latent_token_decoder(self.gen.adapt(self.ref_x, self.g_r))
        self.blink_mode = blink_mode if blink else "none"
        self.blink_len = 0
        self.blink_maps = self.eye_masks = self.open_maps = None
        if blink and blink_mode != "none":
            bm = _motion_from_payload(torch.load(str(blink), map_location="cpu", weights_only=False))
            parts = None
            with torch.no_grad():
                for s in range(0, bm.shape[0], 16):
                    sub = bm[s:s + 16].to(device)
                    maps = self.gen.latent_token_decoder(self.gen.adapt(sub, self.g_r.expand(sub.shape[0], -1)))
                    parts = [[] for _ in maps] if parts is None else parts
                    for i, mp in enumerate(maps):
                        parts[i].append(mp.half())          # 367 x 6 levels: fp16 halves ~6 GB
            self.blink_maps = [torch.cat(p) for p in parts]
            self.eye_masks = [_eye_mask(m.shape[-2], m.shape[-1], device) for m in self.blink_maps]
            self.blink_len = int(bm.shape[0])
            # "eyes open" phase: blink latent closest to the median blink latent
            self.open_idx = int((bm - bm.median(0).values).norm(dim=-1).argmin())
            self.open_maps = [m[self.open_idx:self.open_idx + 1].float() for m in self.blink_maps]
            act = torch.stack([(bm[t] - bm[self.open_idx]).norm() for t in range(bm.shape[0])])
            self.blink_active = (act > act.max() * 0.15).nonzero().flatten().tolist()
        self.tone_fix = bool(tone_fix)
        if self.tone_fix:
            with torch.no_grad():                    # eyes-open neutral frame of ref.jpeg's own latent (no blink phase)
                img = self.render(self.ref_x.reshape(1, 32).float())
                self.tone = (self.ref - img).mean(dim=(2, 3), keepdim=True)
            print("[teacher] tone fix: ref.jpeg latent drawn by the teacher is off by RGB "
                  f"{[round(-float(v) * 255, 1) for v in self.tone.flatten()]} (0-255); "
                  "a constant offset removes it from every teacher frame", flush=True)

    @torch.no_grad()
    def render(self, motion, phase=None):
        """motion [B,32] raw, phase [B] long -> [B,3,512,512] in [0,1]."""
        B = motion.shape[0]
        g = self.gen
        m_c = g.latent_token_decoder(g.adapt(motion.to(self.device, torch.float32), self.g_r.expand(B, -1)))
        if self.blink_maps is not None and phase is not None:
            idx = phase.to(self.device).long() % self.blink_len
            comp = []
            for cur, bl, mk, op in zip(m_c, self.blink_maps, self.eye_masks, self.open_maps):
                comp.append(blink_composite(cur, bl.index_select(0, idx).float(), mk, op, self.blink_mode))
            m_c = tuple(comp)
        m_r = tuple(m.expand(B, -1, -1, -1) for m in self.m_r)
        f_r = [f.expand(B, -1, -1, -1) for f in self.f_r]
        return (g.decode(m_c, m_r, f_r).float() + self.tone).clamp(0, 1)


# ---------------------------------------------------------------- face regions (PersonaPlex mask)

def _down_bool(m):
    """[512,512] float -> bool [256,256]."""
    t = torch.from_numpy(np.ascontiguousarray(m, dtype=np.float32))[None, None]
    return (F.avg_pool2d(t, 2)[0, 0] > 0.5).numpy()


def face_mask(ref_path, teacher, probe_motions, upper_weight=1.5, device="cuda", log=print, lower_weight=0.0,
              mouth_weight=1.0):
    """-> (weight [1,1,512,512], regions {face, brows, eyes, mouth: bool [256,256]}, landmarks | None).
    weight = eyes + mouth + upper_weight x brows/glabella/forehead from ref.jpeg landmarks (the PersonaPlex
    mask) + lower_weight x the rest of nose-to-chin (open mouth / teeth / chin; 0 = the original mask); without
    face_alignment: the pixels that move across the motion bank (face region only). The gate REGIONS never
    change with lower_weight: only the training weights do."""
    try:
        import cv2                                                    # noqa: F401
        import face_alignment
        from train_renderer_avatar import clip_masks                   # ported PersonaPlex masks
        img = np.asarray(__import__("PIL.Image", fromlist=["Image"]).open(ref_path).convert("RGB").resize((512, 512)))
        lm_type = getattr(face_alignment.LandmarksType, "TWO_D", None) or face_alignment.LandmarksType._2D
        fa = face_alignment.FaceAlignment(lm_type, device=str(device), flip_input=False)
        res = fa.get_landmarks(img)
        if not res:
            raise RuntimeError("no face found in the reference")
        lm = np.asarray(res[0], np.float32)[:68, :2] / 512.0
        eye, mouth, upper = clip_masks(lm)
        m = np.clip(eye + mouth, 0, 1) + upper_weight * upper * (1 - np.clip(eye, 0, 1))
        if mouth_weight != 1.0:                       # the lips themselves (outside the eye ellipses) count more
            m = m + (mouth_weight - 1.0) * np.clip(mouth, 0, 1) * (1 - np.clip(eye, 0, 1))
        if lower_weight > 0:
            from train_renderer_avatar import lower_face_mask
            m = m + lower_weight * lower_face_mask(lm) * (1 - np.clip(mouth, 0, 1)) * (1 - np.clip(m, 0, 1))
        e_, mo_, up_ = _down_bool(eye[..., 0]), _down_bool(mouth[..., 0]), _down_bool(upper[..., 0])
        regions = {"brows": up_ & ~e_, "eyes": e_, "mouth": mo_, "face": e_ | mo_ | up_}
        log(f"face mask from ref landmarks (eyes+mouth+{upper_weight}x brows/forehead), coverage "
            f"{float((m > 0).mean()):.3f}; regions " + ", ".join(f"{k}={int(v.sum())}px" for k, v in regions.items()))
        return torch.from_numpy(m).permute(2, 0, 1)[None].float().to(device), regions, lm.tolist()
    except Exception as e:                                             # noqa: BLE001
        log(f"landmark mask unavailable ({e!r}); using the data-driven motion-variance mask (face region only; "
            "per-region gates are skipped)")
    idx = torch.randperm(probe_motions.shape[0])[:96]
    frames = torch.cat([teacher.render(probe_motions[idx[i:i + 16]].to(device)) for i in range(0, len(idx), 16)])
    sd = frames.std(0).mean(0)
    m = (sd > torch.quantile(sd.flatten().float(), 0.92)).float()[None, None]
    m = F.max_pool2d(m, 15, 1, 7)
    log(f"variance face mask coverage {float(m.mean()):.3f}")
    return m, {"face": _down_bool(m[0, 0].cpu().numpy())}, None


# ---------------------------------------------------------------- motion bank

def smoothstep_ramp(n, t0, d):
    t = ((torch.arange(n).float() - t0) / max(d, 1)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def bank_hash(args, stage):
    """Identifies everything the bank depends on, so a resumed run never mixes banks."""
    h = hashlib.sha256()
    data = Path(args.emotion_data)
    h.update((data / "index.json").read_bytes())
    for k in ("gen_clips", "gen_cfgs", "n_trans", "seed", "default_offset", "p_offset_gen"):
        h.update(f"{k}={getattr(args, k, None)};".encode())
    # the TRAINING RECIPE is part of the identity too (it does not change the bank's motion, but it must stop a
    # resume of a student that was trained against a different teacher composite / loss mask: it would otherwise
    # find step == steps and silently train nothing)
    for k in ("blink_mode", "lower_face_weight", "mouth_face_weight", "upper_face_weight"):
        h.update(f"recipe_{k}={getattr(args, k, None)};".encode())
    h.update(stage.encode())
    for f in (args.base, args.emotion_pack if stage == "final" else ""):
        if f:
            h.update(Path(f).name.encode() + str(Path(f).stat().st_size).encode())
    if stage == "final" and args.emotion_pack:
        # the bank is built from the pack's RUNTIME defaults (display offset, motion clamp); two packs that differ only in
        # these numbers have the same name and size, so they must be told apart here or a stale bank would be reused
        from qwen_avatar.emotion import load_emotion_pack
        ep = load_emotion_pack(args.emotion_pack)
        h.update(f"pack_offset={(ep.get('defaults') or {}).get('offset')};pack_clamp={ep.get('motion_clamp')};"
                 f"pack_step={ep.get('step')};".encode())
        # the LoRA weights themselves: two packs of the same name / size / step (e.g. a re-selected one) must not share a bank
        sd = ep.get("state") or {}
        h.update(("weights=" + ",".join(f"{k}:{float(v.double().sum()):.6g}" for k, v in sorted(sd.items())
                                         if hasattr(v, "double"))).encode())
    return h.hexdigest()[:16]


class BankBuilder:
    """Collects raw-motion sequences per category. Everything is RAW avatar motion at 25 fps, the exact
    space the renderer receives (the students' own motion_mean / motion_std normalise it internally)."""

    def __init__(self):
        self.seqs = {c: {"m": [], "emo": [], "val": [], "name": []} for c in range(len(CAT_NAMES))}

    def add(self, cat, m, emo, val, name):
        s = self.seqs[cat]
        s["m"].append(torch.as_tensor(m).float().reshape(-1, 32).contiguous())
        s["emo"].append(int(emo))
        s["val"].append(bool(val))
        s["name"].append(name)

    def pool(self, cat, emotional, min_len=80):        # >= the 75-frame crossfade window
        s = self.seqs[cat]
        return [(cat, i) for i in range(len(s["m"])) if ((s["emo"][i] not in (0, NULL_IDX)) == emotional)
                and not s["val"][i] and s["m"][i].shape[0] >= min_len]

    def counts(self):
        return {CAT_NAMES[c]: sum(m.shape[0] for m, v in zip(s["m"], s["val"]) if not v)
                for c, s in self.seqs.items()}


@torch.no_grad()
def build_bank(args, device, log, stage):
    """The motion bank for `stage`. Categories: data (real retargeted clips), gen (the REAL LoRA output
    through the runtime path; final stage only), base (the original adapter = neutral talking),
    transition (crossfades neutral <-> emotional, strength variation), offset (synthetic eased peak
    offsets on talking motion, a small share)."""
    from qwen_avatar.emotion import build_from_base, load_emotion_student
    from qwen_avatar.emotion_data import load_index
    from qwen_avatar.emotion_preview import apply_gain
    from qwen_avatar.features import stack_context
    from qwen_avatar.train_emotion import free_run_ids
    data = Path(args.emotion_data)
    index = load_index(data)
    clips = index["clips"]
    rng = random.Random(args.seed)
    B = BankBuilder()
    for c in clips:
        B.add(0, np.load(data / f"{c['name']}.motion.npy"), c["emotion"], c["val"], c["name"])
    neu = [B.seqs[0]["m"][i] for i in range(len(clips)) if clips[i]["emotion"] == 0 and not clips[i]["val"]]
    mu_n = torch.cat(neu).mean(0) if neu else torch.cat(B.seqs[0]["m"]).mean(0)
    log(f"bank: {len(clips)} real retargeted clips ({sum(m.shape[0] for m in B.seqs[0]['m'])} frames); "
        f"neutral mean norm {float(mu_n.norm()):.2f} from {len(neu)} neutral clips")

    base_pack = torch.load(args.base, map_location="cpu", weights_only=False)
    af = base_pack["audio_features"]
    k, L = int(af["context"]), int(af["lookahead"])
    pad = torch.tensor(af["pad"], dtype=torch.float32, device=device)
    gain = float(base_pack.get("suggested_gain", 1.0))
    model_b = build_from_base(base_pack).to(device).eval()
    model_e = None
    if stage == "final":
        model_e, _c, _bp, epack = load_emotion_student(args.base, args.emotion_pack, device, verbose=False)
        offsets = offset_table(model_e)                      # exactly what the engine adds (model buffer)
        dflt = float((epack.get("defaults") or {}).get("offset", args.default_offset))
        log(f"final stage: LoRA pack step {epack.get('step')}, display offset {dflt:g}")
    else:
        offsets = torch.as_tensor((index.get("offsets") or {}).get("peak")).float()
        dflt = float(args.default_offset)
    if tuple(offsets.shape) != (7, 32):
        raise SystemExit(f"the expression offsets must be a [7,32] table, got {tuple(offsets.shape)}")
    cfgs = [float(x) for x in args.gen_cfgs.split(",")]
    sel = clips if args.gen_clips <= 0 else rng.sample(clips, min(args.gen_clips, len(clips)))
    t0, n_gen = time.time(), 0

    def run(model, group, e, cfg):
        xs = []
        for c in group:
            f = torch.from_numpy(np.load(data / f"{c['name']}.feats.npy", mmap_mode="r")[0].astype(np.float32)).to(device)
            xs.append(stack_context(f, k, pad))
        fr = free_run_ids(model, xs, [e] * len(xs), device, cfg=cfg)
        # runtime path: guidance + clamp (inside the model) -> motion gain -> denorm; drop L warm-up steps
        return [model.denorm_motion(apply_gain(f[None].to(device), gain))[0].reshape(-1, 32).cpu()[2 * L:] for f in fr]

    for c0 in range(0, len(sel), 32):
        group = sel[c0:c0 + 32]
        for c, raw in zip(group, run(model_b, group, NULL_IDX, 1.0)):          # the ORIGINAL adapter = talking
            B.add(2, raw, NULL_IDX, c["val"], c["name"])
            n_gen += raw.shape[0]
        if model_e is not None:
            for e in range(1, NUM_EMOTIONS):
                cfg = rng.choice(cfgs)
                for c, raw in zip(group, run(model_e, group, e, cfg)):         # the REAL LoRA output
                    if rng.random() < args.p_offset_gen:                       # + the runtime's eased offset
                        tgt = (dflt * rng.uniform(0.7, 1.2) * offsets[e])[None]
                        raw = raw + eased_offset(tgt, raw.shape[0] // 2 + 1)[0, :raw.shape[0]]
                    B.add(1, raw, e, c["val"], c["name"])
                    n_gen += raw.shape[0]
    log(f"bank: {n_gen} generated frames ({len(sel)} clips, cfgs {cfgs}) in {fmt_s(time.time() - t0)}")
    del model_e, model_b

    base_ids = [i for i in range(len(B.seqs[2]["m"])) if not B.seqs[2]["val"][i]]
    for i in rng.sample(base_ids, min(len(base_ids), args.n_offset_bank)):    # synthetic offsets, eased in
        e = rng.randint(1, NUM_EMOTIONS - 1)
        m = B.seqs[2]["m"][i]
        ramp = eased_offset((rng.uniform(0.3, 1.5) * offsets[e])[None], m.shape[0] // 2 + 1)[0, :m.shape[0]]
        B.add(4, m + ramp, e, False, B.seqs[2]["name"][i])

    A_pool = B.pool(2, False) + B.pool(0, False)                               # neutral talking
    E_pool = B.pool(0, True) + (B.pool(1, True) * 2 if stage == "final" else [])
    W = 75
    for _ in range(args.n_trans if (A_pool and E_pool) else 0):
        (ca, ia), (cb, ib) = rng.choice(A_pool), rng.choice(E_pool)
        A, Em = B.seqs[ca]["m"][ia], B.seqs[cb]["m"][ib]
        a0, b0 = rng.randint(0, A.shape[0] - W), rng.randint(0, Em.shape[0] - W)
        A, Em = A[a0:a0 + W], Em[b0:b0 + W]
        if rng.random() < 0.4:                                                 # strength variation
            Em = mu_n + rng.uniform(0.5, 1.3) * (Em - mu_n)
        w = smoothstep_ramp(W, rng.randint(6, 30), rng.randint(8, 37))[:, None]  # 0.3-1.5 s at 25 fps
        if rng.random() < 0.5:
            w = 1 - w
        B.add(3, (1 - w) * A + w * Em, B.seqs[cb]["emo"][ib], False, f"trans_{ca}{cb}")

    tr = torch.cat([m for c in B.seqs for m, v in zip(B.seqs[c]["m"], B.seqs[c]["val"]) if not v])
    lo, hi = tr.min(0).values, tr.max(0).values
    margin = 0.10 * (hi - lo)
    log("bank train frames per category: " + json.dumps(B.counts()))
    return {"seqs": B.seqs, "mu_n": mu_n, "offsets": offsets, "default_offset": dflt, "range_lo": lo - margin,
            "range_hi": hi + margin, "gain": gain, "hash": bank_hash(args, stage), "stage": stage}


# ---------------------------------------------------------------- student + evaluation

def load_student_renderer(path, device):
    from student.renderer import build as build_renderer
    pack = torch.load(str(path), map_location="cpu", weights_only=False)
    D = build_renderer(**pack["cfg"])
    D.load_state_dict(pack["model"])
    return D.to(device).float(), pack


def init_pack_peek(path):
    """The renderer pack's metadata without building the model (blink mode of the previous stage)."""
    return torch.load(str(path), map_location="cpu", weights_only=False)


FROZEN = ("motion_mean", "motion_std", "base_frame")


def frozen_state(D):
    return {k: getattr(D, k).detach().cpu().clone() for k in FROZEN}


def assert_frozen(D, ref, where):
    """The student's input normalisation and the avatar's base frame must stay EXACTLY the original
    renderer's (the runtime feeds RAW motion; identity = base_frame)."""
    for k in FROZEN:
        if not torch.equal(getattr(D, k).detach().cpu(), ref[k]):
            raise SystemExit(f"{where}: the student's `{k}` differs from the original renderer's. The input "
                             "space / avatar identity must not change; this checkpoint is not compatible.")


def down(x):
    return F.avg_pool2d(x, 2)


@torch.no_grad()
def render_student(D, M, PH, guard=None, device="cuda", chunk=16):
    """M [N,32] raw, PH [N] -> [N,3,256,256] fp16 (cpu). guard = (lo, hi) raw range clamp as the runtime applies."""
    use_ph = D.blink_emb is not None
    out = []
    for i in range(0, M.shape[0], chunk):
        m = M[i:i + chunk].to(device, torch.float32)
        if guard is not None:
            m = torch.max(torch.min(m, guard[1].to(device)), guard[0].to(device))
        ph = PH[i:i + chunk].to(device) if use_ph else None
        out.append(down(D(m, ph).float().clamp(0, 1)).half().cpu())
    return torch.cat(out)


@torch.no_grad()
def render_teacher(teacher, M, PH, device="cuda", chunk=8):
    out = []
    for i in range(0, M.shape[0], chunk):
        out.append(down(teacher.render(M[i:i + chunk].to(device), PH[i:i + chunk].to(device))).half().cpu())
    return torch.cat(out)


def make_eval_set(bank, blink_len, open_ph, n_per=16, win=16, seed=1234):
    """Fixed evaluation motions (val clips where they exist). Returns M [N,32], PH [N], idx for
    renderer_gate.evaluate_frames. Sets: data (real expressions, vs the neutral mean), offset (talking +
    the full peak offset, vs the same talking without it), gen (the real LoRA output vs the original
    adapter on the same clip; final stage), windows data/base/transition/gen for the temporal metrics."""
    rng = random.Random(seed)
    S, mu_n, offs, dflt = bank["seqs"], bank["mu_n"], bank["offsets"], bank["default_offset"]
    M, PH = [], []
    n_ph = max(blink_len, 1)

    def push(m, ph=None):
        a = sum(x.shape[0] for x in M)
        M.append(m.float())
        PH.append(torch.full((m.shape[0],), open_ph % n_ph, dtype=torch.long) if ph is None else
                  (ph + torch.arange(m.shape[0])) % n_ph)
        return list(range(a, a + m.shape[0]))

    def seqs(cat, e=None):
        ids = [i for i in range(len(S[cat]["m"])) if (e is None or S[cat]["emo"][i] == e)
               and S[cat]["m"][i].shape[0] >= win + 2]
        val = [i for i in ids if S[cat]["val"][i]]
        return val or ids

    def spaced(m):
        return torch.linspace(0, m.shape[0] - 1, n_per).long()

    idx = {"neutral_ref": push(mu_n[None])[0], "transfer": {"data": {}, "offset": {}, "gen": {}},
           "pair_ref": {"offset": {}, "gen": {}}, "windows": {"data": [], "base": [], "transition": [], "gen": []}}
    base_ids = seqs(2)
    for e in range(1, NUM_EMOTIONS):
        ds = seqs(0, e)
        if ds:
            m = S[0]["m"][rng.choice(ds)]
            idx["transfer"]["data"][e] = push(m[spaced(m)])
            w0 = rng.randint(0, m.shape[0] - win)
            idx["windows"]["data"].append(push(m[w0:w0 + win], rng.randint(0, n_ph - 1)))
        if base_ids:
            m = S[2]["m"][rng.choice(base_ids)]
            sel = m[spaced(m)]
            idx["pair_ref"]["offset"][e] = push(sel)
            idx["transfer"]["offset"][e] = push(sel + dflt * offs[e])
        gs = seqs(1, e)
        if gs:
            gi = rng.choice(gs)
            nm = S[1]["name"][gi]
            bi = next((i for i in range(len(S[2]["m"])) if S[2]["name"][i] == nm), None)
            m = S[1]["m"][gi]
            if bi is not None and S[2]["m"][bi].shape[0] == m.shape[0]:
                sp = spaced(m)
                idx["pair_ref"]["gen"][e] = push(S[2]["m"][bi][sp])
                idx["transfer"]["gen"][e] = push(m[sp])
                w0 = rng.randint(0, m.shape[0] - win)
                idx["windows"]["gen"].append(push(m[w0:w0 + win], rng.randint(0, n_ph - 1)))
    for _ in range(4):
        if base_ids:
            m = S[2]["m"][rng.choice(base_ids)]
            w0 = rng.randint(0, m.shape[0] - win)
            idx["windows"]["base"].append(push(m[w0:w0 + win], rng.randint(0, n_ph - 1)))
    d_all = [i for e in range(1, NUM_EMOTIONS) for i in seqs(0, e)]
    for _ in range(4):
        if base_ids and d_all:
            a, b = S[2]["m"][rng.choice(base_ids)], S[0]["m"][rng.choice(d_all)]
            a0, b0 = rng.randint(0, a.shape[0] - win), rng.randint(0, b.shape[0] - win)
            w = smoothstep_ramp(win, 3, win - 6)[:, None]
            idx["windows"]["transition"].append(push((1 - w) * a[a0:a0 + win] + w * b[b0:b0 + win],
                                                     rng.randint(0, n_ph - 1)))
    idx["transfer"] = {k: v for k, v in idx["transfer"].items() if v}
    idx["pair_ref"] = {k: v for k, v in idx["pair_ref"].items() if v}
    idx["windows"] = {k: v for k, v in idx["windows"].items() if v}
    return torch.cat(M), torch.cat(PH), idx


class Sampler:
    """Draws CONSECUTIVE frame pairs (t, t+1) from the bank's sequences: the pair gives the temporal-pair
    loss its (student change, teacher change) target and keeps every sample a real trajectory piece
    (real emotional clips, the real LoRA output, talking motion, crossfades) -- never an interpolation
    of two unrelated poses. Real emotional clips also get a random strength 0.6-1.3 around the avatar's
    neutral mean (appropriate motion-strength variation)."""

    def __init__(self, bank, cw, blink_len, active, p_blink, p_strength, device):
        self.S, self.mu_n = bank["seqs"], bank["mu_n"]
        self.tr = {c: [i for i in range(len(s["m"])) if not s["val"][i] and s["m"][i].shape[0] >= 3]
                   for c, s in self.S.items()}
        w = torch.tensor([cw[c] if self.tr[c] else 0.0 for c in range(len(CAT_NAMES))])
        if float(w.sum()) <= 0:
            raise SystemExit("the motion bank has no trainable sequences")
        self.cw = w / w.sum()
        self.blink_len, self.active = blink_len, active
        self.p_blink, self.p_strength = p_blink, p_strength

    def batch(self, n):
        cats = torch.multinomial(self.cw, n, replacement=True).tolist()
        M, PH, C = [], [], []
        for c in cats:
            i = random.choice(self.tr[c])
            m = self.S[c]["m"][i]
            t = random.randint(0, m.shape[0] - 2)
            p = m[t:t + 2]
            if c == 0 and random.random() < self.p_strength:
                p = self.mu_n + random.uniform(0.6, 1.3) * (p - self.mu_n)
            M.append(p)
            C.append(c)
            if self.blink_len > 0:
                a = random.choice(self.active) if (self.active and random.random() < self.p_blink) \
                    else random.randrange(self.blink_len)
                PH.append(torch.tensor([a, a + 1]) % self.blink_len)
        return torch.cat(M), (torch.cat(PH) if PH else None), C


def distill_loss(pred, tgt, mask, vgg, a, n_pairs, anchor_w):
    """pred / tgt [2n + 1, 3, 512, 512]: n consecutive pairs (frames 2k, 2k+1) + the ref.jpeg anchor (last).
    L1 + 10 VGG + 100 face-VGG + 5 face-L1 (PersonaPlex weights) + temporal-pair + identity anchor."""
    mb = mask.expand(pred.shape[0], -1, -1, -1)
    l1 = F.l1_loss(pred, tgt)
    l1f = ((pred - tgt).abs() * mb).sum() / (mb.sum() * 3).clamp_min(1.0)
    vall, vface = vgg(pred, tgt, mb)
    p, t = pred[:2 * n_pairs], tgt[:2 * n_pairs]
    ds, dt = p[1::2] - p[0::2], t[1::2] - t[0::2]               # frame-to-frame change of student / teacher
    mp = mask.expand(n_pairs, -1, -1, -1)
    ltmp = ((ds - dt).abs() * mp).sum() / (mp.sum() * 3).clamp_min(1.0)
    lanc = F.l1_loss(pred[-1:], tgt[-1:])
    loss = (a.loss_l1 * l1 + a.loss_vgg_all * vall + a.loss_vgg_face * vface + a.loss_l1_face * l1f +
            a.loss_temporal * ltmp + anchor_w * lanc)
    return loss, {"l1": l1, "l1_face": l1f, "vgg": vall, "vgg_face": vface, "temporal": ltmp, "anchor": lanc}


@torch.no_grad()
def identity_l1(D, ref_x, ref_img, open_ph, guard, device):
    """Neutral anchor: the motion latent OF ref.jpeg drawn by the student vs ref.jpeg itself (0-255 L1,
    256 px). The same number for the original narrow renderer is the identity baseline."""
    m = ref_x.to(device).float().reshape(1, 32)
    ph = torch.tensor([open_ph], device=device) if D.blink_emb is not None else None
    if guard is not None:
        m = torch.max(torch.min(m, guard[1].to(device)), guard[0].to(device))
    img = down(D(m, ph).float().clamp(0, 1))
    return float((img - down(ref_img.to(device))).abs().mean()) * 255.0


class Evaluator:
    """Evaluation set + cached teacher / original-narrow frames. One evaluate() = the full metric set."""

    def __init__(self, bank, teacher, orig, regions, args, blink_len, open_ph, device, out, log):
        self.regions, self.device, self.args = regions, device, args
        self.O = None
        self.M, self.PH, self.idx = make_eval_set(bank, blink_len, open_ph, n_per=args.eval_frames,
                                                  win=args.eval_window)
        self.guard = (bank["range_lo"], bank["range_hi"])
        tone = getattr(teacher, "tone", None)                     # the teacher's colour correction is part of the cache key
        key = (f"{bank['hash']}|{Path(args.teacher).stat().st_size}|{teacher.blink_mode}|{self.M.shape[0]}|"
               f"tone={[round(float(v), 4) for v in tone.flatten()] if tone is not None else None}")
        cache = Path(out) / "eval_cache.pt"
        c = torch.load(cache, map_location="cpu", weights_only=False) if cache.exists() else {}
        if c.get("key") == key:
            self.T = c["T"]
            log(f"evaluation cache: {self.M.shape[0]} teacher frames reused")
        else:
            t0 = time.time()
            self.T = render_teacher(teacher, self.M, self.PH, device)
            torch.save({"key": key, "T": self.T}, cache)
            log(f"evaluation set: {self.M.shape[0]} motions, teacher frames rendered in {fmt_s(time.time() - t0)}")
        self.ref_x, self.ref_img, self.open_ph = teacher.ref_x.detach().cpu(), teacher.ref.detach().cpu(), open_ph
        self.O = render_student(orig, self.M, self.PH, self.guard, device)      # the ORIGINAL narrow renderer
        self.orig_metrics = None

    def baseline(self, orig):
        """Metrics of the original narrow renderer on the same frames = the neutral-quality / identity
        reference of every gate. Its own vs_orig is undefined (it IS the original)."""
        m, _ = self.metrics(orig)
        m["vs_orig"] = None
        self.orig_metrics = m
        return m

    def metrics(self, D):
        D.eval()
        S = render_student(D, self.M, self.PH, self.guard, self.device)
        m = RG.evaluate_frames(S.float().numpy(), self.T.float().numpy(), self.idx, self.regions)
        m["identity"] = {"student_l1": identity_l1(D, self.ref_x, self.ref_img, self.open_ph, self.guard, self.device)}
        if getattr(self, "O", None) is not None and "base" in self.idx["windows"]:
            flat = np.concatenate([np.asarray(w) for w in self.idx["windows"]["base"]])
            m["vs_orig"] = RG.psnr_np(S[flat].float().numpy(), self.O[flat].float().numpy())
        # where the expression change sits: concentration inside the face regions (diffuse global warp ~1)
        m["localization"] = {}
        nref = self.idx["neutral_ref"]
        for sname, per in self.idx["transfer"].items():
            for e, ids in per.items():
                ref = S[self.idx["pair_ref"][sname][e]] if (sname in self.idx.get("pair_ref", {}) and
                                                            e in self.idx["pair_ref"][sname]) else S[nref][None]
                ch = (S[ids].float() - ref.float()).numpy()
                m["localization"][f"{sname}/{e}"] = RG.localization(ch, self.regions["face"])
        return m, S


# ---------------------------------------------------------------- blink mode

@torch.no_grad()
def pick_blink_mode(teacher, orig, bank, device, log, out):
    """--blink_mode auto: renderer_narrow learned the teacher's blink as a composite. Which composite
    ('replace' = the original runtime teacher, 'delta' = blink added on the current eyes) does the ORIGINAL
    narrow renderer reproduce better on neutral talking motion at active blink phases, in the eye region?
    That is the one that keeps today's neutral blinking intact. Decision cached in <out>/blink_mode.json."""
    cache = Path(out) / "blink_mode.json"
    if cache.exists():
        mode = json.loads(cache.read_text())["mode"]
        log(f"blink mode (cached): {mode}")
        return mode
    blink_len = int(getattr(orig.cfg, "blink_len", 0) or 0)
    act = list(getattr(teacher, "blink_active", []) or [])
    ms = [m for m, v in zip(bank["seqs"][2]["m"], bank["seqs"][2]["val"]) if not v and m.shape[0] >= 40] or \
        [m for m in bank["seqs"][0]["m"] if m.shape[0] >= 40]
    if not (blink_len and act and ms):
        log("blink mode: no blink data -> delta")
        return "delta"
    rng = random.Random(7)
    M = torch.stack([rng.choice(ms)[rng.randrange(0, 30)] for _ in range(24)])
    PH = torch.tensor([act[i * max(1, len(act) // 24) % len(act)] % blink_len for i in range(24)])
    eye = torch.from_numpy(_eye_mask(256, 256, "cpu")[0, 0].numpy() > 0.5)
    o = render_student(orig, M, PH, None, device)
    score = {}
    for mode in ("replace", "delta"):
        teacher.blink_mode = mode
        t = render_teacher(teacher, M, PH, device)
        d = (o.float() - t.float())[:, :, eye]
        score[mode] = float((10 * torch.log10(1.0 / d.pow(2).mean((1, 2)).clamp_min(1e-10))).mean())
    mode = max(score, key=score.get)
    log(f"blink mode auto: original narrow vs teacher in the eye region at blink phases: "
        + ", ".join(f"{k} {v:.2f} dB" for k, v in score.items()) + f" -> {mode}")
    atomic_write_text(cache, json.dumps({"mode": mode, "psnr_eye_db": score}))
    return mode


# ---------------------------------------------------------------- main

def require_gates(paths, log, strict=True):
    """Every listed gate json must exist and have pass == true, else stop with the actual failing checks.
    strict=False (smoke tests only): a missing / failed prerequisite is logged, not fatal."""
    for p in [x for x in str(paths).split(",") if x.strip()]:
        p = Path(p.strip())
        if not p.exists():
            msg = (f"prerequisite missing: {p}. The previous stage has not finished or has not been gated; "
                   "run it first (its gate must pass before this stage may start).")
            if strict:
                raise SystemExit(msg)
            log("SMOKE: " + msg)
            continue
        g = json.loads(p.read_text())
        if not g.get("pass"):
            fails = [c for c in g.get("checks", []) if not c.get("ok", True)] or g.get("failures", [])
            log(f"prerequisite {p} did NOT pass; failing checks:")
            for c in fails[:25]:
                log(f"   FAIL {c.get('name')}  value={c.get('value')}  limit={c.get('limit')}")
            if strict:
                raise SystemExit(f"prerequisite gate {p} failed: fix that stage (see its causes) instead of continuing.")
            log("SMOKE: continuing although the prerequisite gate failed")
            continue
        log(f"prerequisite gate passed: {p}")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["early", "final"])
    ap.add_argument("--emotion_data", required=True, help="output of qwen_avatar.emotion_data")
    ap.add_argument("--base", required=True, help="base Qwen audio adapter (final.pt)")
    ap.add_argument("--emotion_pack", default="", help="trained emotion LoRA pack (required for --stage final)")
    ap.add_argument("--orig", required=True, help="the ORIGINAL renderer_narrow.pt: frozen input space, identity and the "
                    "neutral-quality baseline of every gate")
    ap.add_argument("--init", required=True, help="student init: renderer_narrow.pt (early) | the early-stage result (final)")
    ap.add_argument("--teacher", required=True, help="IMTRenderer ckpt: the stage A fine-tune (renderer_avatar_ft.ckpt)")
    ap.add_argument("--ref", required=True, help="the avatar image (weights/ref.jpeg): reference of teacher AND student")
    ap.add_argument("--blink", default="", help="weights/blink_motion.pt ('' = no blink)")
    ap.add_argument("--blink_mode", default="delta", choices=["auto", "delta", "replace", "none"],
                    help="delta (default): the blink's eyelid deformation is ADDED to the current eyes, so an emotion's "
                         "brows / eyes stay as drawn. replace: the neutral blink latent overwrites the eye ellipses "
                         "(the 05c v1 / rerun teachers drew a second, neutral eyebrow with it). auto: whichever the "
                         "ORIGINAL narrow renderer reproduces best on neutral talking (that is 'replace')")
    ap.add_argument("--teacher_tone_fix", type=int, default=1,
                    help="1 = remove the stage A teacher's global colour drift of ref.jpeg (constant per-channel offset on "
                         "every teacher frame) so the students keep the avatar's colours like the original narrow renderer")
    ap.add_argument("--require_gate", default="", help="comma list of gate jsons that must have passed")
    ap.add_argument("--imtalker_dir", default=str(_IMT))
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen_clips", type=int, default=600, help="clips through the adapters for the bank (0 = all)")
    ap.add_argument("--gen_cfgs", default="1.0,1.5,2.0,3.0", help="guidance values of the LoRA output in the bank")
    ap.add_argument("--p_offset_gen", type=float, default=0.5, help="share of LoRA clips shown with the eased display offset")
    ap.add_argument("--default_offset", type=float, default=1.0)
    ap.add_argument("--n_trans", type=int, default=600, help="neutral <-> emotion crossfade sequences")
    ap.add_argument("--n_offset_bank", type=int, default=150, help="synthetic offset sequences (kept a small share)")
    ap.add_argument("--cat_weights", default="", help="sampling mass data,gen,base,transition,offset (default per stage)")
    ap.add_argument("--p_blink", type=float, default=0.25)
    ap.add_argument("--p_strength", type=float, default=0.4, help="random strength 0.6-1.3 on real emotional clips")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=6, help="consecutive FRAME PAIRS per step (+ 1 identity anchor)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min_lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--loss_l1", type=float, default=1.0)
    ap.add_argument("--loss_vgg_all", type=float, default=10.0)
    ap.add_argument("--loss_vgg_face", type=float, default=100.0)
    ap.add_argument("--loss_l1_face", type=float, default=5.0)
    ap.add_argument("--loss_temporal", type=float, default=5.0, help="temporal-pair loss (student change == teacher change)")
    ap.add_argument("--anchor_weight", type=float, default=5.0, help="identity anchor: motion of ref.jpeg -> ref.jpeg")
    ap.add_argument("--upper_face_weight", type=float, default=1.5)
    ap.add_argument("--lower_face_weight", type=float, default=3.0,
                    help="face-loss weight of the nose-to-chin area outside the closed-lip mask (open mouth, teeth, "
                         "chin); 0 = the previous mask. Changes only the training weights, never the gate regions")
    ap.add_argument("--mouth_face_weight", type=float, default=2.0,
                    help="face-loss weight of the lips themselves (1 = the previous mask). Measured on the 05c rerun: "
                         "the mouth / jaw is the region where the final renderer is furthest from its teacher")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--eval_frames", type=int, default=16, help="frames per emotion in the evaluation set")
    ap.add_argument("--eval_window", type=int, default=16, help="consecutive frames per temporal window")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rebuild_bank", action="store_true")
    ap.add_argument("--restart", action="store_true", help="ignore latest_state.pt (do not resume)")
    ap.add_argument("--no_gate_exit", action="store_true", help="smoke tests only: exit 0 even if the gate fails")
    a = ap.parse_args()
    if a.stage == "final" and not a.emotion_pack:
        raise SystemExit("--stage final needs --emotion_pack (the trained LoRA)")
    if not a.cat_weights:
        a.cat_weights = STAGE_WEIGHTS[a.stage]
    return a


def save_eval_png(path, ev, S, bank_ids):
    """teacher | student | original narrow for one mid-clip frame of every emotion (the 'data' set)."""
    try:                                      # a preview image must never be able to stop a training run
        import torchvision
        rows = []
        for e, ids in sorted(ev.idx["transfer"].get("data", {}).items()):
            i = ids[len(ids) // 2]
            rows.append(torch.cat([ev.T[i], S[i], ev.O[i]], 2).float())
        if rows:
            torchvision.utils.save_image(torch.stack(rows), str(path), nrow=1)
    except Exception as ex:                   # noqa: BLE001
        print(f"[emo-renderer] preview image skipped: {ex!r}", flush=True)


def main():
    a = parse_args()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device(a.device if (torch.cuda.is_available() or a.device == "cpu") else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    out = Path(a.out)
    (out / "eval").mkdir(parents=True, exist_ok=True)
    (out / "packs").mkdir(exist_ok=True)
    log = Log(str(out / "train.log"), prefix="[emo-renderer] ")
    _imt_path(a.imtalker_dir)
    log(f"stage {a.stage} ({MARKER}) -> {out}")
    require_gates(a.require_gate, log, strict=not a.no_gate_exit)

    # ---- bank (cached; a resumed run must use the SAME bank)
    bank_path = out / "bank.pt"
    want = bank_hash(a, a.stage)
    bank = torch.load(bank_path, map_location="cpu", weights_only=False) if (bank_path.exists() and not a.rebuild_bank) else None
    if bank is not None and bank.get("hash") != want:
        raise SystemExit(f"{bank_path} was built from different inputs (hash {bank.get('hash')} != {want}): the data, "
                         "LoRA pack or bank options changed. Use --rebuild_bank (and --restart) or a new --out.")
    if bank is None:
        bank = build_bank(a, device, log, a.stage)
        torch.save(bank, bank_path)
    else:
        log(f"motion bank from {bank_path} (hash {want})")

    # ---- models: one avatar, one reference image for teacher and student
    teacher = Teacher(a.teacher, a.ref, a.blink or None, device, a.imtalker_dir,
                      "delta" if a.blink_mode == "auto" else a.blink_mode, tone_fix=bool(a.teacher_tone_fix))
    orig, orig_pack = load_student_renderer(a.orig, device)
    if a.blink_mode == "auto" and teacher.blink_maps is not None:
        inherited = (init_pack_peek(a.init).get("emotion_renderer") or {}).get("blink_mode")
        if inherited in ("delta", "replace"):          # B2 keeps the composite B1 was gated with
            teacher.blink_mode = inherited
            log(f"blink mode inherited from {Path(a.init).name}: {inherited}")
        else:
            teacher.blink_mode = pick_blink_mode(teacher, orig, bank, device, log, out)
    elif teacher.blink_maps is not None:
        prev = (init_pack_peek(a.init).get("emotion_renderer") or {}).get("blink_mode")
        log(f"blink mode {teacher.blink_mode} (set explicitly)"
            + (f"; the init {Path(a.init).name} was trained with '{prev}' -- the student re-fits to the new teacher frames"
               if prev and prev != teacher.blink_mode else ""))
    D, init_pack = load_student_renderer(a.init, device)
    frozen = frozen_state(orig)
    assert_frozen(D, frozen, f"--init {a.init}")
    blink_len = int(getattr(D.cfg, "blink_len", 0) or 0)
    open_ph = int(getattr(teacher, "open_idx", 0)) % max(blink_len, 1)
    log(f"teacher {Path(a.teacher).name} (blink {teacher.blink_mode}, loop {teacher.blink_len}) | student init "
        f"{Path(a.init).name} params={D.num_params():,} blink_len={blink_len} | frozen: {', '.join(FROZEN)}")
    probe = torch.cat([m for m, v in zip(bank["seqs"][0]["m"], bank["seqs"][0]["val"]) if not v])
    mask, regions, ref_lm = face_mask(a.ref, teacher, probe, a.upper_face_weight, device, log,
                                      lower_weight=a.lower_face_weight, mouth_weight=a.mouth_face_weight)
    guard = (bank["range_lo"], bank["range_hi"])
    log(f"range guard (raw motion, train range + 10 %): |lo| max {float(guard[0].abs().max()):.1f}, "
        f"hi max {float(guard[1].max()):.1f}")

    ev = Evaluator(bank, teacher, orig, regions, a, blink_len, open_ph, device, out, log)
    base_m = ev.baseline(orig)
    init_m, S0 = ev.metrics(D)
    init_m["vs_orig"] = RG.psnr_np(S0[np.concatenate(ev.idx["windows"]["base"])].float().numpy(),
                                   ev.O[np.concatenate(ev.idx["windows"]["base"])].float().numpy()) \
        if "base" in ev.idx["windows"] else None
    tsets = ("data", "offset") + (("gen",) if a.stage == "final" else ())
    g0 = RG.check_gate(base_m, base_m, transfer_sets=tsets, stage="baseline(original narrow)")
    log(RG.format_gate(g0, "BASELINE original renderer_narrow vs teacher (its transfer/visibility failures are the problem)"))
    if str(Path(a.init).resolve()) != str(Path(a.orig).resolve()):
        gi = RG.check_gate(init_m, base_m, transfer_sets=tsets, stage="init")
        log(RG.format_gate(gi, f"INIT {Path(a.init).name} (the start of this stage)"))
    atomic_write_text(out / "baseline.json", json.dumps({"metrics": base_m, "gate": g0}, indent=1, default=float))
    save_eval_png(out / "eval" / "step_000000_init.png", ev, S0, None)

    # ---- training state
    D.train()
    opt = torch.optim.Adam([p for p in D.parameters() if p.requires_grad], lr=a.lr, betas=(0.9, 0.99))
    ema = copy.deepcopy(D).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    cw = [float(x) for x in a.cat_weights.split(",")]
    sampler = Sampler(bank, cw, blink_len, getattr(teacher, "blink_active", []), a.p_blink, a.p_strength, device)
    _patch = __import__("train_renderer_avatar")._patch_torchvision_vgg
    _patch()
    from vgg19_mask import VGGLoss_mask
    vgg = VGGLoss_mask(device=str(device))
    for p in vgg.parameters():
        p.requires_grad_(False)
    ref_x = teacher.ref_x.detach().float().reshape(1, 32).to(device)
    step, t0, tl = 0, time.time(), time.time()
    best_pass, best_any = None, None
    hist = {"stage": a.stage, "bank": want, "evals": []}

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        t = (s - a.warmup) / max(1, a.steps - a.warmup)
        return a.min_lr + (a.lr - a.min_lr) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    st_path = out / "latest_state.pt"
    if st_path.exists() and not a.restart:
        st = torch.load(st_path, map_location="cpu", weights_only=False)
        if st.get("bank") != want:
            raise SystemExit(f"{st_path} belongs to a different bank ({st.get('bank')} != {want}); use --restart")
        D.load_state_dict(st["D"]); ema.load_state_dict(st["ema"]); opt.load_state_dict(st["opt"])
        step, hist, best_pass, best_any = int(st["step"]), st["hist"], st.get("best_pass"), st.get("best_any")
        torch.set_rng_state(st["rng_torch"]); random.setstate(st["rng_py"]); np.random.set_state(st["rng_np"])
        if device.type == "cuda" and st.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(st["rng_cuda"])
        assert_frozen(D, frozen, "resumed state")
        log(f"resumed from {st_path} at step {step}")

    # ---- training loop
    acc, nacc = {}, 0
    D.train()
    while step < a.steps:
        for gr in opt.param_groups:
            gr["lr"] = lr_at(step)
        M, PH, _cats = sampler.batch(a.batch)
        M = torch.cat([M.to(device), ref_x])                              # + the identity anchor: motion of ref.jpeg
        phs = None
        if blink_len > 0:
            phs = torch.cat([PH.to(device), torch.tensor([open_ph], device=device)])
        Mg = torch.max(torch.min(M, guard[1].to(device)), guard[0].to(device))     # the runtime's range guard
        tgt = teacher.render(Mg, phs)                                      # the SAME guarded motion for both
        pred = D(Mg, phs)
        loss, parts = distill_loss(pred, tgt, mask, vgg, a, a.batch, a.anchor_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(D.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            for pe, pd in zip(ema.parameters(), D.parameters()):
                pe.mul_(d).add_(pd.detach(), alpha=1 - d)
        step += 1
        for k_, v_ in (("loss", loss), ("gn", gn), *parts.items()):
            acc[k_] = acc.get(k_, 0.0) + float(v_.detach())
        nacc += 1
        if step % a.log_every == 0:
            sps = a.log_every / max(time.time() - tl, 1e-6)
            tl = time.time()
            log(f"step {step}/{a.steps} " + " ".join(f"{k_}={v_ / nacc:.4f}" for k_, v_ in acc.items()) +
                f" lr={opt.param_groups[0]['lr']:.2e} {sps:.2f} it/s ETA {fmt_s((a.steps - step) / max(sps, 1e-6))}")
            acc, nacc = {}, 0
            if step % (a.log_every * 20) == 0:
                log(gpu_line())
        if step % a.eval_every == 0 or step == a.steps:
            m, S = ev.metrics(ema)
            flat = np.concatenate([np.asarray(w) for w in ev.idx["windows"]["base"]]) if "base" in ev.idx["windows"] else None
            m["vs_orig"] = RG.psnr_np(S[flat].float().numpy(), ev.O[flat].float().numpy()) if flat is not None else None
            g = RG.check_gate(m, base_m, transfer_sets=tsets, stage=a.stage)
            score = RG.selection_score(m, tsets)
            assert_frozen(ema, frozen, f"step {step}")
            log(RG.format_gate(g, f"eval step {step} (EMA)") + f"\n   selection score {score:.4f}; localization " +
                json.dumps({k_: round(v_, 2) for k_, v_ in m["localization"].items()}))
            hist["evals"].append({"step": step, "pass": g["pass"], "score": score, "n_fail": len(g["failures"]),
                                  "failures": [c["name"] for c in g["failures"]], "psnr": m["psnr"],
                                  "identity": m["identity"], "vs_orig": m["vs_orig"]})
            pk = {"cfg": init_pack["cfg"], "model": {k_: v_.detach().cpu() for k_, v_ in ema.state_dict().items()},
                  "step": step, "val_psnr": float(m["psnr"].get("data", {}).get("full", float("nan"))),
                  "emotion_renderer": {"marker": MARKER, "stage": a.stage, "teacher": str(a.teacher), "ref": str(a.ref),
                                       "blink_mode": teacher.blink_mode, "teacher_tone_fix": teacher.tone_fix,
                                       "orig": str(a.orig), "init": str(a.init),
                                       "emotion_pack": str(a.emotion_pack), "bank": want, "gate_pass": g["pass"],
                                       "score": score, "ref_landmarks": ref_lm, "frozen": list(FROZEN),
                                       "range_guard": [guard[0].tolist(), guard[1].tolist()]}}
            atomic_torch_save(pk, out / "packs" / f"step{step:06d}.pt")
            atomic_torch_save(pk, out / "last.pt")
            if g["pass"] and (best_pass is None or score > best_pass["score"]):
                best_pass = {"step": step, "score": score}
                atomic_torch_save(pk, out / "best_pass.pt")
                atomic_write_text(out / "best_gate.json", json.dumps(g, indent=1, default=float))
            if best_any is None or score > best_any["score"]:
                best_any = {"step": step, "score": score}
                atomic_torch_save(pk, out / "best_any.pt")
                atomic_write_text(out / "best_any_gate.json", json.dumps(g, indent=1, default=float))
            save_eval_png(out / "eval" / f"step_{step:06d}.png", ev, S, None)
            atomic_write_text(out / "eval_history.json", json.dumps(hist, indent=1, default=float))
            atomic_torch_save({"D": D.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                               "bank": want, "hist": hist, "best_pass": best_pass, "best_any": best_any,
                               "rng_torch": torch.get_rng_state(), "rng_py": random.getstate(),
                               "rng_np": np.random.get_state(),
                               "rng_cuda": torch.cuda.get_rng_state() if device.type == "cuda" else None},
                              st_path)
            D.train()

    # ---- finish: the stage's renderer file is written ONLY if a gated checkpoint exists
    info = {"stage": a.stage, "steps": step, "bank": want, "time_s": time.time() - t0, "best_pass": best_pass,
            "best_any": best_any, "baseline_gate_pass": g0["pass"]}
    if best_pass is not None:
        final_name = "renderer_early.pt" if a.stage == "early" else "renderer_emotion_final.pt"
        shutil.copyfile(out / "best_pass.pt", out / final_name)
        shutil.copyfile(out / "best_gate.json", out / "gate.json")
        info.update({"renderer": str(out / final_name), "gate": "PASS"})
        atomic_write_text(out / "renderer_info.json", json.dumps(info, indent=1, default=float))
        log(f"GATE PASSED at step {best_pass['step']}: {out / final_name}")
        return 0
    if not (out / "best_any_gate.json").exists():
        raise SystemExit("no evaluation ran (steps < eval_every?)")
    gj = json.loads((out / "best_any_gate.json").read_text())
    gj["pass"] = False
    atomic_write_text(out / "gate.json", json.dumps(gj, indent=1, default=float))
    info.update({"gate": "FAIL", "renderer": None})
    atomic_write_text(out / "renderer_info.json", json.dumps(info, indent=1, default=float))
    if a.no_gate_exit:                       # SMOKE TEST ONLY: lets the next notebook be exercised end to end
        final_name = "renderer_early.pt" if a.stage == "early" else "renderer_emotion_final.pt"
        shutil.copyfile(out / "best_any.pt", out / final_name)
        log(f"SMOKE (--no_gate_exit): gate FAILED but {out / final_name} was written UNGATED (pack gate_pass=false). "
            "It must never be streamed or validated as a result.")
    else:
        log("GATE FAILED: no evaluation passed every check, so NO renderer file was written for this stage. The best "
            f"attempt (step {best_any['step']}) is in {out / 'best_any.pt'} for diagnosis only.")
    log(RG.format_gate(gj, "best attempt: failing checks and their causes"))
    return 0 if a.no_gate_exit else EXIT_GATE_FAILED


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
