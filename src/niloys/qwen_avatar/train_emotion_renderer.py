"""Emotion-aware runtime renderer: re-distil the DistilledRenderer over emotional motion (QWEN_EMOTION_V1).

Why this is needed. The Qwen service does not run IMTalker's IMTRenderer; it runs the DistilledRenderer
(student/renderer.py: 32-d motion + blink phase -> low-res residual on a constant base frame of the
avatar). renderer_narrow.pt was distilled from IMTRenderer(ref.jpeg) on the ORIGINAL adapter's motion
distribution -- talking, near-neutral faces. Emotion motion (brow raise / furrow, squint, mouth corners,
wide eyes) lies outside that distribution, so the narrow renderer cannot draw it, the same failure
PersonaPlex's renderer fine-tune fixed for IMTRenderer (train_renderer_avatar.ipynb).

What this does (stage B of notebooks/06_train_emotion_renderer.ipynb):
  teacher = IMTRenderer + ref.jpeg + blink composite, exactly the inference path
            adapt -> latent_token_decoder -> [blink] -> decode(m_c, m_r, f_r);
            optionally the avatar-fine-tuned IMTRenderer from stage A (renderer_avatar_ft.ckpt, the
            PersonaPlex RENDERER_FT_V1 recipe: brows / forehead in the face loss)
  student = DistilledRenderer initialised from renderer_narrow.pt (same cfg, same pack format ->
            drop-in for the service: AVATAR_RENDERER=renderer_emotion.pt)
  motions = a bank in the avatar's motion space
            * the emotion dataset, retargeted (qwen_avatar.emotion_data)       -> real expressions
            * the trained emotion adapter on that audio, every label, guidance 1-2.5 (+ display
              offsets)                                                          -> what the runtime emits
            * the original adapter (label none)                                -> keeps today's quality
            + interpolation between motions
  loss    = L1 + 10 VGG + 100 masked-face VGG (PersonaPlex weights; face = eyes + mouth +
            1.5 x brows/glabella/forehead from ref.jpeg landmarks, or a data-driven variance mask)
            + 5 masked-face L1; EMA; best by held-out PSNR

Blink. renderer_narrow learned the teacher's blink composite (blink maps REPLACE the eye region).
That replacement also erases emotional eye changes (surprise wide eyes, angry squint), so
--blink_mode delta (default) adds the blink deformation to the CURRENT eye maps instead
(cur + mask * (blink_t - blink_open)); --blink_mode replace reproduces the original exactly.

    python -m qwen_avatar.train_emotion_renderer --emotion_data /workspace/qwen_emotion_data \
        --base weights/adapter/final.pt --emotion_pack runs/emotion_v1/emotion_adapter.pt \
        --init weights/renderer_narrow.pt --teacher weights/renderer.ckpt --ref weights/ref.jpeg \
        --blink weights/blink_motion.pt --out runs/emotion_renderer
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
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

from qwen_avatar.dataset import atomic_write_text                                   # noqa: E402
from qwen_avatar.emotion import EMOTION_NAMES, NULL_IDX, NUM_EMOTIONS                # noqa: E402
from qwen_avatar.monitor import Log, fmt_s, gpu_line                                 # noqa: E402
from qwen_avatar.train import atomic_torch_save                                      # noqa: E402

CAT_NAMES = ["data", "emotion_gen", "base"]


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


class Teacher:
    """IMTRenderer on the avatar reference, with the runtime blink composite."""

    def __init__(self, ckpt, ref, blink, device, imtalker_dir=_IMT, blink_mode="delta"):
        _imt_path(imtalker_dir)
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
                b = bl.index_select(0, idx).float()
                if self.blink_mode == "replace":
                    comp.append(b * mk + cur * (1 - mk))
                else:                                  # delta: blink deformation on the current eyes
                    comp.append(cur + mk * (b - op))
            m_c = tuple(comp)
        m_r = tuple(m.expand(B, -1, -1, -1) for m in self.m_r)
        f_r = [f.expand(B, -1, -1, -1) for f in self.f_r]
        return g.decode(m_c, m_r, f_r).float().clamp(0, 1)


# ---------------------------------------------------------------- masks

def face_mask(ref_path, teacher: Teacher, bank_motions, upper_weight=1.5, device="cuda", log=print):
    """[1,1,512,512]: eyes + mouth + upper_weight x brows/forehead from ref.jpeg landmarks (the
    PersonaPlex mask); without face_alignment: the pixels that move across the motion bank."""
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
        log(f"face mask from ref landmarks (eyes+mouth+{upper_weight}x brows/forehead), "
            f"coverage {float((m > 0).mean()):.3f}")
        return torch.from_numpy(m).permute(2, 0, 1)[None].float().to(device), lm.tolist()
    except Exception as e:                                             # noqa: BLE001
        log(f"landmark mask unavailable ({e!r}); using the data-driven motion-variance mask")
    idx = torch.randperm(bank_motions.shape[0])[:96]
    frames = torch.cat([teacher.render(bank_motions[idx[i:i + 16]].to(device)) for i in range(0, len(idx), 16)])
    sd = frames.std(0).mean(0)                                         # [512,512]
    thr = torch.quantile(sd.flatten().float(), 0.92)
    m = (sd > thr).float()[None, None]
    m = F.max_pool2d(m, 15, 1, 7)                                      # dilate
    log(f"variance face mask coverage {float(m.mean()):.3f}")
    return m, None


# ---------------------------------------------------------------- motion bank

@torch.no_grad()
def build_bank(args, device, log):
    """-> dict(train=(motions [N,32], cat [N], emo [N]), val=(...), offsets [7,32])."""
    from qwen_avatar.emotion_data import load_index
    from qwen_avatar.features import stack_context
    data = Path(args.emotion_data)
    index = load_index(data)
    clips = index["clips"]
    out = {"train": ([], [], []), "val": ([], [], [])}

    def add(split, m, cat, emo):
        m = torch.as_tensor(m).float().reshape(-1, 32)
        out[split][0].append(m)
        out[split][1].append(torch.full((m.shape[0],), cat, dtype=torch.long))
        out[split][2].append(torch.full((m.shape[0],), emo, dtype=torch.long))

    for c in clips:
        add("val" if c["val"] else "train", np.load(data / f"{c['name']}.motion.npy"), 0, c["emotion"])
    log(f"bank: {sum(x.shape[0] for x in out['train'][0])} retargeted data frames from {len(clips)} clips")

    base_pack = torch.load(args.base, map_location="cpu", weights_only=False)
    af = base_pack["audio_features"]
    k, L = int(af["context"]), int(af["lookahead"])
    pad = torch.tensor(af["pad"], dtype=torch.float32, device=device)
    gain = float(base_pack.get("suggested_gain", 1.0))
    from qwen_avatar.emotion_preview import apply_gain
    from qwen_avatar.train_emotion import free_run_ids
    if args.emotion_pack:
        from qwen_avatar.emotion import load_emotion_student
        model, _c, _bp, epack = load_emotion_student(args.base, args.emotion_pack, device, verbose=False)
        offsets = torch.as_tensor((epack.get("offsets") or {}).get("peak") or torch.zeros(7, 32).tolist()).float()
    else:
        from qwen_avatar.emotion import build_from_base
        model = build_from_base(base_pack).to(device).eval()            # untrained == original adapter
        offsets = torch.as_tensor((index.get("offsets") or {}).get("peak") or torch.zeros(7, 32).tolist()).float()
        log("no --emotion_pack: the bank has data + original-adapter motion only")
    rng = random.Random(args.seed)
    sel = clips if args.gen_clips <= 0 else rng.sample(clips, min(args.gen_clips, len(clips)))
    cfgs = [float(x) for x in args.gen_cfgs.split(",")]
    t0 = time.time()
    n_gen = 0
    for c0 in range(0, len(sel), 32):
        group = sel[c0:c0 + 32]
        xs = []
        for c in group:
            f = torch.from_numpy(np.load(data / f"{c['name']}.feats.npy", mmap_mode="r")[0].astype(np.float32)).to(device)
            xs.append(stack_context(f, k, pad))
        runs = [(NULL_IDX, 1.0, 2)]                                   # original adapter -> "base"
        if args.emotion_pack:
            runs += [(e, rng.choice(cfgs), 1) for e in range(NUM_EMOTIONS)]
        for e, cfg, cat in runs:
            fr = free_run_ids(model, xs, [e] * len(xs), device, cfg=cfg)
            for c, f in zip(group, fr):
                raw = model.denorm_motion(apply_gain(f[None].to(device), gain))[0].reshape(-1, 32).cpu()[2 * L:]
                if cat == 1 and rng.random() < args.p_offset_bank and float(offsets[e].norm()) > 0:
                    raw = raw + rng.uniform(0.3, 1.0) * offsets[e]
                add("val" if c["val"] else "train", raw, cat, e)
                n_gen += raw.shape[0]
    log(f"bank: {n_gen} generated frames ({len(sel)} clips, cfgs {cfgs}) in {fmt_s(time.time() - t0)}")
    if args.base_data:
        names = sorted(p.name[:-len(".motion.npy")] for p in Path(args.base_data).glob("*.motion.npy"))
        rng.shuffle(names)
        for nm in names[: args.base_data_sessions]:
            m = np.load(Path(args.base_data) / f"{nm}.motion.npy").reshape(-1, 32)
            add("train", m[:: max(1, args.base_data_stride)], 2, NULL_IDX)
        log(f"bank: + teacher sessions from {args.base_data} ({min(len(names), args.base_data_sessions)})")
    res = {}
    for s in ("train", "val"):
        if out[s][0]:
            res[s] = tuple(torch.cat(x) for x in out[s])
    res["offsets"] = offsets
    del model
    return res


# ---------------------------------------------------------------- training

def load_student_renderer(path, device):
    from student.renderer import build as build_renderer
    pack = torch.load(str(path), map_location="cpu", weights_only=False)
    D = build_renderer(**pack["cfg"])
    D.load_state_dict(pack["model"])
    return D.to(device).float(), pack


def psnr(a, b, mask=None):
    if mask is None:
        mse = (a - b).pow(2).mean((1, 2, 3))
    else:
        w = mask.expand_as(a)
        mse = ((a - b).pow(2) * w).sum((1, 2, 3)) / w.sum((1, 2, 3)).clamp_min(1.0)
    return 10 * torch.log10(1.0 / mse.clamp_min(1e-10))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emotion_data", required=True, help="output of qwen_avatar.emotion_data")
    ap.add_argument("--base", required=True, help="base Qwen audio adapter (final.pt)")
    ap.add_argument("--emotion_pack", default="", help="trained emotion adapter (strongly recommended)")
    ap.add_argument("--init", required=True, help="renderer_narrow.pt (student init + pack format)")
    ap.add_argument("--teacher", required=True, help="IMTRenderer ckpt: renderer.ckpt or renderer_avatar_ft.ckpt")
    ap.add_argument("--ref", required=True, help="the avatar image (weights/ref.jpeg)")
    ap.add_argument("--blink", default="", help="weights/blink_motion.pt ('' = no blink)")
    ap.add_argument("--blink_mode", default="delta", choices=["delta", "replace", "none"])
    ap.add_argument("--imtalker_dir", default=str(_IMT))
    ap.add_argument("--out", default="runs/emotion_renderer")
    ap.add_argument("--base_data", default="", help="optional teacher dataset (sessions *.motion.npy) for more base motion")
    ap.add_argument("--base_data_sessions", type=int, default=200)
    ap.add_argument("--base_data_stride", type=int, default=4)
    ap.add_argument("--gen_clips", type=int, default=600, help="clips run through the emotion adapter (0 = all)")
    ap.add_argument("--gen_cfgs", default="1.0,1.5,2.0,2.5")
    ap.add_argument("--p_offset_bank", type=float, default=0.25, help="generated motion + display offset")
    ap.add_argument("--cat_weights", default="0.35,0.40,0.25", help="sampling mass data,emotion_gen,base")
    ap.add_argument("--p_mix", type=float, default=0.2, help="interpolate two bank motions")
    ap.add_argument("--p_blink", type=float, default=0.25, help="share of samples at an active blink phase")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min_lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--loss_l1", type=float, default=1.0)
    ap.add_argument("--loss_vgg_all", type=float, default=10.0)
    ap.add_argument("--loss_vgg_face", type=float, default=100.0)
    ap.add_argument("--loss_l1_face", type=float, default=5.0)
    ap.add_argument("--upper_face_weight", type=float, default=1.5)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--val_frames", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rebuild_bank", action="store_true")
    ap.add_argument("--restart", action="store_true", help="ignore latest_state.pt (do not resume)")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    device = torch.device(a.device if (torch.cuda.is_available() or a.device == "cpu") else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    out = Path(a.out)
    (out / "eval").mkdir(parents=True, exist_ok=True)
    log = Log(str(out / "train.log"), prefix="[emo-renderer] ")
    _imt_path(a.imtalker_dir)

    # ---- bank
    bank_path = out / "bank.pt"
    if bank_path.exists() and not a.rebuild_bank:
        bank = torch.load(bank_path, map_location="cpu", weights_only=False)
        log(f"motion bank from {bank_path}")
    else:
        bank = build_bank(a, device, log)
        torch.save(bank, bank_path)
    tm, tc, te = bank["train"]
    vm, vc, ve = bank.get("val", bank["train"])
    log("bank train: " + ", ".join(f"{CAT_NAMES[i]}={int((tc == i).sum())}" for i in range(3)) +
        f" | val {vm.shape[0]} frames")

    # ---- models
    teacher = Teacher(a.teacher, a.ref, a.blink or None, device, a.imtalker_dir, a.blink_mode)
    D, init_pack = load_student_renderer(a.init, device)
    blink_len = int(getattr(D.cfg, "blink_len", 0) or 0)
    if teacher.blink_len and blink_len and teacher.blink_len != blink_len:
        log(f"WARNING: blink loop {teacher.blink_len} (blink_motion.pt) != renderer blink_len {blink_len}; "
            "phases are taken modulo the renderer's loop")
    log(f"teacher {Path(a.teacher).name} blink={teacher.blink_mode} loop={teacher.blink_len} | student "
        f"{Path(a.init).name} params={D.num_params():,} blink_len={blink_len} val_psnr(init pack)="
        f"{init_pack.get('val_psnr', float('nan')):.2f}")
    mask, ref_lm = face_mask(a.ref, teacher, tm, a.upper_face_weight, device, log)

    def phases(n, gen=None):
        if blink_len <= 0:
            return None
        ph = torch.randint(0, blink_len, (n,), generator=gen)
        if teacher.blink_maps is not None and teacher.blink_active:
            act = torch.tensor(teacher.blink_active)
            sel = torch.rand(n, generator=gen) < a.p_blink
            ph[sel] = act[torch.randint(0, len(act), (int(sel.sum()),), generator=gen)] % blink_len
        return ph

    # ---- fixed validation set (teacher targets cached)
    g = torch.Generator().manual_seed(1234)
    vsel = []
    for cat in range(3):
        idx = (vc == cat).nonzero().flatten()
        if idx.numel():
            vsel.append(idx[torch.randperm(idx.numel(), generator=g)[: a.val_frames // 3]])
    vsel = torch.cat(vsel)
    v_m, v_cat, v_ph = vm[vsel], vc[vsel], phases(len(vsel), g)
    v_t = torch.cat([teacher.render(v_m[i:i + 8].to(device), None if v_ph is None else v_ph[i:i + 8]).cpu()
                     for i in range(0, len(v_m), 8)])

    @torch.no_grad()
    def evaluate(model, tag):
        model.eval()
        p_all, p_face, cats = [], [], []
        for i in range(0, len(v_m), 8):
            ph = None if v_ph is None else v_ph[i:i + 8].to(device)
            pr = model(v_m[i:i + 8].to(device), ph).float()
            tg = v_t[i:i + 8].to(device)
            p_all.append(psnr(pr, tg).cpu())
            p_face.append(psnr(pr, tg, (mask > 0).float()).cpu())
        p_all, p_face = torch.cat(p_all), torch.cat(p_face)
        r = {"psnr": float(p_all.mean()), "psnr_face": float(p_face.mean())}
        for c in range(3):
            s = v_cat == c
            if bool(s.any()):
                r[f"psnr_{CAT_NAMES[c]}"] = float(p_all[s].mean())
                r[f"psnr_face_{CAT_NAMES[c]}"] = float(p_face[s].mean())
        # visual: teacher | student for 6 frames
        import torchvision
        pick = torch.linspace(0, len(v_m) - 1, 6).long()
        ph = None if v_ph is None else v_ph[pick].to(device)
        pr = model(v_m[pick].to(device), ph).float().cpu().clamp(0, 1)
        rows = torch.cat([F.interpolate(torch.cat([v_t[pick], pr], 3), scale_factor=0.5, mode="bilinear",
                                        align_corners=False)], 0)
        torchvision.utils.save_image(rows, str(out / "eval" / f"{tag}.png"), nrow=1)
        model.train()
        return r

    base_ev = evaluate(D, "step_000000_init")
    log(f"baseline (renderer_narrow vs teacher on the emotion bank): " +
        " ".join(f"{k}={v:.2f}" for k, v in base_ev.items()))
    if base_ev.get("psnr_base", 99) < 28.0:
        log("WARNING: the initial renderer reproduces the teacher's ORIGINAL-adapter frames at < 28 dB: the "
            "teacher (checkpoint / reference / blink mode) is probably not the one renderer_narrow was "
            "distilled from. Check --teacher/--ref, try --blink_mode replace, or continue: the student "
            "is then re-fitted to THIS teacher.")

    # ---- training
    _patch = __import__("train_renderer_avatar")._patch_torchvision_vgg
    _patch()
    from vgg19_mask import VGGLoss_mask
    vgg = VGGLoss_mask(device=str(device))
    for p in vgg.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam([p for p in D.parameters() if p.requires_grad], lr=a.lr, betas=(0.9, 0.99))
    ema = copy.deepcopy(D).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    cw = torch.tensor([float(x) for x in a.cat_weights.split(",")])
    cat_idx = [(tc == i).nonzero().flatten() for i in range(3)]
    cw = torch.tensor([cw[i] if cat_idx[i].numel() else 0.0 for i in range(3)])
    cw = cw / cw.sum()
    best, step, t0, tl = -1.0, 0, time.time(), time.time()
    acc, nacc = {}, 0
    hist = {"baseline": base_ev, "evals": []}

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        t = (s - a.warmup) / max(1, a.steps - a.warmup)
        return a.min_lr + (a.lr - a.min_lr) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    st_path = out / "latest_state.pt"
    if st_path.exists() and not a.restart:
        st = torch.load(st_path, map_location="cpu", weights_only=False)
        D.load_state_dict(st["D"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        step = int(st["step"])
        best = float(st.get("best", best))
        hist = st.get("hist", hist)
        log(f"resumed from {st_path} at step {step} (best PSNR {best:.2f})")

    D.train()
    while step < a.steps:
        for gr in opt.param_groups:
            gr["lr"] = lr_at(step)
        cats = torch.multinomial(cw, a.batch, replacement=True)
        idx = torch.stack([cat_idx[c][torch.randint(0, cat_idx[c].numel(), (1,))][0] for c in cats.tolist()])
        m = tm[idx]
        mix = torch.rand(a.batch) < a.p_mix
        if bool(mix.any()):
            other = tm[torch.randint(0, tm.shape[0], (int(mix.sum()),))]
            u = torch.rand(int(mix.sum()), 1)
            m[mix] = m[mix] + u * (other - m[mix])
        m = m.to(device)
        ph = phases(a.batch)
        ph = None if ph is None else ph.to(device)
        tgt = teacher.render(m, ph)
        pred = D(m, ph)
        l1 = F.l1_loss(pred, tgt)
        mb = mask.expand(a.batch, -1, -1, -1)
        l1f = ((pred - tgt).abs() * mb).sum() / (mb.sum() * 3).clamp_min(1.0)
        vall, vface = vgg(pred, tgt, mb)
        loss = a.loss_l1 * l1 + a.loss_vgg_all * vall + a.loss_vgg_face * vface + a.loss_l1_face * l1f
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(D.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            for pe, pd in zip(ema.parameters(), D.parameters()):
                pe.mul_(d).add_(pd.detach(), alpha=1 - d)
        step += 1
        for k_, v_ in (("loss", loss), ("l1", l1), ("l1_face", l1f), ("vgg", vall), ("vgg_face", vface), ("gn", gn)):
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
            ev = evaluate(ema, f"step_{step:06d}")
            is_best = ev["psnr"] > best
            best = max(best, ev["psnr"])
            hist["evals"].append({"step": step, **ev})
            log(f"eval step {step} (EMA): " + " ".join(f"{k}={v:.2f}" for k, v in ev.items()) +
                (" *best*" if is_best else ""))
            pk = {"cfg": init_pack["cfg"], "model": {k: v.detach().cpu() for k, v in ema.state_dict().items()},
                  "step": step, "val_psnr": ev["psnr"],
                  "emotion_renderer": {"marker": "QWEN_EMOTION_V1", "teacher": str(a.teacher), "ref": str(a.ref),
                                       "blink_mode": teacher.blink_mode, "init": str(a.init),
                                       "emotion_pack": str(a.emotion_pack), "eval": ev, "baseline": base_ev,
                                       "ref_landmarks": ref_lm}}
            atomic_torch_save(pk, out / "last.pt")
            if is_best:
                atomic_torch_save(pk, out / "best.pt")
            atomic_write_text(out / "eval_history.json", json.dumps(hist, indent=1))
            atomic_torch_save({"D": D.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                               "best": best, "hist": hist}, out / "latest_state.pt")
    src = out / "best.pt" if (out / "best.pt").exists() else out / "last.pt"
    import shutil
    shutil.copyfile(src, out / "renderer_emotion.pt")
    pk = torch.load(out / "renderer_emotion.pt", map_location="cpu", weights_only=False)
    info = {"renderer": str(out / "renderer_emotion.pt"), "from": src.name, "step": pk["step"],
            "val_psnr": pk["val_psnr"], "baseline": base_ev, "final": pk["emotion_renderer"]["eval"],
            "time_s": time.time() - t0}
    atomic_write_text(out / "renderer_info.json", json.dumps(info, indent=1))
    log(f"done in {fmt_s(time.time() - t0)}: {out / 'renderer_emotion.pt'} (step {pk['step']}, PSNR "
        f"{base_ev['psnr']:.2f} -> {pk['val_psnr']:.2f} dB on the emotion bank)")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
