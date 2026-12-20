"""
Avatar-specific IMTRenderer fine-tune (RENDERER_FT_V1, ported to qwen-avatar-streaming-v2).

Ported from IMTalker_Personaplex_emotion_train_avatar/train_renderer_avatar.ipynb (R2). Changes for the
Qwen pipeline (notebooks/06_train_emotion_renderer.ipynb, stage A):
  * --test_ref defaults to the Qwen avatar (weights/ref.jpeg) and --p_test_ref to 0.5: the Qwen runtime
    renders exactly ONE identity, so the deployment reference gets a larger share of the pairs
  * --repo_root defaults to this file's IMTalker root (src/imtalker)
  * torchvision >= 0.13: vgg19(pretrained=True) is mapped to weights=IMAGENET1K_V1 (same weights)
The fine-tuned teacher is then distilled into the runtime DistilledRenderer by
qwen_avatar.train_emotion_renderer (stage B) - the Qwen service never runs IMTRenderer itself.

Why: the reconstruction test showed the ORIGINAL renderer loses the sad inner-brow
raise (~33 % kept) and the angry brow furrow (furrow lines below neutral) even when
it is driven by the ground-truth motion latents. renderer/train.py weights the face
loss (x100) only on eye + mouth masks; brows / forehead only get the weak global loss.

What this does:
  * trains EXACTLY the inference path  adapt -> latent_token_decoder -> decode(m_c, m_r, f_r)
  * the motion encoder (latent_token_encoder) stays FROZEN -> the motion latents of the
    emotion dataset, the trained generator / emotion LoRA and the expression offsets stay valid
  * pairs: reference = NEUTRAL avatar frame (or the test reference image), target = emotional
    frame - the inference situation (neutral photo driven into an expression)
  * face loss mask = eyes + mouth + BROWS / GLABELLA / FOREHEAD (new)
  * L1 + VGG (global + face) + PatchGAN (original discriminator weights if present), EMA
  * evaluates the original renderer at step 0, then every --eval_every steps (same clips)
  * exports a drop-in renderer checkpoint: {"state_dict": {"gen.<param>": tensor}}
"""
import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

NAMES = ["neutral", "happy", "sad", "angry", "surprise", "disgust"]


def _patch_torchvision_vgg():
    """vgg19_mask.py calls models.vgg19(pretrained=True); newer torchvision wants weights=."""
    import torchvision.models as tvm
    if getattr(tvm.vgg19, "_qwen_patched", False):
        return
    _orig = tvm.vgg19

    def vgg19(*a, pretrained=None, **k):
        if pretrained and "weights" not in k:
            k["weights"] = tvm.VGG19_Weights.IMAGENET1K_V1
        return _orig(*a, **k)
    vgg19._qwen_patched = True
    tvm.vgg19 = vgg19


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", default=str(Path(__file__).resolve().parent.parent),
                   help="IMTalker root (contains renderer/); default: src/imtalker")
    p.add_argument("--data_dir", required=True, help="output dir of prepare_renderer_data.py")
    p.add_argument("--renderer_ckpt", required=True)
    p.add_argument("--test_ref", default=str(Path(__file__).resolve().parents[3] / "weights" / "ref.jpeg"),
                   help="deployment reference image (the Qwen avatar: weights/ref.jpeg)")
    p.add_argument("--exp_dir", required=True)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lr_disc", type=float, default=2e-5)
    p.add_argument("--gan_weight", type=float, default=0.1)
    p.add_argument("--gan_start", type=int, default=1000, help="no GAN loss before this step")
    p.add_argument("--loss_l1", type=float, default=1.0)
    p.add_argument("--loss_vgg_all", type=float, default=10.0)
    p.add_argument("--loss_vgg_face", type=float, default=100.0)
    p.add_argument("--upper_face_weight", type=float, default=1.5,
                   help="weight of the brow/glabella/forehead region inside the face mask")
    p.add_argument("--p_test_ref", type=float, default=0.5, help="prob. that the reference is --test_ref")
    p.add_argument("--p_emotional", type=float, default=0.75, help="prob. that the target is an emotional frame")
    p.add_argument("--p_same_clip_ref", type=float, default=0.1,
                   help="prob. of the original objective (reference from the same clip) - keeps identity fidelity")
    p.add_argument("--tone_match", type=int, default=1,
                   help="1 = when the reference is --test_ref, shift the target's colour tone (dataset background -> "
                        "ref.jpeg background) so the avatar keeps ref.jpeg's own colours instead of drifting to the "
                        "dataset's (the v2 run drew ref.jpeg ~10/255 darker: gate identity/anchor 6.05 vs limit 4.28)")
    p.add_argument("--p_identity", type=float, default=0.25,
                   help="prob. of the IDENTITY ANCHOR pair: reference = target = --test_ref (the avatar's own motion "
                        "latent must still draw the avatar; without it the neutral anchor drifts and the stage A "
                        "teacher gate fails with identity/anchor)")
    p.add_argument("--train_dense_encoder", type=int, default=0, help="also fine-tune the appearance encoder")
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--save_every", type=int, default=2000)
    p.add_argument("--eval_every", type=int, default=2000)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--keep_last", type=int, default=3)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--eval_only", type=int, default=0)
    p.add_argument("--load_gen", default=None, help="eval_only: renderer ckpt to evaluate")
    p.add_argument("--eval_name", default="eval")
    p.add_argument("--max_eval_clips", type=int, default=2, help="val clips per emotion")
    return p.parse_args(argv)


# ----------------------------------------------------------------------------- masks
def upper_face_mask(lm, size=512, dilate_iters=2):
    """Brows + glabella + forehead from 68-pt landmarks (normalized). [H, W, 1] float32."""
    import cv2
    pts = np.asarray(lm, dtype=np.float32) * size
    brows = pts[17:27]
    eye_y = float(pts[36:48, 1].mean())
    brow_y = float(brows[:, 1].mean())
    h = max(eye_y - brow_y, 8.0)
    up = brows.copy()
    up[:, 1] -= 2.2 * h                       # forehead band above the brows
    poly = np.concatenate([brows, up, pts[27:29]], 0)   # + nose bridge -> glabella (furrow)
    m = np.zeros((size, size), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(poly.astype(np.int32)), 255)
    if dilate_iters:
        m = cv2.dilate(m, np.ones((7, 7), np.uint8), iterations=dilate_iters)
    return (m > 0).astype(np.float32)[..., None]


def lower_face_mask(lm, size=512, dilate_iters=1):
    """Nose base -> chin, jaw corner to jaw corner (68-pt landmarks, normalized). [H, W, 1] float32.
    The eye / mouth masks follow the CLOSED lips of the reference, so an opened mouth, the teeth, the lower lip
    and the chin fall outside them (the stage B narrow renderer lost exactly these pixels on happy / surprise /
    disgust). This region keeps them inside the face loss whatever the mouth does."""
    import cv2
    pts = np.asarray(lm, dtype=np.float32) * size
    poly = np.concatenate([pts[4:13], pts[31:36], pts[48:68]], 0)       # jaw 4..12 + nose base + all lip points
    m = np.zeros((size, size), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(poly.astype(np.int32)), 255)
    if dilate_iters:
        m = cv2.dilate(m, np.ones((7, 7), np.uint8), iterations=dilate_iters)
    return (m > 0).astype(np.float32)[..., None]


def clip_masks(lm, size=512):
    from dataset import create_eye_mouth_mask      # renderer/dataset.py (same masks as renderer/train.py)
    eye, mouth = create_eye_mouth_mask(np.asarray(lm, dtype=np.float32), size, 0, 2, 2)
    upper = upper_face_mask(lm, size)
    return eye, mouth, upper


# ----------------------------------------------------------------------------- data
class PairData(torch.utils.data.Dataset):
    def __init__(self, data_dir, split, args, test_ref_tensor=None, length=10 ** 7):
        from PIL import Image  # noqa
        import torchvision.transforms as T
        self.root = Path(data_dir)
        idx = json.loads((self.root / "index.json").read_text())["clips"]
        self.clips = {k: v for k, v in idx.items() if v["split"] == split and v["frames"]}
        self.neutral = [k for k, v in self.clips.items() if v["emotion"] == 0]
        self.emotional = [k for k, v in self.clips.items() if v["emotion"] != 0]
        self.all_neutral = [k for k, v in idx.items() if v["emotion"] == 0 and v["frames"]]
        self.all_clips = idx
        assert self.all_neutral, "no neutral clips in index.json"
        if split == "train":
            assert self.neutral, "no neutral train clips"
        self.args = args
        self.test_ref = test_ref_tensor
        self.length = length
        self.tf = T.Compose([T.Resize((512, 512)), T.ToTensor()])
        self._mask_cache = {}
        self.tone_shift = None
        if test_ref_tensor is not None and getattr(args, "tone_match", 0):
            self.tone_shift = self._tone_shift()

    @staticmethod
    def _border_tone(x):
        """Median colour [3,1,1] of the flat background (top band + left / right bands) of a [3,H,W] image."""
        h, w = x.shape[1:]
        band = torch.cat([x[:, : h // 32, :].reshape(3, -1), x[:, :, : w // 20].reshape(3, -1),
                          x[:, :, -(w // 20):].reshape(3, -1)], 1)
        return band.median(1).values.view(3, 1, 1)

    def _tone_shift(self):
        """ref.jpeg background colour - dataset background colour ([3,1,1], added to targets drawn from ref.jpeg)."""
        stems = sorted(self.all_neutral)[:: max(1, len(self.all_neutral) // 24)][:24]
        tones = torch.stack([self._border_tone(self.img(s, self.all_clips[s]["frames"][0])) for s in stems])
        shift = self._border_tone(self.test_ref) - tones.median(0).values
        print(f"[tone] ref.jpeg background minus dataset background (0-255): "
              f"{[round(float(v) * 255, 1) for v in shift.flatten()]}", flush=True)
        return shift

    def __len__(self):
        return self.length

    def img(self, stem, name):
        from PIL import Image
        return self.tf(Image.open(self.root / "frames" / stem / name).convert("RGB"))

    def ref_frame(self):
        """Fixed neutral reference for evaluation (val neutral clip if any, else train)."""
        stem = sorted(self.neutral)[0] if self.neutral else sorted(self.all_neutral)[0]
        return stem, self.img(stem, self.all_clips[stem]["frames"][0])

    def masks(self, stem):
        if stem not in self._mask_cache:
            eye, mouth, upper = clip_masks(self.clips[stem]["landmarks"])
            m = np.clip(eye + mouth, 0, 1) + self.args.upper_face_weight * upper * (1 - np.clip(eye, 0, 1))
            self._mask_cache[stem] = torch.from_numpy(m).permute(2, 0, 1).float()
        return self._mask_cache[stem]

    def __getitem__(self, i):
        a = self.args
        if self.test_ref is not None and a.p_identity > 0 and random.random() < a.p_identity:
            # identity anchor: the deployment image drives itself. Zero face mask -> only the global L1 / VGG /
            # GAN terms apply (there are no landmarks for ref.jpeg), which is exactly a reconstruction loss.
            return {"ref": self.test_ref, "target": self.test_ref, "mask": torch.zeros(1, 512, 512)}
        pool = self.emotional if (self.emotional and random.random() < a.p_emotional) else self.neutral
        stem = random.choice(pool)
        fr = self.clips[stem]["frames"]
        target = self.img(stem, random.choice(fr))
        r = random.random()
        if r < a.p_same_clip_ref:
            ref = self.img(stem, random.choice(fr))
        elif self.test_ref is not None and r < a.p_same_clip_ref + a.p_test_ref:
            ref = self.test_ref
            if self.tone_shift is not None:      # drawn on ref.jpeg -> keep ref.jpeg's colours, not the dataset's
                target = (target + self.tone_shift).clamp(0, 1)
        else:
            ns = random.choice(self.neutral)
            ref = self.img(ns, random.choice(self.clips[ns]["frames"]))
        return {"ref": ref, "target": target, "mask": self.masks(stem)}


# ----------------------------------------------------------------------------- model helpers
def build_renderer(repo_root, ckpt_path, device):
    for sp in (str(repo_root), str(Path(repo_root) / "renderer")):
        if sp not in sys.path:
            sys.path.insert(0, sp)
    from renderer.models import IMTRenderer
    from renderer.discriminator import PatchDiscriminator
    r_args = argparse.Namespace(swin_res_threshold=128, num_heads=8, window_size=8)
    gen = IMTRenderer(r_args)
    disc = PatchDiscriminator()
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    g = {k[4:]: v for k, v in sd.items() if k.startswith("gen.")}
    d = {k[5:]: v for k, v in sd.items() if k.startswith("disc.")}
    mg = gen.load_state_dict(g, strict=False)
    assert len(g) > 100, f"{ckpt_path}: no gen.* weights"
    if d:
        disc.load_state_dict(d, strict=False)
    print(f"[renderer] {Path(ckpt_path).name}: gen tensors={len(g)} (missing={len(mg.missing_keys)}) "
          f"| disc tensors={len(d)} ({'loaded' if d else 'fresh init'})", flush=True)
    return gen.to(device), disc.to(device)


def render(gen, ref, target):
    """Exactly the inference path (test_emotions.decode_latents) with the target's motion latent."""
    f_r, g_r = gen.dense_feature_encoder(ref)
    with torch.no_grad():
        t_r = gen.latent_token_encoder(ref)
        t_c = gen.latent_token_encoder(target)
    m_r = gen.latent_token_decoder(gen.adapt(t_r, g_r))
    m_c = gen.latent_token_decoder(gen.adapt(t_c, g_r))
    return gen.decode(m_c, m_r, f_r)


def gan_loss(pred_real, pred_fake, is_generator):
    as_list = lambda x: x if isinstance(x, (list, tuple)) else [x]
    if is_generator:
        return sum(F.softplus(-p).mean() for p in as_list(pred_fake))
    return (sum(F.softplus(-r).mean() for r in as_list(pred_real))
            + sum(F.softplus(f).mean() for f in as_list(pred_fake)))


def export_renderer(gen, path):
    sd = {"gen." + k: v.detach().cpu() for k, v in gen.state_dict().items()}
    torch.save({"state_dict": sd, "renderer_ft": "RENDERER_FT_V1"}, str(path))


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(models, data_dir, args, out_png, device):
    """models: [(name, gen)]. Neutral val frame as reference; masked L1 per region & emotion."""
    import torchvision
    ds = PairData(data_dir, "val", args)
    ref_stem, ref = ds.ref_frame()
    ref = ref.unsqueeze(0).to(device)
    test_ref = None
    if getattr(args, "test_ref", None) and Path(args.test_ref).exists():
        from PIL import Image
        test_ref = ds.tf(Image.open(args.test_ref).convert("RGB")).unsqueeze(0).to(device)
    per = {n: {} for n, _ in models}
    rows, rows_test = [], []
    for e in range(6):
        stems = sorted(k for k, v in ds.clips.items() if v["emotion"] == e and k != ref_stem)
        for stem in stems[: args.max_eval_clips]:
            fr = ds.clips[stem]["frames"]
            pick = [fr[int(j)] for j in np.linspace(0, len(fr) - 1, min(4, len(fr)))]
            eye, mouth, upper = [torch.from_numpy(m).permute(2, 0, 1)[None].to(device)
                                 for m in clip_masks(ds.clips[stem]["landmarks"])]
            for name in pick:
                tgt = ds.img(stem, name).unsqueeze(0).to(device)
                row = [tgt]
                for mname, gen in models:
                    pred = render(gen, ref, tgt).clamp(0, 1)
                    row.append(pred)
                    err = (pred - tgt).abs().mean(1, keepdim=True)
                    rec = per[mname].setdefault(NAMES[e], {"upper": [], "eyes": [], "mouth": [], "full": []})
                    for key, m in (("upper", upper), ("eyes", eye), ("mouth", mouth)):
                        rec[key].append(float((err * m).sum() / m.sum().clamp(min=1)))
                    rec["full"].append(float(err.mean()))
                rows.append(torch.cat([F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
                                       for x in row], dim=3))
                if test_ref is not None and name == pick[len(pick) // 2]:
                    row_t = [tgt] + [render(g, test_ref, tgt).clamp(0, 1) for _, g in models]
                    rows_test.append(torch.cat([F.interpolate(x, size=(256, 256), mode="bilinear",
                                                              align_corners=False) for x in row_t], dim=3))
    if rows:
        torchvision.utils.save_image(torch.cat(rows[:24], 0), str(out_png), nrow=1)
    if rows_test:   # same targets driven onto the DEPLOYMENT reference image (visual check)
        torchvision.utils.save_image(torch.cat(rows_test, 0),
                                     str(Path(out_png).with_name(Path(out_png).stem + "_testref.png")), nrow=1)
    summary = {}
    for mname, d in per.items():
        summary[mname] = {e: {k: float(np.mean(v)) * 255.0 for k, v in r.items()} for e, r in d.items()}
    return summary


def print_summary(summary, title):
    print(f"\n[eval] {title}  (masked L1 to the ground-truth frame, 0-255 scale; lower = better)")
    for mname, d in summary.items():
        print(f"  {mname}")
        for e in NAMES:
            if e in d:
                r = d[e]
                print(f"    {e:9s} brows/forehead={r['upper']:6.2f}  eyes={r['eyes']:6.2f}  "
                      f"mouth={r['mouth']:6.2f}  full={r['full']:6.2f}")
    sys.stdout.flush()


# ----------------------------------------------------------------------------- main
def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    repo = Path(args.repo_root)
    for sp in (str(repo), str(repo / "renderer")):
        if sp not in sys.path:
            sys.path.insert(0, sp)
    exp = Path(args.exp_dir)
    (exp / "checkpoints").mkdir(parents=True, exist_ok=True)
    (exp / "eval").mkdir(parents=True, exist_ok=True)

    # ---------------- eval-only: compare a fine-tuned ckpt with the original renderer
    if args.eval_only:
        base, _ = build_renderer(repo, args.renderer_ckpt, device)
        models = [("original", base.eval())]
        if args.load_gen:
            ft, _ = build_renderer(repo, args.load_gen, device)
            models.append(("finetuned", ft.eval()))
        out_png = exp / "eval" / f"{args.eval_name}.png"
        summary = evaluate(models, args.data_dir, args, out_png, device)
        print_summary(summary, f"{args.eval_name}  -> {out_png}  (columns: ground truth | "
                      + " | ".join(n for n, _ in models) + ")")
        (exp / "eval" / f"{args.eval_name}.json").write_text(json.dumps(summary, indent=1))
        if len(models) == 2:
            print("\n  improvement of the fine-tuned renderer (brows/forehead):")
            for e in NAMES:
                if e in summary["original"]:
                    o, f = summary["original"][e]["upper"], summary["finetuned"][e]["upper"]
                    print(f"    {e:9s} {o:6.2f} -> {f:6.2f}   ({(o - f) / max(o, 1e-6):+.0%})")
        return 0

    from PIL import Image
    import torchvision.transforms as T
    _patch_torchvision_vgg()
    from vgg19_mask import VGGLoss_mask

    gen, disc = build_renderer(repo, args.renderer_ckpt, device)
    test_ref = None
    if args.test_ref and Path(args.test_ref).exists():
        test_ref = T.Compose([T.Resize((512, 512)), T.ToTensor()])(Image.open(args.test_ref).convert("RGB"))

    # ---- freeze: motion encoder ALWAYS (keeps all motion latents valid); appearance encoder optional
    for p_ in gen.latent_token_encoder.parameters():
        p_.requires_grad = False
    if not args.train_dense_encoder:
        for p_ in gen.dense_feature_encoder.parameters():
            p_.requires_grad = False
    train_params = [p_ for p_ in gen.parameters() if p_.requires_grad]
    n_tr = sum(p_.numel() for p_ in train_params)
    n_all = sum(p_.numel() for p_ in gen.parameters())
    print(f"[renderer] trainable {n_tr:,} / {n_all:,} params (motion encoder frozen"
          f"{', appearance encoder frozen' if not args.train_dense_encoder else ''})", flush=True)

    opt_g = torch.optim.Adam(train_params, lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr_disc, betas=(0.5, 0.999))
    lr_at = lambda s: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))
    vgg = VGGLoss_mask(device=str(device))
    ema = {n: p_.detach().clone() for n, p_ in gen.named_parameters() if p_.requires_grad}

    def ema_gen():
        g2 = copy.deepcopy(gen).eval()
        with torch.no_grad():
            for n, p_ in g2.named_parameters():
                if n in ema:
                    p_.copy_(ema[n])
        return g2

    step = 0
    last = exp / "checkpoints" / "last.pt"
    if last.exists():
        st = torch.load(str(last), map_location="cpu", weights_only=False)
        gen.load_state_dict(st["gen"]); disc.load_state_dict(st["disc"])
        opt_g.load_state_dict(st["opt_g"]); opt_d.load_state_dict(st["opt_d"])
        ema = {k: v.to(device) for k, v in st["ema"].items()}
        step = int(st["step"])
        print(f"[resume] step {step}", flush=True)
    else:
        base_summary = evaluate([("original", gen.eval())], args.data_dir, args,
                                exp / "eval" / "step_000000_original.png", device)
        print_summary(base_summary, "step 0 = ORIGINAL renderer (baseline)")
        (exp / "eval" / "baseline.json").write_text(json.dumps(base_summary, indent=1))

    ds = PairData(args.data_dir, "train", args, test_ref)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers,
                                     drop_last=True, persistent_workers=args.num_workers > 0)
    print(f"[data] train clips: {len(ds.neutral)} neutral / {len(ds.emotional)} emotional", flush=True)
    def set_train_mode():
        gen.train(); disc.train()
        gen.latent_token_encoder.eval()            # frozen: no BN-stat drift -> latents unchanged
        if not args.train_dense_encoder:
            gen.dense_feature_encoder.eval()

    set_train_mode()
    t0 = time.time()
    log = open(exp / "train_log.txt", "a", encoding="utf-8")
    for batch in dl:
        if step >= args.steps:
            break
        for gopt, base_lr in ((opt_g, args.lr), (opt_d, args.lr_disc)):
            for gr in gopt.param_groups:
                gr["lr"] = base_lr * lr_at(step)
        ref = batch["ref"].to(device, non_blocking=True)
        tgt = batch["target"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        pred = render(gen, ref, tgt)
        use_gan = args.gan_weight > 0 and step >= args.gan_start

        loss_d = torch.zeros((), device=device)
        if use_gan:
            opt_d.zero_grad(set_to_none=True)
            loss_d = gan_loss(disc(tgt), disc(pred.detach()), is_generator=False)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt_d.step()

        opt_g.zero_grad(set_to_none=True)
        l1 = F.l1_loss(pred, tgt)
        vgg_all, vgg_face = vgg(pred, tgt, mask)
        loss_g = args.loss_l1 * l1 + args.loss_vgg_all * vgg_all + args.loss_vgg_face * vgg_face
        g_gan = torch.zeros((), device=device)
        if use_gan:
            for p_ in disc.parameters():
                p_.requires_grad = False
            g_gan = gan_loss(None, disc(pred), is_generator=True)
            for p_ in disc.parameters():
                p_.requires_grad = True
            loss_g = loss_g + args.gan_weight * g_gan
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt_g.step()
        with torch.no_grad():
            for n, p_ in gen.named_parameters():
                if n in ema:
                    ema[n].mul_(args.ema_decay).add_(p_.detach(), alpha=1 - args.ema_decay)
        step += 1

        if step % args.log_every == 0:
            line = (f"step={step:07d} lr={opt_g.param_groups[0]['lr']:.2e} loss_g={loss_g.item():.4f} "
                    f"l1={l1.item():.4f} vgg_all={vgg_all.item():.4f} vgg_face={vgg_face.item():.4f} "
                    f"g_gan={g_gan.item():.4f} d={loss_d.item():.4f} "
                    f"({(time.time() - t0) / args.log_every:.2f}s/it)")
            print(line, flush=True)
            log.write(line + "\n"); log.flush()
            t0 = time.time()

        if step % args.eval_every == 0 or step == args.steps:
            g2 = ema_gen()
            s = evaluate([("finetuned_ema", g2)], args.data_dir, args,
                         exp / "eval" / f"step_{step:06d}.png", device)
            print_summary(s, f"step {step} (EMA)")
            with open(exp / "eval" / "eval_log.jsonl", "a") as f:
                f.write(json.dumps({"step": step, **s}) + "\n")
            del g2
            set_train_mode()

        if step % args.save_every == 0 or step == args.steps:
            torch.save({"gen": gen.state_dict(), "disc": disc.state_dict(), "opt_g": opt_g.state_dict(),
                        "opt_d": opt_d.state_dict(), "ema": {k: v.cpu() for k, v in ema.items()},
                        "step": step}, str(last))
            g2 = ema_gen()
            out = exp / "checkpoints" / f"renderer_ft_step{step:06d}.ckpt"
            export_renderer(g2, out)
            export_renderer(g2, exp / "renderer_avatar_ft.ckpt")        # always = latest EMA
            del g2
            olds = sorted((exp / "checkpoints").glob("renderer_ft_step*.ckpt"))
            for o in olds[: max(0, len(olds) - args.keep_last)]:
                o.unlink()
            print(f"[save] step {step} -> {out.name} + renderer_avatar_ft.ckpt", flush=True)
    log.close()
    print("[done] renderer fine-tune finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
