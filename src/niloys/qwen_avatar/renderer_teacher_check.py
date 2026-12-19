"""Stage A gate: does the FULL (fine-tuned) IMTRenderer draw strong, accurate emotions on this avatar?

The fine-tuned renderer becomes the teacher of both narrow-renderer distillations, so it is verified
before anything is distilled from it. Three independent tests, all on held-out data, original renderer
vs fine-tuned renderer, one avatar:

  1. region gain   (real held-out dataset frames, the reference trainer's own evaluation)
       brows / forehead error of sad / angry / disgust must drop by >= a_upper_gain_min (reference: 25 %),
       eyes / mouth / full-frame must not regress by more than a_regress_max.
  2. real transfer (real held-out frames): reference = a neutral real frame, target = an emotional real
       frame, the renderer is driven by the target's motion latent. The change it draws
       (pred - neutral) must match the real change (target - neutral) in size and shape inside the
       brow / eye / mouth regions (renderer_gate.change_stats), and not be worse than the original's.
  3. offsets on ref.jpeg (the deployment image): neutral motion vs neutral + the data-driven expression
       offset of each emotion, drawn on ref.jpeg. The change must be VISIBLE (mean |change| >= vis_min,
       and >= a_vis_rel_min of the original renderer's) and LOCALIZED in the face regions
       (renderer_gate.localization >= a_loc_min). Plus the identity: ref.jpeg's own latent must still
       reconstruct ref.jpeg no worse than the original renderer does.

Writes <out>/teacher_gate.json (pass / checks / causes) and <out>/teacher_check.png; exits 3 on FAIL.
The next stage (renderer_early) refuses to start unless this gate passed.

    python -m qwen_avatar.renderer_teacher_check --data_dir <renderer_ft_data> --emotion_data <data> \
        --orig weights/renderer.ckpt --ft <renderer_avatar_ft.ckpt> --ref weights/ref.jpeg --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_NILOYS = Path(__file__).resolve().parent.parent
if str(_NILOYS) not in sys.path:
    sys.path.insert(0, str(_NILOYS))

from qwen_avatar import renderer_gate as RG                              # noqa: E402
from qwen_avatar.dataset import atomic_write_text                        # noqa: E402

NAMES = {1: "happy", 2: "sad", 3: "angry", 4: "surprise", 5: "disgust"}
CAUSE_TOP = ("sad", "angry", "disgust")


def _add(checks, name, value, ok, limit, where):
    v = None if (value is None or (isinstance(value, float) and np.isnan(value))) else float(value)
    checks.append({"name": name, "value": v, "limit": limit, "ok": bool(ok), "where": where,
                   "cause": RG.CAUSES[name.split("/")[0]]})


def region_gain(a, th, checks):
    """Test 1, from the reference trainer's eval summary (train_renderer_avatar --eval_only ... .json)."""
    p = Path(a.compare_json)
    if not p.exists():
        raise SystemExit(f"{p} missing: run stage A3 (train_renderer_avatar.py --eval_only 1 ...) first")
    s = json.loads(p.read_text())
    o, f = s["original"], s["finetuned"]
    out = {}
    for e in NAMES.values():
        if e not in o or e not in f:
            continue
        out[e] = {k: (o[e][k], f[e][k]) for k in ("upper", "eyes", "mouth", "full")}
        if e in CAUSE_TOP:
            g = (o[e]["upper"] - f[e]["upper"]) / max(o[e]["upper"], 1e-6)
            _add(checks, f"region_gain/{e}/brows", g, g >= th["a_upper_gain_min"], f">= {th['a_upper_gain_min']:.0%} lower error",
                 f"{e} brows/forehead")
        for k in ("eyes", "mouth", "full"):
            worse = (f[e][k] - o[e][k]) / max(o[e][k], 1e-6)
            _add(checks, f"region_gain/{e}/{k}", worse, worse <= th["a_regress_max"], f"<= +{th['a_regress_max']:.0%} error",
                 f"{e} {k}")
    return out


def _load_frame(path):
    from PIL import Image
    import torchvision.transforms as T
    return T.Compose([T.Resize((512, 512)), T.ToTensor()])(Image.open(path).convert("RGB"))


def _down(x):
    return F.avg_pool2d(x, 2)


@torch.no_grad()
def _draw(gen, ref, tgt):
    """The reference trainer's inference path: latents of ref / tgt, adapt + decode (batch of 1)."""
    f_r, g_r = gen.dense_feature_encoder(ref)
    t_r, t_c = gen.latent_token_encoder(ref), gen.latent_token_encoder(tgt)
    m_r = gen.latent_token_decoder(gen.adapt(t_r, g_r))
    m_c = gen.latent_token_decoder(gen.adapt(t_c, g_r))
    return gen.decode(m_c, m_r, f_r).float().clamp(0, 1)


def real_transfer(models, a, device, log):
    """Test 2. -> {model: {emotion: {region: stats}}} on REAL held-out frames (neutral real ref, emotional
    real target driven by its own motion latent)."""
    from train_renderer_avatar import clip_masks                             # ported PersonaPlex masks
    root = Path(a.data_dir)
    idx = json.loads((root / "index.json").read_text())["clips"]
    val = {k: v for k, v in idx.items() if v["split"] == "val" and v["frames"]}
    neutral = sorted(k for k, v in val.items() if v["emotion"] == 0) or \
        sorted(k for k, v in idx.items() if v["emotion"] == 0 and v["frames"])
    if not neutral:
        raise SystemExit("no neutral clip with frames in the renderer data")
    ref = _load_frame(root / "frames" / neutral[0] / idx[neutral[0]]["frames"][0]).unsqueeze(0).to(device)
    acc = {n: {} for n in models}
    shown = []
    for e, nm in NAMES.items():
        stems = sorted(k for k, v in val.items() if v["emotion"] == e)[: a.clips_per_emotion]
        for stem in stems:
            fr = idx[stem]["frames"]
            eye, mouth, upper = [torch.from_numpy(np.ascontiguousarray(m[..., 0])) for m in clip_masks(idx[stem]["landmarks"])]
            reg = {"brows": _down(upper[None, None].float())[0, 0].numpy() > 0.5,
                   "eyes": _down(eye[None, None].float())[0, 0].numpy() > 0.5,
                   "mouth": _down(mouth[None, None].float())[0, 0].numpy() > 0.5}
            reg["face"] = reg["brows"] | reg["eyes"] | reg["mouth"]
            for name in [fr[int(j)] for j in np.linspace(0, len(fr) - 1, a.frames_per_clip)]:
                tgt = _load_frame(root / "frames" / stem / name).unsqueeze(0).to(device)
                real_ch = (_down(tgt) - _down(ref)).cpu().numpy()
                row = [tgt]
                for mname, gen in models.items():
                    pe, pn = _draw(gen, ref, tgt), _draw(gen, ref, ref)
                    ch = (_down(pe) - _down(pn)).cpu().numpy()          # drawn change vs the same renderer's neutral
                    for rn, m in reg.items():
                        acc[mname].setdefault(nm, {}).setdefault(rn, RG.ChangeAcc()).add(ch[:, :, m], real_ch[:, :, m])
                    row.append(pe)
                if len(shown) < 12 and name == fr[len(fr) // 2]:
                    shown.append(torch.cat([F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
                                            for x in row], 3).cpu())
    res = {n: {e: {r: c.result() for r, c in regs.items()} for e, regs in d.items()} for n, d in acc.items()}
    return res, shown


@torch.no_grad()
def offsets_on_ref(models, a, device, log):
    """Test 3 on the DEPLOYMENT image: neutral motion (ref.jpeg's own latent) vs neutral + the data-driven
    expression offset of each emotion. -> ({model: {emotion: {amp, loc}}}, {model: identity L1}, frames)"""
    from qwen_avatar.emotion_data import load_index
    from qwen_avatar.train_emotion_renderer import Teacher, face_mask
    index = load_index(Path(a.emotion_data))
    offs = torch.as_tensor((index.get("offsets") or {}).get("peak")).float()
    if tuple(offs.shape) != (7, 32):
        raise SystemExit(f"emotion data offsets are not a [7,32] table: {tuple(offs.shape)}")
    scale = float(a.offset_scale)
    ts = {n: Teacher(p, a.ref, None, device, a.imtalker_dir, "none") for n, p in models.items()}
    first = next(iter(ts.values()))
    _mask, regions, _lm = face_mask(a.ref, first, offs.to(device)[1:] + first.ref_x.reshape(1, 32), 1.5, device, log)
    ref256 = _down(first.ref.to(device))
    out, ident, frames = {}, {}, {}
    ident_raw, tone_shift = {}, {}
    for n, t in ts.items():
        x0 = t.ref_x.reshape(1, 32).float()
        base = _down(t.render(x0))
        err = base - ref256
        tone = err.mean(dim=(2, 3), keepdim=True)                          # global per-channel colour shift
        ident[n] = float((err - tone).abs().mean()) * 255.0                # identity, ignoring the global tone
        ident_raw[n] = float(err.abs().mean()) * 255.0
        tone_shift[n] = [float(v) * 255.0 for v in tone.flatten()]
        out[n], frames[n] = {}, [base.cpu()]
        for e, nm in NAMES.items():
            img = _down(t.render(x0 + scale * offs[e].to(device)[None]))
            ch = (img - base).cpu().numpy()
            reg_amp = {rn: float(np.abs(ch[:, :, m]).mean() * 255.0) for rn, m in regions.items()}
            out[n][nm] = {"amp": reg_amp, "loc": RG.localization(ch, regions["face"]), "amp_face": reg_amp["face"]}
            frames[n].append(img.cpu())
    return out, ident, frames, {"identity_raw": ident_raw, "tone_shift_rgb": tone_shift}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True, help="renderer fine-tune data (prepare_renderer_data.py output)")
    ap.add_argument("--emotion_data", required=True, help="qwen_avatar.emotion_data output (expression offsets)")
    ap.add_argument("--orig", required=True, help="the original IMTRenderer (weights/renderer.ckpt)")
    ap.add_argument("--ft", required=True, help="the stage A fine-tune (renderer_avatar_ft.ckpt)")
    ap.add_argument("--ref", required=True, help="the avatar image (weights/ref.jpeg)")
    ap.add_argument("--compare_json", required=True, help="stage A3 summary (eval/compare_original_vs_ft.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--imtalker_dir", default=str(_NILOYS.parent / "imtalker"))
    ap.add_argument("--offset_scale", type=float, default=1.0)
    ap.add_argument("--clips_per_emotion", type=int, default=3)
    ap.add_argument("--frames_per_clip", type=int, default=4)
    ap.add_argument("--no_gate_exit", action="store_true", help="smoke tests only: exit 0 even if the gate fails")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    device = torch.device(a.device if (torch.cuda.is_available() or a.device == "cpu") else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = lambda *p: print("[teacher-check]", *p, flush=True)       # noqa: E731
    for sp in (a.imtalker_dir, str(Path(a.imtalker_dir) / "renderer")):
        if sp not in sys.path:
            sys.path.insert(0, sp)
    from train_renderer_avatar import build_renderer
    th = dict(RG.DEFAULT_THRESHOLDS)
    checks = []

    log("test 1: per-region error on real held-out frames (reference trainer evaluation)")
    gain = region_gain(a, th, checks)

    log("test 2: real expression change (real neutral ref -> real emotional frame) in brows / eyes / mouth")
    gens = {"original": build_renderer(a.imtalker_dir, a.orig, device)[0].eval(),
            "finetuned": build_renderer(a.imtalker_dir, a.ft, device)[0].eval()}
    real, shown = real_transfer(gens, a, device, log)
    del gens
    for e in NAMES.values():
        if e not in real["finetuned"]:
            continue
        for rn, r in real["finetuned"][e].items():
            if rn == "face" or r["t_amp"] < th["region_min_amp"]:
                continue
            o = real["original"][e][rn]
            _add(checks, f"real/{e}/{rn}/ratio", r["ratio"], r["ratio"] >= th["a_real_ratio_min"] or r["ratio"] >= 0.95 * o["ratio"],
                 f">= {th['a_real_ratio_min']} or >= 95% of the original's ({o['ratio']:.2f})", f"{e} {rn}")
            _add(checks, f"real/{e}/{rn}/corr", r["corr"], r["corr"] >= th["a_real_corr_min"] or r["corr"] >= 0.95 * o["corr"],
                 f">= {th['a_real_corr_min']} or >= 95% of the original's ({o['corr']:.2f})", f"{e} {rn}")

    log("test 3: expression offsets drawn on ref.jpeg (deployment image): visibility, localization, identity")
    off, ident, frames, tone = offsets_on_ref({"original": a.orig, "finetuned": a.ft}, a, device, log)
    for e in NAMES.values():
        f_, o_ = off["finetuned"][e], off["original"][e]
        _add(checks, f"teacher_visible/{e}/offset", f_["amp_face"], f_["amp_face"] >= th["vis_min"] and
             f_["amp_face"] >= th["a_vis_rel_min"] * o_["amp_face"],
             f">= {th['vis_min']} and >= {th['a_vis_rel_min']:.0%} of the original's ({o_['amp_face']:.2f})", e)
        if f_["loc"] == f_["loc"]:
            _add(checks, f"loc/{e}/offset", f_["loc"], f_["loc"] >= th["a_loc_min"] or f_["loc"] >= 0.9 * o_["loc"],
                 f">= {th['a_loc_min']} or >= 90% of the original's ({o_['loc']:.2f})", e)
    d = ident["finetuned"] - ident["original"]
    _add(checks, "identity/anchor", d, d <= th["identity_slack"],
         f"<= original ({ident['original']:.2f}) + {th['identity_slack']} (0-255 L1 vs ref.jpeg, global colour tone removed)",
         "ref.jpeg anchor")
    # the global colour tone is judged separately (warning, not a failure): a darker / more saturated avatar is
    # visible but harmless for the distillation, a drifting face / shape is what identity/anchor guards.
    tw = [f - o for f, o in zip(tone["tone_shift_rgb"]["finetuned"], tone["tone_shift_rgb"]["original"])]
    tone_warn = max(abs(v) for v in tw) > th["tone_warn"]
    if tone_warn:
        log(f"WARNING colour tone of ref.jpeg drifted by RGB {[round(v, 1) for v in tw]} (0-255) vs the original "
            f"renderer (raw L1 {tone['identity_raw']['finetuned']:.2f} vs {tone['identity_raw']['original']:.2f}); "
            "not a gate failure. Retrain stage A with --tone_match 1 (default) to remove it.")

    fails = [c for c in checks if not c["ok"]]
    gate = {"pass": not fails and bool(checks), "stage": "teacher", "checks": checks, "failures": fails,
            "thresholds": th, "region_error": gain, "real_transfer": real, "offsets_on_ref": off, "identity": ident,
            "tone": {**tone, "drift_rgb": tw, "warning": bool(tone_warn)}}
    atomic_write_text(out / "teacher_gate.json", json.dumps(gate, indent=1, default=float))
    try:
        import torchvision
        if shown:
            torchvision.utils.save_image(torch.cat(shown), str(out / "teacher_real_transfer.png"), nrow=1)
        rows = [torch.cat([F.interpolate(frames[n][i], size=(256, 256), mode="bilinear", align_corners=False)
                           for n in ("original", "finetuned")], 3) for i in range(6)]
        torchvision.utils.save_image(torch.cat(rows), str(out / "teacher_offsets_on_ref.png"), nrow=1)
    except Exception as e:                                         # noqa: BLE001
        log(f"images skipped: {e!r}")
    print(RG.format_gate(gate, "STAGE A GATE (full renderer as teacher)"))
    print("images: teacher_real_transfer.png (real | original | fine-tuned), teacher_offsets_on_ref.png "
          "(rows: neutral, happy, sad, angry, surprise, disgust; left original, right fine-tuned)")
    if not gate["pass"]:
        print("STAGE A GATE FAILED: do NOT distil from this teacher. Fix the cause named above first.")
        return 0 if a.no_gate_exit else 3
    print("STAGE A GATE PASSED: the fine-tuned renderer draws the expressions; it may be used as the teacher.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
