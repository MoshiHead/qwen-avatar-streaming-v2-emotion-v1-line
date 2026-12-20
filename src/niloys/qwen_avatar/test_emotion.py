"""Checks of the emotion adapter (QWEN_EMOTION_V1): architecture, runtime equivalence, packs.

    python -m qwen_avatar.test_emotion                       # synthetic small student, CPU, ~20 s
    python -m qwen_avatar.test_emotion --base weights/adapter/final.pt --device cuda
        # the real adapter; on CUDA also the CUDA-graph sampler the service runs
    python -m qwen_avatar.test_emotion --base ... --emotion runs/emotion_v1/emotion_adapter.pt --device cuda
        # a trained pack: loader, merge, live switching, timing

What is checked
  1  zero-initialised emotion model == the original adapter for every label (training starts at the base)
  2  forward() (training) == step() (runtime) with LoRA + emotion, i.e. what is trained is what runs
  3  step_fixed() == step() (the CUDA-graph path) with guidance
  4  merged LoRA == unmerged (runtime merge is exact)
  5  pack round trip: make_pack -> load_emotion_student
  6  the try19 sampler (the service's) drives the emotion model unchanged; label "none" with guidance
     == the original adapter, a label switch changes the motion, CUDA graph == eager (on CUDA)
  7  gradients reach only LoRA + emotion conditioner (base frozen)
  9  (with --emotion --wav --mimi) the TEST-voice gate: RAW motion within the renderer-safe range
     (original adapter's raw maximum + 2x the largest expression offset), lip-sync preserved,
     expression size in raw units -- all on the runtime-visible steps (the first L warm-up outputs
     the service discards are excluded)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import torch

_NILOYS = Path(__file__).resolve().parent.parent
for _p in (str(_NILOYS), str(_NILOYS / "live")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("DESIGN_A_DIR", str(_NILOYS))

from student.model import CausalMotionStudent, StudentConfig                        # noqa: E402
from qwen_avatar.emotion import (EMOTION_NAMES, NULL_IDX, EmotionMotionStudent, LoRALinear,  # noqa: E402
                                 apply_emotion_lora, build_from_base, emotion_state_dict,
                                 load_emotion_student, make_pack, merge_lora)

OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)


def _mean(v):
    return sum(v) / max(1, len(v))


def synthetic_base(path: Path, k: int = 2, L: int = 2):
    cfg = StudentConfig(helium_dim=520 * (k + 1), d_model=128, n_layers=3, n_heads=4, ffn_dim=256,
                        attn_window=16, lookahead=L)
    torch.manual_seed(0)
    m = CausalMotionStudent(cfg)
    with torch.no_grad():                    # non-trivial residual/gate heads + stats
        for p in (m.head_res.weight, m.head_gate.weight):
            p.normal_(0, 0.02)
        m.set_stats(torch.randn(cfg.helium_dim) * 0.1, torch.rand(cfg.helium_dim) + 0.5,
                    torch.randn(32) * 0.3, torch.rand(32) + 0.5)
    import dataclasses
    pack = {"cfg": dataclasses.asdict(cfg), "model": m.state_dict(), "step": 1, "eval": {},
            "audio_features": {"kind": "mimi_latent512+logE8", "feat_dim": 520, "context": k, "lookahead": L,
                               "pad": [0.0] * 520, "variants": ["clean"], "mimi_sha256": None},
            "suggested_gain": 1.2}
    torch.save(pack, path)
    return pack


def randomize_emotion(model, scale=0.05):
    with torch.no_grad():
        model.emotion.inp.weight.normal_(0, scale)
        model.emotion.layers.normal_(0, scale)
        for mod in model.modules():
            if isinstance(mod, LoRALinear):
                mod.lora_B.weight.normal_(0, scale)


def run_steps(model, X, ids=None, fixed=False, cfg=1.0, B=1):
    if ids is None:
        st = model.init_state_fixed(B, X.device) if fixed else model.init_state(B, X.device)
        f = model.step_fixed if fixed else model.step
        return torch.stack([f(X[:, t], st).clone() for t in range(X.shape[1])], 1)
    st = model.init_state(B, X.device)
    return torch.stack([model.step_ids(X[:, t], st, ids, cfg=cfg) for t in range(X.shape[1])], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="", help="real base adapter (default: synthetic small student)")
    ap.add_argument("--emotion", default="", help="a trained emotion pack to check as well")
    ap.add_argument("--wav", default="", help="test voice wav (with --mimi: stability + lip-sync gate)")
    ap.add_argument("--mimi", default="", help="weights/mimi.safetensors (needed by --wav)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=40)
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.manual_seed(0)
    tmp = Path(tempfile.mkdtemp(prefix="emo_test_"))
    if a.base:
        base_path = Path(a.base)
        base_pack = torch.load(base_path, map_location="cpu", weights_only=False)
    else:
        base_path = tmp / "base.pt"
        base_pack = synthetic_base(base_path)
    cfg = StudentConfig(**base_pack["cfg"])
    base = CausalMotionStudent(cfg)
    base.load_state_dict(base_pack["model"])
    base = base.to(dev).eval()
    T = a.steps
    X = torch.randn(1, T, cfg.helium_dim, device=dev)
    tol = 2e-4 if dev.type == "cpu" else 2e-3
    print(f"[test_emotion] student d_model={cfg.d_model} layers={cfg.n_layers} window={cfg.attn_window} "
          f"in={cfg.helium_dim} device={dev}")

    # 1 zero init == base
    em = build_from_base(base_pack)
    apply_emotion_lora(em, rank=8, alpha=16, dropout=0.0, verbose=False)
    em = em.to(dev).eval()
    ref = run_steps(base, X)
    for e in (0, 3, NULL_IDX):
        em.set_runtime(emotion=e, cfg_scale=2.0)
        d = (run_steps(em, X) - ref).abs().max().item()
        check(f"1 zero-init label {e} (cfg 2) == original adapter", d < tol, f"max|d|={d:.2e}")

    # 2 forward == step (training == runtime) with non-trivial LoRA/emotion, single row
    randomize_emotion(em)
    ids = torch.tensor([3], device=dev)
    out_s = run_steps(em, X, ids=ids, cfg=1.0)                                # [1,T,2,32] (cfg 1 = emo row)
    # open loop (V3): the context of EVERY row is the NULL row's own trajectory
    nul_traj = run_steps(em, X, ids=torch.tensor([NULL_IDX], device=dev), cfg=1.0)
    prev = torch.zeros(1, T, 64, device=dev)
    prev[:, 1:] = nul_traj.reshape(1, T, 64)[:, :-1]
    with torch.no_grad():
        out_f = em(X, prev, ids)[0]
    d = (out_f - out_s).abs().max().item()
    check("2 forward(train) == step(runtime) with LoRA + emotion", d < tol * 5, f"max|d|={d:.2e}")
    with torch.no_grad():
        dn = (em(X, prev, torch.tensor([NULL_IDX], device=dev))[0] - out_f).abs().max().item()
    check("2b labels change the output after training", dn > 1e-4, f"|null-angry|={dn:.2e}")

    # 2c open loop: the fed-back context is the null row's trajectory whatever the label / cfg
    st_f = em.init_state(1, dev)
    for t_ in range(T):
        em.step_ids(X[:, t_], st_f, torch.tensor([3], device=dev), cfg=2.0)
    d = (st_f["prev_motion"][0, 0] - nul_traj[0, -1].reshape(64)).abs().max().item()
    check("2c open loop: fed-back context == null trajectory (emotion never feeds back)", d < tol * 5,
          f"max|d|={d:.2e}")

    # 3 step_fixed == step with guidance
    em.set_runtime(emotion="angry", cfg_scale=1.7, strength=1.2)
    d = (run_steps(em, X, fixed=True) - run_steps(em, X)).abs().max().item()
    check("3 step_fixed(graph path) == step, cfg 1.7 strength 1.2", d < tol, f"max|d|={d:.2e}")

    # 3c motion clamp: bounded output even on extreme input, graph path == eager, off == unchanged
    em.set_runtime(emotion="angry", cfg_scale=2.5, clamp=1.5)
    out_c = run_steps(em, X)
    check("3c clamp bounds the shown motion", float(out_c.abs().max()) <= 1.5 + 1e-5,
          f"max|out|={float(out_c.abs().max()):.3f}")
    d = (run_steps(em, X, fixed=True) - out_c).abs().max().item()
    check("3d clamped graph path == eager", d < tol, f"max|d|={d:.2e}")
    em.set_runtime(emotion="angry", cfg_scale=1.7, strength=1.2, clamp=0.0)
    d = (run_steps(em, X) - run_steps(em, X, fixed=True)).abs().max().item()
    check("3e clamp off: unchanged output", d < tol, f"max|d|={d:.2e}")
    em.set_runtime(clamp=None)

    # guidance arithmetic: out = null + s (emo - null) == step_ids with cfg
    o1 = run_steps(em, X, ids=torch.tensor([3], device=dev), cfg=1.0)
    check("3b cfg=1 returns the emotion row", (o1 - out_s).abs().max().item() < tol)

    # 4 merge exactness
    em_m = copy.deepcopy(em)
    n = merge_lora(em_m)
    em.set_runtime(emotion="sad", cfg_scale=1.5, strength=1.0)
    em_m.set_runtime(emotion="sad", cfg_scale=1.5, strength=1.0)
    d = (run_steps(em_m, X) - run_steps(em, X)).abs().max().item()
    check(f"4 merged LoRA ({n} layers) == unmerged", d < tol * 5, f"max|d|={d:.2e}")

    # 7 gradients only on LoRA + emotion
    tr = build_from_base(base_pack)
    apply_emotion_lora(tr, rank=8, alpha=16, dropout=0.05, verbose=False)
    tr = tr.to(dev).train()
    randomize_emotion(tr)
    xb = torch.randn(2, 12, cfg.helium_dim, device=dev)
    pb = torch.randn(2, 12, 64, device=dev)
    tr(xb, pb, torch.tensor([1, NULL_IDX], device=dev))[0].pow(2).mean().backward()
    bad = [nme for nme, p in tr.named_parameters() if p.grad is not None and not (".lora_" in nme or nme.startswith("emotion."))]
    got = [nme for nme, p in tr.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0]
    check("7 base frozen, gradients only in LoRA/emotion", not bad and len(got) > 0,
          f"({len(got)} trainable tensors with grad)")

    # 5 pack round trip
    pk = make_pack(emotion_state_dict(em), base_path=base_path, base_pack=base_pack,
                   lora={"rank": 8, "alpha": 16, "dropout": 0.0}, step=7, ev={"val_loss": 0.1},
                   defaults={"emotion": "none", "cfg_scale": 1.5, "strength": 1.0, "offset": 0.0})
    pk_path = tmp / "emotion_adapter.pt"
    torch.save(pk, pk_path)
    lm, _c, _bp, _ep = load_emotion_student(base_path, pk_path, dev, verbose=False)
    lm.set_runtime(emotion="sad", cfg_scale=1.5, strength=1.0)
    d = (run_steps(lm, X) - run_steps(em, X)).abs().max().item()
    check("5 pack round trip (load_emotion_student, merged) == trained model", d < tol * 5, f"max|d|={d:.2e}")
    check("5b loaded model has no LoRA modules left", not any(isinstance(m_, LoRALinear) for m_ in lm.modules()))

    # 6 try19 sampler (the service's student path)
    import imtalker_try19_student_live as t19
    graph_modes = [False] + ([True] if dev.type == "cuda" else [])
    feeds = [X[0, t:t + 1] for t in range(T)]          # sampler takes helium [steps, F]

    def drive(model, graph, emotion_seq=None, gain=1.0):
        t19.STUDENT_GRAPH = graph
        samp = t19.make_student_sampler(model, cfg, blend_frames=6, jump_thresh=float("inf"),
                                        mouth_close=0.0, ref_x=None, motion_gain=gain)
        h = SimpleNamespace(device=dev, stream_state=None, abs_frame=0)
        outs = []
        for t, f in enumerate(feeds):
            if emotion_seq is not None:
                model.set_runtime(emotion=emotion_seq(t))
            mo, _ = samp(h, f, 2)
            outs.append(mo.clone())
        return torch.stack(outs)

    with torch.no_grad():
        base_out = drive(base, False)
        lm.set_runtime(emotion="none", cfg_scale=1.5, strength=1.0)
        none_out = drive(lm, False)
        lm.set_runtime(emotion="happy", cfg_scale=1.5)
        happy_out = drive(lm, False)
    # "none": both rows null -> guidance is a no-op; equals the original adapter only with zero
    # LoRA (here LoRA is random), so compare to a zero-init model instead:
    z = build_from_base(base_pack).to(dev).eval()
    z.set_runtime(emotion="none", cfg_scale=1.5)
    with torch.no_grad():
        z_out = drive(z, False)
    d = (z_out - base_out).abs().max().item()
    check("6 sampler: untrained emotion model == original adapter (motion)", d < tol * 10, f"max|d|={d:.2e}")
    dd = (happy_out - none_out).abs().max().item()
    check("6b sampler: label switch changes motion", dd > 1e-4, f"|happy-none|={dd:.2e}")
    with torch.no_grad():
        sw = drive(lm, False, emotion_seq=lambda t: "none" if t < T // 2 else "angry")
    check("6c sampler: live switch mid-stream (no error, finite)", bool(torch.isfinite(sw).all()))
    if dev.type == "cuda":
        with torch.no_grad():
            lm.set_runtime(emotion="happy", cfg_scale=1.5)
            g_out = drive(lm, True)
            d = (g_out - happy_out).abs().max().item()
            check("6d CUDA-graph sampler == eager", d < 1e-3, f"max|d|={d:.2e}")
            g_sw = drive(lm, True, emotion_seq=lambda t: "none" if t < T // 2 else "angry")
            d = (g_sw - sw).abs().max().item()
            check("6e CUDA graph sees live label switches (buffers, no re-capture)", d < 1e-3, f"max|d|={d:.2e}")
            # timing: guided (2 rows) graph step vs original
            t19.STUDENT_GRAPH = True
            for mdl, nm in ((base, "original"), (lm, "emotion")):
                samp = t19.make_student_sampler(mdl, cfg, blend_frames=6, jump_thresh=float("inf"),
                                                mouth_close=0.0, ref_x=None, motion_gain=1.0)
                h = SimpleNamespace(device=dev, stream_state=None, abs_frame=0)
                for f in feeds[:10]:
                    samp(h, f, 2)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for f in feeds:
                    samp(h, f, 2)
                torch.cuda.synchronize()
                print(f"  [info] {nm} sampler: {(time.perf_counter() - t0) / len(feeds) * 1000:.2f} ms/step")
    t19.STUDENT_GRAPH = False

    if a.emotion:
        tm, _c, _bp, ep = load_emotion_student(a.base or base_path, a.emotion, dev)
        print(f"  [info] trained pack step {ep.get('step')} eval { {k: v for k, v in (ep.get('eval') or {}).items() if not isinstance(v, dict)} }")
        check("8a pack carries a motion clamp", float(ep.get("motion_clamp") or 0.0) > 0.0,
              f"motion_clamp={ep.get('motion_clamp')}")
        with torch.no_grad():
            res = {}
            for e in ("none", "neutral", "happy", "sad", "angry", "surprise", "disgust"):
                tm.set_runtime(emotion=e, cfg_scale=(ep.get("defaults") or {}).get("cfg_scale", 1.5))
                res[e] = drive(tm, False).reshape(-1, 32).mean(0)
            for e in list(res)[1:]:
                print(f"  [info] {e:9s} mean displacement vs none: {float((res[e] - res['none']).norm()):.4f}")
            if float(ep.get("motion_clamp") or 0.0) > 0:
                mc = float(ep["motion_clamp"]) * float(tm.motion_std.max())
                big = {e: float((res[e] - res["none"]).norm()) for e in res if e != "none"}
                check("8b clamp keeps OOD-noise displacements bounded", all(v < 8 * mc for v in big.values()),
                      f"max={max(big.values()):.1f} vs 8x clamp {8 * mc:.1f}")
        check("8 trained pack loads and runs", all(torch.isfinite(v).all() for v in res.values()))

    # 9 stability + lip-sync on the REAL test voice (the deployment input distribution)
    if a.emotion and a.wav and a.mimi:
        from qwen_avatar.emotion_preview import audio_features
        from qwen_avatar.features import load_audio, load_mimi_encoder, stack_context
        mimi = load_mimi_encoder(a.mimi, dev)
        af = base_pack["audio_features"]
        k, L = int(af["context"]), int(af["lookahead"])
        x = stack_context(audio_features(mimi, load_audio(a.wav), L, dev).float(), k,
                          torch.as_tensor(af["pad"], device=dev))
        offs = ep.get("offsets") or {}
        peak = torch.as_tensor(offs.get("peak") or torch.zeros(7, 32).tolist()).float()
        dcfg = float((ep.get("defaults") or {}).get("cfg_scale", 1.5))
        gain = float(base_pack.get("suggested_gain", 1.0) or 1.0)

        def free(e, cf):
            st = tm.init_state(1, dev, torch.float32)
            ids = torch.tensor([e], device=dev)
            with torch.no_grad():
                return torch.stack([tm.step_ids(x[t:t + 1], st, ids, cfg=cf) for t in range(x.shape[0])], 1)[0]

        # The runtime NEVER displays the first L outputs (DelayLine / run_clip discard them:
        # the lookahead warm-up on a zero motion context). Every metric below uses the
        # runtime-visible steps [L:] and is measured in RAW motion units -- what the renderer
        # receives -- because a large NORMALIZED value can simply mean a dimension with a small
        # motion_std. The safe raw limit is the original adapter's raw maximum on this audio plus
        # twice the largest data expression offset.
        std, mean = tm.motion_std.cpu(), tm.motion_mean.cpu()
        off_max = max([float(peak[e].norm()) for e in range(1, 6) if float(peak[e].norm()) > 1e-6] or [0.0])
        raw_margin = 2.0 * off_max if off_max > 1e-6 else 6.0
        norm_max, raw_max, startup, base_raw_max = 0.0, 0.0, 0.0, 0.0
        lips, dsp = [], {}
        with torch.no_grad():
            for cf in sorted({1.0, dcfg, 2.0}):        # cf, not cfg: cfg is the StudentConfig
                nul_full = free(NULL_IDX, cf)
                if L > 0:
                    startup = max(startup, float(nul_full[:L].abs().max()))
                nul = nul_full[L:]
                gnul = nul * gain
                norm_max = max(norm_max, float(gnul.abs().max()))
                nul_raw = gnul.reshape(-1, 32).cpu() * std + mean
                base_raw_max = max(base_raw_max, float(nul_raw.abs().max()))
                vb = nul.reshape(-1, 64)
                vb = vb[1:] - vb[:-1]
                vb = (vb - vb.mean(0)).flatten()
                for e in range(1, 6):
                    fr_full = free(e, cf)
                    if L > 0:
                        startup = max(startup, float(fr_full[:L].abs().max()))
                    fr = fr_full[L:]
                    gfr = fr * gain
                    norm_max = max(norm_max, float(gfr.abs().max()))
                    raw_fr = gfr.reshape(-1, 32).cpu() * std + mean
                    raw_max = max(raw_max, float(raw_fr.abs().max()))
                    va = fr.reshape(-1, 64)
                    va = va[1:] - va[:-1]
                    va = (va - va.mean(0)).flatten()
                    lips.append(float((va * vb).sum() / (va.norm() * vb.norm()).clamp_min(1e-8)))
                    # RAW displacement of the label (mean cancels; the service's motion gain applies)
                    dsp[e] = dsp.get(e, 0.0) + float(((fr.reshape(-1, 32).mean(0).cpu() -
                                                       nul.reshape(-1, 32).mean(0).cpu()) * gain * std).norm()) / 3.0
        raw_limit = base_raw_max + raw_margin
        print(f"  [info] test voice (runtime-visible steps, motion_gain={gain:.2f}): raw max|motion|={raw_max:.2f} "
              f"(limit {raw_limit:.1f} = base {base_raw_max:.1f} + {raw_margin:.1f}), "
              f"normalized max|motion|={norm_max:.2f}, lip-sync vel corr={_mean(lips):.3f}, "
              f"warm-up max|motion|={startup:.2f} (discarded by the runtime), raw displacements "
              + json.dumps({EMOTION_NAMES[e]: round(v, 1) for e, v in dsp.items()}))
        check("9a stable on the test voice (raw motion within the renderer-safe limit)",
              math.isfinite(raw_max) and raw_max <= raw_limit,
              f"raw max|motion|={raw_max:.2f} (limit {raw_limit:.1f})")
        check("9b lip-sync preserved on the test voice", _mean(lips) >= 0.6,
              f"vel corr={_mean(lips):.3f}")
        ok_off = {e: float(peak[e].norm()) for e in range(1, 6) if float(peak[e].norm()) > 1e-6}
        if ok_off:
            ratio = max(dsp[e] / ok_off[e] for e in ok_off)
            check("9c expression size within 4x the data offsets (raw units)", ratio < 4.0,
                  f"max ratio={ratio:.2f}")
        # 9d TRUE stability: free-run WITHOUT the clamp. The clamp is a runtime safety net, not a
        # crutch -- a pack that only stays in range because of it is exaggerated / pinned and must
        # not be exported. (The open-loop design in QWEN_EMOTION_V3 is what makes this pass.)
        tm.set_runtime(clamp=0.0)
        raw_max_unc, norm_max_unc, startup_raw = 0.0, 0.0, 0.0
        with torch.no_grad():
            for cf in sorted({1.0, dcfg, 2.0}):
                for e in range(1, 6):
                    fr_full = free(e, cf)
                    if L > 0:
                        startup_raw = max(startup_raw, float(fr_full[:L].abs().max()))
                    fr = fr_full[L:]
                    gfr = fr * gain
                    norm_max_unc = max(norm_max_unc, float(gfr.abs().max()))
                    raw_fr = gfr.reshape(-1, 32).cpu() * std + mean
                    raw_max_unc = max(raw_max_unc, float(raw_fr.abs().max()))
        tm.set_runtime(clamp=float(ep.get("motion_clamp") or 0.0))
        check("9d stable WITHOUT the clamp (true raw-motion stability)",
              math.isfinite(raw_max_unc) and raw_max_unc <= raw_limit,
              f"unclamped raw max|motion|={raw_max_unc:.2f} (limit {raw_limit:.1f}; "
              f"normalized {norm_max_unc:.2f}, warm-up {startup_raw:.2f}, discarded)")

    # 10 residual target + checkpoint selection (CPU math, no training)
    try:
        from qwen_avatar.train_emotion import select_score, slow_component
        x10 = torch.arange(2 * 10 * 4, dtype=torch.float32).reshape(2, 10, 4)
        m10 = torch.ones(2, 10, dtype=torch.bool)
        m10[0, -3:] = False
        s1 = slow_component(x10, m10, 1)
        check("10a slow win=1 is identity", torch.equal(s1, x10))
        s3 = slow_component(x10, m10, 3)
        mid = (x10[0, 4] + x10[0, 5] + x10[0, 6]) / 3.0
        check("10b slow averages the window", torch.allclose(s3[0, 5], mid, atol=1e-5),
              f"max|d|={float((s3[0, 5] - mid).abs().max()):.2e}")
        # masked-out tail: a masked frame is estimated from its valid neighbours only
        # (position 7 sees frames 6,7,8 with mask 1,0,0 -> exactly frame 6, never averaged with 0)
        check("10c masked frames are excluded", torch.allclose(s3[0, 7], x10[0, 6], atol=1e-5),
              f"max|d|={float((s3[0, 7] - x10[0, 6]).abs().max()):.2e}")
        ev_good = {"probe_cos": 0.8, "ood_stable": True, "ood_lipsync": 0.9,
                   "ood_probe_cos": 0.85, "ood_probe_strength": 0.9, "val_loss": 1.0}
        check("10d stable_score prefers the better probe",
              select_score(ev_good, "stable_score") > select_score({**ev_good, "ood_probe_cos": 0.5},
                                                                   "stable_score"))
        check("10e an unstable pack can never be best",
              select_score({**ev_good, "ood_stable": False}, "stable_score") < -1e8)
        check("10f bad lip-sync can never be best",
              select_score({**ev_good, "ood_lipsync": 0.2}, "stable_score") < -1e8)
        check("10i equal probe: the pack with the better lip-sync wins",
              select_score({**ev_good, "ood_lipsync": 0.95}, "stable_score")
              > select_score({**ev_good, "ood_lipsync": 0.91}, "stable_score"))
        check("10j ... but a clearly better probe still beats a slightly better lip-sync",
              select_score({**ev_good, "ood_probe_cos": 0.9, "ood_lipsync": 0.9}, "stable_score")
              > select_score({**ev_good, "ood_probe_cos": 0.8, "ood_lipsync": 1.0}, "stable_score"))
        check("10g val_loss mode keeps the old behaviour",
              select_score({"val_loss": 0.5}, "val_loss") > select_score({"val_loss": 0.9}, "val_loss"))
        # 10h EmotionLoss forward/backward in BOTH modes on the synthetic student (shapes, finite
        # loss, gradients only in LoRA/emotion) -- incl. the guidance-feedback ss pass
        from qwen_avatar.train_emotion import EmotionLoss
        from qwen_avatar.emotion import base_model_from_pack
        tm10 = build_from_base(base_pack)
        apply_emotion_lora(tm10, rank=8, alpha=16, dropout=0.0, verbose=False)
        tm10 = tm10.to(dev)
        bs10 = base_model_from_pack(base_pack).to(dev).eval()
        lm10 = EmotionLoss(tm10, bs10)
        B10, T10 = 3, 12
        x10b = torch.randn(B10, T10, cfg.helium_dim, device=dev)
        y10b = torch.randn(B10, T10, 2, 32, device=dev)
        p10b = torch.randn(B10, T10, 64, device=dev)
        pv10 = torch.ones(B10, T10, dtype=torch.bool, device=dev)
        m10b = torch.ones(B10, T10, dtype=torch.bool, device=dev)
        ids10 = torch.tensor([1, NULL_IDX, 3], device=dev)
        dw10 = torch.tensor([1.0, 0.0, 1.0], device=dev)
        nw10 = torch.tensor([0.0, 1.0, 0.0], device=dev)
        sw10 = torch.zeros(B10, device=dev)
        a10 = {"w_l1": 0.5, "w_vel": 2.0, "w_expr": 1.0, "w_swap": 2.0, "w_preserve": 1.0, "ss_w": 0.5}
        for mode, res in (("residual", {"win": 3, "bias": torch.zeros(64, device=dev),
                                        "off_norm": torch.zeros(7, 64, device=dev),
                                        "ctx_noise": 0.05}), ("full", None)):
            tm10.zero_grad(set_to_none=True)
            lm10.residual = res
            loss10, logs10 = lm10(x10b, p10b, p10b, pv10, y10b, m10b, ids10, dw10, nw10, sw10, a10)
            loss10.backward()
            bad10 = [n for n, p in tm10.named_parameters()
                     if p.grad is not None and not (".lora_" in n or n.startswith("emotion."))]
            keys10 = {"frame", "mse", "expr", "swap_expr", "preserve"} |                 ({"ss_frame", "ss_expr"} if res is None else set())
            check(f"10h {mode}: finite loss, grads only in LoRA/emotion",
                  bool(torch.isfinite(loss10)) and not bad10 and keys10 <= set(logs10),
                  f"loss={float(loss10):.3f} bad={bad10[:3]}")
    except ImportError as e10:
        print(f"  [info] residual/selection tests skipped: {e10}")

    n_ok = sum(OK)
    print(f"[test_emotion] {n_ok}/{len(OK)} checks passed", flush=True)
    sys.exit(0 if n_ok == len(OK) else 1)


if __name__ == "__main__":
    main()
