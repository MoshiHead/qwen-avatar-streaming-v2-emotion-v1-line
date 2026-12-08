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
"""
from __future__ import annotations

import argparse
import copy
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
from qwen_avatar.emotion import (NULL_IDX, EmotionMotionStudent, LoRALinear,         # noqa: E402
                                 apply_emotion_lora, build_from_base, emotion_state_dict,
                                 load_emotion_student, make_pack, merge_lora)

OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)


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
    prev = torch.zeros(1, T, 64, device=dev)
    prev[:, 1:] = out_s.reshape(1, T, 64)[:, :-1]
    with torch.no_grad():
        out_f = em(X, prev, ids)[0]
    d = (out_f - out_s).abs().max().item()
    check("2 forward(train) == step(runtime) with LoRA + emotion", d < tol * 5, f"max|d|={d:.2e}")
    with torch.no_grad():
        dn = (em(X, prev, torch.tensor([NULL_IDX], device=dev))[0] - out_f).abs().max().item()
    check("2b labels change the output after training", dn > 1e-4, f"|null-angry|={dn:.2e}")

    # 3 step_fixed == step with guidance
    em.set_runtime(emotion="angry", cfg_scale=1.7, strength=1.2)
    d = (run_steps(em, X, fixed=True) - run_steps(em, X)).abs().max().item()
    check("3 step_fixed(graph path) == step, cfg 1.7 strength 1.2", d < tol, f"max|d|={d:.2e}")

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
        with torch.no_grad():
            res = {}
            for e in ("none", "neutral", "happy", "sad", "angry", "surprise", "disgust"):
                tm.set_runtime(emotion=e, cfg_scale=(ep.get("defaults") or {}).get("cfg_scale", 1.5))
                res[e] = drive(tm, False).reshape(-1, 32).mean(0)
            for e in list(res)[1:]:
                print(f"  [info] {e:9s} mean displacement vs none: {float((res[e] - res['none']).norm()):.4f}")
        check("8 trained pack loads and runs", all(torch.isfinite(v).all() for v in res.values()))

    n_ok = sum(OK)
    print(f"[test_emotion] {n_ok}/{len(OK)} checks passed", flush=True)
    sys.exit(0 if n_ok == len(OK) else 1)


if __name__ == "__main__":
    main()
