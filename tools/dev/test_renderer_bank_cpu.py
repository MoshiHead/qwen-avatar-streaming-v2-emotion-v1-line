"""CPU integration test of the motion bank (torch CPU, synthetic base adapter + synthetic LoRA pack + data).

    python tools/dev/test_renderer_bank_cpu.py

build_bank produces the training motion of B1 / B2, so it must reproduce the LIVE motion path exactly. This runs
the real EmotionMotionStudent, the real emotion pack loader and the real bank builder on a tiny synthetic setup and
checks: the 'gen' sequences equal what the preview / comparison-video path (emotion_preview.motions_for_feats,
the engine's arithmetic) produces for the same audio features, the base sequences equal the original adapter,
shapes / categories / range guard / hash, and that the early stage needs no LoRA.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "niloys"))
import qwen_avatar.train_emotion_renderer as TR                           # noqa: E402
from qwen_avatar.emotion import (NULL_IDX, apply_emotion_lora, build_from_base, emotion_state_dict,  # noqa: E402
                                 load_emotion_student, make_pack)
from qwen_avatar.emotion_preview import motions_for_feats                 # noqa: E402
from qwen_avatar.test_emotion import randomize_emotion, synthetic_base    # noqa: E402

n_ok = 0


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


torch.manual_seed(0)
tmp = Path(tempfile.mkdtemp(prefix="bank_test_"))
K, L, N = 2, 2, 60
base_path = tmp / "base.pt"
base_pack = synthetic_base(base_path, k=K, L=L)
offs = torch.zeros(7, 32)
for e in range(1, 6):
    offs[e] = torch.randn(32) * 2.0
em = build_from_base(base_pack)
apply_emotion_lora(em, rank=8, alpha=16, dropout=0.0, verbose=False)
randomize_emotion(em, 0.05)
with torch.no_grad():
    em.emotion.latent_offsets.copy_(offs)
pack = make_pack(emotion_state_dict(em), base_path=base_path, base_pack=base_pack,
                 lora={"rank": 8, "alpha": 16, "dropout": 0.0}, step=5, ev={},
                 defaults={"emotion": "none", "cfg_scale": 1.5, "strength": 1.0, "offset": 1.0},
                 offsets={"peak": offs.tolist()}, motion_clamp=16.0)
pack_path = tmp / "emotion_adapter.pt"
torch.save(pack, pack_path)

# ---- synthetic data folder (the layout qwen_avatar.emotion_data writes)
data = tmp / "data"
data.mkdir()
clips = []
for i in range(14):
    emo = i % 6
    nm = f"clip{i:02d}"
    rt = (torch.randn(1, 32) * 0.3 + torch.randn(N * 2, 32) * 0.1 + offs[emo]).numpy().reshape(N, 2, 32).astype(np.float32)
    np.save(data / f"{nm}.motion.npy", rt)
    np.save(data / f"{nm}.feats.npy", (torch.randn(1, N, 520) * 0.5).numpy().astype(np.float16))
    clips.append({"name": nm, "stem": nm, "emotion": emo, "speaker": None, "n": N, "val": i in (12, 13)})
(data / "index.json").write_text(json.dumps({"clips": clips, "offsets": {"peak": offs.tolist()}}))


def make_args(**kw):
    d = dict(emotion_data=str(data), base=str(base_path), emotion_pack=str(pack_path), gen_clips=0, gen_cfgs="1.5",
             seed=0, default_offset=1.0, p_offset_gen=0.0, n_trans=8, n_offset_bank=6)
    d.update(kw)
    return argparse.Namespace(**d)


dev = torch.device("cpu")
logs = []
bank_f = TR.build_bank(make_args(), dev, logs.append, "final")
bank_e = TR.build_bank(make_args(emotion_pack=""), dev, logs.append, "early")
S = bank_f["seqs"]
base_l = torch.load(base_path, map_location="cpu", weights_only=False)
model, _c, _bp, _ep = load_emotion_student(base_path, pack_path, dev, verbose=False)
gain = float(base_l.get("suggested_gain", 1.0))
PAD = base_l["audio_features"]["pad"]


def feats_of(nm):
    return torch.from_numpy(np.load(data / f"{nm}.feats.npy")[0].astype(np.float32))


check("final bank: every category is populated", all(len(S[c]["m"]) > 0 for c in range(5)),
      str({TR.CAT_NAMES[c]: len(S[c]["m"]) for c in range(5)}))
check("early bank: no LoRA output (needs no emotion pack)",
      len(bank_e["seqs"][1]["m"]) == 0 and len(bank_e["seqs"][2]["m"]) > 0)
check("real clips keep their 2 frames / step shape", S[0]["m"][0].shape == (2 * N, 32))
check("generated sequences drop the L warm-up steps (2L frames)", S[2]["m"][0].shape == (2 * (N - L), 32),
      str(tuple(S[2]["m"][0].shape)))
check("crossfade sequences are 75 frames", all(m.shape == (75, 32) for m in S[3]["m"]))
check("all bank motion is finite", all(bool(torch.isfinite(m).all()) for c in S for m in S[c]["m"]))

# ---- the bank's LoRA output == the preview / video path == the engine arithmetic
worst = 0.0
for gi in range(len(S[1]["m"])):
    e = S[1]["emo"][gi]
    ref = motions_for_feats(model, feats_of(S[1]["name"][gi]), K, L, PAD, [e], 1.5, 1.0, gain, 0.0, None)[0]
    worst = max(worst, float((ref - S[1]["m"][gi]).abs().max()))
check("bank LoRA output == emotion_preview.motions_for_feats (guidance, clamp, gain, denorm), every clip / emotion",
      worst < 1e-4, f"max|d|={worst:.2e} over {len(S[1]['m'])} sequences")
# ---- ... and == the REAL service sampler (try19 make_student_sampler: gain, denorm; CPU, no CUDA graph)
from types import SimpleNamespace                                         # noqa: E402
sys.path.insert(0, str(ROOT / "src" / "niloys" / "live"))
import imtalker_try19_student_live as t19                                 # noqa: E402
from qwen_avatar.features import stack_context                            # noqa: E402
t19.STUDENT_GRAPH = False
worst, worst_b = 0.0, 0.0
for gi in (0, 7, 20, 33, 50, 63):
    e = S[1]["emo"][gi]
    model.set_runtime(emotion=e, cfg_scale=1.5, strength=1.0)
    x = stack_context(feats_of(S[1]["name"][gi]).float(), K, [float(v) for v in PAD])
    samp = t19.make_student_sampler(model, model.cfg, blend_frames=6, jump_thresh=float("inf"), mouth_close=0.0,
                                    ref_x=None, motion_gain=gain)
    holder = SimpleNamespace(device=dev, stream_state=None, abs_frame=0)
    live = torch.cat([samp(holder, x[t:t + 1], 2)[0].reshape(2, 32) for t in range(x.shape[0])])   # [2*steps, 32]
    worst = max(worst, float((live[2 * L:] - S[1]["m"][gi]).abs().max()))
check("bank LoRA output == the REAL service sampler (make_student_sampler, streaming step by step)",
      worst < 1e-3, f"max|d|={worst:.2e}")
from qwen_avatar.emotion import base_model_from_pack                     # noqa: E402
orig_model = build_from_base(base_l).eval()                  # the ORIGINAL adapter (untrained emotion head)
worst = 0.0
for bi in range(len(S[2]["m"])):
    ref = motions_for_feats(orig_model, feats_of(S[2]["name"][bi]), K, L, PAD, [NULL_IDX], 1.0, 1.0, gain, 0.0, None)[0]
    worst = max(worst, float((ref - S[2]["m"][bi]).abs().max()))
check("bank talking motion == the ORIGINAL adapter's output through the same path (preview / videos)",
      worst < 1e-4, f"max|d|={worst:.2e}")
worst = 0.0
bm = base_model_from_pack(base_l).eval()
for bi in (0, 5, 9):
    x = stack_context(feats_of(S[2]["name"][bi]).float(), K, [float(v) for v in PAD])
    samp = t19.make_student_sampler(bm, bm.cfg, blend_frames=6, jump_thresh=float("inf"), mouth_close=0.0,
                                    ref_x=None, motion_gain=gain)
    holder = SimpleNamespace(device=dev, stream_state=None, abs_frame=0)
    live = torch.cat([samp(holder, x[t:t + 1], 2)[0].reshape(2, 32) for t in range(x.shape[0])])
    worst = max(worst, float((live[2 * L:] - S[2]["m"][bi]).abs().max()))
check("bank talking motion == the plain original CausalMotionStudent through the REAL service sampler",
      worst < 1e-3, f"max|d|={worst:.2e}")
dd = float(np.mean([float((S[1]["m"][i] - S[2]["m"][S[2]["name"].index(S[1]["name"][i])]).abs().mean())
                    for i in range(len(S[1]["m"]))]))
check("the LoRA output really differs from the talking motion (the emotion is in the bank)", dd > 1e-3, f"mean|d|={dd:.4f}")

# ---- eased display offset, range guard, hash, evaluation set
bank_o = TR.build_bank(make_args(p_offset_gen=1.0), dev, logs.append, "final")
lat = [float((a - b).abs().mean()) for a, b in zip(bank_o["seqs"][1]["m"], S[1]["m"]) if a.shape == b.shape]
check("with the display offset the LoRA sequences move toward the peak offset (eased in)", np.mean(lat) > 0.1,
      f"{np.mean(lat):.3f}")
tr = torch.cat([m for c in S for m, v in zip(S[c]["m"], S[c]["val"]) if not v])
check("range guard covers every training frame (it never clips what the renderer trained on)",
      bool((tr >= bank_f["range_lo"]).all() and (tr <= bank_f["range_hi"]).all()))
check("guard is wider than the data (10 % margin)", bool((bank_f["range_hi"] > tr.max(0).values).all()))
check("bank hash depends on the stage and the options",
      bank_f["hash"] != bank_e["hash"] and bank_f["hash"] != TR.bank_hash(make_args(n_trans=9), "final"))
check("bank hash is stable", bank_f["hash"] == TR.bank_hash(make_args(), "final"))

# ---- a pack that differs ONLY in its runtime defaults (qwen_avatar.pack_defaults) is a different bank
from qwen_avatar.pack_defaults import main as pack_defaults_main            # noqa: E402
tuned_path = tmp / "emotion_adapter_tuned.pt"
pack_defaults_main(["--pack", str(pack_path), "--out", str(tuned_path), "--offset", "0.3", "--clamp", "35"])
tp = torch.load(tuned_path, map_location="cpu", weights_only=False)
op = torch.load(pack_path, map_location="cpu", weights_only=False)
check("pack_defaults changes only the runtime defaults (offset, clamp)",
      tp["defaults"]["offset"] == 0.3 and tp["motion_clamp"] == 35.0 and op["defaults"]["offset"] == 1.0
      and op["motion_clamp"] == 16.0 and tp["defaults"]["cfg_scale"] == op["defaults"]["cfg_scale"])
check("... and leaves every trained LoRA / emotion weight bit-identical",
      all(torch.equal(tp["state"][k], op["state"][k]) for k in op["state"]) and set(tp["state"]) == set(op["state"]))
check("a tuned pack loads through the runtime loader with the new offset / clamp",
      load_emotion_student(base_path, tuned_path, dev, verbose=False)[3]["defaults"]["offset"] == 0.3)
check("the bank hash tells a tuned pack from the original (same name length is not enough)",
      TR.bank_hash(make_args(emotion_pack=str(tuned_path)), "final") != bank_f["hash"])
bank_t = TR.build_bank(make_args(emotion_pack=str(tuned_path), default_offset=0.3, p_offset_gen=1.0), dev, logs.append, "final")
check("the bank follows the pack's offset (0.3 sits closer to the plain LoRA output than 1.0)",
      np.mean([float((a - b).abs().mean()) for a, b in zip(bank_t["seqs"][1]["m"], S[1]["m"]) if a.shape == b.shape])
      < np.mean(lat))
try:
    pack_defaults_main(["--pack", str(pack_path), "--out", str(pack_path)])
    check("pack_defaults refuses to overwrite the 05b export", False)
except SystemExit:
    check("pack_defaults refuses to overwrite the 05b export", True)
M, PH, idx = TR.make_eval_set(bank_f, 10, 0, n_per=8, win=16)
check("eval set from the real bank: data / offset / gen transfer sets, base / transition / gen / data windows",
      set(idx["transfer"]) == {"data", "offset", "gen"} and {"base", "transition", "gen", "data"} <= set(idx["windows"]))
check("eval 'gen' frames pair with the SAME clip's talking motion",
      all(len(idx["pair_ref"]["gen"][e]) == len(idx["transfer"]["gen"][e]) for e in idx["transfer"]["gen"]))
print(f"\nALL {n_ok} MOTION-BANK CHECKS PASSED")
