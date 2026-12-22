"""CPU wiring test of qwen_avatar.gain_sweep: the glue between the adapter engine, the renderers and the metrics.

    python tools/dev/test_gain_sweep_cpu.py

What is REAL here: the shipped AudioMotionEngine.step / run_clip, the shipped try19 sampler (with its motion gain), a
synthetic CausalMotionStudent, the shipped DistilledRenderer class, the real metric / report code.
What is a STUB: the Mimi front end (a deterministic feature function of the audio), the full renderer and the landmark
detector (a face whose mouth is driven by the pixels it is given). So this proves the plumbing and the arithmetic, NOT
image quality, NOT that the GPU path runs with the real weights, NOT that face-alignment finds this avatar's lips.
"""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "niloys"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen_avatar.diagnose_renderers as DR                                     # noqa: E402
import qwen_avatar.engine as EN                                                 # noqa: E402
import qwen_avatar.gain_sweep as G                                              # noqa: E402
import qwen_avatar.sweep_report as SR                                           # noqa: E402
import synth_face as SF                                                         # noqa: E402
from qwen_avatar.features import ContextStack                                   # noqa: E402
from qwen_avatar.test_emotion import synthetic_base                             # noqa: E402

n_ok = 0
STEP = G.STEP


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


def raises(fn, exc=SystemExit) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


torch.manual_seed(0)
rng = np.random.default_rng(0)
t19 = EN.t19
t19.STUDENT_GRAPH = False                          # what AudioMotionEngine does on a non-CUDA device
t19.RENDER_FP16 = False

# ---- 1. small helpers
check("parse_gains sorts, de-duplicates and ALWAYS includes the base gain", G.parse_gains("1.5, 1.25 ;1.25", 1.0) == [1.0, 1.25, 1.5])
check("parse_gains keeps a base gain that is already listed once", G.parse_gains("1.0,1.25", 1.0) == [1.0, 1.25])
check("parse_gains rejects text / non-positive / absurd gains",
      raises(lambda: G.parse_gains("a,b", 1.0)) and raises(lambda: G.parse_gains("0,1", 1.0)) and raises(lambda: G.parse_gains("9", 1.0)))
check("parse_box: '' -> None, a valid box -> floats", G.parse_box("") is None and G.parse_box("0.1,0.2,0.5,0.6") == (0.1, 0.2, 0.5, 0.6))
check("parse_box rejects wrong counts, text and inverted boxes",
      raises(lambda: G.parse_box("1,2,3")) and raises(lambda: G.parse_box("a,b,c,d")) and raises(lambda: G.parse_box("0.5,0.5,0.4,0.9")))
groups = ["neutral"] * 3 + ["happy"] * 3 + ["sad"] * 3
pick = G.pick_video_clips(groups, 3)
check("pick_video_clips takes one clip per emotion before a second of any (F0's first-N covered only two emotions)",
      sorted(groups[i] for i in pick) == ["happy", "neutral", "sad"], str(pick))
check("pick_video_clips never returns more clips than exist", len(G.pick_video_clips(groups, 50)) == 9 and G.pick_video_clips([], 3) == [])
check("partner_index: a clip of ANOTHER group when there is one, none for a single clip",
      groups[G.partner_index(0, 9, groups)] != "neutral" and G.partner_index(0, 1, ["a"]) is None
      and G.partner_index(0, 2, ["a", "a"]) == 1)
lo, hi = G.real_range([rng.normal(size=(40, 2, 32)), None, rng.normal(size=(30, 2, 32))])
check("real_range widens the observed min / max by 5 % of the span and ignores missing motions",
      lo.shape == (32,) and (hi > lo).all() and G.real_range([None]) == (None, None))
mi = G.motion_info(np.zeros((10, 32)), np.full(32, -1.0), np.full(32, 1.0), (np.full(32, -0.5), np.full(32, 0.5)))
check("motion_info: nothing outside the real range, nothing clipped by the guard for a zero motion",
      mi["range_violation"] == 0.0 and mi["guard_clip"] == 0.0)
mo = G.motion_info(np.full((10, 32), 2.0), np.full(32, -1.0), np.full(32, 1.0), None)
check("motion_info: everything outside -> 1.0; no guard (full renderer) -> NaN", mo["range_violation"] == 1.0 and np.isnan(mo["guard_clip"]))
check("json_default makes numpy scalars and arrays serialisable",
      json.loads(json.dumps({"a": np.float32(1.5), "b": np.int64(2), "c": np.bool_(True), "d": np.arange(3)}, default=G.json_default))
      == {"a": 1.5, "b": 2, "c": True, "d": [0, 1, 2]})

# ---- 2. the REAL engine + try19 sampler: the gain override
tmp = Path(tempfile.mkdtemp(prefix="gain_sweep_"))
base_path = tmp / "base.pt"
synthetic_base(base_path, k=2, L=2)
model, cfg = t19.load_student(str(base_path), torch.device("cpu"))


class StubMimi:
    """Deterministic 520-D feature of a 1920-sample step (what MimiFeatureStream.step returns)."""

    def reset(self):
        pass

    def step(self, x):
        x = x.reshape(-1)
        e = 10 * torch.log10(x.reshape(8, -1).pow(2).mean(-1) + 1e-12).clamp_min(-70.0)
        amp = float(x.abs().mean())
        base = torch.sin(torch.arange(512, dtype=torch.float32) * 0.1 + amp * 40.0) * amp * 8.0
        return torch.cat([base, e]).view(1, -1)


def make_engine(gain=1.2):
    """The shipped AudioMotionEngine with everything the constructor would load replaced by the synthetic student / stub."""
    eng = object.__new__(EN.AudioMotionEngine)
    eng.device = torch.device("cpu")
    eng.k, eng.L = 2, 2
    eng.emotion_pack, eng._emo_pending = None, None
    eng.model, eng.cfg = model, cfg
    eng.gain, eng.blend_frames = gain, 6
    eng.sampler = t19.make_student_sampler(model, cfg, blend_frames=6, jump_thresh=float("inf"), mouth_close=0.0, ref_x=None,
                                           motion_gain=gain)
    eng.holder = SimpleNamespace(device=eng.device, stream_state=None, abs_frame=0)
    eng.fx = StubMimi()
    eng.ctx = ContextStack(2, torch.zeros(520))
    eng.timing = {"feat_student_ms": 0.0, "render_ms": 0.0}
    return eng


def speech(n_steps=60, seed=1):
    r = np.random.default_rng(seed)
    t = np.arange(n_steps * STEP) / 24000
    gate = np.repeat((np.sin(np.arange(n_steps) / 4.0) > -0.2).astype(np.float32), STEP)
    return (0.35 * np.sin(2 * np.pi * 190 * t) * gate + 0.01 * r.normal(size=t.size)).astype(np.float32)


eng = make_engine(1.2)
pcm = (speech() * 32767).astype(np.int16)
sampler_before, gain_before = eng.sampler, eng.gain
out = G.run_adapter_gains(eng, pcm, [1.0, 1.25, 1.5])
check("run_adapter_gains returns one [n,2,32] motion per gain, aligned to the audio steps",
      sorted(out) == [1.0, 1.25, 1.5] and all(m.shape == (60, 2, 32) for m in out.values()), str({k: v.shape for k, v in out.items()}))
check("the engine's own gain and sampler are RESTORED afterwards (the engine object is not left modified)",
      eng.gain == gain_before and eng.sampler is sampler_before)
ref = make_engine(1.0).run_clip(pcm.astype(np.float32) / 32768.0)
check("the gain-1.0 run equals a plain engine.run_clip at gain 1.0 (the sweep uses the exact runtime path)",
      np.allclose(out[1.0], ref, atol=1e-6), f"max diff {np.abs(out[1.0] - ref).max():.2e}")
dev1, dev125, dev15 = (out[g].reshape(-1, 32) for g in (1.0, 1.25, 1.5))
mu = dev1.mean(0)
s1, s125, s15 = (float(np.abs(d - mu).mean()) for d in (dev1, dev125, dev15))
check("a higher gain enlarges the motion's deviation from its running mean (more articulation), monotonically",
      s1 < s125 < s15 and s15 > 1.15 * s1, f"{s1:.4f} < {s125:.4f} < {s15:.4f}")
check("the SAME audio at the SAME gain twice is bit-identical (no state leaks between runs)",
      np.array_equal(G.run_adapter_gains(eng, pcm, [1.25])[1.25], out[1.25]))

eng3 = make_engine(1.2)
try:
    G.run_adapter_gains(eng3, pcm, [1.0, float("nan")])
except Exception:                                                    # noqa: BLE001
    pass
check("even if a run raises, the engine's gain is restored", eng3.gain == 1.2)

# ---- 3. panels: stub renderers + a stub landmark detector read the SAME pixels, so the chain has a known answer
RS = 96                                                                         # stub frame size (px)


def stub_render(motion):
    """[F,32] -> uint8 [F,RS,RS,3]; dimension 3 of the motion is the mouth: it is drawn as brightness of pixel (0,0)."""
    F = motion.shape[0]
    fr = np.full((F, RS, RS, 3), 120, np.uint8)
    fr[:, 0, 0, 0] = np.clip(np.abs(motion[:, 3]) * 40.0, 0, 255).astype(np.uint8)
    yy, xx = np.mgrid[0:RS, 0:RS]
    fr[:, :, :, 1] = ((yy // 4 + xx // 4) % 2 * 60 + 80).astype(np.uint8)[None]          # texture, so sharpness is finite
    return fr


class StubExtractor:
    """face_alignment stand-in: reads the opening drawn by stub_render and returns a 68-point face with that opening."""
    low_conf = 0.55

    def __init__(self, conf=0.9):
        self.conf = conf

    def frames(self, frames, box=None):
        op = np.asarray(frames)[:, 0, 0, 0].astype(np.float64) / 255.0 * 0.4
        return SF.face(op) * (RS / 400.0) + RS / 2, np.full(len(op), self.conf), 0


class BrokenExtractor(StubExtractor):
    def frames(self, frames, box=None):
        raise RuntimeError("detector exploded")


def make_ctx(extractor=None, scorer=None):
    return G.Ctx(extractor or StubExtractor(), (10, 8, 86, 90), DR.MOUTH_BOX, (0.3, 0.5, 0.7, 0.9), scorer, size=RS)


audio = G.ClipAudio(pcm)
ctx = make_ctx()
mot = np.zeros((120, 32), np.float32)
env = audio.env(120)
mot[:, 3] = env / env.max() * 4.0                                              # mouth follows the speech loudness
res, ex = G.evaluate_panel(stub_render(mot), audio, ctx, {"range_violation": 0.0, "guard_clip": float("nan")})
check("evaluate_panel: landmarks, articulation, stability, face, proxy and quality are all produced",
      all(k in res for k in ("lm", "art", "stab", "face", "proxy", "quality")) and res["n_frames"] == 120, str(sorted(res)))
check("a mouth drawn from the loudness is measured as following the speech (landmark articulation correlation > 0.9)",
      res["art"]["corr"]["hp_best_corr"] > 0.9, f"{res['art']['corr']['hp_best_corr']:.2f}")
check("the landmark confidence and the motion info are carried into the result",
      abs(res["lm"]["conf_mean"] - 0.9) < 1e-9 and res["motion"]["range_violation"] == 0.0)
check("a steady (stub) head has no jitter", res["stab"]["head_jitter"] < 1e-6)
check("the extras carry the opening curve, envelope and landmarks for the plots",
      ex["opening"].shape == (120,) and ex["env"].shape == (120,) and ex["lms"].shape == (120, 68, 2))
frozen_res, _ = G.evaluate_panel(stub_render(np.zeros((120, 32), np.float32)), audio, ctx)
check("a frozen mouth is reported motionless (the F0 lesson: never dropped as NaN)", frozen_res["art"]["corr"]["motionless"])
br, _ = G.evaluate_panel(stub_render(mot), audio, make_ctx(BrokenExtractor()))
check("a detector that raises is RECORDED (lm.error, NaN confidence) and the other measurements still run",
      "error" in br["lm"] and np.isnan(br["lm"]["conf_mean"]) and "proxy" in br and "quality" in br)
one = [{"panels": {"full|g1.00": br}}]
gate = SR.validity(one, ["full|g1.00"], SR.summarize_panels(one, ["full|g1.00"]))
check("so the landmark gate FAILS for that panel instead of the whole run crashing", not gate["landmarks"]["ok"])
print(f"\nALL {n_ok} GAIN-SWEEP WIRING CHECKS PASSED")

