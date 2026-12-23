"""CPU test of qwen_avatar.teacher_videos (the stage A test videos of notebook 05a).

    python tools/dev/test_teacher_videos_cpu.py

REAL: the shipped AudioMotionEngine.step/run_clip + try19 sampler (synthetic student), the shipped emotion.eased_offset,
emotion_data.load_index, preview.write_video, the whole main() with its argument parsing, file writing and checks.
STUB: Mimi and the two full renderers (a 'renderer' that draws the motion into pixels, one per checkpoint name).
Proves the plumbing, the arithmetic and the failure handling; NOT image quality and NOT the real GPU weights.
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
import qwen_avatar.engine as EN                                                 # noqa: E402
import qwen_avatar.teacher_videos as TV                                         # noqa: E402
import qwen_avatar.train_emotion_renderer as TR                                 # noqa: E402
from qwen_avatar.emotion import OFFSET_EASE, eased_offset                       # noqa: E402
from qwen_avatar.features import ContextStack                                   # noqa: E402
from qwen_avatar.test_emotion import synthetic_base                             # noqa: E402

n_ok = 0
STEP = TV.STEP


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

# ---- 1. the eased offset is the live engine's arithmetic
check("the module's ease constant equals the engine's (emotion.OFFSET_EASE)", TV.EASE == OFFSET_EASE, f"{TV.EASE} vs {OFFSET_EASE}")
offs = torch.randn(7, 32) * 2.0
talk = rng.normal(size=(80, 32)).astype(np.float32)
m = TV.emotion_motions(talk, offs.numpy(), 1.0)
check("emotion_motions returns neutral + the five emotions, in order", list(m) == ["neutral", "happy", "sad", "angry", "surprise", "disgust"])
check("'neutral' is the talking motion itself, untouched", np.array_equal(m["neutral"], talk))
ref = eased_offset(offs[1:6], 40)                                   # the shipped function: [5, 80, 32]
for i, nm in enumerate(["happy", "sad", "angry", "surprise", "disgust"]):
    check(f"{nm}: talking motion + the shipped eased_offset, frame for frame", np.allclose(m[nm] - talk, ref[i].numpy(), atol=1e-5),
          f"max diff {np.abs(m[nm] - talk - ref[i].numpy()).max():.2e}")
check("the offset starts near 0 and converges to the target (no pop at the start of the clip)",
      float(np.abs(m["happy"][0] - talk[0]).max()) < 0.2 * float(offs[1].abs().max())
      and float(np.abs(m["happy"][-1] - talk[-1] - offs[1].numpy()).max()) < 0.01 * float(offs[1].abs().max()) + 0.05)
m2 = TV.emotion_motions(talk, offs.numpy(), 2.0)
check("the strength scales the offset linearly", np.allclose(m2["sad"] - talk, 2.0 * (m["sad"] - talk), atol=1e-5))
m3 = TV.emotion_motions(talk, offs.numpy(), 1.0, ease=False)
check("without easing the full offset is added from frame 0", np.allclose(m3["angry"] - talk, offs[3].numpy()[None], atol=1e-6))
mo = TV.emotion_motions(talk[:61], offs.numpy())
check("an odd number of frames is handled (no shape error)", all(v.shape == (61, 32) for v in mo.values()))
check("offsets of the wrong shape are refused", raises(lambda: TV.emotion_motions(talk, np.zeros((4, 32))), ValueError)
      and raises(lambda: TV.emotion_motions(talk, np.zeros((7, 16))), ValueError))

# ---- 2. helpers
a_ = torch.rand(10, 3, 64, 64)
check("frame_difference of identical renders is 0 and of different ones is positive",
      TV.frame_difference(a_, a_) == 0.0 and TV.frame_difference(a_, 1 - a_) > 10.0)
check("sanity flags a blank render, a frozen render and a NaN render",
      TV.sanity(torch.full((6, 3, 8, 8), 0.5))["blank"] and TV.sanity(torch.rand(1, 3, 8, 8).repeat(6, 1, 1, 1))["frozen"]
      and not TV.sanity(torch.full((4, 3, 8, 8), float("nan")))["finite"])
check("sanity passes a healthy moving render", not any(TV.sanity(torch.rand(6, 3, 16, 16))[k] for k in ("blank", "frozen"))
      and TV.sanity(torch.rand(6, 3, 16, 16))["finite"])
t = TV.to_tile(torch.rand(3, 3, 64, 64), 32)
check("to_tile gives uint8 [F,T,T,3]", t.shape == (3, 32, 32, 3) and t.dtype == np.uint8)
sb = TV.side_by_side(t, t, "L", "R", lambda im, txt: im)
check("side_by_side puts the two panels next to each other", sb.shape == (3, 32, 64, 3))
check("side_by_side trims to the shorter video", TV.side_by_side(t, t[:2], "L", "R").shape == (2, 32, 64, 3))

# ---- 3. main() end to end: the REAL engine path + stub Mimi / stub full renderers
t19 = EN.t19
t19.STUDENT_GRAPH = False
t19.RENDER_FP16 = False
tmp = Path(tempfile.mkdtemp(prefix="teacher_videos_"))
base = tmp / "final.pt"
synthetic_base(base, k=2, L=2)
model, cfg = t19.load_student(str(base), torch.device("cpu"))


class StubMimi:
    def reset(self):
        pass

    def step(self, x):
        x = x.reshape(-1)
        e = 10 * torch.log10(x.reshape(8, -1).pow(2).mean(-1) + 1e-12).clamp_min(-70.0)
        amp = float(x.abs().mean())
        return torch.cat([torch.sin(torch.arange(512, dtype=torch.float32) * 0.1 + amp * 40.0) * amp * 8.0, e]).view(1, -1)


REAL_ENGINE = EN.AudioMotionEngine          # captured BEFORE the name is patched below


class FakeEngine:
    """Stands in for AudioMotionEngine's __init__ (which needs real weights) but IS the shipped step / run_clip / reset."""
    def __new__(cls, student_ckpt, renderer_path, mimi_path, device="cpu", warmup=False, **kw):
        eng = object.__new__(REAL_ENGINE)
        eng.device = torch.device("cpu")
        eng.k, eng.L = 2, 2
        eng.emotion_pack, eng._emo_pending = None, None
        eng.model, eng.cfg, eng.gain, eng.blend_frames = model, cfg, 1.2, 6
        eng.sampler = t19.make_student_sampler(model, cfg, blend_frames=6, jump_thresh=float("inf"), mouth_close=0.0,
                                               ref_x=None, motion_gain=1.2)
        eng.holder = SimpleNamespace(device=eng.device, stream_state=None, abs_frame=0)
        eng.fx, eng.ctx = StubMimi(), ContextStack(2, torch.zeros(520))
        eng.timing = {"feat_student_ms": 0.0, "render_ms": 0.0}
        return eng


class FakeTeacher:
    """'Renderer' = the motion drawn into pixels; the fine-tuned one draws it 2x stronger so the two differ."""
    made = []

    def __init__(self, ckpt, ref, blink, device, imtalker_dir, blink_mode, tone_fix=False):
        self.gain = 2.0 if "ft" in Path(ckpt).name else 1.0
        self.blink_len = 10 if blink else 0
        FakeTeacher.made.append((Path(ckpt).name, blink, blink_mode))

    def render(self, motion, phase=None):
        B = motion.shape[0]
        img = torch.full((B, 3, 64, 64), 0.5)
        img[:, 0] += (motion[:, 3].view(B, 1, 1) * 0.05 * self.gain).clamp(-0.4, 0.4)
        img[:, 1] += torch.sin(torch.arange(64.0))[None, None, :] * 0.05
        if phase is not None:
            img[:, 2] += phase.float().view(B, 1, 1) / 20.0
        return img.clamp(0, 1)


def write_wav(path, samples):
    import wave
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(np.asarray(samples, np.int16).tobytes())


for nm in ("renderer.ckpt", "renderer_avatar_ft.ckpt", "ref.jpeg", "renderer_narrow.pt", "mimi.safetensors", "blink_motion.pt"):
    (tmp / nm).write_bytes(b"x")
data = tmp / "data"
data.mkdir()
(data / "index.json").write_text(json.dumps({"clips": [], "offsets": {"peak": offs.tolist()}}))
tt = np.arange(24000 * 3) / 24000
gate = np.repeat((np.sin(np.arange(75) / 4.0) > -0.2).astype(np.float32), STEP)[: tt.size]
wav, short = tmp / "test.wav", tmp / "short.wav"
write_wav(wav, np.sin(2 * np.pi * 190 * tt) * 0.35 * gate * 32767)
write_wav(short, np.zeros(5000))
out = tmp / "out"
common = ["--base", str(base), "--mimi", str(tmp / "mimi.safetensors"), "--narrow", str(tmp / "renderer_narrow.pt"),
          "--orig", str(tmp / "renderer.ckpt"), "--ft", str(tmp / "renderer_avatar_ft.ckpt"), "--ref", str(tmp / "ref.jpeg"),
          "--emotion_data", str(data), "--out", str(out), "--tile", "48", "--device", "cpu", "--seconds", "3"]


EN_orig, TR_orig = EN.AudioMotionEngine, TR.Teacher
EN.AudioMotionEngine, TR.Teacher = FakeEngine, FakeTeacher
try:
    rc = TV.main(common + ["--wav", str(wav), "--wav", str(short), "--wav", str(tmp / "missing.wav"),
                           "--blink", str(tmp / "blink_motion.pt")])
    vids = sorted(p.name for p in out.glob("*_original_vs_finetuned.*") if p.suffix in (".mp4", ".avi"))
    rep = json.loads((out / "test_videos.json").read_text())
    clip = rep["clips"]["test"]
    check("main() succeeds with one usable wav, one too-short wav and one missing wav (the bad ones are skipped, not fatal)", rc == 0)
    check("one video per emotion (neutral + 5) for the usable clip, none for the skipped ones",
          len(vids) == 6 and all(v.startswith("test_") for v in vids), str(vids))
    check("both renderers were built from the right checkpoints, original first, with the blink composite",
          [m[0] for m in FakeTeacher.made] == ["renderer.ckpt", "renderer_avatar_ft.ckpt"]
          and all(m[1] and m[2] == "delta" for m in FakeTeacher.made), str(FakeTeacher.made))
    check("test_videos.json records every video and, per emotion, the renderer difference and the health numbers",
          len(rep["videos"]) == 6 and set(clip) == {"neutral", "happy", "sad", "angry", "surprise", "disgust"}
          and all("original" in v and "finetuned" in v for v in clip.values()))
    check("the two renderers really differ for the SAME motion (so the panels are not accidentally identical)",
          all(v["renderer_difference_0_255"] > 0.5 for v in clip.values()),
          str({k: round(v["renderer_difference_0_255"], 2) for k, v in clip.items()}))
    check("healthy renders: no blank / frozen / non-finite problems reported", rep["problems"] == [], str(rep["problems"]))
    import cv2
    sheet = cv2.imread(str(out / "contact_sheet_original_vs_finetuned.png"))
    check("the contact sheet is written: one row per emotion, original | fine-tuned side by side (tile 48 -> 24 px halves), not blank",
          sheet is not None and sheet.shape[1] >= 2 * 24 and sheet.shape[0] >= 6 * 24 and float(sheet.std()) > 5.0,
          str(None if sheet is None else sheet.shape))
    check("an emotion video differs from the neutral one (the offset is applied to the motion)",
          abs(clip["sad"]["original"]["mean"] - clip["neutral"]["original"]["mean"]) > 1e-5)

    # ---- 4. failure handling
    FakeTeacher.made.clear()
    bad_ft = [x if x != str(tmp / "renderer_avatar_ft.ckpt") else str(tmp / "nope.ckpt") for x in common]
    check("a missing fine-tuned checkpoint stops with a clear message before anything is rendered",
          raises(lambda: TV.main(bad_ft + ["--wav", str(wav)])) and not FakeTeacher.made)
    (data / "index.json").write_text(json.dumps({"clips": []}))
    check("emotion data without expression offsets stops with a clear message", raises(lambda: TV.main(common + ["--wav", str(wav)])))
    (data / "index.json").write_text(json.dumps({"clips": [], "offsets": {"peak": offs.tolist()}}))
    check("only unusable audio stops with a clear message (nothing is rendered)",
          raises(lambda: TV.main(common + ["--wav", str(short)])) and not FakeTeacher.made)
    FakeTeacher.made.clear()
    TV.main([x if x != str(out) else str(tmp / "out2") for x in common] + ["--wav", str(wav)])
    check("without --blink no blink composite is requested (the comparison stays like for like)",
          len(FakeTeacher.made) == 2 and all(m[1] is None and m[2] == "none" for m in FakeTeacher.made), str(FakeTeacher.made))
finally:
    EN.AudioMotionEngine, TR.Teacher = EN_orig, TR_orig
print(f"\nALL {n_ok} TEACHER-VIDEO CHECKS PASSED")

