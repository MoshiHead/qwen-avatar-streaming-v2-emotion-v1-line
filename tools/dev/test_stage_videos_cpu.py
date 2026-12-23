"""CPU test of the stage-test GENERATION + ORCHESTRATION (qwen_avatar.stage_test_videos): all three stages, end to end through main().

    python tools/dev/test_stage_videos_cpu.py

REAL: argument parsing, input checks, fingerprints, the shipped AudioMotionEngine.step/run_clip + try19 sampler (synthetic student),
the shipped EmotionMotionStudent + emotion pack loader + emotion_preview.motions_for_feats (synthetic base + LoRA pack), the shipped
DistilledRenderer class (tiny, random weights) through emotion_preview.render_motion incl. range guard and blink phase, the
teacher_videos motion / render code, preview.write_video, every metric, the issue detection and the whole report, the SKIPPED /
PARTIAL / FAILED paths, the GPU-out-of-memory retry, the exit codes.
STUB: Mimi, the full IMTRenderer (a 'renderer' that draws the motion into pixels) and the landmark detector (landmarks 'off').
NOT tested: real checkpoints, a GPU, face-alignment on the real avatar, image quality - see the README.
"""
import json
import sys
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "niloys"))
import qwen_avatar.emotion_preview as EP                                        # noqa: E402
import qwen_avatar.engine as EN                                                 # noqa: E402
import qwen_avatar.stage_test_videos as SV                                      # noqa: E402
import qwen_avatar.train_emotion_renderer as TR                                 # noqa: E402
from qwen_avatar import features as FE                                          # noqa: E402
from qwen_avatar.emotion import apply_emotion_lora, build_from_base, emotion_state_dict, make_pack  # noqa: E402
from qwen_avatar.features import ContextStack                                   # noqa: E402
from qwen_avatar.test_emotion import randomize_emotion, synthetic_base          # noqa: E402
from student.renderer import build                                              # noqa: E402

n_ok = 0
STEP, R, BL = 1920, 64, 10


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


torch.manual_seed(0)
t19 = EN.t19
t19.STUDENT_GRAPH = False
t19.RENDER_FP16 = False
tmp = Path(tempfile.mkdtemp(prefix="stage_videos_"))
base_path = tmp / "final.pt"
base_pack = synthetic_base(base_path, k=2, L=2)
model, cfg = t19.load_student(str(base_path), torch.device("cpu"))
offs = torch.zeros(7, 32)
for e in range(1, 6):
    offs[e] = torch.randn(32) * 2.0
em = build_from_base(base_pack)
apply_emotion_lora(em, rank=8, alpha=16, dropout=0.0, verbose=False)
randomize_emotion(em, 0.05)
with torch.no_grad():
    em.emotion.latent_offsets.copy_(offs)
pack = make_pack(emotion_state_dict(em), base_path=base_path, base_pack=base_pack, lora={"rank": 8, "alpha": 16, "dropout": 0.0}, step=7,
                 ev={}, defaults={"emotion": "none", "cfg_scale": 1.5, "strength": 1.0, "offset": 0.5}, offsets={"peak": offs.tolist()},
                 motion_clamp=16.0)
PACK = tmp / "emotion_adapter.pt"
torch.save(pack, PACK)


def tiny_renderer(path, seed):
    torch.manual_seed(seed)
    c = dict(motion_dim=32, res=R, out_res=R, base_ch=8, start=2, widths=(8, 8, 8, 8, 8, 8), blink_len=BL)
    D = build(**c)
    D.set_base(torch.full((3, R, R), 0.55), torch.randn(32) * 0.3, torch.rand(32) + 0.5)
    with torch.no_grad():
        D.to_rgb.weight.normal_(0, 0.05)
    torch.save({"cfg": c, "model": D.state_dict(), "step": 1,
                "emotion_renderer": {"range_guard": [[-50.0] * 32, [50.0] * 32], "stage": "final", "gate_pass": True}}, path)


tiny_renderer(tmp / "renderer_early.pt", 1)
tiny_renderer(tmp / "renderer_final.pt", 2)
for nm in ("renderer.ckpt", "renderer_avatar_ft.ckpt", "renderer_narrow.pt", "mimi.safetensors", "blink_motion.pt"):
    (tmp / nm).write_bytes(b"x" * 100)
Image.fromarray(np.full((64, 64, 3), 120, np.uint8)).save(tmp / "ref.jpeg")
data = tmp / "data"
data.mkdir()
(data / "index.json").write_text(json.dumps({"clips": [], "offsets": {"peak": offs.tolist()}}))


def write_wav(path, seconds, seed=0):
    tt = np.arange(int(24000 * seconds)) / 24000
    gate = np.repeat((np.sin(np.arange(int(seconds * 12.5) + 2) / (3.0 + seed)) > -0.2).astype(np.float32), STEP)[: tt.size]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes((np.sin(2 * np.pi * (170 + 20 * seed) * tt) * 0.35 * gate * 32767).astype(np.int16).tobytes())


WAV, WAV2, SHORT = tmp / "test.wav", tmp / "second.wav", tmp / "short.wav"
write_wav(WAV, 3.2)
write_wav(WAV2, 3.2, seed=2)
write_wav(SHORT, 0.3)


class StubMimi:
    def reset(self):
        pass

    def step(self, x):
        x = x.reshape(-1)
        e = 10 * torch.log10(x.reshape(8, -1).pow(2).mean(-1) + 1e-12).clamp_min(-70.0)
        amp = float(x.abs().mean())
        return torch.cat([torch.sin(torch.arange(512, dtype=torch.float32) * 0.1 + amp * 40.0) * amp * 8.0, e]).view(1, -1)


def stub_audio_features(mimi, pcm, L, device):
    """The runtime feature path with the stub Mimi: one step per 1920 samples + L steps of silence (= emotion_preview.audio_features)."""
    n = pcm.size // STEP
    x = np.concatenate([pcm[: n * STEP].astype(np.float32), np.zeros(L * STEP, np.float32)])
    return torch.cat([mimi.step(torch.from_numpy(x[i * STEP:(i + 1) * STEP])) for i in range(n + L)])


REAL_ENGINE = EN.AudioMotionEngine


class FakeEngine:
    """Stands in for AudioMotionEngine.__init__ (needs real weights) but IS the shipped step / run_clip / reset."""
    def __new__(cls, student_ckpt, renderer_path, mimi_path, device="cpu", warmup=False, **kw):
        eng = object.__new__(REAL_ENGINE)
        eng.device = torch.device("cpu")
        eng.k, eng.L = 2, 2
        eng.emotion_pack, eng._emo_pending = None, None
        eng.model, eng.cfg, eng.gain, eng.blend_frames = model, cfg, 1.2, 6
        eng.sampler = t19.make_student_sampler(model, cfg, blend_frames=6, jump_thresh=float("inf"), mouth_close=0.0, ref_x=None,
                                               motion_gain=1.2)
        eng.holder = SimpleNamespace(device=eng.device, stream_state=None, abs_frame=0)
        eng.fx, eng.ctx = StubMimi(), ContextStack(2, torch.zeros(520))
        eng.timing = {"feat_student_ms": 0.0, "render_ms": 0.0}
        return eng


class FakeTeacher:
    """'Full renderer' = the motion drawn into pixels; the fine-tuned one draws it 2x stronger so the two differ."""
    made, fail_on = [], None

    def __init__(self, ckpt, ref, blink, device, imtalker_dir, blink_mode, tone_fix=False):
        if FakeTeacher.fail_on and FakeTeacher.fail_on in Path(ckpt).name:
            raise RuntimeError("corrupt checkpoint")
        self.gain = 2.0 if "ft" in Path(ckpt).name else 1.0
        self.blink_len = 10 if blink else 0
        FakeTeacher.made.append(Path(ckpt).name)

    def render(self, motion, phase=None):
        B = motion.shape[0]
        img = torch.full((B, 3, 64, 64), 0.5)
        img[:, 0, :20] += (motion[:, 3].view(B, 1, 1) * 0.05 * self.gain).clamp(-0.4, 0.4)
        img[:, 1] += torch.sin(torch.arange(64.0))[None, None, :] * 0.05
        img[:, 2, 34:48, 22:42] -= (motion[:, 5].abs().view(B, 1, 1) * 0.04).clamp(0, 0.4)
        return img.clamp(0, 1)


EN_orig, TR_orig, FE_orig, AF_orig = EN.AudioMotionEngine, TR.Teacher, FE.load_mimi_encoder, EP.audio_features
EN.AudioMotionEngine, TR.Teacher = FakeEngine, FakeTeacher
FE.load_mimi_encoder = lambda path, device, drop_decoder=True: StubMimi()
EP.audio_features = stub_audio_features


def argv(stage, out, wavs=(WAV,), **kw):
    a = ["--stage", stage, "--out", str(out), "--base", str(base_path), "--mimi", str(tmp / "mimi.safetensors"), "--ref", str(tmp / "ref.jpeg"),
         "--tile", "48", "--seconds", "3", "--device", "cpu", "--landmarks", "off"]
    for w in wavs:
        a += ["--wav", str(w)]
    if stage == "05a":
        a += ["--narrow", str(tmp / "renderer_narrow.pt"), "--orig", str(tmp / "renderer.ckpt"), "--ft", str(tmp / "renderer_avatar_ft.ckpt"),
              "--emotion_data", str(data), "--blink", str(tmp / "blink_motion.pt")]
    elif stage == "05b":
        a += ["--pack", str(PACK), "--renderer", str(tmp / "renderer_early.pt")]
    else:
        a += ["--pack", str(PACK), "--prev", str(tmp / "renderer_early.pt"), "--final", str(tmp / "renderer_final.pt")]
    for k, v in kw.items():
        a += [f"--{k}", str(v)]
    return a


def report(out):
    return json.loads((Path(out) / "metrics" / "metrics.json").read_text())



# ---------------------------------------------------------------- 05b
o = tmp / "o05b"
rc = SV.main(argv("05b", o, wavs=(WAV, WAV2, SHORT, tmp / "missing.wav")))
r = report(o)
vids = sorted(p.name for p in (o / "videos").iterdir() if p.suffix in (".mp4", ".avi"))
check("05b: exit 0, status COMPLETED; report, config, metrics, issues, two grids and the videos are all written",
      rc == 0 and r["status"] == "COMPLETED" and (o / "test_analysis.md").exists() and (o / "test_config.json").exists()
      and (o / "metrics" / "issues.json").exists() and len(list((o / "grids").glob("*.png"))) == 2, f"{r['status']} {r['status_note']}")
check("05b: one video per emotion (neutral + 5) for each of the two usable clips; short / missing audio skipped with a note",
      len(vids) == 12 and any("short" in n for n in r["notes"]) and any("missing" in n for n in r["notes"]), str(vids[:3]))
check("05b: every clip compares all six emotions against the ONE original-adapter render",
      all(set(c["pairs"]) == {"neutral", "happy", "sad", "angry", "surprise", "disgust"} and len({p["a_key"] for p in c["pairs"].values()}) == 1
          for c in r["clips"].values()))
check("05b: the pack's runtime defaults (cfg 1.5, offset 0.5) were used and recorded", r["config"]["cfg"] == 1.5 and r["config"]["offset"] == 0.5)
check("05b: inputs are fingerprinted and the identical-input statement is present",
      all(i["sha256"] != "n/a" for i in r["config"]["inputs"]) and bool(r["config"]["identical_inputs"]))
c0 = next(iter(r["clips"].values()))
check("05b: original and trained rows come from different motion (distinct hashes)",
      "original" in c0["motion_hash"] and len(set(c0["motion_hash"].values())) == len(c0["motion_hash"]))
md = (o / "test_analysis.md").read_text(encoding="utf-8")
check("05b: the report has the main sections and names both models",
      all(f"## {n}" in md for n in ("1. Summary", "2. Test configuration", "3. Results", "4. Detected issues", "6. Run log", "8. Hand-off"))
      and "ORIGINAL adapter" in md and "TRAINED emotion adapter" in md)

# ---------------------------------------------------------------- 05c
o = tmp / "o05c"
rc = SV.main(argv("05c", o))
r = report(o)
check("05c: status COMPLETED, six emotion videos and the grid", rc == 0 and r["status"] == "COMPLETED" and len(r["video_paths"]) == 6
      and (o / "grids" / "test_contact_sheet.png").exists(), f"{r['status']} {r['status_note']} {len(r['video_paths'])}")
c = r["clips"]["test"]
check("05c: ONE motion per emotion fed to both renderers (hashes recorded) and the two renderers really differ",
      set(c["motion_hash"]) >= {"original", "happy", "sad", "angry", "surprise", "disgust"}
      and all(p["diff"] > 0.3 for p in c["pairs"].values()), str({k: round(v["diff"], 1) for k, v in c["pairs"].items()}))
check("05c: visibility is measured against each renderer's own render of the original adapter",
      c["B"]["happy"]["visibility"] is not None and c["A"]["happy"]["visibility"] is not None)


# ---------------------------------------------------------------- 05a
o = tmp / "o05a"
FakeTeacher.made.clear()
rc = SV.main(argv("05a", o, wavs=(WAV, SHORT)))
r = report(o)
check("05a: status COMPLETED, six videos (neutral + 5), original loaded before fine-tuned, only ONE full renderer in memory at a time",
      rc == 0 and r["status"] == "COMPLETED" and len(r["video_paths"]) == 6 and FakeTeacher.made == ["renderer.ckpt", "renderer_avatar_ft.ckpt"],
      f"{r['status']} {r['status_note']} {FakeTeacher.made}")
c = r["clips"]["test"]
check("05a: the SAME motion was drawn by both renderers (one hash per emotion) and the fine-tuned renderer differs from the original",
      len(c["motion_hash"]) == 6 and max(p["diff"] for p in c["pairs"].values()) > 1.0 and min(p["diff"] for p in c["pairs"].values()) > 0.0,
      str({k: round(v["diff"], 2) for k, v in c["pairs"].items()}))
check("05a: the expression offset of the emotion data was applied (emotions differ from the neutral talking motion)",
      len(set(c["motion_hash"].values())) == 6 and r["config"]["offset"] == 1.0)
check("05a: the unusable short clip was skipped, not fatal", set(r["clips"]) == {"test"})

# ---------------------------------------------------------------- failure handling (must NEVER raise, must still write a report)
o = tmp / "o_missing"
rc = SV.main(argv("05c", o, final=tmp / "nope.pt") if False else [x if x != str(tmp / "renderer_final.pt") else str(tmp / "nope.pt") for x in argv("05c", o)])
r = report(o)
check("a missing checkpoint: exit 0, status SKIPPED naming the missing file, nothing rendered, report + config still written",
      rc == 0 and r["status"] == "SKIPPED" and "nope.pt" in r["status_note"] and not r["video_paths"] and (o / "test_analysis.md").exists()
      and "SKIPPED" in (o / "test_analysis.md").read_text(encoding="utf-8"))
FakeTeacher.fail_on = "_ft"
o = tmp / "o_badckpt"
rc = SV.main(argv("05a", o))
r = report(o)
check("05a: a fine-tuned checkpoint that cannot be loaded -> exit 0, no comparison (FAILED) and the load error is in the report as an issue",
      rc == 0 and r["status"] == "FAILED" and any("corrupt checkpoint" in f["error"] for f in r["failures"])
      and any(i["code"] == "GEN_FAILED" for i in r["issues"]), f"{r['status']} {r['status_note']}")
FakeTeacher.fail_on = None

real_render = EP.render_motion
calls = {"n": 0}


def oom_then_ok(D, motion, start=0, chunk=32):
    calls["n"] += 1
    if chunk > 8:
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    return real_render(D, motion, start, chunk)


EP.render_motion = oom_then_ok
o = tmp / "o_oom"
rc = SV.main(argv("05b", o))
r = report(o)
check("GPU out of memory: the chunk is halved until it fits, the run COMPLETES and the retries are written to the run log",
      rc == 0 and r["status"] == "COMPLETED" and any("out of memory" in n for n in r["notes"]), f"{r['status']} {r['notes'][:2]}")
EP.render_motion = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("CUDA out of memory (always)"))
o = tmp / "o_oom_always"
rc = SV.main(argv("05b", o))
r = report(o)
check("GPU out of memory that never goes away: exit 0, status FAILED (no video), failures listed, report written",
      rc == 0 and r["status"] == "FAILED" and r["failures"] and (o / "test_analysis.md").exists(), f"{r['status']} {r['status_note']}")
EP.render_motion = real_render


def boom(*a, **k):
    raise ValueError("unexpected crash in the generator")


SV.GENERATORS["05b"] = boom
o = tmp / "o_crash"
rc = SV.main(argv("05b", o))
r = report(o)
check("an unexpected exception inside the generator is caught: exit 0, FAILED, traceback in the report, never propagates to the notebook",
      rc == 0 and r["status"] == "FAILED" and "unexpected crash" in r["status_note"] and "Traceback" in r["traceback"]
      and "unexpected crash" in (o / "test_analysis.md").read_text(encoding="utf-8"))
SV.GENERATORS["05b"] = SV.gen_05b
rc = SV.main(argv("05b", tmp / "o_badflag", emotions="happy,joy"))
check("an unknown emotion name is reported (FAILED) instead of crashing", rc == 0 and report(tmp / "o_badflag")["status"] == "FAILED")
rc = SV.main(argv("05b", tmp / "o_subset", emotions="happy,sad"))
r = report(tmp / "o_subset")
check("a subset of emotions is honoured (--emotions happy,sad -> two videos)", rc == 0 and len(r["video_paths"]) == 2, str(list(r["video_paths"])))

EN.AudioMotionEngine, TR.Teacher, FE.load_mimi_encoder, EP.audio_features = EN_orig, TR_orig, FE_orig, AF_orig
print(f"\nALL {n_ok} STAGE-VIDEO CHECKS PASSED")

