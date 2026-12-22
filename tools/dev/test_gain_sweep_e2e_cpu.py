"""CPU end-to-end test of the F0b clip pipeline: gain_sweep.process_clip -> report files, on tiny stand-in models.

    python tools/dev/test_gain_sweep_e2e_cpu.py

REAL: AudioMotionEngine.step/run_clip + the try19 sampler (synthetic student), the shipped DistilledRenderer class on CPU,
the SyncNet architecture (random weights: it proves shapes, caching and the negative control run, NOT that it is accurate),
every metric, the report, the plots, the landmark check image and the MP4 writer.
STUB: Mimi, the full renderer and the landmark detector (they read the pixels they are given). Real weights, a GPU,
face-alignment on the real avatar and the quality of the images are NOT tested here.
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
import qwen_avatar.syncnet_eval as SN                                           # noqa: E402
import synth_face as SF                                                         # noqa: E402
from qwen_avatar.features import ContextStack                                   # noqa: E402
from qwen_avatar.test_emotion import synthetic_base                             # noqa: E402
from student.renderer import build                                              # noqa: E402

n_ok = 0
STEP = G.STEP
RS = 64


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
tmp = Path(tempfile.mkdtemp(prefix="f0b_e2e_"))
synthetic_base(tmp / "base.pt", k=2, L=2)
model, cfg = t19.load_student(str(tmp / "base.pt"), torch.device("cpu"))

# a real (tiny, untrained) narrow renderer: the shipped class, with blink phase and a range guard like the shipped one
D = build(motion_dim=32, res=RS, out_res=RS, base_ch=8, start=2, widths=(8, 8, 8, 8, 8, 8), blink_len=10)
D.set_base(torch.full((3, RS, RS), 0.6), torch.randn(32) * 0.3, torch.rand(32) + 0.5)
D = D.float().eval()
D.range_guard = (torch.full((32,), -50.0), torch.full((32,), 50.0))


class StubMimi:
    def reset(self):
        pass

    def step(self, x):
        x = x.reshape(-1)
        e = 10 * torch.log10(x.reshape(8, -1).pow(2).mean(-1) + 1e-12).clamp_min(-70.0)
        amp = float(x.abs().mean())
        return torch.cat([torch.sin(torch.arange(512, dtype=torch.float32) * 0.1 + amp * 40.0) * amp * 8.0, e]).view(1, -1)


def make_engine():
    eng = object.__new__(EN.AudioMotionEngine)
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


def stub_full(motion):
    """The 'full renderer': draws the opening of dimension 3 where the stub detector reads it (pixel (0,0), channel 0)."""
    F = motion.shape[0]
    fr = np.full((F, RS, RS, 3), 120, np.uint8)
    fr[:, 0, 0, 0] = np.clip(np.abs(motion[:, 3]) * 40.0, 0, 255).astype(np.uint8)
    yy, xx = np.mgrid[0:RS, 0:RS]
    fr[:, :, :, 1] = ((yy // 4 + xx // 4) % 2 * 60 + 80).astype(np.uint8)[None]
    return fr


def narrow(motion):
    """The REAL DistilledRenderer through the F0 narrow path (range guard + blink phase); the stub detector needs the
    opening in pixel (0,0), so it is written on top of the rendered frame."""
    fr = np.array(DR._render_narrow(D, motion))
    fr[:, 0, 0, 0] = np.clip(np.abs(motion[:, 3]) * 40.0, 0, 255).astype(np.uint8)
    return fr


class StubExtractor:
    low_conf = 0.55

    def frames(self, frames, box=None):
        op = np.asarray(frames)[:, 0, 0, 0].astype(np.float64) / 255.0 * 0.4
        return SF.face(op) * (RS / 400.0) + RS / 2, np.full(len(op), 0.9), 0


def speech(n_steps, seed):
    r = np.random.default_rng(seed)
    t = np.arange(n_steps * STEP) / 24000
    gate = np.repeat((np.sin(np.arange(n_steps) / (3.0 + seed)) > -0.3).astype(np.float32), STEP)
    return ((0.35 * np.sin(2 * np.pi * (150 + 30 * seed) * t) * gate + 0.01 * r.normal(size=t.size)) * 32767).astype(np.int16)


syn = SN.SyncNetScorer(model=SN.SyncNetS(), device="cpu")
ctx = G.Ctx(StubExtractor(), (6, 5, 58, 60), DR.MOUTH_BOX, (0.3, 0.5, 0.7, 0.9), syn, size=RS)
renderers = {"full": stub_full, "narrow": narrow}
GAINS = [1.0, 1.25, 1.5]
GUARD = (np.full(32, -50.0), np.full(32, 50.0))
eng = make_engine()
jobs = []
for i, grp in enumerate(["happy", "sad", "angry", "happy"]):
    gt = np.zeros((45, 2, 32), np.float32)
    gt[:, :, 3] = (np.abs(np.sin(np.arange(90) / (4.0 + i))) * 2.0).reshape(45, 2)
    jobs.append((f"clip{i}", grp, speech(45, i + 1), gt))
clips, extras_all, audios, vids = [], [], [], []
for i, job in enumerate(jobs):
    clip, extras, tiles, pcm, audio = G.process_clip(job, eng, renderers, torch.device("cpu"), ctx, GAINS, None, None, GUARD,
                                                     want_video=(i == 0), tile=48)
    clips.append(clip)
    extras_all.append(extras)
    audios.append(audio)
    vids.append((tiles, pcm))
check("process_clip: every renderer x {each gain, real} panel is measured",
      sorted(clips[0]["panels"]) == sorted(f"{r}|{s}" for r in ("full", "narrow") for s in ("g1.00", "g1.25", "g1.50", "real")),
      str(sorted(clips[0]["panels"])))
check("no panel failed", not any("error" in p for p in clips[0]["panels"].values()))
check("both renderers produced 2 frames per audio step", all(p["n_frames"] == 90 for p in clips[0]["panels"].values()))
check("the narrow-renderer panels carry the guard-clip fraction; the full ones do not (no guard)",
      np.isfinite(clips[0]["panels"]["narrow|g1.00"]["motion"]["guard_clip"])
      and np.isnan(clips[0]["panels"]["full|g1.00"]["motion"]["guard_clip"]))
check("SyncNet embeddings were produced for every panel (extras keep them for the negative control)",
      all("v_emb" in e and e["v_emb"].shape[1] == 1024 for e in extras_all[0].values()))
check("the audio embeddings are cached once per clip and window count", len(audios[0]._emb) == 1, str(list(audios[0]._emb)))
G.attach_negative_controls(clips, extras_all, audios, ctx, [c["group"] for c in clips])
check("every panel got a mismatched-audio control from ANOTHER clip",
      all(set(c["sync_neg"]) == set(c["panels"]) for c in clips) and all("conf" in v for c in clips for v in c["sync_neg"].values()))

# ---- report from these clips
meta = {"n_clips": len(clips), "gains": GAINS, "base_gain": 1.0, "syncnet": True, "seconds": 1}
rep = SR.build_report(clips, meta, GAINS, 1.0)
text = json.dumps(rep, default=G.json_default)
check("the report is JSON-serialisable (numpy scalars included) and contains no raw frames / embeddings",
      "v_emb" not in text and "peaks" not in text and len(text) < 2_000_000, f"{len(text)} bytes")
md = SR.report_markdown(rep)
check("the markdown report renders with findings and a recommendation", "## Findings" in md and "## Recommendation" in md)
check("the stub landmark detector passed the landmark gate (so the verdict logic ran on real panel results)",
      rep["verdict"]["gates"]["landmarks"]["ok"], str(rep["verdict"]["gates"]["landmarks"]))
check("a gain effect was computed for every gain above the base on both renderers", len(rep["verdict"]["effects"]) == 4)

# ---- files: plots, landmark check image, comparison video
out = tmp / "out"
out.mkdir()
G.plot_clip(out / "c0.png", clips[0], extras_all[0], GAINS, 1.0)
check("plot_clip writes a non-empty PNG", (out / "c0.png").stat().st_size > 5000)
tiles, pcm0 = vids[0]
check("the clip's tiles cover every (renderer, source) configuration",
      sorted(tiles) == sorted((r, s) for r in ("full", "narrow") for s in ("g1.00", "g1.25", "g1.50", "real")))
grid = G.grid_video(tiles, ("full", "narrow"), ["g1.00", "g1.25", "g1.50", "real"])
check("grid_video: rows = renderers, columns = sources, every tile in place", grid.shape == (90, 2 * 48, 4 * 48, 3), str(grid.shape))
partial = {k: v for k, v in tiles.items() if k != ("narrow", "real")}
g2 = G.grid_video(partial, ("full", "narrow"), ["g1.00", "g1.25", "g1.50", "real"])
check("a missing configuration leaves a grey tile and the layout does not shift",
      g2.shape == grid.shape and (g2[:, 48:, 3 * 48:] == 90).all())
G.write_clip_video(out / "c0.mp4", tiles, ("full", "narrow"), ["g1.00", "g1.25", "g1.50", "real"], pcm0)
written = sorted(p.name for p in out.glob("c0.*"))
check("write_clip_video writes the comparison video (MP4 with ffmpeg, else AVI + WAV)",
      any(n.startswith("c0.") and n.split(".")[-1] in ("mp4", "avi") for n in written), str(written))
check("the landmark check image is written from the stored closed / open mouth peaks",
      G.landmark_check_image(out / "lm.png", extras_all[0], ["full|g1.00", "full|real"]) and (out / "lm.png").stat().st_size > 1000)
check("landmark_check_image returns False (and writes nothing) when there are no peaks",
      not G.landmark_check_image(out / "none.png", {}, ["full|g1.00"]) and not (out / "none.png").exists())

# ---- the reference-landmark sanity checks
ref_ok = SF.face(np.array([0.05]))[0] + 256
check("check_reference_landmarks accepts a normal face", G.check_reference_landmarks(ref_ok) == [], str(G.check_reference_landmarks(ref_ok)))
flipped = ref_ok.copy()
flipped[:, 1] = 512 - flipped[:, 1]
check("... and rejects an upside-down image (mouth above the eyes)", any("below the eyes" in p for p in G.check_reference_landmarks(flipped)))
check("... and landmarks outside the frame", any("outside" in p for p in G.check_reference_landmarks(ref_ok + 400)))
check("... and fewer than 68 points", G.check_reference_landmarks(ref_ok[:40]) == ["only 40 landmarks"])
mf = G.mouth_fraction_from_landmarks(ref_ok)
check("mouth_fraction_from_landmarks gives a sane box around the lips and chin",
      0 <= mf[0] < mf[2] <= 1 and 0 <= mf[1] < mf[3] <= 1 and (mf[2] - mf[0]) < 0.8, str(tuple(round(v, 2) for v in mf)))
print(f"\nALL {n_ok} GAIN-SWEEP E2E CHECKS PASSED")

