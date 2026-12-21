"""CPU wiring test of diagnose_renderers._analyse_job / _collect_jobs: the glue between the adapter engine, BOTH renderers
and the metrics, with a tiny REAL DistilledRenderer (the shipped class) and stub engine / full-renderer objects.

    python tools/dev/test_diagnose_wiring_cpu.py

What it proves: shapes and dtypes line up end to end (engine.run_clip -> [n,2,32] -> both renderers -> uint8 frames ->
mouth box -> report), the REAL motion is drawn on both renderers when present, the clip is trimmed consistently when
the adapter and the real motion have different lengths, and the job list is built correctly from a dataset folder.
It cannot prove image quality or that the GPU path runs: that needs the pod.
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
import qwen_avatar.diagnose_renderers as DR                                  # noqa: E402
from student.renderer import build                                           # noqa: E402

n_ok = 0


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


torch.manual_seed(0)
R, BL = 64, 10
STEP = DR.STEP
cfg = dict(motion_dim=32, res=R, out_res=R, base_ch=8, start=2, widths=(8, 8, 8, 8, 8, 8), blink_len=BL)
D = build(**cfg)
D.set_base(torch.full((3, R, R), 0.6), torch.randn(32) * 0.3, torch.rand(32) + 0.5)
D = D.float().eval()
D.range_guard = None                                    # what emotion_preview.load_renderer sets


class StubEngine:
    """run_clip(float pcm) -> [n,2,32] like AudioMotionEngine; its mouth follows the audio loudness."""
    k, L, gain = 2, 2, 1.2

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def run_clip(self, pcm):
        n = pcm.size // STEP
        env = np.array([np.sqrt(np.mean(pcm[i * STEP:(i + 1) * STEP] ** 2)) for i in range(n)])
        m = np.zeros((n, 2, 32), np.float32)
        m[:, :, 3] = (env / max(env.max(), 1e-6))[:, None] * 2.0       # dimension 3 = "mouth"
        return m


class StubFull:
    """Stands in for Teacher.render: [B,32] motion -> [B,3,H,W] in [0,1], dimension 3 darkens the mouth region."""
    def render(self, motion, phase=None):
        B = motion.shape[0]
        fr = torch.full((B, 3, 96, 96), 0.8)
        y0, y1, x0, x1 = DR.box_pixels(96)
        for i in range(B):
            fr[i, :, y0:y1, x0:x1] -= (motion[i, 3].clamp(0, 2) / 2.0) * 0.6
        return fr


n = 60
t = np.arange(n * STEP) / 24000
burst = np.concatenate([np.zeros(10 * STEP), np.ones(15 * STEP), np.zeros(8 * STEP), np.ones(20 * STEP), np.zeros(7 * STEP)])
pcm = (0.4 * np.sin(2 * np.pi * 180 * t) * burst).astype(np.float32)
pcm16 = (pcm * 32767).astype(np.int16)
gt = np.zeros((n, 2, 32), np.float32)
gt[:, :, 3] = (burst[::STEP][:n] * 1.8)[:, None]                          # real mouth opens exactly with the speech
CPU = torch.device("cpu")

res, frames, pcm_out = DR._analyse_job(("clip_a", "happy", pcm16, gt), StubEngine(), StubFull(), D, CPU, DR.MOUTH_BOX)
check("_analyse_job returns the four panels when real motion is given",
      set(frames) == {"adapter_full", "adapter_narrow", "gt_full", "gt_narrow"})
check("frames are uint8 [F,H,W,3] with 2 frames per audio step (25 fps)",
      all(f.dtype == np.uint8 and f.ndim == 4 and f.shape[0] == 2 * n and f.shape[3] == 3 for f in frames.values()),
      str({k: v.shape for k, v in frames.items()}))
check("the clip is trimmed to whole steps and the audio returned matches", pcm_out.size == n * STEP)
check("result carries name, group, lip-sync for all four panels and a motion comparison",
      res["name"] == "clip_a" and res["group"] == "happy" and set(res["lipsync"]) == set(frames) and res["motion"] is not None)
check("a mouth driven by the loudness scores a high articulation correlation on the stub full renderer",
      res["lipsync"]["gt_full"]["hp_best_corr"] > 0.8 and res["lipsync"]["adapter_full"]["hp_best_corr"] > 0.8,
      f"gt {res['lipsync']['gt_full']['hp_best_corr']:.2f}, adapter {res['lipsync']['adapter_full']['hp_best_corr']:.2f}")
check("adapter motion equal to the real motion -> motion comparison ~perfect (corr, amplitude)",
      res["motion"]["corr"] > 0.95 and 0.8 < res["motion"]["amp_ratio"] < 1.3, f"{res['motion']}")

res2, frames2, _ = DR._analyse_job(("clip_b", "speech_only", pcm16, None), StubEngine(), StubFull(), D, CPU, DR.MOUTH_BOX)
check("without real motion only the two adapter panels are produced and there is no motion comparison",
      set(frames2) == {"adapter_full", "adapter_narrow"} and res2["motion"] is None)
res3, frames3, pcm3 = DR._analyse_job(("clip_c", "sad", pcm16, gt[:40]), StubEngine(), StubFull(), D, CPU, DR.MOUTH_BOX)
check("a shorter real motion trims everything to the common length (no shape mismatch)",
      frames3["gt_full"].shape[0] == frames3["adapter_full"].shape[0] == 80 and pcm3.size == 40 * STEP)
eng = StubEngine()
DR._analyse_job(("clip_d", "x", pcm16, None), eng, StubFull(), D, CPU, DR.MOUTH_BOX)
check("the engine is reset before every clip (no state leaks between clips)", eng.resets == 1)
vid = DR._side_by_side([frames["gt_full"], frames["adapter_full"]], ["a", "b"], 48)
check("_side_by_side tiles the panels horizontally at the requested size",
      vid.shape == (2 * n, 48, 96, 3) and vid.dtype == np.uint8, str(vid.shape))
json.dumps(DR.build_report([res, res3], {}), default=float)
check("the per-clip results go through build_report and are JSON-serialisable", True)

# ---- _collect_jobs from a dataset folder (the layout qwen_avatar.emotion_data writes)
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    names = []
    for i in range(8):
        nm, emo = f"clip{i}", i % 3
        np.save(td / f"{nm}.audio.npy", pcm16)
        np.save(td / f"{nm}.motion.npy", gt)
        names.append({"name": nm, "stem": nm, "emotion": emo, "speaker": None, "n": n, "val": i >= 2})
    (td / "index.json").write_text(json.dumps({"clips": names}))
    a = SimpleNamespace(data=str(td), per_emotion=2, max_seconds=2.0, wav=[], seed=0)
    jobs = DR._collect_jobs(a)
    check("_collect_jobs picks held-out clips only, balanced per emotion, trimmed to max_seconds",
          all(int(j[0][4:]) >= 2 for j in jobs) and len(jobs) <= 3 * 2
          and all(j[2].size <= 25 * STEP and j[3].shape[0] <= 25 for j in jobs), f"{len(jobs)} jobs")
    check("each job is (name, emotion name, int16 audio, real motion [n,2,32])",
          all(j[2].dtype == np.int16 and j[3].shape[1:] == (2, 32) and isinstance(j[1], str) for j in jobs))
    try:
        DR._collect_jobs(SimpleNamespace(data="", per_emotion=2, max_seconds=2.0, wav=[], seed=0))
        check("_collect_jobs refuses to run with nothing to analyse", False)
    except SystemExit:
        check("_collect_jobs refuses to run with nothing to analyse", True)
print(f"\nALL {n_ok} F0 WIRING CHECKS PASSED")

