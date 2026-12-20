"""CPU end-to-end test of train_emotion_renderer.main() (stub teacher / face mask / VGG, tiny real students).

    python tools/dev/test_renderer_main_cpu.py

Runs the REAL main(): bank building from a synthetic base adapter + LoRA pack + data, the gated evaluations, the
per-evaluation packs, latest_state.pt, resume after an interruption, the gate / exit-code logic, the frozen-buffer
guard, the prerequisite gates and the output files. The teacher is a smooth stub, the VGG loss a stub (torchvision and
VGG weights are not available off the pod), so the numbers mean nothing: this proves the control flow, files and
failure behaviour, not image quality.
"""
import contextlib
import io
import json
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "dev"))
with contextlib.redirect_stdout(io.StringIO()):                     # reuse the synthetic base / pack / data fixture
    import test_renderer_bank_cpu as FX
import qwen_avatar.train_emotion_renderer as TR                      # noqa: E402
from student.renderer import build                                   # noqa: E402

n_ok = 0
R, BL = 64, 10
tmp = Path(FX.tmp)


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


# ---- stubs for what needs the pod (IMTRenderer, landmarks, VGG)
class StubTeacher:
    def __init__(self, ckpt, ref, blink, device, imtalker_dir, blink_mode, tone_fix=False):
        self.tone, self.tone_fix = torch.zeros(1, 3, 1, 1), bool(tone_fix)
        self.blink_mode, self.blink_maps, self.blink_active, self.open_idx, self.blink_len = "none", None, [], 0, 0
        self.ref_x = torch.zeros(1, 32)
        self.ref = torch.full((1, 3, R, R), 0.5)
        self.W = torch.randn(32, 3, R, R, generator=torch.Generator().manual_seed(3)) * 0.004

    def render(self, motion, phase=None):
        return (0.5 + torch.einsum("bd,dchw->bchw", torch.tanh(motion.float().cpu() / 4), self.W)).clamp(0, 1)


def stub_face_mask(ref, teacher, probe, w, device, log, lower_weight=0.0, mouth_weight=1.0):
    face = torch.zeros(R // 2, R // 2, dtype=torch.bool)
    face[4:28, 4:28] = True
    brows = torch.zeros_like(face)
    brows[4:12, 4:28] = True
    return torch.ones(1, 1, R, R), {"face": face.numpy(), "brows": brows.numpy()}, None


class StubVGG(torch.nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()

    def forward(self, p, t, m):
        d = (p - t).abs()
        return d.mean(), (d * m).mean()


sys.modules["train_renderer_avatar"] = types.SimpleNamespace(_patch_torchvision_vgg=lambda: None)
sys.modules["vgg19_mask"] = types.SimpleNamespace(VGGLoss_mask=StubVGG)
TR.Teacher, TR.face_mask = StubTeacher, stub_face_mask


def tiny_pack(path, seed, same_as=None):
    torch.manual_seed(seed)
    cfg = dict(motion_dim=32, res=R, out_res=R, base_ch=8, start=2, widths=(8, 8, 8, 8, 8, 8), blink_len=BL)
    D = build(**cfg)
    if same_as is None:
        D.set_base(torch.full((3, R, R), 0.5), torch.randn(32) * 0.3, torch.rand(32) + 0.5)
    else:
        D.load_state_dict(same_as.state_dict())
    torch.save({"cfg": cfg, "model": D.state_dict(), "step": 1, "val_psnr": 30.0}, path)
    return D


orig = tiny_pack(tmp / "renderer_narrow.pt", 0)
tiny_pack(tmp / "init_same.pt", 1, same_as=orig)                     # same frozen buffers, different weights
bad = tiny_pack(tmp / "init_bad.pt", 2)                              # a different input space / identity
(tmp / "teacher.ckpt").write_bytes(b"x")


def run(out, stage, steps, init, extra=()):
    argv = ["x", "--stage", stage, "--emotion_data", str(FX.data), "--base", str(FX.base_path), "--orig", str(tmp / "renderer_narrow.pt"),
            "--init", str(init), "--teacher", str(tmp / "teacher.ckpt"), "--ref", "none", "--out", str(out), "--steps", str(steps),
            "--batch", "2", "--eval_every", "20", "--log_every", "10", "--warmup", "5", "--gen_clips", "0", "--n_trans", "6",
            "--n_offset_bank", "4", "--eval_frames", "6", "--eval_window", "12", "--device", "cpu", "--blink_mode", "none",
            *( ["--emotion_pack", str(FX.pack_path)] if stage == "final" else []), *extra]
    sys.argv = argv
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            rc = TR.main()
        except SystemExit as e:
            rc = e.code
    return rc, buf.getvalue()


# ---- 1. a frozen-buffer mismatch must stop the run before any training
rc, out = run(tmp / "o_bad", "early", 20, tmp / "init_bad.pt")
check("main() refuses an --init whose motion_mean / motion_std / base_frame differ from the original",
      isinstance(rc, str) and "motion_mean" in rc or "differs" in str(rc), str(rc)[:80])

# ---- 2. early stage: 40 steps, 2 gated evaluations; the tiny stub student cannot pass -> exit 3, NO renderer file
o1 = tmp / "o_early"
rc, log1 = run(o1, "early", 40, tmp / "init_same.pt")
check("early stage runs end to end and trains 40 steps", "step 40/40" in log1 and (o1 / "latest_state.pt").exists(), str(rc))
check("a per-evaluation pack and eval_history are saved for every evaluation",
      sorted(p.name for p in (o1 / "packs").glob("*.pt")) == ["step000020.pt", "step000040.pt"] and (o1 / "eval_history.json").exists())
g1 = json.loads((o1 / "gate.json").read_text())
check("gate.json lists failing checks with cause text when the gate fails",
      g1["pass"] is False and g1["failures"] and all(c.get("cause") for c in g1["failures"]))
check("a failed gate -> exit code 3 and NO renderer_early.pt (the next stage must not start)",
      rc == 3 and not (o1 / "renderer_early.pt").exists() and "GATE FAILED" in log1)
check("the failing attempt is kept for diagnosis only (best_any.pt) and the baseline is reported",
      (o1 / "best_any.pt").exists() and (o1 / "baseline.json").exists() and "BASELINE" in log1)
pk = torch.load(o1 / "best_any.pt", map_location="cpu", weights_only=False)
er = pk["emotion_renderer"]
check("the pack records marker / stage / teacher / frozen buffers / range guard / gate_pass=False",
      er["marker"] == "QWEN_EMOTION_V4" and er["stage"] == "early" and er["gate_pass"] is False and
      er["frozen"] == ["motion_mean", "motion_std", "base_frame"] and len(er["range_guard"]) == 2)
D = build(**pk["cfg"])
D.load_state_dict(pk["model"])
check("the saved student keeps the ORIGINAL renderer's motion_mean / motion_std / base_frame bit for bit",
      all(torch.equal(getattr(D, k), getattr(orig, k)) for k in ("motion_mean", "motion_std", "base_frame")))

# ---- 3. resume: interrupt after 40, continue to 60 with the same bank; the second run starts at 40
rc, log2 = run(o1, "early", 60, tmp / "init_same.pt")
check("resume continues from latest_state.pt (step 40) with the same bank", "resumed from" in log2 and "at step 40" in log2
      and "step 60/60" in log2 and "step 10/60" not in log2, str(rc))
check("resume does not rebuild the bank", "motion bank from" in log2)
hist = json.loads((o1 / "eval_history.json").read_text())
check("eval history continues across the resume (steps 20, 40, 60)", [e["step"] for e in hist["evals"]] == [20, 40, 60])

# ---- 4. a different bank (changed option) must not silently resume
rc, log3 = run(o1, "early", 80, tmp / "init_same.pt", ["--n_trans", "7"])
check("a changed bank refuses to resume into old state", isinstance(rc, str) and "different inputs" in rc, str(rc)[:90])

# ---- 5. smoke path: --no_gate_exit -> exit 0, ungated renderer clearly marked
o2 = tmp / "o_smoke"
rc, log4 = run(o2, "early", 20, tmp / "init_same.pt", ["--no_gate_exit"])
check("--no_gate_exit (smoke) exits 0, writes an UNGATED renderer and says so",
      rc == 0 and (o2 / "renderer_early.pt").exists() and "UNGATED" in log4)
pk2 = torch.load(o2 / "renderer_early.pt", map_location="cpu", weights_only=False)
check("... whose pack says gate_pass = False (it can never be mistaken for a real result)",
      pk2["emotion_renderer"]["gate_pass"] is False)

# ---- 6. final stage: needs the LoRA, uses the 'gen' set, and refuses to start behind a failed gate
rc, log5 = run(tmp / "o_final_blocked", "final", 20, tmp / "init_same.pt", ["--require_gate", str(o1 / "gate.json")])
check("the final stage refuses to start while the early-stage gate failed", isinstance(rc, str) and "failed" in rc, str(rc)[:90])
rc, log6 = run(tmp / "o_final", "final", 20, tmp / "init_same.pt", ["--no_gate_exit", "--require_gate", str(o1 / "gate.json")])
check("smoke: the final stage runs behind a failed gate when explicitly allowed", rc == 0 and "SMOKE" in log6 and "LoRA pack step" in log6, str(rc))
check("the final stage evaluates the real-LoRA 'gen' set", "gen/" in log6 or "[gen]" in log6)
# ---- 7. the PASS path: a gated checkpoint is promoted to the stage's renderer, exit 0, gate.json PASS
_real_gate = TR.RG.check_gate


def _pass_at_40(m, base, th=None, **kw):
    g = _real_gate(m, base, th, **kw)
    if m.get("vs_orig") is not None and kw.get("stage") == "early":
        g = {**g, "pass": True, "failures": []}
    return g


TR.RG.check_gate = _pass_at_40
o3 = tmp / "o_pass"
rc, log7 = run(o3, "early", 40, tmp / "init_same.pt")
TR.RG.check_gate = _real_gate
check("a passing gate: exit 0, renderer_early.pt written from best_pass.pt, gate.json PASS",
      rc == 0 and (o3 / "renderer_early.pt").exists() and json.loads((o3 / "gate.json").read_text())["pass"] is True
      and "GATE PASSED" in log7, str(rc))
pk3 = torch.load(o3 / "renderer_early.pt", map_location="cpu", weights_only=False)
check("... and its pack says gate_pass = True with the selected step",
      pk3["emotion_renderer"]["gate_pass"] is True and json.loads((o3 / "renderer_info.json").read_text())["gate"] == "PASS")
rc, log8 = run(tmp / "o_final2", "final", 20, tmp / "init_same.pt", ["--require_gate", str(o3 / "gate.json")])
check("the next stage starts behind a passed gate (and still fails its own gate with this stub: exit 3)",
      rc == 3 and "prerequisite gate passed" in log8, str(rc))
print(f"\nALL {n_ok} MAIN() END-TO-END CPU CHECKS PASSED")
