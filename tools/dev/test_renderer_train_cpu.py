"""CPU tests of the renderer-distillation logic (torch CPU, tiny DistilledRenderer, fake teacher).

    python tools/dev/test_renderer_train_cpu.py

Checks what can be checked without the GPU pod / weights: bank sequences -> Sampler (consecutive pairs),
the temporal-pair loss (zero for a perfect student, penalises damping and student-only flicker,
gradient flows), frozen input-space / identity buffers, the evaluation-set layout, the Evaluator end
to end (a student equal to the teacher passes, a faint one fails with the right cause, a flickering
one fails the spike checks), the gate prerequisites and the runtime-path eased offset.
"""
import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "niloys"))
import qwen_avatar.renderer_gate as RG                                   # noqa: E402
import qwen_avatar.train_emotion_renderer as TR                          # noqa: E402
from qwen_avatar.emotion import eased_offset, OFFSET_EASE                # noqa: E402
from student.renderer import build                                       # noqa: E402

torch.manual_seed(0)
random.seed(0)
np.random.seed(0)
n_ok = 0
R = 64
BL = 10


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


def tiny():
    D = build(motion_dim=32, res=R, out_res=R, base_ch=8, start=2, widths=(8, 8, 8, 8, 8, 8), blink_len=BL)
    D.set_base(torch.full((3, R, R), 0.5), torch.randn(32) * 0.3, torch.rand(32) + 0.5)
    return D


class FakeTeacher:
    """Renders a smooth function of the raw motion."""
    blink_mode = "none"

    def __init__(self):
        self.ref_x = torch.zeros(1, 32)
        self.ref = torch.full((1, 3, R, R), 0.5)
        g = torch.Generator().manual_seed(3)
        self.W = torch.randn(32, 3, R, R, generator=g) * 0.004

    def render(self, motion, phase=None):
        m = motion.float().cpu()
        return (0.5 + torch.einsum("bd,dchw->bchw", torch.tanh(m / 4), self.W)).clamp(0, 1)


class NoVGG:
    def __call__(self, p, t, m):
        z = p.sum() * 0
        return z, z


# ---- 1. frozen buffers
D0, D1 = tiny(), tiny()
fr = TR.frozen_state(D0)
TR.assert_frozen(D0, fr, "same")
check("assert_frozen accepts identical buffers", True)
try:
    TR.assert_frozen(D1, fr, "other")
    check("assert_frozen rejects a different input space / identity", False)
except SystemExit:
    check("assert_frozen rejects a different input space / identity", True)

# ---- 2. a tiny bank
mu = torch.randn(32) * 0.5
offs = torch.zeros(7, 32)
for e in range(1, 6):
    offs[e] = torch.randn(32)
seqs = {c: {"m": [], "emo": [], "val": [], "name": []} for c in range(5)}


def clip(n, amp):
    t = torch.arange(n).float()
    return (mu + torch.sin(t / 7)[:, None] * torch.randn(1, 32) * 0.3 + amp * torch.randn(1, 32)).float()


from qwen_avatar.emotion import eased_offset                              # noqa: E402


def add(c, m, e, v, nm):
    seqs[c]["m"].append(m); seqs[c]["emo"].append(e); seqs[c]["val"].append(v); seqs[c]["name"].append(nm)


for i in range(6):
    add(0, clip(120, 0), 0, i == 5, f"n{i}")
for e in range(1, 6):
    for i in range(3):
        add(0, clip(120, 1.0) + offs[e], e, i == 2, f"e{e}_{i}")
for i in range(5):
    add(2, clip(120, 0), 6, i == 4, f"b{i}")
for e in range(1, 6):
    for i in range(2):
        add(1, seqs[2]["m"][i] + offs[e] * 0.9, e, i == 1, f"b{i}")      # LoRA-like, name-matched to base clip i
for e in range(1, 6):                                                    # synthetic eased offsets on talking motion
    m = seqs[2]["m"][0]
    add(4, m + eased_offset(offs[e][None], m.shape[0] // 2 + 1)[0, :m.shape[0]], e, False, "b0")
bank = {"seqs": seqs, "mu_n": mu, "offsets": offs, "default_offset": 1.0,
        "range_lo": torch.full((32,), -50.0), "range_hi": torch.full((32,), 50.0), "hash": "abc", "gain": 1.0}


# ---- 3. sampler
sam = TR.Sampler(bank, [0.3, 0.2, 0.2, 0.0, 0.15], BL, [2, 3], 0.25, 0.4, "cpu")
M, PH, C = sam.batch(6)
check("sampler returns consecutive frame PAIRS", M.shape == (12, 32) and PH.shape == (12,) and len(C) == 6)
check("blink phases of a pair are consecutive (mod loop)", bool(((PH.view(6, 2)[:, 1] - PH.view(6, 2)[:, 0]) % BL == 1).all()))
hit = set(C)
for _ in range(60):
    hit |= set(sam.batch(6)[2])
check("the sampler draws every populated bank category", hit == {0, 1, 2, 4}, f"hit {sorted(hit)}")
pairs = sam.batch(40)[0].view(40, 2, 32)
check("a pair is two NEIGHBOURING frames of one trajectory (small step, not two unrelated poses)",
      float((pairs[:, 1] - pairs[:, 0]).norm(dim=-1).median()) < float((pairs[:, 0] - pairs[:, 0].roll(1, 0)).norm(dim=-1).median()))

# ---- 4. temporal-pair loss
args = argparse.Namespace(loss_l1=1.0, loss_vgg_all=0.0, loss_vgg_face=0.0, loss_l1_face=0.0, loss_temporal=5.0)
mask = torch.ones(1, 1, R, R)
T = FakeTeacher()
mm = torch.randn(13, 32)
tgt = T.render(mm)
_, pr = TR.distill_loss(tgt.clone(), tgt, mask, NoVGG(), args, 6, 5.0)
check("temporal loss is 0 when the student reproduces the teacher", float(pr["temporal"]) < 1e-7)
_, pd = TR.distill_loss((tgt - 0.5) * 0.3 + 0.5, tgt, mask, NoVGG(), args, 6, 5.0)
check("temporal loss penalises DAMPED movement (it cannot silently suppress expression)",
      float(pd["temporal"]) > 1e-3, f"{float(pd['temporal']):.4f}")
flick = tgt.clone()
flick[0:12:2] += 0.05
_, pf = TR.distill_loss(flick, tgt, mask, NoVGG(), args, 6, 5.0)
check("temporal loss penalises student-only flicker", float(pf["temporal"]) > 1e-2, f"{float(pf['temporal']):.4f}")
_, ps = TR.distill_loss(tgt + 0.02, tgt, mask, NoVGG(), args, 6, 5.0)
check("a constant offset on both frames of a pair has no temporal penalty", float(ps["temporal"]) < 1e-6)
Dn = tiny()
Dn.train()
loss, _ = TR.distill_loss(Dn(mm, torch.randint(0, BL, (13,))), tgt, mask, NoVGG(), args, 6, 5.0)
loss.backward()
check("gradient flows through the temporal + anchor terms",
      all(p.grad is not None and torch.isfinite(p.grad).all() for p in Dn.parameters() if p.requires_grad))

# ---- 5. evaluation set
Mset, PHset, idx = TR.make_eval_set(bank, BL, 0, n_per=8, win=16)
check("eval set: neutral ref, transfer sets and windows exist",
      idx["neutral_ref"] == 0 and "data" in idx["transfer"] and "offset" in idx["transfer"] and "windows" in idx)
check("eval set: every window is a run of consecutive frames",
      all(np.all(np.diff(w) == 1) for ws in idx["windows"].values() for w in ws))
check("eval set: 'offset' = the same talking motion + the FULL table row",
      torch.allclose(Mset[idx["transfer"]["offset"][3]] - Mset[idx["pair_ref"]["offset"][3]],
                     offs[3].expand(8, 32), atol=1e-5))
check("eval set: 'gen' pairs the LoRA clip with its own base clip",
      "gen" in idx["transfer"] and len(idx["pair_ref"]["gen"][2]) == len(idx["transfer"]["gen"][2]))


# ---- 6. the Evaluator end to end
reg = {"face": np.zeros((R // 2, R // 2), bool)}
reg["face"][4:28, 4:28] = True
reg["brows"] = np.zeros_like(reg["face"])
reg["brows"][4:12, 4:28] = True
tmp = Path(tempfile.mkdtemp())
(tmp / "teacher.ckpt").write_bytes(b"x")
ar = argparse.Namespace(teacher=str(tmp / "teacher.ckpt"), eval_frames=8, eval_window=16)
orig = tiny()
ev = TR.Evaluator(bank, T, orig, reg, ar, BL, 0, torch.device("cpu"), tmp, lambda *a: None)
base_m = ev.baseline(orig)
check("evaluator: baseline has transfer / temporal / psnr / identity / localization",
      all(k in base_m for k in ("transfer", "temporal", "psnr", "identity", "localization")))
check("evaluator: the teacher frames are cached for the next run", (tmp / "eval_cache.pt").exists())


class Mirror(torch.nn.Module):
    """A 'student' that draws like the teacher (optionally weaker / with periodic flicker)."""

    def __init__(self, scale=1.0, flick=0.0):
        super().__init__()
        self.blink_emb = None
        self.cfg = type("c", (), {"blink_len": BL})()
        self.scale, self.flick, self.n = scale, flick, 0

    def forward(self, m, ph=None):
        img = 0.5 + (T.render(m) - 0.5) * self.scale
        if self.flick:
            self.n += 1
            if self.n % 5 == 0:
                img = img + self.flick
        return img.clamp(0, 1)


def run_gate(student):
    m, S = ev.metrics(student)
    flat = np.concatenate([np.asarray(w) for w in ev.idx["windows"]["base"]])
    m["vs_orig"] = RG.psnr_np(S[flat].float().numpy(), ev.O[flat].float().numpy())
    return m, RG.check_gate(m, base_m, transfer_sets=("data", "offset"), stage="test")


good_m, g_good = run_gate(Mirror(1.0))
check("a student equal to the teacher: transfer ~1, shape ~1 in every emotion",
      all(abs(r["face"]["ratio"] - 1) < 0.05 and r["face"]["corr"] > 0.98 for r in good_m["transfer"]["data"].values()))
faint_m, g_faint = run_gate(Mirror(0.2))
check("a faint student (the old renderer's failure) FAILS on transfer",
      (not g_faint["pass"]) and any(c["name"].startswith("transfer/") for c in g_faint["failures"]))
check("the failure text names the real cause", "under-fit on emotional motion" in RG.format_gate(g_faint))
flick_m, g_flick = run_gate(Mirror(1.0, 0.08))
check("a flickering student FAILS the spike / jerk checks",
      any(c["name"].startswith(("spike/", "jerk/")) for c in g_flick["failures"]))
check("selection score ranks the equal student above the faint one",
      RG.selection_score(good_m) > RG.selection_score(faint_m))

# ---- 7. runtime-path offset, prerequisites, the student's raw-motion contract
e = eased_offset(offs[3][None], 40)
check("eased offset starts near 0 and converges to the target (the runtime's 0.15 ease)",
      float(e[0, 0].norm()) < float(offs[3].norm()) * 0.2 and
      float((e[0, -1] - offs[3]).abs().max()) < float(offs[3].abs().max()) * (1 - OFFSET_EASE) ** 39 + 1e-3)
logs = []
try:
    TR.require_gates(str(tmp / "missing.json"), logs.append)
    check("require_gates stops on a missing gate", False)
except SystemExit as ex:
    check("require_gates stops on a missing gate", "missing" in str(ex))
(tmp / "bad.json").write_text(json.dumps({"pass": False, "checks": [{"name": "x/y", "ok": False, "value": 0.1, "limit": ">=1"}]}))
try:
    TR.require_gates(str(tmp / "bad.json"), logs.append)
    check("require_gates stops on a failed gate", False)
except SystemExit:
    check("require_gates stops on a failed gate and prints the failing check", any("FAIL x/y" in l for l in logs))
(tmp / "ok.json").write_text(json.dumps({"pass": True, "checks": []}))
TR.require_gates(str(tmp / "ok.json"), logs.append)
check("require_gates lets a passed gate through", True)
Ds = tiny().eval()
with torch.no_grad():
    a = Ds(torch.randn(3, 32) * 5, torch.tensor([0, 1, 2]))
check("DistilledRenderer takes RAW motion, returns [0,1] frames",
      a.shape == (3, 3, R, R) and float(a.min()) >= 0 and float(a.max()) <= 1)
check("the range guard keeps absurd motion finite", bool(torch.isfinite(TR.render_student(
    Ds, torch.full((4, 32), 1e4), torch.zeros(4, dtype=torch.long),
    (torch.full((32,), -9.0), torch.full((32,), 9.0)), "cpu")).all()))
# ---- the teacher's blink composite (the double-eyebrow cause measured on the 05c videos)
torch.manual_seed(5)
Bn, C, H, W = 2, 4, 64, 64
cur = torch.randn(Bn, C, H, W)                                # the emotion's maps (e.g. a RAISED brow)
open_map = torch.randn(1, C, H, W)                           # eyes-open phase of the blink loop
msk = TR._eye_mask(H, W, "cpu")
check("eye ellipse mask is the runtime's: 0 above the neutral brow (y<0.30), 1 at the neutral brow / eyes (y>=0.36)",
      float(msk[0, 0, int(0.28 * H), int(0.36 * W)]) == 0.0 and float(msk[0, 0, int(0.37 * H), int(0.36 * W)]) == 1.0
      and float(msk[0, 0, int(0.405 * H), int(0.36 * W)]) == 1.0)
open_batch = open_map.expand(Bn, -1, -1, -1)
check("delta: with the eyes OPEN the current motion is returned EXACTLY (nothing of the emotion is overwritten)",
      torch.equal(TR.blink_composite(cur, open_batch, msk, open_map, "delta"), cur))
rep = TR.blink_composite(cur, open_batch, msk, open_map, "replace")
inside = (msk > 0.99).expand(Bn, C, -1, -1)
outside = (msk < 0.01).expand(Bn, C, -1, -1)
check("replace: inside the ellipses the NEUTRAL blink latent overwrites the emotion's maps (a 2nd, neutral brow)",
      torch.allclose(rep[inside], open_batch[inside]) and not torch.allclose(rep[inside], cur[inside]))
check("replace: outside the ellipses the emotion is untouched (a raised brow stays there -> two brows)",
      torch.equal(rep[outside], cur[outside]))
blk = open_map + torch.randn(1, C, H, W) * 0.3                # a closing eyelid
dl = TR.blink_composite(cur, blk.expand(Bn, -1, -1, -1), msk, open_map, "delta")
check("delta: a blink adds only the eyelid deformation on top of the current eyes",
      torch.allclose(dl, cur + msk * (blk - open_map), atol=1e-6) and torch.equal(dl[outside], cur[outside]))
check("delta and replace agree where the current motion IS the neutral eyes-open pose (plain neutral talking)",
      torch.allclose(TR.blink_composite(open_batch, blk.expand(Bn, -1, -1, -1), msk, open_map, "delta"),
                     TR.blink_composite(open_batch, blk.expand(Bn, -1, -1, -1), msk, open_map, "replace"), atol=1e-5))
a_ = argparse.Namespace(emotion_data=str(tmp / "no_index"), base=None, emotion_pack="", blink_mode="delta",
                        lower_face_weight=3.0, mouth_face_weight=2.0, upper_face_weight=1.5)
(tmp / "no_index").mkdir()
(tmp / "no_index" / "index.json").write_text("{}")
h0 = TR.bank_hash(a_, "early")
check("a changed blink composite / loss mask changes the run identity (a resume of the old student is refused)",
      h0 != TR.bank_hash(argparse.Namespace(**{**vars(a_), "blink_mode": "replace"}), "early")
      and h0 != TR.bank_hash(argparse.Namespace(**{**vars(a_), "lower_face_weight": 1.0}), "early")
      and h0 == TR.bank_hash(argparse.Namespace(**vars(a_)), "early"))
print(f"\nALL {n_ok} RENDERER-TRAINING CPU CHECKS PASSED")
