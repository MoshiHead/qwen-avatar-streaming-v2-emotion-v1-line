"""CPU test of the B2 lower-face loss weight (train_renderer_avatar.lower_face_mask + train_emotion_renderer.face_mask).

    python tools/dev/test_lower_face_mask.py

Uses a synthetic, anatomically ordered 68-point landmark set (iBUG layout, normalized): jaw 0-16, brows 17-26, nose
27-35, eyes 36-47, lips 48-67. Needs numpy, torch, opencv-python(-headless); no GPU, no weights.
"""
import sys
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "niloys"))
sys.path.insert(0, str(ROOT / "src" / "imtalker" / "renderer"))
sys.path.insert(0, str(ROOT / "src" / "imtalker"))
import train_renderer_avatar as TRA                                          # noqa: E402

n_ok = 0


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


def synth_landmarks():
    lm = np.zeros((68, 2), np.float32)
    t = np.linspace(0, np.pi, 17)
    lm[0:17] = np.stack([0.5 - 0.30 * np.cos(t), 0.45 + 0.42 * np.sin(t)], 1)         # jaw: ear -> chin -> ear
    lm[17:22] = np.stack([np.linspace(0.28, 0.45, 5), np.full(5, 0.30)], 1)           # brows
    lm[22:27] = np.stack([np.linspace(0.55, 0.72, 5), np.full(5, 0.30)], 1)
    lm[27:31] = np.stack([np.full(4, 0.5), np.linspace(0.34, 0.50, 4)], 1)            # nose bridge
    lm[31:36] = np.stack([np.linspace(0.44, 0.56, 5), np.full(5, 0.55)], 1)           # nose base
    lm[36:42] = np.stack([np.linspace(0.30, 0.42, 6), np.full(6, 0.38)], 1)           # eyes
    lm[42:48] = np.stack([np.linspace(0.58, 0.70, 6), np.full(6, 0.38)], 1)
    for i in range(12):                                                                # outer lips, CLOSED (reference)
        a = 2 * np.pi * i / 12
        lm[48 + i] = [0.5 + 0.10 * np.cos(a), 0.68 + 0.012 * np.sin(a)]
    for i in range(8):                                                                 # inner lips
        a = 2 * np.pi * i / 8
        lm[60 + i] = [0.5 + 0.07 * np.cos(a), 0.68 + 0.008 * np.sin(a)]
    return lm


lm = synth_landmarks()
S = 512
low = TRA.lower_face_mask(lm, S)[..., 0] > 0
eye, mouth, upper = [m[..., 0] > 0 for m in TRA.clip_masks(lm)]
check("lower_face_mask is [H, W, 1] float32 in {0, 1}", TRA.lower_face_mask(lm, S).shape == (S, S, 1)
      and set(np.unique(TRA.lower_face_mask(lm, S))) <= {0.0, 1.0})
y_nose, y_chin, y_brow = int(0.55 * S), int(0.87 * S), int(0.30 * S)
check("it reaches the chin (the area the closed-lip mask never covered)", bool(low[y_chin - 12, S // 2]))
check("it covers the jaw line and the lower lip region", bool(low[int(0.74 * S), S // 2]) and bool(low[int(0.80 * S), int(0.40 * S)]))
check("it does not reach the eyes / brows / forehead (those keep their own weights)",
      not low[:int(0.50 * S)].any())
extra = low & ~mouth & ~eye
check("it adds a large area outside the closed-lip mask (where an opened mouth and teeth are drawn)",
      extra.sum() > 3 * mouth.sum(), f"{int(extra.sum())} px vs closed-lip mask {int(mouth.sum())} px")

# ---- the weight map built by face_mask: eyes + mouth + 1.5 x upper (unchanged) + lower_weight x lower
sys.modules.setdefault("face_alignment", types.SimpleNamespace(
    LandmarksType=types.SimpleNamespace(TWO_D=1),                 # truthy, like the real enum member
    FaceAlignment=lambda *a, **k: types.SimpleNamespace(get_landmarks=lambda img: [lm * 512.0])))
import qwen_avatar.train_emotion_renderer as TR                              # noqa: E402
from PIL import Image                                                         # noqa: E402

ref = ROOT / "tools" / "_lf_test_ref.png"
Image.fromarray(np.full((64, 64, 3), 128, np.uint8)).save(ref)
try:
    dev = torch.device("cpu")
    w0, reg0, _ = TR.face_mask(str(ref), None, None, 1.5, dev, lambda *a: None, lower_weight=0.0)
    w1, reg1, _ = TR.face_mask(str(ref), None, None, 1.5, dev, lambda *a: None, lower_weight=1.0)
finally:
    ref.unlink()
w0, w1 = w0[0, 0].numpy(), w1[0, 0].numpy()
_old = np.clip(eye.astype(np.float32) + mouth, 0, 1) + 1.5 * upper * (1 - np.clip(eye.astype(np.float32), 0, 1))
check("lower_weight = 0 reproduces the previous mask exactly (eyes + mouth + 1.5 x upper, built independently)",
      np.allclose(w0, _old, atol=1e-6) and float(w0[y_chin - 12, S // 2]) == 0.0)
check("lower_weight = 1 gives the chin / lower face a weight", float(w1[y_chin - 12, S // 2]) == 1.0)
check("... and changes nothing where the old mask already had a weight",
      bool(np.array_equal(w1[w0 > 0], w0[w0 > 0])))
check("the gate REGIONS are identical with and without it (only training weights change)",
      all(np.array_equal(reg0[k], reg1[k]) for k in reg0))
check("brow / eye weights are unchanged (1.5 x upper outside the eyes)", float(w1[y_brow, int(0.35 * S)]) == float(w0[y_brow, int(0.35 * S)]))
ref2 = ROOT / "tools" / "_lf_test_ref2.png"
Image.fromarray(np.full((64, 64, 3), 128, np.uint8)).save(ref2)
try:
    w2, reg2, _ = TR.face_mask(str(ref2), None, None, 1.5, torch.device("cpu"), lambda *a: None,
                               lower_weight=3.0, mouth_weight=2.0)
finally:
    ref2.unlink()
w2 = w2[0, 0].numpy()
lips = mouth & ~eye
check("mouth_weight = 2 doubles the weight of the lips (outside the eye ellipses)",
      bool(np.allclose(w2[lips], w1[lips] + 1.0, atol=1e-6)))
low_only = low & ~mouth & ~eye & (w0 == 0)
check("lower_weight = 3 gives the open-mouth / chin area a weight of 3 where nothing weighted before",
      bool(np.allclose(w2[low_only], 3.0, atol=1e-6)))
check("... and the gate REGIONS still do not change with either weight", all(np.array_equal(reg0[k], reg2[k]) for k in reg0))
print(f"\nALL {n_ok} LOWER-FACE-MASK CHECKS PASSED")
