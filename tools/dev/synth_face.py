"""A synthetic 68-point face (iBUG layout) with a KNOWN mouth opening, shared by the F0b CPU tests.

    template()  one neutral face, inter-ocular distance 100 (outer eye corners 36 / 45), y grows downwards
    face(opening, shift=, scale=, rot=, noise=)
                landmarks [N,68,2]: the three inner-lip pairs separated by 2 x 50 x opening, then rotated, scaled, shifted
                and noised. mouth_opening() of the result equals `opening` exactly (inter-ocular units).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "niloys"))
from qwen_avatar import face_metrics as FM                                      # noqa: E402

_RNG = np.random.default_rng(0)


def template() -> np.ndarray:
    p = np.zeros((68, 2))
    p[0:17] = [(-110 + 220 * t, 40 + 135 * (1 - (2 * t - 1) ** 2)) for t in np.linspace(0, 1, 17)]
    p[17:22] = [(-95 + 38 * k, -70 - 4 * k) for k in range(5)]
    p[22:27] = [(15 + 38 * k, -82 + 4 * k) for k in range(5)]
    p[27:31] = [(0, -30 + 20 * k) for k in range(4)]
    p[31:36] = [(-30 + 15 * k, 55) for k in range(5)]
    p[36:42] = [(-50, -35), (-38, -42), (-24, -42), (-10, -35), (-24, -29), (-38, -29)]       # eye width 40, height 13
    p[42:48] = [(10, -35), (24, -42), (38, -42), (50, -35), (38, -29), (24, -29)]
    p[48:60] = [(-30 + 5 * k, 100) for k in range(12)]
    p[60:68] = [(-20, 100), (-10, 98), (0, 98), (10, 98), (20, 100), (10, 102), (0, 102), (-10, 102)]
    p[48], p[54] = (-27.5, 100), (27.5, 100)                    # mouth corners 55 apart
    return p


T0 = template()


def face(opening, shift=None, scale=1.0, rot=0.0, noise=0.0, rng=None) -> np.ndarray:
    opening = np.asarray(opening, np.float64)
    out = np.repeat(T0[None], len(opening), 0).copy()
    for up, lo in FM.INNER_PAIRS:
        out[:, up, 1] = 100 - 50.0 * opening
        out[:, lo, 1] = 100 + 50.0 * opening
    c, s = np.cos(rot), np.sin(rot)
    out = out @ np.array([[c, -s], [s, c]]).T * scale
    if shift is not None:
        out = out + np.asarray(shift, np.float64).reshape(-1, 1, 2) if np.ndim(shift) == 2 else out + np.asarray(shift)
    if noise:
        out = out + (rng or _RNG).normal(0, noise, out.shape)
    return out
