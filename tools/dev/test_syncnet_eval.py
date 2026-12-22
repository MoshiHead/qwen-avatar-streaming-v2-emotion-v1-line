"""CPU tests of qwen_avatar.syncnet_eval (the SyncNet port used by the F0b notebook).

    python tools/dev/test_syncnet_eval.py                          # always runs: everything that needs no downloaded file
    SYNCNET_ASSETS=<dir> python tools/dev/test_syncnet_eval.py     # + the calibration against the authors' published result

The ASSETS part needs syncnet_v2.model and example.avi in <dir> (the notebook downloads them, SHA-256 checked). It
reproduces the number the authors publish for their own example (offset 3, min dist 5.353, confidence 10.021): the proof
that the architecture, MFCC, windowing and distance scan match the reference implementation. The asset-free part checks
the plumbing with a random network: shapes, window counts, the offset sign convention and the crop geometry.
"""
import hashlib
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "niloys"))
import qwen_avatar.syncnet_eval as S                                            # noqa: E402

n_ok = 0
n_skip = 0


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


def raises(fn, exc=Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


torch.manual_seed(0)
rng = np.random.default_rng(0)

# ---- 1. architecture: the parameter names are those of the published checkpoint
m = S.SyncNetS().eval()
names = set(m.state_dict())
check("the network has the published module names (netcnnaud / netfcaud / netcnnlip / netfclip)",
      all(any(k.startswith(p) for k in names) for p in ("netcnnaud.", "netfcaud.", "netcnnlip.", "netfclip.")))
check("a 5-frame 224x224 BGR clip gives a 1024-D video embedding",
      m.forward_lip(torch.rand(2, 3, 5, 224, 224) * 255).shape == (2, 1024))
check("20 MFCC frames x 13 coefficients give a 1024-D audio embedding", m.forward_aud(torch.rand(2, 1, 13, 20)).shape == (2, 1024))

# ---- 2. window counts follow the reference (min(frames, floor(samples/640)) - 5)
check("n_windows_for: video shorter than audio -> frames - 5", S.n_windows_for(100, 16000 * 10) == 95)
check("n_windows_for: audio shorter than video -> floor(samples/640) - 5", S.n_windows_for(500, 640 * 60 + 100) == 55)
check("n_windows_for never goes negative", S.n_windows_for(3, 10_000) == 0)

# ---- 3. MFCC: shape, finite, and the framing of the reference (10 ms hop, 25 ms window)
a16 = np.round(np.clip(rng.normal(0, 0.1, 16000 * 3), -1, 1) * 32767)
f = S.mfcc(a16)
check("mfcc of 3 s at 16 kHz: 13 coefficients, about 100 frames per second",
      f.shape[1] == 13 and 295 <= f.shape[0] <= 302 and np.isfinite(f).all(), str(f.shape))
check("one video frame (40 ms) = 4 MFCC frames: 3 s -> about 75 video frames' worth", abs(f.shape[0] / 4 - 75) < 2)
check("mfcc of digital silence is finite (the log of zero energy is guarded)", np.isfinite(S.mfcc(np.zeros(16000))).all())
try:
    import python_speech_features as psf
    ref = psf.mfcc(a16, 16000)
    check("mfcc is numerically identical to python_speech_features.mfcc",
          f.shape == ref.shape and np.abs(f - ref).max() < 1e-9, f"max abs diff {np.abs(f - ref).max():.2e}")
except ImportError:
    n_skip += 1
    print("SKIP mfcc vs python_speech_features (package not installed here; the notebook does not need it)")
x24 = (rng.normal(0, 0.2, 24000 * 2) * 32767).astype(np.int16)
y16 = S.to_int16_16k(x24, 24000)
check("to_int16_16k: 2 s at 24 kHz -> 32000 samples at 16 kHz, int16-valued",
      len(y16) == 32000 and np.abs(y16).max() <= 32767 and np.allclose(y16, np.round(y16)))
check("to_int16_16k leaves a 16 kHz signal's length alone", len(S.to_int16_16k(x24[:16000], 16000)) == 16000)

# ---- 4. face crop geometry (formulas of the reference crop_video, for a known box)
bbox = (180.7, 58.8, 270.3, 177.1)
y0, y1, x0, x1 = S.crop_window(bbox, 0.4)
bs = max(177.1 - 58.8, 270.3 - 180.7) / 2
cy, cx = (58.8 + 177.1) / 2, (180.7 + 270.3) / 2
bsi = int(bs * 1.8)
check("crop_window follows the reference formulas",
      (y0, y1, x0, x1) == (int(cy + bsi - bs) - bsi, int(cy + bsi + bs * 1.8) - bsi,
                           int(cx + bsi - bs * 1.4) - bsi, int(cx + bsi + bs * 1.4) - bsi), f"{(y0, y1, x0, x1)}")
check("the crop window is taller than the face box and centred horizontally on it",
      (y1 - y0) > (177.1 - 58.8) and abs((x0 + x1) / 2 - cx) < 1.5)
img = np.zeros((1, 512, 512, 3), np.uint8)
img[0, 100:200, 150:250] = (200, 100, 50)                                     # an RGB block
crop = S.crop_faces(img, (150, 100, 250, 200))
check("crop_faces returns BGR uint8 [N,224,224,3]", crop.shape == (1, 224, 224, 3) and crop.dtype == np.uint8)
c = crop[0, 112, 112]
check("channel order: the RGB block (200,100,50) arrives as BGR (50,100,200)", tuple(int(v) for v in c) == (50, 100, 200), str(tuple(c)))
edge = S.crop_faces(np.full((1, 64, 64, 3), 7, np.uint8), (0, 0, 40, 40))
check("a window that leaves the image is padded with the reference's constant 110", (edge[0] == 110).any() and (edge[0] == 7).any())

# ---- 5. embeddings and scores with a random network (plumbing, not accuracy)
scorer = S.SyncNetScorer(model=S.SyncNetS(), device="cpu")
crops = rng.integers(0, 255, (40, 224, 224, 3), dtype=np.uint8)
au = np.round(rng.normal(0, 3000, 16000 * 2))
v, a = scorer.embed(crops, au)
nw = S.n_windows_for(40, len(au))
check("embed returns equal-length video and audio embeddings of the reference window count",
      v.shape == a.shape == (nw, 1024) and nw == 35, f"{tuple(v.shape)}")
check("a clip shorter than 6 frames yields no windows instead of raising", scorer.embed(crops[:4], au)[0].shape[0] == 0)
check("a missing network AND weights is refused", raises(lambda: S.SyncNetScorer(), ValueError))
check("a file that is not a checkpoint is refused, loudly", raises(lambda: S.load_syncnet(__file__), RuntimeError))

# ---- 6. the distance scan: offset sign, LSE-D / LSE-C definitions, vectorised == the reference's loop
D = 64
base = torch.randn(80, D)
au_f = base.clone()
r0 = S.sync_scores(base, au_f, vshift=6)
check("identical embeddings: offset 0, LSE-D 0, a large confidence", r0["offset"] == 0 and r0["min_dist"] < 1e-5 and r0["conf"] > 1.0,
      f"{r0['offset']} {r0['min_dist']:.2e} {r0['conf']:.2f}")
for k in (2, -3):
    # the AUDIO is advanced by k: video frame i then matches audio frame i + k  <=>  the video is LATE by k relative to the audio
    shifted_audio = torch.roll(base, -k, 0)
    sh = S.sync_scores(base[10:-10], shifted_audio[10:-10], vshift=6)
    check(f"a video late by {k:+d} frames gives offset {k:+d} (> 0 = video late, as in lipsync_metrics)", sh["offset"] == k,
          f"offset {sh['offset']}")
rnd = S.sync_scores(torch.randn(80, D), torch.randn(80, D), vshift=6)
check("unrelated embeddings have a confidence far below matched ones", rnd["conf"] < 0.4 * r0["conf"], f"{rnd['conf']:.2f} vs {r0['conf']:.2f}")


def reference_pdist(feat1, feat2, vshift):
    """The authors' calc_pdist, verbatim (a per-frame loop)."""
    win = vshift * 2 + 1
    feat2p = torch.nn.functional.pad(feat2, (0, 0, vshift, vshift))
    return [torch.nn.functional.pairwise_distance(feat1[[i], :].repeat(win, 1), feat2p[i:i + win, :]) for i in range(len(feat1))]


f1, f2 = torch.randn(30, D), torch.randn(30, D)
ref_d = torch.stack(reference_pdist(f1, f2, 5), 0)
check("pdist_curve equals the reference calc_pdist loop", torch.allclose(S.pdist_curve(f1, f2, 5), ref_d, atol=1e-5),
      f"max diff {float((S.pdist_curve(f1, f2, 5) - ref_d).abs().max()):.2e}")
mdist = ref_d.mean(0)
minval, minidx = torch.min(mdist, 0)
sc = S.sync_scores(f1, f2, 5)
check("min_dist (LSE-D) is the minimum of the mean curve and conf (LSE-C) is median - minimum",
      abs(sc["min_dist"] - float(minval)) < 1e-5 and abs(sc["conf"] - float(torch.median(mdist) - minval)) < 1e-5
      and sc["offset"] == 5 - int(minidx))
check("fewer than 3 windows give NaN scores, not an exception", np.isnan(S.sync_scores(f1[:2], f2[:2])["conf"]))


# ---- 7. calibration against the authors' published result (needs the downloaded weights + example video)
assets = Path(os.environ.get("SYNCNET_ASSETS", ""))
w, ex = assets / "syncnet_v2.model", assets / "example.avi"
if os.environ.get("SYNCNET_ASSETS") and w.is_file() and ex.is_file() and S.find_ffmpeg():
    check("the weights file is the published one (SHA-256)", S.sha256_file(w) == S.SYNCNET_SHA256)
    real = S.SyncNetScorer(w, "cpu")
    frames, audio, fps = S.load_av_file(ex)
    check("the example video is 25 fps", abs(fps - 25.0) < 1e-6, f"{fps}")
    import cv2
    bgr = np.stack([cv2.resize(fr[..., ::-1].copy(), (S.CROP, S.CROP)) for fr in frames])
    ve, ae = real.embed(bgr, audio)
    r = real.score(ve, ae)
    E = S.EXAMPLE_EXPECTED
    check("example.avi reproduces the published AV offset (3)", r["offset"] == E["offset"], f"{r['offset']}")
    check("example.avi reproduces the published min distance (5.353 +- 0.05)", abs(r["min_dist"] - E["min_dist"]) < 0.05,
          f"{r['min_dist']:.3f}")
    check("example.avi reproduces the published confidence (10.021 +- 0.2)", abs(r["conf"] - E["conf"]) < 0.2, f"{r['conf']:.3f}")
    nw = len(ve)
    rev = real.score(ve, real.audio_embed(audio[::-1].copy(), nw))
    check("the SAME video against time-reversed audio has a far lower confidence (the negative control works)",
          rev["conf"] < 0.5 * r["conf"], f"{rev['conf']:.2f} vs {r['conf']:.2f}")
    sh = real.score(ve[: nw - 20], real.audio_embed(audio[16000:], nw - 20))
    check("the same video against audio shifted by 1 s loses the sync (confidence collapses or the offset leaves the +-15 window)",
          sh["conf"] < 0.5 * r["conf"] or abs(sh["offset"] - r["offset"]) >= 5, f"conf {sh['conf']:.2f} offset {sh['offset']}")
    d = Path(tempfile.mkdtemp())
    (d / "x.bin").write_bytes(b"abc")
    check("download_checked rejects a wrong SHA-256 and leaves no file behind",
          raises(lambda: S.download_checked((d / "x.bin").as_uri(), d / "y.bin", hashlib.sha256(b"zzz").hexdigest()), RuntimeError)
          and not (d / "y.bin").exists())
    check("download_checked accepts the right SHA-256",
          S.download_checked((d / "x.bin").as_uri(), d / "z.bin", hashlib.sha256(b"abc").hexdigest()).read_bytes() == b"abc")
    print("CALIBRATION OK: the published example is reproduced")      # the notebook looks for exactly this line
else:
    n_skip += 1
    print("SKIP calibration against the published example (set SYNCNET_ASSETS=<dir with syncnet_v2.model + example.avi>)")
print(f"\nALL {n_ok} SYNCNET-EVAL CHECKS PASSED" + (f" ({n_skip} skipped)" if n_skip else ""))

