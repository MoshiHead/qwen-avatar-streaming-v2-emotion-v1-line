"""
Avatar renderer fine-tune - data preparation (RENDERER_FT_V1, ported to qwen-avatar-streaming-v2).

Ported unchanged from IMTalker_Personaplex_emotion_train_avatar/train_renderer_avatar.ipynb (R2); the
IMTalker renderer code is byte-identical in both repositories. Used by
notebooks/06_train_emotion_renderer.ipynb (stage A: teacher renderer fine-tune).

videos_512/<stem>.mp4 (the exact 512x512 @ 25 fps crops the motion latents were
extracted from)  ->  <out_dir>/frames/<stem>/<frame_idx>.jpg  (every --stride-th frame)
                 ->  <out_dir>/index.json  (emotion, split, frame list, 68-point landmarks)

Landmarks: median of face_alignment 68-pt landmarks on 3 frames per clip
(normalized to [0, 1]); used only for the eye / mouth / brow-forehead loss masks.
Resumable: clips whose frames + landmarks already exist are skipped.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

EMOTION_MAP = {"neutral": 0, "neutrality": 0, "happy": 1, "happiness": 1, "sad": 2, "sadness": 2,
               "angry": 3, "anger": 3, "surprise": 4, "surprised": 4, "disgust": 5, "disgusted": 5}


def parse_emotion(stem):
    for tok in stem.lower().split("_"):
        if tok in EMOTION_MAP:
            return EMOTION_MAP[tok]
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--videos_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--stride", type=int, default=8, help="keep every N-th frame (25 fps / 8 = ~3 fps)")
    p.add_argument("--val_every", type=int, default=40, help="every N-th clip (sorted) goes to validation")
    p.add_argument("--jpg_quality", type=int, default=95)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=0,
                   help="smoke test: only N clips, evenly spaced over the sorted list (mixes speakers + emotions)")
    args = p.parse_args(argv)

    import cv2
    import face_alignment

    videos = sorted(Path(args.videos_dir).glob("*.mp4"))
    if 0 < args.limit < len(videos):
        step = len(videos) / args.limit
        videos = [videos[int(i * step)] for i in range(args.limit)]
    assert videos, f"no .mp4 in {args.videos_dir}"
    out_dir = Path(args.out_dir)
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {"clips": {}}
    lm_type = getattr(face_alignment.LandmarksType, "TWO_D", None) or face_alignment.LandmarksType._2D
    fa = face_alignment.FaceAlignment(lm_type, device=args.device, flip_input=False)

    n_new, n_fail = 0, 0
    for ci, vp in enumerate(videos):
        stem = vp.stem
        clip_dir = out_dir / "frames" / stem
        if stem in index["clips"] and clip_dir.exists():
            continue
        cap = cv2.VideoCapture(str(vp))
        frames, idx = [], 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if idx % args.stride == 0:
                frames.append((idx, fr))
            idx += 1
        cap.release()
        if len(frames) < 2:
            print(f"[skip] {stem}: too short")
            n_fail += 1
            continue
        h, w = frames[0][1].shape[:2]
        probe = [frames[0], frames[len(frames) // 2], frames[-1]]
        lms = []
        for _, fr in probe:
            try:
                res = fa.get_landmarks(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            except Exception:
                res = None
            if res:
                lms.append(np.asarray(res[0], dtype=np.float32)[:68, :2])
        if not lms:
            print(f"[skip] {stem}: no landmarks")
            n_fail += 1
            continue
        lm = np.median(np.stack(lms), axis=0) / np.array([w, h], dtype=np.float32)
        clip_dir.mkdir(parents=True, exist_ok=True)
        names = []
        for fidx, fr in frames:
            name = f"{fidx:05d}.jpg"
            if (w, h) != (512, 512):
                fr = cv2.resize(fr, (512, 512), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(clip_dir / name), fr, [cv2.IMWRITE_JPEG_QUALITY, args.jpg_quality])
            names.append(name)
        index["clips"][stem] = {
            "emotion": parse_emotion(stem),
            "split": "val" if ci % args.val_every == 0 else "train",
            "frames": names,
            "landmarks": lm.round(5).tolist(),
        }
        n_new += 1
        if n_new % 100 == 0:
            index_path.write_text(json.dumps(index))
            print(f"  {n_new} clips prepared ({ci + 1}/{len(videos)})", flush=True)
    index_path.write_text(json.dumps(index))

    clips = index["clips"].values()
    names = ["neutral", "happy", "sad", "angry", "surprise", "disgust"]
    for split in ("train", "val"):
        cnt = [sum(1 for c in clips if c["split"] == split and c["emotion"] == e) for e in range(6)]
        nfr = sum(len(c["frames"]) for c in clips if c["split"] == split)
        print(f"[{split}] clips per emotion: " + ", ".join(f"{n}={k}" for n, k in zip(names, cnt))
              + f" | frames={nfr}")
    print(f"[done] new={n_new} failed={n_fail} -> {index_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
