"""Final validation: six-emotion comparison videos with the SAME audio and the SAME motion.

For every emotion (happy, sad, angry, surprise, disgust) it renders the motion produced by the real
runtime path (Mimi features -> emotion LoRA with guidance -> clamp -> motion gain -> denorm -> eased
display offset; qwen_avatar.emotion_preview.motions_for_feats) with

    teacher  = the avatar-fine-tuned IMTRenderer (full renderer, blink composite)
    original = weights/renderer_narrow.pt (what streamed before)
    final    = renderer_emotion_final.pt (stage B2)

and writes one MP4 per emotion (three panels side by side, the audio muxed in), a contact sheet, and the
numeric gate on exactly these frames (video_gate.json): expression transfer / shape per region of the
final renderer vs the teacher, teacher visibility, frame-to-frame spikes / flicker / energy, neutral
quality. The original renderer is scored with the same metrics so the improvement is explicit.

    python -m qwen_avatar.renderer_videos --base final.pt --emotion emotion_adapter.pt \
        --teacher renderer_avatar_ft.ckpt --orig weights/renderer_narrow.pt --final renderer_emotion_final.pt \
        --ref weights/ref.jpeg --blink weights/blink_motion.pt --mimi weights/mimi.safetensors \
        --wav tools/test_question.wav --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_NILOYS = Path(__file__).resolve().parent.parent
if str(_NILOYS) not in sys.path:
    sys.path.insert(0, str(_NILOYS))

from qwen_avatar import renderer_gate as RG                                          # noqa: E402
from qwen_avatar.dataset import atomic_write_text                                    # noqa: E402
from qwen_avatar.emotion import NULL_IDX, emotion_name, load_emotion_student, offset_table  # noqa: E402
from qwen_avatar.emotion_preview import (_label, audio_features, load_renderer,      # noqa: E402
                                         motions_for_feats, render_motion)
from qwen_avatar.features import load_audio, load_mimi_encoder                       # noqa: E402

EMOS = [1, 2, 3, 4, 5]


def _down(x):
    return F.avg_pool2d(x, 2)


@torch.no_grad()
def render_teacher_seq(teacher, motion, blink_len, device, chunk=8):
    out = []
    for i in range(0, motion.shape[0], chunk):
        m = motion[i:i + chunk].to(device, torch.float32)
        ph = (torch.arange(m.shape[0], device=device) + i) % max(blink_len, 1)
        out.append(teacher.render(m, ph).cpu())
    return torch.cat(out)


def _u8(x, tile):
    x = F.interpolate(x, size=(tile, tile), mode="bilinear", align_corners=False, antialias=True)
    return x.clamp(0, 1).mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()


def write_comparisons(out, stem, n, T, O, S, pcm16, tile, write_video):
    """One MP4 per emotion: teacher | original narrow | FINAL narrow, the same audio. + a contact sheet."""
    sheet = []
    for e in EMOS:
        nm = emotion_name(e)
        panels = []
        for lab, fr in (("teacher (full IMTRenderer)", T[e]), ("original narrow", O[e]), ("FINAL narrow", S[e])):
            u = _u8(fr, tile)
            panels.append(np.stack([_label(u[i], f"{lab} | {nm}") for i in range(u.shape[0])]))
        write_video(out / f"{stem}_{nm}_teacher_original_final.mp4", np.concatenate(panels, 2), pcm16)
        j = n // 2
        sheet.append(torch.cat([_down(T[e][j:j + 1]), _down(O[e][j:j + 1]), _down(S[e][j:j + 1])], 3)[0])
    try:
        import torchvision
        torchvision.utils.save_image(torch.stack(sheet), str(out / f"{stem}_contact_sheet.png"), nrow=1)
    except Exception as ex:                                             # noqa: BLE001
        print(f"[videos] contact sheet skipped: {ex!r}")


def video_metrics(T, O, S, n, regions):
    """The gate metrics on the rendered videos. Frames of all clips are stacked (downsampled to 256 px);
    'video' transfer = each emotion's frames vs the neutral-label run of the SAME audio (aligned per
    frame), temporal windows = the whole clip. Student = S (final) or O (original)."""
    def stack(D):
        fr = [_down(D[NULL_IDX])] + [_down(D[e]) for e in EMOS]
        return torch.cat(fr).numpy()
    Tn, Sn, On = stack(T), stack(S), stack(O)
    idx = {"neutral_ref": 0, "transfer": {"video": {}}, "pair_ref": {"video": {}},
           "windows": {"video": [], "base": [list(range(0, n))]}}        # base = the neutral (original adapter) run
    for i, e in enumerate(EMOS, 1):
        idx["transfer"]["video"][e] = list(range(i * n, (i + 1) * n))
        idx["pair_ref"]["video"][e] = list(range(0, n))
        idx["windows"]["video"].append(list(range(i * n, (i + 1) * n)))
    res = {}
    for name, X in (("final", Sn), ("original", On)):
        m = RG.evaluate_frames(X, Tn, idx, regions)
        m["identity"] = None
        res[name] = m
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--emotion", required=True, help="the trained emotion pack (emotion_adapter.pt)")
    ap.add_argument("--teacher", required=True, help="stage A fine-tuned IMTRenderer (renderer_avatar_ft.ckpt)")
    ap.add_argument("--orig", required=True, help="weights/renderer_narrow.pt")
    ap.add_argument("--final", required=True, help="renderer_emotion_final.pt")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--blink", default="")
    ap.add_argument("--blink_mode", default="", help="default: the mode stored in the final renderer's pack")
    ap.add_argument("--mimi", required=True)
    ap.add_argument("--wav", required=True, action="append")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cfg", type=float, default=None, help="guidance (default: the pack's)")
    ap.add_argument("--offset", type=float, default=None, help="display offset (default: the pack's)")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--tile", type=int, default=384)
    ap.add_argument("--imtalker_dir", default=str(_NILOYS.parent / "imtalker"))
    ap.add_argument("--no_gate_exit", action="store_true", help="smoke tests only: exit 0 even if the gate fails")
    ap.add_argument("--allow_ungated", action="store_true", help="smoke tests only: accept a renderer that did not pass its gate")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device if (torch.cuda.is_available() or a.device == "cpu") else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from qwen_avatar.preview import write_video
    from qwen_avatar.train_emotion_renderer import Teacher, face_mask

    model, _cfg, base_pack, epack = load_emotion_student(a.base, a.emotion, dev)
    d = epack.get("defaults") or {}
    cfg = float(a.cfg if a.cfg is not None else d.get("cfg_scale", 1.5))
    off = float(a.offset if a.offset is not None else d.get("offset", 0.0))
    af = base_pack["audio_features"]
    k, L = int(af["context"]), int(af["lookahead"])
    gain = float(base_pack.get("suggested_gain", 1.0))
    offs = offset_table(model)
    mimi = load_mimi_encoder(a.mimi, dev)
    D_orig, _ = load_renderer(a.orig, dev)
    D_fin, fin_pack = load_renderer(a.final, dev)
    er = fin_pack.get("emotion_renderer") or {}
    if er.get("marker") != "QWEN_EMOTION_V4" or er.get("stage") != "final" or \
            (not er.get("gate_pass") and not a.allow_ungated):
        raise SystemExit(f"{a.final} is not a gate-passed final-stage renderer (marker={er.get('marker')}, "
                         f"stage={er.get('stage')}, gate_pass={er.get('gate_pass')})")
    bm = a.blink_mode or er.get("blink_mode") or "delta"           # default: exactly what the distillation used
    teacher = Teacher(a.teacher, a.ref, a.blink or None, dev, a.imtalker_dir, bm if a.blink else "none",
                      tone_fix=bool(er.get("teacher_tone_fix", False)))      # the same teacher the students were gated on
    blink = int(getattr(D_fin.cfg, "blink_len", 0) or 0)
    print(f"[videos] cfg {cfg:g} offset {off:g} gain {gain:g} | teacher {Path(a.teacher).name} | original "
          f"{Path(a.orig).name} | final {Path(a.final).name} (step {fin_pack.get('step')})", flush=True)
    order = [NULL_IDX] + EMOS
    gate_in = []
    for wav in a.wav:
        pcm = load_audio(wav)[: int(a.seconds * 24000)]
        feats = audio_features(mimi, pcm, L, dev)
        mot = motions_for_feats(model, feats, k, L, af["pad"], order, cfg, 1.0, gain, off, offs).cpu()   # [6,F,32]
        n = mot.shape[1]
        T = {e: render_teacher_seq(teacher, mot[i], blink, dev) for i, e in enumerate(order)}
        O = {e: render_motion(D_orig, mot[i]) for i, e in enumerate(order)}
        S = {e: render_motion(D_fin, mot[i]) for i, e in enumerate(order)}
        pcm16 = (np.clip(pcm[: n * 960], -1, 1) * 32767).astype(np.int16)
        write_comparisons(out, Path(wav).stem, n, T, O, S, pcm16, a.tile, write_video)
        gate_in.append((Path(wav).stem, T, O, S, n, mot))
        print(f"[videos] {Path(wav).name}: 5 comparison videos + contact sheet in {out}", flush=True)
    return finish(a, out, gate_in, teacher, face_mask, dev, cfg, off)


def finish(a, out, gate_in, teacher, face_mask, dev, cfg, off):
    """Gate on the rendered videos, per clip; the final renderer must pass every one, the original's
    numbers are printed for comparison. Exit 3 on failure."""
    probe = gate_in[0][5].reshape(-1, 32)                       # the clip's own motion (variance-mask fallback only)
    _w, regions, _lm = face_mask(a.ref, teacher, probe, 1.5, dev, lambda *p: print("[videos]", *p, flush=True))
    th = dict(RG.DEFAULT_THRESHOLDS)
    report = {"cfg": cfg, "offset": off, "clips": {}}
    all_pass = True
    for stem, T, O, S, n, _mot in gate_in:
        res = video_metrics(T, O, S, n, regions)
        # 'video' transfer: the neutral-label run is the reference, so judge the teacher's own change too
        g = RG.check_gate(res["final"], res["original"], th, transfer_sets=("video",), vis_sets=("video",),
                          energy_sets=("video",), stage="videos")
        go = RG.check_gate(res["original"], res["original"], th, transfer_sets=("video",), vis_sets=("video",),
                           energy_sets=("video",), stage="videos(original, for comparison)")
        print(RG.format_gate(g, f"VIDEO GATE {stem}: FINAL narrow vs teacher"))
        print(RG.format_gate(go, f"for comparison, {stem}: ORIGINAL narrow vs teacher"))
        report["clips"][stem] = {"final": res["final"], "original": res["original"], "gate_final": g,
                                 "gate_original": go}
        all_pass = all_pass and g["pass"]
    report["pass"] = all_pass
    atomic_write_text(out / "video_gate.json", json.dumps(report, indent=1, default=float))
    print(f"[videos] video_gate.json: {'PASS' if all_pass else 'FAIL'}")
    if not all_pass:
        print("VIDEO GATE FAILED: the final renderer does not reproduce the teacher's expressions on the real "
              "LoRA output. Read the failing checks and their causes above; do not deploy this renderer.")
        return 0 if a.no_gate_exit else 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
