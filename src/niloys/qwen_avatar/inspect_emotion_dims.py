"""Which motion dimensions does an emotion actually move -- and does the renderer draw them?

`diagnose_emotion` answers "is it stable and does anything render". This tool answers the next
question, which is the one that matters when the six panels still LOOK alike:

    the emotion changes N % of the pixels -- but is that a facial expression (brows / eyes / mouth
    corners: a small, strong change) or a low-amplitude change smeared over the whole frame?

It reports, per emotion, the displacement in RAW avatar-motion units with its strongest
dimensions, its cosine against the dataset's own expression offset, and the rendered change at the
emotion's own amplitude (p50 / p95 / max |dpix|, share of pixels above 8/255, and the spatial
centroid + spread -- a mouth or brow region concentrates, a global warp does not).

Then, per motion dimension (probed at the amplitude the emotions actually use), how strongly and
where the renderer responds. The cross-reference at the end is the verdict.

Usage
-----
  python -m qwen_avatar.inspect_emotion_dims \\
      --base weights/adapter/Darknsu__qwen-motion-adapter-v1/final.pt \\
      --emotion runs/emotion_v1/emotion_adapter.pt --renderer weights/renderer_narrow.pt \\
      --mimi weights/mimi.safetensors --wav tools/test_question.wav --device cuda
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_NILOYS = str(Path(__file__).resolve().parent.parent)
if _NILOYS not in sys.path:
    sys.path.insert(0, _NILOYS)

from qwen_avatar.emotion import EMOTION_NAMES, NULL_IDX, load_emotion_student, offset_table  # noqa: E402
from qwen_avatar.emotion_preview import audio_features, load_renderer, render_motion          # noqa: E402
from qwen_avatar.features import load_audio, load_mimi_encoder, stack_context                 # noqa: E402

PROBE_FRAMES = 24          # frames rendered for the pixel measurements (evenly spread over the clip)


@torch.no_grad()
def free_run(model, x, eid: int, cfg: float):
    """Audio features [n+L,F] -> normalized motion [n+L,2,32] for one label."""
    st = model.init_state(1, x.device, torch.float32)
    ids = torch.tensor([eid], device=x.device)
    return torch.stack([model.step_ids(x[t:t + 1], st, ids, cfg=cfg) for t in range(x.shape[0])], 1)[0]


def spatial(d: torch.Tensor):
    """[F,H,W] |dpix| (0-1) -> (mean 0-255, p95, max, centroid_y, centroid_x, spread_y), all 0-1."""
    v = (d * 255.0).flatten()
    mean = float(v.mean())
    q95 = float(torch.quantile(v[::7].float(), 0.95))       # subsample: the tensors are 6M values
    mx = float(v.max())
    m = d.mean(0)                                           # [H, W]
    tot = float(m.sum()) + 1e-8
    H, W = m.shape
    ys = torch.arange(H, device=m.device, dtype=m.dtype)
    xs = torch.arange(W, device=m.device, dtype=m.dtype)
    my, mx_ = m.sum(1), m.sum(0)
    cy = float((my * ys).sum() / tot) / H
    cx = float((mx_ * xs).sum() / tot) / W
    vy = float(((ys - cy * H) ** 2 * my).sum() / tot) ** 0.5 / H
    return mean, q95, mx, cy, cx, vy


def where(cy: float, vy: float) -> str:
    if vy > 0.22:
        return "global (head/scale/blur)"
    return "upper face" if cy < 0.45 else ("mid face" if cy < 0.6 else "mouth/jaw")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="base Qwen audio adapter (final.pt)")
    ap.add_argument("--emotion", required=True, help="emotion adapter pack")
    ap.add_argument("--renderer", required=True)
    ap.add_argument("--mimi", required=True)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--cfg", type=float, default=0.0, help="emotion guidance (0 = the pack's default)")
    ap.add_argument("--cfgs", default="",
                    help="extra guidance values (comma list) for the rendered-change table: use it to see "
                         "whether a bigger amplitude turns the change into a facial feature or just a "
                         "stronger global warp")
    ap.add_argument("--top", type=int, default=6, help="how many dimensions to show per list")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    dev = torch.device(a.device)
    # clamp OFF: this analysis is about the motion the model produces, not the safety net
    model, cfg, base_pack, epack = load_emotion_student(a.base, a.emotion, dev, motion_clamp=0.0)
    D, _ = load_renderer(a.renderer, dev)
    mimi = load_mimi_encoder(a.mimi, dev)
    af = base_pack["audio_features"]
    k, L = int(af["context"]), int(af["lookahead"])
    gain = float(base_pack.get("suggested_gain", 1.0) or 1.0)
    cfg_used = a.cfg if a.cfg > 0 else float((epack.get("defaults") or {}).get("cfg_scale", 1.5))

    pcm = load_audio(a.wav)
    feats = audio_features(mimi, pcm, L, dev)
    x = stack_context(feats.float(), k, [float(v) for v in af["pad"]])
    std = model.motion_std.detach().float()               # keep on the model's device (used with GPU tensors)

    print(f"[inspect] {Path(a.wav).name}: {x.shape[0]} steps | cfg {cfg_used:g} | clamp OFF | "
          f"gain {gain:.2f} | probe frames {PROBE_FRAMES}")
    none = free_run(model, x, NULL_IDX, cfg_used)
    preds = {e: free_run(model, x, e, cfg_used) for e in range(1, 6)}
    vis = slice(L, None)

    # ---- 1. the displacement the label adds (raw avatar units, averaged over the clip)
    data = offset_table(epack).to(std.device)                     # [7,32] peak offsets, raw units
    dn = {e: (preds[e][vis].mean(dim=(0, 1)) - none[vis].mean(dim=(0, 1))) for e in preds}
    dr = {e: dn[e] * std for e in dn}                             # denorm is affine -> scale the delta
    print("\n[inspect] displacement per label (raw units, mean over the clip) vs the dataset offset")
    print(f"[inspect] {'emotion':10s} {'|d|':>7} {'cos(data)':>10} {'|d|/|data|':>11}  strongest dims")
    for e in preds:
        d, ref = dr[e], data[e]
        cs = float(F.cosine_similarity(d[None], ref[None]))
        ratio = float(d.norm()) / max(float(ref.norm()), 1e-8)
        top = torch.topk(d.abs(), a.top).indices
        dims = "  ".join(f"#{int(i)} {float(d[i]):+.2f}" for i in top)
        print(f"[inspect] {EMOTION_NAMES[e]:10s} {float(d.norm()):7.2f} {cs:10.3f} {ratio:11.2f}  {dims}")

    # ---- 2. per-dimension amplitude the emotions use, and the natural spread of each dimension
    amp = torch.zeros(32, device=std.device)
    for e in dr:
        amp = torch.maximum(amp, dr[e].abs())
    used = (amp > 1e-3).nonzero().flatten()
    print(f"\n[inspect] {len(used)}/32 dims are used by at least one label")
    top_std = torch.topk(std, a.top).indices
    print(f"[inspect] the {a.top} dims with the largest natural spread (motion_std = how much this "
          f"avatar moves them at all): " + "  ".join(f"#{int(i)} {float(std[i]):.2f}" for i in top_std))

    # ---- 2b. is the label's displacement a DISTINCT direction, or just "more" of the motion the
    # avatar already makes? PCA of the neutral (original-adapter) motion: PC1..PC3 carry the
    # head / jaw / articulation variance. A label whose displacement lies INSIDE that span is not a
    # separate expression direction -- it is more of the same motion, which no renderer can turn
    # into a brow raise. A label with a large residual OUTSIDE the span is a genuinely new direction.
    nm = none[vis].reshape(-1, 32).float()
    nm = nm - nm.mean(0, keepdim=True)
    _u, _s, _vh = torch.linalg.svd(nm, full_matrices=False)
    share = (_s ** 2) / (_s ** 2).sum()
    pcs = _vh[:3]                                   # [3,32] in NORMALIZED motion space
    print(f"\n[inspect] how much of the avatar's own motion the top PCs explain: PC1 {float(share[0])*100:.0f}% "
          f"PC2 {float(share[1])*100:.0f}% PC3 {float(share[2])*100:.0f}% "
          f"(top-3 {float(share[:3].sum())*100:.0f}% of all variance)")
    print(f"[inspect] {'emotion':10s} {'cos PC1':>8} {'cos PC2':>8} {'cos PC3':>8} {'inside top-3':>13}  meaning")
    for e in preds:
        dv = dn[e]
        u = dv / dv.norm().clamp_min(1e-8)
        cs = pcs @ u
        inside = float((pcs.T @ cs).norm())
        meaning = ("more of the SAME motion" if inside > 0.75 else
                   ("partly new" if inside > 0.45 else "a DISTINCT direction"))
        print(f"[inspect] {EMOTION_NAMES[e]:10s} {float(cs[0]):+8.2f} {float(cs[1]):+8.2f} {float(cs[2]):+8.2f} "
              f"{inside:13.2f}  {meaning}")

    # ---- 3. how the renderer responds to each dimension, at the amplitude the emotions use
    raw_base = model.denorm_motion(none[vis].reshape(-1, 32)).float()
    n_frames = raw_base.shape[0]
    idx = torch.linspace(0, n_frames - 1, min(PROBE_FRAMES, n_frames)).long().to(raw_base.device)
    base_fr = render_motion(D, raw_base[idx])
    print(f"\n[inspect] renderer response per dimension (probe = {len(idx)} frames, amplitude = the "
          f"label's own delta on that dim)")
    print(f"[inspect] {'dim':>4} {'amp':>7} {'mean|dpix|':>11} {'per unit':>9} {'p95':>7} {'cy':>6} "
          f"{'spread':>7}   where")
    sens, sensu = {}, {}
    for i in used.tolist():
        delta = float(amp[i]) * (1.0 if float(sum(dr[e][i] for e in dr)) >= 0 else -1.0)
        m = raw_base[idx].clone()
        m[:, i] += delta
        fr = render_motion(D, m)
        mean, q95, mx, cy, cx, vy = spatial((fr - base_fr).abs().mean(1))
        sens[i] = mean
        sensu[i] = mean / max(float(amp[i]), 1e-6)          # per unit of motion: is this dim "efficient"?
        print(f"[inspect] {i:>4} {float(amp[i]):7.2f} {mean:11.3f} {sensu[i]:9.2f} {q95:7.1f} {cy:6.2f} "
              f"{vy:7.2f}   {where(cy, vy)}")

    # ---- 4. the verdict: are the dims the emotion uses the dims the renderer draws best?
    # Ranked PER UNIT: with a near-uniform renderer the absolute ranking is circular (it just picks the
    # largest amplitudes), so the per-unit ranking is the meaningful one.
    order_use = sorted(used.tolist(), key=lambda i: -float(amp[i]))
    order_face = sorted(sensu, key=lambda i: -sensu[i])
    top_use, top_face = set(order_use[:a.top]), set(order_face[:a.top])
    spread = max(sensu.values()) / max(min(sensu.values()), 1e-6)
    print(f"\n[inspect] the label's {a.top} strongest dims          : {sorted(top_use)}")
    print(f"[inspect] the {a.top} most 'efficient' dims (per unit) : {sorted(top_face)}")
    print(f"[inspect] overlap: {len(top_use & top_face)}/{a.top}   | per-unit sensitivity spread: "
          f"{spread:.1f}x ({min(sensu.values()):.2f}..{max(sensu.values()):.2f})")
    if spread < 3.0:
        print("[inspect] The renderer is essentially ISOTROPIC: every dim moves the image by about the "
              "same (small) amount per unit, so the emotion cannot be made 'localized' by choosing "
              "dims -- only a bigger amplitude or a re-distilled renderer changes how visible it is.")
        print("[inspect] A narrow renderer distilled on NON-emotional motion was never trained on these "
              "displacements; mapping them to a faint whole-frame change is what a mean-regressing "
              "student does. notebooks 05a / 05c (stage A avatar fine-tune + stage B distil on emotional "
              "motion) is the fix for that, and the emotion adapter does not need retraining.")

    # ---- 5. per-label rendered change, with its spatial signature (for the analysis cfg and any --cfgs)
    extra = [float(v) for v in str(a.cfgs).split(",") if str(v).strip()]
    for cc in [cfg_used] + [c for c in extra if abs(c - cfg_used) > 1e-9]:
        preds_c = preds if cc == cfg_used else {e: free_run(model, x, e, cc) for e in range(1, 6)}
        print(f"\n[inspect] rendered change per label vs the original at cfg {cc:g} "
              f"(probe frames, 0-255 units)")
        print(f"[inspect] {'emotion':10s} {'mean':>6} {'p50':>6} {'p95':>6} {'max':>6} {'>8/255':>7} "
              f"{'cy':>5} {'spread':>7}  where")
        for e in preds_c:
            raw_e = model.denorm_motion(preds_c[e][vis].reshape(-1, 32)).float()
            fr = render_motion(D, raw_e[idx])
            d = (fr - base_fr).abs().mean(1)
            mean, q95, mx, cy, cx, vy = spatial(d)
            v = (d * 255.0).flatten()
            p50 = float(torch.quantile(v[::7], 0.50))
            strong = float((v > 8.0).float().mean()) * 100.0
            print(f"[inspect] {EMOTION_NAMES[e]:10s} {mean:6.2f} {p50:6.2f} {q95:6.1f} {mx:6.1f} "
                  f"{strong:6.2f}% {cy:5.2f} {vy:7.2f}  {where(cy, vy)}")
        if cc == cfg_used:
            print("[inspect] Compare the rows across cfg values: if `spread` falls and `where` becomes")
            print("[inspect] mouth/jaw or upper face as the amplitude grows, the renderer DOES localise the")
            print("[inspect] expression and amplitude is the lever. If `spread` stays ~0.2+ and `where`")
            print("[inspect] stays 'global' while p95 grows, it is only a stronger whole-frame warp.")

    print("\n[inspect] HOW TO READ THIS")
    print("  cos(data) ~1   : the label moves the dims the dataset's expression moves (motion is right)")
    print("  |d|/|data| ~1  : the size is right (cfg only amplifies -- a knob, not a fix)")
    print("  overlap high   : the emotion uses dims this renderer draws -> raise cfg / strength, or")
    print("                   train with a larger expression weight")
    print("  overlap low    : the emotion expresses in dims this renderer barely draws -> the TARGET is")
    print("                   wrong for this avatar: emphasise the renderer-responsive dims when training")
    print("  'global' rows  : the change is a head / scale / blur shift, not a facial feature, which is")
    print("                   exactly what looks like 'the same face'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
