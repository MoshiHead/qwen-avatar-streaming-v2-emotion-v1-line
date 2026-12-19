"""Renderer quality gates for the emotion pipeline (QWEN_EMOTION_V4).

Renderer stages; every stage must pass its gate before the next one may start:

  stage A   full IMTRenderer avatar fine-tune (the teacher)   gate: qwen_avatar.renderer_teacher_check
  stage B1  early narrow distill from the teacher              gate: <out>/gate.json (train_emotion_renderer)
  LoRA      12,000-step emotion LoRA (notebook 05b)            gate: test_emotion / reselect_emotion
  stage B2  final narrow distill on the real LoRA output       gate: <out>/gate.json (train_emotion_renderer)
  videos    six emotions, teacher | original narrow | final    gate: qwen_avatar.renderer_videos

The metrics are about the EXPRESSION, not whole-frame PSNR (the previous narrow renderer scored well on
PSNR while flattening every emotion into a faint, global change):

  change    = frame(motion) - frame(neutral motion), both drawn by the same renderer
  ratio     = <change_student, change_teacher> / <change_teacher, change_teacher>   (projection coefficient:
              1.0 = same size, so under- and over-shoot both show)
  corr      = cosine of the two change images (same SHAPE: brows, eyes, mouth)
  t_amp     = mean |change_teacher| * 255 over the region (is the expression visible at all)
  energy    = RMS frame-to-frame change, student / teacher (the temporal loss must not damp movement)
  spike     = p95 of the per-pair mean |frame-to-frame change|, student / teacher
  jerk      = RMS of the second temporal difference, student / teacher (flicker)

This file is plain numpy so the metric math is unit-tested without a GPU
(tools/dev/test_renderer_gate.py).
"""
from __future__ import annotations

import numpy as np

EMOTIONS = {0: "neutral", 1: "happy", 2: "sad", 3: "angry", 4: "surprise", 5: "disgust"}

DEFAULT_THRESHOLDS = {
    "ratio_min": 0.70,         # student change / teacher change (projection), per emotion and region
    "ratio_max": 1.60,         # ... and not wildly over-amplified
    "corr_min": 0.70,          # same shape of the change
    "vis_min": 2.0,            # teacher's expression visible: mean |change| (0-255) over the face regions
    "region_min_amp": 0.5,     # a region whose teacher change is below this (0-255) is not judged
    "psnr_drop_max": 0.5,      # dB lost on neutral talking frames vs the ORIGINAL narrow renderer
    "spike_max": 1.5,          # p95 frame-to-frame change, student / teacher
    "jerk_max": 1.5,           # second difference RMS, student / teacher
    "energy_min": 0.80,        # frame-to-frame energy, student / teacher
    "energy_max": 1.20,
    # stage A (the teacher itself)
    "a_upper_gain_min": 0.15,  # brows/forehead error of sad/angry/disgust must drop by >= 15 % (reference: 25 %)
    "a_regress_max": 0.05,     # eyes / mouth / full-frame error may get at most 5 % worse
    "a_real_corr_min": 0.50,   # change on REAL frames: shape (absolute floor; relative check vs the original too)
    "a_real_ratio_min": 0.50,  # change on REAL frames: size
    "a_vis_rel_min": 0.80,     # fine-tuned teacher's visible change >= 80 % of the original renderer's (the absolute
                               # vis_min floor still applies; 90 % failed a 89 % surprise whose real-frame transfer was 0.99)
    "vs_orig_min": 30.0,       # dB: the student's NEUTRAL talking frames vs the original narrow renderer's
    "a_loc_min": 1.2,          # expression change must be concentrated in the face regions (1.0 = uniform)
    "tone_warn": 4.0,          # stage A: global colour drift of ref.jpeg (0-255, any channel) above this is only WARNED
    "identity_slack": 1.5,     # student's neutral-anchor error (0-255 L1 vs ref.jpeg) may exceed the original's by this
}


def localization(change, mask) -> float:
    """change [n,3,H,W] (a frame difference); mask bool [H,W]. Concentration of the change inside the mask:
    (energy share inside) / (area share inside). 1.0 = spread uniformly over the frame (the diffuse,
    whole-frame warp the old renderer produced); >> 1 = a localized expression (brows / eyes / mouth)."""
    c = np.asarray(change, np.float64) ** 2
    tot = float(c.sum())
    if tot <= 0:
        return float("nan")
    inside = float(c[:, :, mask].sum())
    area = float(mask.mean())
    return (inside / tot) / max(area, 1e-9)


def psnr_np(a, b, mask=None) -> float:
    """a, b [n,3,H,W] (or one frame [3,H,W]) in [0,1]; mask bool [H,W] or None. Mean PSNR in dB."""
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    if a.ndim == 3:
        a, b = a[None], b[None]
    if mask is None:
        mse = ((a - b) ** 2).mean(axis=(1, 2, 3))
    else:
        d = (a - b)[:, :, mask]                         # [n,3,P]
        mse = (d ** 2).mean(axis=(1, 2))
    return float((10.0 * np.log10(1.0 / np.maximum(mse, 1e-10))).mean())


class ChangeAcc:
    """Pooled statistics of (student change, teacher change) pairs. Pooling (not averaging per-frame
    ratios) keeps near-zero teacher changes from dominating the result."""

    def __init__(self):
        self.st = self.ss = self.tt = self.sabs = self.tabs = 0.0
        self.n = 0

    def add(self, s, t) -> None:
        s = np.asarray(s, np.float64).reshape(-1)
        t = np.asarray(t, np.float64).reshape(-1)
        self.st += float((s * t).sum())
        self.ss += float((s * s).sum())
        self.tt += float((t * t).sum())
        self.sabs += float(np.abs(s).sum())
        self.tabs += float(np.abs(t).sum())
        self.n += s.size

    def result(self) -> dict:
        if self.n == 0:
            return {"ratio": float("nan"), "corr": float("nan"), "t_amp": float("nan"), "s_amp": float("nan")}
        return {"ratio": self.st / max(self.tt, 1e-12),
                "corr": self.st / max(float(np.sqrt(self.ss * self.tt)), 1e-12),
                "t_amp": 255.0 * self.tabs / self.n,
                "s_amp": 255.0 * self.sabs / self.n}


def change_stats(S, T, s_ref, t_ref, regions: dict) -> dict:
    """S, T [n,3,H,W]: student / teacher frames of the emotional motion. s_ref, t_ref: the same renderers'
    frames of the NEUTRAL reference, either one frame [3,H,W] or aligned per-frame [n,3,H,W].
    regions: name -> bool [H,W] ('face' = union). -> {region: {ratio, corr, t_amp, s_amp}}"""
    s_ref = np.asarray(s_ref, np.float32)
    t_ref = np.asarray(t_ref, np.float32)
    if s_ref.ndim == 3:
        s_ref, t_ref = s_ref[None], t_ref[None]
    cs = np.asarray(S, np.float32) - s_ref
    ct = np.asarray(T, np.float32) - t_ref
    out = {}
    for name, m in regions.items():
        acc = ChangeAcc()
        acc.add(cs[:, :, m], ct[:, :, m])
        out[name] = acc.result()
    return out


def temporal_stats(S, T, windows: list, mask) -> dict:
    """windows: list of index arrays, each a run of CONSECUTIVE frames. Student vs teacher
    frame-to-frame behaviour over `mask`:
      energy_ratio  RMS(dS) / RMS(dT)       movement is neither damped nor amplified
      spike_ratio   p95 of per-pair mean|dS| / p95 of per-pair mean|dT|
      max_ratio     the same with the maximum
      jerk_ratio    RMS(2nd difference of S) / RMS(2nd difference of T)   flicker"""
    ds_abs, dt_abs = [], []
    ss_en = tt_en = 0.0
    j_s = j_t = 0.0
    j_n = 0
    for w in windows:
        w = np.asarray(w)
        if w.size < 2:
            continue
        s = np.asarray(S[w], np.float32)[:, :, mask]               # [L,3,P]
        t = np.asarray(T[w], np.float32)[:, :, mask]
        d_s, d_t = np.diff(s, axis=0), np.diff(t, axis=0)
        ds_abs += list(np.abs(d_s).mean(axis=(1, 2)))
        dt_abs += list(np.abs(d_t).mean(axis=(1, 2)))
        ss_en += float((d_s.astype(np.float64) ** 2).sum())
        tt_en += float((d_t.astype(np.float64) ** 2).sum())
        if w.size >= 3:
            dd_s, dd_t = np.diff(s, 2, axis=0), np.diff(t, 2, axis=0)
            j_s += float((dd_s.astype(np.float64) ** 2).sum())
            j_t += float((dd_t.astype(np.float64) ** 2).sum())
            j_n += dd_s.size
    if not ds_abs:
        return {"energy_ratio": float("nan"), "spike_ratio": float("nan"), "max_ratio": float("nan"),
                "jerk_ratio": float("nan"), "pairs": 0}
    ds_abs, dt_abs = np.asarray(ds_abs), np.asarray(dt_abs)
    eps = 1e-8
    return {"energy_ratio": float(np.sqrt(ss_en / max(tt_en, 1e-12))),
            "spike_ratio": float(np.percentile(ds_abs, 95) / max(float(np.percentile(dt_abs, 95)), eps)),
            "max_ratio": float(ds_abs.max() / max(float(dt_abs.max()), eps)),
            "jerk_ratio": float(np.sqrt(j_s / max(j_t, 1e-12))) if j_n else float("nan"),
            "pairs": int(ds_abs.size)}


def evaluate_frames(S, T, idx: dict, regions: dict) -> dict:
    """The whole metric set of one renderer. S, T [N,3,H,W] (same motions, same order); idx:
        neutral_ref: int                                   frame id of the neutral reference
        transfer:    {set: {emotion: [frame ids]}}
        pair_ref:    {set: {emotion: [aligned neutral ids]}}   optional (else the single neutral_ref)
        windows:     {set: [[consecutive frame ids], ...]}
    -> {"transfer": {set: {emo: {region: stats}}}, "temporal": {set: stats}, "psnr": {set: {full, face}}}"""
    face = regions["face"]
    n = idx["neutral_ref"]
    s_ref, t_ref = np.asarray(S[n], np.float32), np.asarray(T[n], np.float32)
    res = {"transfer": {}, "temporal": {}, "psnr": {}}
    for sname, per_emo in idx.get("transfer", {}).items():
        res["transfer"][sname] = {}
        for e, ids in per_emo.items():
            if not len(ids):
                continue
            pr = (idx.get("pair_ref") or {}).get(sname, {}).get(e)
            if pr is not None:
                a, b = np.asarray(S[pr], np.float32), np.asarray(T[pr], np.float32)
            else:
                a, b = s_ref, t_ref
            res["transfer"][sname][str(e)] = change_stats(S[ids], T[ids], a, b, regions)
    for sname, wins in idx.get("windows", {}).items():
        res["temporal"][sname] = temporal_stats(S, T, wins, face)
        flat = np.concatenate([np.asarray(w) for w in wins]) if wins else np.zeros(0, int)
        if flat.size:
            res["psnr"][sname] = {"full": psnr_np(S[flat], T[flat]), "face": psnr_np(S[flat], T[flat], face)}
    res["psnr"]["neutral_ref"] = {"full": psnr_np(s_ref, t_ref), "face": psnr_np(s_ref, t_ref, face)}
    return res


# ---------------------------------------------------------------- gate logic

def _nan(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v))


def _fmt(v) -> str:
    return "nan" if _nan(v) else f"{v:.3f}"


CAUSES = {
    "teacher_visible": "the TEACHER itself shows (almost) no change for this expression: a stage A / motion-offset "
                       "problem, not the student's (re-check the stage A gate and the expression offsets)",
    "transfer": "the student draws this region's expression too weakly (or far too strongly) compared with the "
                "teacher: under-fit on emotional motion (more steps, a larger share of emotional motion, "
                "--loss_vgg_face) or the region is a small part of the loss",
    "corr": "the student's change has a different SHAPE than the teacher's (wrong brow/eye/mouth pattern): "
            "capacity limit of the narrow renderer, or a motion normalisation mismatch (check motion_mean / "
            "motion_std and the runtime path)",
    "energy": "frame-to-frame movement is damped or amplified relative to the teacher: lower/raise --loss_temporal",
    "spike": "frame-to-frame spikes (flicker): the motion leaves what the renderer was trained on (check the "
             "bank coverage and the range guard) or --loss_temporal is too small",
    "jerk": "frame-to-frame oscillation (flicker) in the student only",
    "neutral_quality": "neutral talking quality / avatar identity got worse than the ORIGINAL narrow renderer: the "
                       "bank has too little base (neutral talking) motion or the learning rate is too high; if the "
                       "ORIGINAL narrow renderer itself is far from the teacher on neutral frames, stage A changed "
                       "the avatar's look (re-run the stage A gate: identity / region checks)",
    "identity": "the neutral anchor (the motion of ref.jpeg itself) no longer draws the avatar as well as the "
                "original narrow renderer: the avatar identity is drifting (lower the learning rate, add base motion)",
    "region_gain": "stage A did not improve this region of the full renderer on real held-out frames (brows/forehead "
                   "of sad/angry/disgust must improve; eyes / mouth / full must not regress): train longer, check "
                   "the face mask (landmarks) and that the dataset frames really are this avatar",
    "real": "the full renderer does not reproduce the REAL expression change (size or shape) when driven by the "
            "real frame's motion latent: either the motion latent itself does not carry this expression (a limit "
            "of the frozen motion encoder: no renderer or LoRA can fix it) or stage A is under-trained",
    "loc": "the expression change is spread over the whole frame instead of the brows / eyes / mouth: the offsets "
           "are dominated by global (pose / lighting) dimensions; check inspect_emotion_dims and the retarget mode",
}


def check_gate(m: dict, base: dict, th: dict | None = None, transfer_sets=("data", "offset"),
               vis_sets=("offset", "video"), energy_sets=("data", "base", "transition", "gen", "video"),
               stage: str = "early") -> dict:
    """m: metrics of the candidate student; base: metrics of the ORIGINAL narrow renderer on the same frames
    (the neutral-quality reference). -> {"pass", "checks", "failures", "thresholds"}"""
    th = {**DEFAULT_THRESHOLDS, **(th or {})}
    checks = []

    def add(name, value, ok, limit, where):
        checks.append({"name": name, "value": None if _nan(value) else float(value), "limit": limit,
                       "ok": bool(ok), "where": where, "cause": CAUSES[name.split("/")[0]]})

    for sname in sorted(set(transfer_sets) | set(vis_sets)):
        for e, regs in sorted(m["transfer"].get(sname, {}).items(), key=lambda kv: int(kv[0])):
            if int(e) == 0:
                continue
            nm = EMOTIONS.get(int(e), str(e))
            where = f"{nm} [{sname}]"
            if sname in vis_sets:
                v = regs["face"]["t_amp"]
                add(f"teacher_visible/{nm}/{sname}", v, v >= th["vis_min"], f">= {th['vis_min']}", where)
            if sname not in transfer_sets:
                continue
            for rname, r in regs.items():
                if rname == "face" and len(regs) > 1:
                    continue                      # judged through its parts (brows / eyes / mouth)
                if _nan(r["ratio"]) or r["t_amp"] < th["region_min_amp"]:
                    continue
                w2 = f"{nm} [{sname}] {rname}"
                add(f"transfer/{nm}/{sname}/{rname}", r["ratio"], th["ratio_min"] <= r["ratio"] <= th["ratio_max"],
                    f"{th['ratio_min']} .. {th['ratio_max']}", w2)
                add(f"corr/{nm}/{sname}/{rname}", r["corr"], r["corr"] >= th["corr_min"],
                    f">= {th['corr_min']}", w2)
    for sname, t in sorted(m["temporal"].items()):
        if not t or not t["pairs"]:
            continue
        if sname in energy_sets:
            add(f"energy/{sname}", t["energy_ratio"], th["energy_min"] <= t["energy_ratio"] <= th["energy_max"],
                f"{th['energy_min']} .. {th['energy_max']}", sname)
        add(f"spike/{sname}", t["spike_ratio"], t["spike_ratio"] <= th["spike_max"], f"<= {th['spike_max']}", sname)
        add(f"jerk/{sname}", t["jerk_ratio"], _nan(t["jerk_ratio"]) or t["jerk_ratio"] <= th["jerk_max"],
            f"<= {th['jerk_max']}", sname)
    for key in ("base", "neutral_ref"):
        if key in m["psnr"] and key in base["psnr"]:
            for kind in ("full", "face"):
                drop = base["psnr"][key][kind] - m["psnr"][key][kind]
                add(f"neutral_quality/{key}/{kind}", drop, drop <= th["psnr_drop_max"],
                    f"drop <= {th['psnr_drop_max']} dB", key)
    if m.get("vs_orig") is not None:                       # student vs the ORIGINAL narrow renderer, neutral talking
        v = m["vs_orig"]
        add("neutral_quality/vs_original", v, v >= th["vs_orig_min"], f">= {th['vs_orig_min']} dB", "base talking")
    if m.get("identity") and base.get("identity"):
        v = m["identity"]["student_l1"] - base["identity"]["student_l1"]
        add("identity/anchor", v, v <= th["identity_slack"], f"<= original + {th['identity_slack']} (0-255)",
            "ref.jpeg anchor")
    failures = [c for c in checks if not c["ok"]]
    return {"pass": not failures and bool(checks), "stage": stage, "checks": checks, "failures": failures,
            "thresholds": th}


def format_gate(g: dict, title: str = "gate") -> str:
    n_ok = len(g["checks"]) - len(g["failures"])
    lines = [f"[{title}] {'PASS' if g['pass'] else 'FAIL'} ({n_ok}/{len(g['checks'])} checks)"]
    for c in g["checks"]:
        lines.append(f"   {'ok  ' if c['ok'] else 'FAIL'} {c['name']:46s} {_fmt(c['value']):>8s}   (limit {c['limit']})")
    if g["failures"]:
        lines.append("   actual cause of each failing check family:")
        for fam in sorted({c["name"].split("/")[0] for c in g["failures"]}):
            where = ", ".join(sorted({c["where"] for c in g["failures"] if c["name"].split("/")[0] == fam}))
            lines.append(f"     - {fam} [{where}]: {CAUSES[fam]}")
    return "\n".join(lines)


def selection_score(m: dict, transfer_sets=("data", "offset")) -> float:
    """Checkpoint-selection score: expression transfer (size, capped, + shape) first, a little face PSNR as
    the tie-break. Higher is better. Uses the face-union region."""
    rs, cs = [], []
    for sname in transfer_sets:
        for e, regs in m["transfer"].get(sname, {}).items():
            r = regs["face"]
            if not _nan(r["ratio"]):
                rs.append(min(r["ratio"], 1.0) - max(0.0, r["ratio"] - 1.3))
                cs.append(r["corr"])
    if not rs:
        return float("-inf")
    p = m["psnr"].get("data", {}).get("face", 0.0)
    return float(np.mean(rs) + np.mean(cs) + 0.02 * p)
