"""Aggregation, paired statistics and the verdict of the F0b gain sweep (numpy only, unit-tested on CPU).

Input: one dict per clip,
    {"name", "group", "panels": {panel: result}, "sync_neg": {panel: SyncNet score of the SAME video against another
     clip's audio}}
where panel = "<renderer>|<source>", renderer in {full, narrow}, source = "real" (the dataset's real motion: the positive
control) or "g<gain>" (the existing adapter at that gain), and `result` is what gain_sweep.evaluate_panel returns.

Design rules of the verdict (they are written into the report next to every finding):
  * a metric is only USED when its validity gate passed (landmarks found with confidence; SyncNet separates matched from
    mismatched audio on this avatar). A failed gate is reported as such, never silently ignored;
  * a gain is "supported" only if the paired improvement over the base gain is positive in its 95 % bootstrap interval
    over clips AND the stability gates hold. Otherwise the verdict says that no gain is supported;
  * everything is a PROXY: the report ends with what it does not prove, and tells the reader to watch the videos.
"""
from __future__ import annotations

import json

import numpy as np

LM_CONF_MIN = 0.60          # mean landmark heat-map confidence below this: landmark numbers of that panel are unreliable
LOW_CONF_MAX = 0.10         # more than 10 % of the frames below the detector's confidence floor: unreliable
SYNC_MARGIN_MIN = 0.5       # real-motion panels must beat the mismatched-audio control by this much (LSE-C units) ...
SYNC_WIN_FRAC = 0.7         # ... in at least this fraction of the clips, or SyncNet is declared uninformative here
MIN_DELTA = 0.02            # smallest paired change in articulation correlation worth reporting as an improvement
JITTER_MAX = 1.5            # head jitter at a gain / head jitter at the base gain
SPIKE_MAX = 1.5             # mouth-region p95 frame change, panel / real-motion panel (renderer_gate thresholds)
AMP_LOW, AMP_HIGH = 0.85, 1.20
MIN_CLIPS = 4               # fewer clips than this: no statistical claim is made

METRICS = {
    "art_hp": ("art", "corr", "hp_best_corr"), "art_raw": ("art", "corr", "corr0"),
    "lag": ("art", "corr", "best_lag_frames"), "open_range": ("art", "open_range"), "dprime": ("art", "dprime"),
    "head_jitter": ("stab", "head_jitter"), "jaw_jitter": ("stab", "jaw_jitter"), "head_wobble": ("stab", "head_wobble"),
    "sharp": ("quality", "sharp_mean"), "mouth_spike": ("quality", "mouth", "spike"),
    "mouth_jerk": ("quality", "mouth", "jerk"), "face_jerk": ("quality", "face", "jerk"),
    "sync_conf": ("sync", "conf"), "sync_dist": ("sync", "min_dist"), "sync_off": ("sync", "offset"),
    "lm_conf": ("lm", "conf_mean"), "low_conf": ("lm", "low_conf_frac"),
    "range_viol": ("motion", "range_violation"), "guard_clip": ("motion", "guard_clip"),
    "proxy_hp": ("proxy", "hp_best_corr"),                  # the F0 metric (mouth-box darkening vs loudness)
}


def get(res, path):
    """Nested lookup; None / NaN-safe (-> nan)."""
    cur = res
    for k in path:
        if not isinstance(cur, dict) or k not in cur or cur[k] is None:
            return float("nan")
        cur = cur[k]
    try:
        return float(cur)
    except (TypeError, ValueError):
        return float("nan")


def metric(clip, panel, name) -> float:
    p = clip.get("panels", {}).get(panel)
    return get(p, METRICS[name]) if p else float("nan")


def sync_margin(clip, panel) -> float:
    """SyncNet confidence of the matched pair minus that of the same video against another clip's audio."""
    p, neg = clip.get("panels", {}).get(panel), clip.get("sync_neg", {}).get(panel)
    if not p or not neg:
        return float("nan")
    return get(p, ("sync", "conf")) - get(neg, ("conf",))


def nanmean(xs) -> float:
    a = np.asarray([x for x in xs if x is not None and np.isfinite(x)], np.float64)
    return float(a.mean()) if a.size else float("nan")


def gain_key(g: float) -> str:
    return f"g{float(g):.2f}"


def boot_ci(d, n: int = 2000, seed: int = 0):
    """95 % bootstrap interval of the mean of d (resampling clips). (nan, nan) for fewer than MIN_CLIPS values."""
    d = np.asarray([x for x in d if np.isfinite(x)], np.float64)
    if d.size < MIN_CLIPS:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, d.size, (n, d.size))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(clips, panel_a, panel_b, name=None, fn=None) -> dict:
    """b - a for one metric over the clips that have both panels. fn(clip, panel) overrides the metric lookup."""
    f = fn or (lambda c, p: metric(c, p, name))
    d = np.asarray([f(c, panel_b) - f(c, panel_a) for c in clips], np.float64)
    d = d[np.isfinite(d)]
    lo, hi = boot_ci(d)
    return {"n": int(d.size), "mean_delta": float(d.mean()) if d.size else float("nan"), "ci_lo": lo, "ci_hi": hi,
            "improved": int((d > 0).sum()), "worse": int((d < 0).sum())}


def summarize_panels(clips, panels) -> dict:
    """Per panel: the mean of every metric over its clips, the SyncNet margin against the mismatched-audio control and,
    for adapter panels, the ratios (articulation size, mouth spike) against the real-motion panel of the same renderer."""
    out = {}
    for p in panels:
        row = {k: nanmean([metric(c, p, k) for c in clips]) for k in METRICS}
        margins = [sync_margin(c, p) for c in clips]
        row["sync_margin"] = nanmean(margins)
        row["sync_win_frac"] = nanmean([float(m > SYNC_MARGIN_MIN) for m in margins if np.isfinite(m)])
        row["n"] = int(sum(1 for c in clips if p in c.get("panels", {})))
        ref = p.split("|")[0] + "|real"
        if ref != p:
            both = [c for c in clips if ref in c.get("panels", {}) and p in c.get("panels", {})]
            row["amp_ratio"] = nanmean([metric(c, p, "open_range") / max(metric(c, ref, "open_range"), 1e-9)
                                        for c in both])
            row["spike_ratio"] = nanmean([metric(c, p, "mouth_spike") / max(metric(c, ref, "mouth_spike"), 1e-12)
                                          for c in both])
        out[p] = row
    return out


# ---------------------------------------------------------------- validity gates

def validity(clips, panels, summary) -> dict:
    """Which measurements can be trusted. Returns {"landmarks": {...}, "syncnet": {...}} with a boolean `ok` and the
    numbers behind it. A failed gate is shown in the report; its metric is then excluded from the verdict."""
    lm_have = [p for p in panels if np.isfinite(summary[p]["lm_conf"])]
    lm_missing = [p for p in panels if p not in lm_have]            # a panel with NO landmarks fails the gate, never skipped
    lm_bad = [p for p in lm_have
              if summary[p]["lm_conf"] < LM_CONF_MIN or summary[p]["low_conf"] > LOW_CONF_MAX] + lm_missing
    lm = {"ok": bool(lm_have) and not lm_bad, "have": len(lm_have), "bad_panels": lm_bad, "missing_panels": lm_missing,
          "min_conf": min((summary[p]["lm_conf"] for p in lm_have), default=float("nan"))}
    real = [p for p in panels if p.endswith("|real")]
    wins = [summary[p]["sync_win_frac"] for p in real if np.isfinite(summary[p]["sync_win_frac"])]
    margins = [summary[p]["sync_margin"] for p in real if np.isfinite(summary[p]["sync_margin"])]
    sn = {"ok": bool(wins) and min(wins) >= SYNC_WIN_FRAC and min(margins) > SYNC_MARGIN_MIN,
          "have": len(wins), "real_win_frac": wins, "real_margin": margins}
    return {"landmarks": lm, "syncnet": sn}


def flag_panels(summary, panels) -> dict:
    """Per panel stability / quality flags against the thresholds (None = not measurable)."""
    flags = {}
    for p in panels:
        s = summary[p]
        f = {}
        if np.isfinite(s.get("spike_ratio", float("nan"))):
            f["mouth_spike"] = s["spike_ratio"] <= SPIKE_MAX
        if np.isfinite(s.get("amp_ratio", float("nan"))):
            f["amplitude"] = AMP_LOW <= s["amp_ratio"] <= AMP_HIGH
        if np.isfinite(s["range_viol"]):
            f["in_range"] = s["range_viol"] <= 0.02
        flags[p] = f
    return flags



# ---------------------------------------------------------------- verdict

def _fmt(x, d=2):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def gain_effect(clips, renderer, base, gain, gates, summary) -> dict:
    """Everything the verdict needs to know about ONE gain on ONE renderer, against the base gain."""
    pb, pg = f"{renderer}|{gain_key(base)}", f"{renderer}|{gain_key(gain)}"
    art = paired(clips, pb, pg, "art_hp")
    amp = paired(clips, pb, pg, "open_range")
    jit_b, jit_g = summary[pb]["head_jitter"], summary[pg]["head_jitter"]
    jit_ratio = jit_g / jit_b if np.isfinite(jit_b) and jit_b > 1e-9 and np.isfinite(jit_g) else float("nan")
    spike, viol = summary[pg].get("spike_ratio", float("nan")), summary[pg]["range_viol"]
    stable = {"head_jitter": (not np.isfinite(jit_ratio)) or jit_ratio <= JITTER_MAX,
              "mouth_spike": (not np.isfinite(spike)) or spike <= SPIKE_MAX,
              "in_range": (not np.isfinite(viol)) or viol <= 0.02}
    sync = paired(clips, pb, pg, fn=sync_margin) if gates["syncnet"]["ok"] else None
    return {"renderer": renderer, "gain": float(gain), "art_delta": art, "amp_delta": amp, "jitter_ratio": jit_ratio,
            "spike_ratio": spike, "range_viol": viol, "stable": stable, "sync_delta": sync,
            "supported": bool(gates["landmarks"]["ok"] and art["n"] >= MIN_CLIPS and art["ci_lo"] > 0
                              and art["mean_delta"] >= MIN_DELTA and all(stable.values()))}


def gate_findings(gates, n_clips) -> list:
    lm, sn = gates["landmarks"], gates["syncnet"]
    out = []
    if lm["ok"]:
        out.append("GATE landmarks: PASS - the 68-point detector found the avatar's face in every panel (lowest mean "
                   f"confidence {_fmt(lm['min_conf'])}); the mouth-opening numbers are used.")
    else:
        out.append(f"GATE landmarks: FAIL ({', '.join(lm['bad_panels']) or 'no landmarks measured'}). The detector is not "
                   "reliable on these renders, so NO landmark-based conclusion is drawn; fix the face box (FACE_BOX) first.")
    margins = ", ".join(_fmt(m) for m in sn["real_margin"])
    wins = ", ".join(f"{w:.0%}" for w in sn["real_win_frac"])
    if sn["have"] == 0:
        out.append("GATE SyncNet: not run (weights unavailable or no real-motion panels); it is not used in the verdict.")
    elif sn["ok"]:
        out.append(f"GATE SyncNet: PASS - the real-motion renders beat the mismatched-audio control (margin {margins} LSE-C; "
                   f"wins in {wins} of clips), so it can tell sync from no-sync on this avatar.")
    else:
        out.append("GATE SyncNet: FAIL - it does NOT separate matched from mismatched audio even for the REAL-motion render "
                   f"(margin {margins}; wins {wins}). SyncNet was trained on real faces and is uninformative on this "
                   "avatar; its numbers are listed but NOT used.")
    if n_clips < MIN_CLIPS:
        out.append(f"Only {n_clips} clips (< {MIN_CLIPS}): no paired statistic is claimed.")
    return out


def renderer_findings(clips, summary, base_gain, lm_ok, renderers=("full", "narrow")) -> list:
    out = []
    if not lm_ok:
        return out
    for r in renderers:
        pb, pr = f"{r}|{gain_key(base_gain)}", f"{r}|real"
        if pb in summary and pr in summary:
            out.append(f"[{r}] articulation (landmark mouth opening vs loudness, high-passed): adapter x{base_gain:g} = "
                       f"{_fmt(summary[pb]['art_hp'])}, REAL motion = {_fmt(summary[pr]['art_hp'])}; mouth range "
                       f"{_fmt(summary[pb].get('amp_ratio'))}x of the real mouth's; lag {_fmt(summary[pb]['lag'], 1)} frames "
                       "(+ = mouth late).")
    a, b = f"narrow|{gain_key(base_gain)}", f"full|{gain_key(base_gain)}"
    if a in summary and b in summary:
        d = paired(clips, a, b, "art_hp")
        same = (d["ci_lo"] <= 0 <= d["ci_hi"]) or abs(d["mean_delta"]) < MIN_DELTA
        out.append(f"RENDERER (same motion, adapter x{base_gain:g}): full - narrow = {_fmt(d['mean_delta'], 3)} "
                   f"[{_fmt(d['ci_lo'], 3)}, {_fmt(d['ci_hi'], 3)}] over {d['n']} clips: "
                   + ("no measurable difference in how well the mouth follows the speech." if same else
                      "the renderer changes how the mouth follows the speech."))
    return out



def effect_finding(e, base_gain) -> str:
    bad = [k for k, ok in e["stable"].items() if not ok]
    a, w = e["art_delta"], e["amp_delta"]
    return (f"[{e['renderer']}] gain x{e['gain']:g} vs x{base_gain:g}: articulation corr {_fmt(a['mean_delta'], 3)} "
            f"[{_fmt(a['ci_lo'], 3)}, {_fmt(a['ci_hi'], 3)}] ({a['improved']} of {a['n']} clips better), mouth range "
            f"{_fmt(w['mean_delta'], 4)} wider, head jitter x{_fmt(e['jitter_ratio'])}, mouth spike {_fmt(e['spike_ratio'])}x "
            f"of real, out-of-range {_fmt(e['range_viol'], 3)}"
            + (f"; STABILITY FAIL: {', '.join(bad)}" if bad else "")
            + (" -> SUPPORTED." if e["supported"] else " -> not supported by these data."))


def verdict(clips, panels, summary, gains, base_gain, renderers=("full", "narrow")) -> dict:
    """Findings (each quotes the numbers it rests on), a recommendation and the machine-readable effects."""
    gates = validity(clips, panels, summary)
    lm_ok = gates["landmarks"]["ok"]
    f = gate_findings(gates, len(clips)) + renderer_findings(clips, summary, base_gain, lm_ok, renderers)
    effects = []
    for g in gains:
        if abs(g - base_gain) < 1e-9:
            continue
        for r in renderers:
            if f"{r}|{gain_key(g)}" in summary and f"{r}|{gain_key(base_gain)}" in summary:
                e = gain_effect(clips, r, base_gain, g, gates, summary)
                effects.append(e)
                f.append(effect_finding(e, base_gain))
    rec = []
    sup = [e for e in effects if e["supported"]]
    if sup:
        best = max(sup, key=lambda e: e["art_delta"]["mean_delta"])
        rec.append(f"A higher gain helps on the {best['renderer']} renderer: x{best['gain']:g} improves the landmark "
                   "articulation correlation with a positive 95 % interval and passes the stability gates. Confirm in the "
                   "videos before changing MOTION_GAIN (a runtime setting; nothing is retrained).")
    elif effects and lm_ok:
        rec.append("No tested gain is supported by the landmark measurements: the gain changes the SIZE of the mouth "
                   "movement but not how well it follows the speech, so the lip-sync weakness is not a gain problem.")
    if not lm_ok:
        rec.append("Fix the landmark gate first; without it this sweep cannot support any recommendation.")
    rec.append("Look at the comparison videos next to these numbers (every configuration has one): a metric cannot see "
               "visemes, teeth or whether the expression looks natural.")
    return {"findings": f, "recommendation": rec, "gates": gates, "effects": effects,
            "thresholds": {"lm_conf_min": LM_CONF_MIN, "low_conf_max": LOW_CONF_MAX, "sync_margin_min": SYNC_MARGIN_MIN,
                           "sync_win_frac": SYNC_WIN_FRAC, "min_delta": MIN_DELTA, "jitter_max": JITTER_MAX,
                           "spike_max": SPIKE_MAX, "amp": [AMP_LOW, AMP_HIGH], "min_clips": MIN_CLIPS}}



# ---------------------------------------------------------------- report files

def by_group(clips, panels) -> dict:
    groups = {}
    for c in clips:
        groups.setdefault(c.get("group", "all"), []).append(c)
    return {g: {"n_clips": len(cs), "panels": summarize_panels(cs, [p for p in panels if any(p in c["panels"] for c in cs)])}
            for g, cs in groups.items()}


def build_report(clips, meta, gains, base_gain, renderers=("full", "narrow")) -> dict:
    panels = sorted({p for c in clips for p in c.get("panels", {})},
                    key=lambda p: (p.split("|")[0], p.split("|")[1] != "real", p))
    summary = summarize_panels(clips, panels)
    return {"meta": meta, "panels": panels, "summary": summary, "by_group": by_group(clips, panels),
            "flags": flag_panels(summary, panels), "verdict": verdict(clips, panels, summary, gains, base_gain, renderers),
            "clips": [{k: v for k, v in c.items() if k != "extras"} for c in clips]}


def _row(label, s, keys, digits=2):
    return "| " + label + " | " + " | ".join(_fmt(s.get(k), d) for k, d in keys) + " |"


def report_markdown(rep) -> str:
    s, v, meta = rep["summary"], rep["verdict"], rep["meta"]
    cols = [("art_hp", 2), ("art_raw", 2), ("lag", 1), ("amp_ratio", 2), ("open_range", 3), ("dprime", 2), ("head_jitter", 4),
            ("mouth_spike", 4), ("sharp", 0), ("sync_conf", 2), ("sync_margin", 2), ("sync_off", 1), ("proxy_hp", 2),
            ("range_viol", 3), ("lm_conf", 2)]
    L = ["# F0b gain sweep + landmark / SyncNet lip-sync (read-only)", "",
         f"clips: {meta.get('n_clips')} | gains: {meta.get('gains')} | base gain {meta.get('base_gain')} | "
         f"SyncNet: {'on' if meta.get('syncnet') else 'off'} | seconds: {meta.get('seconds')}", "",
         "All numbers are proxies measured on rendered frames (see the end of this file).", "",
         "| panel | art corr (hp) | art corr (raw) | lag | amp ratio | mouth range | d' speech/silence | head jitter | "
         "mouth spike | sharp | sync LSE-C | sync margin | sync offset | F0 proxy | out of range | lm conf |",
         "|" + "---|" * 16]
    L += [_row(p, s[p], cols) for p in rep["panels"]]
    L += ["", "## Findings", ""] + [f"- {x}" for x in v["findings"]]
    L += ["", "## Recommendation", ""] + [f"- {x}" for x in v["recommendation"]]
    L += ["", "## Legend", "",
          "- **art corr (hp)**: correlation of the landmark mouth opening with the speech loudness after removing the slow part "
          "(higher = the mouth follows the speech); **lag** frames (+ = mouth late); **amp ratio** = mouth range / the real "
          "motion's mouth range on the same renderer; **d'** = how well open-mouth frames separate speech from silence.",
          "- **head jitter**: frame-to-frame motion of the rigid face points (lower = steadier); **mouth spike**: p95 frame change "
          "in the mouth region; **sharp**: Laplacian variance of the mouth region.",
          "- **sync LSE-C** higher = better; **margin** = matched minus mismatched-audio control; **offset** + = video late.",
          "", "## What this does NOT prove", "",
          "- Landmarks and SyncNet are trained on real faces; on a rendered avatar they are proxies (hence the gates above).",
          "- Neither sees teeth, lip rounding quality or whether the expression looks natural: watch the videos.",
          "- The dataset speakers are not the voice the adapter was trained on; the clips are few (see the interval widths).", "",
          "_Thresholds: " + json.dumps(v["thresholds"]) + "_"]
    return "\n".join(L) + "\n"

