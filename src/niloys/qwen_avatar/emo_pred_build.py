"""Emotion predictor dataset: filter, deduplicate, balance, split, validate and report
(stdlib only; matplotlib optional for the charts).

Input : <out>/gen/r*/chunk_*.jsonl   (qwen_avatar.emo_pred_data work)
Output: <out>/dataset/{train,val,test,test_unseen}.jsonl, dataset/meta.json,
        <out>/reports/{report.json, report.md, *.png}, <out>/deficits.json (what a next round needs)

Keep rule (all of): generation parsed + format-valid; the blind judge's top class equals the
target under BOTH option orders; the averaged judge probability of the target >= --min_p; the
judge put >= --min_mass of its next-token probability on the option letters.
Then: exact and near-duplicate removal (also replies that appear with different labels), a cap
per class on the most frequent openers (no 'I'm so sorry' shortcut), per-class balance with
the example types (standard / confusable / mismatch / context / request) kept mixed, a split
by id hash (val / test) and the held-out domains as test_unseen.

    python -m qwen_avatar.emo_pred_build --out DIR --target 5000 --unseen_target 250
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_avatar.emotion_text import LABEL_INDEX, LABELS, speech_clauses, stable_hash   # noqa: E402

SPLITS = ("train", "val", "test", "test_unseen")
STOP = set("the a an and or but to of in on at for with is are was were be been it its it's this that you your i i'm "
           "i've i'll we they he she my me so just really very what how can do does did not no yes oh well there "
           "here have has had will would could should about if as from by up out all one get got like".split())


def norm_key(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower())).strip()


def opener(s: str, n: int = 3) -> str:
    return " ".join(norm_key(s).split()[:n])


def judge_top(probs) -> int:
    return max(range(len(probs)), key=lambda i: probs[i])


def load_generated(out: Path) -> list[dict]:
    recs = []
    for p in sorted((out / "gen").glob("r*/chunk_*.jsonl")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        recs.append(json.loads(line))
                    except ValueError:
                        pass
    return recs


def keep_reason(r: dict, min_p: float, min_mass: float) -> str | None:
    if r.get("status") != "ok":
        return r.get("status") or "invalid"
    j = r.get("judge")
    if not j:
        return "no_judge"
    t = LABEL_INDEX[r["emotion"]]
    if any(judge_top(o) != t for o in j["orders"]):
        return "judge_disagrees"
    if j["probs"][t] < min_p:
        return "judge_unsure"
    if min(j.get("mass") or [1.0]) < min_mass:
        return "judge_off_format"
    return None


def final_record(r: dict, split: str) -> dict:
    hist = r.get("history") or []
    return {"id": r["id"], "emotion": r["emotion"], "label": LABEL_INDEX[r["emotion"]], "split": split,
            "user": r["user"], "prev": hist[-1]["assistant"] if hist else "", "history": hist,
            "response": r["response"], "clauses": speech_clauses(r["response"]),
            "judge_probs": r["judge"]["probs"], "mode": r["mode"], "domain": r["domain"],
            "situation": r.get("situation", ""), "source": "generated", "gen_model": r.get("gen_model")}


def validate_records(rows: list[dict]) -> list[str]:
    errs = []
    for r in rows:
        rid = r.get("id", "?")
        if r.get("emotion") not in LABEL_INDEX or r.get("label") != LABEL_INDEX.get(r.get("emotion")):
            errs.append(f"{rid}: bad label")
        for k in ("user", "response"):
            if not isinstance(r.get(k), str) or not r[k].strip():
                errs.append(f"{rid}: empty {k}")
        if not isinstance(r.get("clauses"), list) or not r["clauses"] or \
                norm_key(" ".join(r["clauses"])) != norm_key(r["response"]):
            errs.append(f"{rid}: clauses do not rebuild the response")
        p = r.get("judge_probs")
        if not (isinstance(p, list) and len(p) == len(LABELS) and abs(sum(p) - 1.0) < 0.02):
            errs.append(f"{rid}: judge_probs malformed")
        if r.get("split") not in SPLITS:
            errs.append(f"{rid}: bad split")
    return errs


def select_balanced(cands: list[dict], target: int, seed: int) -> list[dict]:
    """Up to `target` items keeping the mode mix (round robin over modes, random within a mode)."""
    rnd = random.Random(seed)
    by_mode = defaultdict(list)
    for r in cands:
        by_mode[r["mode"]].append(r)
    for v in by_mode.values():
        rnd.shuffle(v)
    total = len(cands)
    if total <= target:
        return list(cands)
    quota = {m: math.ceil(target * len(v) / total) for m, v in by_mode.items()}
    out = []
    for m, v in by_mode.items():
        out += v[:quota[m]]
    rnd.shuffle(out)
    return out[:target]


def lexical_shortcuts(rows: list[dict], top: int = 12) -> dict:
    """Per class, the words with the highest log-odds vs the other classes (Dirichlet-smoothed):
    a check that the classes are not separable by a few stock words."""
    cnt = {e: Counter() for e in LABELS}
    for r in rows:
        cnt[r["emotion"]].update(w for w in set(norm_key(r["response"]).split()) if w not in STOP and len(w) > 2)
    tot = Counter()
    for c in cnt.values():
        tot.update(c)
    n_all = sum(tot.values()) or 1
    size = Counter(r["emotion"] for r in rows)
    out = {}
    for e, c in cnt.items():
        n_e = sum(c.values()) or 1
        n_o = n_all - n_e or 1
        scores = []
        for w, k in c.items():
            if k < 15:
                continue
            o = tot[w] - k
            lo = math.log((k + 0.5) / (n_e - k + 0.5)) - math.log((o + 0.5) / (n_o - o + 0.5))
            scores.append((lo, w, k, round(k / max(1, size[e]), 3)))
        scores.sort(reverse=True)
        out[e] = [{"word": w, "log_odds": round(lo, 2), "count": k, "share_of_class": s} for lo, w, k, s in scores[:top]]
    return out


def build(a) -> dict:
    out = Path(a.out)
    recs = load_generated(out)
    funnel = {e: Counter() for e in LABELS}
    judge_conf = {e: Counter() for e in LABELS}
    kept = []
    for r in recs:
        if r.get("emotion") not in LABEL_INDEX:
            continue
        f = funnel[r["emotion"]]
        f["generated"] += 1
        if r.get("judge"):
            judge_conf[r["emotion"]][LABELS[judge_top(r["judge"]["probs"])]] += 1
        why = keep_reason(r, a.min_p, a.min_mass)
        if why:
            f[f"drop_{why}"] += 1
            continue
        f["accepted"] += 1
        kept.append(r)

    # ---- duplicates: exact reply, near-duplicate (first 10 words + user), replies with conflicting labels
    labels_of = defaultdict(set)
    for r in kept:
        labels_of[norm_key(r["response"])].add(r["emotion"])
    seen, seen_near, dedup = set(), set(), []
    for r in sorted(kept, key=lambda r: r["id"]):
        k = norm_key(r["response"])
        near = (" ".join(k.split()[:10]), opener(r["user"], 6))
        if len(labels_of[k]) > 1:
            funnel[r["emotion"]]["drop_conflicting_labels"] += 1
            continue
        if k in seen or near in seen_near:
            funnel[r["emotion"]]["drop_duplicate"] += 1
            continue
        seen.add(k)
        seen_near.add(near)
        dedup.append(r)

    # ---- opener cap (per class, in-domain + unseen separately)
    cap = max(20, int(a.opener_cap * a.target))
    oc, capped = Counter(), []
    for r in sorted(dedup, key=lambda r: stable_hash(r["id"])):
        key = (r["emotion"], r["unseen"], opener(r["response"]))
        if oc[key] >= cap:
            funnel[r["emotion"]]["drop_opener_cap"] += 1
            continue
        oc[key] += 1
        capped.append(r)

    # ---- balance + split
    rows = []
    sel_counts = {}
    for e in LABELS:
        ind = [r for r in capped if r["emotion"] == e and not r["unseen"]]
        uns = [r for r in capped if r["emotion"] == e and r["unseen"]]
        si = select_balanced(ind, a.target, a.seed + LABEL_INDEX[e])
        su = select_balanced(uns, a.unseen_target, a.seed + 100 + LABEL_INDEX[e])
        sel_counts[e] = {"in_domain": len(si), "unseen": len(su), "available_in_domain": len(ind),
                         "available_unseen": len(uns)}
        for r in si:
            h = stable_hash("split/" + r["id"]) % 1000
            split = "val" if h < a.val_pct * 10 else "test" if h < (a.val_pct + a.test_pct) * 10 else "train"
            rows.append(final_record(r, split))
        rows += [final_record(r, "test_unseen") for r in su]
        funnel[e]["selected"] = len(si) + len(su)

    errs = validate_records(rows)
    ds = out / "dataset"
    ds.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        part = sorted((r for r in rows if r["split"] == s), key=lambda r: stable_hash(r["id"]))
        tmp = ds / f"{s}.jsonl.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            for r in part:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, ds / f"{s}.jsonl")

    # ---- deficits for a top-up round
    needs, unseen_needs, rates = {}, {}, {}
    for e in LABELS:
        gen = funnel[e]["generated"] or 1
        usable = sel_counts[e]["available_in_domain"] + sel_counts[e]["available_unseen"]
        rate = max(usable / gen, 0.12)
        rates[e] = round(usable / gen, 3)
        d_in = a.target - sel_counts[e]["in_domain"]
        d_un = a.unseen_target - sel_counts[e]["unseen"]
        if d_in > 0:
            needs[e] = int(math.ceil(d_in / rate * 1.2)) + 16
        if d_un > 0:
            unseen_needs[e] = int(math.ceil(d_un / rate * 1.2)) + 8
    complete = not needs and not unseen_needs
    deficits = {"complete": complete, "needs": needs, "unseen_needs": unseen_needs, "usable_rate": rates}
    (out / "deficits.json").write_text(json.dumps(deficits, indent=1))

    # ---- report
    counts = {s: Counter(r["emotion"] for r in rows if r["split"] == s) for s in SPLITS}
    train_rows = [r for r in rows if r["split"] == "train"]
    rep = {
        "total": len(rows), "generated_records": len(recs),
        "counts": {s: {e: counts[s].get(e, 0) for e in LABELS} for s in SPLITS},
        "selection": sel_counts, "funnel": {e: dict(funnel[e]) for e in LABELS},
        "judge_vs_target": {e: dict(judge_conf[e]) for e in LABELS},
        "modes": {e: dict(Counter(r["mode"] for r in rows if r["emotion"] == e)) for e in LABELS},
        "domains": len(set(r["domain"] for r in rows)),
        "history_turns": dict(Counter(len(r["history"]) for r in rows)),
        "mean_words": {e: round(sum(len(r["response"].split()) for r in rows if r["emotion"] == e) /
                                max(1, sum(1 for r in rows if r["emotion"] == e)), 1) for e in LABELS},
        "mean_clauses": round(sum(len(r["clauses"]) for r in rows) / max(1, len(rows)), 2),
        "top_openers": {e: Counter(opener(r["response"]) for r in rows if r["emotion"] == e).most_common(8)
                        for e in LABELS},
        "lexical_shortcuts": lexical_shortcuts(train_rows),
        "validation_errors": errs[:50], "n_validation_errors": len(errs),
        "deficits": deficits, "params": vars(a),
    }
    rdir = out / "reports"
    rdir.mkdir(exist_ok=True)
    (rdir / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    (rdir / "report.md").write_text(report_md(rep))
    meta = {"labels": list(LABELS), "splits": {s: sum(counts[s].values()) for s in SPLITS}, "counts": rep["counts"],
            "target": a.target, "unseen_target": a.unseen_target, "min_p": a.min_p, "complete": complete,
            "format": "one JSON object per line: id, emotion, label, split, user, prev, history, response, clauses, "
                      "judge_probs, mode, domain, situation, source, gen_model"}
    (ds / "meta.json").write_text(json.dumps(meta, indent=1))
    try:
        charts(rep, rdir)
    except Exception as e:                                  # noqa: BLE001 - charts are optional
        print(f"(charts skipped: {e!r})", flush=True)
    return rep


def report_md(rep: dict) -> str:
    L = ["# Emotion predictor dataset report", "",
         "| split | " + " | ".join(LABELS) + " | total |", "|---|" + "---|" * (len(LABELS) + 1)]
    for s, c in rep["counts"].items():
        L.append(f"| {s} | " + " | ".join(str(c[e]) for e in LABELS) + f" | {sum(c.values())} |")
    L += ["", "## Funnel per emotion (generated -> accepted -> selected)", ""]
    for e, f in rep["funnel"].items():
        L.append(f"- **{e}**: " + ", ".join(f"{k} {v}" for k, v in sorted(f.items())))
    L += ["", "## Blind judge vs target (rows = target)", "",
          "| target | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    for e, c in rep["judge_vs_target"].items():
        L.append(f"| {e} | " + " | ".join(str(c.get(x, 0)) for x in LABELS) + " |")
    L += ["", "## Most frequent openers", ""]
    for e, ops in rep["top_openers"].items():
        L.append(f"- **{e}**: " + "; ".join(f"'{o}' {n}" for o, n in ops))
    L += ["", "## Words most specific to each class (train, log-odds)", ""]
    for e, ws in rep["lexical_shortcuts"].items():
        L.append(f"- **{e}**: " + ", ".join(f"{w['word']} ({w['share_of_class']:.0%})" for w in ws[:10]))
    L += ["", f"Validation errors: {rep['n_validation_errors']}", f"Deficits: {json.dumps(rep['deficits'])}"]
    return "\n".join(L) + "\n"


def charts(rep: dict, rdir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    x = range(len(LABELS))
    bottom = [0] * len(LABELS)
    for s in SPLITS:
        v = [rep["counts"][s][e] for e in LABELS]
        ax[0].bar(x, v, bottom=bottom, label=s)
        bottom = [b + c for b, c in zip(bottom, v)]
    ax[0].set_xticks(list(x), LABELS)
    ax[0].set_title("examples per emotion and split")
    ax[0].legend()
    m = [[rep["judge_vs_target"][t].get(j, 0) for j in LABELS] for t in LABELS]
    ax[1].imshow([[v / max(1, sum(row)) for v in row] for row in m], cmap="Blues", vmin=0, vmax=1)
    for i, row in enumerate(m):
        for j, v in enumerate(row):
            ax[1].text(j, i, str(v), ha="center", va="center", fontsize=8)
    ax[1].set_xticks(list(x), LABELS, rotation=30)
    ax[1].set_yticks(list(x), LABELS)
    ax[1].set_xlabel("blind judge")
    ax[1].set_ylabel("generation target")
    ax[1].set_title("judge vs target (all generated)")
    fig.tight_layout()
    fig.savefig(rdir / "distribution.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=int, default=5000, help="in-domain examples per emotion (train+val+test)")
    ap.add_argument("--unseen_target", type=int, default=250, help="held-out-domain test examples per emotion")
    ap.add_argument("--min_p", type=float, default=0.6, help="judge probability of the target")
    ap.add_argument("--min_mass", type=float, default=0.3, help="judge next-token mass on the option letters")
    ap.add_argument("--opener_cap", type=float, default=0.04, help="max share of one 3-word opener per class")
    ap.add_argument("--val_pct", type=float, default=6.0)
    ap.add_argument("--test_pct", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rep = build(a)
    summary = {"total": rep["total"], "counts": rep["counts"], "complete": rep["deficits"]["complete"],
               "needs": rep["deficits"]["needs"], "unseen_needs": rep["deficits"]["unseen_needs"],
               "validation_errors": rep["n_validation_errors"]}
    print("BUILD " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
