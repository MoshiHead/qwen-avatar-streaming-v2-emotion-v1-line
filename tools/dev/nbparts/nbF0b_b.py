"""Notebook F0b, result cells: gates, per-renderer table, verdict, videos."""

GATES_F0B = r'''
header("Section 10 · Can the measurements be trusted? (validity gates)")
V = REPORT["verdict"]
for x in V["findings"]:
    if x.startswith("GATE") or x.startswith("Only"):
        (ok if "PASS" in x else warn)(x)
for p in REPORT["meta"].get("reference_problems") or []:
    warn("the avatar image's own landmarks look wrong: " + p)
if not V["gates"]["landmarks"]["ok"]:
    warn("The landmark gate failed: look at f0b_landmark_check.png below, then set FACE_BOX and re-run Sections 8-13.")
show_image(OUT / "f0b_landmark_check.png", width=900)
info("f0b_landmark_check.png: the most closed and most open mouth of the real-motion and the base-gain panels with the 68 detected "
     "points. If the green points do not sit on the lips, the landmark numbers mean nothing.")
'''

TABLE_F0B = r'''
header("Section 11 · Result: gain sweep per renderer")
S = REPORT["summary"]
_cols = [("art_hp", "art corr", 2), ("lag", "lag", 1), ("amp_ratio", "mouth size", 2), ("dprime", "d'", 1),
         ("head_jitter", "head jitter", 4), ("mouth_spike", "mouth spike", 4), ("sync_conf", "LSE-C", 1),
         ("sync_margin", "margin", 1), ("proxy_hp", "F0 proxy", 2), ("range_viol", "out-of-range", 3)]
print(f"{'panel':14s}" + "".join(f"{n:>13s}" for _, n, _ in _cols))
for p in REPORT["panels"]:
    print(f"{p:14s}" + "".join(f"{S[p].get(k, float('nan')):13.{d}f}" for k, _, d in _cols))
print("\nart corr = landmark mouth opening vs speech loudness (high-passed; higher = the mouth follows the speech)   "
      "mouth size = mouth range / the REAL motion's on the same renderer")
print("per emotion, full renderer (art corr:  real | " + " | ".join(f"x{g:g}" for g in REPORT["meta"]["gains"]) + "):")
for g, d in sorted(REPORT["by_group"].items()):
    P = d["panels"]
    _v = [P.get("full|real", {}).get("art_hp", float("nan"))] + [P.get(f"full|g{x:.2f}", {}).get("art_hp", float("nan"))
                                                                  for x in REPORT["meta"]["gains"]]
    print(f"  {g:12s} " + "  ".join(f"{v:5.2f}" for v in _v) + f"   ({d['n_clips']} clips)")
'''

VERDICT_F0B = r'''
header("Section 12 · Verdict")
print("FINDINGS")
for x in V["findings"]:
    print("  -", x)
print("\nRECOMMENDATION")
for x in V["recommendation"]:
    print("  ->", x)
print("\nWhat these numbers do NOT show: teeth, lip rounding, whether the expression looks natural. Watch the videos.")
'''

VIDEOS_F0B = r'''
header("Section 13 · Look at it: rows = renderer (full / narrow), columns = REAL motion | each gain")
info("Every configuration of a clip is in ONE video, so compare the same mouth across columns and rows. Do the mouths open "
     "when the speech is loud? Does a higher gain look more alive or more rubbery? Is the face steady? Is the real-motion "
     "column (the positive control) any better than the adapter?")
_vids = sorted(OUT.glob("f0b_*.mp4")) or sorted(OUT.glob("f0b_*.avi"))
if not _vids:
    warn("no videos were written")
for p in _vids[:VIDEOS]:
    print(p.name)
    show_video(p, width=1300)
    show_image(p.with_name(p.stem + "_curves.png"), width=900)
info(f"report: {OUT / 'f0b_report.md'}   |   json: {OUT / 'f0b_report.json'}")
info("Next: send this executed notebook, f0b_report.json and f0b_report.md, and tell me what you SEE in the videos "
     "(mouth too small / wrong moments / dead face / one renderer different). That decides whether a new adapter or dataset is "
     "justified at all.")
'''
