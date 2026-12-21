"""Notebook F0 assembly: read-only baseline diagnosis (adapter vs full / narrow renderer vs real motion)."""
from .nbF0_cfg import CFG_F0, INTRO_F0, NEED_F0
from .shared import COMMON_HELPERS, ENV_CELL, GPU_CELL, PROJECT_CELL, WEIGHTS_CELL

ASSETS_F0 = r'''for f in ("ref.jpeg", "blink_motion.pt", "renderer.ckpt"):
    if not (PROJECT / "weights" / f).exists():
        psh("bash scripts/prepare_emotion.sh --landmarks", quiet=True)
        break
for f in ("ref.jpeg", "renderer.ckpt"):
    if not (PROJECT / "weights" / f).exists():
        fail(f"weights/{f} missing after scripts/prepare_emotion.sh")
ok("weights/ref.jpeg (the avatar) and weights/renderer.ckpt (the ORIGINAL full IMTalker renderer) present")
'''

LOCATE_F0 = r'''
header("Section 5 · Inputs and read-only guarantee")
OUT = WORK / "diagnosis_f0"
DATA = Path(DATA_DIR) if DATA_DIR else WORK / "data"
TEST = Path(TEST_WAV) if TEST_WAV else PROJECT / "tools" / "test_question.wav"
HAS_GT = (DATA / "index.json").exists()
if HAS_GT:
    _idx = json.loads((DATA / "index.json").read_text())
    _held = sum(1 for c in _idx["clips"] if c["val"])
    ok(f"real speech + real motion: {DATA} ({len(_idx['clips'])} clips, {_held} held out) -> the ceiling comparison will run")
    if _held == 0:
        warn("no held-out clips: the ceiling comparison cannot run")
        HAS_GT = False
else:
    warn(f"no emotion data at {DATA}: run 05a Section 7 first for the real-motion ceiling. Without it only the "
         "adapter-vs-renderer comparison runs and the verdict will say so.")
(ok if TEST.exists() else warn)(f"Extra speech without ground truth: {TEST}")
if not HAS_GT and not TEST.exists():
    fail("nothing to analyse: need the emotion data (05a) or a test wav.")
OUT.mkdir(parents=True, exist_ok=True)
# the read-only guarantee: fingerprints of everything F0 reads; re-checked at the end
_WATCH = [ADAPTER, PROJECT / "weights" / "renderer_narrow.pt", PROJECT / "weights" / "renderer.ckpt",
          PROJECT / "weights" / "ref.jpeg"] + ([DATA / "index.json"] if HAS_GT else [])
FINGERPRINT = {str(p): (p.stat().st_size, sha256(p)[:16]) for p in _WATCH if p.exists()}
ok(f"fingerprinted {len(FINGERPRINT)} input files; F0 only writes into {OUT}")
'''

SELFTEST_F0 = r'''
header("Section 6 · Metric self-tests (CPU, ~10 s): the measurements must be right before they judge anything")
rc, out = psh('"$PY" tools/dev/test_lipsync_metrics.py && "$PY" tools/dev/test_diagnose_renderers.py', quiet=True, check=False)
print("\n".join(l for l in out.splitlines() if l.startswith(("ALL", "FAIL"))))
if rc != 0:
    print(out[-2500:])
    fail("the lip-sync metric self-tests failed: the numbers below would not be trustworthy. Do not continue.")
ok("lipsync_metrics + the F0 pipeline pass their known-answer tests")
'''

RUN_F0 = r'''
header("Section 7 · Run the diagnosis (GPU)")
cmd = (f'"$PY" -u -m qwen_avatar.diagnose_renderers --base {shlex.quote(str(ADAPTER))} --mimi "$W/mimi.safetensors" '
       f'--narrow "$W/renderer_narrow.pt" --full "$W/renderer.ckpt" --ref "$W/ref.jpeg" --out {shlex.quote(str(OUT))} '
       f'--per_emotion {PER_EMOTION} --max_seconds {MAX_SECONDS} --videos {VIDEOS} --device cuda'
       + (f' --data {shlex.quote(str(DATA))}' if HAS_GT else "")
       + (f' --wav {shlex.quote(str(TEST))}' if TEST.exists() else "")
       + (f' --mouth_box {MOUTH_BOX}' if MOUTH_BOX else ""))
t0 = time.time()
rc, _ = psh(cmd, check=False)
if rc != 0 or not (OUT / "f0_report.json").exists():
    fail("the diagnosis failed (output above). Nothing was changed: fix the cause and re-run this cell.")
REPORT = json.loads((OUT / "f0_report.json").read_text())
ok(f"{REPORT['summary']['n_clips']} clips analysed in {(time.time() - t0) / 60:.1f} min")
'''

CHECK_F0 = r'''
header("Section 8 · Read-only check: nothing that exists was modified")
_changed = [p for p, (sz, h) in FINGERPRINT.items() if not Path(p).exists() or Path(p).stat().st_size != sz
            or sha256(Path(p))[:16] != h]
if _changed:
    fail(f"F0 modified or removed input files (it must not): {_changed}")
ok(f"all {len(FINGERPRINT)} input files are byte-identical to before the run")
'''

VERDICT_F0 = r'''
header("Section 9 · Result: what is the weak link?")
S, V = REPORT["summary"], REPORT["verdict"]
print(f"{'source':22s} {'renderer':8s} {'articulation corr':>18s} {'best lag (frames)':>18s}")
for key, src, rend in (("gt_full", "REAL motion", "full"), ("adapter_full", "existing adapter", "full"),
                       ("adapter_narrow", "existing adapter", "narrow"), ("gt_narrow", "REAL motion", "narrow")):
    d = S[key]
    if d["n"]:
        print(f"{src:22s} {rend:8s} {d['hp_best_corr']:18.2f} {d['best_lag_frames']:18.1f}")
if S["motion"]["n"]:
    m = S["motion"]
    print(f"\nadapter vs real motion: weighted corr {m['corr']:.2f} | lag {m['best_lag_frames']:+.1f} frames | "
          f"amplitude {m['amp_ratio']:.0%}")
print("\nper emotion (articulation corr  real|full  adapter|full  adapter|narrow):")
for g, s in sorted(REPORT["by_group"].items()):
    print(f"  {g:12s} {s['gt_full']['hp_best_corr']:8.2f} {s['adapter_full']['hp_best_corr']:12.2f} "
          f"{s['adapter_narrow']['hp_best_corr']:14.2f}   ({s['n_clips']} clips)")
print("\nFINDINGS")
for x in V["findings"]:
    print("  -", x)
print("\nRECOMMENDATION")
for x in V["recommendation"]:
    print("  ->", x)
if any(c["lipsync"].get(k, {}).get("motionless") for c in REPORT["clips"] for k in c["lipsync"]):
    warn("some panels show a motionless mouth: check the mouth box (MOUTH_BOX) and the videos below.")
'''

VIDEOS_F0 = r'''
header("Section 10 · Look at it: REAL motion | full  ·  adapter | full  ·  adapter | narrow  ·  REAL motion | narrow")
info("Judge by eye as well: the numbers are proxies. Compare the MOUTH between the panels of one clip.")
vids = sorted(OUT.glob("f0_*.mp4"))
if not vids:
    warn("no videos were written")
for p in vids[:VIDEOS]:
    print(p.name)
    show_video(p, width=1300)
info(f"report: {OUT / 'f0_report.md'}   |   json: {OUT / 'f0_report.json'}")
info("Next: send this notebook with its output. The verdict decides whether a new full-renderer adapter is worth "
     "training, and with which dataset design.")
'''

NBF0 = [("markdown", INTRO_F0), ("markdown", "## 0 · Configuration"), ("code", CFG_F0),
        ("code", COMMON_HELPERS), ("code", GPU_CELL),
        ("code", PROJECT_CELL.replace("NEED_FILES", repr(NEED_F0))), ("code", ENV_CELL),
        ("code", WEIGHTS_CELL.replace("EXTRA_ASSETS\n", ASSETS_F0)), ("code", LOCATE_F0),
        ("code", SELFTEST_F0), ("code", RUN_F0), ("code", CHECK_F0), ("code", VERDICT_F0), ("code", VIDEOS_F0)]

