"""Notebook F0b assembly: read-only gain sweep + landmark / SyncNet lip-sync evaluation of the EXISTING adapter."""
from .nbF0b_a import ASSETS_F0B, LOCATE_F0B, SELFTEST_F0B, SYNCNET_F0B
from .nbF0b_b import GATES_F0B, TABLE_F0B, VERDICT_F0B, VIDEOS_F0B
from .nbF0b_cfg import CFG_F0B, INTRO_F0B, NEED_F0B
from .shared import COMMON_HELPERS, ENV_CELL, GPU_CELL, PROJECT_CELL, WEIGHTS_CELL

RUN_F0B = r'''
header("Section 8 · Run the sweep (GPU)")
cmd = (f'"$PY" -u -m qwen_avatar.gain_sweep --base {shlex.quote(str(ADAPTER))} --mimi "$W/mimi.safetensors" '
       f'--narrow "$W/renderer_narrow.pt" --full "$W/renderer.ckpt" --ref "$W/ref.jpeg" --out {shlex.quote(str(OUT))} '
       f'--gains {shlex.quote(str(GAINS))} --base_gain {float(BASE_GAIN)} --per_emotion {PER_EMOTION} '
       f'--max_seconds {MAX_SECONDS} --videos {VIDEOS} --tile {TILE} --device cuda'
       + (f' --data {shlex.quote(str(DATA))}' if HAS_GT else "")
       + (f' --wav {shlex.quote(str(TEST))}' if TEST.exists() else "")
       + (f' --syncnet {shlex.quote(SYNCNET_W)}' if SYNCNET_W else "")
       + (f' --face_box {shlex.quote(FACE_BOX)}' if FACE_BOX else "")
       + (f' --mouth_box {shlex.quote(MOUTH_BOX)}' if MOUTH_BOX else ""))
t0 = time.time()
rc, _ = psh(cmd, check=False)
if rc == 2:
    fail("an input file changed during the run (the sweep must be read-only). See the output above.")
if rc != 0 or not (OUT / "f0b_report.json").exists():
    fail("the sweep failed (output above). Nothing was changed: fix the cause and re-run this cell.")
REPORT = json.loads((OUT / "f0b_report.json").read_text())
ok(f"{REPORT['meta']['n_clips']} clips x {len(REPORT['panels'])} configurations analysed in {(time.time() - t0) / 60:.1f} min")
'''

CHECK_F0B = r'''
header("Section 9 · Read-only check: nothing that exists was modified")
_changed = [p for p, (sz, h) in FINGERPRINT.items() if not Path(p).exists() or Path(p).stat().st_size != sz
            or sha256(Path(p))[:16] != h]
if _changed:
    fail(f"F0b modified or removed input files (it must not): {_changed}")
ok(f"all {len(FINGERPRINT)} input files are byte-identical to before the run")
if not REPORT.get("read_only", {}).get("unchanged", False):
    fail("the run's own read-only check failed")
ok("the run's own fingerprint check (inside the process) agrees")
'''

NBF0B = [("markdown", INTRO_F0B), ("markdown", "## 0 · Configuration"), ("code", CFG_F0B),
         ("code", COMMON_HELPERS), ("code", GPU_CELL),
         ("code", PROJECT_CELL.replace("NEED_FILES", repr(NEED_F0B))), ("code", ENV_CELL),
         ("code", WEIGHTS_CELL.replace("EXTRA_ASSETS\n", ASSETS_F0B)), ("code", LOCATE_F0B),
         ("code", SELFTEST_F0B), ("code", SYNCNET_F0B), ("code", RUN_F0B), ("code", CHECK_F0B),
         ("code", GATES_F0B), ("code", TABLE_F0B), ("code", VERDICT_F0B), ("code", VIDEOS_F0B)]
