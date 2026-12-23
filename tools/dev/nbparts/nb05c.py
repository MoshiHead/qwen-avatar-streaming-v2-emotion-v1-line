"""Notebook 05c assembly: stage B2, comparison videos, speed + live service check, export."""
from .legacy06 import NB06 as L6
from .nb05a import GATE_CELL
from .nb05b import repl as _unused  # noqa: F401
from .nb05c_b2 import B2_MD, B2_START, B2_WAIT
from .nb05c_cfg import CFG_C, INTRO_C, LOCATE_C
from .nb05c_videos import VIDEOS
from .shared import COMMON_HELPERS, ENV_CELL, GPU_CELL, PROJECT_CELL, WEIGHTS_CELL
from .stage_tests import build_cell

TEST_MD_C = r'''
## Stage B2b · test videos + quality analysis: PREVIOUS renderer (B1) vs the FINAL renderer (B2) (automatic)
Runs by itself as soon as stage B2 has produced `renderer_emotion_final.pt`. The **same test audio** (`TEST_WAV`, plus one held-out
clip of the dataset) goes through the trained (tuned) emotion pack once per emotion (neutral, happy, sad, angry, surprise, disgust)
and once with the original adapter; the **identical motion** is drawn by the previous renderer (`renderer_early.pt`) and by the
final one. Per clip and emotion: a side-by-side MP4 (**left = previous B1, right = final B2**, audio included), a contact sheet,
metrics (emotion visibility in brows / eyes / mouth against each renderer's own original-adapter render, lip-sync, facial movement,
smoothness / flicker, frozen / blank frames, sharpness, neutral drift) and a structured **`test_analysis.md`** with the detected
issues, severity, possible causes and recommended fixes (give it to Claude Code). Saved to `WORK_DIR/test_reports/05c_final_renderer/`.
This is an *analysis* of the two renderers on the same input; the teacher-based **video gate** below stays the pass / fail decision.
It is read-only and never blocks the pipeline: a failure here only prints a warning.
'''

NEED_C = ["src/niloys/qwen_avatar/stage_test_videos.py", "src/niloys/qwen_avatar/stage_analysis.py",
          "src/niloys/qwen_avatar/stage_common.py", "src/niloys/qwen_avatar/stage_issues.py",
          "src/niloys/qwen_avatar/stage_kb.py", "src/niloys/qwen_avatar/stage_report.py",
          "src/niloys/qwen_avatar/preview.py", "src/niloys/qwen_avatar/diagnose_renderers.py",
          "src/niloys/qwen_avatar/face_metrics.py", "src/niloys/qwen_avatar/lipsync_metrics.py",
          "src/niloys/qwen_avatar/features.py", "src/niloys/qwen_avatar/dataset.py"]
NEED_C += ["scripts/env.sh", "scripts/setup_env.sh", "scripts/prepare_student.sh", "scripts/prepare_emotion.sh",
          "scripts/serve.sh", "src/niloys/qwen_avatar/emotion.py", "src/niloys/qwen_avatar/emotion_data.py",
          "src/niloys/qwen_avatar/emotion_preview.py", "src/niloys/qwen_avatar/train_emotion_renderer.py",
          "src/niloys/qwen_avatar/renderer_gate.py", "src/niloys/qwen_avatar/renderer_videos.py",
          "src/niloys/qwen_avatar/pack_defaults.py",
          "src/niloys/qwen_avatar/service.py", "src/niloys/qwen_avatar/check_service.py",
          "src/niloys/qwen_avatar/engine.py", "src/niloys/student/model.py", "src/niloys/student/renderer.py",
          "src/imtalker/renderer/train_renderer_avatar.py", "src/imtalker/renderer/models.py",
          "src/imtalker/renderer/vgg19_mask.py", "tools/test_question.wav"]

ASSETS_C = r'''for f in ("ref.jpeg", "blink_motion.pt", "renderer.ckpt"):
    if not (PROJECT / "weights" / f).exists():
        psh("bash scripts/prepare_emotion.sh --landmarks", quiet=True)
        break
ok("weights/ref.jpeg (THE avatar), blink_motion.pt, renderer.ckpt present")
'''


def _legacy(needle, edits):
    hits = [c for c in L6 if needle in c[1]]
    assert len(hits) == 1, f"{needle!r}: {len(hits)}"
    kind, src = hits[0]
    for a, b in edits:
        assert a in src, a
        src = src.replace(a, b)
    return kind, src


# speed + live service check: the proven legacy cell, pointed at the FINAL renderer
SERVICE = _legacy("Evaluate · grids, speed, live service", [
    ('RB = WORK / "renderer_emotion"\nNEW_R = RB / "renderer_emotion.pt"\nif not NEW_R.exists():\n'
     '    fail("No renderer_emotion.pt yet: finish stage B.")\n'
     'info_b = json.loads((RB / "renderer_info.json").read_text())\n',
     'RB = WORK / "renderer_final"\nNEW_R = RB / "renderer_emotion_final.pt"\nif not NEW_R.exists():\n'
     '    fail("No renderer_emotion_final.pt yet: finish stage B2 (and its gate).")\n'),
])
src = SERVICE[1]
# drop the legacy PSNR summary lines (info_b) and the legacy grids: the videos cell replaces them
a = src.index("ok(f\"renderer_emotion.pt: step")
b = src.index("SPEED = r")
SERVICE = ("code", src[:a] + src[b:])
SERVICE = ("code", SERVICE[1].replace('header("Evaluate · grids, speed, live service")',
                                      'header("Speed check + live service check (final renderer, emotion pack, range guard)")'))

EXPORT = r'''
header("Export (and optional upload)")
FINAL = WORK / "renderer_final" / "renderer_emotion_final.pt"
if not FINAL.exists():
    fail("No renderer_emotion_final.pt: finish stage B2.")
EXPORT = WORK / "export"
EXPORT.mkdir(parents=True, exist_ok=True)
dst = EXPORT / "renderer_emotion_final.pt"
shutil.copyfile(FINAL, dst)
shutil.copyfile(WORK / "renderer_final" / "gate.json", EXPORT / "renderer_emotion_final_gate.json")
if (WORK / "videos" / "video_gate.json").exists():
    shutil.copyfile(WORK / "videos" / "video_gate.json", EXPORT / "renderer_emotion_final_video_gate.json")
_pk = json.loads((WORK / "renderer_final" / "renderer_info.json").read_text())
(EXPORT / "renderer_emotion_final.json").write_text(json.dumps(
    {"file": dst.name, "sha256": sha256(dst), "stage": "final", "b2_step": (_pk.get("best_pass") or {}).get("step"),
     "emotion_pack": str(PACK), "teacher": str(FT_CKPT), "bank": _pk.get("bank"),
     "video_gate_pass": bool(_vg and _vg.get("pass")), "smoke": bool(SMOKE_TEST)}, indent=1, default=str))
ok(f"{dst} ({dst.stat().st_size / 1e6:.1f} MB, sha256 {sha256(dst)[:16]}…)")
if UPLOAD_REPO:
    if not os.environ.get("HF_TOKEN"):
        warn("UPLOAD_REPO is set but there is no HF_TOKEN pod environment variable: not uploaded.")
    else:
        up = (f'"$PY" -c "import os,sys; from huggingface_hub import HfApi; a=HfApi(token=os.environ[\'HF_TOKEN\']); '
              f'a.create_repo(sys.argv[1], exist_ok=True, private=True); '
              f'[a.upload_file(path_or_fileobj=f, path_in_repo=os.path.basename(f), repo_id=sys.argv[1]) for f in sys.argv[2:]]" '
              f'{shlex.quote(UPLOAD_REPO)} {shlex.quote(str(dst))} {shlex.quote(str(PACK))}')
        psh(up, keep_token=True, quiet=True)
        ok(f"Uploaded to https://huggingface.co/{UPLOAD_REPO} (private)")
if SMOKE_TEST:
    ok("SMOKE TEST COMPLETED: every stage ran end to end on this pod. Smoke results are NOT streamable: set SMOKE_TEST = False in "
       "05a, 05b and 05c and run them again for the real training.")
else:
    print(f"""
Stream it: notebooks/04_stream_fast.ipynb, Section 1:
    USE_EMOTION           = True
    EMOTION_PACK_PATH     = "{PACK}"
    EMOTION_RENDERER_PATH = "{dst}"
    EMOTION               = "happy"      # start emotion; change it live in the 'Emotion' cell
(the engine reads the range guard stored in the renderer: no extra setting; the pack's default cfg / offset are used)
""")
'''

NB05C = [("markdown", INTRO_C), ("markdown", "## 0 · Configuration"), ("code", CFG_C),
         ("code", COMMON_HELPERS), ("code", GATE_CELL), ("code", GPU_CELL),
         ("code", PROJECT_CELL.replace("NEED_FILES", repr(NEED_C))), ("code", ENV_CELL),
         ("code", WEIGHTS_CELL.replace("EXTRA_ASSETS\n", ASSETS_C)), ("code", LOCATE_C),
         ("markdown", B2_MD), ("code", B2_START), ("code", B2_WAIT),
         ("markdown", TEST_MD_C), ("code", build_cell("05c")),
         ("markdown", "## Final validation · six-emotion comparison videos (same audio)"), ("code", VIDEOS),
         ("markdown", "## Speed + live service check"), SERVICE, ("markdown", "## Export"), ("code", EXPORT)]
