"""Notebook 05b assembly: the proven LoRA cells of the old notebook 05 with the gated B1 renderer."""
from .legacy05 import NB05 as L5
from .nb05a import GATE_CELL
from .nb05b_cfg import CFG_B, INTRO_B, LOCATE
from .shared import COMMON_HELPERS, ENV_CELL, GPU_CELL, PROJECT_CELL, WEIGHTS_CELL
from .stage_tests import build_cell

NEED_B = ["src/niloys/qwen_avatar/stage_test_videos.py", "src/niloys/qwen_avatar/stage_analysis.py",
          "src/niloys/qwen_avatar/stage_common.py", "src/niloys/qwen_avatar/stage_issues.py",
          "src/niloys/qwen_avatar/stage_kb.py", "src/niloys/qwen_avatar/stage_report.py",
          "src/niloys/qwen_avatar/preview.py", "src/niloys/qwen_avatar/teacher_videos.py",
          "src/niloys/qwen_avatar/diagnose_renderers.py", "src/niloys/qwen_avatar/face_metrics.py",
          "src/niloys/qwen_avatar/lipsync_metrics.py", "src/niloys/qwen_avatar/renderer_gate.py",
          "src/niloys/qwen_avatar/emotion_data.py", "src/niloys/qwen_avatar/train_emotion_renderer.py",
          "src/niloys/qwen_avatar/dataset.py", "src/niloys/qwen_avatar/features.py"]
NEED_B += ["scripts/env.sh", "scripts/setup_env.sh", "scripts/prepare_student.sh",
          "src/niloys/qwen_avatar/emotion.py", "src/niloys/qwen_avatar/train_emotion.py",
          "src/niloys/qwen_avatar/emotion_preview.py", "src/niloys/qwen_avatar/test_emotion.py",
          "src/niloys/qwen_avatar/diagnose_emotion.py", "src/niloys/qwen_avatar/reselect_emotion.py",
          "src/niloys/qwen_avatar/inspect_emotion_dims.py", "src/niloys/qwen_avatar/engine.py",
          "src/niloys/student/model.py", "tools/test_question.wav"]


GATE_DEFER_OLD = '        fail("Stability gate FAILED (runtime test and/or diagnose above): this pack must not be exported.")'
GATE_DEFER_NEW = ('        _GATE_FAIL = ("Stability gate FAILED (runtime test and/or diagnose above): this pack must not be exported.")\n'
                  '        warn(_GATE_FAIL + " The notebook stops after the test videos below (they are made anyway: they show what is wrong).")')

TEST_MD_B = r'''
### Section 9b · test videos + quality analysis: ORIGINAL adapter vs the TRAINED emotion adapter (automatic)
Runs by itself right after the evaluation, on the pack that was selected and gated above. The **same test audio** (`TEST_WAV`, plus
one held-out clip of the dataset) goes through the exact runtime path (Mimi → adapter → guidance → clamp → gain → eased display
offset) once with the **original adapter** and once per **emotion** (neutral, happy, sad, angry, surprise, disgust) of the trained
pack, all drawn by the **same** gated B1 renderer. Output per audio clip and emotion: a side-by-side MP4 (**left = original adapter,
right = trained adapter**, audio included), a contact sheet, metrics (emotion visibility in brows / eyes / mouth, lip-sync, facial
movement, smoothness / flicker, frozen / blank frames, sharpness) and a structured **`test_analysis.md`** with the detected issues,
severity, possible causes and recommended fixes (give it to Claude Code). Saved to `WORK_DIR/test_reports/05b_emotion_lora/`.
Read-only; if it cannot run it only warns (a SKIPPED / FAILED report says why). If the stability gate above failed, the videos are
still made and the notebook stops right after them.
'''

GATE_VERDICT = r'''
header("Section 9c · Stability gate verdict")
if globals().get("_GATE_FAIL"):
    fail(_GATE_FAIL)
ok("The stability gate passed (see Section 9); the test report is in " + str(WORK / "test_reports" / "05b_emotion_lora" / "test_analysis.md"))
'''


def repl(cell):
    """Legacy cell -> evaluate with the gated B1 renderer instead of renderer_narrow.pt; renamed pointers."""
    kind, src = cell
    if GATE_DEFER_OLD in src:                                # Section 9: defer the stability-gate failure until the test videos exist
        src = src.replace(GATE_DEFER_OLD, GATE_DEFER_NEW)
        assert "_gate_ok = True\n" in src
        src = src.replace("_gate_ok = True\n", "_gate_ok = True\n_GATE_FAIL = None\n", 1)
    src = src.replace('"$W/renderer_narrow.pt"', "{shlex.quote(str(EARLY))}")
    src = src.replace("notebooks/06_train_emotion_renderer.ipynb", "notebooks/05c_final_emotion_renderer.ipynb")
    src = src.replace('info("Renderer: weights/renderer_narrow.pt (the ORIGINAL runtime renderer). Brows / forehead can look weak with it:")',
                      'info("Renderer: the gated B1 renderer (renderer_early.pt), distilled from the stage A teacher. 05c re-fits it to this LoRA.")')
    src = src.replace('info("notebook 06 re-distils the renderer over emotional motion.")',
                      'info("05c distils the FINAL renderer on this LoRA\'s real output and renders the six-emotion comparison videos.")')
    src = src.replace("notebook 06", "05c")
    return kind, src


def build():
    cells = [("markdown", INTRO_B), ("markdown", "## 0 · Configuration"), ("code", CFG_B),
             ("code", COMMON_HELPERS), ("code", GATE_CELL), ("code", GPU_CELL),
             ("code", PROJECT_CELL.replace("NEED_FILES", repr(NEED_B))), ("code", ENV_CELL),
             ("code", WEIGHTS_CELL.replace("EXTRA_ASSETS\n", "")), ("code", LOCATE)]
    cells += [L5[13], repl(L5[14]), L5[15], L5[16]]                      # train / monitor / wait
    cells += [L5[17], repl(L5[18]),                                           # evaluate (stability gate verdict is deferred)
              ("markdown", TEST_MD_B), ("code", build_cell("05b")), ("code", GATE_VERDICT),   # automatic test videos + analysis
              L5[19], repl(L5[20])]                                       # export
    return cells


NB05B = build()
