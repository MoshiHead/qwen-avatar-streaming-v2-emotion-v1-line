"""Notebook 05b assembly: the proven LoRA cells of the old notebook 05 with the gated B1 renderer."""
from .legacy05 import NB05 as L5
from .nb05a import GATE_CELL
from .nb05b_cfg import CFG_B, INTRO_B, LOCATE
from .shared import COMMON_HELPERS, ENV_CELL, GPU_CELL, PROJECT_CELL, WEIGHTS_CELL

NEED_B = ["scripts/env.sh", "scripts/setup_env.sh", "scripts/prepare_student.sh",
          "src/niloys/qwen_avatar/emotion.py", "src/niloys/qwen_avatar/train_emotion.py",
          "src/niloys/qwen_avatar/emotion_preview.py", "src/niloys/qwen_avatar/test_emotion.py",
          "src/niloys/qwen_avatar/diagnose_emotion.py", "src/niloys/qwen_avatar/reselect_emotion.py",
          "src/niloys/qwen_avatar/inspect_emotion_dims.py", "src/niloys/qwen_avatar/engine.py",
          "src/niloys/student/model.py", "tools/test_question.wav"]


def repl(cell):
    """Legacy cell -> evaluate with the gated B1 renderer instead of renderer_narrow.pt; renamed pointers."""
    kind, src = cell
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
    cells += [L5[17], repl(L5[18]), L5[19], repl(L5[20])]                # evaluate / export
    return cells


NB05B = build()
