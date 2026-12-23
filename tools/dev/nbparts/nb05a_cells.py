"""Helpers + stage A cells of notebook 05a (see nb05a.py for the text and configuration)."""
from .nb05a import CFG_A, GATE_CELL, INTRO, COMMON_HELPERS, ENV_CELL, GPU_CELL, PROJECT_CELL, WEIGHTS_CELL, L5  # noqa: F401
from .nb05a_stage_a import A_CELLS  # noqa: F401


def pick(cells, needle):
    """The legacy cell whose source contains `needle` (a proven cell reused unchanged)."""
    hits = [c for c in cells if needle in c[1]]
    assert len(hits) == 1, f"{needle!r}: {len(hits)} matches"
    return hits[0]


NEED_A = [
    "src/niloys/qwen_avatar/stage_test_videos.py", "src/niloys/qwen_avatar/stage_analysis.py", "src/niloys/qwen_avatar/stage_common.py",
    "src/niloys/qwen_avatar/stage_issues.py", "src/niloys/qwen_avatar/stage_kb.py", "src/niloys/qwen_avatar/stage_report.py",
    "src/niloys/qwen_avatar/diagnose_renderers.py", "src/niloys/qwen_avatar/face_metrics.py", "src/niloys/qwen_avatar/lipsync_metrics.py",
    "src/niloys/qwen_avatar/features.py", "src/niloys/qwen_avatar/dataset.py",
    "scripts/env.sh", "scripts/setup_env.sh", "scripts/prepare_student.sh", "scripts/prepare_emotion.sh",
    "src/niloys/qwen_avatar/emotion.py", "src/niloys/qwen_avatar/emotion_data.py",
    "src/niloys/qwen_avatar/emotion_preview.py", "src/niloys/qwen_avatar/test_emotion.py",
    "src/niloys/qwen_avatar/train_emotion.py", "src/niloys/qwen_avatar/train_emotion_renderer.py",
    "src/niloys/qwen_avatar/renderer_gate.py", "src/niloys/qwen_avatar/renderer_teacher_check.py",
    "src/niloys/qwen_avatar/engine.py", "src/niloys/qwen_avatar/teacher_videos.py", "src/niloys/qwen_avatar/preview.py",
    "src/niloys/student/model.py", "src/niloys/student/renderer.py",
    "src/imtalker/renderer/train_renderer_avatar.py", "src/imtalker/renderer/prepare_renderer_data.py",
    "src/imtalker/renderer/models.py", "src/imtalker/renderer/vgg19_mask.py", "tools/test_question.wav"]

ASSETS = r'''psh("bash scripts/prepare_emotion.sh --landmarks", quiet=True)
for f in ("ref.jpeg", "blink_motion.pt", "renderer.ckpt"):
    if not (PROJECT / "weights" / f).exists():
        fail(f"weights/{f} missing after scripts/prepare_emotion.sh")
ok("weights/ref.jpeg (THE avatar), blink_motion.pt, renderer.ckpt (IMTalker renderer) present; face-alignment installed")
'''
