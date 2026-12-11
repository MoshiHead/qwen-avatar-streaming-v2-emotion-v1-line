"""Stage B1 cells of notebook 05a + the assembled NB05A."""
from .nb05a_cells import (A_CELLS, ASSETS, COMMON_HELPERS, CFG_A, ENV_CELL, GATE_CELL, GPU_CELL, INTRO, L5, NEED_A,
                          PROJECT_CELL, WEIGHTS_CELL, pick)

B1_MD = r'''
## Stage B1 · early narrow renderer (distilled from the stage A teacher)
`qwen_avatar.train_emotion_renderer --stage early`. Teacher = the fine-tuned IMTRenderer on `ref.jpeg` with the blink
composite; student = `renderer_narrow.pt` (same size, speed and file format) with its input space and avatar frozen.
**Motion bank** (raw avatar motion): the real retargeted emotion clips (natural onsets / offsets, random strength
0.6-1.3), the original adapter's talking motion (keeps neutral quality), smoothstep crossfades neutral ↔ emotion of
0.3-1.5 s, and only a small share (≤ 15 %) of synthetic eased peak offsets. **Loss:** L1 + 10·VGG + 100·face-VGG
+ 5·face-L1 + a **temporal-pair loss** (the student's frame-to-frame change must equal the teacher's: it reproduces the
natural movement and only penalises extra student-only flicker) + an identity anchor (the motion of `ref.jpeg` must
draw `ref.jpeg`). **Gate** on every evaluation: expression transfer / shape per region (brows, eyes, mouth), teacher
visibility, neutral talking quality + identity vs the original narrow renderer, spikes / flicker / energy. A stage that
does not pass writes **no** renderer and exits with code 3.
'''

B1_START = r'''
header("Stage B1 · Start the early narrow-renderer distillation")
if not TEACHER_GATE.exists():
    fail("The stage A gate (teacher_gate.json) is missing: run stage A4 first.")
B1 = WORK / "renderer_early"
B1.mkdir(parents=True, exist_ok=True)
if (B1 / "renderer_early.pt").exists() and not job_running("renderer_early"):
    ok(f"Stage B1 already finished and gated: {B1 / 'renderer_early.pt'} (delete {B1} to train again).")
else:
    job_start("renderer_early",
              f'"$PY" -u -m qwen_avatar.train_emotion_renderer --stage early --emotion_data {shlex.quote(str(DATA))} '
              f'--base {shlex.quote(str(ADAPTER))} --orig "$W/renderer_narrow.pt" --init "$W/renderer_narrow.pt" '
              f'--teacher {shlex.quote(str(FT_CKPT))} --ref "$W/ref.jpeg" --blink "$W/blink_motion.pt" '
              f'--blink_mode {BLINK_MODE} --require_gate {shlex.quote(str(TEACHER_GATE))} --out {shlex.quote(str(B1))} '
              f'--steps {B1_STEPS} --warmup {B1_WARMUP} --batch {B1_BATCH} --lr {B1_LR} --eval_every {B1_EVAL_EVERY} '
              f'--gen_clips {B1_GEN_CLIPS} --n_trans {B1_TRANS} --loss_temporal {B1_LOSS_TEMPORAL} '
              f'--default_offset {DEFAULT_OFFSET} --device cuda' + (" --no_gate_exit" if SMOKE_TEST else ""))
'''

B1_WAIT = r'''
header("Stage B1 · Monitor / wait (interrupt = keep it running)")
B1 = WORK / "renderer_early"
base = last_match(B1 / "train.log", r"BASELINE")
if base:
    print("baseline (the ORIGINAL narrow renderer vs the teacher) is in train.log / baseline.json: its failing checks")
    print("are exactly what B1 has to fix (faint, diffuse expressions).")
rc = job_wait("renderer_early", progress=lambda: (last_match(B1 / "train.log", r"step \d+/\d+") or "")
              .split("] ", 1)[-1][:150], every=120)
print(log_tail(B1 / "train.log", 30))
evs = sorted((B1 / "eval").glob("step_*.png")) if (B1 / "eval").exists() else []
if evs:
    print(f"{evs[-1].name}: rows happy..disgust; columns teacher | student | original narrow")
    show_image(evs[-1], width=700)
'''

B1_GATE = r'''
header("Stage B1 · GATE")
B1 = WORK / "renderer_early"
rc = job_exit_code("renderer_early")
g = show_gate(B1 / "gate.json", "Stage B1 gate")
EARLY = B1 / "renderer_early.pt"
if SMOKE_TEST:
    if not EARLY.exists():
        fail("SMOKE: B1 wrote no renderer (see the log): the smoke run cannot continue.")
    warn("SMOKE: gates are informational here; the smoke renderer is only for exercising 05b / 05c.")
elif rc == 3 or not (g and g.get("pass")) or not EARLY.exists():
    print(log_tail(B1 / "train.log", 60))
    fail("STAGE B1 GATE FAILED -> no renderer_early.pt was written and 05b must NOT start. The failing checks and their "
         "causes are printed above (and in gate.json). Do not 'try the LoRA anyway'. Fix the cause first: teacher_visible "
         "-> the stage A teacher / offsets; transfer or corr -> more steps / capacity; spike / jerk -> bank coverage or "
         "--loss_temporal; neutral_quality / identity -> lower B1_LR or more base motion.")
else:
    ok(f"Stage B1 gate passed: {EARLY} (step {json.loads((B1 / 'renderer_info.json').read_text())['best_pass']['step']}).")
    print(f"""
Next: notebooks/05b_train_emotion_lora.ipynb  (it reads {EARLY} for its renderer evaluation)
""")
'''

NB05A = (
    [("markdown", INTRO), ("markdown", "## 0 · Configuration"), ("code", CFG_A),
     ("code", COMMON_HELPERS), ("code", GATE_CELL), ("code", GPU_CELL),
     ("code", PROJECT_CELL.replace("NEED_FILES", repr(NEED_A))), ("code", ENV_CELL),
     ("code", WEIGHTS_CELL.replace("EXTRA_ASSETS\n", ASSETS)),
     pick(L5, "Section 5 · Emotion dataset"),
     pick(L5, "Section 6 · Emotion runtime test"), pick(L5, "Section 7 · Emotion data")]
    + A_CELLS
    + [("markdown", B1_MD), ("code", B1_START), ("code", B1_WAIT), ("code", B1_GATE)]
)
