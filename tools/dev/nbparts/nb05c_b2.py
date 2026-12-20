"""Stage B2 cells of notebook 05c."""

B2_MD = r'''
## Stage B2 · final narrow renderer on the real LoRA output
`qwen_avatar.train_emotion_renderer --stage final` (resumable: `latest_state.pt` + one pack per evaluation). The first
evaluation block in the log is the **B1 renderer on the new motion** (its failing checks are what B2 fixes); every later one
is gated, and only a passing checkpoint becomes `renderer_emotion_final.pt` (otherwise exit code 3 and no file).
'''

B2_START = r'''
header("Stage B2 · Start the final narrow-renderer distillation")
B2 = WORK / "renderer_final"
B2.mkdir(parents=True, exist_ok=True)
if (B2 / "renderer_emotion_final.pt").exists() and not job_running("renderer_final"):
    ok(f"Stage B2 already finished and gated: {B2 / 'renderer_emotion_final.pt'} (delete {B2} to train again).")
else:
    job_start("renderer_final",
              f'"$PY" -u -m qwen_avatar.train_emotion_renderer --stage final --emotion_data {shlex.quote(str(DATA))} '
              f'--base {shlex.quote(str(ADAPTER))} --emotion_pack {shlex.quote(str(PACK))} '
              f'--orig "$W/renderer_narrow.pt" --init {shlex.quote(str(EARLY))} --teacher {shlex.quote(str(FT_CKPT))} '
              f'--ref "$W/ref.jpeg" --blink "$W/blink_motion.pt" --blink_mode {BLINK_MODE} '
              f'--require_gate {shlex.quote(str(FT_EXP / "teacher_gate.json"))},{shlex.quote(str(B1 / "gate.json"))} '
              f'--out {shlex.quote(str(B2))} --steps {B2_STEPS} --warmup {B2_WARMUP} --batch {B2_BATCH} --lr {B2_LR} '
              f'--eval_every {B2_EVAL_EVERY} --gen_clips {B2_GEN_CLIPS} --gen_cfgs {B2_GEN_CFGS} --n_trans {B2_TRANS} '
              f'--loss_temporal {B2_LOSS_TEMPORAL} --default_offset {DEFAULT_OFFSET} '
              f'--lower_face_weight {LOWER_FACE_WEIGHT} --mouth_face_weight {MOUTH_FACE_WEIGHT} --device cuda'
              + (" --no_gate_exit" if SMOKE_TEST else ""))
'''

B2_WAIT = r'''
header("Stage B2 · Monitor / wait (interrupt = keep it running)")
B2 = WORK / "renderer_final"
rc = job_wait("renderer_final", progress=lambda: (last_match(B2 / "train.log", r"step \d+/\d+") or "")
              .split("] ", 1)[-1][:150], every=120)
print(log_tail(B2 / "train.log", 30))
evs = sorted((B2 / "eval").glob("step_*.png")) if (B2 / "eval").exists() else []
if evs:
    print(f"{evs[-1].name}: rows happy..disgust; columns teacher | student | original narrow")
    show_image(evs[-1], width=700)
rc = job_exit_code("renderer_final")
g = show_gate(B2 / "gate.json", "Stage B2 gate")
FINAL = B2 / "renderer_emotion_final.pt"
if SMOKE_TEST:
    if not FINAL.exists():
        fail("SMOKE: B2 wrote no renderer (see the log): the smoke run cannot continue.")
elif rc == 3 or not (g and g.get("pass")) or not FINAL.exists():
    fail("STAGE B2 GATE FAILED -> no final renderer was written. The failing checks and their causes are printed above "
         "(and in renderer_final/gate.json). Do NOT use renderer_early.pt as a substitute for the real run. Typical causes: "
         "transfer / corr -> more B2_STEPS or capacity; spike / jerk -> bank coverage of the LoRA's peaks (raise "
         "B2_GEN_CLIPS / B2_GEN_CFGS) or B2_LOSS_TEMPORAL; neutral_quality / identity -> lower B2_LR.")
else:
    ok(f"Stage B2 gate passed: {FINAL}")
'''
