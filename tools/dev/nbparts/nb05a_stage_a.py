"""Stage A cells of notebook 05a."""

STAGE_A_MD = r'''
## Stage A · fine-tune the FULL IMTalker renderer on this avatar (the teacher)
The reference recipe, unchanged (`src/imtalker/renderer/train_renderer_avatar.py`): trains exactly the inference path
`adapt → latent_token_decoder → decode` on real emotional frames of the dataset, **motion encoder and appearance
encoder frozen** (all motion latents stay valid), reference = a neutral frame, `ref.jpeg` (50 %) or the same clip,
loss = L1 + 10·VGG + 100·face-VGG (eyes + mouth + 1.5× brows / forehead) + GAN 0.1, cosine lr 2e-5, EMA 0.999.
**A1** frames + landmarks (resumable) · **A2** training (background, resumable) · **A3** original vs fine-tuned on
held-out frames · **A4 the teacher gate**: the fine-tuned renderer must *actually* draw strong, accurate, localized
expressions (real held-out frames, brows / eyes / mouth, and the offsets on `ref.jpeg`) before anything is distilled from it.
'''

A1 = r'''
header("Stage A1 · Frames + landmarks")
VIDEOS = DS / "videos_512"
if not VIDEOS.is_dir():
    fail(f"{VIDEOS} missing: stage A needs the dataset's videos_512/ frames (the same 512x512 crops the motion latents came from).")
FT_DATA = WORK / "renderer_ft_data"
FT_EXP = WORK / "renderer_ft"
FT_CKPT = FT_EXP / "renderer_avatar_ft.ckpt"
psh(f'"$PY" -u src/imtalker/renderer/prepare_renderer_data.py --videos_dir {shlex.quote(str(VIDEOS))} '
    f'--out_dir {shlex.quote(str(FT_DATA))} --stride {FRAME_STRIDE} --val_every {STAGE_A_VAL_EVERY} '
    f'--limit {STAGE_A_CLIPS} --device cuda')
ok(f"Frames ready in {FT_DATA}")
'''

A2 = r'''
header("Stage A2 · Fine-tune the IMTalker renderer (background, resumable)")
if FT_CKPT.exists() and not job_running("renderer_ft") and \
        last_match(FT_EXP / "train_log.txt", rf"step={STAGE_A_STEPS:07d}"):
    ok(f"Stage A already finished: {FT_CKPT}")
else:
    FT_EXP.mkdir(parents=True, exist_ok=True)
    job_start("renderer_ft",
              f'"$PY" -u src/imtalker/renderer/train_renderer_avatar.py --data_dir {shlex.quote(str(FT_DATA))} '
              f'--renderer_ckpt "$W/renderer.ckpt" --test_ref "$W/ref.jpeg" --exp_dir {shlex.quote(str(FT_EXP))} '
              f'--steps {STAGE_A_STEPS} --batch_size {STAGE_A_BATCH} --lr {STAGE_A_LR} --lr_disc {STAGE_A_LR} '
              f'--gan_weight 0.1 --upper_face_weight {UPPER_FACE_WEIGHT} --p_test_ref 0.5 --p_emotional 0.75 '
              f'--gan_start {min(1000, STAGE_A_STEPS // 2)} --eval_every {STAGE_A_EVAL_EVERY} '
              f'--save_every {STAGE_A_EVAL_EVERY} --num_workers {STAGE_A_WORKERS}')
'''

A2B = r'''
header("Stage A2b · Monitor / wait (interrupt = keep it running)")
rc = job_wait("renderer_ft", progress=lambda: (last_match(FT_EXP / "train_log.txt", r"step=") or "")[:150], every=120)
print(log_tail(LOGS / "renderer_ft.log", 25))
evals = sorted(p for p in (FT_EXP / "eval").glob("step_*.png") if not p.stem.endswith("_testref")) \
    if (FT_EXP / "eval").exists() else []
if evals:
    print(f"newest evaluation: {evals[-1].name} (columns: ground truth | renderer)")
    show_image(evals[-1])
if rc not in (None, 0) or (rc == 0 and not FT_CKPT.exists()):
    fail(f"Stage A ended with exit code {rc} (log above). Re-run A2 to resume (it continues from checkpoints/last.pt).")
'''

A3 = r'''
header("Stage A3 · Original vs fine-tuned IMTalker renderer (held-out real frames)")
if not FT_CKPT.exists():
    fail("No fine-tuned renderer yet: finish stage A2.")
psh(f'"$PY" src/imtalker/renderer/train_renderer_avatar.py --data_dir {shlex.quote(str(FT_DATA))} '
    f'--renderer_ckpt "$W/renderer.ckpt" --exp_dir {shlex.quote(str(FT_EXP))} --eval_only 1 '
    f'--load_gen {shlex.quote(str(FT_CKPT))} --eval_name compare_original_vs_ft --max_eval_clips 3 '
    f'--test_ref "$W/ref.jpeg"')
for n in ("compare_original_vs_ft.png", "compare_original_vs_ft_testref.png"):
    print(n, "(columns: ground truth | original | fine-tuned)" if "testref" not in n else
          "(the same targets on THIS avatar's ref.jpeg: original | fine-tuned)")
    show_image(FT_EXP / "eval" / n)
'''

A4 = r'''
header("Stage A4 · TEACHER GATE: does the full renderer draw strong, accurate emotions?")
rc, out = psh(f'"$PY" -m qwen_avatar.renderer_teacher_check --data_dir {shlex.quote(str(FT_DATA))} '
              f'--emotion_data {shlex.quote(str(DATA))} --orig "$W/renderer.ckpt" --ft {shlex.quote(str(FT_CKPT))} '
              f'--ref "$W/ref.jpeg" --compare_json {shlex.quote(str(FT_EXP / "eval" / "compare_original_vs_ft.json"))} '
              f'--out {shlex.quote(str(FT_EXP))} --device cuda' + (" --no_gate_exit" if SMOKE_TEST else ""), check=False)
TEACHER_GATE = FT_EXP / "teacher_gate.json"
show_image(FT_EXP / "teacher_real_transfer.png")
print("rows of teacher_offsets_on_ref.png: neutral, happy, sad, angry, surprise, disgust (left original, right fine-tuned)")
show_image(FT_EXP / "teacher_offsets_on_ref.png", width=700)
g = show_gate(TEACHER_GATE, "Stage A teacher gate")
if rc != 0 or not (g and g.get("pass")):
    if SMOKE_TEST:
        warn("SMOKE: the teacher gate did not pass (200 steps are not enough); continuing to exercise the next cells.")
    else:
        fail("STAGE A GATE FAILED. Do NOT continue to B1: the full renderer does not yet draw these emotions "
             "(causes printed above). Typical fixes: train stage A longer (STAGE_A_STEPS), check the brow / face mask "
             "(landmarks) and that the dataset frames show THIS avatar. If 'real/...' fails while stage A is "
             "well trained, the frozen motion latent does not carry that expression and no later stage can fix it.")
else:
    ok("Stage A gate passed: the fine-tuned full renderer is a valid teacher.")
'''

A_CELLS = [("markdown", STAGE_A_MD), ("code", A1), ("code", A2), ("code", A2B), ("code", A3), ("code", A4)]
