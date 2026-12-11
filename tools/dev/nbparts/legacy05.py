from .shared import *  # noqa

# ====================================================================== notebook 05

NB05 = [
("markdown", r'''
# 05 · Emotion LoRA training for the Qwen avatar adapter

Trains an **emotion adapter** for the Qwen ("Aiden") avatar: the same face, lip-synced to the Qwen TTS voice,
now with a selectable emotion — `neutral, happy, sad, angry, surprise, disgust` (and `none` = today's avatar).

**Why not the PersonaPlex emotion LoRA?** `train_emotion_lora.ipynb` patches IMTalker's flow-matching
generator (FMGenerator / FMT, wav2vec audio). The Qwen pipeline never runs that generator: its avatar is
`Qwen TTS audio → streaming Mimi features → CausalMotionStudent (CUDA graph, 80 ms steps) → DistilledRenderer`.
So the proven recipe is **mapped onto the causal student** (`src/niloys/qwen_avatar/emotion.py`):

| PersonaPlex (EMOTION_V5) | here (QWEN_EMOTION_V1) |
|---|---|
| emotion bias in the conditioning sum + hidden embedding in every adaLN block | emotion embedding in the fused input + one vector per transformer block |
| LoRA r32 α64 on attn / mlp / adaLN / decoder, base frozen | LoRA r32 α64 on attn / mlp / conditioning fusion / heads, base frozen; audio projection frozen (lip sync) |
| null token + CFG dropout 0.2, separate emotion guidance | same; the null row is trained to equal the **original adapter**, so guidance only amplifies the emotion |
| clip-level expression loss, audio-swap decorrelation (0.3, ×2), neutral-context start (0.5), 1/√freq | same (swap 0.5); the training context IS the runtime one: the frozen base adapter's own free run (open loop) |
| WarmupEMA 0.999, AdamW 1e-4 (emotion ×2), cosine, clip 1.0, best by val loss | same |
| data-driven expression offsets (peak, top 30 %) | same, in this avatar's motion space (optional display offset at runtime) |
| same-speaker neutral reference | dataset motions are **retargeted** into the avatar's motion space with each speaker's neutral statistics |
| wav2vec audio features | raw audio re-encoded with the **exact runtime Mimi path** (+ the adapter's augmentation variants) |
| 2×3 test grids | 2×3 grids through the exact runtime path + an "expression probe" metric on neutral audio |

**Voice independence and stability (QWEN_EMOTION_V3, open loop).** The dataset's voice is NOT the streaming voice
(Qwen3-TTS), and the avatar receives only PCM audio — there is no speaker/voice conditioning anywhere in
the pipeline to reuse. So the dataset voice is kept out of the training target instead (`TARGET = "residual"`,
the default): the fast, frame-to-frame lip-sync comes from the **frozen base adapter's own output** on the
same audio, and the emotion label only adds the slow (~1 s) expression displacement (brows, eyes, mouth
corners), measured against the neutral clips so the dataset-voice bias cancels. Stability is
structural, not tuned: at runtime **only the frozen base adapter's own (null) trajectory is fed back**,
so the emotion row is open loop and an emotion error can never accumulate through the residual head
(this is what broke the V1/V2 packs: the emotion row fed on its own output and diverged, e.g.
happy/surprise pinned at the clamp). Training uses exactly that free-run base trajectory as the motion
context - the PersonaPlex V4 'neutral-context' fix, but exact. Free-running on the streaming voice is
*tested* (raw-motion stability + lip-sync + expression probe at guidance 1.0/1.5/2.0, on the
runtime-visible steps), the best checkpoint is picked by that test-voice score, a pack is kept at
**every** evaluation (`runs/<run>/packs/`), and a runtime motion clamp stored in the pack is the
last safety net. A pack that fails the stability gate in Section 9 is not exported.

**Pod:** one NVIDIA GPU ≥ 16 GB free (stop Aiden first if it shares the GPU), `/workspace` volume.
**Emotion dataset** (the one used for PersonaPlex), e.g. `/workspace/emotion_dataset/`:
`motion/<stem>.pt` (`[T,32]` motion latents, 25 fps) and the audio — `videos_512/<stem>.mp4` (its audio track is used)
or `wav/<stem>.wav`. The emotion is read from the stem (e.g. `M003_angry_level_2_018` or `clip_00001_angry`).
If a stem also carries an actor id (`M003_…`), per-actor neutral statistics are used for retargeting;
without one, a single face actor is assumed and the global neutral statistics are used.

**Time:** data preparation ~10-30 min (Mimi features for every clip), training ~30-60 min (12k steps).
**Output:** `emotion_adapter.pt` (≈ 10 MB). Next: `06_train_emotion_renderer.ipynb`, then notebook 04 with `USE_EMOTION = True`.

**Smoke test first (recommended):** set `SMOKE_TEST = True` in Section 0 and run all cells (~30-40 min: 240 clips,
1500 steps, separate `WORK_DIR_smoke` folder, no upload). When it ends with *SMOKE TEST PASSED*, set it back to
`False` and run all cells again for the real training.

Run all cells top to bottom; long steps run in the background and can be monitored / resumed.
'''),
("markdown", "## 0 · Configuration"),
("code", r'''
# ============================ USER CONFIGURATION ============================
# ---- SMOKE TEST: run the WHOLE notebook end to end in ~30-40 min to check pod, dataset and code first.
#      True  = 240 random clips, 1500 training steps, outputs in WORK_DIR + "_smoke" (real results untouched,
#              no upload; the exported pack is only for checking, not for streaming).
#      Afterwards set False and run all cells again for the real training (the real data is prepared anew).
SMOKE_TEST = False

# ---- the avatar project (same as notebook 04: the code must contain the emotion files)
PROJECT_URL    = "https://github.com/MoshiHead/qwen-avatar-streaming-v2-emotion-v1.git"
PROJECT_BRANCH = ""                                         # "" = default branch
PROJECT_DIR    = "/workspace/new-qwen-motion-adapter-ready" # shared with notebook 04

# ---- the base adapter the emotion LoRA is trained FOR (= the one notebook 04 streams)
ADAPTER_REPO     = "Darknsu/qwen-motion-adapter-v1"
ADAPTER_FILE     = "final.pt"
ADAPTER_REVISION = ""
ADAPTER_SHA256   = "91a3ddb294c190702f2b9b1e78c368b7fdc5d869b308351fbd450e11f5016637"
BASE_ADAPTER_PATH = ""        # or a local final.pt (then the repo fields are ignored)

# ---- data + outputs
EMOTION_DATASET_DIR = None    # None = auto: /workspace/emotion_dataset, /workspace/speech2avatar/emotion_dataset, ...
WORK_DIR  = "/workspace/qwen_emotion"                     # persistent outputs (data, runs, logs)
RUN_NAME  = "emotion_v1"
TEST_WAV  = None              # test speech for the grids; None = the project's tools/test_question.wav
                              # (best: a NEUTRAL Aiden/Qwen-TTS clause, the voice the avatar will hear)

# ---- data preparation
RETARGET   = "mean"           # "mean" (default, as the reference) | "std" | "none": dataset speakers -> this
                              # avatar's motion space. "std" rescales each dim by avatar_std/speaker_std and
                              # shrank the brow/eye expression while inflating pose dims.
N_AUG      = -1               # audio augmentation variants; -1 = the same as the base adapter
VAL_PCT    = 4.0              # held-out clips (%)
MAX_CLIPS  = 0                # 0 = all; e.g. 300 for a quick trial run

# ---- training (PersonaPlex EMOTION_V5 defaults + QWEN_EMOTION_V3 open-loop stability/voice fixes)
STEPS         = 12000
WARMUP        = 300           # learning-rate warmup steps
BATCH         = 48            # crops per GPU per step
CROP          = 48            # steps per crop (x 80 ms = 3.8 s)
LORA_RANK     = 32
LORA_ALPHA    = 64
FREEZE_RES_HEAD = False       # exclude head_res from LoRA. NOT needed with the open-loop design (V3):
                              # the emotion row is never fed back, so the residual head cannot accumulate
                              # emotion error; keeping it trainable adds expressive capacity.
                              # True = extra safety switch if a pack still diverges.
LR            = 1e-4          # LoRA
LR_EMOTION    = 2e-4          # emotion conditioner (x2, as PersonaPlex)
CFG_DROP      = 0.2           # null-emotion dropout (classifier-free guidance)
TARGET        = "residual"    # "residual" (default: emotion = slow displacement on top of the frozen
                              # base adapter -> the DATASET's voice never enters the target; lip sync
                              # always comes from the base adapter) | "full" (the old behaviour)
SLOW_WIN      = 12            # expression (slow) window in steps (~1 s)
P_SWAP        = 0.5           # audio-swap decorrelation (with residual targets any audio fits any label)
W_SWAP        = 2.0
W_EXPR        = 1.0           # clip-level expression loss (target "full" only)
P_NEUTRAL_CTX = 0.5           # emotional samples start from a neutral motion context
W_PRESERVE    = 1.0           # null row == original adapter
BALANCE_POWER = 0.5           # 1/sqrt(freq) class re-weighting
DEFAULT_CFG   = 1.5           # emotion guidance stored in the pack (runtime default)
# Runtime safety clamp on NORMALIZED motion stored in the pack (0 = off). The original 8.0
# clipped the emotional peaks of an already renderer-safe pack (diagnose: raw motion was inside
# the safe limit while the normalized peak reached ~17 at cfg 2), which made happy / surprise /
# disgust look weak. 16 keeps a genuine runaway bounded but no longer cuts the trained expression;
# test_emotion 9a/9d gate on RAW motion, so this number never decides whether a pack is stable.
MOTION_CLAMP  = 16.0
PREVIEW_CLAMP = 0.0           # clamp used by the Section 9 preview grids (0 = off: show the
                              # expression the model actually produces; the pack's clamp is what
                              # the service applies, and diagnose reports whether it clips)
PREVIEW_OFFSET = 1.0          # also render one grid with this additive data-driven peak offset
                              # (PersonaPlex emotion_offset_scale; 0 = skip). Compare it with the
                              # model-alone grid: if the offset makes the brows/eyes move but the
                              # model alone does not, the bottleneck is the RENDERER (notebook 06).
# Amplitude sweep (Section 9): comma lists ("1.5,3" / "0,2") render every cfg x offset combination
# with the clamp OFF into final_grids/amp/. Use it once to see whether the SAME motion becomes a
# recognisable expression when amplified: if yes, amplitude (cfg / offset) can ship it; if it only
# becomes a stronger whole-frame shimmer, the renderer is the limit -> notebook 06. "" = skip.
AMP_SWEEP_CFGS = ""
AMP_SWEEP_OFFSETS = ""
SELECT_BY     = "stable_score"  # best checkpoint: test-voice probe gated by stability + lip-sync
                              # ("probe_cos" = ungated, "val_loss" = the old behaviour)
RESELECT_PACKS = True         # after training: re-score every packs/stepNNNNNN.pt with the CURRENT
                              # metrics and apply the winner (instant for freshly trained runs,
                              # re-evaluates packs trained before a metrics fix; set False to skip)
EARLY_STOP    = 0             # evaluations without score improvement before stopping. 0 = train all STEPS
                              # (default): every eval saves a pack and RESELECT_PACKS picks the best afterwards.
DEFAULT_OFFSET = 1.0          # additive peak-offset strength stored as the pack default (reference: o1)
EVAL_EVERY    = 500
GRID_EVERY    = 2000          # render a 2x3 emotion grid every N steps (0 = only at the end)
NUM_GPUS      = 1             # >1: torchrun DDP on the visible GPUs
TRAIN_GPU     = "auto"        # "auto" = the GPU with most free memory (when NUM_GPUS = 1)
MIN_FREE_GB   = 12
RESTART       = False         # True: delete the run folder and start from scratch (default: resume)

# ---- optional upload of the result to a Hugging Face model repo (needs an HF_TOKEN pod env variable)
UPLOAD_REPO   = ""            # e.g. "your-name/qwen-emotion-adapter-v1"; "" = no upload
# ============================================================================
if SMOKE_TEST:
    WORK_DIR = WORK_DIR.rstrip("/") + "_smoke"
    MAX_CLIPS, STEPS, WARMUP, BATCH = 240, 1500, 100, 16
    EVAL_EVERY, GRID_EVERY = 250, 0
    UPLOAD_REPO = ""
    print(f"SMOKE TEST: {MAX_CLIPS} clips, {STEPS} steps, batch {BATCH}, outputs in {WORK_DIR} (no upload).")
print("Configuration loaded. Next: run the helper cell.")
'''),
("code", COMMON_HELPERS),
("code", GPU_CELL),
("code", PROJECT_CELL.replace("NEED_FILES", repr([
    "scripts/env.sh", "scripts/setup_env.sh", "scripts/prepare_student.sh",
    "src/niloys/qwen_avatar/emotion.py", "src/niloys/qwen_avatar/emotion_data.py",
    "src/niloys/qwen_avatar/train_emotion.py", "src/niloys/qwen_avatar/emotion_preview.py",
    "src/niloys/qwen_avatar/test_emotion.py", "src/niloys/qwen_avatar/diagnose_emotion.py",
    "src/niloys/qwen_avatar/reselect_emotion.py",
    "src/niloys/qwen_avatar/inspect_emotion_dims.py",
    "src/niloys/qwen_avatar/engine.py",
    "src/niloys/student/model.py", "tools/test_question.wav"]))),
("code", ENV_CELL),
("code", WEIGHTS_CELL.replace("EXTRA_ASSETS\n", "")),
("code", r'''
header("Section 5 · Emotion dataset")
if EMOTION_DATASET_DIR is None:
    for _c in ["/workspace/emotion_dataset", "/workspace/speech2avatar/emotion_dataset",
               "/workspace/dataset/emotion_dataset", str(WORK / "emotion_dataset")]:
        if (Path(_c) / "motion").is_dir():
            EMOTION_DATASET_DIR = _c
            break
DS = Path(EMOTION_DATASET_DIR or "/workspace/emotion_dataset")
if not (DS / "motion").is_dir():
    fail(f"No emotion dataset at {DS} (needs motion/ and videos_512/ or wav/). Upload it, or set "
         "EMOTION_DATASET_DIR in Section 0.")
motions = sorted((DS / "motion").glob("*.pt"))
src_dirs = {d: len(list((DS / d).glob("*.*"))) for d in ("videos_512", "videos", "wav", "wavs", "raw_audio",
                                                      "audio_wav", "audio") if (DS / d).is_dir()}
EMO = {"neutral": 0, "happy": 1, "sad": 2, "angry": 3, "surprise": 4, "surprised": 4, "disgust": 5,
       "disgusted": 5, "happiness": 1, "sadness": 2, "anger": 3, "neutrality": 0}
cnt, unknown = {}, 0
for p in motions:
    e = next((EMO[t] for t in p.stem.lower().split("_") if t in EMO), None)
    if e is None:
        unknown += 1
    else:
        cnt[e] = cnt.get(e, 0) + 1
names = ["neutral", "happy", "sad", "angry", "surprise", "disgust"]
ok(f"{DS}: {len(motions)} motion files; audio sources {src_dirs}")
info("clips per emotion: " + ", ".join(f"{names[e]}={cnt.get(e, 0)}" for e in range(6))
     + (f" | {unknown} without an emotion word (skipped)" if unknown else ""))
if not any(k in src_dirs for k in ("videos_512", "videos", "wav", "wavs", "raw_audio", "audio_wav")):
    warn("No raw audio folder found (videos_512/*.mp4 with audio, or wav/). audio/*.npy are wav2vec features "
         "and cannot drive the Qwen adapter (it needs the raw waveform for Mimi).")
if cnt.get(0, 0) == 0:
    fail("No neutral clips: retargeting and the expression offsets need each speaker's neutral clips.")
TEST = Path(TEST_WAV) if TEST_WAV else PROJECT / "tools" / "test_question.wav"
(ok if TEST.exists() else warn)(f"Test audio for the grids: {TEST}")
'''),
("markdown", r'''
## 6 · Runtime equivalence test on this GPU (≈ 30 s)
Checks on the **real** base adapter and the **CUDA-graph sampler the service runs**: an untrained emotion model is
bit-equivalent to the original adapter, training forward == runtime step, graph == eager, live label switching works,
merged LoRA == unmerged. Nothing is trained here.
'''),
("code", r'''
header("Section 6 · Emotion runtime test (real adapter, CUDA graph)")
rc, out = psh(f'"$PY" -m qwen_avatar.test_emotion --base {shlex.quote(str(ADAPTER))} --device cuda', check=False)
if rc != 0:
    fail("The emotion runtime test failed (output above): do not train before this passes.")
ok("Emotion model is runtime-equivalent on this GPU.")
'''),
("markdown", r'''
## 7 · Prepare the training data (resumable)
Re-encodes every clip's raw audio with the exact runtime Mimi path (all augmentation variants of the base adapter),
retargets the motion into the avatar's space (same-speaker neutral statistics) and computes the expression offsets.
'''),
("code", r'''
header("Section 7 · Emotion data -> Qwen features")
DATA = WORK / "data"
cmd = (f'"$PY" -u -m qwen_avatar.emotion_data --dataset {shlex.quote(str(DS))} --out {shlex.quote(str(DATA))} '
       f'--base {shlex.quote(str(ADAPTER))} --mimi "$W/mimi.safetensors" --device cuda '
       f'--retarget {RETARGET} --n_aug {N_AUG} --val_pct {VAL_PCT} --max_clips {MAX_CLIPS}')
t0 = time.time()
psh(cmd)
idx = json.loads((DATA / "index.json").read_text())
nval = sum(c["val"] for c in idx["clips"])
ok(f"{len(idx['clips'])} clips ready ({nval} held out) in {(time.time() - t0) / 60:.1f} min: {idx['counts']}")
info(f"variants {idx['spec']['variants']} | retarget {idx['retarget']['mode']} with "
     f"{len(idx['retarget']['speakers'])} speakers' neutral stats")
info("expression-offset consistency (cos of clips to their emotion's mean; > 0.5 = a clear expression): "
     + json.dumps({k: round(v, 2) for k, v in idx["offsets"]["consistency"].items()}))
'''),
("markdown", "## 8 · Train (background, resumable)"),
("code", r'''
header("Section 8 · Start the emotion LoRA training")
RUN = WORK / "runs" / RUN_NAME
if RESTART and RUN.exists() and not job_running("train_emotion"):
    shutil.rmtree(RUN)
    info(f"RESTART: removed {RUN}")
RUN.mkdir(parents=True, exist_ok=True)
args = (f"--data {shlex.quote(str(DATA))} --base {shlex.quote(str(ADAPTER))} --out {shlex.quote(str(RUN))} "
        f"--steps {STEPS} --warmup {WARMUP} --batch {BATCH} --crop {CROP} --rank {LORA_RANK} --alpha {LORA_ALPHA} "
        + ("--freeze_res_head " if FREEZE_RES_HEAD else "") +
        f"--lr {LR} --lr_emotion {LR_EMOTION} --cfg_drop {CFG_DROP} --target {TARGET} --slow_win {SLOW_WIN} "
        f"--p_swap {P_SWAP} --w_swap {W_SWAP} "
        f"--w_expr {W_EXPR} --p_neutral_ctx {P_NEUTRAL_CTX} --w_preserve {W_PRESERVE} "
        f"--balance_power {BALANCE_POWER} --default_cfg {DEFAULT_CFG} "
        f"--motion_clamp {MOTION_CLAMP} --select_by {SELECT_BY} "
        f"--early_stop {EARLY_STOP} --default_offset {DEFAULT_OFFSET} --eval_every {EVAL_EVERY} "
        f"--ckpt_every {EVAL_EVERY} --grid_every {GRID_EVERY} --test_wav {shlex.quote(str(TEST))} "
        f'--renderer "$W/renderer_narrow.pt" --mimi "$W/mimi.safetensors" --device cuda')
if int(NUM_GPUS) > 1:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    launcher = f'"$PY" -m torch.distributed.run --standalone --nproc_per_node {int(NUM_GPUS)} -m qwen_avatar.train_emotion'
else:
    launcher = '"$PY" -u -m qwen_avatar.train_emotion'
if (RUN / "emotion_adapter.pt").exists() and not job_running("train_emotion"):
    pk_step = last_match(RUN / "train.log", r"done in")
    ok(f"Training already finished: {pk_step}. (RESTART = True or a new RUN_NAME to train again.)")
else:
    job_start("train_emotion", f"{launcher} {args}")
'''),
("code", r'''
header("Section 8b · Monitor (re-run any time)")
RUN = WORK / "runs" / RUN_NAME
print("status:", "RUNNING" if job_running("train_emotion") else f"not running (exit code {job_exit_code('train_emotion')})")
print(log_tail(RUN / "train.log", 14))
ev = last_match(RUN / "train.log", r"eval step")
pr = last_match(RUN / "train.log", r"expression probe")
if ev:
    print("\nlast evaluation:\n  " + ev.split("[emotion] ", 1)[-1] + ("\n  " + pr.split("[emotion] ", 1)[-1] if pr else ""))
    print("  probe: cos = direction of the motion an emotion label adds on NEUTRAL audio vs the data's expression\n"
          "         (-> 1 is good), strength = its size relative to the data (~0.5-1.5 is good).\n"
          "  ood_*: the same on the TEST voice (the streaming pipeline's voice) with stability +\n"
          "         lip-sync gates; score = the checkpoint-selection score (higher is better).")
grids = sorted((RUN / "grids").glob("*.mp4"), key=lambda p: p.stat().st_mtime) if (RUN / "grids").exists() else []
if grids:
    print(f"\nnewest grid: {grids[-1].name}  (panels: neutral happy sad / angry surprise disgust, same audio)")
    show_video(grids[-1])
'''),
("code", r'''
header("Section 8c · Wait for the training to finish (interrupt = keep it running)")
RUN = WORK / "runs" / RUN_NAME
rc = job_wait("train_emotion", progress=lambda: (last_match(RUN / "train.log", r"step \d+/\d+") or "")
              .split("[emotion] ", 1)[-1][:160])
if rc is not None:
    print(log_tail(RUN / "train.log", 8))
    if rc != 0 or not (RUN / "emotion_adapter.pt").exists():
        print(log_tail(LOGS / "train_emotion.log", 40))
        fail(f"Training ended with exit code {rc} (log above). Re-run Section 8 to resume.")
    ok(f"Training finished: {RUN / 'emotion_adapter.pt'}")
'''),
("markdown", r'''
## 9 · Evaluate the trained adapter (with the stability gate)
The pack is loaded exactly like the service loads it (LoRA merged, CUDA graph). Then, in order:

1. **Re-select** (`qwen_avatar.reselect_emotion`): re-scores every per-evaluation pack with the current
   metrics (runtime-visible steps + raw-motion stability) and applies the winner. Instant for a freshly
   trained run; re-evaluates packs trained before a metrics fix.
2. **Runtime test** (`test_emotion`): architecture + the stability gate on the TEST voice -- every emotion at
   guidance 1.0 / default / 2.0 must keep its RAW motion (after the service's `motion_gain`) within the
   renderer-safe range (the original adapter's raw maximum + 2x the largest expression offset; a conservative
   proxy for the renderer's training distribution) and keep its lip-sync. A pack that fails here would break
   the video at runtime (frames disappear) and **must not be exported**.
3. **Diagnose** (`diagnose_emotion`): the same free-runs plus what the renderer receives and produces
   (raw motion range, flat / black / white frame counts), for the base adapter and every emotion. It runs even
   when the runtime test fails, so a failing pack still produces its renderer evidence.
4. **2×3 grids** on the test audio at guidance 1.0 / 1.5 / 2.0. **Judge:** every panel speaks in sync;
   the labels differ visibly (brows, eyes, mouth corners); `none` (not shown) is the original avatar.
   If expressions are weak, use a higher `EMOTION_CFG` at runtime (or `EMOTION_OFFSET` 0.3-0.6) before retraining.
'''),
("code", r'''
header("Section 9 · Evaluate")
RUN = WORK / "runs" / RUN_NAME
PACK = RUN / "emotion_adapter.pt"
if not PACK.exists():
    fail("No emotion_adapter.pt yet: finish Section 8.")
if RESELECT_PACKS:
    rc, out = psh(f'"$PY" -m qwen_avatar.reselect_emotion --base {shlex.quote(str(ADAPTER))} '
                  f'--run {shlex.quote(str(RUN))} --test_wav {shlex.quote(str(TEST))} '
                  f'--mimi "$W/mimi.safetensors" --device cuda --apply --apply_clamp {MOTION_CLAMP:g}',
                  check=False)
    if rc == 0:
        ok("Re-selection: the best pack by the current metrics is applied (see the table above).")
    elif rc == 2:
        warn("Re-selection: NO pack passed the stability gate -- the exported pack is the last one, "
             "for diagnosis only. Do NOT stream it.")
    else:
        fail("qwen_avatar.reselect_emotion failed (see the output above).")
_gate_ok = True
rc, out = psh(f'"$PY" -m qwen_avatar.test_emotion --base {shlex.quote(str(ADAPTER))} '
              f'--emotion {shlex.quote(str(PACK))} --device cuda '
              f'--wav {shlex.quote(str(TEST))} --mimi "$W/mimi.safetensors"', check=False)
if rc != 0:
    _gate_ok = False
    _m = ("The trained pack failed the runtime/stability test (output above): raw motion leaves the "
          "renderer-safe range, or lip-sync / expression size is wrong. Do NOT stream it. Check the "
          f"per-evaluation packs in {RUN}/packs (an earlier step may pass), or retrain.")
    warn(_m)          # diagnose still runs below -- its raw-range / flat-frame evidence is needed
rc, out = psh(f'"$PY" -m qwen_avatar.diagnose_emotion --base {shlex.quote(str(ADAPTER))} '
              f'--emotion {shlex.quote(str(PACK))} --renderer "$W/renderer_narrow.pt" '
              f'--mimi "$W/mimi.safetensors" --wav {shlex.quote(str(TEST))} --device cuda', check=False)
if rc != 0:
    _gate_ok = False
    warn("diagnose_emotion found an unstable run (output above): do NOT export or stream this pack.")
if not _gate_ok:
    if SMOKE_TEST:
        warn("Stability gate FAILED -- the exported pack is diagnosis-only. Smoke mode continues to "
             "check the export mechanics; the REAL run refuses to export.")
    else:
        fail("Stability gate FAILED (runtime test and/or diagnose above): this pack must not be exported.")
else:
    ok("Stability gate passed: raw motion within the renderer-safe range, lip-sync preserved.")
    info("Runtime clamp: the service applies the pack's motion clamp. If diagnose reports the clamp is "
         "CLIPPING the expression, run it with --emotion_clamp <recommended value> (0 = off).")
# Which motion DIMENSIONS does the label move, and does this renderer draw them? This is the check to
# run when the panels still look alike: the emotion can change many pixels with a low-amplitude,
# whole-frame change (invisible as an expression) while a small change on the brows would be obvious.
psh(f'"$PY" -m qwen_avatar.inspect_emotion_dims --base {shlex.quote(str(ADAPTER))} '
    f'--emotion {shlex.quote(str(PACK))} --renderer "$W/renderer_narrow.pt" '
    f'--mimi "$W/mimi.safetensors" --wav {shlex.quote(str(TEST))} --device cuda'
    + (f' --cfgs {AMP_SWEEP_CFGS}' if AMP_SWEEP_CFGS else ''), quiet=False)
EVAL_DIR = RUN / "final_grids"
# quiet=False: each render prints its per-panel line with max|motion| / raw|max| / clipped=%,
# which is the evidence for whether the clamp is cutting the expression.
psh(f'"$PY" -m qwen_avatar.emotion_preview --base {shlex.quote(str(ADAPTER))} --emotion {shlex.quote(str(PACK))} '
    f'--renderer "$W/renderer_narrow.pt" --mimi "$W/mimi.safetensors" --wav {shlex.quote(str(TEST))} '
    f'--out {shlex.quote(str(EVAL_DIR))} --cfg {DEFAULT_CFG} --clamp {PREVIEW_CLAMP:g}', quiet=False)
for cfg in (1.0, 2.0):
    psh(f'"$PY" -m qwen_avatar.emotion_preview --base {shlex.quote(str(ADAPTER))} --emotion {shlex.quote(str(PACK))} '
        f'--renderer "$W/renderer_narrow.pt" --mimi "$W/mimi.safetensors" --wav {shlex.quote(str(TEST))} '
        f'--out {shlex.quote(str(EVAL_DIR))} --cfg {cfg} --clamp {PREVIEW_CLAMP:g}', quiet=False)
if PREVIEW_OFFSET:
    # additive data-driven peak offset (PersonaPlex emotion_offset_scale): the renderer lever that
    # makes brows / eyes move even when the distilled renderer barely responds to the model motion.
    psh(f'"$PY" -m qwen_avatar.emotion_preview --base {shlex.quote(str(ADAPTER))} --emotion {shlex.quote(str(PACK))} '
        f'--renderer "$W/renderer_narrow.pt" --mimi "$W/mimi.safetensors" --wav {shlex.quote(str(TEST))} '
        f'--out {shlex.quote(str(EVAL_DIR))} --cfg {DEFAULT_CFG} --offset {PREVIEW_OFFSET:g} --clamp {PREVIEW_CLAMP:g}',
        quiet=False)
    info(f"An extra grid renders the additive peak offset x{PREVIEW_OFFSET:g} (the offset* file). If its brows / "
         "eyes move clearly while the model-alone grid does not, the emotion motion is fine and the RENDERER is "
         "the bottleneck -> notebook 06 (or run the service with AVATAR_EMOTION_OFFSET).")
if AMP_SWEEP_CFGS or AMP_SWEEP_OFFSETS:
    _cfgs = AMP_SWEEP_CFGS or f"{DEFAULT_CFG:g}"
    _offs = AMP_SWEEP_OFFSETS or "0"
    info(f"Amplitude sweep (clamp OFF): cfg [{_cfgs}] x offset [{_offs}] -> {EVAL_DIR / 'amp'}. If one of "
         "them shows a RECOGNISABLE expression and stays natural, amplitude (cfg / offset) can ship it and "
         "nothing needs retraining. If they only become a stronger whole-frame shimmer, the renderer is the "
         "limit and notebook 06 is the fix.")
    psh(f'"$PY" -m qwen_avatar.emotion_preview --base {shlex.quote(str(ADAPTER))} --emotion {shlex.quote(str(PACK))} '
        f'--renderer "$W/renderer_narrow.pt" --mimi "$W/mimi.safetensors" --wav {shlex.quote(str(TEST))} '
        f'--out {shlex.quote(str(EVAL_DIR / "amp"))} --cfg {_cfgs} --offset {_offs} --clamp 0 --seconds 8',
        quiet=False)
    for p in sorted((EVAL_DIR / "amp").glob("*.mp4")):
        print(p.name)
        show_video(p)
info("Renderer: weights/renderer_narrow.pt (the ORIGINAL runtime renderer). Brows / forehead can look weak with it:")
info("notebook 06 re-distils the renderer over emotional motion.")
for p in sorted(EVAL_DIR.glob("*.mp4")):
    print(p.name)
    show_video(p)
'''),
("markdown", "## 10 · Export (and optional upload)"),
("code", r'''
header("Section 10 · Export")
RUN = WORK / "runs" / RUN_NAME
PACK = RUN / "emotion_adapter.pt"
EXPORT = WORK / "export"
EXPORT.mkdir(parents=True, exist_ok=True)
dst = EXPORT / f"emotion_adapter_{RUN_NAME}.pt"
shutil.copyfile(PACK, dst)
info_json = json.loads((RUN / "emotion_info.json").read_text()) if (RUN / "emotion_info.json").exists() else {}
meta = {"file": dst.name, "sha256": sha256(dst), "base_adapter": str(ADAPTER), "base_sha256": ADAPTER_SHA,
        "run": str(RUN), "step": info_json.get("step"), "eval": info_json.get("eval")}
(EXPORT / f"emotion_adapter_{RUN_NAME}.json").write_text(json.dumps(meta, indent=1, default=str))
ok(f"{dst}  ({dst.stat().st_size / 1e6:.1f} MB, sha256 {meta['sha256'][:16]}…)")
if UPLOAD_REPO:
    if not os.environ.get("HF_TOKEN"):
        warn("UPLOAD_REPO is set but there is no HF_TOKEN pod environment variable: not uploaded.")
    else:
        up = (f'"$PY" -c "import os,sys; from huggingface_hub import HfApi; a=HfApi(token=os.environ[\'HF_TOKEN\']); '
              f'a.create_repo(sys.argv[1], exist_ok=True, private=True); '
              f'[a.upload_file(path_or_fileobj=f, path_in_repo=os.path.basename(f), repo_id=sys.argv[1]) for f in sys.argv[2:]]" '
              f'{shlex.quote(UPLOAD_REPO)} {shlex.quote(str(dst))} {shlex.quote(str(EXPORT / f"emotion_adapter_{RUN_NAME}.json"))}')
        psh(up, keep_token=True, quiet=True)
        ok(f"Uploaded to https://huggingface.co/{UPLOAD_REPO} (private) as {dst.name}")
if SMOKE_TEST:
    if _gate_ok:
        ok("SMOKE TEST PASSED: data, training, runtime test, grids and export work on this pod.")
        print(f"""
Next:
  * optional: notebook 06 with SMOKE_TEST = True (it uses this smoke pack from {WORK})
  * then set SMOKE_TEST = False in Section 0 and run this notebook again for the real training.
    This smoke pack ({dst.name}) is trained for {STEPS} steps only: do not stream with it.
""")
    else:
        warn("SMOKE TEST COMPLETED (data, training and export mechanics work), but the stability "
             "gate did NOT pass: the exported pack is NOT streamable. Check the per-evaluation "
             "packs with qwen_avatar.reselect_emotion / diagnose_emotion, or retrain.")
else:
    print(f"""
Next:
  1. notebooks/06_train_emotion_renderer.ipynb  (EMOTION_PACK = "{dst}")
  2. notebooks/04_stream_fast.ipynb  with  USE_EMOTION = True,  EMOTION_PACK_PATH = "{dst}"
     (and EMOTION_RENDERER_PATH from notebook 06; without it the original renderer is used)
""")
'''),
]
