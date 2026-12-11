from .shared import *  # noqa

# ====================================================================== notebook 06

NB06 = [
("markdown", r'''
# 06 · Emotion-aware avatar renderer

The Qwen service draws frames with the **DistilledRenderer** (`weights/renderer_narrow.pt`: 32-d motion + blink phase →
a low-res residual on a constant image of the avatar), not with IMTalker's IMTRenderer. It was distilled on the
original adapter's near-neutral talking motion, so **brow raises / furrows, squints, wide eyes** of the emotion
adapter (notebook 05) are outside what it learned. This notebook follows the PersonaPlex renderer approach and adds the
Qwen-specific step:

**Stage A — avatar fine-tune of the IMTalker renderer (the existing `train_renderer_avatar.ipynb` recipe, optional).**
`src/imtalker/renderer/train_renderer_avatar.py` (ported unchanged; reference = this avatar's `ref.jpeg`): trains
exactly the inference path `adapt → latent_token_decoder → decode`, motion encoder frozen (all motion latents stay
valid), face loss = eyes + mouth + **brows / glabella / forehead**, L1 + VGG + PatchGAN, EMA. Needs the dataset's
`videos_512/` frames. Result: `renderer_avatar_ft.ckpt` (a better teacher for sad / angry / disgust brows).

**Stage B — re-distil the runtime renderer over emotional motion (new for Qwen).**
`qwen_avatar.train_emotion_renderer`: teacher = IMTRenderer (stage A's, else the original `renderer.ckpt`) on
`ref.jpeg` with the blink composite; student = DistilledRenderer initialised from `renderer_narrow.pt` (same size,
same speed, same file format); motions = retargeted emotion data + the trained emotion adapter at guidance 1-2.5 +
the original adapter (keeps today's quality); PersonaPlex losses (L1 + 10·VGG + 100·face-VGG, face incl. brows);
EMA; best by held-out PSNR. Result: `renderer_emotion.pt` → notebook 04 `EMOTION_RENDERER_PATH`.

**Pod:** one GPU ≥ 24 GB free (stop Aiden first). **Time:** stage A ≈ 2-4 h (30k steps; frames ≈ 30 min),
stage B ≈ 1-2 h (20k steps). Needs notebook 05's `data/` and `emotion_adapter.pt`.

**Smoke test first (recommended):** set `SMOKE_TEST = True` in Section 0 and run all cells (~20-30 min, separate
`WORK_DIR_smoke` folder, no upload; uses notebook 05's smoke outputs if you ran its smoke test, else the real ones).
When it ends with *SMOKE TEST PASSED*, set it back to `False` and run all cells again.
'''),
("markdown", "## 0 · Configuration"),
("code", r'''
# ============================ USER CONFIGURATION ============================
# ---- SMOKE TEST: run the WHOLE notebook end to end in ~20-30 min to check pod, assets and code first.
#      True  = stage A on 60 clips x 200 steps, stage B 200 steps on a small motion bank, outputs in
#              WORK_DIR + "_smoke" (real results untouched, no upload; the renderer is only for checking).
#              Inputs: notebook 05's smoke data/pack if present, else its real ones.
#      Afterwards set False and run all cells again for the real training.
SMOKE_TEST = False

PROJECT_URL    = "https://github.com/MoshiHead/qwen-avatar-streaming-v2-emotion-v1.git"
PROJECT_BRANCH = ""
PROJECT_DIR    = "/workspace/new-qwen-motion-adapter-ready"   # shared with notebooks 04 / 05

ADAPTER_REPO     = "Darknsu/qwen-motion-adapter-v1"           # the base adapter (as notebook 04 / 05)
ADAPTER_FILE     = "final.pt"
ADAPTER_REVISION = ""
ADAPTER_SHA256   = "91a3ddb294c190702f2b9b1e78c368b7fdc5d869b308351fbd450e11f5016637"
BASE_ADAPTER_PATH = ""

WORK_DIR      = "/workspace/qwen_emotion"                     # notebook 05's work folder
EMOTION_DATA  = None          # None = WORK_DIR/data (notebook 05, Section 7)
EMOTION_PACK  = None          # None = newest WORK_DIR/export/emotion_adapter_*.pt (notebook 05, Section 10)
EMOTION_DATASET_DIR = None    # the raw emotion dataset (stage A needs its videos_512/); None = auto
TEST_WAV      = None          # None = tools/test_question.wav

# ---- stage A: IMTalker renderer avatar fine-tune (PersonaPlex RENDERER_FT_V1)
RUN_STAGE_A        = True     # False: distil from the original renderer.ckpt
STAGE_A_STEPS      = 30000
STAGE_A_BATCH      = 4
STAGE_A_LR         = 2e-5
UPPER_FACE_WEIGHT  = 1.5
FRAME_STRIDE       = 8
STAGE_A_WORKERS    = 6
STAGE_A_CLIPS      = 0        # 0 = every video; N = N clips evenly spread over speakers / emotions
STAGE_A_VAL_EVERY  = 40       # every N-th clip is held out
STAGE_A_EVAL_EVERY = 2000

# ---- stage B: runtime renderer distillation
STAGE_B_STEPS  = 20000
STAGE_B_WARMUP = 300
STAGE_B_BATCH  = 8
STAGE_B_LR     = 1e-4
GEN_CLIPS      = 600          # clips run through the emotion adapter for the motion bank (0 = all)
VAL_FRAMES     = 96           # fixed held-out frames for PSNR
BLINK_MODE     = "delta"      # "delta": blink added on top of the emotional eyes | "replace": the original composite
GEN_CFGS       = "1.0,1.5,2.0,2.5"   # guidance values of the emotion adapter in the motion bank
EVAL_EVERY_B   = 1000

TRAIN_GPU   = "auto"
MIN_FREE_GB = 20
UPLOAD_REPO = ""              # optional HF model repo for renderer_emotion.pt (needs HF_TOKEN env variable)
# ============================================================================
SRC_WORK_DIR = WORK_DIR                                        # where notebook 05's real outputs are
if SMOKE_TEST:
    WORK_DIR = WORK_DIR.rstrip("/") + "_smoke"
    STAGE_A_STEPS, STAGE_A_CLIPS, STAGE_A_VAL_EVERY, STAGE_A_EVAL_EVERY = 200, 60, 10, 100
    STAGE_B_STEPS, STAGE_B_WARMUP, EVAL_EVERY_B, GEN_CLIPS, VAL_FRAMES = 200, 20, 100, 40, 48
    UPLOAD_REPO = ""
    print(f"SMOKE TEST: stage A {STAGE_A_CLIPS} clips x {STAGE_A_STEPS} steps, stage B {STAGE_B_STEPS} steps; "
          f"outputs in {WORK_DIR} (no upload).")
print("Configuration loaded. Next: run the helper cell.")
'''),
("code", COMMON_HELPERS),
("code", GPU_CELL),
("code", PROJECT_CELL.replace("NEED_FILES", repr([
    "scripts/env.sh", "scripts/setup_env.sh", "scripts/prepare_student.sh", "scripts/prepare_emotion.sh",
    "src/niloys/qwen_avatar/train_emotion_renderer.py", "src/niloys/qwen_avatar/emotion.py",
    "src/niloys/qwen_avatar/emotion_preview.py", "src/niloys/qwen_avatar/service.py",
    "src/niloys/qwen_avatar/check_service.py",
    "src/imtalker/renderer/train_renderer_avatar.py", "src/imtalker/renderer/prepare_renderer_data.py",
    "src/imtalker/renderer/models.py", "src/imtalker/renderer/vgg19_mask.py",
    "src/niloys/student/renderer.py", "tools/test_question.wav"]))),
("code", ENV_CELL),
("code", WEIGHTS_CELL.replace("EXTRA_ASSETS\n", r'''psh("bash scripts/prepare_emotion.sh --landmarks", quiet=True)
for f in ("ref.jpeg", "blink_motion.pt", "renderer.ckpt"):
    if not (PROJECT / "weights" / f).exists():
        fail(f"weights/{f} missing after scripts/prepare_emotion.sh")
ok("weights/ref.jpeg (the avatar), blink_motion.pt, renderer.ckpt (IMTalker teacher) present; face-alignment installed")
''')),
("code", r'''
header("Section 5 · Inputs from notebook 05")
SRC_WORKS = [WORK] + ([Path(SRC_WORK_DIR)] if Path(SRC_WORK_DIR) != WORK else [])   # smoke: own, then real
if EMOTION_DATA:
    DATA = Path(EMOTION_DATA)
else:
    DATA = next((w / "data" for w in SRC_WORKS if (w / "data" / "index.json").exists()), WORK / "data")
if not (DATA / "index.json").exists():
    fail(f"No prepared emotion data at {DATA}: run notebook 05 (Section 7) first.")
if EMOTION_PACK:
    PACK = Path(EMOTION_PACK)
else:
    PACK = None
    for w in SRC_WORKS:
        cands = sorted((w / "export").glob("emotion_adapter_*.pt"), key=lambda p: p.stat().st_mtime) \
            if (w / "export").is_dir() else []
        if cands:
            PACK = cands[-1]
            break
if PACK is None or not PACK.exists():
    fail("No emotion adapter: run notebook 05 to the end (Section 10), or set EMOTION_PACK.")
rc, out = psh(f'"$PY" -c "import torch,sys,json; p=torch.load(sys.argv[1],map_location=\'cpu\',weights_only=False); '
              f'print(\'PACK \'+json.dumps({{\'type\':p.get(\'type\'),\'step\':p.get(\'step\'),\'base\':p[\'base\'].get(\'sha256\')}}))" '
              f'{shlex.quote(str(PACK))}', quiet=True)
meta = json.loads(next(l for l in out.splitlines() if l.startswith("PACK "))[5:])
if meta["type"] != "qwen_avatar_emotion_adapter":
    fail(f"{PACK} is not an emotion adapter pack")
if meta["base"] and meta["base"] != ADAPTER_SHA:
    warn("This emotion adapter was trained on a different base adapter than the one configured here.")
ok(f"Emotion data {DATA} | emotion adapter {PACK.name} (step {meta['step']})")
if EMOTION_DATASET_DIR is None:
    for _c in ["/workspace/emotion_dataset", "/workspace/speech2avatar/emotion_dataset", "/workspace/dataset/emotion_dataset"]:
        if (Path(_c) / "videos_512").is_dir():
            EMOTION_DATASET_DIR = _c
            break
VIDEOS = Path(EMOTION_DATASET_DIR) / "videos_512" if EMOTION_DATASET_DIR else None
if RUN_STAGE_A and (VIDEOS is None or not VIDEOS.is_dir()):
    warn("No videos_512/ found: stage A (needs the video frames) is skipped; stage B distils from renderer.ckpt.")
    RUN_STAGE_A = False
TEST = Path(TEST_WAV) if TEST_WAV else PROJECT / "tools" / "test_question.wav"
'''),
("markdown", r'''
## Stage A · IMTalker renderer avatar fine-tune (PersonaPlex recipe)
A1 extracts frames + 68-point landmarks from `videos_512` (resumable), A2 trains in the background (resumes from
`checkpoints/last.pt`), A3 compares original vs fine-tuned on held-out clips (per-region error, images).
'''),
("code", r'''
header("Stage A1 · Frames + landmarks")
FT_DATA = WORK / "renderer_ft_data"
FT_EXP = WORK / "renderer_ft"
if not RUN_STAGE_A:
    info("RUN_STAGE_A = False: skipped.")
else:
    psh(f'"$PY" -u src/imtalker/renderer/prepare_renderer_data.py --videos_dir {shlex.quote(str(VIDEOS))} '
        f'--out_dir {shlex.quote(str(FT_DATA))} --stride {FRAME_STRIDE} --val_every {STAGE_A_VAL_EVERY} '
        f'--limit {STAGE_A_CLIPS} --device cuda')
    ok(f"Frames ready in {FT_DATA}")
'''),
("code", r'''
header("Stage A2 · Fine-tune the IMTalker renderer (background)")
if not RUN_STAGE_A:
    info("RUN_STAGE_A = False: skipped.")
elif (FT_EXP / "renderer_avatar_ft.ckpt").exists() and not job_running("renderer_ft") and \
        last_match(FT_EXP / "train_log.txt", rf"step={STAGE_A_STEPS:07d}"):
    ok(f"Stage A already finished: {FT_EXP / 'renderer_avatar_ft.ckpt'}")
else:
    FT_EXP.mkdir(parents=True, exist_ok=True)
    job_start("renderer_ft",
              f'"$PY" -u src/imtalker/renderer/train_renderer_avatar.py --data_dir {shlex.quote(str(FT_DATA))} '
              f'--renderer_ckpt "$W/renderer.ckpt" --test_ref "$W/ref.jpeg" --exp_dir {shlex.quote(str(FT_EXP))} '
              f'--steps {STAGE_A_STEPS} --batch_size {STAGE_A_BATCH} --lr {STAGE_A_LR} --lr_disc {STAGE_A_LR} '
              f'--gan_weight 0.1 --upper_face_weight {UPPER_FACE_WEIGHT} --p_test_ref 0.5 --p_emotional 0.75 '
              f'--gan_start {min(1000, STAGE_A_STEPS // 2)} --eval_every {STAGE_A_EVAL_EVERY} '
              f'--save_every {STAGE_A_EVAL_EVERY} --num_workers {STAGE_A_WORKERS}')
'''),
("code", r'''
header("Stage A2b · Monitor / wait (interrupt = keep it running)")
if RUN_STAGE_A:
    rc = job_wait("renderer_ft", progress=lambda: (last_match(FT_EXP / "train_log.txt", r"step=") or "")[:150],
                  every=120)
    print(log_tail(LOGS / "renderer_ft.log", 25))
    evals = sorted(p for p in (FT_EXP / "eval").glob("step_*.png") if not p.stem.endswith("_testref")) \
        if (FT_EXP / "eval").exists() else []
    if evals:
        print(f"newest evaluation: {evals[-1].name} (columns: ground truth | renderer)")
        show_image(evals[-1])
    if rc not in (None, 0) or (rc == 0 and not (FT_EXP / "renderer_avatar_ft.ckpt").exists()):
        fail(f"Stage A ended with exit code {rc} (log above). Re-run A2 to resume, or set RUN_STAGE_A = False.")
'''),
("code", r'''
header("Stage A3 · Original vs fine-tuned IMTalker renderer (held-out clips)")
FT_CKPT = FT_EXP / "renderer_avatar_ft.ckpt"
if not RUN_STAGE_A or not FT_CKPT.exists():
    info("No fine-tuned renderer: skipped.")
else:
    psh(f'"$PY" src/imtalker/renderer/train_renderer_avatar.py --data_dir {shlex.quote(str(FT_DATA))} '
        f'--renderer_ckpt "$W/renderer.ckpt" --exp_dir {shlex.quote(str(FT_EXP))} --eval_only 1 '
        f'--load_gen {shlex.quote(str(FT_CKPT))} --eval_name compare_original_vs_ft --max_eval_clips 3 '
        f'--test_ref "$W/ref.jpeg"')
    for n in ("compare_original_vs_ft.png", "compare_original_vs_ft_testref.png"):
        print(n, "(columns: ground truth | original | fine-tuned)" if "testref" not in n else
              "(the same targets on THIS avatar: original | fine-tuned)")
        show_image(FT_EXP / "eval" / n)
    info("Judge: brows/forehead error of sad / angry / disgust should drop clearly (>= 25 %) while eyes / mouth / full")
    info("do not get worse. Otherwise set USE_FT_TEACHER = False below (stage B then uses renderer.ckpt).")
'''),
("markdown", r'''
## Stage B · Distil the runtime renderer over emotional motion
B1 builds the motion bank and trains in the background (resumes from `latest_state.pt`). The first evaluation is the
**original `renderer_narrow.pt`** against the teacher (baseline); the log then shows PSNR per motion source
(`data` = dataset expressions, `emotion_gen` = what the emotion adapter emits, `base` = the original avatar).
'''),
("code", r'''
header("Stage B1 · Start the runtime renderer distillation")
USE_FT_TEACHER = True          # False: distil from the original IMTalker renderer.ckpt
TEACHER = (FT_EXP / "renderer_avatar_ft.ckpt") if (RUN_STAGE_A and USE_FT_TEACHER and
                                                    (WORK / "renderer_ft" / "renderer_avatar_ft.ckpt").exists()) \
    else PROJECT / "weights" / "renderer.ckpt"
RB = WORK / "renderer_emotion"
info(f"teacher: {TEACHER}")
if (RB / "renderer_emotion.pt").exists() and not job_running("renderer_emotion"):
    ok(f"Stage B already finished: {RB / 'renderer_emotion.pt'} (delete the folder to train again).")
else:
    RB.mkdir(parents=True, exist_ok=True)
    job_start("renderer_emotion",
              f'"$PY" -u -m qwen_avatar.train_emotion_renderer --emotion_data {shlex.quote(str(DATA))} '
              f'--base {shlex.quote(str(ADAPTER))} --emotion_pack {shlex.quote(str(PACK))} '
              f'--init "$W/renderer_narrow.pt" --teacher {shlex.quote(str(TEACHER))} --ref "$W/ref.jpeg" '
              f'--blink "$W/blink_motion.pt" --blink_mode {BLINK_MODE} --out {shlex.quote(str(RB))} '
              f'--steps {STAGE_B_STEPS} --warmup {STAGE_B_WARMUP} --batch {STAGE_B_BATCH} --lr {STAGE_B_LR} '
              f'--gen_cfgs {GEN_CFGS} --gen_clips {GEN_CLIPS} --val_frames {VAL_FRAMES} '
              f'--eval_every {EVAL_EVERY_B} --device cuda')
'''),
("code", r'''
header("Stage B2 · Monitor / wait (interrupt = keep it running)")
RB = WORK / "renderer_emotion"
base = last_match(RB / "train.log", r"baseline")
if base:
    print("baseline: " + base.split("] ", 1)[-1])
rc = job_wait("renderer_emotion", progress=lambda: (last_match(RB / "train.log", r"step \d+/\d+") or "")
              .split("] ", 1)[-1][:150], every=120)
print(log_tail(RB / "train.log", 12))
evs = sorted((RB / "eval").glob("step_*.png")) if (RB / "eval").exists() else []
if evs:
    print(f"{evs[-1].name}: left = teacher (IMTalker), right = runtime renderer")
    show_image(evs[-1])
if rc not in (None, 0) or (rc == 0 and not (RB / "renderer_emotion.pt").exists()):
    print(log_tail(LOGS / "renderer_emotion.log", 40))
    fail(f"Stage B ended with exit code {rc} (log above). Re-run B1 to resume.")
'''),
("markdown", r'''
## Evaluate in the runtime path
Grids of the same test audio with the **original** and the **emotion** renderer (both driven by the emotion adapter),
a speed check of the fp16 renderer exactly as the service loads it, and a full **service check**: the service is
started on a spare port with the emotion adapter + new renderer, an emotion is switched live over HTTP, and the
Qwen protocol check (`check_service`) must pass.
'''),
("code", r'''
header("Evaluate · grids, speed, live service")
RB = WORK / "renderer_emotion"
NEW_R = RB / "renderer_emotion.pt"
if not NEW_R.exists():
    fail("No renderer_emotion.pt yet: finish stage B.")
info_b = json.loads((RB / "renderer_info.json").read_text())
ok(f"renderer_emotion.pt: step {info_b['step']}, held-out PSNR vs teacher {info_b['baseline']['psnr']:.2f} -> "
   f"{info_b['val_psnr']:.2f} dB")
for k in ("data", "emotion_gen", "base"):
    if f"psnr_{k}" in info_b["final"]:
        info(f"  {k:12s} PSNR {info_b['baseline'].get(f'psnr_{k}', float('nan')):.2f} -> {info_b['final'][f'psnr_{k}']:.2f} dB, "
             f"face {info_b['baseline'].get(f'psnr_face_{k}', float('nan')):.2f} -> {info_b['final'][f'psnr_face_{k}']:.2f} dB")
GR = RB / "grids"
for name, r in (("original_renderer", '"$W/renderer_narrow.pt"'), ("emotion_renderer", shlex.quote(str(NEW_R)))):
    psh(f'"$PY" -m qwen_avatar.emotion_preview --base {shlex.quote(str(ADAPTER))} --emotion {shlex.quote(str(PACK))} '
        f'--renderer {r} --mimi "$W/mimi.safetensors" --wav {shlex.quote(str(TEST))} --out {shlex.quote(str(GR / (name + ".mp4")))}',
        quiet=True)
    print(name)
    show_video(GR / f"{name}.mp4")

SPEED = r"""
import sys, time, torch
sys.path.insert(0, "src/niloys/live")
import imtalker_try19_student_live as t19
for path in sys.argv[1:]:
    D = t19.load_distilled_renderer(path, torch.device("cuda"))
    m = torch.randn(2, 32, device="cuda").half(); ph = torch.arange(2, device="cuda")
    for _ in range(20): D(m, ph)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(200): D(m, ph)
    torch.cuda.synchronize(); print(f"SPEED {path.split('/')[-1]} {(time.perf_counter() - t0) / 200 * 1000:.2f} ms / 2 frames")
"""
(LOGS / "speed.py").write_text(SPEED)
rc, out = psh(f'"$PY" {shlex.quote(str(LOGS / "speed.py"))} "$W/renderer_narrow.pt" {shlex.quote(str(NEW_R))}', quiet=True)
for l in out.splitlines():
    if l.startswith("SPEED"):
        info(l[6:])

# ---- live service check on a spare port (never 8998 / 8999)
PORT_T = 8997
job_stop("service_check")
job_start("service_check", f'ADAPTER={shlex.quote(str(ADAPTER))} AVATAR_PORT={PORT_T} '
          f'AVATAR_RENDERER={shlex.quote(str(NEW_R))} AVATAR_EMOTION_PACK={shlex.quote(str(PACK))} '
          f'AVATAR_EMOTION=happy bash scripts/serve.sh')
import urllib.request
def _get(url, data=None):
    req = urllib.request.Request(url, data=None if data is None else json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())
h, t0 = None, time.time()
while time.time() - t0 < 300:
    try:
        h = _get(f"http://127.0.0.1:{PORT_T}/health")
        if h.get("ready"):
            break
    except Exception:
        pass
    if not job_running("service_check"):
        break
    time.sleep(3)
SERVICE_OK = False
try:
    if not h or not h.get("ready"):
        print(log_tail(LOGS / "service_check.log", 40))
        fail("The emotion service did not become ready (log above).")
    ok(f"service ready: emotion {h['emotion']['emotion']} cfg {h['emotion']['cfg']}, self-test {h['self_test_ms']} ms")
    r = _get(f"http://127.0.0.1:{PORT_T}/emotion", {"emotion": "sad", "cfg": 2.0})
    ok(f"POST /emotion -> {r}")
    rc, out = psh(f'"$PY" -m qwen_avatar.check_service --url ws://127.0.0.1:{PORT_T} --wav {shlex.quote(str(TEST))}',
                  check=False)
    SERVICE_OK = rc == 0
    (ok if rc == 0 else warn)(f"Qwen protocol check with the emotion adapter + renderer: {'PASS' if rc == 0 else 'FAILED (output above)'}")
    h = _get(f"http://127.0.0.1:{PORT_T}/health")
    info(f"after the check: emotion {h['emotion']}, step p50 {h.get('gpu_step_ms_p50')} ms, errors {h.get('errors')}")
finally:
    job_stop("service_check")
'''),
("code", r'''
header("Export (and optional upload)")
EXPORT = WORK / "export"
EXPORT.mkdir(parents=True, exist_ok=True)
dst = EXPORT / "renderer_emotion.pt"
shutil.copyfile(WORK / "renderer_emotion" / "renderer_emotion.pt", dst)
ok(f"{dst} ({dst.stat().st_size / 1e6:.1f} MB, sha256 {sha256(dst)[:16]}…)")
if UPLOAD_REPO:
    if not os.environ.get("HF_TOKEN"):
        warn("UPLOAD_REPO is set but there is no HF_TOKEN pod environment variable: not uploaded.")
    else:
        up = (f'"$PY" -c "import os,sys; from huggingface_hub import HfApi; a=HfApi(token=os.environ[\'HF_TOKEN\']); '
              f'a.create_repo(sys.argv[1], exist_ok=True, private=True); '
              f'a.upload_file(path_or_fileobj=sys.argv[2], path_in_repo=\'renderer_emotion.pt\', repo_id=sys.argv[1])" '
              f'{shlex.quote(UPLOAD_REPO)} {shlex.quote(str(dst))}')
        psh(up, keep_token=True, quiet=True)
        ok(f"Uploaded to https://huggingface.co/{UPLOAD_REPO} (private)")
if SMOKE_TEST:
    if globals().get("SERVICE_OK"):
        ok("SMOKE TEST PASSED: stage A, stage B, runtime grids, speed and the live emotion service work on this pod.")
    else:
        warn("SMOKE TEST: training and export worked, but the live service check did not pass (see Evaluate above).")
    print(f"""
Next: set SMOKE_TEST = False in Section 0 and run all cells again for the real training.
This smoke renderer ({dst}) is trained for {STAGE_B_STEPS} steps only: do not stream with it.
""")
else:
    print(f"""
Stream it: notebooks/04_stream_fast.ipynb, Section 1:
    USE_EMOTION           = True
    EMOTION_PACK_PATH     = "{PACK}"
    EMOTION_RENDERER_PATH = "{dst}"
    EMOTION               = "happy"      # start emotion; change it live in the 'Emotion' cell
""")
'''),
]
