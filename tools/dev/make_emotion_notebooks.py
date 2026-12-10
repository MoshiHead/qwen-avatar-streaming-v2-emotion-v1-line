"""Generate notebooks/05_train_emotion_lora.ipynb and notebooks/06_train_emotion_renderer.ipynb.

    python tools/dev/make_emotion_notebooks.py

The notebooks share notebook 04's project folder (/workspace/new-qwen-motion-adapter-ready), Python
environment (scripts/setup_env.sh) and adapter download location, so 04 -> 05 -> 06 -> 04 run on
one RunPod volume. No key is ever written into a notebook: an optional HF_TOKEN pod environment
variable is used only for private downloads / the optional upload.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def nb(cells, prefix):
    out = []
    for i, (kind, src) in enumerate(cells, 1):
        src = src.strip("\n") + "\n"
        lines = src.splitlines(keepends=True)
        lines[-1] = lines[-1].rstrip("\n")
        c = {"cell_type": kind, "id": f"{prefix}-{i:03d}", "metadata": {}, "source": lines}
        if kind == "code":
            c["execution_count"] = None
            c["outputs"] = []
        out.append(c)
    return {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


# ====================================================================== shared cells

COMMON_HELPERS = r'''
# ---------------------------------------------------------------- helpers (no configuration here)
import hashlib, json, os, re, shlex, shutil, signal, subprocess, sys, textwrap, time
from pathlib import Path

class StepFailed(RuntimeError):
    """Raised to stop 'Run All' at a real problem; the message says what to do."""

def ok(m):     print("✅ " + m)
def warn(m):   print("⚠️  " + m)
def info(m):   print("   " + m)
def fail(m):   raise StepFailed("❌ " + m)
def header(m): print("\n" + "═" * 78 + "\n" + m + "\n" + "═" * 78)

PROJECT = Path(PROJECT_DIR)
WORK = Path(WORK_DIR)
LOGS = WORK / "logs"
for _d in (WORK, LOGS):
    _d.mkdir(parents=True, exist_ok=True)

def sh(cmd, check=True, quiet=False, env=None, tail=60):
    """Run a bash command, stream its output, raise StepFailed on a non-zero exit."""
    proc = subprocess.Popen(cmd, shell=True, executable="/bin/bash", stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    lines = []
    for line in proc.stdout:
        lines.append(line)
        if not quiet and "Warning" not in line and "warnings.warn" not in line:
            print(line, end="")
    rc = proc.wait()
    if check and rc != 0:
        if quiet:
            print("".join(lines[-tail:]), end="")
        fail(f"command failed (exit {rc}): {cmd[:300]}")
    return rc, "".join(lines)

def sh_out(cmd, env=None):
    r = subprocess.run(cmd, shell=True, executable="/bin/bash", capture_output=True, text=True, env=env)
    return r.stdout.strip()

def project_env(extra=None, keep_token=False):
    """Environment for the project's scripts (scripts/env.sh is sourced on top of it)."""
    env = os.environ.copy()
    if not keep_token:
        for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            env.pop(k, None)
    for k in ("TAVILY_API_KEY", "PYTHONPATH"):
        env.pop(k, None)
    env.update({"HF_HOME": str(PROJECT / "hf"), "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONUNBUFFERED": "1"})
    env.update(extra or {})
    return env

IMT_PATH = 'export PYTHONPATH="$ROOT/src/imtalker:$ROOT/src/imtalker/renderer:$PYTHONPATH"'

def psh(cmd, extra=None, keep_token=False, **kw):
    """Run `cmd` in the project folder with scripts/env.sh sourced (PY, W, ROOT, PYTHONPATH ...)."""
    return sh(f"cd '{PROJECT}' && . scripts/env.sh && {IMT_PATH} && {cmd}",
              env=project_env(extra, keep_token), **kw)

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()

def log_tail(path, n=40, skip=("Warning", "warnings.warn")):
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join([l for l in lines if not any(s in l for s in skip)][-n:])

# ---- background jobs (survive a closed browser tab; re-run a start cell to resume)
def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        return "zombie" not in Path(f"/proc/{pid}/status").read_text().lower()
    except OSError:
        return True

def job_pid(name):
    f = LOGS / f"{name}.pid"
    try:
        return int(f.read_text().strip())
    except (OSError, ValueError):
        return None

def job_running(name):
    pid = job_pid(name)
    return bool(pid and _pid_alive(pid))

def job_start(name, cmd, extra=None):
    """Start `cmd` (bash, project folder, env.sh sourced) in the background; log LOGS/<name>.log."""
    if job_running(name):
        info(f"{name} is already running (pid {job_pid(name)}): not started twice.")
        return job_pid(name)
    log = LOGS / f"{name}.log"
    with open(log, "a") as fh:
        fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start: {cmd}\n")
    full = (f"cd '{PROJECT}' && . scripts/env.sh && {IMT_PATH} && {cmd}; "
            f"echo \"[job] exit code $?\"")
    p = subprocess.Popen(["bash", "-c", full], stdout=open(log, "a"), stderr=subprocess.STDOUT,
                         env=project_env(extra), start_new_session=True)
    (LOGS / f"{name}.pid").write_text(str(p.pid))
    ok(f"{name} started in the background (pid {p.pid}); log: {log}")
    return p.pid

def job_stop(name):
    pid = job_pid(name)
    if pid and _pid_alive(pid):
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except OSError:
            os.kill(pid, signal.SIGTERM)
        ok(f"{name} (pid {pid}) stopped.")
    else:
        info(f"{name} is not running.")

def job_exit_code(name):
    m = re.findall(r"\[job\] exit code (\d+)", (LOGS / f"{name}.log").read_text(errors="replace")) \
        if (LOGS / f"{name}.log").exists() else []
    return int(m[-1]) if m else None

def job_wait(name, progress=None, every=60):
    """Block until the job ends, printing a progress line every `every` s. Interrupt = keep it running."""
    t0, last = time.time(), 0.0
    try:
        while job_running(name):
            if time.time() - last >= every:
                last = time.time()
                print(f"[{time.strftime('%H:%M:%S')}] {name} running {(time.time() - t0) / 60:.0f} min | "
                      + (progress() if progress else log_tail(LOGS / f'{name}.log', 1)), flush=True)
            time.sleep(5)
    except KeyboardInterrupt:
        info(f"stopped waiting; {name} keeps running in the background (re-run this cell to wait again).")
        return None
    rc = job_exit_code(name)
    return rc

def last_match(path, pattern):
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return None
    for l in reversed(lines):
        if re.search(pattern, l):
            return l
    return None

def show_video(path, width=780):
    from IPython.display import Video, display
    p = Path(path)
    if p.suffix == ".mp4" and p.exists():
        display(Video(str(p), embed=True, width=width, html_attributes="controls loop"))
    else:
        info(f"(not displayable here: {p})")

def show_image(path, width=900):
    from IPython.display import Image, display
    if Path(path).exists():
        display(Image(filename=str(path), width=width))

def gpus():
    out = sh_out("nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader,nounits")
    res = []
    for l in out.splitlines():
        p = [x.strip() for x in l.split(",")]
        if len(p) == 4:
            res.append({"index": int(p[0]), "name": p[1], "total_gb": float(p[2]) / 1024,
                        "used_gb": float(p[3]) / 1024})
    return res

ok(f"Helpers ready. Project: {PROJECT} | work folder: {WORK}")
'''

GPU_CELL = r'''
header("Section 1 · GPU")
G = gpus()
if not G:
    fail("nvidia-smi shows no GPU: start a GPU pod (training cannot run on CPU).")
for g in G:
    info(f"GPU {g['index']}: {g['name']} {g['total_gb']:.0f} GB ({g['used_gb']:.1f} GB in use)")
best = max(G, key=lambda g: g["total_gb"] - g["used_gb"])
if best["total_gb"] - best["used_gb"] < MIN_FREE_GB:
    fail(f"Less than {MIN_FREE_GB} GB free on every GPU. Stop Aiden / the avatar (notebook 04, STOP cell) "
         "or use a bigger GPU.")
GPU = best["index"] if str(TRAIN_GPU).lower() == "auto" else int(TRAIN_GPU)
os.environ["CUDA_VISIBLE_DEVICES"] = str(GPU)
free_disk = shutil.disk_usage(WORK).free / 1e9
(ok if free_disk > 20 else warn)(f"Disk free in {WORK}: {free_disk:.0f} GB")
ok(f"Training on GPU {GPU} ({[g for g in G if g['index'] == GPU][0]['name']})")
'''

PROJECT_CELL = r'''
header("Section 2 · Avatar project (clone / update)")
if (PROJECT / ".git").is_dir():
    rc, _ = sh(f"git -C '{PROJECT}' fetch --quiet --depth 1 origin {PROJECT_BRANCH or 'HEAD'} && "
               f"git -C '{PROJECT}' reset --quiet --hard FETCH_HEAD", check=False, quiet=True)
    (ok("Avatar project updated.") if rc == 0 else
     warn("Could not update the avatar project (no network?); using the existing checkout."))
elif PROJECT.exists() and any(PROJECT.iterdir()):
    fail(f"{PROJECT} exists but is not a git checkout. Rename or delete it, then re-run.")
else:
    branch = f"--branch {shlex.quote(PROJECT_BRANCH)} " if PROJECT_BRANCH else ""
    sh(f"git clone --quiet --depth 1 {branch}{shlex.quote(PROJECT_URL)} '{PROJECT}'")
    ok(f"Avatar project cloned into {PROJECT}")
info("Commit: " + sh_out(f"git -C '{PROJECT}' log -1 --format='%h %ad %s' --date=short"))
need = NEED_FILES
missing = [f for f in need if not (PROJECT / f).is_file()]
if missing:
    fail(f"The project checkout has no {missing}: push the emotion code to {PROJECT_URL} "
         f"({PROJECT_BRANCH or 'default branch'}) and re-run.")
ok(f"All {len(need)} emotion files present.")
'''

ENV_CELL = r'''
header("Section 3 · Python environment + system packages")
pkgs = ["ffmpeg", "libsndfile1", "libgl1", "libglib2.0-0"]
missing = [p for p in pkgs if sh_out(f"dpkg-query -W -f='${{Status}}' {p} 2>/dev/null") != "install ok installed"]
if missing:
    sudo = "" if os.geteuid() == 0 else ("sudo " if shutil.which("sudo") else None)
    if sudo is None:
        fail(f"Missing {missing} and not root / no sudo.")
    sh(f"{sudo}apt-get update -qq && DEBIAN_FRONTEND=noninteractive {sudo}apt-get install -y -qq "
       f"--no-install-recommends {' '.join(missing)}", quiet=True)
ok("System packages: " + ", ".join(pkgs))
_env_sig = hashlib.sha256(b"".join((PROJECT / f).read_bytes() for f in (
    "scripts/setup_env.sh", "requirements.txt", "requirements-x86-torch.txt",
    "requirements-x86-extra.txt") if (PROJECT / f).exists())).hexdigest()
_env_ok = PROJECT / "env" / ".avatar_env_ok"           # the same marker notebook 04 writes
if (PROJECT / "env/bin/python").exists() and _env_ok.exists() and _env_ok.read_text() == _env_sig:
    ok("Project Python environment already installed (shared with notebook 04) - skipped.")
else:
    t0 = time.time()
    sh(f"cd '{PROJECT}' && bash scripts/setup_env.sh", env=project_env(), quiet=True, tail=80)
    _env_ok.write_text(_env_sig)
    ok(f"Project Python environment ready in {(time.time() - t0) / 60:.1f} min")
rc, out = psh('"$PY" -c "import torch, torchaudio, cv2; print(torch.__version__, torch.cuda.is_available())"',
              quiet=True)
ok("torch " + out.strip().splitlines()[-1])
'''

WEIGHTS_CELL = r'''
header("Section 4 · Weights (Mimi, renderer, base adapter)")
if not all((PROJECT / "weights" / f).exists() for f in ("mimi.safetensors", "renderer_narrow.pt")):
    psh("bash scripts/prepare_student.sh", quiet=True)
ok("weights/mimi.safetensors + weights/renderer_narrow.pt present")
EXTRA_ASSETS
# ---- base adapter: the one the service runs (same download location as notebook 04)
if BASE_ADAPTER_PATH:
    ADAPTER = Path(BASE_ADAPTER_PATH)
    if not ADAPTER.is_file():
        fail(f"BASE_ADAPTER_PATH {ADAPTER} does not exist")
else:
    ADAPTER_DIR = PROJECT / "weights" / "adapter" / ADAPTER_REPO.replace("/", "__")
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTER = ADAPTER_DIR / ADAPTER_FILE
    if not (ADAPTER.is_file() and (not ADAPTER_SHA256 or sha256(ADAPTER) == ADAPTER_SHA256)):
        get = (f'"$PY" -c "import os,sys; from huggingface_hub import hf_hub_download; '
               f'print(hf_hub_download(sys.argv[1], sys.argv[2], revision=sys.argv[3] or None, '
               f'local_dir=sys.argv[4], token=os.environ.get(\'HF_TOKEN\') or False))" '
               f'{shlex.quote(ADAPTER_REPO)} {shlex.quote(ADAPTER_FILE)} "{ADAPTER_REVISION}" {shlex.quote(str(ADAPTER_DIR))}')
        psh(get, keep_token=True, quiet=True)
    if ADAPTER_SHA256 and sha256(ADAPTER) != ADAPTER_SHA256:
        fail(f"SHA-256 of {ADAPTER} is {sha256(ADAPTER)}, expected {ADAPTER_SHA256} (set ADAPTER_SHA256 = \"\" "
             "if you uploaded a new adapter).")
ADAPTER_SHA = sha256(ADAPTER)
ok(f"Base adapter {ADAPTER} (sha256 {ADAPTER_SHA[:16]}…)")
'''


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
RETARGET   = "std"            # "std" (default) | "mean" | "none": dataset speakers -> this avatar's motion space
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
EARLY_STOP    = 8             # evaluations without score improvement (0 = train all STEPS)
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
        f"--early_stop {EARLY_STOP} --eval_every {EVAL_EVERY} "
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
    f'--mimi "$W/mimi.safetensors" --wav {shlex.quote(str(TEST))} --device cuda', quiet=False)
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


def main():
    out = ROOT / "notebooks"
    for name, cells, prefix in (("05_train_emotion_lora.ipynb", NB05, "s5"),
                                ("06_train_emotion_renderer.ipynb", NB06, "s6")):
        p = out / name
        p.write_text(json.dumps(nb(cells, prefix), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {p} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
