"""Regenerates notebooks/01_generate_dataset.ipynb and notebooks/02_train_adapter.ipynb (python tools/dev/make_notebooks.py notebooks)."""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
REPO_URL = "https://github.com/MoshiHead/new-qwen-motion-adapter-ready.git"


def md(cid, text):
    return {"cell_type": "markdown", "id": cid, "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(cid, text):
    return {"cell_type": "code", "id": cid, "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def notebook(cells):
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


HELPERS = r'''
# ----------------------------------------------------------------- helpers (no need to edit)
import shlex

def _nb_log():
    d = os.path.join(REPO_DIR, "logs") if os.path.isdir(REPO_DIR) else "/tmp"
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, NB_NAME + ".log")

def sh(cmd, check=True, env=None, quiet=False, cwd=None):
    """Run a shell command, stream its output here AND append it to logs/<notebook>.log."""
    cwd = cwd or (REPO_DIR if os.path.isdir(REPO_DIR) else "/")
    with open(_nb_log(), "a", buffering=1) as lf:
        lf.write("\n[%s] $ %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), cmd))
        if not quiet:
            print("$ " + cmd, flush=True)
        p = subprocess.Popen(["bash", "-c", cmd], cwd=cwd, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1, errors="replace",
                             env={**os.environ, **(env or {})})
        for line in p.stdout:
            print(line, end="", flush=True)
            lf.write(line)
        rc = p.wait()
        lf.write("[exit %d]\n" % rc)
    if check and rc != 0:
        raise RuntimeError("command failed (exit %d): %s  -- see the output above and %s" % (rc, cmd, _nb_log()))
    return rc

def bg(cmd, log):
    """Start a command detached (survives kernel restarts); its output goes to `log`."""
    os.makedirs(os.path.dirname(log), exist_ok=True)
    sh("nohup setsid bash -c %s > %s 2>&1 < /dev/null & echo started pid $!" % (shlex.quote(cmd), shlex.quote(log)))

def env_py(code_or_args):
    """Run python in the project env (scripts/env.sh sets PYTHONPATH, PY, data locations)."""
    return sh('. scripts/env.sh && "$PY" ' + code_or_args)

def gpus_visible():
    out = subprocess.run(["bash", "-c", "nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis:
        keep = {v.strip() for v in vis.split(",")}
        out = [l for l in out if l.split(",")[0].strip() in keep]
    return out

def note(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line)
    with open(_nb_log(), "a") as lf:
        lf.write(line + "\n")
'''

COMMON_GPU_CHECK = r'''
sh("nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version --format=csv || echo 'NO GPU VISIBLE'", cwd="/")
sh("echo; df -h /workspace / 2>/dev/null | sed -n '1,5p'; echo; nproc; free -g | head -2", cwd="/", check=False)
g = gpus_visible()
print("\n%d GPU(s) visible to this notebook%s" % (len(g), " (CUDA_VISIBLE_DEVICES=%s)" % os.environ["CUDA_VISIBLE_DEVICES"] if os.environ.get("CUDA_VISIBLE_DEVICES") else ""))
for l in g:
    print("   ", l)
assert g, "no GPU visible - pick a GPU pod"
cap = subprocess.run(["bash", "-c", "nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1"],
                     capture_output=True, text=True).stdout.strip()
if cap and float(cap) < 8.0:
    print("!! compute capability %s: this pipeline needs Ampere or newer (>= 8.0)" % cap)
free_gb = shutil.disk_usage("/workspace" if os.path.isdir("/workspace") else "/").free / 1e9
print("free disk: %.0f GB" % free_gb)
'''

APT = r'''
sh("export DEBIAN_FRONTEND=noninteractive && apt-get update -qq && "
   "apt-get install -y -qq --no-install-recommends git curl ca-certificates bzip2 unzip util-linux "
   "procps ffmpeg libsndfile1 libgl1 libglib2.0-0 && ffmpeg -version | head -1", cwd="/")
'''

CLONE = r'''
os.makedirs(os.path.dirname(REPO_DIR), exist_ok=True)
if os.path.isdir(os.path.join(REPO_DIR, ".git")):
    print(REPO_DIR, "already exists - updating the code (data, weights, envs and runs are untouched)")
    sh("git -C %s fetch --depth 1 origin %s && git -C %s reset --hard FETCH_HEAD"
       % (REPO_DIR, BRANCH or "HEAD", REPO_DIR), cwd="/")
else:
    sh("git clone --depth 1 %s %s %s" % (("--branch " + BRANCH) if BRANCH else "", REPO_URL, REPO_DIR), cwd="/")
os.chdir(REPO_DIR)
sh("chmod +x scripts/*.sh integration/*.sh; git log -1 --format='commit %h  %cd  %s'; ls")
note("code ready in %s" % REPO_DIR)
'''

SETUP_ENV = r'''
t0 = time.time()
sh("bash scripts/setup_env.sh")
note("environment ready in %.1f min" % ((time.time() - t0) / 60))
'''

# =====================================================================================================
# Notebook 1
# =====================================================================================================
nb1 = [
md("n1-00", r'''
# Notebook 1 · Generate the audio → motion training dataset

**Project:** `new-qwen-motion-adapter-ready` — drives the IMTalker talking-head avatar directly from
Qwen3-TTS audio (no PersonaPlex at runtime). This notebook produces the dataset the adapter is trained
on in **Notebook 2** (`02_train_adapter.ipynb`).

**How the data is made (offline teacher).** The production PersonaPlex 7B + IMTalker avatar
(bit-identical to the live server) is fed recorded user questions; for every 80 ms step it answers, we
record the assistant audio, the face motion the live server displays with it, and the hidden state
that produced it. The adapter later learns *audio → that motion*.

| stage | what | GPUs | resumable |
|---|---|---|---|
| 1–6 | clone, environment, weights (~19 GB), self-test | – | yes (skips finished steps) |
| 7 | question prompts with Qwen3-TTS (voices ≠ Aiden) | all | yes (keeps existing files) |
| 8–10 | **teacher sessions** until `TARGET_HOURS` of assistant speech | all (1–2 workers per GPU) | yes (global target, crashed workers restart) |
| 11 | **features** (Mimi latents + energies, clean/gated/augmented) | all | yes (only missing sessions) |
| 12 | validate + mark the dataset ready | – | – |

**Rough time**, 8 h of assistant speech: ~10–12 h on one RTX 5090 / A100 / H100-class GPU for the
teacher (it runs a little faster than real time per worker) → about 1/N of that on N GPUs; features
take minutes. **Disk:** ~80 GB free on `/workspace` (envs ~15 GB, weights ~25 GB, dataset ~10 GB).

**Before you start:** a Hugging Face token whose account accepted the licence of
[`nvidia/personaplex-7b-v1`](https://huggingface.co/nvidia/personaplex-7b-v1). Put it in the pod's
`HF_TOKEN` environment variable (best), or in `/workspace/hf_token.txt`, or paste it when asked.
Never write it into this notebook.

**Everything is resumable:** if the pod stops, start it again and run the notebook from the top —
finished work is skipped and generation continues where the dataset stands. Logs: `logs/` in the
project folder (`logs/notebook_01.log` has the output of every cell).
'''),
md("n1-01", "## 1 · Configuration"),
code("n1-02", r'''
import os, subprocess, sys, time, json, getpass, shutil
NB_NAME = "notebook_01"

# ----------------------------------------------------------------- settings
REPO_URL  = "''' + REPO_URL + r'''"
REPO_DIR  = "/workspace/new-qwen-motion-adapter-ready"   # on the persistent volume
BRANCH    = ""                       # "" = default branch

TARGET_HOURS    = 8.0     # hours of ASSISTANT speech to record (3 = useful minimum, 8 recommended)
GPUS            = "auto"  # "auto" = every GPU, or e.g. "0,1"
WORKERS_PER_GPU = "auto"  # "auto": 2 PersonaPlex workers on >= 70 GB cards (A100/H100 80 GB), else 1
MAKE_PROMPTS    = True    # synthesise ~420 varied user questions with Qwen3-TTS (strongly recommended)
PROMPTS_PER_QUESTION = 2  # different Qwen3-TTS speakers per question
N_AUG           = 2       # augmented feature variants per session (besides clean + gated)
VOICE       = "Robert_5.pt"   # PersonaPlex voice; its depformer/decoder are trained for Robert_5
TEXT_PROMPT = ("You are Robert, an assistant from RB Labs. You have knowledge about crypto, "
               "finance, investment, technology, and general topics. Answer every question "
               "completely, descriptively, and with useful detail.")

# Data locations (defaults inside the project folder; Notebook 2 uses the same defaults)
DATA_DIR    = os.path.join(REPO_DIR, "data", "teacher")
PROMPTS_DIR = os.path.join(REPO_DIR, "data", "prompts")
LOG_DIR     = os.path.join(REPO_DIR, "logs")

# ----------------------------------------------------------------- Hugging Face token (never printed)
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN and os.path.exists("/workspace/hf_token.txt"):
    HF_TOKEN = open("/workspace/hf_token.txt").read().strip()
if not HF_TOKEN:
    HF_TOKEN = getpass.getpass("Hugging Face token (hf_..., input hidden): ").strip()
assert HF_TOKEN.startswith("hf_"), "that does not look like a Hugging Face token"
os.environ["HF_TOKEN"] = os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

os.environ.update(DATA_DIR=DATA_DIR, PROMPTS_DIR=PROMPTS_DIR, LOG_DIR=LOG_DIR, VOICE=VOICE, TEXT_PROMPT=TEXT_PROMPT)
if GPUS != "auto":
    os.environ["CUDA_VISIBLE_DEVICES"] = GPUS
''' + HELPERS + r'''
print("repo :", REPO_URL, "->", REPO_DIR)
print("data :", DATA_DIR)
print("token: provided (%d chars, not shown)" % len(HF_TOKEN))
'''),
md("n1-03", "## 2 · GPUs, disk, memory"),
code("n1-04", COMMON_GPU_CHECK + r'''
if free_gb < 80:
    print("!! less than 80 GB free: envs + weights + dataset need ~60-80 GB")
'''),
md("n1-05", "## 3 · System packages\n\n`ffmpeg` (preview videos), `libsndfile1` (audio files), `libgl1`/`libglib2.0` (OpenCV). A no-op on most RunPod images."),
code("n1-06", APT),
md("n1-07", "## 4 · Clone the project\n\nRe-running fetches the latest code; data, weights, environments and runs (all git-ignored) are untouched."),
code("n1-08", CLONE),
md("n1-09", "## 5 · Python environment  *(~8–20 min the first time, ~5 GB)*\n\nMiniforge → `.miniforge/`, Python 3.10 env → `env/`: torch 2.8 (CUDA 12.8; Ampere → Blackwell), the pinned production packages, sphn and TensorRT. Finished steps are skipped on re-runs."),
code("n1-10", SETUP_ENV),
md("n1-11", r'''
## 6 · Teacher weights  *(~15–40 min the first time, ~19 GB)*

`nvidia/personaplex-7b-v1` (gated: bf16 trunk, Mimi codec, tokenizer, voices), the Robert_5 one-pass
depformer + GAN decoder, and the avatar weights (motion student, renderer) — sha256-checked. Then a GPU
capability probe (int4 trunk or bf16) and the audio-decoder TensorRT engine. Downloads are cached.
'''),
code("n1-12", r'''
t0 = time.time()
sh("bash scripts/prepare_teacher.sh")          # reads HF_TOKEN from the environment
sh("cat .gpu_probe.env; ls -lL weights | head -30", check=False)
note("teacher weights ready in %.1f min" % ((time.time() - t0) / 60))
'''),
md("n1-13", "### Self-test\n\nPlumbing unit tests + proof that the offline features are bit-identical to what the real-time service computes."),
code("n1-14", r'''sh("bash scripts/selftest.sh")'''),
md("n1-15", r'''
## 7 · User-question prompts  *(~10–30 min, all GPUs)*

The teacher needs varied **questions** to answer (topics, lengths, voices). They are spoken by the
Qwen3-TTS preset speakers **other than Aiden**, in a separate env (`env-tts/`), ~210 questions ×
`PROMPTS_PER_QUESTION` speakers. Existing files are kept. You can also drop your own WAV/FLAC/MP3
questions into `data/prompts/`. If this step fails, generation still works with whatever prompts exist
(at minimum `tools/test_question.wav`), but the data is much less varied.
'''),
code("n1-16", r'''
if MAKE_PROMPTS:
    t0 = time.time()
    rc = sh("bash scripts/make_prompts.sh --per_question %d" % PROMPTS_PER_QUESTION, check=False)
    if rc != 0:
        print("\n!! prompt synthesis failed (log: logs/prompts/). Generation will use the existing prompts.")
    note("prompts step finished (rc=%d) in %.1f min" % (rc, (time.time() - t0) / 60))
n = sum(1 for p in os.listdir(PROMPTS_DIR) if p.endswith((".wav", ".flac", ".mp3", ".ogg")) and ".tmp" not in p) if os.path.isdir(PROMPTS_DIR) else 0
print("\n%d prompt files in %s (+ tools/test_question.wav)" % (n, PROMPTS_DIR))
if n < 20:
    print("!! fewer than 20 prompts: the dataset will be repetitive. Add WAVs to data/prompts/ or fix make_prompts.")
'''),
md("n1-17", r'''
## 8 · Generate the teacher dataset  *(hours; runs in the background)*

Starts `scripts/generate.sh` detached (it survives a kernel restart or a closed browser):
one PersonaPlex teacher worker per GPU (two on ≥ 70 GB cards), supervised — a crashed worker is
restarted and its unfinished session redone. All workers share one **global** target
(`TARGET_HOURS` of assistant speech, re-read after every session), so re-running this cell after an
interruption, or on a pod with a different number of GPUs, just continues.

Logs: `logs/gen/launcher.log` (progress, ETA, errors), `logs/gen/worker_XX.log` (each worker),
`logs/gen/progress.json`, `logs/gpu_gen.csv` (GPU utilisation/memory every 15 s).
'''),
code("n1-18", r'''
sh("pkill -f '[q]wen_avatar.launch_gen'; pkill -f '[g]en_dataset.py'; pkill -f '[q]wen_avatar.monitor --out .*gpu_gen'; sleep 3", check=False)
bg("bash scripts/gpumon.sh gen", os.path.join(LOG_DIR, "gpumon_gen.out"))
args = "--gpus %s --workers_per_gpu %s" % (GPUS if GPUS != "auto" else "auto", WORKERS_PER_GPU)
bg("TARGET_HOURS=%s bash scripts/generate.sh %s" % (TARGET_HOURS, args), os.path.join(LOG_DIR, "gen", "generate.out"))
time.sleep(30)
sh("tail -20 %s" % os.path.join(LOG_DIR, "gen", "generate.out"), check=False)
note("generation started: target %.1f h" % TARGET_HOURS)
'''),
md("n1-19", "## 9 · Progress  *(re-run any time)*\n\nSessions done / estimated total, hours of speech, rate, ETA, per-worker state (`r`unning, `d`one, `f`ailed + sessions written), GPU use. The first sessions appear after the workers have loaded the model (~3–8 min)."),
code("n1-20", r'''
def gen_progress(show_log=8):
    p = os.path.join(LOG_DIR, "gen", "progress.json")
    if os.path.exists(p):
        g = json.load(open(p))
        eta = g.get("eta_s")
        print("state %s | %.1f%% | sessions %s (est. total %s, remaining ~%s) | speech %.2f / %.1f h (%.2f h left)"
              % (g["state"], g["pct"], g["sessions"], g.get("sessions_est_total"), g.get("sessions_remaining_est"),
                 g["hours_speech"], g["target_hours"], g["hours_remaining"]))
        print("rate %.2f h speech per hour | elapsed %.1f h | ETA %s" % (
            g["rate_speech_h_per_h"], g["elapsed_s"] / 3600, ("%.1f h" % (eta / 3600)) if eta is not None else "?"))
        for w in g["workers"]:
            print("   worker %(worker)d gpu %(gpu)d: %(state)s, %(written)d sessions this run, %(realtime_x).2fx real time, restarts %(restarts)d, last %(last)s" % w)
        print("  ", g["gpus"])
    else:
        print("no progress file yet (workers are loading)")
    sh("tail -%d %s; echo; grep -ahE 'Traceback|Error|ERROR' %s/gen/worker_*.log | tail -5"
       % (show_log, os.path.join(LOG_DIR, "gen", "launcher.log"), LOG_DIR), check=False, quiet=True)
    return json.load(open(p)) if os.path.exists(p) else {}

_ = gen_progress()
'''),
md("n1-21", "### Wait until generation is finished\n\nBlocks and prints progress every 10 minutes. Interrupting this cell (■) only stops *watching* — generation keeps running."),
code("n1-22", r'''
try:
    while True:
        g = gen_progress(show_log=2)
        if g.get("state") in ("done", "stopped"):
            break
        alive = subprocess.run(["bash", "-c", "pgrep -f '[q]wen_avatar.launch_gen'"], capture_output=True).returncode == 0
        if not alive and g:
            print("the launcher is not running (state %s) - re-run section 8 to continue" % g.get("state"))
            break
        time.sleep(600)
except KeyboardInterrupt:
    print("stopped watching; generation continues in the background")
note("generation watch ended: %s" % json.dumps({k: g.get(k) for k in ("state", "sessions", "hours_speech")}))
'''),
md("n1-23", r'''
## 10 · Teacher sample

The first two sessions are also rendered with the production renderer (`*.teacher.mp4`) — this is
what the adapter learns to reproduce.
'''),
code("n1-24", r'''
from IPython.display import Video, display
vids = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".teacher.mp4")) if os.path.isdir(DATA_DIR) else []
print(vids or "no teacher preview yet")
if vids:
    display(Video(os.path.join(DATA_DIR, vids[0]), embed=True, width=384))
'''),
md("n1-25", r'''
## 11 · Features for every session  *(minutes, all GPUs)*

Mimi encoder latents + sub-frame energies, computed step by step exactly as the real-time service does,
for the clean audio, a silence-gated copy (Qwen3-TTS emits digital silence) and `N_AUG` augmented
copies (pitch ±3 semitones, EQ, gain, noise). Only missing sessions are computed. If generation is
still running, this processes what exists now; run it again at the end (Notebook 2 also does it).
'''),
code("n1-26", r'''
t0 = time.time()
sh("bash scripts/features.sh --n_aug %d" % N_AUG)
note("features done in %.1f min" % ((time.time() - t0) / 60))
'''),
md("n1-27", "## 12 · Validate the dataset and mark it ready"),
code("n1-28", r'''
env_py("-m qwen_avatar.dataset %s" % shlex.quote(DATA_DIR))
check = r"""
import json, sys, numpy as np, time
from pathlib import Path
from qwen_avatar.dataset import list_sessions, read_meta, summary, split
from qwen_avatar.extract_features import has_features
data = Path(sys.argv[1]); target = float(sys.argv[2])
spec = json.loads((data / "features.json").read_text())
names = list_sessions(data); bad = []
for n in names:
    m = read_meta(data, n)
    try:
        a = np.load(data / f"{n}.audio.npy", mmap_mode="r"); mo = np.load(data / f"{n}.motion.npy", mmap_mode="r")
        ok = a.shape[0] == m["steps"] * 1920 and mo.shape == (m["steps"], 2, 32) and np.isfinite(np.asarray(mo)).all()
        ok = ok and has_features(data, n, len(spec["variants"]))
    except Exception as e:
        ok = False
    if not ok: bad.append(n)
s = summary(data); tr, va = split(names, 5.0)
s.update(train_sessions=len(tr), val_sessions=len(va), invalid=bad[:20], n_invalid=len(bad),
         mimi_sha256=spec.get("mimi_sha256"), variants=spec["variants"], target_hours=target,
         checked=time.strftime("%Y-%m-%d %H:%M:%S"))
ready = not bad and s["hours_speech"] >= 0.95 * target
s["ready"] = ready
(data / "DATASET_READY.json" if ready else data / "DATASET_STATUS.json").write_text(json.dumps(s, indent=1))
print(json.dumps(s, indent=1))
print("DATASET READY" if ready else "NOT READY: %d invalid sessions, %.2f/%.1f h speech" % (len(bad), s["hours_speech"], target))
"""
open("/tmp/qa_check_dataset.py", "w").write(check)
env_py("/tmp/qa_check_dataset.py %s %s" % (shlex.quote(DATA_DIR), TARGET_HOURS))
'''),
md("n1-29", r'''
### Next

Open **`notebooks/02_train_adapter.ipynb`** — on this pod, or on another pod that mounts the same
network volume (`/workspace`). The dataset is in `data/teacher/` of the project folder
(`DATA_DIR` above); Notebook 2 finds it there by default.

## 13 · Stop / clean up  *(only when you want to stop early)*
'''),
code("n1-30", r'''
# stops generation and the GPU logger; everything written so far is kept and counts on resume
sh("pkill -f '[q]wen_avatar.launch_gen'; pkill -f '[g]en_dataset.py'; pkill -f '[q]wen_avatar.monitor'; "
   "pkill -f '[m]ake_prompts.py'; sleep 3; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader", check=False)
'''),
md("n1-31", r'''
## Troubleshooting

| symptom | what to do |
|---|---|
| `base download failed` in section 6 | token wrong, or its account has not accepted the `nvidia/personaplex-7b-v1` licence |
| a worker keeps restarting | `logs/gen/worker_XX.log`; CUDA OOM → `WORKERS_PER_GPU = 1`; after 5 restarts it is marked failed, the others continue |
| `progress.json` never appears | the workers are still loading (int4 quantisation + CUDA graphs take minutes the first time); check `logs/gen/worker_00.log` |
| rate is low | each worker is one PersonaPlex conversation (batch 1); add GPUs, or `WORKERS_PER_GPU = 2` on 80 GB cards |
| prompts step failed | `logs/prompts/shard_0.log`; generation still runs with the prompts that exist |
| features: `existing features were made with Mimi ...` | the Mimi file changed; `bash scripts/features.sh --force` recomputes all |
| pod restarted | run the notebook from the top: every step skips finished work |
'''),
]

# =====================================================================================================
# Notebook 2
# =====================================================================================================
nb2 = [
md("n2-00", r'''
# Notebook 2 · Train the audio → motion adapter

Trains the adapter that turns **Qwen3-TTS audio** into IMTalker face motion, on the dataset from
**Notebook 1**, then checks that the trained adapter drives the real-time avatar service exactly the
way the Qwen voice assistant uses it.

**Model.** The shipped motion student's architecture (36.8 M params, causal transformer), input =
Mimi encoder latent + 8 sub-frame energies per 80 ms step, stacked over 3 steps; 160 ms lookahead.
Warm-started from `motion_student_38M.pt` (all but the input layer), plus distillation of its Helium
embedding. Losses: motion MSE + L1 + velocity, scheduled sampling for free-running stability.

**Multi-GPU.** All visible GPUs are used with DistributedDataParallel (`torchrun`); with N GPUs the same
training budget finishes in ~1/N of the optimizer steps (learning rate × √N). A single GPU works the same way.

**Resumable.** A full checkpoint (`runs/adapter/checkpoints/latest.pt`: model, optimizer, counters)
is written every 1000 base steps; re-running the training cell continues from it — also on a pod
with a different number of GPUs.

**Outputs** (`runs/adapter/`): `final.pt` (the adapter to deploy), `best.pt`, `last.pt`,
`checkpoints/`, `train.log`, `metrics.jsonl`, `curves.png`, `adapter_info.json`, `previews/`,
`export/`. No Hugging Face token is needed here (public weights only).
'''),
md("n2-01", "## 1 · Configuration"),
code("n2-02", r'''
import os, subprocess, sys, time, json, getpass, shutil
NB_NAME = "notebook_02"

# ----------------------------------------------------------------- settings
REPO_URL  = "''' + REPO_URL + r'''"
REPO_DIR  = "/workspace/new-qwen-motion-adapter-ready"
BRANCH    = ""

DATA_DIR  = os.path.join(REPO_DIR, "data", "teacher")    # Notebook 1's output (same volume)
RUN_DIR   = os.path.join(REPO_DIR, "runs", "adapter")
LOG_DIR   = os.path.join(REPO_DIR, "logs")

GPUS      = "auto"     # "auto" = every GPU, or e.g. "0,1"
STEPS     = 30000      # training length in base steps (x BATCH crops); ~1-3 h on one 5090-class GPU
BATCH     = 32         # crops per GPU per optimizer step (192 steps = 15.4 s each)
LOOKAHEAD = 2          # 80 ms steps of future audio before a motion is emitted (2 = 160 ms)
CONTEXT   = 2          # past feature steps stacked into the input
N_AUG     = 2          # must match Notebook 1 (features are recomputed only if missing)
RESUME    = True       # False = start a fresh run (the old run folder is renamed, not deleted)
SMOKE_TEST = True      # ~3 min multi-GPU + resume test on synthetic data before the real run
EXTRA_TRAIN_ARGS = ""  # any other qwen_avatar/train.py option, e.g. "--lr 2e-4 --eval_every 1000"
AVATAR_PORT = 8999     # the service port the Qwen server connects to (AVATAR_ORIGIN)

os.environ.update(DATA_DIR=DATA_DIR, RUN_DIR=RUN_DIR, LOG_DIR=LOG_DIR,
                  ADAPTER=os.path.join(RUN_DIR, "final.pt"), AVATAR_PORT=str(AVATAR_PORT))
if GPUS != "auto":
    os.environ["CUDA_VISIBLE_DEVICES"] = GPUS
''' + HELPERS + r'''
print("repo :", REPO_URL, "->", REPO_DIR)
print("data :", DATA_DIR)
print("run  :", RUN_DIR)
'''),
md("n2-03", "## 2 · GPUs, disk, memory"),
code("n2-04", COMMON_GPU_CHECK + r'''
NGPU = len(g)
print("training will use %d GPU(s)%s" % (NGPU, " with DDP" if NGPU > 1 else ""))
'''),
md("n2-05", "## 3 · System packages"),
code("n2-06", APT),
md("n2-07", "## 4 · Clone / update the project"),
code("n2-08", CLONE),
md("n2-09", "## 5 · Python environment  *(skipped if Notebook 1 already built it on this volume)*"),
code("n2-10", SETUP_ENV),
md("n2-11", r'''
## 6 · Pretrained weights  *(public, ~0.6 GB)*

`weights/mimi.safetensors` (Mimi codec — kept if Notebook 1 already linked PersonaPlex's copy),
`motion_student_38M.pt` (warm start) and `renderer_narrow.pt` (previews, service), sha256-checked.
'''),
code("n2-12", r'''sh("bash scripts/prepare_student.sh")'''),
md("n2-13", r'''
## 7 · Load and check the dataset

Summary of Notebook 1's output; the Mimi checkpoint that made the features must be the one the
service will load (checked by sha256). Missing features are computed now on all GPUs (idempotent).
'''),
code("n2-14", r'''
assert os.path.isdir(DATA_DIR) and any(f.endswith(".json") and f.startswith("s") for f in os.listdir(DATA_DIR)), \
    "no dataset in %s - run Notebook 1 first (or set DATA_DIR to where it is)" % DATA_DIR
for marker in ("DATASET_READY.json", "DATASET_STATUS.json"):
    p = os.path.join(DATA_DIR, marker)
    if os.path.exists(p):
        st = json.load(open(p))
        print(marker, "->", {k: st.get(k) for k in ("ready", "sessions", "hours_speech", "target_hours", "n_invalid", "checked")})
        break
else:
    print("!! Notebook 1 did not mark this dataset (section 12) - training continues with what exists")
env_py("-m qwen_avatar.dataset %s" % shlex.quote(DATA_DIR))
mimi_check = r"""
import json, sys
from pathlib import Path
from qwen_avatar.extract_features import file_sha256
spec_p = Path(sys.argv[1]) / "features.json"
have = file_sha256(sys.argv[2])
want = json.loads(spec_p.read_text()).get("mimi_sha256") if spec_p.exists() else None
print("weights/mimi.safetensors sha256", have[:16], "| features made with", (want or "-")[:16])
if want and want != have:
    print("MISMATCH: the features were made with another Mimi. The runtime must use the same file.")
    print("Fix: copy Notebook 1's weights/mimi.safetensors here, or recompute: bash scripts/features.sh --force")
    sys.exit(1)
print("Mimi OK")
"""
open("/tmp/qa_mimi_check.py", "w").write(mimi_check)
env_py("/tmp/qa_mimi_check.py %s %s" % (shlex.quote(DATA_DIR), shlex.quote(os.path.join(REPO_DIR, "weights", "mimi.safetensors"))))
t0 = time.time()
sh("bash scripts/features.sh --n_aug %d" % N_AUG)
note("dataset checked, features complete (%.1f min)" % ((time.time() - t0) / 60))
'''),
md("n2-15", "### Self-test\n\nUnit tests + offline features == runtime streaming features."),
code("n2-16", r'''sh("bash scripts/selftest.sh")'''),
md("n2-17", r'''
## 8 · Smoke test: multi-GPU training, checkpoint and resume  *(~3 min, synthetic data)*

Trains the real model for a few steps on a tiny synthetic dataset with **all GPUs**, then resumes it,
so a DDP / NCCL / memory problem shows up in minutes instead of hours. Uses `runs/_smoke` and
`data/_smoke`, deleted afterwards.

Before multi-GPU training, `scripts/train.sh` checks that the GPUs can talk to each other (about 20 s,
up to ~1 min per failing setting). Many cloud pods hang in NCCL's direct GPU-to-GPU path, so it tries
default NCCL → `NCCL_P2P_DISABLE=1` → `+ NCCL_SHM_DISABLE=1` → gloo, uses the first that works
(remembered for this pod in `logs/train/dist_choice.txt`) and falls back to one GPU if none does.
Details: `logs/train/dist_check.log`.
'''),
code("n2-18", r'''
if SMOKE_TEST:
    smoke_data = os.path.join(REPO_DIR, "data", "_smoke"); smoke_run = os.path.join(REPO_DIR, "runs", "_smoke")
    sh("rm -rf %s %s" % (smoke_data, smoke_run))
    env_py("-m qwen_avatar.synthetic --out %s --sessions 8 --seconds 30" % smoke_data)
    sh("DATA_DIR=%s bash scripts/features.sh --n_aug 1" % smoke_data)
    common = ("DATA_DIR=%s RUN_DIR=%s bash scripts/train.sh --batch 8 --crop 96 --log_every 10 --eval_every 20 "
              "--ckpt_every 20 --freeze_steps 10 --warmup 5 --ss_start 20 --val_batches 2" % (smoke_data, smoke_run))
    sh(common + " --steps %d --resume never" % (20 * max(1, NGPU)))
    sh(common + " --steps %d" % (40 * max(1, NGPU)))
    log_txt = open(os.path.join(smoke_run, "train.log")).read()
    assert "RESUMED from" in log_txt, "resume did not happen"
    assert os.path.exists(os.path.join(smoke_run, "final.pt")), "no final.pt"
    print("\nSMOKE TEST PASSED: %d GPU(s), checkpoint + resume OK" % NGPU)
    sh("rm -rf %s %s" % (smoke_data, smoke_run))
    note("smoke test passed on %d GPU(s)" % NGPU)
'''),
md("n2-19", r'''
## 9 · Train  *(runs in the background)*

`scripts/train.sh` → `torchrun` on every GPU (or plain Python on one). It resumes automatically from
`runs/adapter/checkpoints/latest.pt` when `RESUME = True`. Re-run this cell after any interruption.

Logs: `runs/adapter/train.log` (losses, validation, lr, crops/s, ETA, GPU use), `metrics.jsonl`,
`logs/train/train.out` (all ranks, errors), `logs/gpu_train.csv`.
'''),
code("n2-20", r'''
sh("pkill -f '[q]wen_avatar.train'; pkill -f '[q]wen_avatar.monitor --out .*gpu_train'; sleep 3", check=False)
if not RESUME and os.path.isdir(RUN_DIR):
    old = RUN_DIR + time.strftime("_old_%Y%m%d_%H%M%S")
    os.rename(RUN_DIR, old)
    print("previous run moved to", old)
ckpt = os.path.join(RUN_DIR, "checkpoints", "latest.pt")
print("resuming from", ckpt) if os.path.exists(ckpt) else print("starting a new run")
bg("bash scripts/gpumon.sh train", os.path.join(LOG_DIR, "gpumon_train.out"))
args = "--steps %d --batch %d --lookahead %d --context %d %s %s" % (
    STEPS, BATCH, LOOKAHEAD, CONTEXT, "" if RESUME else "--resume never", EXTRA_TRAIN_ARGS)
bg("bash scripts/train.sh " + args, os.path.join(LOG_DIR, "train", "train.out"))
time.sleep(60)
sh("tail -15 %s" % os.path.join(LOG_DIR, "train", "train.out"), check=False)
note("training started: " + args)
'''),
md("n2-21", "## 10 · Progress  *(re-run any time)*\n\nLatest losses, held-out validation, ETA, GPU use, and the curves. `free_nmse` is the deployment-like (free-running) error on held-out sessions — lower is better; `lag` should stay at 0 frames."),
code("n2-22", r'''
from IPython.display import Image, display
def train_progress(n=6):
    sh("tail -%d %s 2>/dev/null; echo; grep -aE 'Traceback|Error|ERROR' %s | tail -5"
       % (n, os.path.join(RUN_DIR, "train.log"), os.path.join(LOG_DIR, "train", "train.out")), check=False, quiet=True)
    env_py("-m qwen_avatar.plot_metrics --run %s" % shlex.quote(RUN_DIR))
    png = os.path.join(RUN_DIR, "curves.png")
    if os.path.exists(png):
        display(Image(png))
    sh("nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader", check=False, quiet=True)
train_progress()
'''),
md("n2-23", "### Wait until training is finished\n\nPrints progress every 10 minutes. Interrupting (■) only stops watching."),
code("n2-24", r'''
try:
    while True:
        running = subprocess.run(["bash", "-c", "pgrep -f '[q]wen_avatar.train'"], capture_output=True).returncode == 0
        if not running:
            break
        sh("tail -2 %s" % os.path.join(RUN_DIR, "train.log"), check=False, quiet=True)
        time.sleep(600)
except KeyboardInterrupt:
    print("stopped watching; training continues")
done = os.path.exists(os.path.join(RUN_DIR, "adapter_info.json"))
print("training finished" if done else "training is not running and did not finish - see logs/train/train.out, then re-run section 9 (it resumes)")
if done:
    print(open(os.path.join(RUN_DIR, "adapter_info.json")).read())
    train_progress(3)
note("training watch ended, finished=%s" % done)
'''),
md("n2-25", "## 11 · Evaluate the final adapter on held-out sessions, per feature variant"),
code("n2-26", r'''sh('. scripts/env.sh && "$PY" -m qwen_avatar.train --data "$DATA_DIR" --eval_only "$ADAPTER"')'''),
md("n2-27", r'''
## 12 · Previews: teacher | adapter, side by side

Held-out sessions rendered with the production renderer — left the PersonaPlex teacher, right the
adapter driven only by the audio — plus the lip-sync lag measured from the audio alone (0 frames =
in sync). Add your own Qwen3-TTS clip with `--wav path.wav`.
'''),
code("n2-28", r'''
from IPython.display import Video, display
sh("bash scripts/preview.sh --sessions 3 --wav tools/test_question.wav")
pv = os.path.join(RUN_DIR, "previews")
for f in sorted(os.listdir(pv)):
    if f.endswith(".mp4"):
        print(f)
        display(Video(os.path.join(pv, f), embed=True, width=640 if "vs" in f else 320))
'''),
md("n2-29", r'''
## 13 · Real-time service check (exactly what the Qwen voice assistant does)

Starts the avatar service with the trained adapter (`scripts/serve.sh`, port `AVATAR_PORT`), then
`qwen_avatar.check_service` connects like the Qwen server's `avatar_sink.py`: sends a TTS clause,
receives the A/V packets, checks sample-exact audio, one frame per 40 ms, decodable frames, real-time
pacing and barge-in cancel. **PASS** = the adapter is ready for the Qwen assistant.
'''),
code("n2-30", r'''
import urllib.request
sh("pkill -f '[q]wen_avatar.service'; sleep 2", check=False)
bg("bash scripts/serve.sh", os.path.join(LOG_DIR, "avatar_service.out"))
for _ in range(90):
    try:
        h = json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % AVATAR_PORT, timeout=3)); break
    except Exception:
        time.sleep(2)
else:
    sh("tail -30 %s" % os.path.join(LOG_DIR, "avatar_service.out"), check=False)
    raise RuntimeError("the avatar service did not start")
print("service up:", h)
sh('. scripts/env.sh && "$PY" -m qwen_avatar.check_service --url ws://127.0.0.1:%d --wav tools/test_question.wav' % AVATAR_PORT)
sh("grep -a 'engine ready\\|warmup' %s" % os.path.join(LOG_DIR, "avatar_service.out"), check=False)
'''),
md("n2-31", r'''
### Connect the Qwen voice assistant

The service is now running on this pod (`127.0.0.1:%d`, leave it running). In the Qwen repository:

* the avatar-aware Qwen files are in `integration/qwen_duplex/` of this project
  (`bash integration/apply_to_qwen_repo.sh /path/to/qwen_repo` installs them into a fresh clone);
* `aiden_runpod.ipynb`: set `AVATAR_ORIGIN = "ws://127.0.0.1:8999"` in its configuration cell, or
  `AVATAR_ORIGIN=ws://127.0.0.1:8999 bash scripts/run_server.sh`;
* the Qwen server prints `AVATAR_CONNECTED ws://127.0.0.1:8999 lookahead=160ms ...`; open its page
  and talk — replies come back as lip-synced video; barge-in cancels audio and video together.

To run the service later (e.g. after a pod restart): `bash scripts/serve.sh` in the project folder
(`ADAPTER=/path/to/final.pt` to choose another adapter).
''' .replace("%d", "8999")),
md("n2-32", "## 14 · Export the final adapter"),
code("n2-33", r'''
exp = os.path.join(RUN_DIR, "export")
os.makedirs(exp, exist_ok=True)
for f in ("final.pt", "adapter_info.json", "curves.png", "train.log", "metrics.jsonl"):
    if os.path.exists(os.path.join(RUN_DIR, f)):
        shutil.copy2(os.path.join(RUN_DIR, f), exp)
shutil.copy2(os.path.join(DATA_DIR, "features.json"), exp)
open(os.path.join(exp, "README.txt"), "w").write(
    "final.pt = audio->motion adapter (CausalMotionStudent pack with 'audio_features').\n"
    "Run: ADAPTER=%s bash scripts/serve.sh   (needs weights/mimi.safetensors with the sha256 in features.json\n"
    "and weights/renderer_narrow.pt: bash scripts/prepare_student.sh)\n" % os.path.join(exp, "final.pt"))
sh("ls -la %s; sha256sum %s/final.pt" % (exp, exp))
note("adapter exported to %s" % exp)
'''),
md("n2-34", "## 15 · Stop"),
code("n2-35", r'''
# stops training (resumable from the last checkpoint), the GPU logger and the avatar service
sh("pkill -f '[q]wen_avatar.train'; pkill -f '[q]wen_avatar.monitor'; pkill -f '[q]wen_avatar.service'; sleep 3; "
   "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader", check=False)
'''),
md("n2-36", r'''
## Troubleshooting

| symptom | what to do |
|---|---|
| `no dataset in ...` | run Notebook 1 first, or set `DATA_DIR` to its `data/teacher` folder (same network volume) |
| `Mimi ... MISMATCH` | use the same `weights/mimi.safetensors` as Notebook 1, or `bash scripts/features.sh --force` |
| smoke test fails with NCCL errors / timeouts | `scripts/train.sh` picks a working GPU-communication setting automatically (see `logs/train/dist_check.log`); to force one: `NCCL_P2P_DISABLE=1`, `DIST_BACKEND=gloo`, or `GPUS = "0"` (single GPU) |
| CUDA OOM | lower `BATCH` (e.g. 16); with N GPUs the global batch is N × `BATCH` |
| training stopped (pod restart, crash) | re-run section 9: it resumes from `checkpoints/latest.pt` |
| `free_nmse` rising while `val_loss` falls | normal early on (scheduled sampling starts at 3000); `final.pt` is the best free-running checkpoint |
| previews out of sync (`lag` ≠ 0) | check the `lag_frames_median` in `adapter_info.json`; `--lookahead 3` trades 80 ms latency for accuracy |
| service check: pace > 1.3× real time | another process is using the GPU; the service needs only a few ms per 80 ms step on a free GPU |
'''),
]

OUT.mkdir(parents=True, exist_ok=True)
for name, cells in (("01_generate_dataset.ipynb", nb1), ("02_train_adapter.ipynb", nb2)):
    with open(OUT / name, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(notebook(cells), indent=1, ensure_ascii=False) + "\n")
    print("wrote", OUT / name, len(cells), "cells")
