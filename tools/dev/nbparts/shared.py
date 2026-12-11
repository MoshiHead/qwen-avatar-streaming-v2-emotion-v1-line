"""Shared notebook cells (helpers, GPU, project, env, weights)."""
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

