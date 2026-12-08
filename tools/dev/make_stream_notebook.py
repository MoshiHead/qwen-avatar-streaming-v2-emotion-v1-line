"""Builds notebooks/03_stream_avatar_assistant.ipynb: the Aiden (Qwen) voice assistant + the avatar.

    python tools/dev/make_stream_notebook.py /path/to/qwen_repo/aiden_runpod.ipynb notebooks

The Aiden part is the Qwen repository's own, tested RunPod notebook (installs, downloads, checks,
public URL, server start, live tests), taken cell by cell with these changes:
  * its configuration cell (which holds keys) is replaced by this notebook's own; no key is copied;
  * the avatar-aware Qwen files (integration/qwen_duplex) are installed after the clone (5b);
  * the live end-to-end test also accepts avatar replies and checks that video arrives;
  * stop / status / troubleshooting also cover the avatar service.
Added: the avatar sections (A1-A6): project environment, renderer + Mimi weights, the trained
adapter from Hugging Face (checksum + Mimi check), the avatar service, its protocol check with the
real Aiden voice, and a rendered preview.
Every patch must match exactly once, and the result is scanned for anything that looks like a key.
"""
import json
import re
import sys
from pathlib import Path

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
ADAPTER_REPO = "Darknsu/qwen-motion-adapter-v1"
ADAPTER_SHA256 = "91a3ddb294c190702f2b9b1e78c368b7fdc5d869b308351fbd450e11f5016637"
PROJECT_URL = "https://github.com/MoshiHead/new-qwen-motion-adapter-ready.git"

aiden = json.loads(SRC.read_text(encoding="utf-8"))["cells"]
texts = ["".join(c["source"]) for c in aiden]


def find(marker, kind="code"):
    hits = [i for i, (c, t) in enumerate(zip(aiden, texts)) if c["cell_type"] == kind and marker in t]
    assert len(hits) == 1, (marker, hits)
    return hits[0]


def patch(text, old, new, count=1):
    assert text.count(old) == count, (old[:80], text.count(old))
    return text.replace(old, new)


_n = [0]


def cell(kind, text):
    _n[0] += 1
    c = {"cell_type": kind, "id": "s3-%03d" % _n[0], "metadata": {}, "source": text.strip("\n").splitlines(True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def md(text):
    return cell("markdown", text)


def code(text):
    return cell("code", text)


def take(i, text=None):
    return cell(aiden[i]["cell_type"], texts[i] if text is None else text)


# ------------------------------------------------------------------------------- locate Aiden cells
I_CONF = find("USER CONFIGURATION")
I_HELP = find("def stop_aiden(")
I_S3 = find('header("Section 3 · System and GPU check")')
I_S5 = find('header("Section 5 · Repository")')
I_S10 = find('header("Section 10 · Checkpoint, base model and unit tests")')
I_S11B = find('header("Section 11b · TTS model comparison (0.6B vs 1.7B)")')
I_S12 = find('header("Section 12 · Public access")')
I_S13 = find('header("Section 13 · Start the Aiden server")')
I_S14 = find('header("Section 14 · Live end-to-end tests")')
I_S15 = find('header("Section 15 · Open Aiden")')
I_S16 = find('header("Section 16 · Status")')
I_S17 = find("STOP_AIDEN = False")
I_S15MD = find("## 15 · Open Aiden and talk", "markdown")
I_TROUBLE = find("## 18 · Troubleshooting", "markdown")
assert I_CONF == 2 and I_HELP == 4 and aiden[0]["cell_type"] == "markdown" and aiden[1]["cell_type"] == "markdown"

# ------------------------------------------------------------------------------- new cells
INTRO = r'''
# Streaming: Aiden voice assistant + lip-synced avatar (trained audio → motion adapter)

This notebook takes a fresh RunPod GPU pod to a running **Aiden** voice assistant **with a real-time talking-head avatar**, driven by the adapter you trained:

```
mic ─► Whisper + Mimi prosody ─► Qwen3.5-4B thinker ─► Qwen3-TTS "Aiden" voice
                                                            │ every spoken clause
                                                            ▼
             avatar service (this project):  Mimi features ─► adapter final.pt ─► IMTalker renderer
                                                            │ JPEG frame + its 40 ms of audio, 25 fps
                                                            ▼
                         browser: video and voice played on one clock (lip sync), barge-in stops both
```

* **Aiden** = the Qwen repository (`MoshiHead/qwen_backbone_pipeline_s_code_original_update_v2`) and its own tested RunPod setup (Sections 2–17).
* **Avatar** = this project (`MoshiHead/new-qwen-motion-adapter-ready`) with the trained adapter **`Darknsu/qwen-motion-adapter-v1` → `final.pt`** from Hugging Face (Sections 5b and A1–A6). No PersonaPlex at runtime.

### How to use
1. Create a pod that meets the requirements below, and **expose HTTP port 8998** (or let the notebook use a Cloudflare tunnel).
2. Upload this notebook to `/workspace` in JupyterLab.
3. Optional keys: pod environment variables `HF_TOKEN` (higher download limits) and `TAVILY_API_KEY` (web search). Otherwise the notebook asks once in a hidden box; press **Enter** to skip. **Never type keys into the configuration cell of a notebook you share.**
4. **Run → Run All Cells.** Each section prints ✅ / ⚠️ / ❌ and stops on a real problem with an explanation.
5. Open the URL printed in **Section 15**, click **Enable mic** and talk. **Use headphones.** The avatar speaks Aiden's replies.

Every step is idempotent: re-running skips finished work. After a pod restart, Run All takes about 8–10 minutes (everything on `/workspace` is reused).

## Pod requirements

| | Requirement | Notes |
|---|---|---|
| GPU | NVIDIA, compute capability **≥ 8.0** | RTX 3090/4090/5090, A5000/A6000, L4, L40S, A40, A100, H100 … |
| VRAM | **one GPU with ≥ 24 GB**, or two GPUs | Aiden ≈ 16.5 GB (0.6B TTS) + avatar ≈ 1.5–2 GB. Two GPUs: thinker on one, voice + avatar on the other |
| Driver | CUDA ≥ 12.8 for RTX 50xx | the notebook picks cu128 / cu126 |
| Volume | **≥ 80 GB** at `/workspace` | Aiden models ≈ 19 GB + its two envs ≈ 13 GB; avatar env ≈ 12 GB + weights ≈ 1 GB |
| Port | HTTP **8998** exposed | otherwise a Cloudflare quick tunnel or SSH (Section 12) |

| Stage | First run | Re-run |
|---|---|---|
| Aiden install + models + checks (2–11) | 15–25 min | 2–4 min |
| Avatar env + weights + adapter + checks (A1–A6) | 6–10 min | 1–2 min |
| Server start + live tests (13–14) | 4–6 min | 4–6 min |
'''

CONF_MD = r'''
## 1 · Configuration

The only cell you normally edit. **No keys here**: they come from the pod environment or a hidden prompt (Section 6).
'''

CONF = r'''
# ============================ USER CONFIGURATION ============================
# ---- the avatar: this project + the trained adapter
PROJECT_URL    = "''' + PROJECT_URL + r'''"
PROJECT_BRANCH = ""                      # "" = default branch
PROJECT_DIR    = "/workspace/new-qwen-motion-adapter-ready"   # persistent
USE_AVATAR     = True                    # False = Aiden with plain browser audio (no video)
ADAPTER_REPO   = "''' + ADAPTER_REPO + r'''"   # Hugging Face model repo with the adapter
ADAPTER_FILE   = "final.pt"
ADAPTER_REVISION = ""                    # "" = latest; or a commit hash to pin it
ADAPTER_SHA256 = "''' + ADAPTER_SHA256 + r'''"
                                         # expected checksum of final.pt; "" = do not check
                                         # (set "" after uploading a NEW adapter to the same repo)
AVATAR_PORT    = 8999                    # local only (127.0.0.1); the browser never connects here
AVATAR_GPU     = "auto"                  # "auto" = the GPU that runs Aiden's voice (TTS); or an index
MOTION_GAIN    = None                    # None = the adapter's suggested gain; e.g. 1.2 = livelier mouth
SHOW_PREVIEW   = True                    # Section A6: render Aiden's test sentence through the avatar

# ---- Aiden (Qwen voice assistant)
REPO_URL    = "https://github.com/MoshiHead/qwen_backbone_pipeline_s_code_original_update_v2.git"
REPO_BRANCH = "main"
WORKSPACE   = "/workspace"   # RunPod persistent volume (falls back to $HOME, which is NOT persistent)
PORT        = 8998           # the port to expose as an HTTP port for RunPod-proxy access

# How you reach Aiden from your computer:
#   "auto"       RunPod HTTPS proxy if PORT is exposed on this pod, else a Cloudflare quick tunnel
#   "runpod"     RunPod HTTPS proxy only   -> https://<POD_ID>-<PORT>.proxy.runpod.net
#   "cloudflare" Cloudflare quick tunnel   -> https://<random>.trycloudflare.com (no pod changes)
#   "ssh"        loopback only; forward the port with `ssh -L` and open http://localhost:<PORT>
ACCESS_MODE = "auto"
REQUIRE_ACCESS_CODE = None   # None = automatic: ON for public URLs, OFF for ssh. True/False to force.

ENABLE_WEB_SEARCH  = True    # Tavily web search, used only when a key is configured (Section 6)
PROMPT_FOR_SECRETS = True    # ask for missing optional keys in a hidden input box (Enter = skip)

# Keys: leave these EMPTY. Use pod environment variables (HF_TOKEN, TAVILY_API_KEY) or the hidden
# prompt of Section 6 instead; anything typed here is visible to everyone who sees the notebook.
HF_TOKEN_VALUE       = ""
TAVILY_API_KEY_VALUE = ""

# GPU placement. "auto": two suitable GPUs -> thinker on one, TTS/ASR/Mimi on the other; else one GPU.
GPU_PLAN    = "auto"         # "auto" | "single" | "split"
THINKER_GPU = None           # force a GPU index for the Qwen thinker (None = automatic)
VOICE_GPU   = None           # force a GPU index for TTS + ASR + Mimi (None = automatic)
IGNORE_VRAM_CHECK = False    # try to start even if free VRAM looks too small

# Text-to-speech model: "0.6b" (default, ~2 GB less VRAM) or "1.7b" (the original model)
TTS_MODEL          = "0.6b"
KEEP_TTS_FALLBACK  = True    # also download the 1.7B; the worker falls back to it if the 0.6B fails
RUN_TTS_COMPARISON = False   # Section 11b: measure 0.6B vs 1.7B (~5-8 min); not needed for streaming

RUN_COMPONENT_TESTS = True   # TTS -> ASR + prosody round trip before the server starts (~3-5 min)
RUN_LIVE_TESTS      = True   # end-to-end text, tool, voice, avatar, backchannel and barge-in tests
FORCE_REINSTALL     = False  # rebuild Aiden's two Python environments from scratch

# The Aiden server sends every spoken clause to the avatar service here (Section 13).
AVATAR_ORIGIN = ("ws://127.0.0.1:%d" % AVATAR_PORT) if USE_AVATAR else ""
# ============================================================================
print("Configuration loaded%s. Next: run the helper cell." % (" (avatar ON)" if USE_AVATAR else " (avatar OFF)"))
'''

AV_HELPERS = r'''
# ---------------------------------------------------------------- avatar helpers (this notebook)
PROJECT      = Path(PROJECT_DIR)
AVATAR_LOG   = LOGS / "avatar_service.log"
AVATAR_PID   = RT / "avatar.pid"
AVATAR_STATE = RT / "avatar.json"             # adapter path, checksums, check results
AVATAR_NEEDLE = "qwen_avatar.service"         # in the service's command line

def project_env(extra=None):
    """Environment for this project's scripts: no keys, its own Hugging Face cache."""
    env = os.environ.copy()
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "TAVILY_API_KEY", "TAVILY_KEY_FILE",
              "ACCESS_CODE_FILE", "PUBLIC_ORIGIN", "AVATAR_ORIGIN", "HOST", "PORT", "PYTHONPATH"):
        env.pop(k, None)
    env.update({"HF_HOME": str(PROJECT / "hf"), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
    env.update(extra or {})
    return env

def psh(cmd, extra=None, **kw):
    """Run `cmd` in the project folder with scripts/env.sh sourced (PY, W, PYTHONPATH ...)."""
    return sh(f"cd '{PROJECT}' && . scripts/env.sh && {cmd}", env=project_env(extra), **kw)

def avatar_state():
    return json.loads(AVATAR_STATE.read_text()) if AVATAR_STATE.exists() else {}

def save_avatar_state(**kv):
    st = avatar_state()
    st.update(kv)
    AVATAR_STATE.write_text(json.dumps(st, indent=1))

def avatar_health(timeout=3):
    status, body = http_get(f"http://127.0.0.1:{AVATAR_PORT}/health", timeout=timeout)
    if status != 200:
        return None
    try:
        return json.loads(body)
    except ValueError:
        return None

def avatar_gpu(plan=None):
    if str(AVATAR_GPU).strip().lower() != "auto":
        return int(AVATAR_GPU)
    plan = plan or load_plan()
    return int(plan["voice_gpu"])

def stop_avatar(quiet=False):
    """Stop the avatar service started by this notebook (or any other qwen_avatar.service)."""
    stopped = []
    if AVATAR_PID.exists():
        try:
            if _terminate(int(AVATAR_PID.read_text().strip())):
                stopped.append("avatar service")
        except ValueError:
            pass
        AVATAR_PID.unlink(missing_ok=True)
    for pid in _pids_matching([AVATAR_NEEDLE]):
        if _terminate(pid):
            stopped.append(f"pid {pid}")
    if not quiet:
        (ok("Stopped: " + ", ".join(stopped)) if stopped else info("No running avatar service found."))
    return stopped

def avatar_errors(max_lines=80):
    """The avatar log's error reports (tracebacks, FATAL/ERROR lines), oldest first: the cause
    is usually the FIRST traceback, which a plain log tail no longer shows."""
    try:
        lines = AVATAR_LOG.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    keep, in_tb = [], False
    for l in lines:
        if l.startswith("Traceback (most recent call last)") or "[qwen_avatar] ERROR" in l \
                or "FATAL" in l:
            in_tb = l.startswith("Traceback") or "ERROR in the producer" in l
            keep.append(l)
        elif in_tb:
            keep.append(l)
            if l and not l.startswith((" ", "Traceback")):   # "SomeError: message" ends a traceback
                in_tb = False
        if len(keep) >= max_lines:
            break
    return "\n".join(keep)

def avatar_report(h=None, tail=30):
    """Print what is known about a failing avatar service: health, first errors, log tail."""
    h = h if h is not None else avatar_health()
    if h:
        print("health: " + json.dumps({k: h.get(k) for k in ("ok", "producer_alive", "ready", "error",
              "steps", "errors", "agent", "viewer", "active", "segments")}))
    else:
        print("health: the service does not answer /health")
    err = avatar_errors()
    if err:
        print("\n--- avatar service errors (first ones) ---\n" + err)
    print(f"\n--- avatar service log (last {tail} lines) ---\n" + log_tail(AVATAR_LOG, tail))

ok("Avatar helpers loaded (project folder %s)." % PROJECT)
'''

S5B_MD = r'''
## 5b · Avatar project and the avatar-aware Qwen files

* Clones (or updates) **this project** into `PROJECT_DIR`. Generated folders (`env/`, `weights/`, `hf/`, `logs/`) are kept on updates.
* Installs the Qwen-side avatar bridge from `integration/qwen_duplex/` into the Aiden checkout (`code/duplex/`): `avatar_sink.py` (talks to the avatar service), `live_session.py`, `server.py`, `page.html` (the browser A/V player), `search_cache.py` (reuses web-search results for repeated or reworded questions) and their tests. The copy on GitHub is an older bridge for a different avatar protocol, so this step is required. Section 5 restores the committed files before updating, so the update always fast-forwards; this cell then re-applies the bridge.
'''

S5B = r'''
header("Section 5b · Avatar project + avatar-aware Qwen files")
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

need = ["scripts/env.sh", "scripts/setup_env.sh", "scripts/prepare_student.sh", "scripts/serve.sh",
        "src/niloys/qwen_avatar/service.py", "src/niloys/qwen_avatar/engine.py",
        "src/niloys/qwen_avatar/check_service.py", "src/niloys/qwen_avatar/preview.py",
        "src/niloys/student/model.py", "src/niloys/student/renderer.py",
        "src/moshi_pkg/moshi/models/loaders.py", "tools/test_question.wav",
        "integration/apply_to_qwen_repo.sh"]
BRIDGE = ["avatar_sink.py", "live_session.py", "server.py", "page.html", "avatar_page.html", "test_avatar_sink.py",
          "search_cache.py", "test_search_cache.py"]   # web-search reuse (same question asked again / reworded)
need += [f"integration/qwen_duplex/{f}" for f in BRIDGE]
missing = [f for f in need if not (PROJECT / f).is_file()]
if missing:
    fail(f"The avatar project is missing {missing}. Check PROJECT_URL / PROJECT_BRANCH.")
ok(f"All {len(need)} avatar project files present.")

if USE_AVATAR:
    rc, out = sh(f"bash '{PROJECT}/integration/apply_to_qwen_repo.sh' '{REPO}'", quiet=True)
    differ = [f for f in BRIDGE if (PROJECT / "integration/qwen_duplex" / f).read_bytes()
              != (REPO / "code/duplex" / f).read_bytes()]
    if differ:
        fail(f"Installing the avatar bridge failed for {differ}:\n{out}")
    sh(f"rm -f '{REPO}'/code/duplex/*.bak-*", check=False, quiet=True)   # originals are in git
    if "--avatar-origin" not in (REPO / "scripts/run_server.sh").read_text():
        fail("scripts/run_server.sh of the Aiden repository does not pass AVATAR_ORIGIN; "
             "this Aiden version cannot talk to the avatar.")
    ok("Avatar bridge installed in code/duplex: " + ", ".join(BRIDGE))
else:
    info("USE_AVATAR=False: the Aiden code is left as committed (browser audio only).")
'''

S10B = r'''
header("Section 10b · Avatar bridge tests (no GPU)")
if not USE_AVATAR:
    info("USE_AVATAR=False: skipped.")
else:
    rc, out = sh(f"cd '{REPO}/code/duplex' && '{PY_V}' -m unittest -v test_avatar_sink 2>&1",
                 check=False, quiet=True, env=aiden_env(load_plan()))
    summary = [l for l in out.splitlines() if l.startswith(("Ran ", "OK", "FAILED"))]
    if rc != 0:
        print(out[-4000:])
        fail("The avatar bridge tests failed (output above).")
    ok("Avatar bridge tests (protocol, reconnect, cancel, relay): " + " · ".join(summary))
'''

A_MD = r'''
# Avatar (A1–A6)

The avatar service turns every clause Aiden speaks into lip-synced video:
**Qwen3-TTS audio → Mimi encoder features (12.5 Hz) → adapter (160 ms lookahead) → distilled IMTalker renderer → JPEG frame + its 40 ms of audio**.
It runs in this project's own Python 3.10 environment, listens only on `127.0.0.1:AVATAR_PORT`, and uses ≈ 1.5–2 GB of VRAM and a few ms per 80 ms of speech.
'''

A1_MD = r'''
## A1 · Avatar: system packages and Python environment

`ffmpeg` (previews), `libsndfile1` (audio files), `libgl1` / `libglib2.0-0` (OpenCV), then `scripts/setup_env.sh`: a Python 3.10 environment in `PROJECT_DIR/env` with torch 2.8 (CUDA 12.8) and the pinned packages of the production avatar. It is reused when already complete (about 1 min); the first build takes 5–8 min.
'''

A1 = r'''
header("Section A1 · Avatar environment")
if not USE_AVATAR:
    info("USE_AVATAR=False: skipped.")
else:
    pkgs = ["ffmpeg", "libsndfile1", "libgl1", "libglib2.0-0", "bzip2", "unzip", "ca-certificates"]
    missing = [p for p in pkgs if sh_out(f"dpkg-query -W -f='${{Status}}' {p} 2>/dev/null")
               != "install ok installed"]
    if missing:
        sudo = "" if os.geteuid() == 0 else ("sudo " if shutil.which("sudo") else None)
        if sudo is None:
            fail(f"Missing {missing} and not root / no sudo: install them in the pod image.")
        info("Installing: " + " ".join(missing))
        sh(f"{sudo}apt-get update -qq && DEBIAN_FRONTEND=noninteractive {sudo}apt-get install -y -qq "
           f"--no-install-recommends {' '.join(missing)}", quiet=True)
    ok("System packages present: " + ", ".join(pkgs))

    t0 = time.time()
    rc, out = sh(f"cd '{PROJECT}' && bash scripts/setup_env.sh", env=project_env(), quiet=True, tail=80)
    for line in out.splitlines():
        if "torch" in line and ("CUDA" in line or "TensorRT" in line):
            info(line.strip())
    ok(f"Avatar Python environment ready in {(time.time() - t0) / 60:.1f} min ({PROJECT / 'env'})")
'''

A2_MD = r'''
## A2 · Avatar weights: Mimi codec and the IMTalker renderer

`scripts/prepare_student.sh` downloads (public, SHA-256 checked) `weights/mimi.safetensors` (Kyutai Mimi, the audio encoder the adapter was trained with) and `weights/renderer_narrow.pt` (the distilled IMTalker renderer), plus the motion student used for training. Present files are kept.
'''

A2 = r'''
header("Section A2 · Avatar weights")
if not USE_AVATAR:
    info("USE_AVATAR=False: skipped.")
else:
    rc, out = psh("bash scripts/prepare_student.sh", quiet=True, tail=60)
    for line in out.splitlines():
        if line.startswith("    ") or "READY" in line:
            info(line.strip())
    for f in ("mimi.safetensors", "renderer_narrow.pt"):
        if not (PROJECT / "weights" / f).exists():
            fail(f"weights/{f} is missing after prepare_student.sh (output above).")
    ok("Mimi codec and IMTalker renderer ready in " + str(PROJECT / "weights"))
'''

A3_MD = r'''
## A3 · The trained adapter from Hugging Face

Downloads **`ADAPTER_REPO` / `ADAPTER_FILE`** (default `''' + ADAPTER_REPO + r'''` / `final.pt`, 147 MB) into `PROJECT_DIR/weights/adapter/`, then checks:

| check | why |
|---|---|
| SHA-256 = `ADAPTER_SHA256` | the exact file you uploaded (skip with `ADAPTER_SHA256 = ""`) |
| it is an audio → motion adapter pack (`cfg`, `model`, `audio_features`) | not some other checkpoint |
| its Mimi checksum = `weights/mimi.safetensors` | the adapter only lip-syncs correctly with the Mimi encoder it was trained with |

The file is opened with `weights_only=True` (no code execution). A private repo works when a Hugging Face token is configured (Section 6).
'''

A3 = r'''
header("Section A3 · Trained adapter")
if not USE_AVATAR:
    info("USE_AVATAR=False: skipped.")
else:
    ADAPTER_DIR = PROJECT / "weights" / "adapter" / ADAPTER_REPO.replace("/", "__")
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    GET_ADAPTER = r"""
import hashlib, json, os, sys
repo, fname, rev, dest, want, mimi = sys.argv[1:7]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()
from huggingface_hub import hf_hub_download
token = os.environ.pop("ADAPTER_HF_TOKEN", "") or False
r = {"errors": []}
path = os.path.join(dest, fname)
if not (os.path.isfile(path) and want and sha(path) == want):      # already there and verified
    for attempt in range(3):
        try:
            path = hf_hub_download(repo, fname, revision=rev or None, local_dir=dest, token=token)
            break
        except Exception as e:
            r["errors"].append(f"download attempt {attempt + 1}: {e!r}"[:400])
    else:
        print("ADAPTER " + json.dumps(r)); sys.exit(0)
r["errors"] = []
r["path"], r["bytes"], r["sha256"] = path, os.path.getsize(path), sha(path)
try:
    import torch
    pk = torch.load(path, map_location="cpu", weights_only=True)
    r["keys"] = sorted(pk.keys())
    af = pk.get("audio_features") or {}
    r.update(step=pk.get("step"), gain=pk.get("suggested_gain"), cfg=pk.get("cfg"),
             eval={k: v for k, v in (pk.get("eval") or {}).items() if isinstance(v, (int, float))},
             feature_kind=af.get("kind"), context=af.get("context"), lookahead=af.get("lookahead"),
             adapter_mimi=af.get("mimi_sha256"), params=sum(t.numel() for t in pk["model"].values()))
except Exception as e:
    r["errors"].append(f"load: {e!r}"[:400])
try:
    r["mimi_sha256"] = sha(mimi)
except OSError as e:
    r["errors"].append(f"weights/mimi.safetensors: {e!r} (run Section A2)"[:400])
print("ADAPTER " + json.dumps(r))
"""
    (CHECKS / "get_adapter.py").write_text(GET_ADAPTER)
    extra = {}
    if HF_TOKEN_FILE.exists() and HF_TOKEN_FILE.read_text().strip():
        extra["ADAPTER_HF_TOKEN"] = HF_TOKEN_FILE.read_text().strip()     # never printed
    args = " ".join(shlex.quote(str(a)) for a in (ADAPTER_REPO, ADAPTER_FILE, ADAPTER_REVISION, ADAPTER_DIR,
                                                  ADAPTER_SHA256, PROJECT / "weights" / "mimi.safetensors"))
    rc, out = psh(f'"$PY" {shlex.quote(str(CHECKS / "get_adapter.py"))} {args}', extra=extra,
                  quiet=True, check=False)
    line = next((l for l in reversed(out.splitlines()) if l.startswith("ADAPTER ")), None)
    if line is None:
        print(out[-3000:])
        fail("The adapter check crashed (output above).")
    r = json.loads(line[8:])
    if r["errors"]:
        fail(f"Could not get {ADAPTER_REPO}/{ADAPTER_FILE}: {r['errors']} "
             "(repo name, file name, network; a private repo needs a Hugging Face token in Section 6).")
    ok(f"Downloaded {ADAPTER_REPO}/{ADAPTER_FILE}: {r['bytes'] / 1e6:.1f} MB -> {r['path']}")
    if ADAPTER_SHA256:
        if r["sha256"] != ADAPTER_SHA256:
            fail(f"SHA-256 of {ADAPTER_FILE} is {r['sha256']}, expected {ADAPTER_SHA256}. If you uploaded "
                 "a new adapter to the same repository, set ADAPTER_SHA256 to its checksum (or \"\").")
        ok(f"SHA-256 verified ({r['sha256'][:16]}…)")
    else:
        info(f"SHA-256 {r['sha256']} (not checked: ADAPTER_SHA256 is empty)")
    need = {"cfg", "model", "audio_features"}
    if not need <= set(r.get("keys", [])) or not str(r.get("feature_kind") or "").startswith("mimi_latent"):
        fail(f"{ADAPTER_FILE} is not an audio -> motion adapter pack (keys {r.get('keys')}).")
    if r.get("adapter_mimi") and r["adapter_mimi"] != r["mimi_sha256"]:
        fail(f"The adapter was trained with Mimi {r['adapter_mimi'][:16]}…, but weights/mimi.safetensors is "
             f"{r['mimi_sha256'][:16]}…: lip sync would be wrong. Delete weights/mimi.safetensors and re-run A2.")
    ev = r.get("eval", {})
    ok(f"Adapter: {r['params'] / 1e6:.1f} M parameters, training step {r['step']}, lookahead "
       f"{(r['lookahead'] or 0) * 80} ms, suggested gain {r['gain']:.2f}, Mimi checksum matches")
    if ev:
        info(f"held-out quality from training: motion correlation {ev.get('free_corr', float('nan')):.3f}, "
             f"lip-sync lag {ev.get('lag_frames_median', float('nan')):+.0f} frames, "
             f"amplitude {ev.get('free_amp', float('nan')):.2f}")
    ADAPTER_PATH = Path(r["path"])
    save_avatar_state(adapter=str(ADAPTER_PATH), adapter_repo=ADAPTER_REPO, adapter_sha256=r["sha256"],
                      adapter_step=r["step"], gain=r["gain"])
'''

A4_MD = r'''
## A4 · Start the avatar service

Starts `scripts/serve.sh` (→ `qwen_avatar.service`) with the downloaded adapter on `127.0.0.1:AVATAR_PORT`, pinned to `AVATAR_GPU` (default: the GPU of Aiden's voice). It runs **detached** from the kernel (log: `aiden_runtime/logs/avatar_service.log`); closing the browser or restarting the kernel does not stop it (Section 17 does). The first start compiles CUDA graphs and warms the renderer (about 20–60 s). The cell waits until the service's **producer thread** has pushed one full step (Mimi encoder → adapter → renderer → JPEG) through the real streaming path on the GPU (`"ready": true` in `/health`); if that fails it shows the error and stops here instead of later.
'''

A4 = r'''
header("Section A4 · Start the avatar service")
if not USE_AVATAR:
    info("USE_AVATAR=False: skipped.")
else:
    st = avatar_state()
    if not st.get("adapter") or not Path(st["adapter"]).is_file():
        fail("No verified adapter yet: run Section A3.")
    stop_avatar(quiet=True)
    time.sleep(1)
    if port_in_use(AVATAR_PORT):
        fail(f"Port {AVATAR_PORT} is used by another program. Free it or change AVATAR_PORT in Section 1.")
    gpu = avatar_gpu()
    argv = ["bash", str(PROJECT / "scripts/serve.sh")]
    if MOTION_GAIN:
        argv += ["--motion_gain", str(float(MOTION_GAIN))]
    env = project_env({"ADAPTER": st["adapter"], "AVATAR_PORT": str(AVATAR_PORT), "AVATAR_HOST": "127.0.0.1",
                       "CUDA_VISIBLE_DEVICES": str(gpu)})
    AVATAR_LOG.write_text("")
    before = gpu_used_gb().get(gpu, 0.0)
    proc = subprocess.Popen(argv, cwd=str(PROJECT), env=env, stdout=open(AVATAR_LOG, "a"),
                            stderr=subprocess.STDOUT, start_new_session=True)
    AVATAR_PID.write_text(str(proc.pid))
    info(f"Avatar service process {proc.pid} on GPU {gpu}; log: {AVATAR_LOG}")
    t0, h = time.time(), None
    while time.time() - t0 < 600:
        h = avatar_health()
        if h:
            break
        if proc.poll() is not None:
            print(log_tail(AVATAR_LOG, 60))
            fail(f"The avatar service exited (code {proc.returncode}); log above.")
        time.sleep(2)
    if not h:
        avatar_report(tail=60)
        fail("The avatar service did not answer /health within 10 min; log above.")
    if "ready" not in h:
        stop_avatar(quiet=True)
        fail("This avatar project checkout is outdated (no producer self-test). Re-run Section 5b "
             "to update it, then this cell.")
    while not h.get("ready") and time.time() - t0 < 600:
        if h.get("producer_alive") is False or proc.poll() is not None:
            break
        time.sleep(1)
        h = avatar_health() or h
    if not h.get("ready"):
        avatar_report(h, tail=40)
        stop_avatar(quiet=True)
        fail("The avatar service started but its streaming thread failed: "
             f"{h.get('error') or 'not ready within 10 min'}. Details above.")
    time.sleep(3)
    used = gpu_used_gb().get(gpu, 0.0) - before
    ok(f"Avatar service up and streaming-ready in {time.time() - t0:.0f} s on 127.0.0.1:{AVATAR_PORT}: "
       f"one step {h.get('self_test_ms')} ms, lookahead "
       f"{h.get('lookahead_ms')} ms, gain {h.get('gain')}, ≈ {max(used, 0):.1f} GB VRAM on GPU {gpu}")
    for l in log_tail(AVATAR_LOG, 40).splitlines():
        if any(k in l for k in ("ready", "warm", "WARNING", "ERROR", "mimi", "Mimi")):
            info(l.strip()[:200])
    save_avatar_state(gpu=gpu, port=AVATAR_PORT, started=time.strftime("%Y-%m-%d %H:%M:%S"))
'''

A5_MD = r'''
## A5 · Avatar protocol check (exactly what Aiden's server does)

`qwen_avatar.check_service` connects like Aiden's `avatar_sink.py`, sends a spoken clause (`QSPK`) and checks the returned A/V packets: **sample-exact audio, one frame per 40 ms, decodable JPEG frames, correct flags, real-time pacing, and barge-in cancel**. It runs twice: with the project's test question and with **Aiden's own Qwen3-TTS voice** recorded in Section 11. Run it before the Aiden server starts: the service accepts one agent, and a new connection replaces the old one. Each check takes about 15 s and is **hard-limited to 4 minutes**; on failure the cell prints the service's own error report.
'''

A5 = r'''
header("Section A5 · Avatar protocol check")
if not USE_AVATAR:
    info("USE_AVATAR=False: skipped.")
else:
    h = avatar_health()
    if not h:
        fail("The avatar service is not running: run Section A4.")
    if not h.get("ok", True) or h.get("ready") is False:
        avatar_report(h)
        fail("The avatar service is running but cannot stream (details above): re-run Section A4.")
    wavs = [("project test question", PROJECT / "tools/test_question.wav")]
    if (TESTAUDIO / "request.wav").exists():
        wavs.append(("Aiden's Qwen3-TTS voice", TESTAUDIO / "request.wav"))
    else:
        info("No Aiden test phrase yet (Section 11 makes it); checking with the project's test question only.")
    results = {}
    for label, wav in wavs:
        rc, out = psh(f'timeout -k 10 300 "$PY" -u -m qwen_avatar.check_service '
                      f'--url ws://127.0.0.1:{AVATAR_PORT} --wav {shlex.quote(str(wav))} --timeout 240',
                      check=False, quiet=True)
        verdict = next((l for l in out.splitlines() if l.startswith(("PASS", "FAIL"))),
                       "timed out" if rc in (124, 137) else f"exit {rc}")
        results[label] = verdict
        if rc != 0:
            print(out[-3000:])
            print()
            avatar_report()
            fail(f"Avatar protocol check with the {label}: {verdict}")
        ok(f"{label}: {verdict}")
        for l in out.splitlines():
            if l.strip() and not l.startswith(("PASS", "FAIL")):
                info(l.strip()[:200])
    save_avatar_state(check=results, checked=time.strftime("%Y-%m-%d %H:%M:%S"))
'''

A6_MD = r'''
## A6 · Preview: Aiden's voice through the avatar

Renders Aiden's test sentence (Qwen3-TTS, Section 11) with the adapter and the production renderer into an MP4 with sound, and reports the lip-sync lag measured from the audio (`0` frames = in sync). Watch it: the mouth should open on the syllables and close in pauses. Set `SHOW_PREVIEW = False` to skip.
'''

A6 = r'''
header("Section A6 · Avatar preview")
if not (USE_AVATAR and SHOW_PREVIEW):
    info("Skipped (USE_AVATAR / SHOW_PREVIEW is False).")
else:
    st = avatar_state()
    wav = TESTAUDIO / "request.wav"
    if not wav.exists():
        wav = PROJECT / "tools/test_question.wav"
    pv = RT / "avatar_preview"
    pv.mkdir(parents=True, exist_ok=True)
    gain = f" --gain {float(MOTION_GAIN)}" if MOTION_GAIN else ""
    rc, out = psh(f'"$PY" -u -m qwen_avatar.preview --student {shlex.quote(st["adapter"])} '
                  f'--renderer "$W/renderer_narrow.pt" --mimi "$W/mimi.safetensors" --device cuda '
                  f'--out {shlex.quote(str(pv))} --wav {shlex.quote(str(wav))}{gain}',
                  extra={"CUDA_VISIBLE_DEVICES": str(avatar_gpu())}, check=False, quiet=True)
    lines = [l for l in out.splitlines() if l.startswith("[preview]")]
    mp4 = pv / (wav.stem + ".student.mp4")
    if rc != 0 or not mp4.exists():
        print(out[-3000:])
        warn("The preview could not be rendered (output above). The live avatar is not affected.")
    else:
        for l in lines:
            ok(l.replace("[preview] ", ""))
        try:
            from IPython.display import Video, display
            display(Video(str(mp4), embed=True, width=384))
        except Exception as e:
            info(f"(video player unavailable: {e!r}); file: {mp4}")
'''

S13B = r'''
header("Section 13b · Avatar connected to Aiden?")
if not USE_AVATAR:
    info("USE_AVATAR=False: Aiden speaks with browser audio.")
else:
    t0, line, h = time.time(), None, None
    while time.time() - t0 < 90:
        line = next((l for l in SERVER_LOG.read_text(errors="replace").splitlines()
                     if "AVATAR_CONNECTED" in l), None)
        h = avatar_health()
        if line and h and h.get("agent"):
            break
        time.sleep(2)
    if line and h and h.get("agent"):
        ok("Aiden's server is connected to the avatar service (internal link, not for the browser): "
           + line.strip()[:200])
        url = (globals().get("ACCESS") or {}).get("origin")
        if url:
            ok(f"OPEN THIS LINK to talk to Aiden with the avatar:  {url}")
        info("The avatar video reaches your browser through Aiden's page (port %s). Port %s is the "
             "internal avatar feed: do not expose it publicly." % (PORT, AVATAR_PORT))
    else:
        print(log_tail(AVATAR_LOG, 30))
        warn("Aiden's server has not connected to the avatar service (avatar log above). Replies use "
             "plain browser audio until it connects; the server keeps retrying. Check Section A4/A5 and "
             "Section 16d, then re-run Section 13.")
'''

S16D = r'''
header("Section 16d · Avatar status")
if not USE_AVATAR:
    info("USE_AVATAR=False.")
else:
    st = avatar_state()
    pid = int(AVATAR_PID.read_text().strip()) if AVATAR_PID.exists() else None
    (ok if pid and _alive(pid) else warn)(f"avatar service process {pid}: "
                                          f"{'running' if pid and _alive(pid) else 'NOT running'}")
    h = avatar_health()
    if h:
        ok(f"health: Aiden connected={h.get('agent')} · browser watching={h.get('viewer')} · speaking={h.get('active')}"
           f" · GPU step p50 {h.get('gpu_step_ms_p50')} ms / p95 {h.get('gpu_step_ms_p95')} ms"
           f" · JPEG p50 {h.get('jpeg_ms_p50')} ms · resyncs {h.get('resyncs')}")
        info(json.dumps(h)[:600])
        if h.get("error"):
            warn(f"avatar producer error{'' if h.get('ok') else ' (FATAL: re-run Section A4)'}: "
                 f"{h['error']} ({h.get('errors')} so far)")
    else:
        warn("The avatar service does not answer /health (Section A4 starts it).")
    info(f"adapter: {st.get('adapter_repo')} step {st.get('adapter_step')} sha256 {str(st.get('adapter_sha256'))[:16]}…"
         f" on GPU {st.get('gpu')}; last check: {st.get('check')}")
    err = avatar_errors(40)
    if err:
        print("\n--- avatar service errors (first ones) ---\n" + err)
    print("\n--- avatar service log (last 25 lines) ---")
    print(log_tail(AVATAR_LOG, 25))
'''

AV_TROUBLE = r'''
### Avatar

| Symptom | Cause | Fix |
|---|---|---|
| A3: *SHA-256 … expected …* | a new `final.pt` was uploaded to the same repository | set `ADAPTER_SHA256` to the new checksum (printed) or `""` |
| A3: *trained with Mimi …* | `weights/mimi.safetensors` is not the Mimi the adapter was trained with | delete it and re-run A2 |
| A4: service exits / CUDA out of memory | GPU full | stop other GPU programs; on 2 GPUs set `AVATAR_GPU` to the less used one |
| A4: *streaming thread failed* / A5: *no packet of the clause came back* | the service's producer thread raised an error (shown under *avatar service errors*) | fix what the error names, re-run A4; the service now reports this in `/health` (`ready`, `error`) instead of stalling |
| A5: *timed out* | the service accepts connections but does not answer | re-run A4 (it restarts the service), then A5 |
| A5: *pace* failure | the GPU is busy (TTS comparison, another job) | re-run A5 when idle; `AVATAR_GPU` to another GPU |
| 13b: not connected | the service was not running when Aiden started, or it was restarted | Section 16d; re-run A4, then Section 13 |
| Section 14: *Avatar: … FAIL* | replies came as plain audio | Section 13b / 16d; the page still works with audio |
| mouth movement too small / too large | taste and speaker | `MOTION_GAIN` (e.g. 1.2 or 0.9), re-run A4 and Section 13 |
| page shows no face | the page was opened before the avatar connected | reload the page |
| use another adapter | — | `ADAPTER_REPO` / `ADAPTER_FILE` / `ADAPTER_SHA256` in Section 1, then re-run A3 → A5 and Section 13 |
'''

S15_EXTRA = r'''

**With the avatar on**, the page shows the talking head: each reply is played as video frames together with their audio on one clock, so the lips match the voice; interrupting Aiden stops both at once. Between replies the avatar shows idle motion. If the page was opened before the avatar connected, reload it.
'''

# ------------------------------------------------------------------------------- patched Aiden cells
s3 = patch(texts[I_S3], "stop_aiden(quiet=True)          # an earlier Aiden server would hold VRAM",
           "stop_aiden(quiet=True)          # an earlier Aiden server would hold VRAM\n"
           "stop_avatar(quiet=True)         # and an earlier avatar service (Section A4 restarts it)")

s5 = patch(texts[I_S5], """    remote = sh_out(f"git -C '{REPO}' remote get-url origin")\n""",
           """    remote = sh_out(f"git -C '{REPO}' remote get-url origin")
    # Section 5b replaces the avatar bridge files: restore the committed ones so the update fast-forwards
    sh(f"cd '{REPO}' && for f in avatar_sink.py live_session.py server.py page.html avatar_page.html test_avatar_sink.py search_cache.py test_search_cache.py; do "
       f"if git ls-files --error-unmatch code/duplex/$f >/dev/null 2>&1; then git checkout -q -- code/duplex/$f; "
       f"else rm -f code/duplex/$f; fi; done; rm -f code/duplex/*.bak-*", check=False, quiet=True)
""")

s14 = texts[I_S14]
s14 = patch(s14, 'd.get("type") == "audio"', 'd.get("type") in ("audio", "avatar_clause")', count=4)
s14 = patch(s14, 'state = {"ack_played": True}', 'state = {"ack_played": True, "adav": 0, "adav_reply": 0}')
s14 = patch(s14, """                if m.type != aiohttp.WSMsgType.TEXT:
                    continue
""", """                if m.type == aiohttp.WSMsgType.BINARY:
                    if bytes(m.data[:4]) == b"ADAV":      # avatar: b"ADAV" | u32 epoch | AV01 frame + audio
                        state["adav"] += 1
                        if int.from_bytes(m.data[4:8], "little"):
                            state["adav_reply"] += 1
                    continue
                if m.type != aiohttp.WSMsgType.TEXT:
                    continue
""")
s14 = patch(s14, """              "the model answered without calling the tool (model behaviour, not a setup error)")
        await asyncio.sleep(1.5)
""", """              "the model answered without calling the tool (model behaviour, not a setup error)")
        if CFG.get("avatar"):
            await asyncio.sleep(2.0)                     # the last frames of the reply
            n_clause = sum(1 for d in events[s:] if d.get("type") == "avatar_clause")
            check("Avatar: lip-synced video for the reply", "PASS" if n_clause and state["adav_reply"] else "FAIL",
                  f"{n_clause} clause(s) rendered by the avatar, {state['adav_reply']} video packets "
                  f"(≈ {state['adav_reply'] * 0.04:.1f} s of video)" if n_clause else
                  "the reply came as plain audio: the avatar service is not connected (Section 13b)")
        await asyncio.sleep(1.5)
""")
s14 = patch(s14, '"web_search": web_search_enabled(),',
            '"web_search": web_search_enabled(), "avatar": bool(globals().get("AVATAR_ORIGIN")),')

s17 = texts[I_S17]
s17 = patch(s17, "    stop_aiden(tunnel=True)\n", "    stop_aiden(tunnel=True)\n    stop_avatar()\n")
s17 = patch(s17, 'set STOP_AIDEN = True in this cell and run it.', 'set STOP_AIDEN = True in this cell and run it '
            '(stops the avatar service too).')
s17 = patch(s17, 'header("Section 17 · Stop Aiden")', 'header("Section 17 · Stop Aiden and the avatar")')

# ------------------------------------------------------------------------------- assemble
cells = [md(INTRO), md(CONF_MD), code(CONF)]
for i in range(3, len(aiden)):
    if i == I_HELP:
        cells += [take(i), code(AV_HELPERS)]
    elif i == I_S3:
        cells.append(take(i, s3))
    elif i == I_S5:
        cells += [take(i, s5), md(S5B_MD), code(S5B)]
    elif i == I_S10:
        cells += [take(i), md("## 10b · Avatar bridge tests\n\nThe Qwen-side bridge's own tests "
                              "(`code/duplex/test_avatar_sink.py`) against a fake avatar service: "
                              "protocol, reconnect, cancel and relay. No GPU."), code(S10B)]
    elif i == I_S11B:
        cells += [take(i), md(A_MD), md(A1_MD), code(A1), md(A2_MD), code(A2), md(A3_MD), code(A3),
                  md(A4_MD), code(A4), md(A5_MD), code(A5), md(A6_MD), code(A6)]
    elif i == I_S13:
        cells += [take(i), md("## 13b · Avatar connected?\n\nWaits until the Aiden server reports "
                              "`AVATAR_CONNECTED` and the avatar service sees it as its agent."), code(S13B)]
    elif i == I_S14:
        cells.append(take(i, s14))
    elif i == I_S15MD:
        cells.append(take(i, texts[i] + S15_EXTRA))
    elif i == I_S16:
        cells += [take(i), md("## 16d · Avatar status\n\nService process, health (connected agent, viewer, "
                              "GPU time per 80 ms step, JPEG time), the adapter in use and the service log."),
                  code(S16D)]
    elif i == I_S17:
        cells.append(take(i, s17))
    elif i == I_TROUBLE:
        cells.append(take(i, texts[i].rstrip("\n") + "\n" + AV_TROUBLE))
    else:
        cells.append(take(i))

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
blob = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
for pat in (r"hf_[A-Za-z0-9]{20,}", r"tvly-[A-Za-z0-9]{10,}", r'"hf"\s*\+', r"token\s*=\s*\\?\"_"):
    assert not re.search(pat, blob), "key-like text in the output: " + pat
OUT.mkdir(parents=True, exist_ok=True)
dst = OUT / "03_stream_avatar_assistant.ipynb"
with open(dst, "w", encoding="utf-8", newline="\n") as fh:
    fh.write(blob)
print("wrote", dst, len(cells), "cells")
