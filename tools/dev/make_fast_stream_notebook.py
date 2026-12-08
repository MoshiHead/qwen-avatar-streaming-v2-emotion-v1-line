"""Builds notebooks/04_stream_fast.ipynb: start the Aiden voice assistant + avatar as fast as possible.

    python tools/dev/make_fast_stream_notebook.py [notebooks/03_stream_avatar_assistant.ipynb] [notebooks]

Built from notebook 03 (itself built from the Qwen repository's aiden_runpod.ipynb), keeping only
what streaming needs: GPU plan, clone/update, the two Aiden environments, the models, the avatar
environment + weights + adapter, the public URL, and the two servers. Dropped: every test, check,
preview, comparison and log tool. Added on top:
  * fast re-runs: finished steps are recognised by markers and skipped without network checks
    (models, avatar environment, avatar weights, adapter);
  * the avatar service starts in the background BEFORE Aiden, so both load at the same time;
  * Aiden serves the avatar-only page (integration/qwen_duplex/avatar_page.html: a large avatar and
    Start / Stop / Reconnect).
Run tools/dev/make_stream_notebook.py first (notebook 03 is the source). Every patch must match
exactly once; the output is scanned for anything that looks like a key.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "notebooks/03_stream_avatar_assistant.ipynb"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "notebooks"

src = json.loads(SRC.read_text(encoding="utf-8"))["cells"]
texts = ["".join(c["source"]) for c in src]


def find(marker, kind="code"):
    hits = [i for i, (c, t) in enumerate(zip(src, texts)) if c["cell_type"] == kind and marker in t]
    assert len(hits) == 1, (marker, hits)
    return texts[hits[0]]


def patch(text, old, new, count=1):
    assert text.count(old) == count, (old[:80], text.count(old))
    return text.replace(old, new)


def guard(text, split_at, setup, condition, skip_msg, done=""):
    """Run everything from `split_at` on only when `condition` is false (indented under else:)."""
    assert text.count(split_at) == 1, split_at[:80]
    head, tail = text.split(split_at, 1)
    tail = split_at + tail
    ind = re.match(r"[ ]*", split_at).group(0)
    body = "\n".join(("    " + l) if l.strip() else l for l in tail.rstrip("\n").splitlines())
    out = head + setup.rstrip("\n") + "\n" + f"{ind}if {condition}:\n{ind}    ok({skip_msg})\n{ind}else:\n" + body + "\n"
    if done:
        out += "\n".join(ind + "    " + l for l in done.strip("\n").splitlines()) + "\n"
    return out


_n = [0]


def cell(kind, text):
    _n[0] += 1
    c = {"cell_type": kind, "id": "s4-%03d" % _n[0], "metadata": {}, "source": text.strip("\n").splitlines(True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def md(text):
    return cell("markdown", text)


def code(text):
    return cell("code", text)


# ------------------------------------------------------------------------------- source cells
CONF = find("USER CONFIGURATION")
HELP = find("def stop_aiden(")
AVH = find("avatar helpers (this notebook)")
S3 = find('header("Section 3 · System and GPU check")')
S4 = find('header("Section 4 · System packages")')
S5 = find('header("Section 5 · Repository")')
S5B = find('header("Section 5b · Avatar project + avatar-aware Qwen files")')
S6 = find('header("Section 6 · Optional secrets")')
S7 = find('header("Section 7 · Python environments")')
S8 = find('header("Section 8 · Voice wrapper + environment verification")')
S9 = find('header("Section 9 · Models and checkpoints")')
A1 = find('header("Section A1 · Avatar environment")')
A2 = find('header("Section A2 · Avatar weights")')
A3 = find('header("Section A3 · Trained adapter")')
A4 = find('header("Section A4 · Start the avatar service")')
S12 = find('header("Section 12 · Public access")')
S13 = find('header("Section 13 · Start the Aiden server")')
S13B = find('header("Section 13b · Avatar connected to Aiden?")')
S17 = find("STOP_AIDEN = False")

# ------------------------------------------------------------------------------- configuration
conf = CONF
conf = patch(conf, "USE_AVATAR     = True                    # False = Aiden with plain browser audio (no video)",
             "USE_AVATAR     = True                    # this notebook always streams the avatar")
conf = patch(conf, "SHOW_PREVIEW   = True                    # Section A6: render Aiden's test sentence through the avatar\n", "")
conf = patch(conf, "PROMPT_FOR_SECRETS = True    # ask for missing optional keys in a hidden input box (Enter = skip)",
             "PROMPT_FOR_SECRETS = False   # True: ask for missing optional keys in a hidden input box")
conf = patch(conf, """RUN_TTS_COMPARISON = False   # Section 11b: measure 0.6B vs 1.7B (~5-8 min); not needed for streaming

RUN_COMPONENT_TESTS = True   # TTS -> ASR + prosody round trip before the server starts (~3-5 min)
RUN_LIVE_TESTS      = True   # end-to-end text, tool, voice, avatar, backchannel and barge-in tests
""", """RUN_TTS_COMPARISON = RUN_COMPONENT_TESTS = RUN_LIVE_TESTS = False   # no tests in this notebook
""")
conf = patch(conf, "# The Aiden server sends every spoken clause to the avatar service here (Section 13).",
             """# The browser page: "avatar_page.html" = only the avatar + Start / Stop / Reconnect;
#                   "page.html" = Aiden's console (transcript, latency metrics, debug panel).
AIDEN_PAGE = "avatar_page.html"

# The Aiden server sends every spoken clause to the avatar service here (Section 13).""")
assert "{{" not in conf

# ------------------------------------------------------------------------------- set-up cells
s7 = patch(S7, """for label, py in (("thinker", PY_T), ("voice", PY_V)):
    rc, _ = sh(f"'{UV}' pip install --python '{py}' nvidia-ml-py", check=False, quiet=True)
""", """for label, py in (("thinker", PY_T), ("voice", PY_V)):
    rc = subprocess.run([str(py), "-c", "import pynvml"], capture_output=True).returncode
    if rc != 0:
        rc, _ = sh(f"'{UV}' pip install --python '{py}' nvidia-ml-py", check=False, quiet=True)
""")
s7 = patch(s7, """    (ok if rc == 0 else warn)(f"{label}: nvidia-ml-py " + ("installed" if rc == 0 else""",
           """    (ok if rc == 0 else warn)(f"{label}: nvidia-ml-py " + ("present" if rc == 0 else""")

s8 = S8.split("CHECK_THINKER = r'''", 1)[0].rstrip() + "\n"
s8 = patch(s8, 'header("Section 8 · Voice wrapper + environment verification")', 'header("Section 8 · Voice wrapper")')

s9 = guard(S9, "env = os.environ.copy()\n",
           setup="""
# Fast path: the downloads were completed and verified before (same list) -> no network checks.
MODELS_OK = RT / "models_ok.json"
_models_sig = json.dumps(DOWNLOADS, sort_keys=True)
_key_files = ["checkpoints/stage2_final.pt", "models/qwen3.5-4b/config.json",
              *[f"{TTS_DIRS[v]}/config.json" for v in tts_needed()],
              "models/whisper/model.bin", f"models/mimi/{MIMI_FILE}"]
""",
           condition="(MODELS_OK.exists() and MODELS_OK.read_text() == _models_sig\n"
                     "        and all((REPO / p).is_file() for p in _key_files))",
           skip_msg='"All models already downloaded and verified - skipped "\n'
                    '       "(delete aiden_runtime/models_ok.json to re-check them)."',
           done="MODELS_OK.write_text(_models_sig)")

a1 = guard(A1, "    t0 = time.time()\n    rc, out = sh(f\"cd '{PROJECT}' && bash scripts/setup_env.sh\"",
           setup="""
    # Fast path: the environment was built before from the same requirement files.
    import hashlib
    _env_sig = hashlib.sha256(b"".join((PROJECT / f).read_bytes() for f in (
        "scripts/setup_env.sh", "requirements.txt", "requirements-x86-torch.txt",
        "requirements-x86-extra.txt") if (PROJECT / f).exists())).hexdigest()
    _env_ok = PROJECT / "env" / ".avatar_env_ok"
""",
           condition="((PROJECT / \"env/bin/python\").exists() and _env_ok.exists()\n"
                     "            and _env_ok.read_text() == _env_sig)",
           skip_msg='"Avatar Python environment already installed - skipped."',
           done='_env_ok.write_text(_env_sig)')

a2 = guard(A2, "    rc, out = psh(\"bash scripts/prepare_student.sh\"",
           setup="", condition="all((PROJECT / \"weights\" / f).exists() for f in (\"mimi.safetensors\", \"renderer_narrow.pt\"))",
           skip_msg='"Mimi codec and IMTalker renderer already present - skipped."')

a3 = patch(A3, '(CHECKS / "get_adapter.py").write_text(GET_ADAPTER)',
           '(CHECKS / "get_adapter.py").write_text(textwrap.dedent(GET_ADAPTER))')
a3 = guard(a3, "    ADAPTER_DIR = PROJECT / \"weights\" / \"adapter\" / ADAPTER_REPO.replace(\"/\", \"__\")\n",
           setup="""
    # Fast path: this exact adapter was downloaded and verified before.
    import hashlib, textwrap
    def _sha256(p):
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for c in iter(lambda: fh.read(1 << 24), b""):
                h.update(c)
        return h.hexdigest()
    _st = avatar_state()
    _have = (_st.get("adapter_repo") == ADAPTER_REPO and _st.get("adapter") and Path(_st["adapter"]).is_file()
             and (PROJECT / "weights/mimi.safetensors").exists()
             and _st.get("adapter_sha256") == _sha256(_st["adapter"])
             and (not ADAPTER_SHA256 or _st.get("adapter_sha256") == ADAPTER_SHA256))
    if _have:
        ADAPTER_PATH = Path(_st["adapter"])
""",
           condition="_have",
           skip_msg='f"Adapter {ADAPTER_REPO}/{ADAPTER_FILE} already downloaded and verified '
                    '(sha256 {_st[\'adapter_sha256\'][:16]}…, step {_st.get(\'adapter_step\')}) - skipped."')

# ------------------------------------------------------------------------------- start cells
# A4 split in two: launch (background, before Aiden) and wait-ready (after Aiden is up).
LAUNCH_SPLIT = "    t0, h = time.time(), None\n"
a4_head, a4_tail = A4.split(LAUNCH_SPLIT, 1)
av_launch = patch(a4_head, 'header("Section A4 · Start the avatar service")',
                  'header("Section A4 · Start the avatar service (in the background)")')
av_launch = av_launch.rstrip("\n") + """
    AV_PROC, AV_T0, AV_GPU = proc, time.time(), gpu
    ok("Avatar service is loading in the background (about 20-60 s); Aiden starts next, at the same time.")
"""
av_ready = """header("Section A4b · Avatar service ready?")
if not USE_AVATAR:
    info("USE_AVATAR=False: skipped.")
else:
    if "AV_PROC" not in globals():
        fail("Run the avatar start cell (Section A4) first.")
    proc, t0, gpu, h = AV_PROC, AV_T0, AV_GPU, avatar_health()
    while not h and time.time() - t0 < 600:
        if proc.poll() is not None:
            print(log_tail(AVATAR_LOG, 60))
            fail(f"The avatar service exited (code {proc.returncode}); log above.")
        time.sleep(2)
        h = avatar_health()
""" + a4_tail
av_ready = patch(av_ready, """    while time.time() - t0 < 600:
        h = avatar_health()
        if h:
            break
        if proc.poll() is not None:
            print(log_tail(AVATAR_LOG, 60))
            fail(f"The avatar service exited (code {proc.returncode}); log above.")
        time.sleep(2)
""", "")
av_ready = patch(av_ready, "    time.sleep(3)\n    used = gpu_used_gb().get(gpu, 0.0) - before\n", "")
av_ready = patch(av_ready, ", gain {h.get('gain')}, ≈ {max(used, 0):.1f} GB VRAM on GPU {gpu}\")",
                 ", gain {h.get('gain')}, GPU {gpu}\")")
av_ready = patch(av_ready, "Re-run Section 5b \"\n             \"to update it, then this cell.\"",
                 "Re-run Section 5 \"\n             \"to update it, then the start cells.\"")

s13 = patch(S13, """env.update(HOST=ACCESS["host"], PORT=str(ACCESS["port"]))""",
            """env.update(HOST=ACCESS["host"], PORT=str(ACCESS["port"]), AIDEN_PAGE=AIDEN_PAGE)""")
s13 = patch(s13, """if tts_variant() == "0.6b" and not TTS_VERIFIED_FILE.exists():
    warn("The 0.6B TTS has not passed Section 11b on this pod yet: keep KEEP_TTS_FALLBACK=True.")
""", "")
s13 = patch(s13, 'Run Section 17 (stop) or change PORT and re-run Section 12.',
            'Run the Stop cell at the end, or change PORT and re-run Section 12.')

s13b = patch(S13B, """        ok("Aiden's server is connected to the avatar service (internal link, not for the browser): "
           + line.strip()[:200])
        url = (globals().get("ACCESS") or {}).get("origin")
        if url:
            ok(f"OPEN THIS LINK to talk to Aiden with the avatar:  {url}")
        info("The avatar video reaches your browser through Aiden's page (port %s). Port %s is the "
             "internal avatar feed: do not expose it publicly." % (PORT, AVATAR_PORT))""",
             """        ok("Aiden is connected to the avatar service.")""")
s13b = patch(s13b, "Check Section A4/A5 and \"\n             \"Section 16d, then re-run Section 13.\"",
             "Re-run the start cells \"\n             \"(Section A4 onwards).\"")

OPEN = r'''
header("Open Aiden")
ACCESS = json.loads(ACCESS_FILE.read_text())
status, _ = http_get(f"http://127.0.0.1:{ACCESS['port']}/health", timeout=5)
if status != 200:
    fail("The Aiden server is not running: run the start cells (Section A4 onwards).")
url = ACCESS["url"]
print(f"\n   🎙️  Aiden:        {url}")
if ACCESS["access_code"]:
    print(f"   🔑  Access code:  {ACCESS_CODE_FILE.read_text().strip()}")
if ACCESS["mode"] == "ssh":
    print(f"\n   No public URL: on YOUR computer run  ssh -N -L {ACCESS['port']}:127.0.0.1:{ACCESS['port']} "
          f"root@<pod-ip> -p <ssh-port>  and open http://localhost:{ACCESS['port']}")
try:
    from IPython.display import HTML, display
    display(HTML(f'<p style="font-size:1.4em">👉 <a href="{url}" target="_blank" rel="noopener">Open Aiden: {url}</a></p>'))
except Exception:
    pass
print("""
   Start      allows the microphone and starts the conversation: just talk.
   Stop       stops Aiden at once, releases the microphone and ends the session (the avatar stops
              using the GPU). Start again any time.
   Reconnect  opens a fresh connection (use it if the page looks stuck or the network dropped).
              The page also reconnects by itself after short network drops.

   Use headphones (there is no echo cancellation on the server). One browser tab at a time: opening
   the link in a second tab moves the session there; Reconnect in the first tab takes it back.
""")
'''

INTRO = r'''
# Aiden + avatar: start streaming (fast)

Starts the Qwen ("Aiden") voice assistant with the lip-synced avatar driven by the trained adapter (`Darknsu/qwen-motion-adapter-v1` → `final.pt`) and opens a page that shows **only the avatar** with three buttons: **Start**, **Stop**, **Reconnect**.

**Run all cells top to bottom.** Nothing is tested, previewed or compared here: it only installs what is missing, downloads what is missing, and starts the two servers.

| | first run on a new volume | later runs (same `/workspace` volume) |
|---|---|---|
| installs + downloads | ~20-35 min (~35 GB) | skipped (a few seconds of checks) |
| start-up | ~2-4 min | ~2-4 min (the avatar loads while Aiden loads) |

**Pod:** one NVIDIA GPU with ≥ 24 GB (or two GPUs), compute capability ≥ 8.0, a `/workspace` volume with ≥ 80 GB, and **HTTP port 8998 exposed** (Edit Pod → *Expose HTTP Ports*). No key is needed; optional `HF_TOKEN` / `TAVILY_API_KEY` pod environment variables are used if set (Tavily enables web search).

The last cell prints the link (`https://<POD_ID>-8998.proxy.runpod.net`) and the access code. Port 8999 is the internal avatar feed and is never opened to the internet.

For diagnosis (tests, previews, protocol checks, logs) use `notebooks/03_stream_avatar_assistant.ipynb` on the same volume.
'''

STOP_CELL = patch(S17, "STOP_AIDEN = False      # set to True and run this cell to stop Aiden (and the Cloudflare tunnel)",
                  "STOP_AIDEN = False      # set to True and run this cell to stop Aiden, the avatar and the tunnel")

# ------------------------------------------------------------------------------- assemble
cells = [
    md(INTRO),
    md("## 1 · Configuration\n\nDefaults are ready to run. Leave the key fields empty."),
    code(conf),
    md("## 2 · Helpers"), code(HELP), code(AVH),
    md("# Set-up (skipped when already done)\n\n## 3 · GPU check and placement"), code(S3),
    md("## 4 · System packages"), code(S4),
    md("## 5 · Clone / update Aiden and the avatar project"), code(S5), code(S5B),
    md("## 6 · Optional keys (pod environment variables)"), code(S6),
    md("## 7 · Aiden's Python environments"), code(s7),
    md("## 8 · Voice wrapper"), code(s8),
    md("## 9 · Models"), code(s9),
    md("## A1 · Avatar environment"), code(a1),
    md("## A2 · Avatar weights"), code(a2),
    md("## A3 · Trained adapter"), code(a3),
    md("# Start streaming\n\n## 12 · Public URL"), code(S12),
    md("## A4 · Start the avatar service (background)"), code(av_launch),
    md("## 13 · Start Aiden (the avatar keeps loading meanwhile)"), code(s13),
    md("## A4b · Avatar ready and connected"), code(av_ready), code(s13b),
    md("## Open Aiden"), code(OPEN),
    md("## Stop (when you are done)"), code(STOP_CELL),
]

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
blob = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
for pat in (r"hf_[A-Za-z0-9]{20,}", r"tvly-[A-Za-z0-9]{10,}", r'"hf"\s*\+', r"token\s*=\s*\\?\"_"):
    assert not re.search(pat, blob), "key-like text in the output: " + pat
for gone in ("Section 10 ·", "Section 11 ·", "Section 14 ·", "Section A5", "Section A6", "-m qwen_avatar.check_service", "qwen_avatar.preview"):
    assert gone not in blob, gone
OUT.mkdir(parents=True, exist_ok=True)
dst = OUT / "04_stream_fast.ipynb"
with open(dst, "w", encoding="utf-8", newline="\n") as fh:
    fh.write(blob)
print("wrote", dst, len(cells), "cells")
