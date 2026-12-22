"""Notebook F0b, setup cells: assets, inputs + read-only fingerprint, self-tests, SyncNet download + calibration."""

ASSETS_F0B = r'''for f in ("ref.jpeg", "blink_motion.pt", "renderer.ckpt"):
    if not (PROJECT / "weights" / f).exists():
        psh("bash scripts/prepare_emotion.sh --landmarks", quiet=True)
        break
for f in ("ref.jpeg", "renderer.ckpt"):
    if not (PROJECT / "weights" / f).exists():
        fail(f"weights/{f} missing after scripts/prepare_emotion.sh")
rc, out = psh('"$PY" -c "import face_alignment, skimage, scipy, cv2; print(face_alignment.__version__)"', quiet=True, check=False)
if rc != 0:
    psh("bash scripts/prepare_emotion.sh --landmarks", quiet=True)           # installs face-alignment without touching torch
    rc, out = psh('"$PY" -c "import face_alignment; print(face_alignment.__version__)"', quiet=True)
ok("weights/ref.jpeg (the avatar) and weights/renderer.ckpt (the ORIGINAL full IMTalker renderer) present; "
   f"face-alignment {out.strip().splitlines()[-1]}")
'''

LOCATE_F0B = r'''
header("Section 5 · Inputs and read-only guarantee")
OUT = WORK / "diagnosis_f0b"
DATA = Path(DATA_DIR) if DATA_DIR else WORK / "data"
TEST = Path(TEST_WAV) if TEST_WAV else PROJECT / "tools" / "test_question.wav"
HAS_GT = (DATA / "index.json").exists()
if HAS_GT:
    _idx = json.loads((DATA / "index.json").read_text())
    _held = sum(1 for c in _idx["clips"] if c["val"])
    ok(f"real speech + real motion: {DATA} ({len(_idx['clips'])} clips, {_held} held out) -> the real-motion control will run")
    if _held == 0:
        warn("no held-out clips: the real-motion control cannot run")
        HAS_GT = False
else:
    warn(f"no emotion data at {DATA}: run 05a Section 7 first. Without it there is no real-motion control and no SyncNet "
         "gate; the verdict will say so.")
(ok if TEST.exists() else warn)(f"Extra speech without ground truth: {TEST}")
if not HAS_GT and not TEST.exists():
    fail("nothing to analyse: need the emotion data (05a) or a test wav.")
OUT.mkdir(parents=True, exist_ok=True)
ASSETS = WORK / "f0b_assets"                      # downloaded SyncNet files live here, never inside the project
ASSETS.mkdir(parents=True, exist_ok=True)
# the read-only guarantee: fingerprints of everything F0b reads; re-checked at the end (and inside the run itself)
_WATCH = [ADAPTER, PROJECT / "weights" / "renderer_narrow.pt", PROJECT / "weights" / "renderer.ckpt",
          PROJECT / "weights" / "ref.jpeg", PROJECT / "weights" / "mimi.safetensors"] + ([DATA / "index.json"] if HAS_GT else [])
FINGERPRINT = {str(p): (p.stat().st_size, sha256(p)[:16]) for p in _WATCH if p.exists()}
ok(f"fingerprinted {len(FINGERPRINT)} input files; F0b only writes into {OUT} and {ASSETS}")
'''

SELFTEST_F0B = r'''
header("Section 6 · Self-tests (CPU, about 1-2 min): every measurement must be right before it judges anything")
_tests = ["test_lipsync_metrics", "test_diagnose_renderers", "test_face_metrics", "test_sweep_report",
          "test_gain_sweep_cpu", "test_gain_sweep_e2e_cpu"]
_bad = []
for _t in _tests:
    rc, out = psh(f'"$PY" tools/dev/{_t}.py', quiet=True, check=False)
    _line = next((l for l in out.splitlines() if l.startswith("ALL ")), "(no summary line)")
    (ok if rc == 0 else warn)(f"{_t}: {_line}")
    if rc != 0:
        _bad.append(_t)
        print(out[-1800:])
if _bad:
    fail(f"self-tests failed: {_bad}. The numbers below would not be trustworthy. Do not continue.")
ok("all measurement code passes its known-answer tests")
'''

SYNCNET_F0B = r'''
header("Section 7 · SyncNet: download (SHA-256 checked) and calibrate on the authors' own example")
SYNCNET_W = ""
if not USE_SYNCNET:
    info("USE_SYNCNET = False: landmarks only.")
else:
    _py = ("import sys; sys.path.insert(0, 'src/niloys'); import qwen_avatar.syncnet_eval as S; "
           "w = S.download_checked(S.SYNCNET_URL, sys.argv[1] + '/syncnet_v2.model', S.SYNCNET_SHA256); "
           "e = S.download_checked(S.EXAMPLE_URL, sys.argv[1] + '/example.avi', S.EXAMPLE_SHA256); print(w, e)")
    rc, out = psh(f'"$PY" -c "{_py}" {shlex.quote(str(ASSETS))}', quiet=True, check=False)
    if rc != 0:
        warn("could not download / verify the SyncNet files (no network?): continuing WITHOUT SyncNet. Last lines:\n"
             + "\n".join(out.splitlines()[-4:]))
    else:
        rc, out = psh(f'SYNCNET_ASSETS={shlex.quote(str(ASSETS))} "$PY" tools/dev/test_syncnet_eval.py', quiet=True, check=False)
        if rc != 0 or "CALIBRATION OK" not in out:
            warn("SyncNet did NOT reproduce the authors' published example (offset 3, LSE-D 5.353, LSE-C 10.021): the port "
                 "or the weights are wrong on this machine, so SyncNet is NOT used.\n" + out[-1500:])
        else:
            SYNCNET_W = str(ASSETS / "syncnet_v2.model")
            ok("SyncNet reproduces the published example (offset 3, LSE-D 5.35, LSE-C 10.0): " + next(
                l for l in out.splitlines() if l.startswith("ALL ")))
'''
