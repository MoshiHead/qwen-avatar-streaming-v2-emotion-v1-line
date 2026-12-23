"""Configuration + text of notebook 05c (stage B2, comparison videos, export)."""
from .cfg import COMMON_CFG
from .stage_tests import config_block

CFG_C = COMMON_CFG + r'''
# ---- stage B2: final narrow renderer, distilled on the REAL output of the trained LoRA
EMOTION_PACK  = None          # None = export/emotion_adapter_<RUN_NAME>.pt from 05b
B2_STEPS      = 20000
B2_WARMUP     = 300
B2_BATCH      = 6             # consecutive FRAME PAIRS per step (+ 1 identity anchor)
B2_LR         = 5e-5          # lower than B1: B2 refines the B1 renderer (neutral quality / identity must not drift)
B2_EVAL_EVERY = 1000
B2_GEN_CLIPS  = 600           # clips run through the trained LoRA (all 5 emotions, guidance 1-3) + the original adapter
B2_GEN_CFGS   = "1.0,1.5,2.0,3.0"   # guidance values of the LoRA output in the bank (the service allows 0-6)
B2_TRANS      = 600           # neutral <-> emotion crossfade sequences
B2_LOSS_TEMPORAL = 5.0        # temporal-pair loss weight
BLINK_MODE    = "delta"       # teacher blink composite. "replace" (what B1 / the earlier B2 used) overwrites the eye ellipses
                              # with the NEUTRAL blink latent: that draws a SECOND eyebrow on happy / surprise (the ellipse
                              # reaches the neutral brow height) and neutral eyes on every emotion. "delta" only adds the
                              # eyelid motion of the blink. "auto" = inherit B1's mode (= replace).
VIDEO_SECONDS = 10.0          # length of the comparison videos
VIDEO_CFG     = None          # None = the pack's default guidance (what the service uses); or e.g. 2.0
PACK_OFFSET   = 0.5           # display offset written into a TUNED COPY of the pack (None = use the 05b pack as it is, 1.0).
                              # Measured on the 05b grids: 1.0 holds the mouth open and damps the lip movement (surprise
                              # 0.43x, disgust 0.78x), +71 % duplicated edges on happy. B2's bank, the comparison videos
                              # and notebook 04 all read this one value from the pack: the LoRA weights are not changed.
PACK_CLAMP    = 35.0          # motion clamp of the tuned copy (None = keep 16). 05b's diagnose: raw motion is far inside
                              # the renderer-safe range (22.8 vs 31.8) while the clamp of 16 flattens happy / surprise /
                              # disgust peaks, i.e. holds the mouth pose instead of letting it move with the speech.
LOWER_FACE_WEIGHT = 3.0       # B2 face-loss weight of the open-mouth / teeth / chin area (0 = the previous mask; 05c rerun: 1.0)
MOUTH_FACE_WEIGHT = 2.0       # B2 face-loss weight of the lips themselves (1 = the previous mask)

@@FINAL_TEST_BLOCK@@
# ============================================================================
if SMOKE_TEST:
    WORK_DIR = WORK_DIR.rstrip("/") + "_smoke"
    B2_STEPS, B2_WARMUP, B2_EVAL_EVERY, B2_GEN_CLIPS, B2_TRANS = 200, 20, 100, 40, 40
    VIDEO_SECONDS = 6.0
    FINAL_TEST_SECONDS = 6
    UPLOAD_REPO = ""
    print("SMOKE TEST: B2 200 steps; gates print but do not stop the run. The smoke renderer is not for streaming.")
print("Configuration loaded. Next: run the helper cell.")
'''
CFG_C = CFG_C.replace("@@FINAL_TEST_BLOCK@@\n", config_block("05c"))
assert "@@" not in CFG_C

INTRO_C = r'''
# 05c · Final narrow renderer (stage B2) + six-emotion comparison videos

Third of three notebooks (05a → 05b → **05c**). Distils the **final** narrow renderer from the stage A teacher on the
*real output of the trained LoRA*, then proves it on videos.

**B2 motion bank.** Real retargeted emotion clips (natural onsets / offsets, strength 0.6-1.3) · the **real LoRA
output** for all five emotions at guidance 1-3, built through the exact runtime path (guidance → clamp → motion gain →
denorm → eased display offset) · the original adapter's talking motion (keeps neutral quality and identity) · smoothstep
crossfades neutral ↔ emotion (0.3-1.5 s) · ≤ ~10 % synthetic offsets. Start = the B1 renderer; `motion_mean / motion_std /
base_frame` stay frozen at `renderer_narrow.pt`'s values (the script refuses to continue otherwise). A **range guard**
(raw motion range of the bank, stored in the renderer and applied by the engine) keeps the renderer from ever seeing a
motion it was not trained on, the suspected cause of the happy / surprise flicker.

**Gates.** B2 gate (every evaluation; no renderer is written unless one passes) → **video gate** on the rendered
comparison videos (same audio, same motion): expression transfer / shape per region vs the teacher, teacher visibility,
spikes / flicker / energy, neutral quality. A failed gate stops the notebook and names the actual cause.

**Deliverables.** `export/renderer_emotion_final.pt` (+ `.json`), `videos/*_<emotion>_teacher_original_final.mp4`
(three panels: full teacher renderer | original narrow | **final narrow**, same audio), contact sheets, gate reports.
'''

LOCATE_C = r'''
header("Section 5 · Inputs (everything from 05a and 05b)")
DATA = WORK / "data"
FT_EXP = WORK / "renderer_ft"
FT_CKPT = FT_EXP / "renderer_avatar_ft.ckpt"
B1 = WORK / "renderer_early"
EARLY = B1 / "renderer_early.pt"
TEST = Path(TEST_WAV) if TEST_WAV else PROJECT / "tools" / "test_question.wav"
if EMOTION_PACK:
    PACK = Path(EMOTION_PACK)
else:
    _c = sorted((WORK / "export").glob(f"emotion_adapter_{RUN_NAME}.pt")) if (WORK / "export").is_dir() else []
    PACK = _c[-1] if _c else None
for _p, _what in ((DATA / "index.json", "prepared emotion data (05a)"), (FT_CKPT, "stage A teacher (05a)"),
                  (EARLY, "stage B1 renderer (05a)"), (PACK, "emotion LoRA pack (05b export)")):
    if _p is None or not Path(_p).exists():
        fail(f"{_what} missing ({_p}): run the earlier notebook to the end first.")
for _gate, _what in ((FT_EXP / "teacher_gate.json", "stage A teacher"), (B1 / "gate.json", "stage B1")):
    if not json.loads(_gate.read_text()).get("pass"):
        if SMOKE_TEST:
            warn(f"SMOKE: {_what} gate did not pass; continuing (smoke only).")
        else:
            fail(f"{_what} gate FAILED: finish it in 05a before stage B2.")
rc, out = psh(f'"$PY" -c "import torch,sys,json; p=torch.load(sys.argv[1],map_location=\'cpu\',weights_only=False); '
              f'print(\'PACK \'+json.dumps({{\'type\':p.get(\'type\'),\'step\':p.get(\'step\'),\'base\':p[\'base\'].get(\'sha256\')}}))" '
              f'{shlex.quote(str(PACK))}', quiet=True)
_meta = json.loads(next(l for l in out.splitlines() if l.startswith("PACK "))[5:])
if _meta["type"] != "qwen_avatar_emotion_adapter":
    fail(f"{PACK} is not an emotion adapter pack")
if _meta["base"] and _meta["base"] != ADAPTER_SHA:
    fail("This emotion adapter was trained on a different base adapter than the one configured here.")
if PACK_OFFSET is not None or PACK_CLAMP is not None:
    # a TUNED COPY (the 05b export stays untouched): only the runtime defaults change, the LoRA weights are identical
    _tuned = WORK / "export" / f"emotion_adapter_{RUN_NAME}_tuned.pt"
    _tuned.parent.mkdir(parents=True, exist_ok=True)
    psh(f'"$PY" -m qwen_avatar.pack_defaults --pack {shlex.quote(str(PACK))} --out {shlex.quote(str(_tuned))}'
        + (f" --offset {PACK_OFFSET}" if PACK_OFFSET is not None else "")
        + (f" --clamp {PACK_CLAMP}" if PACK_CLAMP is not None else ""), quiet=False)
    PACK = _tuned
ok(f"emotion pack {PACK.name} (step {_meta['step']}) | teacher {FT_CKPT.name} | B1 {EARLY.name} | data {DATA}")
(ok if TEST.exists() else warn)(f"Test audio: {TEST}")
'''
