"""Configuration + text of notebook 05b (the 12,000-step emotion LoRA)."""
from .cfg import COMMON_CFG
from .stage_tests import config_block

CFG_B = COMMON_CFG + r'''
# ---- training (PersonaPlex EMOTION_V5 defaults + QWEN_EMOTION_V3 open-loop stability / voice fixes)
STEPS         = 12000         # the FULL schedule: every evaluation saves a pack, the best is picked afterwards
EARLY_STOP    = 0             # MUST stay 0: no early stopping (the real run refuses anything else)
WARMUP        = 300           # learning-rate warmup steps
BATCH         = 48            # crops per GPU per step
CROP          = 48            # steps per crop (x 80 ms = 3.8 s)
LORA_RANK     = 32
LORA_ALPHA    = 64
FREEZE_RES_HEAD = False       # the emotion row is never fed back (open loop), so the residual head cannot accumulate
LR            = 1e-4          # LoRA
LR_EMOTION    = 2e-4          # emotion conditioner (x2, as PersonaPlex)
CFG_DROP      = 0.2           # null-emotion dropout (classifier-free guidance)
TARGET        = "residual"    # emotion = slow displacement on top of the frozen base adapter (dataset voice never enters)
SLOW_WIN      = 12            # expression (slow) window in steps (~1 s)
P_SWAP        = 0.5           # audio-swap decorrelation
W_SWAP        = 2.0
W_EXPR        = 1.0           # clip-level expression loss (target "full" only)
P_NEUTRAL_CTX = 0.5           # emotional samples start from a neutral motion context
W_PRESERVE    = 1.0           # null row == original adapter
BALANCE_POWER = 0.5           # 1/sqrt(freq) class re-weighting
PREVIEW_CLAMP = 0.0           # clamp for the preview grids (0 = off: show the expression the model really produces)
PREVIEW_OFFSET = 0.5          # also render one grid with this additive data-driven peak offset (0 = skip); 1.0 stacks on a
                              # LoRA that already reaches 1.1-1.2x the data's expression and holds the mouth open
AMP_SWEEP_CFGS = ""           # e.g. "1.5,3": amplitude sweep (clamp OFF) in Section 9; "" = skip
AMP_SWEEP_OFFSETS = ""
SELECT_BY     = "stable_score"  # best checkpoint: test-voice probe gated by stability + lip-sync
RESELECT_PACKS = True         # after training: re-score every packs/stepNNNNNN.pt with the CURRENT metrics, apply the best
EVAL_EVERY    = 500
GRID_EVERY    = 2000          # render a 2x3 emotion grid every N steps (0 = only at the end)
NUM_GPUS      = 1             # >1: torchrun DDP on the visible GPUs
RESTART       = False         # True: delete the run folder and start from scratch (default: resume)

@@LORA_TEST_BLOCK@@
# ============================================================================
if SMOKE_TEST:
    WORK_DIR = WORK_DIR.rstrip("/") + "_smoke"
    MAX_CLIPS, STEPS, WARMUP, BATCH = 240, 1500, 100, 16
    EVAL_EVERY, GRID_EVERY = 250, 0
    UPLOAD_REPO = ""
    print(f"SMOKE TEST: {STEPS} steps, batch {BATCH}, outputs in {WORK_DIR} (no upload).")
elif EARLY_STOP != 0:
    raise SystemExit("EARLY_STOP must be 0 for the full 12,000-step LoRA training (requirement: no early stopping).")
elif STEPS != 12000:
    print(f"WARNING: STEPS = {STEPS}; the requested schedule is the full 12,000 steps.")
print("Configuration loaded. Next: run the helper cell.")
'''
CFG_B = CFG_B.replace("@@LORA_TEST_BLOCK@@\n", config_block("05b"))
assert "@@" not in CFG_B

INTRO_B = r'''
# 05b · Emotion LoRA (12 000 steps, early stopping OFF)

Second of three notebooks (05a → **05b** → 05c). Trains the emotion adapter for the Qwen audio adapter on the single
avatar's data and evaluates it **through the gated B1 renderer** from 05a (so an expression the old narrow renderer
would have flattened is judged fairly). `RETARGET = "mean"`, `EARLY_STOP = 0`, all 12 000 steps; every evaluation
keeps a pack, and `reselect_emotion` afterwards picks the best by the stability-gated test-voice score.

**Requires** (from 05a): `data/` and the stage A teacher gate and the stage B1 gate **passed**
(`renderer_ft/teacher_gate.json`, `renderer_early/gate.json`, `renderer_early/renderer_early.pt`). This notebook stops
at once if they are missing or failed. **Output:** `export/emotion_adapter_<RUN_NAME>.pt` → 05c.

Run all cells top to bottom; training runs in the background and resumes from its checkpoint if the pod is interrupted.
'''

LOCATE = r'''
header("Section 5 · Inputs from 05a (data + gated renderers)")
DATA = WORK / "data"
EARLY = WORK / "renderer_early" / "renderer_early.pt"
FT_EXP = WORK / "renderer_ft"
TEST = Path(TEST_WAV) if TEST_WAV else PROJECT / "tools" / "test_question.wav"
if not (DATA / "index.json").exists():
    fail(f"No prepared emotion data at {DATA}: run notebook 05a (Section 7) first.")
_idx = json.loads((DATA / "index.json").read_text())
if _idx["retarget"]["mode"] != RETARGET:
    fail(f"The data was prepared with retarget '{_idx['retarget']['mode']}' but RETARGET = '{RETARGET}': keep 05a and 05b identical.")
ok(f"Emotion data {DATA}: {len(_idx['clips'])} clips, retarget {_idx['retarget']['mode']}, shift {_idx['retarget'].get('shift')}")
for _gate, _what in ((FT_EXP / "teacher_gate.json", "stage A (teacher)"), (WORK / "renderer_early" / "gate.json", "stage B1")):
    if not _gate.exists():
        fail(f"{_what} gate missing ({_gate}): run 05a to the end first.")
    if not json.loads(_gate.read_text()).get("pass"):
        if SMOKE_TEST:
            warn(f"SMOKE: {_what} gate did not pass; continuing (smoke only).")
        else:
            fail(f"{_what} gate FAILED: do not train the LoRA before it passes (05a prints the cause).")
    else:
        ok(f"{_what} gate passed")
if not EARLY.exists():
    fail(f"{EARLY} missing: stage B1 wrote no renderer.")
ok(f"Evaluation renderer (B1): {EARLY}")
(ok if TEST.exists() else warn)(f"Test audio: {TEST}")
'''
