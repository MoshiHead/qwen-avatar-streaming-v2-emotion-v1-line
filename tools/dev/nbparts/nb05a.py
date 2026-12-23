"""Notebook 05a: data -> stage A (full IMTRenderer fine-tune) + its gate -> stage B1 (early narrow distill) + its gate."""
from .cfg import COMMON_CFG
from .legacy05 import NB05 as L5
from .legacy06 import NB06 as L6
from .shared import COMMON_HELPERS, ENV_CELL, GPU_CELL, PROJECT_CELL, WEIGHTS_CELL

CFG_A = COMMON_CFG + r'''
# ---- stage A: IMTalker renderer avatar fine-tune (PersonaPlex RENDERER_FT_V1 recipe, unchanged)
STAGE_A_STEPS      = 30000
STAGE_A_BATCH      = 4
STAGE_A_LR         = 2e-5
UPPER_FACE_WEIGHT  = 1.5      # brows / forehead weight inside the face mask
FRAME_STRIDE       = 8
STAGE_A_WORKERS    = 6
STAGE_A_CLIPS      = 0        # 0 = every video
STAGE_A_VAL_EVERY  = 40       # every N-th clip is held out
STAGE_A_EVAL_EVERY = 2000

# ---- stage A5: automatic test videos + quality analysis after stage A (original full renderer vs the fine-tuned one, same audio)
#      Output: WORK_DIR/test_reports/05a_full_renderer/ (videos, grids, metrics, test_analysis.md). Read-only; never blocks the pipeline.
STAGE_A_TEST_VIDEOS   = True       # run it as soon as stage A has finished (False = skip the whole stage test)
STAGE_A_TEST_FORCE    = False      # True = redo it even if a report newer than the checkpoints exists
STAGE_A_EXTRA_TEST_WAVS = []       # more test audio files, e.g. ["/workspace/my_voice.wav"]; TEST_WAV (above) is always used
STAGE_A_TEST_HELDOUT  = True       # also use one held-out clip of the dataset's own audio (a second voice, never trained on)
STAGE_A_TEST_SECONDS  = 10         # seconds of each test audio
STAGE_A_TEST_TILE     = 384        # px of one panel (the video is two panels wide)
STAGE_A_TEST_SHOW     = 2          # how many videos to play inline in the notebook (all are saved)

# ---- stage B1: early narrow distillation from the stage A teacher (no emotion LoRA needed)
B1_STEPS      = 20000
B1_WARMUP     = 300
B1_BATCH      = 6             # consecutive FRAME PAIRS per step (+ 1 identity anchor)
B1_LR         = 1e-4
B1_EVAL_EVERY = 1000
B1_GEN_CLIPS  = 600           # clips run through the ORIGINAL adapter for the talking-motion part of the bank
B1_TRANS      = 600           # neutral <-> emotion crossfade sequences
B1_LOSS_TEMPORAL = 5.0        # temporal-pair loss weight (student frame change == teacher frame change)
BLINK_MODE    = "auto"        # auto = the composite the ORIGINAL narrow renderer reproduces best (keeps neutral blinking)
# ============================================================================
if SMOKE_TEST:
    WORK_DIR = WORK_DIR.rstrip("/") + "_smoke"
    MAX_CLIPS = 240
    STAGE_A_STEPS, STAGE_A_CLIPS, STAGE_A_VAL_EVERY, STAGE_A_EVAL_EVERY = 200, 60, 10, 100
    B1_STEPS, B1_WARMUP, B1_EVAL_EVERY, B1_GEN_CLIPS, B1_TRANS = 200, 20, 100, 40, 40
    UPLOAD_REPO = ""
    print("SMOKE TEST: tiny data and 200 steps; gates only print (they do not stop a smoke run).")
print("Configuration loaded. Next: run the helper cell.")
'''

INTRO = r'''
# 05a · Teacher renderer + early narrow renderer (stages A and B1)

This is the **first of three notebooks** that give the Qwen avatar strong, accurate and stable emotions on the
**single avatar** of your dataset (`weights/ref.jpeg` is that avatar; every stage uses it as the reference).

| notebook | what | gate before the next step |
|---|---|---|
| **05a (this)** | data prep → **stage A**: fine-tune the *full* IMTRenderer (teacher) → **stage B1**: early narrow renderer distilled from it | stage A gate (does the full renderer really draw the emotions?), then B1 gate |
| 05b | emotion LoRA, all **12 000 steps, early stopping OFF**, evaluated with the B1 renderer | LoRA stability gate |
| 05c | **stage B2**: final narrow renderer distilled on the *real LoRA output*, six-emotion comparison videos | B2 gate + video gate |

**Why the narrow renderer is distilled twice.** `renderer_narrow.pt` (what streams) was distilled on near-neutral
talking motion, so it flattens emotional motion into a faint whole-frame change. It cannot learn emotion from video
directly (its base frame is the deployment photo); it must copy a teacher that renders emotional motion well.
B1 gives the LoRA evaluation a renderer that can *show* an expression; B2 re-fits it to the motion the trained LoRA
really produces (real clips + real LoRA output + natural transitions + strength variation), so it never sees a
motion range it was not trained on.

**Motion representation (checked end to end).** The motion encoder is frozen, so every motion latent, expression
offset and the LoRA stay valid. Both narrow renderers receive **raw avatar motion** (after guidance → clamp → motion
gain → denormalisation → eased display offset: exactly the live engine); their `motion_mean / motion_std / base_frame`
buffers are copied from `renderer_narrow.pt` and **frozen**, and the script refuses to continue if they differ.

**Gates stop the pipeline.** Each stage writes a `gate.json`; the next stage refuses to start unless it passed, and a
failure prints the failing metric, the emotion / region and the actual cause.

**Pod:** one GPU ≥ 24 GB free (stop Aiden first). **Time:** data ≈ 10-30 min, stage A ≈ 2-4 h (30k steps) + frames
≈ 30 min, B1 ≈ 1-2 h. **Needs:** the dataset with `motion/`, `videos_512/` (single avatar).
**Smoke test first (recommended):** `SMOKE_TEST = True`, run all cells (~30-40 min), then set it to `False` and run again.
'''

GATE_CELL = r'''
def show_gate(path, title):
    """Print a gate json: every failing check with its value / limit, and the actual cause of each family."""
    p = Path(path)
    if not p.exists():
        warn(f"{title}: {p} does not exist")
        return None
    g = json.loads(p.read_text())
    bad = [c for c in g.get("checks", []) if not c.get("ok", True)]
    (ok if g.get("pass") else warn)(f"{title}: {'PASS' if g.get('pass') else 'FAIL'} "
                                   f"({len(g.get('checks', [])) - len(bad)}/{len(g.get('checks', []))} checks ok)")
    for c in bad[:40]:
        info(f"FAIL {c['name']:46s} value {c['value']}  (limit {c['limit']})")
    seen = set()
    for c in bad:
        fam = c["name"].split("/")[0]
        if fam not in seen:
            seen.add(fam)
            info(f"cause of '{fam}': {c.get('cause', '')}")
    return g
'''
