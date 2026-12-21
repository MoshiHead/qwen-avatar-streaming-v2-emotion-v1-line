"""Configuration + text of notebook F0 (read-only baseline diagnosis). Separate from the 05 notebooks on purpose."""

INTRO_F0 = r'''
# F0 · Baseline diagnosis: where does the weak lip-sync come from?  *(read-only)*

First of the **full-renderer** notebooks (F0 → F1 → … , planned after this result). It changes **nothing** that exists:
no weights, no dataset, no pack, no service. It only writes into `WORK_DIR/diagnosis_f0/`.

**The question.** The audio→motion adapter outputs the 32-D IMTalker motion latent that **both** renderers consume.
So is the weak mouth movement caused by (a) the adapter / its labels, (b) the renderer, or (c) a ceiling that even real
speech-to-motion data does not beat? Training a new adapter before knowing this could waste days.

**What it does.** The SAME audio goes through the EXISTING adapter (exact runtime path) and is drawn on

| panel | motion | renderer |
|---|---|---|
| REAL motion \| full | the dataset's real motion latents (ground truth for the same audio) | original IMTalker (`renderer.ckpt`) |
| adapter \| full | the existing adapter | original IMTalker |
| adapter \| narrow | the existing adapter | `renderer_narrow.pt` (what streams today) |
| REAL motion \| narrow | the dataset's real motion | `renderer_narrow.pt` |

and measures, per clip, how closely the mouth region follows the speech (**articulation correlation**, lag in frames)
and how close the adapter's motion is to the real motion (correlation, lag, amplitude). The verdict cell turns the numbers
into findings; every finding quotes the numbers and thresholds it rests on.

**Limits (read before trusting it).** The lip-sync number is a *proxy* (mouth-region change vs speech loudness), not
viseme accuracy, and the dataset's speakers are not the voice the adapter was trained on. Use it to compare sources on
the **same** audio, and always watch the videos.

**Needs:** the outputs of notebook 04/05a on this volume (`weights/`, adapter, and `<WORK_DIR>/data` from 05a Section 7
for the real-motion ceiling; without it only the adapter-vs-renderer comparison runs). **GPU:** one, ≥ 16 GB free.
**Time:** about 10-20 minutes.
'''

CFG_F0 = r'''
# ============================ F0 CONFIGURATION ============================
# ---- the avatar project (same folder as notebooks 04 / 05)
PROJECT_URL    = "https://github.com/MoshiHead/qwen-avatar-streaming-v2-emotion-v1-line.git"
PROJECT_BRANCH = ""                                         # "" = default branch
PROJECT_DIR    = "/workspace/new-qwen-motion-adapter-ready" # shared with notebooks 04 / 05

# ---- the EXISTING adapter under test (the one notebook 04 streams); nothing is trained or changed
ADAPTER_REPO     = "Darknsu/qwen-motion-adapter-v1"
ADAPTER_FILE     = "final.pt"
ADAPTER_REVISION = ""
ADAPTER_SHA256   = "91a3ddb294c190702f2b9b1e78c368b7fdc5d869b308351fbd450e11f5016637"
BASE_ADAPTER_PATH = ""        # or a local final.pt (then the repo fields are ignored)

# ---- where things are
WORK_DIR  = "/workspace/qwen_emotion"          # 05a wrote <WORK_DIR>/data (real audio + real motion); F0 writes diagnosis_f0/
DATA_DIR  = None              # None = <WORK_DIR>/data. Missing -> no real-motion ceiling (the diagnosis is then partial)
TEST_WAV  = None              # extra speech WITHOUT ground truth; None = the project's tools/test_question.wav
TRAIN_GPU   = "auto"
MIN_FREE_GB = 16

# ---- how much to analyse
PER_EMOTION   = 3             # held-out clips per emotion (real audio + real motion)
MAX_SECONDS   = 8.0           # per clip
VIDEOS        = 6             # side-by-side videos written (first N clips)
MOUTH_BOX     = ""            # "x0,y0,x1,y1" frame fractions; "" = this avatar's lips + chin (0.34,0.535,0.645,0.74)
# ============================================================================
print("Configuration loaded. Next: run the helper cell.")
'''

NEED_F0 = ["scripts/env.sh", "scripts/setup_env.sh", "scripts/prepare_student.sh", "scripts/prepare_emotion.sh",
           "src/niloys/qwen_avatar/engine.py", "src/niloys/qwen_avatar/emotion.py",
           "src/niloys/qwen_avatar/emotion_data.py", "src/niloys/qwen_avatar/emotion_preview.py",
           "src/niloys/qwen_avatar/train_emotion_renderer.py", "src/niloys/qwen_avatar/renderer_gate.py",
           "src/niloys/qwen_avatar/lipsync_metrics.py", "src/niloys/qwen_avatar/diagnose_renderers.py",
           "src/niloys/student/model.py", "src/niloys/student/renderer.py",
           "src/imtalker/renderer/train_renderer_avatar.py", "src/imtalker/renderer/models.py",
           "src/imtalker/renderer/vgg19_mask.py", "tools/test_question.wav"]
