"""The configuration block shared by notebooks 05a / 05b / 05c.

It is generated from ONE text so the three notebooks can never disagree about paths, the base adapter,
the retarget mode or the run name. Per-notebook extras are appended by the caller.
"""

COMMON_CFG = r'''
# ============================ USER CONFIGURATION ============================
# The SAME values must be used in 05a, 05b and 05c (they are generated from one template: only change
# them identically in all three, or leave the defaults).
# ---- SMOKE TEST: run this notebook end to end quickly to check pod, assets and code first.
#      True  = tiny data + few steps, outputs in WORK_DIR + "_smoke" (real results untouched, no upload).
#              Gates are still computed but a failing gate does NOT stop a smoke run (it only prints).
#      Afterwards set False and run all cells again for the real training.
SMOKE_TEST = False

# ---- the avatar project (same folder as notebook 04: the code must contain the emotion files)
PROJECT_URL    = "https://github.com/MoshiHead/qwen-avatar-streaming-v2-emotion-v1-line.git"
PROJECT_BRANCH = ""                                         # "" = default branch
PROJECT_DIR    = "/workspace/new-qwen-motion-adapter-ready" # shared with notebook 04

# ---- the base adapter the emotion LoRA is trained FOR (= the one notebook 04 streams)
ADAPTER_REPO     = "Darknsu/qwen-motion-adapter-v1"
ADAPTER_FILE     = "final.pt"
ADAPTER_REVISION = ""
ADAPTER_SHA256   = "91a3ddb294c190702f2b9b1e78c368b7fdc5d869b308351fbd450e11f5016637"
BASE_ADAPTER_PATH = ""        # or a local final.pt (then the repo fields are ignored)

# ---- data + outputs (ONE avatar: the dataset contains a single identity, weights/ref.jpeg is that avatar)
EMOTION_DATASET_DIR = None    # None = auto: /workspace/emotion_dataset, /workspace/speech2avatar/emotion_dataset, ...
WORK_DIR  = "/workspace/qwen_emotion"                     # persistent outputs (data, runs, renderers, logs)
RUN_NAME  = "emotion_v1"                                  # the LoRA run (05b); 05c reads its exported pack
TEST_WAV  = None              # test speech for the grids / videos; None = the project's tools/test_question.wav
                              # (best: a NEUTRAL Aiden/Qwen-TTS clause, the voice the avatar will hear)
TRAIN_GPU   = "auto"
MIN_FREE_GB = 20
UPLOAD_REPO = ""              # optional HF model repo for the result (needs an HF_TOKEN pod environment variable)

# ---- data preparation (05a, Section 7)
RETARGET   = "mean"           # dataset speaker -> this avatar's motion space: avatar_mean + (m - neutral mean).
                              # One avatar, so this is a pure shift; expression offsets stay unscaled (as the reference).
N_AUG      = -1               # audio augmentation variants; -1 = the same as the base adapter
VAL_PCT    = 4.0              # held-out clips (%)
MAX_CLIPS  = 0                # 0 = all; e.g. 300 for a quick trial run
DEFAULT_OFFSET = 1.0          # additive peak-offset strength = the pack's runtime default (used in training AND in the
                              # renderer banks, so B1 / B2 see the motion the service will really produce)
DEFAULT_CFG    = 1.5          # emotion guidance stored in the pack (runtime default)
MOTION_CLAMP   = 16.0         # runtime safety clamp on NORMALIZED motion stored in the pack (0 = off)
'''

# the smoke override each notebook applies after its own config
SMOKE_NOTE = r'''
if SMOKE_TEST:
    WORK_DIR = WORK_DIR.rstrip("/") + "_smoke"
    UPLOAD_REPO = ""
'''
