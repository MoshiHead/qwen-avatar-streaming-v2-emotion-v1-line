"""Configuration + text of notebook F0b (read-only gain sweep + landmark / SyncNet lip-sync). Separate from F0 and 05."""

INTRO_F0B = r'''
# F0b · Gain sweep and a better lip-sync measurement  *(read-only)*

Second of the **full-renderer** notebooks. Like F0 it changes **nothing** that exists (no weights, dataset, pack or service)
and writes only into `WORK_DIR/diagnosis_f0b/`. **No dataset is generated and nothing is trained.**

**Why F0b.** F0 showed that the renderer is not what loosens the mouth (both renderers lip-sync equally), but its metric
(darkening of a fixed mouth box against loudness) cannot tell a mouth that opens from a shadow that moves, and its "ceiling"
was misleading: a smoothed loudness follower scores higher than a real mouth. So the lip-sync problem is **not yet identified**.

**What it does.**
1. The **existing adapter** runs through the exact runtime path (`AudioMotionEngine.run_clip`) at each **motion gain**
   (default 1.0 / 1.25 / 1.5; the gain is a runtime setting of the service, `--motion_gain` / `MOTION_GAIN`).
2. Every motion is drawn on **both renderers** (original full IMTalker, shipped narrow) next to the dataset's **real motion**
   (the positive control).
3. Each video is measured with **68-point facial landmarks** (mouth opening vs the speech, lag, size of the movement, head
   stability, blinks), with **frame quality** (sharpness, flicker, spikes) and with **SyncNet** (LSE-D / LSE-C / offset),
   plus a **mismatched-audio control** that tells whether SyncNet can separate sync from no-sync on this avatar at all.
4. **Validity gates** decide which measurements may be used; the verdict is paired statistics with bootstrap intervals and
   stability checks. A gain is "supported" only if it improves the lip-sync **and** keeps the face steady and in range.
5. **One comparison video per selected clip showing every configuration** (rows = renderer, columns = real | each gain), the
   mouth-opening curves, and an image of the detected landmarks so you can check the detector with your own eyes.

**Limits (read before trusting it).** Landmarks and SyncNet were built for real faces; on a rendered avatar they are
**proxies**, which is why the gates exist. Neither sees teeth, lip rounding quality or whether the expression looks natural:
**watch the videos**. The dataset's speakers are not the voice the adapter was trained on, and 3 clips per emotion is small
(the intervals show how small).

**Needs:** the outputs of notebook 04 / 05a on this volume (`weights/`, adapter, `<WORK_DIR>/data` from 05a Section 7).
**GPU:** one, >= 16 GB free. **Time:** about 25-45 minutes (three gains x two renderers x 19 clips, plus landmarks / SyncNet).
'''

CFG_F0B = r'''
# ============================ F0b CONFIGURATION ============================
# ---- the avatar project (same folder as notebooks 04 / 05 / F0)
PROJECT_URL    = "https://github.com/MoshiHead/qwen-avatar-streaming-v2-emotion-v1-line.git"
PROJECT_BRANCH = ""                                         # "" = default branch
PROJECT_DIR    = "/workspace/new-qwen-motion-adapter-ready" # shared with notebooks 04 / 05 / F0

# ---- the EXISTING adapter under test (the one notebook 04 streams); nothing is trained or changed
ADAPTER_REPO     = "Darknsu/qwen-motion-adapter-v1"
ADAPTER_FILE     = "final.pt"
ADAPTER_REVISION = ""
ADAPTER_SHA256   = "91a3ddb294c190702f2b9b1e78c368b7fdc5d869b308351fbd450e11f5016637"
BASE_ADAPTER_PATH = ""        # or a local final.pt (then the repo fields are ignored)

# ---- where things are
WORK_DIR  = "/workspace/qwen_emotion"          # 05a wrote <WORK_DIR>/data (real audio + real motion); F0b writes diagnosis_f0b/
DATA_DIR  = None              # None = <WORK_DIR>/data. Missing -> no real-motion control (the verdict then says so)
TEST_WAV  = None              # extra speech WITHOUT ground truth; None = the project's tools/test_question.wav
TRAIN_GPU   = "auto"
MIN_FREE_GB = 16

# ---- the sweep
GAINS         = "1.0,1.25,1.5"   # motion gains to test (comma separated). The service default is the adapter's own
                                 # suggested_gain (about 1.05 here); BASE_GAIN is what the others are compared with
BASE_GAIN     = 1.0

# ---- how much to analyse
PER_EMOTION   = 3             # held-out clips per emotion (real audio + real motion); more = narrower intervals, longer run
MAX_SECONDS   = 8.0           # per clip
VIDEOS        = 6             # comparison videos written (round-robin over the emotions: one per emotion first)
TILE          = 256           # px of one tile in the comparison video (2 rows x (1 + gains) columns)

# ---- measurement
USE_SYNCNET   = True          # SyncNet (downloads the published 54 MB model, SHA-256 checked); False = landmarks only
FACE_BOX      = ""            # "x0,y0,x1,y1" in 512-px pixels; "" = detected on the avatar image (weights/ref.jpeg)
MOUTH_BOX     = ""            # F0's proxy box as frame fractions (kept so this run can be compared with F0); "" = default
# ============================================================================
print("Configuration loaded. Next: run the helper cell.")
'''

NEED_F0B = ["scripts/env.sh", "scripts/setup_env.sh", "scripts/prepare_student.sh", "scripts/prepare_emotion.sh",
            "src/niloys/qwen_avatar/engine.py", "src/niloys/qwen_avatar/emotion.py",
            "src/niloys/qwen_avatar/emotion_data.py", "src/niloys/qwen_avatar/emotion_preview.py",
            "src/niloys/qwen_avatar/train_emotion_renderer.py", "src/niloys/qwen_avatar/renderer_gate.py",
            "src/niloys/qwen_avatar/preview.py", "src/niloys/qwen_avatar/test_emotion.py",
            "src/niloys/qwen_avatar/lipsync_metrics.py", "src/niloys/qwen_avatar/diagnose_renderers.py",
            "src/niloys/qwen_avatar/face_metrics.py", "src/niloys/qwen_avatar/syncnet_eval.py",
            "src/niloys/qwen_avatar/sweep_report.py", "src/niloys/qwen_avatar/gain_sweep.py",
            "src/niloys/student/model.py", "src/niloys/student/renderer.py",
            "src/niloys/live/imtalker_try19_student_live.py",
            "src/imtalker/renderer/train_renderer_avatar.py", "src/imtalker/renderer/models.py",
            "src/imtalker/renderer/vgg19_mask.py", "tools/test_question.wav",
            "tools/dev/synth_face.py", "tools/dev/test_lipsync_metrics.py", "tools/dev/test_diagnose_renderers.py",
            "tools/dev/test_face_metrics.py", "tools/dev/test_syncnet_eval.py", "tools/dev/test_sweep_report.py",
            "tools/dev/test_gain_sweep_cpu.py", "tools/dev/test_gain_sweep_e2e_cpu.py"]

