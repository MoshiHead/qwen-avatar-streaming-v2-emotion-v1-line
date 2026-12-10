# new-qwen-motion-adapter-ready

An audio → motion **adapter** that drives the IMTalker real-time talking-head avatar directly from
**Qwen3-TTS** audio, so the Qwen ("Aiden") voice assistant gets the same lip-synced avatar as the
PersonaPlex + IMTalker system, **without running PersonaPlex at runtime**.

```
runtime (one GPU, ~1-1.5 GB, a few ms per 80 ms step)
  Qwen3-TTS clause audio ──► Mimi encoder latent + 8 sub-frame energies (12.5 Hz, streaming)
                         ──► adapter (CausalMotionStudent, 36.8 M params, 160 ms lookahead)
                         ──► distilled IMTalker renderer ──► JPEG frame + its 40 ms of audio ──► browser

training data (offline only)
  user questions ──► production PersonaPlex 7B + motion student (the teacher)
                 ──► (assistant audio, displayed motion, hidden state) every 80 ms
```

## Quick start on RunPod

1. Push this folder to `https://github.com/MoshiHead/new-qwen-motion-adapter-ready`.
2. Pod: any CUDA GPU with compute capability ≥ 8.0 and ≥ 24 GB (RTX 4090/5090, A100, H100, L40S …),
   one or several GPUs, a `/workspace` network volume with ≥ 100 GB free. Set the pod environment
   variable `HF_TOKEN` (an account that accepted the
   [`nvidia/personaplex-7b-v1`](https://huggingface.co/nvidia/personaplex-7b-v1) licence).
3. Upload and run **`notebooks/01_generate_dataset.ipynb`** top to bottom → `data/teacher/`.
4. Run **`notebooks/02_train_adapter.ipynb`** (same volume) → `runs/adapter/final.pt`, verified
   against the real-time service.
5. **Stream:** run **`notebooks/03_stream_avatar_assistant.ipynb`** on a pod with one ≥ 24 GB GPU
   (or two GPUs), ≥ 80 GB volume and HTTP port 8998 exposed. It installs the Qwen ("Aiden") voice
   assistant and this project, downloads the trained adapter from Hugging Face
   (`Darknsu/qwen-motion-adapter-v1` → `final.pt`, checksum-verified), starts the avatar service,
   checks it with Aiden's own voice, starts Aiden connected to it and prints the URL: you talk, the
   avatar answers with lip-synced video. Manual wiring: `integration/qwen_duplex/README.md`.
6. **Stream fast (everyday use):** **`notebooks/04_stream_fast.ipynb`** does only what streaming needs:
   it installs and downloads what is missing (skipped on later runs on the same volume), starts the
   avatar service and Aiden at the same time, and prints the link to a page that shows **only the
   avatar** with **Start / Stop / Reconnect**. No tests or previews (use notebook 03 for diagnosis).
7. **Emotion (optional):** **`notebooks/05_train_emotion_lora.ipynb`** → `emotion_adapter_<run>.pt`,
   then **`notebooks/06_train_emotion_renderer.ipynb`** → `renderer_emotion.pt`, then notebook 04
   with `USE_EMOTION = True`. See [Emotion](#emotion) below.
8. **Automatic emotion (optional):** **`notebooks/07_emotion_predictor_dataset.ipynb`** → dataset,
   **`notebooks/08_train_emotion_predictor.ipynb`** → `emotion_predictor_<run>.pt`, then notebook 04 with
   `USE_EMOTION = True` and `USE_EMOTION_PREDICTOR = True`: the avatar's emotion follows what Aiden says.
   See [Automatic emotion](#automatic-emotion-emotion-predictor) below.
   Notebook 04 has both ON by default and downloads all three trained models (emotion adapter, emotion
   renderer, emotion predictor) from `Darknsu/qwen-avatar-emotions-models-v1` (`EMOTION_MODELS_REPO`; files
   at the repo root, found by their training names).

Notebooks 1 and 2 clone this repository, install everything, use **all GPUs** automatically, log to
`logs/` and resume after any interruption by simply running them again.

## What uses the GPUs, and how

| stage | multi-GPU strategy | resume |
|---|---|---|
| question prompts (Qwen3-TTS) | one TTS process per GPU, questions sharded | existing files kept |
| teacher generation | one PersonaPlex worker per GPU (2 on ≥ 70 GB cards), supervised, global speech-hours target | sessions written atomically; completed ones count; crashed workers restart |
| features | one extraction shard per GPU | only missing sessions |
| adapter training | DistributedDataParallel (torchrun), lr × √N, schedule in samples; a GPU-communication check first picks default NCCL, `NCCL_P2P_DISABLE=1`, gloo or 1 GPU (cloud pods often hang in NCCL P2P) | `checkpoints/latest.pt` every 1000 base steps, also across a different GPU count |
| avatar service | one GPU | – |

## Layout

```
notebooks/01_generate_dataset.ipynb   dataset generation (RunPod)
notebooks/02_train_adapter.ipynb      adapter training + verification (RunPod)
notebooks/03_stream_avatar_assistant.ipynb  Aiden voice assistant + avatar, live, with all checks (RunPod)
notebooks/04_stream_fast.ipynb        Aiden + avatar, start only (avatar-only page, Start/Stop/Reconnect)
notebooks/05_train_emotion_lora.ipynb      emotion LoRA adapter for the motion adapter (RunPod)
notebooks/06_train_emotion_renderer.ipynb  renderer fine-tune + re-distillation for emotional motion (RunPod)
notebooks/07_emotion_predictor_dataset.ipynb  text emotion predictor: dataset generation with Qwen3 (RunPod, 1-4 GPUs)
notebooks/08_train_emotion_predictor.ipynb    text emotion predictor: training + evaluation + export (RunPod, 1-4 GPUs)
scripts/
  setup_env.sh          Python 3.10 env in ./env (torch 2.8 / CUDA 12.8 + pinned production packages)
  prepare_teacher.sh    PersonaPlex + avatar weights, GPU probe, TensorRT decoder (needs HF_TOKEN)
  prepare_student.sh    Mimi + motion student + renderer (public; enough for training and serving)
  make_prompts.sh       user-question WAVs with Qwen3-TTS in ./env-tts (all GPUs)
  generate.sh           teacher dataset on all GPUs           (qwen_avatar.launch_gen)
  features.sh           features on all GPUs                  (qwen_avatar.launch_features)
  train.sh              adapter training on all GPUs          (torchrun + qwen_avatar.train)
  preview.sh            teacher | adapter MP4s of held-out sessions
  serve.sh              the real-time avatar service for the Qwen assistant (port 8999; AVATAR_EMOTION_* env)
  prepare_emotion.sh    ref.jpeg, blink_motion.pt, IMTalker renderer.ckpt (+ --landmarks: face-alignment)
  setup_emogen_env.sh   ./env-emogen (Python 3.12, vLLM 0.10.2 or transformers) for the predictor dataset
  train_emotion_predictor.sh  emotion predictor training on all GPUs (torchrun + qwen_avatar.train_emotion_predictor)
  selftest.sh           unit tests + offline-features == runtime-features check
  gpumon.sh             GPU utilisation/memory logger
  run_teacher.sh        the production PersonaPlex + IMTalker configuration (teacher / live server)
  env.sh                shared environment (DATA_DIR, RUN_DIR, LOG_DIR, ADAPTER, PYTHONPATH)
src/niloys/qwen_avatar/ the adapter: data generation, features, training, runtime engine, service
src/niloys/student/     CausalMotionStudent + DistilledRenderer (shipped architectures, unchanged)
src/niloys/live/        production try19 PersonaPlex + IMTalker server code (the teacher)
src/niloys/*.py         production fast paths (int4 trunk, parallel depformer, Mimi graph, TensorRT)
src/imtalker/           IMTalker live-pipeline code the teacher imports
src/moshi_pkg/          the PersonaPlex moshi package (also provides Mimi)
tools/                  GPU probe, TensorRT builder, prompt synthesis, test question, live-server test
tools/dev/              notebook generators (edit these, not the .ipynb): make_notebooks.py (01, 02),
                        make_stream_notebook.py (03, built from the Qwen repo's aiden_runpod.ipynb),
                        make_fast_stream_notebook.py (04, built from 03; NOTE: regenerating 04 with it
                        drops the emotion cells s4-e01..e04 and the emotion config, re-add them),
                        make_emotion_notebooks.py (05, 06), make_predictor_notebooks.py (07, 08)
integration/qwen_duplex the Qwen assistant files that talk to the avatar service (+ apply script)
```

Generated (git-ignored): `env/`, `env-tts/`, `env-emogen/`, `.miniforge/`, `weights/`, `assets/`, `hf/`, `models/`,
`data/teacher/`, `data/prompts/`, `runs/`, `logs/`.

## Command line (without the notebooks)

```bash
bash scripts/setup_env.sh
HF_TOKEN=hf_... bash scripts/prepare_teacher.sh
bash scripts/selftest.sh
bash scripts/make_prompts.sh
TARGET_HOURS=8 bash scripts/generate.sh          # all GPUs; re-run to resume
bash scripts/features.sh
bash scripts/prepare_student.sh                  # (already satisfied after prepare_teacher.sh)
bash scripts/train.sh                            # all GPUs; re-run to resume
bash scripts/preview.sh --sessions 3
bash scripts/serve.sh                            # then: python -m qwen_avatar.check_service --wav tools/test_question.wav
```

Locations can be changed with `DATA_DIR`, `PROMPTS_DIR`, `RUN_DIR`, `LOG_DIR`, `ADAPTER`.

## The dataset

`data/teacher/` holds one set of files per teacher session (`s<worker>_<index>`): `.audio.npy`
(int16, 24 kHz), `.motion.npy` (f32 [steps, 2, 32], what the live server shows), `.helium.npy` (f16
hidden state, for distillation), `.speech.npy`, `.user_rms.npy`, `.feats.npy` (f16 [variants, steps,
520]) and `.json` (written last = complete). `features.json` records the variants and the Mimi
checksum; `DATASET_READY.json` is written by Notebook 1 after validation. The held-out split is a
hash of the session name (5 %), stable as data grows.

## Adapter checkpoint format

`final.pt` is a regular motion-student pack (`cfg`, `model`, `eval`, `step`) plus `audio_features`
(feature kind, context, lookahead, padding vector, variants, Mimi sha256) and `suggested_gain`; it
loads with the unchanged try19 `load_student` and runs on the CUDA-graphed `make_student_sampler`.

## Emotion

The PersonaPlex emotion recipe (IMTalker_Personaplex_emotion_train_avatar, `EMOTION_V5`) conditions
the IMTalker **FM generator**. This runtime has no FM generator, so the same ideas are mapped onto
the motion adapter and the distilled renderer instead:

| PersonaPlex (FM generator) | here (CausalMotionStudent + DistilledRenderer) |
|---|---|
| 6 emotions + null id 6, adaLN emotion embedding | zero-init emotion embeddings at the adapter input and in every block |
| LoRA r32 / α64 on the FMT | LoRA r32 / α64 on the adapter blocks and heads (Mimi projection frozen), merged at load |
| CFG dropout 0.2, guidance at sampling | 2-row CUDA graph `[null, emotion]`, `null + cfg·(emotion − null)` every 80 ms |
| clip expression loss, audio swap 0.3, neutral context 0.5, 1/√freq weights, WarmupEMA 0.999 | the same, on retargeted avatar motion (speaker neutral → avatar statistics) |
| — | null row trained to reproduce the original adapter: `none` = the original avatar |
| IMTRenderer avatar fine-tune | Stage A (ported), then Stage B: re-distil `renderer_narrow.pt` from it on emotional motion |

**Voice independence + stability (QWEN_EMOTION_V3, open loop).** The emotion dataset's voice is not the streaming
voice (Qwen3-TTS), and the avatar service receives only PCM audio — there is no speaker/voice conditioning
to reuse. Training therefore uses a residual target (`--target residual`, default): lip sync is the frozen
base adapter's own output on the same audio, and the label adds only the slow (~1 s) expression displacement
with the neutral-clip voice bias removed; swapped-audio rows train the label's data-driven offset.
Stability is structural: at runtime only the frozen base adapter's own (null) trajectory is fed back, so the
emotion row is open loop and an emotion error can never accumulate through the residual head — this is what
broke the V1/V2 packs (the emotion row fed on its own output and diverged, e.g. happy/surprise pinned at the
clamp). Training uses exactly that free-run base trajectory as the motion context (`EmotionLoss.base_context`),
so train == runtime by construction. Free-running on the test voice is
tested (`test_voice_eval`: stability, lip-sync, expression probe at cfg 1.0/default/2.0) on the
**runtime-visible steps only**: the student outputs step t-L for audio step t, so the first L
lookahead outputs are a zero-context warm-up the service never displays (`DelayLine` / `run_clip`
discard them); their maximum is logged as `ood_startup_motion` but never gates. Stability itself is
judged in **raw motion units** (what the renderer receives): the safe limit is the original
adapter's raw maximum on the same audio plus twice the largest data expression offset, because a
large *normalized* value can simply mean a dimension with a small `motion_std`. The service's
`motion_gain` (the base adapter's `suggested_gain`) is applied before denormalisation, so the gate
measures the exact motion the renderer would receive. (This raw limit is
a conservative proxy for the renderer's training distribution; `diagnose_emotion` additionally
counts flat/black/white rendered frames.)
`--select_by stable_score` (default) picks the best checkpoint by that probe gated on stability and lip-sync,
a pack is saved at every evaluation (`runs/<run>/packs/stepNNNNNN.pt`), early stopping ends training when the
score stops improving, and a motion clamp stored in the pack (`motion_clamp`) bounds the shown
motion at runtime as the last safety net (CUDA-graph safe; `none` is still exactly the original adapter).
The clamp bounds **normalized** motion, so it is *not* a stability verdict: when the raw motion is already
inside the renderer-safe range a tight clamp only clips emotional peaks (the V1 pack's clamp of 8 cut
happy/surprise/disgust by 30-55 %, which made the faces look weak). Section 9 therefore previews with
`PREVIEW_CLAMP = 0` and the notebook default is `MOTION_CLAMP = 16`; an existing pack can be loosened without
retraining via `--clamp` / `--no-clamp` on `emotion_preview` and `diagnose_emotion`, `--emotion_clamp` on the
service, or `reselect_emotion --apply --apply_clamp N` to bake a new value into the exported pack. `qwen_avatar.diagnose_emotion`
traces adapter → guidance → renderer on the test voice (exit 2 = unstable pack; notebook 05 Section 9 refuses
to export it) and, when the clamp clips a raw-safe run, prints the recommended clamp. `qwen_avatar.inspect_emotion_dims` answers the question the pixel
count cannot: whether the label moves the motion dimensions **this renderer draws**. It prints the
displacement per label in raw units with its strongest dims, the cosine against the dataset offset,
the per-dimension rendered response (amplitude the emotions actually use) and the spatial signature
of each label's change (upper face / mid face / mouth-jaw vs "global head-scale-blur", which is what
looks like the same face). Use it when the six panels still look alike: high overlap between the
label's dims and the responsive dims means raise cfg/strength (or train with a larger expression
weight); low overlap means the target itself is wrong for this avatar and the training target must
emphasise the renderer-responsive dims. `qwen_avatar.reselect_emotion` re-scores every per-evaluation pack with the current
metrics and applies the winner — use it to fix the selection of a run trained before a metrics
change without retraining. Old behaviour: `--target full --select_by val_loss`.

* **Smoke test:** both 05 and 06 have `SMOKE_TEST = True` in Section 0. It runs the whole notebook on a small
  subset (1500 steps in 05, ~30-40 min) into `WORK_DIR_smoke`, with no upload, and ends with *SMOKE TEST PASSED*
  only when the stability gate passes; otherwise it warns that the exported pack is diagnosis-only. Then set it to `False`
  for the real run.
* **05** (`qwen_avatar.emotion_data` → `train_emotion` → `test_emotion` → grids) needs the emotion
  dataset with audio (`wav/…` or the audio track of `videos_512/*.mp4`) and the motion labels;
  output `WORK_DIR/export/emotion_adapter_<run>.pt` (+ optional HF upload).
* **06** (`scripts/prepare_emotion.sh`, `imtalker/renderer/train_renderer_avatar.py`,
  `qwen_avatar.train_emotion_renderer`) → `renderer_emotion.pt`, same format as `renderer_narrow.pt`.
* **04** with `USE_EMOTION = True` (paths or HF repo/file for both) starts the service with:

```bash
AVATAR_RENDERER=/path/renderer_emotion.pt AVATAR_EMOTION_PACK=/path/emotion_adapter.pt \
AVATAR_EMOTION=happy AVATAR_EMOTION_CFG=1.5 AVATAR_EMOTION_STRENGTH=1.0 bash scripts/serve.sh
```

Live control while streaming (no restart, no graph re-capture, crossfaded):
`GET /emotion`, `POST /emotion {"emotion":"sad","cfg":1.5,"strength":1.0}`, or the websocket message
`{"type":"emotion",...}`. Emotions: `none` (original avatar), `neutral`, `happy`, `sad`, `angry`,
`surprise`, `disgust`. With none of the `AVATAR_EMOTION_*` variables set, the service runs exactly as before.

## Automatic emotion (emotion predictor)

```text
user ─► Whisper ─► Qwen3.5 (Aiden) ─► clause text ─┬─► Qwen-TTS ─► QSPK audio ─────────────┐
                                                   └─► {"type":"text"} ─► emotion predictor ┴─► service: set_emotion when
                                                                                                 that clause's audio starts
```

**Why text + context (not audio).** Every reply clause exists as text before its audio
(`live_session.speak`: clause → TTS → avatar), so a text classifier decides while Qwen-TTS synthesises:
zero added latency. Qwen-TTS speaks one fixed voice without emotion control, so the audio would not carry
the intended emotion anyway. The label is the **tone of Aiden's reply** (consoling = sad, outrage on the
user's behalf = angry, factual answer about a sad topic = neutral), decided from
`A = Aiden's reply so far` and `B = "User: … | Aiden before: …"` (`qwen_avatar.emotion_text.model_inputs`,
the same function in training and at runtime).

* **07** (`qwen_avatar.emo_pred_data` / `emo_pred_build`, env `./env-emogen`): Qwen3-4B/8B/14B (chosen by
  GPU memory, thinking off, vLLM or transformers) writes conversations in Aiden's style per planned
  scenario (48 domains + 6 held out, 16 personas, confusable wording, topic ≠ tone, context-only replies,
  emotion shifts); the same LLM, **blind to the target**, judges each reply (two option orders); only
  agreeing, confident, deduplicated, balanced examples are kept. Default 5 000 per emotion + 250 per
  emotion from unseen domains, 1-3 rounds, one process per GPU (1-4), resumable chunks, distribution report.
* **08** (`qwen_avatar.train_emotion_predictor`, project env): RoBERTa classifier (6 layers, 82 M) from
  `j-hartmann/emotion-english-distilroberta-base` (its model card states no licence; `distilroberta-base`
  is the Apache-2.0 alternative), trained on clause prefixes + soft labels, single GPU or DDP, resumable;
  evaluation on val / test / unseen domains / the hand-written challenge set (`emotion_challenge.jsonl`)
  for the full reply, the first clause and every prefix (accuracy, macro P/R/F1, confusion matrices, ECE);
  temperature calibration and decision thresholds (non-neutral decisions ≥ 85 % precise); export
  `emotion_predictor.pt` (weights + tokenizer + calibration + thresholds) with a runtime parity check.
* **Runtime** (`qwen_avatar.emotion_auto`): the Qwen side sends `{"type":"text","epoch","seq","text","user",
  "prev","code"}` before each clause's TTS (only to a service whose hello reports `emotion_auto`). A worker
  thread predicts on the cumulative reply; per-reply hysteresis (first clause: ≥ `min_conf` else neutral;
  later: switch only at ≥ `switch_conf` with a `margin`). The producer applies the decision on the 80 ms
  step where that clause's first audio enters the adapter (`FLAG_FIRST`), with the engine's crossfade;
  a late prediction applies at once; after `rest_s` of silence the face returns to neutral.
  Code-spoken lines ("I'll check the web.", search notices, "Here's what I found: …") keep the emotion.
  Barge-in / new session drop pending decisions. A failing predictor never affects audio or lip-sync.

```bash
AVATAR_EMOTION_PACK=/path/emotion_adapter.pt AVATAR_RENDERER=/path/renderer_emotion.pt \
AVATAR_EMOTION_PREDICTOR=/path/emotion_predictor.pt bash scripts/serve.sh
# optional: AVATAR_EMOTION_AUTO=0|1  AVATAR_EMOTION_AUTO_MIN_CONF  AVATAR_EMOTION_AUTO_SWITCH_CONF
#           AVATAR_EMOTION_AUTO_MARGIN  AVATAR_EMOTION_AUTO_REST_S=2.5  AVATAR_EMOTION_AUTO_NEUTRAL=neutral|none
#           AVATAR_EMOTION_PREDICTOR_DEVICE=cpu
```

Live: `POST /emotion {"auto": false|true}`; a manual `{"emotion": ...}` pauses auto mode until
`{"auto": true}`. `/health` and `GET /emotion` report `emotion_auto` (state, last decision, changes,
late decisions, predict latency); Aiden's log prints `AVATAR_EMOTION <emotion> reason=… p=…` per change.
Tests (CPU, no models): `python -m unittest qwen_avatar.test_emotion_text qwen_avatar.test_emo_pred_pipeline`
(from `src/niloys`) and `test_avatar_sink` in the Qwen repo.

## Real-time protocol (service ⇄ Qwen server)

* Qwen → service: `b"QSPK" | u32 epoch | u32 seq | u32 rate | PCM16` per TTS clause;
  JSON `{"type":"cancel","epoch":E}` on barge-in; `{"type":"viewer","on":bool}`;
  `{"type":"text","epoch":E,"seq":S,"text":…,"user":…,"prev":…,"code":bool}` before a clause's audio
  (automatic emotion; ignored by a service without a predictor).
* service → Qwen: `{"type":"emotion_auto","emotion":…,"reason":…,"p":…,"epoch":E,"seq":S,"late":bool}`
  after each automatic emotion change (logged as `AVATAR_EMOTION`).
* service → Qwen → browser: `b"ADAV" | u32 epoch | AV01 header (44 bytes) | JPEG | 960 PCM16 samples`
  every 40 ms; flags 1 first / 2 last packet of a clause / 4 speech; epoch 0 = idle motion.
* `python -m qwen_avatar.check_service` verifies a running service end to end.

## Tests run while building this project

On CPU (no GPU available while building): plumbing unit tests; offline features == streaming
features (rel. diff 3e-6); feature extraction; training with warm start, checkpoints, resume, and
2-process DDP resuming a 1-process run; learnability (held-out free-running correlation 0.96, lag 0
on a synthetic task); runtime engine + renderer + previews; the avatar service against the
protocol check (sample-exact audio, cancel) and against the Qwen server's real `AvatarSink`;
the multi-worker generation supervisor (restart, global target, resume) with stand-in workers.
The PersonaPlex teacher itself needs the GPU pod (Notebook 1 runs it).
