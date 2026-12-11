"""Audio -> motion adapter: drive the IMTalker avatar directly from Qwen3-TTS audio.

PersonaPlex is used OFFLINE only, as the teacher that generates (audio, motion) pairs.
At runtime the avatar is: Mimi encoder features -> CausalMotionStudent -> DistilledRenderer.

    dataset.py          dataset layout, stable train/val split, summaries (torch-free)
    monitor.py          GPU discovery, GPU utilisation logger, log helpers (torch-free)
    gen_dataset.py      offline teacher worker: production PersonaPlex + motion student -> dataset
    launch_gen.py       multi-GPU supervisor of the teacher workers (progress, ETA, restarts)
    augment.py          timing-preserving audio augmentation for training
    features.py         streaming Mimi-latent + sub-frame energy features (offline == runtime)
    extract_features.py dataset audio -> feature variants (one shard)
    launch_features.py  feature extraction on every GPU
    train.py            adapter training: single GPU or DDP, resumable, logged
    synthetic.py        synthetic dataset for smoke tests without the teacher
    engine.py           runtime: features + adapter + renderer (shared by service and preview)
    preview.py          teacher|adapter MP4s of held-out sessions, plus a label-free A/V lag measure
    service.py          the real-time avatar service the Qwen voice assistant connects to
    check_service.py    end-to-end protocol check of a running service (Qwen's exact messages)
    timeline.py         torch-free real-time plumbing (segment FIFO, packet format, pacer)
    test_timeline.py    unit tests of the plumbing

Emotion (optional; notebooks 05 + 06, loaded by engine/service with --emotion_pack):
    emotion.py                  emotion LoRA + CFG conditioning on the adapter, pack format, live switching
    emotion_data.py             labelled emotion clips -> Mimi features + retargeted motion targets
    train_emotion.py            emotion LoRA training (PersonaPlex EMOTION_V5 recipe, mapped to the adapter)
    test_emotion.py             equivalence / CUDA-graph / live-switch checks of an emotion pack
    emotion_preview.py          neutral|happy|... comparison grids
    train_emotion_renderer.py   gated narrow-renderer distillation, --stage early|final (-> renderer_early.pt | renderer_emotion_final.pt)
  renderer_gate.py          expression-transfer / visibility / flicker / identity metrics + gate logic (numpy)
  renderer_teacher_check.py stage A gate: does the full (fine-tuned) IMTRenderer draw the emotions?
  renderer_videos.py        six-emotion comparison videos (teacher | original narrow | final) + video gate

Automatic emotion (optional; notebooks 07 + 08, loaded by the service with --emotion_predictor):
    emotion_text.py             torch-free: labels, Aiden's clause segmentation (== live_session), model
                                inputs, code-spoken phrases, the per-reply decision with hysteresis
    emo_pred_data.py            dataset generation with a Qwen3 LLM + blind judge (vLLM / transformers env)
    emo_pred_build.py           filter, dedup, balance, split, validate, report (stdlib)
    emotion_challenge.jsonl     hand-written challenge set (never generated)
    train_emotion_predictor.py  RoBERTa emotion classifier training (single GPU / DDP), evaluation, export
    emotion_predictor.py        runtime loader of the exported pack (+ parity / latency CLI)
    emotion_auto.py             service controller: clause text -> prediction -> emotion at that clause's audio
    test_emotion_text.py        unit tests (segmentation parity, decider, controller, service integration)
    test_emo_pred_pipeline.py   data pipeline test with a fake LLM (plan, shards, resume, build)
"""
