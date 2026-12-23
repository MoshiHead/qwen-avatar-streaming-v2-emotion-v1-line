"""The automatic 'stage test' cell shared by notebooks 05a / 05b / 05c (ONE template, so the three can never drift apart).

Each notebook runs it right after its main task:

    05a  original full renderer      vs  stage A fine-tuned full renderer        (after A2, before the A3 / A4 gate)
    05b  original adapter            vs  trained emotion adapter, 6 emotions     (after Section 9, before the export)
    05c  previous renderer (B1)      vs  final narrow renderer (B2), 6 emotions  (after B2, before the video gate)

The cell calls qwen_avatar.stage_test_videos (videos + analysis + test_analysis.md in WORK_DIR/test_reports/<folder>/). It is
read-only and NEVER raises: every problem becomes a warning (and a report with status SKIPPED / FAILED / PARTIAL), so it can never
stop 'Run All' or change a training result.
"""

CELL = r'''
header("@@HEADER@@")
TEST_OUT = WORK / "test_reports" / "@@FOLDER@@"
TEST_REPORT = TEST_OUT / "metrics" / "metrics.json"


def _heldout_wav():
    """A held-out clip of the dataset's own audio (a second voice, never trained on); None when unavailable. Never raises."""
    try:
        import wave
        import numpy as np
        _idx = json.loads((DATA / "index.json").read_text())
        _val = [c for c in _idx["clips"] if c["val"] and c["emotion"] == 0] or [c for c in _idx["clips"] if c["val"]]
        if not _val:
            return None
        _pcm = np.load(DATA / f"{_val[0]['name']}.audio.npy")
        _w = WORK / "heldout_clip.wav"
        with wave.open(str(_w), "wb") as _f:
            _f.setnchannels(1); _f.setsampwidth(2); _f.setframerate(24000); _f.writeframes(_pcm.astype("<i2").tobytes())
        info(f"held-out test clip: {_val[0]['name']} (not used for training)")
        return _w
    except Exception as _e:
        warn(f"no held-out test clip ({type(_e).__name__}: {_e}); only the configured test audio is used")
        return None


def _stage_test_fresh(_inputs):
    """True when a COMPLETED / PARTIAL report exists that is newer than every checkpoint it tests (nothing to redo)."""
    if not TEST_REPORT.exists():
        return False
    try:
        _st = json.loads(TEST_REPORT.read_text()).get("status")
    except Exception:
        return False
    return _st in ("COMPLETED", "PARTIAL") and all(Path(p).exists() and Path(p).stat().st_mtime <= TEST_REPORT.stat().st_mtime for p in _inputs)


def _stage_test_summary():
    if not TEST_REPORT.exists():
        warn("No test report was written (output above). Nothing else is affected; fix the cause and re-run this cell.")
        return
    _rep = json.loads(TEST_REPORT.read_text())
    _cnt = {}
    for _i in _rep.get("issues", []):
        _cnt[_i["severity"]] = _cnt.get(_i["severity"], 0) + 1
    _line = ", ".join(f"{k} {_cnt[k]}" for k in ("critical", "high", "medium", "low", "info") if k in _cnt) or "none"
    (ok if _rep["status"] == "COMPLETED" else warn)(
        f"Stage test {_rep['status']}" + (f" ({_rep['status_note']})" if _rep.get("status_note") else "")
        + f": {len(_rep.get('video_paths', {}))} videos | issues: {_line}")
    for _i in [i for i in _rep.get("issues", []) if i["severity"] in ("critical", "high")][:6]:
        info(f"{_i['id']} [{_i['severity']}] {_i['title']}" + (f" ({_i['emotion']})" if _i.get("emotion") else "") + f": {_i['detail'][:140]}")
    ok(f"Report (give this file to Claude Code): {TEST_OUT / 'test_analysis.md'}")
    for _p in sorted((TEST_OUT / "grids").glob("*.png"))[:2]:
        print(_p.name, "(rows: emotions; columns: A | B | difference x4)")
        show_image(_p, width=700)
    for _p in sorted((TEST_OUT / "videos").glob("*.mp4"))[:@@SHOW@@]:
        print(_p.name, "(left: A | right: B)")
        show_video(_p, width=900)


def _run_stage_test():
    if not @@ENABLE@@:
        info("@@ENABLE@@ = False: skipped.")
        return
    if job_running("@@JOB@@"):
        warn("@@WHAT@@ is still running: the stage test is made when it has finished. Re-run this cell then.")
        return
    _inputs = @@INPUTS@@
    if _stage_test_fresh(_inputs) and not @@FORCE@@:
        ok(f"Stage test for these checkpoints already exists in {TEST_OUT} (set @@FORCE@@ = True to redo it).")
    else:
        _wavs = [TEST] + [Path(p) for p in @@EXTRA@@]
        if @@HELDOUT@@ and _heldout_wav() is not None:
            _wavs.append(WORK / "heldout_clip.wav")
        _cmd = (f'"$PY" -u -m qwen_avatar.stage_test_videos --stage @@STAGE@@ --out {shlex.quote(str(TEST_OUT))} '
                f'--base {shlex.quote(str(ADAPTER))} --mimi "$W/mimi.safetensors" --ref "$W/ref.jpeg" '
@@CMD@@
                f'--seconds @@SECONDS@@ --tile @@TILE@@ --device cuda ' + " ".join(f"--wav {shlex.quote(str(w))}" for w in _wavs)@@EXTRAARGS@@)
        rc, _out = psh(_cmd, check=False)
        if rc != 0:
            warn(f"The stage test exited with code {rc} (output above). Nothing else is affected; fix the cause and re-run this cell.")
    _stage_test_summary()


try:
    _run_stage_test()
except Exception as _e:                      # the test is a bonus: it must never stop the pipeline
    warn(f"The stage test could not be run ({type(_e).__name__}: {_e}). Nothing else is affected.")
'''

# Per-stage values of the placeholders. Config names differ per notebook (they live in each notebook's own configuration cell).
STAGES = {
    "05a": dict(
        HEADER="Stage A5 · Test videos + quality analysis: original full renderer vs the fine-tuned renderer (same test audio)",
        FOLDER="05a_full_renderer", JOB="renderer_ft", WHAT="Stage A training", ENABLE="STAGE_A_TEST_VIDEOS", FORCE="STAGE_A_TEST_FORCE",
        EXTRA="STAGE_A_EXTRA_TEST_WAVS", HELDOUT="STAGE_A_TEST_HELDOUT", SECONDS="{STAGE_A_TEST_SECONDS}", TILE="{STAGE_A_TEST_TILE}",
        SHOW="STAGE_A_TEST_SHOW", STAGE="05a",
        INPUTS='[FT_CKPT, ADAPTER, PROJECT / "weights" / "renderer.ckpt"]',
        CMD="                f'--blink \"$W/blink_motion.pt\" --narrow \"$W/renderer_narrow.pt\" --orig \"$W/renderer.ckpt\" '\n"
            "                f'--ft {shlex.quote(str(FT_CKPT))} --emotion_data {shlex.quote(str(DATA))} --offset {DEFAULT_OFFSET} '",
        EXTRAARGS=""),
    "05b": dict(
        HEADER="Section 9b · Test videos + quality analysis: original adapter vs the trained emotion adapter, all six emotions",
        FOLDER="05b_emotion_lora", JOB="train_emotion", WHAT="The LoRA training", ENABLE="LORA_TEST_VIDEOS", FORCE="LORA_TEST_FORCE",
        EXTRA="LORA_EXTRA_TEST_WAVS", HELDOUT="LORA_TEST_HELDOUT", SECONDS="{LORA_TEST_SECONDS}", TILE="{LORA_TEST_TILE}",
        SHOW="LORA_TEST_SHOW", STAGE="05b",
        INPUTS="[PACK, EARLY, ADAPTER]",
        CMD="                f'--pack {shlex.quote(str(PACK))} --renderer {shlex.quote(str(EARLY))} '",
        EXTRAARGS=""),
    "05c": dict(
        HEADER="Stage B2b · Test videos + quality analysis: previous renderer (B1) vs the final renderer (B2), all six emotions",
        FOLDER="05c_final_renderer", JOB="renderer_final", WHAT="Stage B2 training", ENABLE="FINAL_TEST_VIDEOS", FORCE="FINAL_TEST_FORCE",
        EXTRA="FINAL_EXTRA_TEST_WAVS", HELDOUT="FINAL_TEST_HELDOUT", SECONDS="{FINAL_TEST_SECONDS}", TILE="{FINAL_TEST_TILE}",
        SHOW="FINAL_TEST_SHOW", STAGE="05c",
        INPUTS="[FINAL, EARLY, PACK, ADAPTER]",
        CMD="                f'--pack {shlex.quote(str(PACK))} --prev {shlex.quote(str(EARLY))} --final {shlex.quote(str(FINAL))} '",
        EXTRAARGS=""),
}


def build_cell(stage: str) -> str:
    """The notebook cell source of one stage (placeholders filled in; asserted: none may remain)."""
    src = CELL
    for k, v in STAGES[stage].items():
        src = src.replace(f"@@{k}@@", v)
    assert "@@" not in src, f"unfilled placeholder in the {stage} stage-test cell"
    return src


def config_block(stage: str) -> str:
    """The configuration lines each notebook adds to its own Section 0 (same meaning, a per-notebook prefix)."""
    what = {"05a": "original full renderer vs the fine-tuned one", "05b": "original adapter vs the trained emotion adapter (six emotions)",
            "05c": "previous renderer (B1) vs the final renderer (B2) (six emotions)"}[stage]
    when = {"05a": "as soon as stage A has finished", "05b": "after the LoRA evaluation (Section 9), before the export",
            "05c": "after stage B2, before the video gate"}[stage]
    # 05a keeps its existing STAGE_A_TEST_* names (VIDEOS / FORCE / SECONDS / TILE / SHOW / EXTRA_TEST_WAVS) and gains HELDOUT only
    names = {"05a": ("STAGE_A_TEST_VIDEOS", "STAGE_A_TEST_FORCE", "STAGE_A_EXTRA_TEST_WAVS", "STAGE_A_TEST_SECONDS", "STAGE_A_TEST_TILE",
                     "STAGE_A_TEST_SHOW", "STAGE_A_TEST_HELDOUT"),
             "05b": ("LORA_TEST_VIDEOS", "LORA_TEST_FORCE", "LORA_EXTRA_TEST_WAVS", "LORA_TEST_SECONDS", "LORA_TEST_TILE", "LORA_TEST_SHOW",
                     "LORA_TEST_HELDOUT"),
             "05c": ("FINAL_TEST_VIDEOS", "FINAL_TEST_FORCE", "FINAL_EXTRA_TEST_WAVS", "FINAL_TEST_SECONDS", "FINAL_TEST_TILE",
                     "FINAL_TEST_SHOW", "FINAL_TEST_HELDOUT")}[stage]
    v, f, x, s, t, sh, h = names
    sec = {"05a": 10, "05b": 10, "05c": 10}[stage]
    return (f"# ---- automatic test videos + quality analysis ({what}); runs {when}.\n"
            f"#      Output: WORK_DIR/test_reports/<stage>/ (videos, grids, metrics, test_analysis.md). Read-only; never blocks the pipeline.\n"
            f"{v:<24}= True        # False = skip the whole stage test\n"
            f"{f:<24}= False       # True = redo it even if a report newer than the checkpoints exists\n"
            f"{x:<24}= []          # more test audio, e.g. [\"/workspace/my_voice.wav\"]; TEST_WAV (above) is always used\n"
            f"{h:<24}= True        # also use one held-out clip of the dataset's own audio (a second voice)\n"
            f"{s:<24}= {sec}          # seconds of each test audio\n"
            f"{t:<24}= 384         # px of one panel (a video is two panels wide)\n"
            f"{sh:<24}= 2          # how many videos to play inline (all are saved)\n")

