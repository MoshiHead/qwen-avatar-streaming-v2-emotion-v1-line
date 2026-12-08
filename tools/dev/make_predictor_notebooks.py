"""Generate notebooks/07_emotion_predictor_dataset.ipynb and notebooks/08_train_emotion_predictor.ipynb.

    python tools/dev/make_predictor_notebooks.py

Same conventions as notebooks 05/06 (tools/dev/make_emotion_notebooks.py, whose helper cells are
reused): one project folder shared with notebook 04, background jobs that survive a closed tab and
resume, SMOKE_TEST switch, no key ever written into a notebook (an optional HF_TOKEN pod env
variable is used only for private downloads / the optional upload).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_emotion_notebooks import COMMON_HELPERS, ENV_CELL, PROJECT_CELL, ROOT, nb   # noqa: E402

PROJECT_CFG = r'''
# ---- the avatar project (same as notebooks 04-06: the code must contain the predictor files)
PROJECT_URL    = "https://github.com/MoshiHead/qwen-avatar-streaming-v2-emotion-v1.git"
PROJECT_BRANCH = ""                                         # "" = default branch
PROJECT_DIR    = "/workspace/new-qwen-motion-adapter-ready" # shared with notebook 04
'''

MULTI_GPU_CELL = r'''
header("Section 1 · GPUs")
G = gpus()
if not G:
    fail("nvidia-smi shows no GPU: start a GPU pod.")
free = lambda g: g["total_gb"] - g["used_gb"]
for g in G:
    info(f"GPU {g['index']}: {g['name']} {g['total_gb']:.0f} GB ({g['used_gb']:.1f} GB in use)")
if GPU_IDS:
    chosen = [g for g in G if g["index"] in [int(i) for i in GPU_IDS]]
    if len(chosen) != len(GPU_IDS):
        fail(f"GPU_IDS {GPU_IDS} not all present (nvidia-smi shows {[g['index'] for g in G]})")
else:
    chosen = sorted([g for g in G if free(g) >= MIN_FREE_GB], key=free, reverse=True)
n_want = len(chosen) if str(NUM_GPUS).lower() == "auto" else int(NUM_GPUS)
if n_want > len(chosen):
    warn(f"NUM_GPUS = {NUM_GPUS} but only {len(chosen)} GPU(s) have >= {MIN_FREE_GB} GB free: using {len(chosen)}.")
chosen = sorted(chosen[:max(1, min(4, n_want))], key=lambda g: g["index"])
if not chosen or min(free(g) for g in chosen) < MIN_FREE_GB:
    fail(f"No GPU with >= {MIN_FREE_GB} GB free. Stop Aiden / the avatar (notebook 04, STOP cell) or use a bigger GPU.")
GPU_LIST = [g["index"] for g in chosen]
MIN_FREE = min(free(g) for g in chosen)
MIN_TOTAL = min(g["total_gb"] for g in chosen)
GPU_SETUP_EXTRA
free_disk = shutil.disk_usage(WORK).free / 1e9
(ok if free_disk > DISK_NEED_GB else warn)(f"Disk free in {WORK}: {free_disk:.0f} GB (need ~{DISK_NEED_GB} GB)")
ok(f"Using {len(GPU_LIST)} GPU(s): {GPU_LIST} ({chosen[0]['name']}; min free {MIN_FREE:.0f} GB)")
'''

# ====================================================================== notebook 07

NB07 = [
("markdown", r'''
# 07 · Emotion predictor — dataset generation

The avatar can show `neutral, happy, sad, angry, surprise, disgust` (notebooks 05 + 06). This notebook builds the
data for the **emotion predictor** that chooses the emotion automatically from what Aiden is about to say:

```
user speech ─► Whisper ─► Qwen3.5 (Aiden) ─► reply clauses ─► Qwen-TTS ─► audio ─┐
                                   │                                              ├─► avatar service: emotion LoRA + renderer
                                   └─► clause TEXT ─► emotion predictor ─► emotion ┘   (switches when that clause is heard)
```

Next: `08_train_emotion_predictor.ipynb` (training) → notebook 04 with `USE_EMOTION_PREDICTOR = True`.

**Smoke test first (recommended):** `SMOKE_TEST = True` in Section 0, run all cells (~15-25 min incl. the model
download; 30 examples per emotion, own `WORK_DIR_smoke` folder, no upload). When it ends with *SMOKE TEST PASSED*,
set it back to `False` and run all cells again.
'''),
("markdown", r'''
## Analysis · what data the predictor needs (and why)

**What is predicted.** The emotion the avatar's face must show *while Aiden speaks a reply* = the **tone of Aiden's
reply**, not the topic and not the user's feeling. A factual answer about a funeral is `neutral`; consoling someone is
`sad`; "That's not okay, he can't keep your deposit" is `angry` (on the user's behalf), "No way, at eighty?" is `surprise`.

**Input = text + conversation context, no audio.** In the live pipeline (`live_session.speak`) every clause's text
exists *before* its audio: Qwen streams the reply, `PublicSpeech` cuts it into clauses (a 6-word lead-in first), each
clause goes to Qwen-TTS. Predicting from text therefore costs **zero latency** (it runs while TTS synthesises) and the
decision is ready when the clause's audio reaches the avatar. Audio would add nothing: Qwen-TTS speaks with **one fixed
voice and no emotion control**, so the prosody does not carry the intended emotion — the words do.
Context matters for short / ambiguous replies ("Oh no." = sad or disgust?), so the model sees
`A = Aiden's reply so far` and `B = "User: <latest user message> | Aiden before: <previous reply>"`.

**Clause-level decisions.** The avatar decides at the first clause (what it knows when speaking starts) and may switch
later in the same reply. Every example stores Aiden's real clause cuts (`clauses`, the exact `live_session` code), and
training samples cut the reply at those boundaries.

**Format.** JSONL, one example per line:
`id, emotion, label (0-5), split, user, prev, history[{user, assistant}], response, clauses[], judge_probs[6], mode,
domain, situation, source, gen_model` — `dataset/{train,val,test,test_unseen}.jsonl` + `dataset/meta.json`.

**How much.** Default 5 000 in-domain examples per emotion (≈ 4 400 train / 300 val / 300 test) + 250 per emotion in
**6 held-out topic domains** (`test_unseen`: checks generalisation to topics never seen in training). A 82 M-parameter
classifier fine-tuned from an emotion model saturates around 2-5 k examples per class; the hard cases below need the
volume. ≈ 1.6 × that is generated (filtering keeps ~60-80 %); a second / third round tops up classes that fell short.

**Diversity and hard cases (planned per example, deterministic).** 48 domains, 16 user personas, message lengths,
0-2 earlier turns (with emotion shifts), 1-3 sentence replies, opening styles, banned stock openers, plus on purpose:
*confusable wording* ("sorry" in a routine clarification, "I can't believe" as outrage vs astonishment, "sick" =
great), *topic ≠ tone* (neutral facts about sad / gross topics, emotional reactions to everyday topics), *context-only*
short replies, *neutral requests* (timers, directions, maths). Aiden's style: spoken, 1-3 short sentences, no markdown.

**Correct labels (noisy labels avoided).** A Qwen3 LLM writes each example for a target emotion; then the **same LLM,
blind to the target**, judges which expression the avatar must show (multiple choice, next-token probabilities, two
option orders to cancel letter bias). An example is kept only if both orders pick the target with probability ≥
`MIN_P`. Then exact / near-duplicate removal (also replies that occur with two labels), a cap on frequent openers per
class (no "I'm so sorry" shortcut), balancing that keeps the hard-case mix, a split by id hash. The judge's averaged
probabilities are kept as soft labels. A hand-written **challenge set** (120 examples, `emotion_challenge.jsonl`,
never generated) is used by notebook 08 as an independent check.
'''),
("markdown", "## 0 · Configuration"),
("code", r'''
# ============================ USER CONFIGURATION ============================
# ---- SMOKE TEST: the WHOLE notebook end to end on a tiny dataset (30 per emotion, 1 round), outputs in
#      WORK_DIR + "_smoke", no upload. Afterwards set False and run all cells again.
SMOKE_TEST = False
''' + PROJECT_CFG + r'''
# ---- outputs
WORK_DIR = "/workspace/qwen_emotion_predictor"     # dataset/, reports/, gen/ (raw), logs/

# ---- generator LLM (separate env ./env-emogen; Qwen3 with thinking OFF)
GEN_MODEL   = "auto"          # "auto": >=44 GB free -> Qwen/Qwen3-14B, >=20 GB -> Qwen/Qwen3-8B, else Qwen/Qwen3-4B
                              # or an HF repo id / a local model folder
BACKEND     = "auto"          # "auto" (vLLM, falls back to transformers) | "vllm" | "hf"
NUM_GPUS    = "auto"          # "auto" = every GPU with >= MIN_FREE_GB free (max 4) | 1..4
GPU_IDS     = None            # e.g. [0, 1] to pick GPUs by index; None = automatic
MIN_FREE_GB = 14
GPU_MEM     = 0.88            # vLLM memory share (lowered automatically if the GPU is partly in use)
MAX_MODEL_LEN = 4096
TEMPERATURE = 0.95
TOP_P       = 0.95
SEED        = 0

# ---- amounts (see the analysis above)
TARGET_PER_EMOTION = 5000     # in-domain examples per emotion (train + val + test)
UNSEEN_PER_EMOTION = 250      # held-out-domain test examples per emotion
OVERGENERATE       = 1.6      # first round generates this x the target (filtering drops ~20-40 %)
MAX_ROUNDS         = 3        # top-up rounds for classes that fell short
CHUNK              = 256      # examples per resumable work unit

# ---- quality filters (qwen_avatar/emo_pred_build.py)
MIN_P      = 0.6              # blind judge probability of the target (both option orders must pick it)
MIN_MASS   = 0.3              # judge must answer with an option letter
OPENER_CAP = 0.04             # max share of one 3-word opener per class
VAL_PCT, TEST_PCT = 6.0, 6.0
RESTART    = False            # True: delete generated data in WORK_DIR and start over (default: resume)

# ---- optional upload of dataset/ + reports/ to a PRIVATE Hugging Face dataset repo (needs HF_TOKEN pod env var)
UPLOAD_REPO = ""              # e.g. "your-name/qwen-emotion-predictor-data"; "" = no upload
# ============================================================================
if SMOKE_TEST:
    WORK_DIR = WORK_DIR.rstrip("/") + "_smoke"
    TARGET_PER_EMOTION, UNSEEN_PER_EMOTION, OVERGENERATE, MAX_ROUNDS, CHUNK = 30, 5, 2.0, 1, 64
    UPLOAD_REPO = ""
    print(f"SMOKE TEST: {TARGET_PER_EMOTION}/emotion, 1 round, outputs in {WORK_DIR} (no upload).")
print("Configuration loaded. Next: run the helper cell.")
'''),
("code", COMMON_HELPERS),
("code", MULTI_GPU_CELL.replace("GPU_SETUP_EXTRA", r'''if str(GEN_MODEL).lower() == "auto":
    GEN_MODEL = "Qwen/Qwen3-14B" if MIN_FREE >= 44 else "Qwen/Qwen3-8B" if MIN_FREE >= 20 else "Qwen/Qwen3-4B"
    info(f"generator chosen for {MIN_FREE:.0f} GB free: {GEN_MODEL}")
GPU_MEM_EFF = round(min(GPU_MEM, max(0.3, (MIN_FREE - 1.5) / MIN_TOTAL)), 3)
if GPU_MEM_EFF < GPU_MEM:
    warn(f"GPU partly in use: vLLM memory share lowered to {GPU_MEM_EFF}")''').replace("DISK_NEED_GB", "40")),
("code", PROJECT_CELL.replace("NEED_FILES", repr([
    "scripts/env.sh", "scripts/setup_env.sh", "scripts/setup_emogen_env.sh",
    "src/niloys/qwen_avatar/emotion_text.py", "src/niloys/qwen_avatar/emo_pred_data.py",
    "src/niloys/qwen_avatar/emo_pred_build.py", "src/niloys/qwen_avatar/emotion_challenge.jsonl",
    "src/niloys/qwen_avatar/test_emotion_text.py", "src/niloys/qwen_avatar/test_emo_pred_pipeline.py",
    "integration/qwen_duplex/live_session.py"])).replace("emotion files present", "predictor files present")),
("code", ENV_CELL),
("code", r'''
header("Section 4 · Generation environment (./env-emogen: Python 3.12, vLLM / transformers for Qwen3)")
t0 = time.time()
psh(f"EMOGEN_BACKEND={shlex.quote(BACKEND)} bash scripts/setup_emogen_env.sh", tail=40)
GENV = PROJECT / "env-emogen"
GPY = GENV / "bin" / "python"
GEN_BACKEND = (GENV / ".backend").read_text().strip()
if GEN_BACKEND == "hf" and BACKEND == "auto":
    warn("vLLM is not usable on this pod: the transformers backend is used (works, ~5-10x slower).")
ok(f"generation env ready ({GEN_BACKEND}) in {(time.time() - t0) / 60:.1f} min: {GPY}")
'''),
("code", r'''
header("Section 5 · Generator model")
if Path(str(GEN_MODEL)).is_dir():
    MODEL_DIR = Path(GEN_MODEL)
else:
    MODEL_DIR = PROJECT / "models" / str(GEN_MODEL).replace("/", "__")
    if not (MODEL_DIR / "config.json").exists() or not list(MODEL_DIR.glob("*.safetensors")):
        t0 = time.time()
        get = (f'HF_HUB_ENABLE_HF_TRANSFER=1 "{GPY}" -c "import os,sys; from huggingface_hub import snapshot_download; '
               f'print(snapshot_download(sys.argv[1], local_dir=sys.argv[2], '
               f'allow_patterns=[\'*.json\', \'*.safetensors\', \'*.txt\'], token=os.environ.get(\'HF_TOKEN\') or None))" '
               f'{shlex.quote(str(GEN_MODEL))} {shlex.quote(str(MODEL_DIR))}')
        psh(get, keep_token=True, quiet=True)
        info(f"downloaded in {(time.time() - t0) / 60:.1f} min")
cfg = json.loads((MODEL_DIR / "config.json").read_text())
size = sum(p.stat().st_size for p in MODEL_DIR.glob("*.safetensors")) / 1e9
if not (MODEL_DIR / "tokenizer_config.json").exists() or size < 1:
    fail(f"{MODEL_DIR} is incomplete (tokenizer / weights missing): delete it and re-run.")
ok(f"{MODEL_DIR.name}: {cfg.get('model_type')} {size:.1f} GB")
'''),
("markdown", r'''
## 6 · Smoke tests
1. Unit tests (CPU, seconds): clause segmentation is byte-identical to `live_session.py`, labels = the emotion adapter's,
   decision hysteresis, the automatic-emotion controller, and the whole data pipeline (plan → shards → resume → build)
   with a fake LLM.
2. One real batch on the GPU: 2 examples per emotion generated + blind-judged with the chosen model and backend. The cell
   stops here if the model / backend does not produce usable examples, before hours of GPU time are spent.
'''),
("code", r'''
header("Section 6 · Smoke tests")
psh('"$PY" -m unittest qwen_avatar.test_emotion_text qwen_avatar.test_emo_pred_pipeline', quiet=True, tail=40)
ok("unit tests passed")
SMOKE_OUT = WORK / "smoke" / "smoke_examples.jsonl"
rc, out = psh(f'CUDA_VISIBLE_DEVICES={GPU_LIST[0]} "{GPY}" -u -m qwen_avatar.emo_pred_data smoke --n 2 '
              f'--model {shlex.quote(str(MODEL_DIR))} --backend {GEN_BACKEND} --gpu_mem {GPU_MEM_EFF} '
              f'--max_model_len {MAX_MODEL_LEN} --temperature {TEMPERATURE} --top_p {TOP_P} --seed {SEED} '
              f'--out {shlex.quote(str(SMOKE_OUT))}', check=False)
line = next((l for l in reversed(out.splitlines()) if l.startswith("SMOKE ")), None)
if rc != 0 or line is None:
    fail("The generation smoke test crashed (output above). Common causes: GPU memory in use (lower GPU_MEM), "
         "an incomplete model folder, or vLLM on this GPU (set BACKEND = \"hf\").")
st = json.loads(line[6:])
info(f"smoke batch: {st}")
if st["valid"] < st["items"] // 2 or st["judged"] < st["valid"] or st["agree"] < st["items"] // 3:
    fail(f"The model produced too few usable examples ({st}). Use a bigger GEN_MODEL or check the printed examples.")
(ok if st["agree"] >= st["items"] * 2 // 3 else warn)(
    f"generation + blind judging work: {st['valid']}/{st['items']} valid, judge agrees on {st['agree']}")
'''),
("markdown", r'''
## 7 · Generate (all GPUs, background, resumable)
One background process per GPU (`gen_r<round>_s<k>` in `WORK_DIR/logs`), each handling every n-th chunk; finished chunks
are skipped, so re-running this cell continues where it stopped (also with a different number of GPUs). After each
round the dataset is built and the shortfall per class is generated in the next round (up to `MAX_ROUNDS`).
Interrupting the cell does **not** stop the GPU jobs; re-run it to keep waiting.
'''),
("code", r'''
header("Section 7 · Generate")
q = shlex.quote
GEN_NAMES = lambda R: [f"gen_r{R}_s{k}" for k in range(len(GPU_LIST))]
if RESTART:
    if any(job_running(n) for R in range(MAX_ROUNDS) for n in GEN_NAMES(R)):
        fail("RESTART: generation jobs are still running; stop them first (Section 7b).")
    for d in ("plan", "gen", "progress", "dataset", "reports"):
        shutil.rmtree(WORK / d, ignore_errors=True)
    (WORK / "deficits.json").unlink(missing_ok=True)
    info("RESTART: previous generated data removed.")

def build_dataset():
    rc, out = psh(f'"$PY" -m qwen_avatar.emo_pred_build --out {q(str(WORK))} --target {TARGET_PER_EMOTION} '
                  f'--unseen_target {UNSEEN_PER_EMOTION} --min_p {MIN_P} --min_mass {MIN_MASS} '
                  f'--opener_cap {OPENER_CAP} --val_pct {VAL_PCT} --test_pct {TEST_PCT} --seed {SEED}', quiet=True)
    return json.loads(next(l for l in reversed(out.splitlines()) if l.startswith("BUILD "))[6:])

def progress(R):
    st = [json.loads(p.read_text()) for p in sorted((WORK / "progress").glob(f"r{R}_shard*.json"))]
    if not st:
        return "loading the model ..."
    done, mine = sum(s["chunks_done"] for s in st), sum(s["chunks_mine"] for s in st)
    rate = sum(s["items_per_s"] for s in st)
    eta = max(s["eta_s"] for s in st)
    return f"chunks {done}/{mine} | {rate:.1f} examples/s | judge agrees {sum(s['judge_agree'] for s in st)}/{sum(s['items'] for s in st)} | ETA {eta / 60:.0f} min"

summary = None
for R in range(MAX_ROUNDS):
    if R == 0:
        needs = {e: int(round(TARGET_PER_EMOTION * OVERGENERATE)) for e in ("neutral", "happy", "sad", "angry", "surprise", "disgust")}
        uneeds = {e: int(round(UNSEEN_PER_EMOTION * OVERGENERATE)) for e in needs}
    else:
        d = json.loads((WORK / "deficits.json").read_text())
        if d["complete"]:
            break
        needs, uneeds = d["needs"], d["unseen_needs"]
        info(f"round {R}: top-up for {needs} (+ unseen {uneeds}); usable rate so far {d['usable_rate']}")
    psh(f'"$PY" -m qwen_avatar.emo_pred_data plan --out {q(str(WORK))} --round {R} --needs {q(json.dumps(needs))} '
        f'--unseen_needs {q(json.dumps(uneeds))} --chunk {CHUNK}')
    for k, g in enumerate(GPU_LIST):
        job_start(GEN_NAMES(R)[k],
                  f'"{GPY}" -u -m qwen_avatar.emo_pred_data work --out {q(str(WORK))} --round {R} --shard {k} '
                  f'--num_shards {len(GPU_LIST)} --model {q(str(MODEL_DIR))} --backend {GEN_BACKEND} '
                  f'--gpu_mem {GPU_MEM_EFF} --max_model_len {MAX_MODEL_LEN} --temperature {TEMPERATURE} '
                  f'--top_p {TOP_P} --seed {SEED}', extra={"CUDA_VISIBLE_DEVICES": str(g)})
    t0, last = time.time(), 0.0
    try:
        while any(job_running(n) for n in GEN_NAMES(R)):
            if time.time() - last >= 60:
                last = time.time()
                print(f"[{time.strftime('%H:%M:%S')}] round {R} running {(time.time() - t0) / 60:.0f} min | {progress(R)}", flush=True)
            time.sleep(5)
    except KeyboardInterrupt:
        fail("Stopped waiting. The generation keeps running in the background: re-run this cell to continue.")
    bad = [n for n in GEN_NAMES(R) if job_exit_code(n) != 0]
    if bad:
        for n in bad:
            print(f"--- {n}.log ---\n" + log_tail(LOGS / f"{n}.log", 30))
        fail(f"{bad} failed (logs above). Re-run this cell to resume (finished chunks are kept).")
    plan_n = sum(1 for _ in open(WORK / "plan" / f"r{R}.jsonl"))
    n_chunks = len(list((WORK / "gen" / f"r{R}").glob("chunk_*.jsonl")))
    chunk = json.loads((WORK / "plan" / f"r{R}.meta.json").read_text())["chunk"]
    if n_chunks < -(-plan_n // chunk):
        fail(f"round {R}: only {n_chunks} of {-(-plan_n // chunk)} chunks written; re-run this cell to resume.")
    summary = build_dataset()
    info(f"round {R} done in {(time.time() - t0) / 60:.0f} min -> " + json.dumps(summary["counts"]))
if summary is None:
    summary = build_dataset()
if summary["complete"]:
    ok("Dataset complete: every class reached its target.")
else:
    warn(f"After {MAX_ROUNDS} round(s) some classes are short: {summary['needs']} (+ unseen {summary['unseen_needs']}). "
         "The dataset is usable; raise MAX_ROUNDS and re-run this cell to top it up.")
'''),
("code", r'''
header("Section 7b · Monitor generation (re-run any time) — STOP_GENERATION = True stops the jobs")
STOP_GENERATION = False
for p in sorted(LOGS.glob("gen_r*_s*.pid")):
    n = p.stem
    print(f"{n}: {'RUNNING' if job_running(n) else f'not running (exit code {job_exit_code(n)})'} | "
          + (log_tail(LOGS / f'{n}.log', 1) or "-"))
    if STOP_GENERATION:
        job_stop(n)
for p in sorted((WORK / "progress").glob("*.json")) if (WORK / "progress").exists() else []:
    print(p.stem, p.read_text())
'''),
("markdown", r'''
## 8 · Validate the dataset + distribution report
Checks (stops on a real problem): no validation errors, every split present, no example in two splits, held-out
domains only in `test_unseen`, no reply text shared between train and test, the class balance; then the per-class
funnel, the blind-judge agreement matrix, the most frequent openers and the words most specific to each class
(lexical shortcuts to watch), and a few examples per class.
'''),
("code", r'''
header("Section 8 · Validate + report")
from collections import Counter
from IPython.display import Markdown, display
DS = WORK / "dataset"
rep = json.loads((WORK / "reports" / "report.json").read_text())
LAB = ["neutral", "happy", "sad", "angry", "surprise", "disgust"]
rows = {s: [json.loads(l) for l in open(DS / f"{s}.jsonl", encoding="utf-8") if l.strip()]
        for s in ("train", "val", "test", "test_unseen")}
problems = []
if rep["n_validation_errors"]:
    problems.append(f"{rep['n_validation_errors']} validation errors, e.g. {rep['validation_errors'][:3]}")
for s, r in rows.items():
    if not r:
        problems.append(f"split {s} is empty")
ids = Counter(x["id"] for r in rows.values() for x in r)
if any(v > 1 for v in ids.values()):
    problems.append("an example id appears in two splits")
unseen_domains = {x["domain"] for x in rows["test_unseen"]}
if any(x["domain"] in unseen_domains for s in ("train", "val", "test") for x in rows[s]):
    problems.append("a held-out domain leaked into train/val/test")
norm = lambda t: re.sub(r"[^a-z0-9 ]", "", t.lower())
train_text = {norm(x["response"]) for x in rows["train"]}
leak = sum(norm(x["response"]) in train_text for s in ("val", "test", "test_unseen") for x in rows[s])
if leak:
    problems.append(f"{leak} val/test replies also occur in train")
keys = {"id", "emotion", "label", "split", "user", "prev", "history", "response", "clauses", "judge_probs", "mode",
        "domain", "situation", "source", "gen_model"}
if any(set(x) != keys for r in rows.values() for x in r):
    problems.append("rows with unexpected fields")
if problems:
    fail("Dataset check failed: " + " | ".join(problems))
ok(f"format, splits, leakage and domain hold-out checks passed ({sum(len(r) for r in rows.values())} examples)")
cnt = {e: sum(x["emotion"] == e for s in ("train", "val", "test") for x in rows[s]) for e in LAB}
bal = min(cnt.values()) / max(1, max(cnt.values()))
(ok if bal >= 0.9 else warn)(f"in-domain balance min/max = {bal:.2f}: {cnt}")
display(Markdown((WORK / "reports" / "report.md").read_text()))
show_image(WORK / "reports" / "distribution.png")
for e, ws in rep["lexical_shortcuts"].items():
    hot = [w for w in ws if w["share_of_class"] >= 0.5]
    if hot:
        warn(f"{e}: '{hot[0]['word']}' is in {hot[0]['share_of_class']:.0%} of its replies (a possible shortcut; "
             "the confusable examples and the challenge set in notebook 08 test whether the model relies on it)")
import random as _r
for e in LAB:
    print(f"\n── {e.upper()} ──")
    for x in _r.Random(0).sample([x for x in rows["train"] if x["emotion"] == e], k=min(3, cnt[e])):
        print(f"  [{x['mode']}, {x['domain']}]  U: {x['user']}\n      A: {x['response']}  (judge p={x['judge_probs'][x['label']]:.2f})")
'''),
("markdown", "## 9 · Export (and optional upload)"),
("code", r'''
header("Section 9 · Export")
meta = json.loads((WORK / "dataset" / "meta.json").read_text())
info(f"dataset: {WORK / 'dataset'}  splits {meta['splits']}")
if UPLOAD_REPO:
    if not os.environ.get("HF_TOKEN"):
        warn("UPLOAD_REPO is set but there is no HF_TOKEN pod environment variable: not uploaded.")
    else:
        up = (f'"$PY" -c "import os,sys; from huggingface_hub import HfApi; a=HfApi(token=os.environ[\'HF_TOKEN\']); '
              f'a.create_repo(sys.argv[1], repo_type=\'dataset\', exist_ok=True, private=True); '
              f'[a.upload_folder(folder_path=f, path_in_repo=os.path.basename(f), repo_id=sys.argv[1], repo_type=\'dataset\') '
              f'for f in sys.argv[2:]]" {shlex.quote(UPLOAD_REPO)} {shlex.quote(str(WORK / "dataset"))} '
              f'{shlex.quote(str(WORK / "reports"))}')
        psh(up, keep_token=True, quiet=True)
        ok(f"Uploaded to https://huggingface.co/datasets/{UPLOAD_REPO} (private)")
if SMOKE_TEST:
    ok("SMOKE TEST PASSED: generation env, model, multi-GPU generation, filtering, build and validation work on this pod.")
print(f"""
Next: notebooks/08_train_emotion_predictor.ipynb, Section 0:
    DATASET_DIR = "{WORK / 'dataset'}"
""")
'''),
]


# ====================================================================== notebook 08

NB08 = [
("markdown", r'''
# 08 · Emotion predictor — training

Trains the text classifier that picks the avatar's emotion from what Aiden is about to say (data: notebook 07).

**Architecture (fits the real-time pipeline).**
* `RobertaForSequenceClassification`, 6 layers / 82 M parameters, initialised from
  `j-hartmann/emotion-english-distilroberta-base` (an English emotion classifier: anger, disgust, fear, joy, neutral,
  sadness, surprise — its rows for our 6 classes initialise the new head; *fear* is dropped).
  Input: `A = Aiden's reply so far`, `B = "User: … | Aiden before: …"` (`emotion_text.model_inputs`, identical in
  training and in the avatar service).
* ~2-4 ms per clause on the avatar's GPU (fp16, own CUDA stream), 15-40 ms on CPU — it runs while Qwen-TTS synthesises
  the clause, so the audio / lip-sync path is untouched.
* Trained on clause prefixes (the first clause is what the avatar knows when it starts speaking), ASR-style user text,
  context dropout; loss = cross-entropy with label smoothing + the blind judge's soft labels; class weights.
* After training: temperature calibration on val, and decision thresholds chosen so that **non-neutral faces are right
  ≥ 85 % of the time** (a wrong emotional face is worse than a neutral one). The service adds per-reply hysteresis.
* Licence note: the j-hartmann model card states no licence. For a product, check it or set
  `BASE_MODEL = "distilroberta-base"` (Apache-2.0; slightly lower accuracy with little data).

**Outputs:** `emotion_predictor.pt` (≈ 165 MB, self-contained: weights, tokenizer, calibration, thresholds),
metrics / confusion matrices / error lists. Next: notebook 04 with `USE_EMOTION_PREDICTOR = True`.

**Smoke test first:** `SMOKE_TEST = True` (~5-10 min, 60 steps, `WORK_DIR_smoke`, no upload); then `False` and run all.
'''),
("markdown", "## 0 · Configuration"),
("code", r'''
# ============================ USER CONFIGURATION ============================
SMOKE_TEST = False            # True: whole notebook on a few hundred examples / 60 steps (pipeline check)
''' + PROJECT_CFG + r'''
# ---- data (notebook 07)
DATASET_DIR  = None           # None = auto: /workspace/qwen_emotion_predictor/dataset (or its _smoke twin)
DATASET_REPO = ""             # optional: the HF dataset repo notebook 07 uploaded (used when DATASET_DIR is missing)

# ---- outputs
WORK_DIR = "/workspace/qwen_emotion_predictor_train"
RUN_NAME = "predictor_v1"

# ---- model
BASE_MODEL    = "j-hartmann/emotion-english-distilroberta-base"   # or "distilroberta-base" / "roberta-base"
BASE_REVISION = ""
MAX_LEN       = 160           # tokens (reply + context); replies are 1-3 short sentences

# ---- training
EPOCHS        = 5
BATCH         = 64            # per GPU
LR            = 3e-5
HEAD_LR_MULT  = 5.0
WEIGHT_DECAY  = 0.01
WARMUP_RATIO  = 0.06
LABEL_SMOOTHING = 0.05
SOFT_W        = 0.3           # weight of the judge's soft labels
PREFIX_P      = 0.5           # share of samples cut at a clause boundary (first-clause decisions)
USER_DROP, PREV_DROP, ASR_P = 0.05, 0.4, 0.3
EVAL_EVERY    = 500           # steps
TARGET_PRECISION = 0.85       # precision of non-neutral decisions the thresholds aim for
NUM_GPUS      = 1             # 1..4 or "auto" (torchrun DDP; this model trains in minutes on one GPU)
TRAIN_GPU     = "auto"
GPU_IDS       = None
MIN_FREE_GB   = 4
RESTART       = False         # True: delete the run folder and start over (default: resume)

# ---- optional upload of the exported pack (needs an HF_TOKEN pod environment variable)
UPLOAD_REPO   = ""            # e.g. "your-name/qwen-emotion-predictor-v1"; "" = no upload
# ============================================================================
SMOKE_ARGS = ""
if SMOKE_TEST:
    WORK_DIR = WORK_DIR.rstrip("/") + "_smoke"
    SMOKE_ARGS = "--max_steps 60 --limit_train 600 --limit_eval 120"
    EVAL_EVERY = 30
    UPLOAD_REPO = ""
    print(f"SMOKE TEST: 60 steps on <= 600 examples, outputs in {WORK_DIR} (no upload).")
print("Configuration loaded. Next: run the helper cell.")
'''),
("code", COMMON_HELPERS),
("code", MULTI_GPU_CELL.replace(
    "chosen = sorted(chosen[:max(1, min(4, n_want))], key=lambda g: g[\"index\"])",
    "if str(TRAIN_GPU).lower() != \"auto\" and n_want == 1 and not GPU_IDS:\n"
    "    chosen = [g for g in G if g[\"index\"] == int(TRAIN_GPU)]\n"
    "chosen = sorted(chosen[:max(1, min(4, n_want))], key=lambda g: g[\"index\"])").replace(
    "GPU_SETUP_EXTRA", 'os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, GPU_LIST))').replace(
    "DISK_NEED_GB", "5")),
("code", PROJECT_CELL.replace("NEED_FILES", repr([
    "scripts/env.sh", "scripts/setup_env.sh", "scripts/train_emotion_predictor.sh",
    "src/niloys/qwen_avatar/emotion_text.py", "src/niloys/qwen_avatar/emotion_predictor.py",
    "src/niloys/qwen_avatar/train_emotion_predictor.py", "src/niloys/qwen_avatar/emotion_challenge.jsonl",
    "src/niloys/qwen_avatar/emotion_auto.py", "src/niloys/qwen_avatar/dist_check.py",
    "src/niloys/qwen_avatar/test_emotion_text.py", "integration/qwen_duplex/live_session.py"])).replace(
    "emotion files present", "predictor files present")),
("code", ENV_CELL),
("code", r'''
header("Section 4 · Dataset (notebook 07)")
if DATASET_DIR is None:
    _cands = ["/workspace/qwen_emotion_predictor/dataset", "/workspace/qwen_emotion_predictor_smoke/dataset"]
    for _c in (_cands[::-1] if SMOKE_TEST else _cands):          # the smoke test prefers the smoke dataset
        if (Path(_c) / "train.jsonl").exists():
            DATASET_DIR = _c
            break
DATA = Path(DATASET_DIR or WORK / "dataset")
if not (DATA / "train.jsonl").exists() and DATASET_REPO:
    DATA = WORK / "dataset_download"
    psh(f'"$PY" -c "import os,sys; from huggingface_hub import snapshot_download; '
        f'print(snapshot_download(sys.argv[1], repo_type=\'dataset\', local_dir=sys.argv[2], '
        f'token=os.environ.get(\'HF_TOKEN\') or None))" {shlex.quote(DATASET_REPO)} {shlex.quote(str(DATA))}',
        keep_token=True, quiet=True)
    DATA = DATA / "dataset"
if not (DATA / "train.jsonl").exists():
    fail(f"No dataset at {DATA}: run notebook 07 first, or set DATASET_DIR / DATASET_REPO.")
if "_smoke" in str(DATA) and not SMOKE_TEST:
    warn("This is the SMOKE dataset of notebook 07 (tiny): fine for a pipeline check, not for a real predictor.")
meta = json.loads((DATA / "meta.json").read_text()) if (DATA / "meta.json").exists() else {}
LAB = ["neutral", "happy", "sad", "angry", "surprise", "disgust"]
if meta.get("labels", LAB) != LAB:
    fail(f"dataset labels {meta.get('labels')} != {LAB}")
counts = {}
for s in ("train", "val", "test", "test_unseen"):
    p = DATA / f"{s}.jsonl"
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []
    counts[s] = {e: sum(r["emotion"] == e for r in rows) for e in LAB}
    info(f"{s:12s} {sum(counts[s].values()):6d}  " + " ".join(f"{e[:4]} {counts[s][e]}" for e in LAB))
if not sum(counts["val"].values()):
    fail("The dataset has no validation split.")
ok(f"dataset {DATA}" + ("" if meta.get("complete", True) else " (notebook 07 reported it as not complete)"))
'''),
("code", r'''
header("Section 5 · Base model")
BASE_DIR = PROJECT / "models" / BASE_MODEL.replace("/", "__")
if not (BASE_DIR / "config.json").exists() or not ((BASE_DIR / "pytorch_model.bin").exists()
                                                   or (BASE_DIR / "model.safetensors").exists()):
    psh(f'"$PY" -c "import os,sys; from huggingface_hub import snapshot_download; '
        f'print(snapshot_download(sys.argv[1], revision=sys.argv[3] or None, local_dir=sys.argv[2], '
        f'allow_patterns=[\'config.json\', \'vocab.json\', \'merges.txt\', \'pytorch_model.bin\', \'model.safetensors\', '
        f'\'tokenizer_config.json\', \'special_tokens_map.json\'], token=os.environ.get(\'HF_TOKEN\') or None))" '
        f'{shlex.quote(BASE_MODEL)} {shlex.quote(str(BASE_DIR))} "{BASE_REVISION}"', keep_token=True, quiet=True)
bcfg = json.loads((BASE_DIR / "config.json").read_text())
if bcfg.get("model_type") != "roberta" or not (BASE_DIR / "vocab.json").exists() or not (BASE_DIR / "merges.txt").exists():
    fail(f"{BASE_MODEL} is not a RoBERTa-family model with vocab.json + merges.txt (model_type {bcfg.get('model_type')}).")
ok(f"{BASE_MODEL}: {bcfg.get('num_hidden_layers')} layers, hidden {bcfg.get('hidden_size')}, "
   f"labels {list((bcfg.get('id2label') or {}).values()) or 'none (fresh head)'}")
'''),
("markdown", r'''
## 6 · Smoke tests
Unit tests (clause segmentation = `live_session.py`, labels = the emotion adapter's, decision logic, the service's
automatic-emotion controller, the data pipeline), then a **40-step training on one GPU** through the full path:
training → evaluation → calibration → export → the runtime loader reproduces the trainer's probabilities (parity) →
latency. Takes 1-3 min; catches environment / data problems before the real run.
'''),
("code", r'''
header("Section 6 · Smoke tests")
psh('"$PY" -m unittest qwen_avatar.test_emotion_text qwen_avatar.test_emo_pred_pipeline', quiet=True, tail=40)
ok("unit tests passed")
SMOKE_RUN = WORK / "smoke_check"
shutil.rmtree(SMOKE_RUN, ignore_errors=True)
rc, out = psh(f'NGPU=1 CUDA_VISIBLE_DEVICES={GPU_LIST[0]} EMO_PRED_DATA={shlex.quote(str(DATA))} '
              f'EMO_PRED_BASE={shlex.quote(str(BASE_DIR))} EMO_PRED_OUT={shlex.quote(str(SMOKE_RUN))} '
              f'bash scripts/train_emotion_predictor.sh --max_steps 40 --limit_train 512 --limit_eval 96 '
              f'--eval_every 20 --ckpt_every 20 --batch 16 --resume never --max_len {MAX_LEN}', check=False, quiet=True)
if rc != 0 or not (SMOKE_RUN / "export" / "emotion_predictor.pt").exists():
    print(out[-6000:])
    fail("The smoke training failed (output above).")
sm = json.loads((SMOKE_RUN / "metrics.json").read_text())
if not sm["parity"]["ok"]:
    fail(f"runtime parity failed: {sm['parity']}")
ok(f"smoke training + export + parity OK: parity {sm['parity']} | latency {sm['latency']}")
'''),
("markdown", "## 7 · Train (background, resumable)"),
("code", r'''
header("Section 7 · Start the training")
RUN = WORK / "runs" / RUN_NAME
if RESTART and RUN.exists() and not job_running("train_predictor"):
    shutil.rmtree(RUN)
    info(f"RESTART: removed {RUN}")
RUN.mkdir(parents=True, exist_ok=True)
args = (f"--epochs {EPOCHS} --batch {BATCH} --lr {LR} --head_lr_mult {HEAD_LR_MULT} --weight_decay {WEIGHT_DECAY} "
        f"--warmup_ratio {WARMUP_RATIO} --max_len {MAX_LEN} --label_smoothing {LABEL_SMOOTHING} --soft_w {SOFT_W} "
        f"--prefix_p {PREFIX_P} --user_drop {USER_DROP} --prev_drop {PREV_DROP} --asr_p {ASR_P} "
        f"--eval_every {EVAL_EVERY} --ckpt_every {EVAL_EVERY} --target_precision {TARGET_PRECISION} "
        f"--base_name {shlex.quote(BASE_MODEL)} {SMOKE_ARGS}")
env = {"EMO_PRED_DATA": str(DATA), "EMO_PRED_BASE": str(BASE_DIR), "EMO_PRED_OUT": str(RUN),
       "NGPU": str(len(GPU_LIST)), "CUDA_VISIBLE_DEVICES": ",".join(map(str, GPU_LIST))}
if (RUN / "export" / "emotion_predictor.pt").exists() and (RUN / "metrics.json").exists() and not job_running("train_predictor"):
    ok(f"Training already finished: {last_match(RUN / 'train.log', r'done in')}. (RESTART = True or a new RUN_NAME to train again.)")
else:
    job_start("train_predictor", f"bash scripts/train_emotion_predictor.sh {args}", extra=env)
'''),
("code", r'''
header("Section 7b · Monitor (re-run any time)")
RUN = WORK / "runs" / RUN_NAME
print("status:", "RUNNING" if job_running("train_predictor") else f"not running (exit code {job_exit_code('train_predictor')})")
print(log_tail(RUN / "train.log", 12))
ev = last_match(RUN / "train.log", r"eval .*step")
if ev:
    print("\nlast evaluation: " + ev)
'''),
("code", r'''
header("Section 7c · Wait for the training to finish (interrupt = keep it running)")
RUN = WORK / "runs" / RUN_NAME
rc = job_wait("train_predictor", progress=lambda: (last_match(RUN / "train.log", r"step \d+/\d+") or "")[-170:])
if rc is not None:
    print(log_tail(RUN / "train.log", 16))
    if rc == 3:
        fail("Training finished but the runtime loader does not reproduce the trainer's probabilities (parity). "
             "See the log above; the pack is in export/ but should not be streamed.")
    if rc != 0 or not (RUN / "export" / "emotion_predictor.pt").exists():
        print(log_tail(LOGS / "train_predictor.log", 40))
        fail(f"Training ended with exit code {rc} (log above). Re-run Section 7 to resume.")
    ok(f"Training finished: {RUN / 'export' / 'emotion_predictor.pt'}")
'''),
("markdown", r'''
## 8 · Evaluation
Accuracy, macro precision / recall / F1, per-class scores and confusion matrices on **validation**, **test**,
**test_unseen** (held-out topic domains) and the hand-written **challenge** set, each for the full reply, the **first
clause only** (what the avatar decides on when it starts speaking) and every clause prefix. "decision" = after the
confidence threshold (low-confidence → neutral), i.e. what the avatar actually shows.
'''),
("code", r'''
header("Section 8 · Evaluation report")
RUN = WORK / "runs" / RUN_NAME
M = json.loads((RUN / "metrics.json").read_text())
met = M["metrics"]
f3 = lambda x: "  -  " if x is None else f"{x:.3f}"
print(f"{'set':22s} {'n':>6s} {'acc':>6s} {'mac-P':>6s} {'mac-R':>6s} {'mac-F1':>6s} {'ECE':>6s} | {'dec-acc':>7s} {'dec-F1':>6s}")
for k, v in met.items():
    d = v.get("decision") or {}
    print(f"{k:22s} {v['n']:6d} {f3(v['accuracy']):>6s} {f3(v['macro_precision']):>6s} {f3(v['macro_recall']):>6s} "
          f"{f3(v['macro_f1']):>6s} {f3(v.get('ece')):>6s} | {f3(d.get('accuracy')):>7s} {f3(d.get('macro_f1')):>6s}")
for name in ("test/full", "test/first", "test_unseen/full", "challenge/full"):
    if name in met:
        print(f"\nper class — {name}\n  {'class':9s} {'P':>6s} {'R':>6s} {'F1':>6s} {'n':>6s}")
        for c, v in met[name]["per_class"].items():
            print(f"  {c:9s} {v['precision']:6.3f} {v['recall']:6.3f} {v['f1']:6.3f} {v['support']:6d}")
info(f"best step {M['best_step']} (val score {M['best_val_score']:.4f}) | calibration T={M['calibration']['temperature']} | "
     f"decision {M['decision']}")
info(f"latency {M['latency']}")
for p in sorted((RUN / "eval").glob("confusion_*_full.png")) + sorted((RUN / "eval").glob("confusion_*_first.png")):
    print(p.name)
    show_image(p, width=430)
gates = {"test/full": 0.85, "test/first": 0.70, "test_unseen/full": 0.80, "challenge/full": 0.70}
for k, g in gates.items():
    if k in met:
        (ok if met[k]["macro_f1"] >= g else warn)(f"{k}: macro-F1 {met[k]['macro_f1']:.3f} (target >= {g})")
for name in ("challenge_full", "test_unseen_full"):
    p = RUN / "eval" / f"errors_{name}.jsonl"
    if p.exists():
        errs = [json.loads(l) for l in open(p) if l.strip()]
        print(f"\n{len(errs)} errors on {name}; first 8:")
        for e in errs[:8]:
            print(f"  true {e['true']:8s} pred {e['pred']:8s} p={e['p']:.2f} | U: {e['user'][:70]} | A: {e['response'][:110]}")
'''),
("code", r'''
header("Section 9 · Runtime check (the loader the avatar service uses)")
RUN = WORK / "runs" / RUN_NAME
PACK = RUN / "export" / "emotion_predictor.pt"
q = shlex.quote
psh(f'CUDA_VISIBLE_DEVICES={GPU_LIST[0]} "$PY" -m qwen_avatar.emotion_predictor --pack {q(str(PACK))} --device cuda '
    f'--check {q(str(RUN / "export" / "check_samples.json"))} --bench 200 '
    f'--user "My dog died this morning." --text "Oh no, I am so sorry." '
    f'--text "Oh no, I am so sorry. He was lucky to have someone who loved him that much."')
psh(f'"$PY" -m qwen_avatar.emotion_predictor --pack {q(str(PACK))} --device cpu --bench 30 '
    f'--user "I got the job!" --text "That is fantastic news, congratulations!" '
    f'--text "Sorry, could you repeat that? I said the meeting moved to three."')
ok("runtime loader: parity with the trainer OK, GPU and CPU latency above")
'''),
("markdown", "## 10 · Export (and optional upload)"),
("code", r'''
header("Section 10 · Export")
RUN = WORK / "runs" / RUN_NAME
PACK = RUN / "export" / "emotion_predictor.pt"
EXPORT = WORK / "export"
EXPORT.mkdir(parents=True, exist_ok=True)
dst = EXPORT / f"emotion_predictor_{RUN_NAME}.pt"
shutil.copyfile(PACK, dst)
M = json.loads((RUN / "metrics.json").read_text())
meta = {"file": dst.name, "sha256": sha256(dst), "base_model": BASE_MODEL, "dataset": str(DATA),
        "decision": M["decision"], "calibration": M["calibration"], "parity": M["parity"], "latency": M["latency"],
        "macro_f1": {k: round(v["macro_f1"], 4) for k, v in M["metrics"].items()}}
(EXPORT / f"emotion_predictor_{RUN_NAME}.json").write_text(json.dumps(meta, indent=1, default=str))
ok(f"{dst}  ({dst.stat().st_size / 1e6:.0f} MB, sha256 {meta['sha256'][:16]}…)")
if UPLOAD_REPO:
    if not os.environ.get("HF_TOKEN"):
        warn("UPLOAD_REPO is set but there is no HF_TOKEN pod environment variable: not uploaded.")
    else:
        up = (f'"$PY" -c "import os,sys; from huggingface_hub import HfApi; a=HfApi(token=os.environ[\'HF_TOKEN\']); '
              f'a.create_repo(sys.argv[1], exist_ok=True, private=True); '
              f'[a.upload_file(path_or_fileobj=f, path_in_repo=os.path.basename(f), repo_id=sys.argv[1]) for f in sys.argv[2:]]" '
              f'{shlex.quote(UPLOAD_REPO)} {shlex.quote(str(dst))} {shlex.quote(str(EXPORT / f"emotion_predictor_{RUN_NAME}.json"))}')
        psh(up, keep_token=True, quiet=True)
        ok(f"Uploaded to https://huggingface.co/{UPLOAD_REPO} (private) as {dst.name}")
if SMOKE_TEST:
    ok("SMOKE TEST PASSED: dataset, base model, training (resumable), evaluation, export, parity and latency work on this pod.")
print(f"""
Stream it: notebooks/04_stream_fast.ipynb, Section 1 (needs the emotion adapter, USE_EMOTION = True):
    USE_EMOTION_PREDICTOR  = True
    EMOTION_PREDICTOR_PATH = "{dst}"
""")
'''),
]


def main():
    out = ROOT / "notebooks"
    for name, cells, prefix in (("07_emotion_predictor_dataset.ipynb", NB07, "s7"),
                                ("08_train_emotion_predictor.ipynb", NB08, "s8")):
        p = out / name
        p.write_text(json.dumps(nb(cells, prefix), indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                     newline="\n")
        print(f"wrote {p} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
