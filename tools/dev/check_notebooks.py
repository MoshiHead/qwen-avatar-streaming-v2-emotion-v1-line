"""Static verification of notebooks 05a / 05b / 05c (no GPU needed):

  1. every code cell parses; run top to bottom the notebook has no undefined names (pyflakes),
  2. every module / script a cell calls exists in the repo and is listed in that notebook's NEED_FILES,
  3. every command-line flag a cell passes to a script exists in that script's argparse,
  4. cross-notebook consistency (shared configuration, the paths one notebook writes = the paths the next reads),
  5. requirement checks (EARLY_STOP 0, STEPS 12000, RETARGET mean, gates enforced, videos, no stale 06 pointers).

    python tools/dev/check_notebooks.py
"""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAMES = ("05a_emotion_data_and_renderer", "05b_train_emotion_lora", "05c_final_emotion_renderer")
NB = {k: json.loads((ROOT / "notebooks" / f"{k}.ipynb").read_text(encoding="utf-8")) for k in NAMES}
errors = []


def err(m):
    errors.append(m)
    print("FAIL " + m)


def good(m):
    print("PASS " + m)


def verdict(name, cond):
    (good if cond else err)(name)


def code_cells(n):
    return ["".join(c["source"]) for c in NB[n]["cells"] if c["cell_type"] == "code"]


def flags_of(path):
    src = (ROOT / path).read_text(encoding="utf-8", errors="replace")
    return set(re.findall(r'add_argument\(\s*"(--[a-z_0-9]+)"', src))


# ---- 1. parse + undefined names (cells share one namespace, in order)
for n in NAMES:
    src = "\n\n".join(code_cells(n))
    try:
        ast.parse(src)
    except SyntaxError as e:
        err(f"{n}: syntax error line {e.lineno}: {e.msg}")
        continue
    tmp = ROOT / "tools" / "dev" / f"_nbcheck_{n}.py"
    tmp.write_text(src, encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "pyflakes", str(tmp)], capture_output=True, text=True)
    tmp.unlink()
    bad = [l for l in r.stdout.splitlines() if "undefined name" in l]
    for l in bad:
        err(f"{n}: {l.split(':', 3)[-1].strip()} (line {l.split(':')[1]})")
    if not bad:
        good(f"{n}: {len(code_cells(n))} code cells parse, no undefined names")

# ---- 2. referenced modules / scripts exist and are in NEED_FILES
for n in NAMES:
    text = "\n".join(code_cells(n))
    need_cell = next((c for c in code_cells(n) if "need = [" in c), "")        # NEED_FILES is written with repr()
    listed = set(re.findall(r"['\"]((?:scripts|src|tools)/[A-Za-z0-9_./]+)['\"]", need_cell))
    if not listed:
        err(f"{n}: no NEED_FILES list found in the project cell")
    for m in sorted(set(re.findall(r"-m (qwen_avatar\.[a-z_0-9]+)", text))):
        f = f"src/niloys/{m.replace('.', '/')}.py"
        if not (ROOT / f).exists():
            err(f"{n}: python -m {m} -> {f} does not exist")
        elif f not in listed:
            err(f"{n}: {f} is called (python -m {m}) but is not in NEED_FILES")
    for f in sorted(set(re.findall(r"(src/imtalker/renderer/[a-z_0-9]+\.py)", text))):
        if not (ROOT / f).exists():
            err(f"{n}: {f} does not exist")
        elif f not in listed:
            err(f"{n}: {f} is used but is not in NEED_FILES")
    for f in sorted(listed):
        if not (ROOT / f).exists():
            err(f"{n}: NEED_FILES lists {f} which does not exist")
good("module / script references exist and are covered by NEED_FILES")

# ---- 3. flags passed to scripts exist in their argparse
for n in NAMES:
    for cell in code_cells(n):
        for m in re.finditer(r"-m (qwen_avatar\.[a-z_0-9]+)(.*?)(?:\n\n|\Z)", cell, re.S):
            body = m.group(2).split("psh(")[0].split("job_start(")[0]
            used = set(re.findall(r"(?<![\w-])(--[a-z_0-9]+)", body))
            miss = sorted(used - flags_of(f"src/niloys/{m.group(1).replace('.', '/')}.py"))
            if miss:
                err(f"{n}: {m.group(1)} is called with flags it does not define: {miss}")
        for m in re.finditer(r"src/imtalker/renderer/(train_renderer_avatar|prepare_renderer_data)\.py(.*?)(?:'\)|\"\))",
                             cell, re.S):
            used = set(re.findall(r"(?<![\w-])(--[a-z_0-9]+)", m.group(2)))
            miss = sorted(used - flags_of(f"src/imtalker/renderer/{m.group(1)}.py"))
            if miss:
                err(f"{n}: {m.group(1)}.py is called with flags it does not define: {miss}")
good("command-line flags used in the notebooks exist in the scripts' argparse")


# ---- 4. configuration consistency
def common_cfg(n):
    c = next(s for s in code_cells(n) if "USER CONFIGURATION" in s)
    return c.split("MOTION_CLAMP   = 16.0")[0].strip()


verdict("the shared configuration block is identical in 05a / 05b / 05c", len({common_cfg(n) for n in NAMES}) == 1)
sa, sb, sc = ("\n".join(code_cells(k)) for k in NAMES)
STAGE_MODULES = ("stage_test_videos", "stage_analysis", "stage_common", "stage_issues", "stage_kb", "stage_report")
STAGE_CFG = {"a": ("STAGE_A_TEST_VIDEOS", "STAGE_A_TEST_FORCE", "STAGE_A_EXTRA_TEST_WAVS", "STAGE_A_TEST_HELDOUT", "STAGE_A_TEST_SECONDS",
                   "STAGE_A_TEST_TILE", "STAGE_A_TEST_SHOW"),
             "b": ("LORA_TEST_VIDEOS", "LORA_TEST_FORCE", "LORA_EXTRA_TEST_WAVS", "LORA_TEST_HELDOUT", "LORA_TEST_SECONDS",
                   "LORA_TEST_TILE", "LORA_TEST_SHOW"),
             "c": ("FINAL_TEST_VIDEOS", "FINAL_TEST_FORCE", "FINAL_EXTRA_TEST_WAVS", "FINAL_TEST_HELDOUT", "FINAL_TEST_SECONDS",
                   "FINAL_TEST_TILE", "FINAL_TEST_SHOW")}


def stage_cell(nb_name, folder):
    """The stage-test cell of one notebook: the code cell that writes WORK / 'test_reports' / <folder> ('' when missing)."""
    return next((c for c in code_cells(nb_name) if f'TEST_OUT = WORK / "test_reports" / "{folder}"' in c), "")


def stage_test_checks():
    out = []
    for key, src, stage, folder, need_nb in (("a", sa, "05a", "05a_full_renderer", NAMES[0]), ("b", sb, "05b", "05b_emotion_lora", NAMES[1]),
                                              ("c", sc, "05c", "05c_final_renderer", NAMES[2])):
        cell = stage_cell(need_nb, folder)
        cfgs = STAGE_CFG[key]
        need = "\n".join(code_cells(need_nb))
        out += [
            (f"{stage} stage test: a cell runs qwen_avatar.stage_test_videos --stage {stage} and saves to WORK_DIR/test_reports/{folder}",
             f"-m qwen_avatar.stage_test_videos --stage {stage}" in cell),
            (f"{stage} stage test: every setting is in the configuration cell and used by the cell",
             all(re.search(rf"^{k}\s*=", src, re.M) and k in cell for k in cfgs[:3] + cfgs[4:5])),
            (f"{stage} stage test: waits for the training job, is skippable / redoable, uses the configured test audio + held-out clip",
             "job_running(" in cell and f"if not {cfgs[0]}" in cell and f"not {cfgs[1]}" in cell and "TEST" in cell and "_heldout_wav" in cell),
            (f"{stage} stage test: cannot block the pipeline (check=False, exception guard, no fail() inside the cell)",
             "check=False" in cell and "except Exception" in cell and "fail(" not in cell),
            (f"{stage} stage test: every stage-test module is in NEED_FILES",
             all(f"src/niloys/qwen_avatar/{m}.py" in need for m in STAGE_MODULES)),
            (f"{stage} stage test: the report path is announced (test_analysis.md) and the summary reads metrics.json",
             "test_analysis.md" in cell and "metrics.json" in cell),
        ]
    ia, ib, ic = (src.index(x) for src, x in ((sa, "Stage A5"), (sb, "Section 9b"), (sc, "Stage B2b")))
    out += [
        ("05a stage test: sits after the training wait and before the A3 / A4 cells, so a failing teacher gate still leaves the videos",
         ia < sa.index("Stage A3") < sa.index("Stage A4") and sa.count("STAGE A GATE FAILED") == 1),
        ("05b stage test: sits after the evaluation and before the export; a failed stability gate is deferred until the videos exist",
         sb.index("Section 9 · Evaluate") < ib < sb.index("Section 10 · Export") and "_GATE_FAIL" in sb and "Section 9c" in sb
         and sb.index("Section 9c") > ib),
        ("05b stage test: the stability gate still stops the notebook before the export",
         'globals().get("_GATE_FAIL")' in sb and sb.index("Section 9c") < sb.index("Section 10 · Export")),
        ("05c stage test: sits after the B2 wait / gate and before the video gate, speed check and export",
         sc.index("Stage B2 · Monitor") < ic < sc.index("Final validation") < sc.index("Export (and optional upload)")),
        ("05b / 05c stage tests use the SAME pack, renderer and adapter the notebook trained / evaluates with",
         "--pack {shlex.quote(str(PACK))} --renderer {shlex.quote(str(EARLY))}" in sb
         and "--prev {shlex.quote(str(EARLY))} --final {shlex.quote(str(FINAL))}" in sc),
        ("05a stage test: original renderer.ckpt vs the stage A fine-tune, same offsets as the notebook",
         '--orig "$W/renderer.ckpt"' in sa and "--ft {shlex.quote(str(FT_CKPT))}" in sa and "--offset {DEFAULT_OFFSET}" in sa),
    ]
    return out


checks = [
    ("05a writes data/, renderer_ft/, renderer_early/ and 05b reads them",
     all(x in sa for x in ('WORK / "data"', 'WORK / "renderer_early"')) and
     all(x in sb for x in ('WORK / "data"', 'WORK / "renderer_early" / "renderer_early.pt"', 'WORK / "renderer_ft"'))),
    ("05c reads the teacher, the B1 renderer and gate, and 05b's exported pack",
     all(x in sc for x in ('WORK / "renderer_ft"', 'WORK / "renderer_early"', "emotion_adapter_{RUN_NAME}.pt"))),
    ("05b exports the pack 05c reads (export/emotion_adapter_<RUN_NAME>.pt)", "emotion_adapter_{RUN_NAME}.pt" in sb),
    ("05b evaluates with the B1 renderer, never renderer_narrow.pt",
     "str(EARLY)" in sb and sb.count('--renderer "$W/renderer_narrow.pt"') == 0),
    ("05a: B1 requires the stage A gate", "--require_gate" in sa and "teacher_gate.json" in sa),
    ("05c: B2 requires the stage A and the B1 gates",
     "--require_gate" in sc and "teacher_gate.json" in sc and 'B1 / "gate.json"' in sc),
    ("05b refuses to start without both gates passed", "teacher_gate.json" in sb and "gate FAILED" in sb),
    ("05c exports renderer_emotion_final.pt", "renderer_emotion_final.pt" in sc and "shutil.copyfile(FINAL, dst)" in sc),
    ("05c runs the six-emotion comparison videos (teacher | original | final)",
     "qwen_avatar.renderer_videos" in sc and "teacher_original_final" in sc),
    ("05b: EARLY_STOP = 0 and STEPS = 12000",
     bool(re.search(r"^EARLY_STOP\s*=\s*0\b", sb, re.M) and re.search(r"^STEPS\s*=\s*12000\b", sb, re.M))),
    ("05b passes --early_stop {EARLY_STOP} to the trainer", "--early_stop {EARLY_STOP}" in sb),
    ("RETARGET = mean in 05a / 05b / 05c", all(re.search(r'^RETARGET\s*=\s*"mean"', s, re.M) for s in (sa, sb, sc))),
    ("no pointer to the removed notebook 06 / renderer_emotion.pt",
     not any("06_train" in s or "renderer_emotion.pt" in s.replace("renderer_emotion_final.pt", "") for s in (sa, sb, sc))),
    ("failed gates call fail() (05a stage A + B1, 05c B2 + videos)",
     sa.count("GATE FAILED") >= 2 and sc.count("GATE FAILED") >= 2),
    ("smoke tests do not stop on a failing gate but real runs do",
     "--no_gate_exit" in sa and "--no_gate_exit" in sc and "if SMOKE_TEST" in sa and "if SMOKE_TEST" in sc),
    ("the same video renderer path is exported and streamed (renderer_emotion_final.pt)",
     "EMOTION_RENDERER_PATH" in sc and "renderer_emotion_final.pt" in sc),
    # ---- automatic stage tests: test videos + quality analysis + test_analysis.md (05a / 05b / 05c)
    *stage_test_checks(),
]
for name, cond in checks:
    verdict(name, bool(cond))
print()
if errors:
    print(f"{len(errors)} PROBLEM(S)")
    sys.exit(1)
print("ALL NOTEBOOK CHECKS PASSED")
