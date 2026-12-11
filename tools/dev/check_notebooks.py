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
]
for name, cond in checks:
    verdict(name, bool(cond))
print()
if errors:
    print(f"{len(errors)} PROBLEM(S)")
    sys.exit(1)
print("ALL NOTEBOOK CHECKS PASSED")
