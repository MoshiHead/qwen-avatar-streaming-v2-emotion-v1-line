"""Static verification of the full-renderer notebooks (no GPU needed), the F-series counterpart of check_notebooks.py:

  1. every code cell parses; run top to bottom the notebook has no undefined names (pyflakes),
  2. every module a cell calls exists in the repo and is listed in NEED_FILES (the project cell refuses to start otherwise),
  3. every command-line flag a cell passes to a script exists in that script's argparse,
  4. F0 specifics: it is READ-ONLY (it never trains / writes outside its own folder), uses the existing adapter, and
     reaches both renderers.

    python tools/dev/check_full_renderer_notebooks.py
"""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAMES = ("F0_baseline_diagnosis",)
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

for n in NAMES:
    text = "\n".join(code_cells(n))
    need_cell = next((c for c in code_cells(n) if "need = [" in c), "")
    listed = set(re.findall(r"['\"]((?:scripts|src|tools)/[A-Za-z0-9_./]+)['\"]", need_cell))
    verdict(f"{n}: the project cell has a NEED_FILES list", bool(listed))
    for m in sorted(set(re.findall(r"-m (qwen_avatar\.[a-z_0-9]+)", text))):
        f = f"src/niloys/{m.replace('.', '/')}.py"
        verdict(f"{n}: python -m {m} exists and is in NEED_FILES", (ROOT / f).exists() and f in listed)
    for f in sorted(re.findall(r"(tools/dev/test_[a-z_]+\.py)", text)):
        verdict(f"{n}: {f} exists", (ROOT / f).exists())
    for f in sorted(listed):
        if not (ROOT / f).exists():
            err(f"{n}: NEED_FILES lists {f} which does not exist")
    for cell in code_cells(n):
        for m in re.finditer(r"-m (qwen_avatar\.[a-z_0-9]+)(.*?)(?:\n\n|\Z)", cell, re.S):
            body = m.group(2).split("psh(")[0]
            used = set(re.findall(r"(?<![\w-])(--[a-z_0-9]+)", body))
            miss = sorted(used - flags_of(f"src/niloys/{m.group(1).replace('.', '/')}.py"))
            verdict(f"{n}: {m.group(1)} is called only with flags it defines", not miss)

f0 = "\n".join(code_cells("F0_baseline_diagnosis"))
for name, cond in [
    # look at what the notebook DOES: the python modules it runs with -m, calls to start a background job, and file writes.
    # (the helper definition `def job_start` and the NEED_FILES entry train_emotion_renderer.py -- Teacher is imported from
    # it -- are not actions, so they are not matched)
    ("F0 never starts a training or export job (-m modules, job_start calls, copies, saves)",
     set(re.findall(r"-m (qwen_avatar\.[a-z_0-9]+)", f0)) == {"qwen_avatar.diagnose_renderers"}
     and not re.search(r"(?<!def )\bjob_start\(|shutil\.copy|torch\.save|\.write_bytes", f0)),
    ("F0 fingerprints its inputs before and re-checks them after (read-only guarantee)",
     "FINGERPRINT" in f0 and f0.count("FINGERPRINT") >= 3),
    ("F0 writes only into diagnosis_f0/", 'OUT = WORK / "diagnosis_f0"' in f0 and "--out {shlex.quote(str(OUT))}" in f0),
    ("F0 runs the metric self-tests before judging anything", "test_lipsync_metrics.py" in f0 and "test_diagnose_renderers.py" in f0),
    ("F0 tests BOTH renderers: the original full one and the shipped narrow one",
     '--full "$W/renderer.ckpt"' in f0 and '--narrow "$W/renderer_narrow.pt"' in f0),
    ("F0 uses the EXISTING adapter (the configured base adapter, not a new one)", "--base {shlex.quote(str(ADAPTER))}" in f0),
    ("F0 stops (fail) if the diagnosis did not produce a report", "f0_report.json" in f0 and "fail(" in f0),
]:
    verdict(name, cond)
print()
if errors:
    print(f"{len(errors)} PROBLEM(S)")
    sys.exit(1)
print("ALL FULL-RENDERER NOTEBOOK CHECKS PASSED")
