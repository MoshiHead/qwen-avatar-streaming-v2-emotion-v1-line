"""CPU test of the stage-test CELLS of notebooks 05a / 05b / 05c: the generated .ipynb cells are EXECUTED with stubbed helpers.

    python tools/dev/test_stage_notebook_cells_cpu.py

REAL: the cell source read from the generated notebooks (so a stale .ipynb fails here), its control flow, and the command line it
builds - which is parsed with the REAL argparse of qwen_avatar.stage_test_videos (a wrong / missing flag fails here, not on the pod).
STUB: psh / job_running / show_* and the file system of a pod. NOT tested: the pod itself (GPU, real checkpoints) - see the README.
"""
import json
import shlex
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "niloys"))
import qwen_avatar.stage_test_videos as SV                                      # noqa: E402

n_ok = 0
NB = {"05a": "05a_emotion_data_and_renderer", "05b": "05b_train_emotion_lora", "05c": "05c_final_emotion_renderer"}
FOLDER = {"05a": "05a_full_renderer", "05b": "05b_emotion_lora", "05c": "05c_final_renderer"}
PREFIX = {"05a": "STAGE_A_", "05b": "LORA_", "05c": "FINAL_"}      # configuration names: <prefix>TEST_VIDEOS / _TEST_FORCE / ...
SUMMARY_FLAG = {"05a": "STAGE_A_TEST_VIDEOS", "05b": "LORA_TEST_VIDEOS", "05c": "FINAL_TEST_VIDEOS"}
FORCE_FLAG = {"05a": "STAGE_A_TEST_FORCE", "05b": "LORA_TEST_FORCE", "05c": "FINAL_TEST_FORCE"}


def check(name, cond, detail=""):
    global n_ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)
    n_ok += 1


def code_cells(stage):
    nb = json.loads((ROOT / "notebooks" / f"{NB[stage]}.ipynb").read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def stage_cell(stage):
    hits = [c for c in code_cells(stage) if f'TEST_OUT = WORK / "test_reports" / "{FOLDER[stage]}"' in c]
    assert len(hits) == 1, f"{stage}: {len(hits)} stage-test cells"
    return hits[0]


def test_config(stage):
    """The stage-test assignments of the notebook's own configuration cell (the part between the two markers)."""
    cfg = next(c for c in code_cells(stage) if "USER CONFIGURATION" in c)
    a = cfg.index("# ---- automatic test videos") if stage != "05a" else cfg.index("# ---- stage A5: automatic test videos")
    b = cfg.index("# ====", a) if "# ====" in cfg[a:] else cfg.index("# ---- stage B1", a)
    return cfg[a:b]


class Env:
    """The namespace a pod notebook has when the stage-test cell runs."""
    def __init__(self, stage, running=False, rc=0, write_report=True):
        self.stage, self.log, self.commands = stage, [], []
        self.tmp = Path(tempfile.mkdtemp(prefix=f"cell_{stage}_"))
        P, W = Path, self.tmp / "work"
        (W / "data").mkdir(parents=True)
        (W / "data" / "index.json").write_text(json.dumps({"clips": []}))
        ns = {"json": json, "shlex": shlex, "Path": P, "WORK": W, "DATA": W / "data", "PROJECT": self.tmp / "proj",
              "TEST": self.tmp / "test.wav", "ADAPTER": self.tmp / "final.pt", "DEFAULT_OFFSET": 1.0, "FT_CKPT": self.tmp / "ft.ckpt",
              "PACK": self.tmp / "pack.pt", "EARLY": self.tmp / "early.pt", "FINAL": self.tmp / "final_r.pt",
              "ok": lambda m: self.log.append(("ok", m)), "warn": lambda m: self.log.append(("warn", m)),
              "info": lambda m: self.log.append(("info", m)), "header": lambda m: self.log.append(("header", m)),
              "show_image": lambda *a, **k: None, "show_video": lambda *a, **k: None,
              "job_running": lambda name: running, "psh": self.psh}
        for p in (ns["FT_CKPT"], ns["PACK"], ns["EARLY"], ns["FINAL"], ns["ADAPTER"], ns["TEST"], self.tmp / "proj" / "weights" / "renderer.ckpt"):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x")
        exec(test_config(stage), ns)                                # the notebook's REAL configuration lines
        self.ns, self.rc, self.write_report = ns, rc, write_report
        self.out = W / "test_reports" / FOLDER[stage]

    def psh(self, cmd, **kw):
        self.commands.append(cmd)
        if self.write_report:
            for d in ("metrics", "grids", "videos"):
                (self.out / d).mkdir(parents=True, exist_ok=True)
            (self.out / "metrics" / "metrics.json").write_text(json.dumps(
                {"status": "COMPLETED", "status_note": "", "video_paths": {"a|b": "videos/x.mp4"},
                 "issues": [{"id": "X-001", "severity": "high", "title": "T", "emotion": "happy", "detail": "d"}]}))
        return self.rc, ""

    def run(self):
        exec(stage_cell(self.stage), self.ns)
        return self


def parse_command(cmd, tmp):
    """The shell command of the cell -> the real argparse of stage_test_videos ($W expanded like scripts/env.sh does)."""
    toks = shlex.split(cmd.replace("$W", str(Path(tmp) / "weights")))
    i = toks.index("-m")
    assert toks[i + 1] == "qwen_avatar.stage_test_videos", toks[:6]
    return SV.parse_args(toks[i + 2:])


for stage in ("05a", "05b", "05c"):
    e = Env(stage).run()
    check(f"{stage}: the generated cell runs without raising and calls the stage test exactly once", len(e.commands) == 1)
    a = parse_command(e.commands[0], e.tmp)
    check(f"{stage}: the command line is accepted by the real argparse of stage_test_videos (stage {a.stage})", a.stage == stage)
    check(f"{stage}: it writes into WORK_DIR/test_reports/{FOLDER[stage]}", Path(a.out) == e.out)
    check(f"{stage}: it passes the configured test audio, 10 s and 384 px", a.wav[0] == str(e.ns["TEST"]) and a.seconds == 10 and a.tile == 384,
          str(a.wav))
    miss = [r for r, p in SV.required_inputs(a) if not p]
    check(f"{stage}: every checkpoint the stage needs is passed (nothing 'not given')", not miss, str(miss))
    check(f"{stage}: the summary lists the high issue and announces test_analysis.md",
          any("test_analysis.md" in m for k, m in e.log if k == "ok") and any("high" in m for k, m in e.log if k == "info"))
    if stage == "05a":
        check("05a: original = renderer.ckpt, fine-tuned = the stage A checkpoint, offset = DEFAULT_OFFSET, the notebook's emotion data",
              a.orig.endswith("renderer.ckpt") and a.ft == str(e.ns["FT_CKPT"]) and a.offset == 1.0 and a.emotion_data == str(e.ns["DATA"]))
    if stage == "05b":
        check("05b: the trained pack and the B1 renderer are the ones the notebook evaluates with",
              a.pack == str(e.ns["PACK"]) and a.renderer == str(e.ns["EARLY"]))
    if stage == "05c":
        check("05c: previous = B1, final = B2, pack = the (tuned) pack of the notebook",
              a.prev == str(e.ns["EARLY"]) and a.final == str(e.ns["FINAL"]) and a.pack == str(e.ns["PACK"]))

    # ---- behaviour: disabled / still training / already done / forced / retrained / failing command / exception
    e = Env(stage)
    e.ns[SUMMARY_FLAG[stage]] = False
    e.run()
    check(f"{stage}: disabled in the configuration -> nothing runs", not e.commands and any("skipped" in m for k, m in e.log))
    e = Env(stage, running=True).run()
    check(f"{stage}: training still running -> no test, only a warning (re-run later)", not e.commands and any(k == "warn" for k, m in e.log))
    e = Env(stage).run()
    e.log.clear()
    time.sleep(0.05)
    exec(stage_cell(stage), e.ns)
    check(f"{stage}: a report newer than the checkpoints exists -> not redone", len(e.commands) == 1 and any("already exists" in m for k, m in e.log))
    e.ns[FORCE_FLAG[stage]] = True
    exec(stage_cell(stage), e.ns)
    check(f"{stage}: FORCE = True redoes it", len(e.commands) == 2)
    ck = e.ns["FT_CKPT"] if stage == "05a" else (e.ns["FINAL"] if stage == "05c" else e.ns["PACK"])
    time.sleep(0.05)
    ck.write_bytes(b"retrained")
    e.ns[FORCE_FLAG[stage]] = False
    exec(stage_cell(stage), e.ns)
    check(f"{stage}: a checkpoint newer than the report (retrained) -> redone automatically", len(e.commands) == 3)
    e = Env(stage, rc=3, write_report=False).run()
    check(f"{stage}: the command fails (exit 3) and wrote no report -> warnings only, the cell does not raise",
          sum(1 for k, m in e.log if k == "warn") >= 2)
    e = Env(stage)

    def boom(cmd, **kw):
        raise RuntimeError("pod exploded")
    e.ns["psh"] = boom
    e.run()
    check(f"{stage}: an exception inside the cell is caught and only warned (never stops 'Run All')",
          any(k == "warn" and "pod exploded" in m for k, m in e.log))

print(f"\nALL {n_ok} STAGE-NOTEBOOK-CELL CHECKS PASSED")

