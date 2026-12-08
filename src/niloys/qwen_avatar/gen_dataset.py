"""Offline teacher: the PRODUCTION PersonaPlex + motion student -> (audio, motion) dataset.

No server, no browser, never at runtime. This process starts exactly like scripts/run_teacher.sh's
server (same arguments, same environment, same try19 hooks: int4 trunk, parallel depformer,
GAN Mimi decoder, CUDA-graphed student, motion_gain), then, instead of serving, plays
user questions into PersonaPlex and records, for every 80 ms step the live server would
have published:

    audio   int16 [1920]   the assistant audio emitted at that step
    motion  f32   [2, 32]  the motion the live server displays with that audio
                           (sampler output after motion_gain: blend_frames is 0 in run_teacher.sh)
    helium  f16   [4096]   the hidden state that produced it (for embedding distillation)

Pairing is the production one (imtalker_native_passthrough, direct_reply_hidden,
adapter_window_mode=lookahead, adapter_future_steps=0): the hidden of step t drives the
audio emitted at step t; steps without a hidden are skipped, as the server does.

Usage: launched through scripts/run_teacher.sh (production environment and server arguments),
normally by `python -m qwen_avatar.launch_gen`, which runs one worker per GPU:
    S2F_ENTRY=src/niloys/qwen_avatar/gen_dataset.py scripts/run_teacher.sh \
        --out DATA --prompts PROMPT_DIR [--target_hours 8] [--shard K --num_shards N] \
        [--voices Robert_5.pt,NATM0.pt,...]

Resuming: every complete session (its .json is written last, all arrays atomically) counts
towards --target_hours, which is a GLOBAL target over the whole DATA directory, re-read after
every session, so any number of workers on any number of GPUs share it and a restarted run
simply continues. Worker K names its sessions s<K>_<index> and never touches another's.
An interrupted session is lost (at most a few minutes) and redone.
"""
from __future__ import annotations

import argparse
import base64
import builtins
import importlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qwen_avatar.dataset import (atomic_save_npy, atomic_write_text, list_sessions,  # noqa: E402
                                 read_meta)

HERE = Path(__file__).resolve().parent
NILOYS = HERE.parent
LIVE_DIR = NILOYS / "live"
SR, STEP = 24_000, 1920


def own_args():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", action="append", required=True,
                    help="WAV file or directory of WAVs with user questions (repeatable)")
    ap.add_argument("--target_hours", type=float, default=8.0,
                    help="stop once this much ASSISTANT speech has been recorded")
    ap.add_argument("--voices", default="",
                    help="comma list of PersonaPlex voice prompts; empty = the run's --voice_prompt")
    ap.add_argument("--main_voice_prob", type=float, default=0.6,
                    help="probability of the first voice in --voices for a session")
    ap.add_argument("--turns", type=int, default=4, help="questions per session")
    ap.add_argument("--answer_max_s", type=float, default=35.0)
    ap.add_argument("--answer_end_silence_s", type=float, default=2.0)
    ap.add_argument("--no_reply_timeout_s", type=float, default=8.0)
    ap.add_argument("--speech_rms", type=float, default=0.006,
                    help="assistant step RMS counted as speech (the server's gate threshold)")
    ap.add_argument("--input_noise", type=float, default=1e-4,
                    help="mic noise floor fed while the user is silent (as tools/test_session.py)")
    ap.add_argument("--min_speech_s", type=float, default=3.0,
                    help="drop sessions with less assistant speech than this")
    ap.add_argument("--save_helium", type=int, default=1)
    ap.add_argument("--max_sessions", type=int, default=0)
    ap.add_argument("--preview", type=int, default=2,
                    help="render the first N new sessions to MP4 with the production renderer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0, help="worker id (session name prefix, seeds)")
    ap.add_argument("--num_shards", type=int, default=1, help="number of workers (informational)")
    ap.add_argument("--status", default="", help="per-worker status JSON (progress monitor)")
    ap.add_argument("--verbose", type=int, default=0, help="keep the per-step server log lines")
    mine, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    return mine, rest


def list_prompts(specs) -> list[str]:
    out = []
    for s in specs:
        p = Path(s)
        if p.is_dir():
            for ext in ("*.wav", "*.flac", "*.mp3", "*.ogg"):
                out += sorted(str(x) for x in p.rglob(ext) if ".tmp" not in x.name)
        elif p.is_file():
            out.append(str(p))
    if not out:
        raise SystemExit(f"[gen] no prompt audio found in {specs}")
    return out


def load_24k(path: str) -> np.ndarray:
    from qwen_avatar.features import load_audio
    w = load_audio(path, SR)
    peak = float(np.abs(w).max()) if w.size else 0.0
    if peak > 0:
        w = w * min(1.0, 0.7 / peak)      # mic-like level, no clipping
    return w.astype(np.float32)


def existing_sessions(out: Path):
    """(complete sessions, hours of assistant speech) over the whole dataset (all workers)."""
    names = list_sessions(out)
    return len(names), sum(read_meta(out, n).get("speech_s", 0.0) for n in names) / 3600.0


def next_index(out: Path, shard: int) -> int:
    pre = f"s{shard:02d}_"
    idx = [int(n[len(pre):]) for n in list_sessions(out) if n.startswith(pre)]
    return max(idx) + 1 if idx else 0


def offline_main_factory(mine):
    """Builds the function that replaces live.main() once try19 has installed its hooks."""

    def offline_main():
        import torch
        live = sys.modules["imtalker_native_passthrough"]
        if not mine.verbose:
            _print = builtins.print

            def quiet(*a, **k):
                s = str(a[0]) if a else ""
                if s.startswith("[liveTryStudio] moshi") or s.startswith("[STAGE]"):
                    return
                _print(*a, **k)
            live.print = quiet                     # module-global lookup inside _step

        args = live.LiveHeliumFMOptions().parse()
        args.rank = args.device
        device = torch.device(args.device)
        engine = live.MoshiOnlyEngineWithHidden(
            moshi_root=args.moshi_root,
            mimi_hf_repo=args.mimi_hf_repo,
            device=getattr(args, "moshi_reply_device", None) or args.device,
            cfg_coef=float(args.moshi_cfg_coef),
            placeholder_jpeg_b64="",
            moshi_weight=getattr(args, "moshi_weight", ""),
            mimi_weight=getattr(args, "mimi_weight", ""),
            tokenizer=getattr(args, "tokenizer", ""),
            quantize_4bit=bool(getattr(args, "quantize_4bit", False)),
            num_codebooks=int(getattr(args, "num_codebooks", 8)),
            context=(int(args.moshi_context) if int(getattr(args, "moshi_context", 0)) > 0 else None),
            voice_prompt=getattr(args, "voice_prompt", ""),
            voice_prompt_dir=getattr(args, "voice_prompt_dir", ""),
            text_prompt=getattr(args, "text_prompt", ""),
        )
        sampler = live.LiveHeliumFMEngine._sample_motion_from_helium      # try19 student
        render = live.LiveHeliumFMEngine._render_motion                   # try19 distilled renderer
        if "make_student_sampler" not in getattr(sampler, "__qualname__", ""):
            raise SystemExit("[gen] the try19 student sampler is not installed; run through "
                             "imtalker_try19_student_live (scripts/generate.sh does)")

        out = Path(mine.out)
        out.mkdir(parents=True, exist_ok=True)
        n_done, hours_done = existing_sessions(out)
        prompts = list_prompts(mine.prompts)
        cache: dict[str, np.ndarray] = {}
        voices = [v.strip() for v in mine.voices.split(",") if v.strip()] or [engine.voice_prompt]
        sid = next_index(out, mine.shard)
        rng = np.random.default_rng([mine.seed, mine.shard, sid])
        tag = f"[gen w{mine.shard:02d}]"
        print(f"{tag} {len(prompts)} prompt files, voices={voices}, dataset already has {n_done} "
              f"sessions / {hours_done:.2f} h speech -> global target {mine.target_hours} h; "
              f"this worker continues at s{mine.shard:02d}_{sid:05d}", flush=True)
        atomic_write_text(out / "gen_config.json", json.dumps({
            "argv": sys.argv[1:], "voices": voices, "speech_rms": mine.speech_rms,
            "num_shards": mine.num_shards, "target_hours": mine.target_hours,
            "pairing": "hidden(t) <-> audio emitted at step t (production direct_reply_hidden)",
            "motion": "try19 sampler output (post motion_gain), [2,32] per 80 ms step",
        }, indent=1))
        status = {"shard": mine.shard, "pid": os.getpid(), "state": "running", "written": 0,
                  "speech_s_written": 0.0, "steps_run": 0, "started": time.time()}

        def write_status(**kw):
            status.update(kw, updated=time.time())
            if mine.status:
                try:
                    atomic_write_text(mine.status, json.dumps(status))
                except Exception:
                    pass
        write_status()

        holder = SimpleNamespace(device=device, stream_state=None, abs_frame=0,
                                 _render_frame_cursor=0)
        new = 0
        t_start = time.time()
        steps_run = [0]
        while hours_done < mine.target_hours and (not mine.max_sessions or new < mine.max_sessions):
            voice = voices[0] if (len(voices) == 1 or rng.random() < mine.main_voice_prob) \
                else voices[int(rng.integers(1, len(voices)))]
            engine.voice_prompt = voice
            engine.reset_session()
            holder.stream_state, holder.abs_frame = None, 0
            rec = {"audio": [], "motion": [], "helium": [], "user_rms": [], "speech": []}
            turns = []

            def step(pcm_in: np.ndarray) -> bool | None:
                ev = engine._step(pcm_in.astype(np.float32, copy=False))
                steps_run[0] += 1
                h = ev.get("helium_hidden")
                if not isinstance(h, torch.Tensor):
                    return None                                   # server skips these too
                reply = np.frombuffer(base64.b64decode(ev["reply_i16_b64"]), dtype=np.int16)
                hidden = h.squeeze(0).contiguous()                # [1, 4096], as the server
                motion, _info = sampler(holder, hidden, 2)        # [2, 32]
                rec["audio"].append(reply.copy())
                rec["motion"].append(motion.detach().float().cpu().numpy().reshape(2, 32))
                if mine.save_helium:
                    rec["helium"].append(hidden.reshape(-1).to(torch.float16).cpu().numpy())
                rec["user_rms"].append(float(ev.get("input_rms", 0.0)))
                speaking = float(ev.get("reply_rms", 0.0)) > mine.speech_rms
                rec["speech"].append(speaking)
                return speaking

            def noise(n):
                return (mine.input_noise * rng.standard_normal(n)).astype(np.float32)

            for _turn in range(mine.turns):
                q = prompts[int(rng.integers(len(prompts)))]
                if q not in cache:
                    try:
                        cache[q] = load_24k(q)
                    except Exception as e:                 # unreadable file: skip it
                        print(f"{tag} cannot read prompt {q}: {e!r}", flush=True)
                        cache[q] = np.zeros(0, np.float32)
                qa = cache[q]
                if qa.size < STEP:
                    continue
                qa = np.concatenate([qa, np.zeros((-qa.size) % STEP, np.float32)])
                qa = qa + noise(qa.size)
                for i in range(0, qa.size, STEP):
                    step(qa[i:i + STEP])
                # listen while PersonaPlex answers
                spoke = 0
                silent_steps = 0
                limit = int(mine.answer_max_s / 0.08)
                wait_reply = int(mine.no_reply_timeout_s / 0.08)
                end_quiet = int(mine.answer_end_silence_s / 0.08)
                for k in range(limit):
                    s = step(noise(STEP))
                    if s:
                        spoke += 1
                        silent_steps = 0
                    elif s is not None:
                        silent_steps += 1
                    if spoke == 0 and k >= wait_reply:
                        break
                    if spoke >= 12 and silent_steps >= end_quiet:   # >= ~1 s said, then silence
                        break
                turns.append({"prompt": os.path.relpath(q, start=os.getcwd()), "answer_steps": spoke})

            n = len(rec["audio"])
            speech_s = float(np.sum(rec["speech"])) * 0.08
            el = time.time() - t_start
            if n == 0 or speech_s < mine.min_speech_s:
                print(f"{tag} session dropped (speech {speech_s:.1f}s, voice {voice})", flush=True)
                write_status(steps_run=steps_run[0], dropped=status.get("dropped", 0) + 1)
                _n, hours_done = existing_sessions(out)
                continue
            name = f"s{mine.shard:02d}_{sid:05d}"
            atomic_save_npy(out / f"{name}.audio.npy", np.concatenate(rec["audio"]).astype(np.int16))
            motion = np.stack(rec["motion"]).astype(np.float32)
            atomic_save_npy(out / f"{name}.motion.npy", motion)
            if mine.save_helium:
                atomic_save_npy(out / f"{name}.helium.npy", np.stack(rec["helium"]).astype(np.float16))
            atomic_save_npy(out / f"{name}.speech.npy", np.asarray(rec["speech"], dtype=bool))
            atomic_save_npy(out / f"{name}.user_rms.npy", np.asarray(rec["user_rms"], dtype=np.float32))
            meta = {"name": name, "steps": n, "seconds": n * 0.08, "speech_s": speech_s,
                    "voice": voice, "turns": turns, "text": engine.audio_text[-4000:],
                    "shard": mine.shard, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
            atomic_write_text(out / f"{name}.json", json.dumps(meta, indent=1))   # completion marker
            sid += 1
            new += 1
            _n, hours_done = existing_sessions(out)               # global: all workers
            rt = steps_run[0] * 0.08 / max(el, 1e-6)
            write_status(written=new, speech_s_written=status["speech_s_written"] + speech_s,
                         steps_run=steps_run[0], last=name, realtime_x=rt)
            print(f"{tag} {name}: {n * 0.08:.0f}s, speech {speech_s:.0f}s, voice {voice} | dataset "
                  f"{_n} sessions, {hours_done:.2f}/{mine.target_hours} h speech | worker {new} new, "
                  f"{el / 60:.1f} min, {rt:.2f}x real time", flush=True)
            if new <= mine.preview and mine.shard == 0:
                try:
                    from qwen_avatar.preview import write_video
                    frames = []
                    holder._render_frame_cursor = 0
                    flat = torch.from_numpy(motion.reshape(-1, 32))
                    for i in range(0, flat.shape[0], 50):
                        f, _ = render(holder, flat[i:i + 50])
                        frames.append(f)
                    write_video(out / f"{name}.teacher.mp4", np.concatenate(frames),
                                np.load(out / f"{name}.audio.npy"))
                except Exception as e:
                    print(f"{tag} preview failed: {e!r}", flush=True)
        write_status(state="done", steps_run=steps_run[0])
        print(f"{tag} done: dataset has {hours_done:.2f} h of assistant speech in {out} "
              f"(target {mine.target_hours} h); this worker wrote {new} sessions", flush=True)

    return offline_main


def main():
    mine, rest = own_args()
    sys.argv = [sys.argv[0]] + rest
    for p in (str(NILOYS), str(LIVE_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    t19 = importlib.import_module("imtalker_try19_student_live")
    live = importlib.import_module("imtalker_native_passthrough")
    live.main = offline_main_factory(mine)          # try19.main() ends with live.main()
    if "--live_module" not in sys.argv:
        sys.argv += ["--live_module", "imtalker_native_passthrough"]
    t19.main()


if __name__ == "__main__":
    main()
