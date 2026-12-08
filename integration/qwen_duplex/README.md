# Qwen voice assistant side of the avatar integration

These files belong to the Qwen ("Aiden") voice assistant repository, in `code/duplex/`.
They are the exact versions that talk to this project's avatar service
(`scripts/serve.sh`, `src/niloys/qwen_avatar/service.py`):

| file | role |
|---|---|
| `avatar_sink.py` | one websocket to the avatar service; sends each TTS clause (`QSPK`), relays the A/V packets (`ADAV`) to the browser unchanged, forwards barge-in (`cancel`) and viewer state; reconnects in the background and never blocks the voice demo; when the service runs an emotion predictor (its hello reports `emotion_auto`) it also sends each clause's text (`{"type":"text",...}`) and logs the service's automatic emotion changes as `AVATAR_EMOTION` |
| `live_session.py` | per-connection controller: sends clauses to the avatar when it is up (falls back to browser audio otherwise), cancels the avatar on barge-in; sends each clause's text (with the user's message and Aiden's previous reply, and a flag for code-spoken lines) to the avatar BEFORE its TTS, with the same seq as its audio, for the automatic emotion; a new browser connection replaces the current session (the old page gets close code 4000) instead of being refused with 503; also carries the Qwen repo's search fixes (search-result reuse, no repeated "I'll check the web", a question split by a pause is joined, search results kept compact in the history) |
| `server.py` | `--avatar-origin` / `AVATAR_ORIGIN` option, starts and closes the sink; `AIDEN_PAGE` selects the browser page; answers from given search results without searching again, and earlier search results stay available to follow-up questions |
| `page.html` | the console page (default): transcript, metrics, debug panel, plus the browser A/V player: plays the packets on an audio clock, shows each frame when its audio is audible, acknowledges `playing`/`played` per clause exactly like browser-audio mode |
| `avatar_page.html` | the avatar-only page (`AIDEN_PAGE=avatar_page.html`, used by `notebooks/04_stream_fast.ipynb`): a large avatar and three buttons, Start / Stop / Reconnect; same player and acknowledgements, no transcript or debug output |
| `test_avatar_sink.py` | protocol and controller tests against a fake service (no GPU) |
| `search_cache.py` | web-search reuse: a question searched before, also in other words, is answered from that result while it is fresh (Bitcoin/crypto 5 min, other prices 10 min, exchange rates 30 min, past dates 24 h); "latest"/"refresh" searches again; an old result is used only if a new search fails |
| `test_search_cache.py` | tests for search reuse, freshness limits and the search turn (no GPU, no Tavily) |

If your Qwen repository already contains these versions, there is nothing to do. For a fresh
clone of the Qwen repository:

```bash
bash integration/apply_to_qwen_repo.sh /path/to/qwen_repo      # backs up every replaced file
cd /path/to/qwen_repo/code/duplex && ../../.venv-voice/bin/python -m unittest test_avatar_sink test_search_cache test_live_session
```

Then start the avatar service (this project, `bash scripts/serve.sh`, port 8999) and the Qwen
server with `AVATAR_ORIGIN=ws://127.0.0.1:8999 bash scripts/run_server.sh` (in `aiden_runpod.ipynb`:
set `AVATAR_ORIGIN = "ws://127.0.0.1:8999"` in the configuration cell). The Qwen server prints
`AVATAR_CONNECTED ws://127.0.0.1:8999 lookahead=160ms ...` once connected.

Both run on the same GPU: the avatar service needs ~1-1.5 GB of VRAM and a few ms per 80 ms step.
