#!/usr/bin/env bash
# integration/apply_to_qwen_repo.sh <qwen_repo> -- copy the avatar-aware Qwen files into a Qwen
# voice-assistant checkout (code/duplex/). Every replaced file is kept as <file>.bak-<timestamp>.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
Q="${1:?usage: apply_to_qwen_repo.sh /path/to/qwen_repo}"
D="$Q/code/duplex"
[ -f "$D/live_session.py" ] && [ -f "$D/server.py" ] || { echo "$D does not look like the Qwen duplex code"; exit 1; }
ts="$(date +%Y%m%d-%H%M%S)"
for f in avatar_sink.py live_session.py server.py page.html avatar_page.html test_avatar_sink.py \
         search_cache.py test_search_cache.py; do
  if [ -f "$D/$f" ] && ! cmp -s "$HERE/qwen_duplex/$f" "$D/$f"; then
    cp "$D/$f" "$D/$f.bak-$ts"; echo "backup  $D/$f.bak-$ts"
  fi
  cp "$HERE/qwen_duplex/$f" "$D/$f"; echo "copied  $f"
done
grep -q AVATAR_ORIGIN "$Q/scripts/run_server.sh" 2>/dev/null \
  && echo "scripts/run_server.sh already passes AVATAR_ORIGIN -> --avatar-origin" \
  || echo "NOTE: add to scripts/run_server.sh:  [ -n \"\${AVATAR_ORIGIN:-}\" ] && ARGS+=(--avatar-origin \"\$AVATAR_ORIGIN\")"
echo "done. Test: cd $D && ../../.venv-voice/bin/python -m unittest test_avatar_sink test_search_cache"
