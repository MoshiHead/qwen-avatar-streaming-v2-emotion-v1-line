#!/usr/bin/env bash
# scripts/prepare_student.sh -- weights for TRAINING and RUNNING the audio->motion adapter
# (notebook 2 and the avatar service). Public downloads only, no Hugging Face token needed:
#   weights/mimi.safetensors        Mimi codec (kyutai/moshiko-pytorch-bf16; byte-identical to the
#                                   one PersonaPlex ships - its sha256 is checked against the
#                                   dataset's features.json by the notebook)
#   weights/motion_student_38M.pt   the shipped Helium motion student (warm start)
#   weights/renderer_narrow.pt      the distilled IMTalker renderer (previews, service)
# If scripts/prepare_teacher.sh already ran in this folder, existing files are kept.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
OURS_REPO=niloy629/personaplex-parallel-depformer
MIMI_REPO=kyutai/moshiko-pytorch-bf16
MIMI_FILE=tokenizer-e351c8d8-checkpoint125.safetensors
die(){ printf '\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }
[ -x "$PY" ] || die "no Python env: run scripts/setup_env.sh first"
"$PY" -c 'import torch, numpy, huggingface_hub; print("    torch", torch.__version__, "| CUDA", torch.cuda.is_available(), "|", torch.cuda.device_count(), "GPU(s)")' \
  || die "environment incomplete: run scripts/setup_env.sh"
echo "$PY" > "$ROOT/.python_path"
mkdir -p "$W" "$ROOT/assets"
"$PY" - "$W" "$ROOT/assets" <<PYEOF || die "download failed"
import hashlib, os, sys
from huggingface_hub import hf_hub_download
W, assets = sys.argv[1], sys.argv[2]

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()

def link(src, dst):
    if os.path.islink(dst) or os.path.exists(dst):
        os.remove(dst)
    os.symlink(src, dst)

mimi = os.path.join(W, "mimi.safetensors")
if os.path.exists(mimi):
    print("    mimi.safetensors present (kept):", os.path.realpath(mimi))
else:
    p = hf_hub_download("$MIMI_REPO", "$MIMI_FILE", token=False)
    link(p, mimi)
    print("    mimi.safetensors <-", "$MIMI_REPO")
print("    mimi sha256", sha(mimi)[:16])

want = {}
for line in open(hf_hub_download("$OURS_REPO", "avatar_assets/SHA256SUMS", token=False)):
    h, f = line.split()
    want[os.path.basename(f)] = h
for f in ("motion_student_38M.pt", "renderer_narrow.pt"):
    dst = os.path.join(W, f)
    if os.path.exists(dst) and sha(dst) == want[f]:
        print("    %s present, sha256 OK" % f)
        continue
    src = hf_hub_download("$OURS_REPO", "avatar_assets/" + f, token=False)
    if sha(src) != want[f]:
        raise SystemExit("hash mismatch for " + f)
    link(src, os.path.join(assets, f))
    link(os.path.join(assets, f), dst)
    print("    %s sha256 OK" % f)
PYEOF
echo "STUDENT WEIGHTS READY in $W"
