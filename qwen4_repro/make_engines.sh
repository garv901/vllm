#!/bin/bash
# Create one git worktree per engine build under $ENGINES_DIR. Usage: make_engines.sh [name ...]   (default: all)
# The compiled extensions do not change between these commits (Python, Triton and one JIT-built CUDA file do),
# so they are copied from this checkout, where `VLLM_USE_PRECOMPILED=1 uv pip install -e .` put them.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ROOT=$(git -C "$HERE" rev-parse --show-toplevel); source "$HERE/env.sh"
PIN=d38892d99d5ec8b0f7bdc537d3904c1c68301247
# Commits of this branch (git log --oneline d38892d99d..HEAD)
GRIDFIX=ecd69d5580      # empty-grid fix
FP16TRITON=d33b6618ca   # + Triton fp16 verify tier (its fp32 CUDA kernel is not used with an fp16 cache)
V5=413b6b5685           # + CUDA fp16 verify
TRACKERFIX=95603cd1a1   # ring-tracker bug fix
EVICT_FIRST=3e761eaa5d EVICT_LAST=b6196c3f7b   # eviction policies, applied to the pin alone
git -C "$ROOT" cat-file -e "$PIN^{commit}" 2>/dev/null || { echo "pin $PIN is not in this clone: use a full clone, or git fetch --unshallow"; exit 1; }
mkdir -p "$ENGINES_DIR"; ls "$ROOT"/vllm/*.so "$ROOT"/vllm/vllm_flash_attn/*.so >/dev/null 2>&1 || { echo "no compiled extensions in $ROOT/vllm: install vLLM first (README)"; exit 1; }
add () {  # name base [commits to cherry-pick...]
  local d=$ENGINES_DIR/$1 base=$2; shift 2
  [ -e "$d" ] && { echo "exists: $d ($(git -C "$d" rev-parse --short HEAD))"; return; }
  git -C "$ROOT" worktree add -q --detach "$d" "$base"
  [ $# = 0 ] || git -C "$d" -c user.name=repro -c user.email=repro@localhost cherry-pick "$@" >/dev/null
  # every git-ignored file of the installed package: extensions, bundled third-party files, _version.py
  ( cd "$ROOT" && git ls-files -z -o -i --exclude-standard vllm | grep -zv __pycache__ | xargs -0 cp --parents -t "$d" )
  echo "created: $d ($(git -C "$d" rev-parse --short HEAD))"
}
for e in "${@:-pin gridfix fp16triton v5 v5fix policy combined}"; do for n in $e; do case $n in
  pin)        add pin "$PIN";;
  gridfix)    add gridfix "$GRIDFIX";;
  fp16triton) add fp16triton "$FP16TRITON";;
  v5)         add v5 "$V5";;
  v5fix)      add v5fix "$V5" "$TRACKERFIX";;
  policy)     add policy "$PIN" "$EVICT_FIRST^..$EVICT_LAST";;
  combined)   add combined "$(git -C "$ROOT" rev-parse HEAD)";;
  *) echo "unknown engine $n"; exit 2;; esac; done; done
