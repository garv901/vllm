#!/bin/bash
# Full-prefix-hit check on one arm: background decodes plus requests that hit the cache on all but one token.
# usage: quality/full_hit.sh ARM [SECONDS] [block1|off|check]     (arms with an fp16 mamba cache; for fp32 set BLOCK=2688)
set -uo pipefail; cd "$(dirname "$0")/.."; source ./lib.sh
start_server "${1:?arm}" "$RUNS_DIR/full_hit/$1_${3:-check}_j$JOB"
python quality/full_hit_check.py "$PORT" "${2:-300}" "${3:-check}" 2>&1 | tee "$OUT/check.log"; check_alive
