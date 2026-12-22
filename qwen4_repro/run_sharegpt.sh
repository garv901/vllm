#!/bin/bash
# ShareGPT Pareto: one server, one or more concurrency cells.
# usage: run_sharegpt.sh ARM REP "C[:REQUESTS] ..."       e.g. run_sharegpt.sh V5C1 1 "256:4096 512:8192"
# GMU=0.90 sets --gpu-memory-utilization (used for every arm at c1024 and c2048).
set -uo pipefail; source "$(dirname "$0")/lib.sh"
ARM=${1:?arm}; REP=${2:?rep}; CELLS=${3:?cells}
start_server "$ARM" "$RUNS_DIR/sharegpt/${ARM}_rep${REP}_j$JOB"
for x in $CELLS; do C=${x%%:*}; N=${x#*:}; [ "$x" = "$C" ] && N=$((C * 16))
  cell "$OUT/c$C" --public-dataset sharegpt --output-tokens-mean 1024 --output-tokens-stddev 0 --extra-inputs ignore_eos:true \
    --concurrency "$C" --request-count "$N" --warmup-request-count $((C < 32 ? C : 32))
done; touch "$OUT/done"
