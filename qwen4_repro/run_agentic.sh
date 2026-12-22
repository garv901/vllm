#!/bin/bash
# Agentic coding trace (AgentX): one server, one or more concurrency cells.
# usage: run_agentic.sh ARM REP "C ..."
#   Pareto:       DUR=300 REPEATS=2 (defaults); the second repeat runs on the warm cache of the first
#   cache policy: DUR=1200 REPEATS=1, one concurrency per server, arms B0 / P1 / P1CA / MRU
set -uo pipefail; source "$(dirname "$0")/lib.sh"
ARM=${1:?arm}; REP=${2:?rep}; CELLS=${3:?cells}
OBS=(); [ "${DUR:-300}" -ge 1200 ] && OBS=(--enable-prompt-tokens-details --kv-cache-metrics --kv-cache-metrics-sample 0.05)  # per-request cached tokens; needed by the steady-state table
start_server "$ARM" "$RUNS_DIR/agentic/${ARM}_rep${REP}_j$JOB" "${OBS[@]}"
for C in $CELLS; do for R in $(seq "${REPEATS:-2}"); do
  cell "$OUT/agentic_c${C}_r$R" --public-dataset semianalysis-cc-traces-weka-062126 --no-fixed-schedule \
    --concurrency "$C" --benchmark-duration "${DUR:-300}" --benchmark-grace-period "${GRACE:-120}"
done; done; touch "$OUT/done"
