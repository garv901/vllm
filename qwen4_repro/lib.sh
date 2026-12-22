# Shared by the run_*.sh scripts: start one server for an arm, check it is the build we think it is, run aiperf cells.
REPRO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -f "$REPRO/env.sh" ] || { echo "copy env.example.sh to env.sh and edit it first"; exit 2; }
source "$REPRO/env.sh"; source "$REPRO/arms.sh"
JOB=${SLURM_JOB_ID:-$$}
[ -n "${SLURM_JOB_ID:-}" ] && : "${PORT:=$((20000 + SLURM_JOB_ID % 10000))}"; : "${PORT:=8000}"; export PORT
AIPERF=$CLIENT_VENV/bin/aiperf
SPEC='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true,"draft_sample_method":"probabilistic"}'

start_server () {  # ARM OUTDIR [extra vllm flags...]
  local arm=$1; OUT=$2; shift 2; mkdir -p "$OUT"
  select_arm "$arm" || exit 2
  local v=$ENGINES_DIR/$ENGINE
  [ -d "$v" ] || { echo "engine worktree $v missing: run make_engines.sh $ENGINE"; exit 2; }
  [ -z "${REPLAYSSM_VERIFY_IMPL:-}${VLLM_EVICT_POLICY:-}" ] || { echo "REPLAYSSM_VERIFY_IMPL / VLLM_EVICT_POLICY are set by the arm, unset them"; exit 2; }
  source "$VLLM_VENV/bin/activate"; export PYTHONPATH=$v PYTHONDONTWRITEBYTECODE=1
  local dirty imp; dirty=$(git -C "$v" status --porcelain --untracked-files=no | wc -l); imp=$(cd / && python -c 'import vllm; print(vllm.__file__)')
  [ "$dirty" = 0 ] && [ "$imp" = "$v/vllm/__init__.py" ] || { echo "engine check failed: dirty=$dirty import=$imp"; exit 2; }
  SERVE=(vllm serve "$MODEL" --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --max-model-len auto
    --use-replayssm --language-model-only --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8
    --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 --speculative-config "$SPEC" --port "$PORT"
    --compilation-config "{\"max_prefill_cudagraph_capture_tokens\":$CAPTOK}" --async-scheduling "${ARM_FLAGS[@]}" "$@")
  [ -n "${GMU:-}" ] && SERVE+=(--gpu-memory-utilization "$GMU")
  local envs=(VLLM_USE_RUST_FRONTEND=1 VLLM_ENGINE_READY_TIMEOUT_S=3600 "${ARM_ENV[@]}")
  [[ " ${ARM_ENV[*]} " == *" VLLM_EVICT_POLICY="* ]] && envs+=(VLLM_EVICT_LOG="$OUT/evict.jsonl")
  { echo "arm $arm"; echo "engine $ENGINE $(git -C "$v" rev-parse HEAD)"; echo "gmu ${GMU:-default}"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } | tee "$OUT/config.txt"
  { printf '%q ' env "${envs[@]}" "${SERVE[@]}"; echo; } > "$OUT/server_cmd.txt"
  local t0=$SECONDS
  env "${envs[@]}" "${SERVE[@]}" > "$OUT/server.log" 2>&1 & SERVER=$!
  trap stop_server EXIT
  until curl -sf "http://localhost:$PORT/health" >/dev/null; do
    kill -0 $SERVER 2>/dev/null || { echo "server died"; tail -60 "$OUT/server.log"; exit 1; }
    [ $((SECONDS - t0)) -lt 2700 ] || { echo "server start timed out"; exit 1; }; sleep 5; done
  echo "server up after $((SECONDS - t0)) s"
  # 24 greedy prompts, one at a time: a numeric fingerprint of the build, and the first use of the JIT-built kernel
  python "$REPRO/quality/probe.py" --port "$PORT" --model "$MODEL" --out "$OUT/quality.json" --n 24 --concurrency 1
  if [ "$NEEDS_CUDA_FP16" = 1 ]; then
    grep -q "ReplaySSM fp16 verify runs the CUDA sm_100 kernel" "$OUT/server.log" && ! grep -qE "CUDA verify kernel (unavailable|skipped)" "$OUT/server.log" \
      || { echo "the CUDA fp16 verify kernel did not load"; exit 5; }
    echo "CUDA fp16 verify kernel: loaded"
  fi
  # scrape all vllm: metrics every 15 s ('# ts <epoch>' separates scrapes)
  ( while true; do echo "# ts $(date +%s.%N)"; curl -sf -m 10 "http://localhost:$PORT/metrics" | grep '^vllm:'; sleep 15; done ) > "$OUT/metrics_series.txt" 2>/dev/null & SCRAPER=$!
}
stop_server () {
  [ -n "${SCRAPER:-}" ] && kill "$SCRAPER" 2>/dev/null
  if [ -n "${SERVER:-}" ]; then kill "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null; fi
  SERVER=; SCRAPER=; return 0
}
check_alive () { kill -0 "$SERVER" 2>/dev/null && ! grep -qiE "illegal memory access|EngineDeadError" "$OUT/server.log" || { echo "ENGINE FAILED, see $OUT/server.log"; exit 6; }; }
snap () { curl -sf -m 10 "http://localhost:$PORT/metrics" | grep -E '^vllm:(spec_decode|prefix_cache|num_preemptions|kv_cache_usage|num_requests|generation_tokens|prompt_tokens|request_success)' > "$1" || true; }
cell () {  # DIR aiperf-args...
  local d=$1; shift; echo "$(date +%T) start $(basename "$d")"; snap "$d.metrics_before"
  env -u PYTHONPATH "$AIPERF" profile --model "$MODEL" --tokenizer "$TOKENIZER" --url "http://localhost:$PORT" --streaming --random-seed 7 --ui-type none \
    --artifact-dir "$d" --endpoint-type chat "$@" > "$d.log" 2>&1 || echo "aiperf failed: $d.log"
  snap "$d.metrics_after"
  [ -f "$d/profile_export_aiperf.json" ] && python "$REPRO/analysis/cell.py" "$d" || echo "no result: $d"
  check_alive
}
