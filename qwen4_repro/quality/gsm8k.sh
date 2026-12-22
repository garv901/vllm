#!/bin/bash
# GSM8K gate: all 1,319 test questions, 5-shot, temperature 0, a fresh server per arm, arms interleaved. About 30 min for the default 8 arms.
# usage: quality/gsm8k.sh ["fp32 fp16cuda fp16triton fp32_r2 ..."]     then: gsm8k_analyze.py <printed dir>
set -uo pipefail; cd "$(dirname "$0")/.."; source ./lib.sh
TOP=$RUNS_DIR/gsm8k/j$JOB; echo "output: $TOP"
for A in ${1:-fp32 fp16cuda fp16triton fp32_r2 fp16cuda_r2 fp16triton_r2 fp32_r3 fp16cuda_r3}; do
  start_server "$A" "$TOP/$A"
  snap "$OUT/spec_before.txt"
  env -u PYTHONPATH "$EVAL_VENV/bin/lm_eval" run --model local-completions \
    --model_args "model=$MODEL,base_url=http://localhost:$PORT/v1/completions,tokenizer=$TOKENIZER,tokenizer_backend=huggingface,num_concurrent=64,max_retries=3,timeout=3600" \
    --tasks gsm8k --num_fewshot 5 --limit 1319 --seed 1234 --log_samples --output_path "$OUT/gsm8k" --gen_kwargs temperature=0 max_gen_toks=512 > "$OUT/lm_eval.log" 2>&1 || echo "lm_eval failed: $A"
  snap "$OUT/spec_after.txt"; check_alive; stop_server; sleep 20
done
