#!/bin/bash
# Kernel microbenchmarks and correctness checks on one B200 (about 10 min). Needs the engines pin, gridfix, fp16triton, v5 and combined.
# usage: kernels/run_kernels.sh [OUT_DIR]
set -uo pipefail; cd "$(dirname "$0")"; source ../env.sh; source "$VLLM_VENV/bin/activate"
O=${1:-$RUNS_DIR/kernels/${SLURM_JOB_ID:-$$}}; mkdir -p "$O"; O=$(cd "$O" && pwd); E=$ENGINES_DIR; F=vllm/model_executor/layers/mamba/ops/gdn_replayssm.py; KDIR=$PWD
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
run () { local tree=$1; shift; ( cd "$E/$tree" && PYTHONPATH=$E/$tree python "$@" ); }

echo "== empty-grid fix: materialize and state-copy launches, old vs new"
run combined benchmarks/kernels/benchmark_replayssm_empty_grid.py --old-vllm "$E/pin" --json "$O/empty_grid.json"
# The ladder: state and ring precision come from SD and RD. The first --impl is the reference for speedup and error.
echo "== verify, fp32 state: shipped Triton vs CUDA"
SD=fp32 RD=fp32 run combined "$KDIR/bench_verify.py" --impl base="$E/pin/$F" --impl cuda="$E/combined/$F" --ns 256,512,1024 --json "$O/verify_fp32.json"
echo "== verify, fp16 state and rings: CUDA"
SD=fp16 RD=fp16 run combined "$KDIR/bench_verify.py" --impl cuda="$E/combined/$F" --ns 256,512,1024 --json "$O/verify_fp16_cuda.json"
echo "== verify, fp16 state and rings: Triton tile tier"
SD=fp16 RD=fp16 REPLAYSSM_VERIFY_IMPL=triton run combined "$KDIR/bench_verify.py" --impl triton="$E/combined/$F" --ns 256,512,1024 --json "$O/verify_fp16_triton.json"
echo "== accuracy against an fp64 reference over a simulated stream"
for p in fp32 fp16; do SD=$p RD=$p run combined "$KDIR/accuracy_stream.py" --impl cuda="$E/combined/$F" --json "$O/accuracy_$p.json"; done
echo "== unit tests"
for impl in cuda triton; do ( cd "$E/combined" && REPLAYSSM_VERIFY_IMPL=$impl PYTHONPATH=$E/combined python -m pytest -q -p no:cacheprovider --noconftest tests/kernels/mamba/test_replayssm_spec_decode_gdn.py 2>&1 | tail -3 ); done
echo "results in $O"
