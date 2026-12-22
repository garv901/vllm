# Arm definitions. Usage: source arms.sh; select_arm NAME
# Sets ENGINE (a worktree name from make_engines.sh), CAPTOK, ARM_FLAGS and ARM_ENV.
C1=(--prefill-schedule-interval 3)                      # with CAPTOK=16384: the "host reclaim" settings
FP16=(--mamba-ssm-cache-dtype float16)
CA=(--cache-aware-admission-window 200 --cache-aware-admission-threshold 0.0)

select_arm () {
  CAPTOK=8192; ARM_FLAGS=(); ARM_ENV=(); NEEDS_CUDA_FP16=0
  case $1 in
    # --- ShareGPT / agentic Pareto ---
    P)      ENGINE=pin;;                                                    # baseline (called v3.1 in the figures)
    BC1)    ENGINE=gridfix;    CAPTOK=16384; ARM_FLAGS=("${C1[@]}");;        # + empty-grid fix + settings
    D16C1)  ENGINE=fp16triton; CAPTOK=16384; ARM_FLAGS=("${FP16[@]}" "${C1[@]}");;   # + fp16 cache, Triton verify
    V5C1)   ENGINE=v5;         CAPTOK=16384; ARM_FLAGS=("${FP16[@]}" "${C1[@]}"); NEEDS_CUDA_FP16=1;;  # + CUDA verify
    V5C1F)  ENGINE=v5fix;      CAPTOK=16384; ARM_FLAGS=("${FP16[@]}" "${C1[@]}"); NEEDS_CUDA_FP16=1;;  # + tracker fix
    # --- cache policy at c128 and up (pin kernels) ---
    B0)     ENGINE=policy;;
    P1)     ENGINE=policy; ARM_ENV=(VLLM_EVICT_POLICY=protect);;
    P1CA)   ENGINE=policy; ARM_ENV=(VLLM_EVICT_POLICY=protect); ARM_FLAGS=("${CA[@]}");;
    MRU)    ENGINE=policy; ARM_ENV=(VLLM_EVICT_POLICY=mru);;
    CA)     ENGINE=policy; ARM_FLAGS=("${CA[@]}");;                          # never measured in this work
    # --- everything together: this branch ---
    ALL)     ENGINE=combined; CAPTOK=16384; ARM_FLAGS=("${FP16[@]}" "${C1[@]}"); NEEDS_CUDA_FP16=1
             ARM_ENV=(HOSTOPT_SCHED_FAST=1 HOSTOPT_ALLOC_FAST=1 HOSTOPT_GDN_SLICE=1);;
    ALL_P1CA) ENGINE=combined; CAPTOK=16384; ARM_FLAGS=("${FP16[@]}" "${C1[@]}" "${CA[@]}"); NEEDS_CUDA_FP16=1
             ARM_ENV=(HOSTOPT_SCHED_FAST=1 HOSTOPT_ALLOC_FAST=1 HOSTOPT_GDN_SLICE=1 VLLM_EVICT_POLICY=protect);;
    # --- GSM8K gate ---
    fp32*)       ENGINE=v5;;
    fp16cuda*)   ENGINE=v5; ARM_FLAGS=("${FP16[@]}"); NEEDS_CUDA_FP16=1;;
    fp16triton*) ENGINE=v5; ARM_FLAGS=("${FP16[@]}"); ARM_ENV=(REPLAYSSM_VERIFY_IMPL=triton);;
    *) echo "unknown arm: $1" >&2; return 2;;
  esac
}
