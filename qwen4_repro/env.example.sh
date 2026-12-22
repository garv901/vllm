# Copy to env.sh and edit. Every script sources qwen4_repro/env.sh; nothing else is machine specific.

# Python environments (see README, "Set up")
export VLLM_VENV=$HOME/venvs/vllm            # vLLM server
export CLIENT_VENV=$HOME/venvs/aiperf        # aiperf 0.15.0
export EVAL_VENV=$HOME/venvs/lm_eval         # lm-eval 0.4.13 (GSM8K only)

# One worktree per engine build is created here by make_engines.sh
export ENGINES_DIR=$HOME/qwen4_engines
# Raw run output (server logs, aiperf artifacts)
export RUNS_DIR=$HOME/qwen4_runs

export MODEL=RedHatAI/Qwen4-35B-A3B-NVFP4
# Hugging Face-format tokenizer used by the clients for token counting (README, "Model and datasets")
export TOKENIZER=$HOME/qwen4_tokenizer/tokenizer-compat

# export PORT=8000                           # default: 20000 + job id % 10000, or 8000 outside Slurm
