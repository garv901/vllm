#!/bin/bash
# Generic one-GPU wrapper. Pass your own partition/account and time limit, e.g.
#   sbatch -p <partition> --time=01:00:00 slurm.sbatch ./run_sharegpt.sh V5C1 1 "512:8192"
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=28
#SBATCH --output=slurm-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; echo "job $SLURM_JOB_ID: $*"; nvidia-smi -L
"$@"
