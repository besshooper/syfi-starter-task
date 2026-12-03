#!/bin/bash
#SBATCH -p preemptible
#SBATCH --gres=gpu:1
#SBATCH --time=00:12:00
#SBATCH -J sglang-prof
#SBATCH -o baseline/logs/slurm-%j.out
# Torch-profiler breakdown of SGLang's baseline at M = 1, 8, 256 (warm L2, no CUDA graphs).
# The judge always writes profile_M<M>.json to the repo root; they are moved here afterwards.
# Submit from the repo root:  sbatch baseline/profile.sbatch
set -e
cd "$SLURM_SUBMIT_DIR"
[ -f judge.py ] || { echo "submit from the repo root"; exit 1; }

for M in 1 8 256; do
    echo "##### M=$M"
    ./run.sh baseline.py --profile $M
    mv "profile_M$M.json" baseline/
done
