#!/bin/bash
#SBATCH -p preemptible
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH -J splitk-v1
#SBATCH -o experiments/splitk/v1/logs/slurm-%j.out
# splitk v1 (persistent work queue, routes-per-chunk by batch size):
#   1. tests + full timing with the default SPLIT_K table
#   2. split-K sweep: S = 1, 2, 4 forced at every batch size
#   3. ncu at M=1 of the GEMM kernels, v0 (before) and v1 (after)
# Submit from the repo root:  sbatch experiments/splitk/v1/job.sbatch
# Safe to requeue: every step just reruns.
cd "$SLURM_SUBMIT_DIR"
[ -f judge.py ] || { echo "submit from the repo root"; exit 1; }
V=experiments/splitk/v1

echo "##### 1. tests + timing (default SPLIT_K)"
./run.sh $V/splitk.py --repeats 100 --json $V/results.json || { echo "tests/timing failed"; exit 1; }

for S in 1 2 4; do
    echo "##### 2. split-K sweep, S=$S"
    DOCKER_ARGS="-e SPLITK_S=$S" ./run.sh $V/splitk.py --skip-tests --repeats 50 \
        --json "$V/results-S$S.json"
done

for v in v0 v1; do
    echo "##### 3. ncu M=1: splitk $v"
    ./run.sh --exec ncu --profile-from-start off --set full -k regex:gemm -f \
        -o "experiments/splitk/$v/splitk-M1" python3 judge.py "experiments/splitk/$v/splitk.py" --ncu 1 --iters 1
done
