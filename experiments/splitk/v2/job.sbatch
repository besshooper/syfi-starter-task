#!/bin/bash
#SBATCH -p preemptible
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH -J splitk-v2
#SBATCH -o experiments/splitk/v2/logs/slurm-%j.out
# splitk v2 (16 B loads + prefetch, bigger items):
#   1. tests + full timing with the default SPLIT_K table
#   2. split-K check at M=1,8: S = 1, 2 (item size changed, so recheck)
#   3. ncu of the GEMM kernels at M=1 and M=8 (compare with ../v1/splitk-M1.ncu-rep)
# Submit from the repo root:  sbatch experiments/splitk/v2/job.sbatch
# Safe to requeue: every step just reruns.
cd "$SLURM_SUBMIT_DIR"
[ -f judge.py ] || { echo "submit from the repo root"; exit 1; }
V=experiments/splitk/v2

echo "##### 1. tests + timing (default SPLIT_K)"
./run.sh $V/splitk.py --repeats 100 --json $V/results.json || { echo "tests/timing failed"; exit 1; }

for S in 1 2; do
    echo "##### 2. split-K check, S=$S"
    DOCKER_ARGS="-e SPLITK_S=$S" ./run.sh $V/splitk.py --skip-tests --sizes 1,8 --repeats 50 \
        --json "$V/results-S$S.json"
done

for M in 1 8; do
    echo "##### 3. ncu M=$M: splitk v2"
    ./run.sh --exec ncu --profile-from-start off --set full -k regex:gemm -f \
        -o "$V/splitk-M$M" python3 judge.py $V/splitk.py --ncu "$M" --iters 1
done
