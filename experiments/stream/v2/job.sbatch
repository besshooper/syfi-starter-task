#!/bin/bash
#SBATCH -p preemptible
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH -J stream-v2
#SBATCH -o experiments/stream/v2/logs/slurm-%j.out
# stream v2 (v1 pipeline + bf16 mma.sync, Marlin-style bit dequant, bf16 y, batched finalize):
#   1. tests + full timing vs SGLang (default NT table)
#   2. NT check at M = 64, 128, 256: NT = 1, 2, 4 forced
#   3. ncu of gemm + finalize at M = 1 and 8 (compare with ../v1/stream-M*.ncu-rep)
# Submit from the repo root:  sbatch experiments/stream/v2/job.sbatch
# STEPS selects steps (default "1 2 3"), e.g.  STEPS=3 sbatch --time=00:12:00 experiments/stream/v2/job.sbatch
# Safe to requeue: every step just reruns.
cd "$SLURM_SUBMIT_DIR"
[ -f judge.py ] || { echo "submit from the repo root"; exit 1; }
V=experiments/stream/v2
STEPS=${STEPS:-1 2 3}
step() { [[ " $STEPS " == *" $1 "* ]]; }

if step 1; then
    echo "##### 1. tests + timing"
    ./run.sh $V/stream.py --repeats 100 --json $V/results.json || { echo "tests/timing failed"; exit 1; }
fi

if step 2; then for NT in 1 2 4; do
    echo "##### 2. NT=$NT"
    DOCKER_ARGS="-e STREAM_NT=$NT" ./run.sh $V/stream.py --skip-tests --sizes 64,128,256 --repeats 50 \
        --json "$V/results-nt$NT.json"
done; fi

if step 3; then for M in 1 8; do
    echo "##### 3. ncu M=$M"
    ./run.sh --exec ncu --profile-from-start off --set full -k "regex:gemm|finalize" -f \
        -o "$V/stream-M$M" python3 judge.py $V/stream.py --ncu "$M" --iters 1
done; fi
