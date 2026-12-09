#!/bin/bash
#SBATCH -p preemptible
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH -J stream-v3
#SBATCH -o experiments/stream/v3/logs/slurm-%j.out
# stream v3: checkpoint 2 work. Everything stays bf16 (README precision rule).
#   1. decode microbenchmark (decode_bench.cu): checkpoint 1's bf16 decode vs a cheaper lossless
#      bit layout, plus exactness of the new layout
#   2. tests + full timing vs SGLang of stream.py
#   3. ncu of gemm + finalize at M = 1 and 8 (compare with ../v2/stream-M*.ncu-rep)
# Submit from the repo root:  sbatch experiments/stream/v3/job.sbatch
# STEPS selects steps (default "1 2 3"), e.g.  STEPS=1 sbatch --time=00:05:00 experiments/stream/v3/job.sbatch
# Safe to requeue: every step just reruns.
cd "$SLURM_SUBMIT_DIR"
[ -f judge.py ] || { echo "submit from the repo root"; exit 1; }
V=experiments/stream/v3
STEPS=${STEPS:-1 2 3}
step() { [[ " $STEPS " == *" $1 "* ]]; }

if step 1; then
    echo "##### 1. decode microbenchmark"
    nvidia-smi --query-gpu=name,clocks.max.sm,driver_version --format=csv
    BIN=/tmp/decode_bench_$SLURM_JOB_ID
    nvcc -O3 -gencode arch=compute_100a,code=sm_100a -o "$BIN" $V/decode_bench.cu && "$BIN" \
        || echo "decode bench failed"
    rm -f "$BIN"
fi

if step 2; then
    echo "##### 2. tests + timing"
    ./run.sh $V/stream.py --repeats 100 --json $V/results.json || { echo "tests/timing failed"; exit 1; }
fi

if step 3; then for M in 1 8; do
    echo "##### 3. ncu M=$M"
    ./run.sh --exec ncu --profile-from-start off --set full -k "regex:gemm|finalize" -f \
        -o "$V/stream-M$M" python3 judge.py $V/stream.py --ncu "$M" --iters 1
done; fi
