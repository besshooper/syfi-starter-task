#!/bin/bash
#SBATCH -p preemptible
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH -J ckpt2-scout
#SBATCH -o experiments/stream/v3/logs/slurm-%j.out
# Checkpoint 2 scouting: ncu of checkpoint 1 and of SGLang's Marlin at M = 128 and 256.
#   2. ncu of checkpoint 1 (experiments/stream/v2/stream.py) at M = 128, 256
#   3. ncu of SGLang's Marlin GEMMs at M = 128, 256 (to compare with 2)
# Its log (job 28088) also has a step 1: an earlier decode benchmark comparing the bf16 decode with
# the hardware E2M1 -> f16x2 convert. That needs fp16 activations, which the README's precision
# rule forbids, so it was dropped; decode_bench.cu now holds only bf16 variants (job.sbatch step 1).
# Submit from the repo root:  sbatch experiments/stream/v3/scout.sbatch
# STEPS selects steps (default "2 3"), e.g.  STEPS=2 sbatch experiments/stream/v3/scout.sbatch
# Safe to requeue: every step just reruns.
cd "$SLURM_SUBMIT_DIR"
[ -f judge.py ] || { echo "submit from the repo root"; exit 1; }
V=experiments/stream/v3
V2=experiments/stream/v2
STEPS=${STEPS:-2 3}
step() { [[ " $STEPS " == *" $1 "* ]]; }

if step 2; then for M in 128 256; do
    echo "##### 2. ncu M=$M: checkpoint 1"
    ./run.sh --exec ncu --profile-from-start off --set full -k "regex:gemm|finalize" -f \
        -o "$V2/stream-M$M" python3 judge.py $V2/stream.py --ncu "$M" --iters 1
done; fi

if step 3; then for M in 128 256; do
    echo "##### 3. ncu M=$M: SGLang Marlin"
    ./run.sh --exec ncu --profile-from-start off --set full -k "regex:Marlin" -f \
        -o "baseline/marlin-M$M" python3 judge.py baseline.py --ncu "$M" --iters 1
done; fi
