#!/bin/bash
#SBATCH -p preemptible
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
#SBATCH -J stream-v1-ncu
#SBATCH -o experiments/stream/v1/logs/slurm-%j.out
# Nsight Compute (full set) of stream v1 and of SGLang's Marlin kernels at M = 1 and 8, one call each.
# ncu flushes caches and serializes kernels, so the reports show each kernel alone (cold L2):
# the w2 L2 prefetch and the PDL overlap between kernels are not visible here.
# Submit from the repo root:  sbatch experiments/stream/v1/profile.sbatch
# Safe to requeue: every step just reruns.
cd "$SLURM_SUBMIT_DIR"
[ -f judge.py ] || { echo "submit from the repo root"; exit 1; }
V=experiments/stream/v1

for M in 1 8; do
    echo "##### ncu M=$M: stream v1"
    ./run.sh --exec ncu --profile-from-start off --set full -k "regex:gemm|finalize" -f \
        -o "$V/stream-M$M" python3 judge.py $V/stream.py --ncu "$M" --iters 1
    echo "##### ncu M=$M: SGLang Marlin"
    ./run.sh --exec ncu --profile-from-start off --set full -k "regex:Marlin" -f \
        -o "baseline/marlin-M$M" python3 judge.py baseline.py --ncu "$M" --iters 1
done
