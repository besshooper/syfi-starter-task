#!/bin/bash
#SBATCH -p preemptible
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
#SBATCH -J stream-v1
#SBATCH -o experiments/stream/v1/logs/slurm-%j.out
# stream v1 (bulk-copy pipeline, repacked tiles, fused silu, PDL + prefetch, CUDA-core math):
#   1. tests
#   2. timing vs SGLang with prefetching on (STREAM_PREFETCH=3) and off (=0)
# Submit from the repo root:  sbatch experiments/stream/v1/job.sbatch
# Safe to requeue: every step just reruns.
set -e
cd "$SLURM_SUBMIT_DIR"
[ -f judge.py ] || { echo "submit from the repo root"; exit 1; }
V=experiments/stream/v1

echo "##### 1. tests"
./run.sh $V/stream.py --tests-only

for PF in 3 0; do
    echo "##### 2. timing, STREAM_PREFETCH=$PF"
    DOCKER_ARGS="-e STREAM_PREFETCH=$PF" ./run.sh $V/stream.py --repeats 100 --json "$V/results-pf$PF.json"
done
