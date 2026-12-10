#!/bin/bash
#SBATCH -p preemptible
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH -J stream-v3-prof
#SBATCH -o experiments/stream/v3/logs/slurm-%j.out
# Profile submission.py (= experiments/stream/v3/stream.py, checkpoint 2). No code changes.
#   1. ncu at the real clock (--clock-control none) at M = 1, 8, 128, 256 -> stream-boost-M*.ncu-rep
#      Question: is the 0.085 inst/B ridge (measured at ncu's locked ~1.1 GHz) the right one, or
#      are the kernels closer to memory-bound at the clock the judge runs at?
#   2. ncu at the default locked clock at M = 128, 256 -> stream-M*.ncu-rep, comparable with the
#      existing locked-clock M = 1, 8 reports (job 28550). First profile ever at large M.
#   Both use --set full (includes per-pipe utilisation and PM sampling = DRAM throughput over time
#   within each kernel) plus PmSampling_WarpStates.
#   3. nsys over 5 real calls at M = 1 and 8, with GPU metrics sampling: DRAM throughput across the
#      K1 -> K2 -> K3 boundaries with PDL overlap intact (ncu serialises kernels, so it can't show
#      this). Best effort: skipped if nsys or GPU metrics are unavailable in the container.
# Submit from the repo root:  sbatch experiments/stream/v3/profile.sbatch
# Requeue-safe: steps whose report already exists are skipped.
cd "$SLURM_SUBMIT_DIR"
[ -f judge.py ] || { echo "submit from the repo root"; exit 1; }
V=experiments/stream/v3
cmp -s submission.py $V/stream.py || echo "WARNING: submission.py differs from $V/stream.py"
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem,driver_version --format=csv

prof() {  # prof <report name> <M> <extra ncu args...>
    local out=$V/$1 M=$2; shift 2
    if [ -f "$out.ncu-rep" ]; then echo "##### $out exists, skipping"; return; fi
    echo "##### ncu $out (M=$M) $*"
    ./run.sh --exec ncu --profile-from-start off --set full --section PmSampling_WarpStates \
        -k "regex:gemm|finalize" -f -o "$out" "$@" python3 judge.py submission.py --ncu "$M" --iters 1 \
        || echo "ncu $out failed"
}

for M in 1 8 128 256; do prof "stream-boost-M$M" "$M" --clock-control none; done
for M in 128 256; do prof "stream-M$M" "$M"; done

for M in 1 8; do
    out=$V/nsys-M$M
    if [ -f "$out.nsys-rep" ]; then echo "##### $out exists, skipping"; continue; fi
    echo "##### nsys $out (M=$M)"
    ./run.sh --exec bash -c "command -v nsys >/dev/null || { echo 'no nsys in container'; exit 0; };
        nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --gpu-metrics-devices=all \
            --trace=cuda -f true -o $out python3 judge.py submission.py --ncu $M --iters 5" \
        || echo "nsys $out failed"
done
