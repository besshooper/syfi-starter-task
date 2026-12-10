# Why the streaming design, and what its first version (stream v1) changed

Reference note, not a checkpoint writeup. Stream v1 is `experiments/stream/v1/stream.py`, commit
`92935c2`. Checkpoints 1 and 2 are the same design with tensor cores (checkpoint 1) and a cheaper
decode (checkpoint 2).

## Where things stood

| M (tokens) | 1 | 8 | 16 | 32 | 128 | 256 | score |
|---|---|---|---|---|---|---|---|
| starter `submission.py` (µs) | 27,690 | 27,846 | 28,122 | 28,105 | 28,366 | 28,998 | 0.007× |
| SGLang / Marlin (µs) | 61.4 | 116.7 | 152.6 | 206.9 | 537.6 | 745.5 | 1.0× |
| split-K v2, best earlier draft (µs) | 75.8 | 225.2 | 329.9 | 567.3 | 1,621.9 | 2,428.9 | 0.431× |
| **stream v1 (µs)** | **30.7** | 120.9 | 194.6 | 362.5 | 1,232.9 | 1,855.5 | **0.725×** |
| stream v1 speedup vs SGLang | **2.00×** | 0.92× | 0.76× | 0.59× | 0.43× | 0.41× | |

The SGLang and stream v1 times come from job 26491, split-K from job 26442, and the starter from
job 24601 (README).

- **The starter:** plain PyTorch. Every call decodes all 32 local experts' weights to bf16 and
  multiplies every token, routed or not, so it costs about 28 ms at any M.
- **SGLang:** the real baseline. It runs Marlin, a strong W4A16 GEMM, but surrounds it with about
  ten small kernels.
- **Stream v1:**
  - It already beat SGLang 2× at M=1 using only CUDA-core FP32 math, with no tensor cores.
  - It lost at larger M; that loss is what checkpoint 1 fixed.

## The shape of the problem, and why it calls for streaming

- **The cost is weight bytes:**
  - Each active local expert is about 28 MB of NVFP4 weights, and every one of them has to be
    read once per call.
  - The routes doing math on those weights are few: 2 at M=1 and 14 at M=8, against 9 experts.
  - So the judge's floor is weight bytes ÷ 8 TB/s at every size. The work is 3.5–44 FLOP per
    byte, against the GPU's 281-FLOP/byte balance point.
- **The goal that follows:** move each active expert's weights from HBM through the SMs exactly
  once, at as close to 8 TB/s as possible. Decode each weight once and apply it to every route
  that needs it, and avoid everything that is not that stream: extra launches, intermediate
  round trips through HBM, and idle gaps.
- **Why split-K fell short:** its five-launch design, with a routing kernel, two GEMMs, an
  activation kernel and a finalize kernel, ran into all of these:
  - FP32 partial sums written and re-read;
  - every thread spending instructions and registers on loading its own 16 bytes of weights;
  - an empty GPU between launches.

  Four drafts took it only from 0.214 to 0.431.

## What stream v1 does differently

1. **One contiguous 9 KB chunk per pipeline stage.**
   - `prepare` repacks each 32-row × 512-k block of codes plus its FP8 scales into one
     contiguous 9,216-byte chunk. This is lossless and keeps the same size.
   - One `cp.async.bulk` instruction from one thread moves a whole stage. The copy engine (TMA)
     does the work, not the warps' load instructions.
2. **A producer/consumer ring.**
   - One producer warp issues copies into an S-stage shared-memory ring (6–10 stages in v1),
     guarded by full/empty mbarriers.
   - Eight consumer warps decode and multiply.
   - Because the copies run S chunks ahead of the math, HBM latency hides behind compute, and the
     load path costs almost no issue slots. This is diagram 3 in `notes/diagrams/`.
3. **Routing done inside the GEMM.**
   - Each CTA builds the expert → routes table itself from `topk_ids`, which is a few KB. This
     replaces SGLang's routing kernels and `moe_align`, about 24 µs of kernel time per call at
     M=1 (torch profiler).
   - Work items are (active expert, 32-row tile, group of routes). Experts with no routes cost
     nothing, and a group of routes shares one decode of each weight.
4. **SiLU fused into the first GEMM.**
   - Each tile holds 16 gate rows and the matching 16 up rows, so the epilogue writes
     `a = bf16(silu(gate) · up)` directly.
   - This removes SGLang's `act_and_mul` kernel and the round trip of the 8192-wide
     intermediate through HBM.
5. **Three launches chained with PDL** (diagrams 1 and 2):
   - K1 calls `griddep_launch()` immediately, so K2's CTAs land on SMs while K1 drains.
   - K2 copies its first w2 stages before `griddep_wait()`, because weights don't depend on K1.
   - K1's producer warp prefetches w2 into L2 once it has nothing left to copy.
   - Measured, the prefetch and early loads help only at M=1 (32.8 → 30.7 µs), where the
     boundary is a large share of the call.

## Why it worked (Nsight Compute, GEMM 1, one call, cold L2)

| | split-K v2 | **stream v1** | Marlin (SGLang) |
|---|---|---|---|
| M=1 duration | 50.9 µs | **42.7 µs** | 63.2 µs |
| M=1 weight rate (required bytes ÷ time) | 1.11 TB/s | **1.33 TB/s** | 0.90 TB/s |
| M=8 duration | 214.2 µs | 163.7 µs | **141.3 µs** |
| M=8 warp instructions | 97.1 M | 76.8 M | **46.3 M** |
| M=8 issue slots used | 74% | 81% | 56% |
| M=8 tensor pipe busy | 0% | 0% | 12.7% |

- **Against split-K (same CUDA-core math):**
  - Stream v1 issues 21% fewer instructions for the same weights and reaches a higher DRAM rate,
    and the whole call drops from 5 launches to 3.
  - Several things changed at once: bulk copies replaced per-thread loads, the hardware
    `cvt.e2m1x2` decode replaced a table lookup, and launches were fused. So the instruction
    saving can't be pinned on any one of them from these runs.
- **Against SGLang at M=1:**
  - Marlin's GEMMs are latency-bound at this size: 42% issue, with `no_instruction` and `wait`
    as the top stalls.
  - About a third of SGLang's kernel time goes to the small kernels around them.
  - Stream v1's deep copy pipeline keeps more bytes in flight, its GEMMs are faster, and the
    surrounding kernels are gone. Together that gives 2.0×.
- **Against SGLang at M ≥ 8, where it loses:**
  - Each weight now feeds several routes, so the math grows with M, and stream v1 does it as FP32
    FMAs on CUDA cores.
  - It uses 81% of issue slots and runs 66% more instructions than Marlin, which uses tensor
    cores. It is issue-bound on arithmetic, not on memory.
  - The gap widens with M: 0.92× at M=8 and 0.41× at M=256.

## What it set up

The skeleton never changed after v1: the repacked chunks, the bulk-copy ring, routing inside the
GEMM, the fused SiLU and three PDL launches. Checkpoint 1 kept all of it and replaced only the
consumer math: `mma.sync` bf16 tensor cores with a Marlin-style decode. That took the score from
0.725 to 1.384. Checkpoint 2 then cut the decode instructions, for 1.495. Both remain issue-bound
rather than memory-bound, so the 8 TB/s goal from the problem's shape is still ahead.

Note: in stream v1's profile, DRAM-read totals for GEMM 1 include the w2 L2 prefetch: about
+28 MB at M=1 and +66 MB at M=8. The weight rates in the table therefore use the required bytes,
which are the same bytes Marlin's GEMM 1 reads.
