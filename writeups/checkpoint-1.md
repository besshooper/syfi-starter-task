# Checkpoint 1: a streaming NVFP4 kernel on bf16 tensor cores

Tag `checkpoint-1` · `submission.py` · score **1.384×** against SGLang's Marlin W4A16 baseline
(starter: 0.007×). All 5 tests pass, with relative L2 ≈ 0.42%. Timings are from Slurm job 26505:
100 paired replays per size, cold L2, on one B200.

| M (tokens) | 1 | 8 | 16 | 32 | 128 | 256 |
|---|---|---|---|---|---|---|
| SGLang (µs) | 61.4 | 116.7 | 153.6 | 206.9 | 536.6 | 743.4 |
| submission (µs) | 28.7 | 92.2 | 131.1 | 189.4 | 382.8 | 523.3 |
| speedup | 2.07× | 1.27× | 1.17× | 1.14× | 1.41× | 1.43× |
| submission / floor | 4.05× | 2.96× | 2.95× | 3.14× | 3.77× | 4.70× |

## What changed

The starter submission was replaced by one CUDA kernel file, so each call runs three launches.
SGLang runs about ten per call: routing preparation (elementwise kernels, `moe_align`), two Marlin
GEMMs, `act_and_mul`, and the norm + weighted sum.

1. **GEMM 1 (`w13`), SiLU fused.** Every CTA derives the routing itself from `topk_ids` (a
   deterministic count, sort and prefix sum in shared memory), so no routing kernels run first.
   The epilogue writes `bf16(silu(gate) · up)` directly.
2. **GEMM 2 (`w2`)** writes `y` in bf16.
3. **Finalize:** `y · (1 + w)`, RMS norm, the routing weight, and the sum over a token's 8 routes,
   with all 8 routes loaded together.

The kernels are chained with **programmatic dependent launch (PDL)**, so each launch's CTAs are
resident before the previous launch finishes.

**Inside a GEMM CTA:**
- `prepare` repacks the weights losslessly, at the same size. Each 32-row × 512-k block of codes and
  block scales becomes one contiguous 9 KB chunk, laid out so that each lane later reads its
  tensor-core operand with a single shared-memory load.
- One **producer warp** streams these chunks into a shared-memory ring with `cp.async.bulk` (the
  bulk-copy engine), signalling an mbarrier on completion. The token rows a chunk needs come with it.
- **Eight consumer warps** dequantise the weights and run `mma.sync.m16n8k16` (bf16 × bf16 → FP32).
  Weights are the 16-row operand and routes are the 8-wide operand.
- **Dequantisation** drops each E2M1 code's sign and exponent/mantissa bits straight into bf16 bit
  positions, then applies one `mul.bf16x2` by the block scale. `prepare` re-encodes each FP8 block
  scale as one byte b with bf16 value `0x7000 + (b << 4)`, so loading a scale costs 2 instructions.
  The dequantised weights are exact in bf16.
- **Overlap at the GEMM boundary:** during GEMM 1's tail, its producer warps prefetch GEMM 2's
  weights into L2. GEMM 2's producers start loading weights before PDL lets them read GEMM 1's
  output.

## Why it is faster

- **Fewer, overlapped launches.** About ten serialized kernels become three overlapped ones. This
  matters most at M=1, where the whole step is around 30 µs.
- **The weight stream never waits on the math.** Copies are issued asynchronously by a dedicated
  warp, several chunks ahead (3–5 stages), so HBM reads overlap the dequantisation.
- **Each weight byte crosses HBM once.** At M=8, GEMM 2 reads 94.5 MB, the same as Marlin.
  GEMM 1's 254 MB is Marlin's 190 MB plus about 64 MB of GEMM 2 weights prefetched into L2.
- **More of the SM is kept busy.** At M=1, Marlin's top stall is `no_instruction` and only 29–42%
  of issue slots are used. The submission uses 52–63%.

## One profiler number (Nsight Compute, GEMM 1, cold L2)

| | Marlin | submission |
|---|---|---|
| GEMM 1 duration, M = 8 | 141.3 µs | **112.2 µs** |
| GEMM 1 issue slots used, M = 1 | 42% | 63% |
| GEMM 2 duration, M = 8 | 86.5 µs | 65.9 µs |

## What limits it now, and how far from the limit

The judge's floor is memory-bound at every timed size: the active experts' weights read at
8 TB/s. The submission is **2.95–4.70× above it**.

![Whole-call roofline: starter, SGLang and checkpoint 1 at M = 1–256](roofline-whole-call.png)

On the judge's own model, all six sizes sit left of the ridge (3.5–44 FLOP/byte against a ridge of
281), so the limit is HBM bandwidth. The vertical gap to the HBM roof is the time / floor ratio in
the table above. The starter sits 250–3,900× below the roof because it decodes and multiplies every
expert for every token.

It is **instruction-issue-bound, not bandwidth-bound**:
- **Busy pipes:** at M=8, 62–65% of issue slots are used, and the top stalls are `not_selected` and
  `math_pipe_throttle` (the integer and HMUL2 pipes).
- **Idle tensor cores:** the tensor pipe is busy only 4–9% of the time.
- **The work is the dequantisation:** about 3.2 lane-instructions per weight, nearly all decode.
- **Little to hide latency with:** only about 25% of warp slots are occupied (2 CTAs × 9 warps
  per SM).
- **M=1 is latency-bound:** each CTA gets about one tile, so the copy pipeline never reaches
  steady state, and GEMM 2's top stall is `long_scoreboard`.

![Instruction roofline: Marlin's and checkpoint 1's GEMM kernels at M = 1 and 8](roofline-instruction.png)

Counting instructions instead of FLOPs shows why the HBM roof is out of reach. Every GEMM kernel,
Marlin's and ours, needs 0.15–0.28 warp instructions per DRAM byte, right of the 0.085 ridge, so
the instruction issue rate is the binding limit. Checkpoint 1 reaches 32–57% of the issue roof,
against Marlin's 24–50%.

Two caveats:
- Checkpoint 1's GEMM 1 bytes include about 64 MB of GEMM 2 weights prefetched into L2, which moves
  its points left.
- To reach the HBM roof, a kernel would need under 0.085 instructions per byte, about half of
  today's count, plus enough warps to keep issuing at full rate.

**Checkpoint 2 candidates:** cheaper decode, more warps per SM, and split-K at small M.

## What I can and can't explain line by line

I understand:
- the routing of tokens through expert blocks - topk_ids, topk_weights & how that factors into inference
- that preparing weights properly before inference executes ensures that memory layout is optimal & no index math is
required at runtime
- optimality of storing lower-precision e2m1 weights with scalars at block and expert level
- process of "expanding" weights by multiplying against scalars to get correct values
- actual mathematical steps (weight multiplication, SiLU)
- benefit of loading data into SM shared memory & operating on it there rather than writing back to HBM - i.e. why
a kernel would be memory-limited


I can't fully explain yet:
- why is the optimal configuration of weights the way that it is? i.e. what determines the tensor-core fragment layout?
- the marlin decode step where E2M1 bits are dropped into the bf16 bit pattern and operated on to get to the right value.
i.e. this paragraph from `submission.py`:
> Decode (Marlin's trick): an E2M1 code's sign and exponent/mantissa bits are masked and shifted
    straight into bf16 bit positions (2-4 integer ops per pair of weights), and one bf16x2 multiply
    by the block scale normalises and scales the pair. prepare() re-encodes each FP8 block scale as
    a byte b whose bf16 value is 0x7000 + (b << 4), so broadcasting a scale costs 2 instructions.
    The decoded weight, code * s * 2^-8, is exact in bf16; the 2^8 moves into the global scale.
- still getting used to CUDA syntax/patterns. I feel very confident about being able to explain the initial submission (the python code) and I can understand what the corresponding CUDA would look like, but my checkpoint 1 submission is definitely more complex. I can explain the kernel at a high level but am still working on my line-by-line understanding!