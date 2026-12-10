# Checkpoint 2: a cheaper bf16 decode from a smarter bit layout

Tag `checkpoint-2` · `submission.py` · score **1.495×** against SGLang's Marlin W4A16 baseline
(checkpoint 1: 1.384×). All 5 tests pass, with relative L2 ≈ 0.42% (unchanged). Timings are from
Slurm job 28550: 100 paired replays per size, cold L2, on one B200.

| M (tokens) | 1 | 8 | 16 | 32 | 128 | 256 |
|---|---|---|---|---|---|---|
| SGLang (µs) | 59.5 | 114.7 | 151.6 | 206.9 | 537.6 | 745.5 |
| checkpoint 1 (µs, job 26505) | 28.7 | 92.2 | 131.1 | 189.4 | 382.8 | 523.3 |
| checkpoint 2 (µs) | 26.7 | 84.0 | 116.7 | 169.0 | 354.3 | 490.5 |
| speedup vs SGLang | 2.15× | 1.37× | 1.30× | 1.27× | 1.52× | 1.53× |
| speedup vs checkpoint 1 (±5%, separate runs) | 1.07× | 1.10× | 1.12× | 1.12× | 1.08× | 1.07× |
| checkpoint 2 / floor | 3.47× | 2.63× | 2.66× | 2.82× | 3.50× | 4.41× |

## What changed

One idea: **store each 4-bit code's sign and magnitude bits apart, so the bf16 decode needs fewer
instructions.** Everything else is unchanged: the streaming pipeline, routing, fused SiLU,
finalize, bf16 activations and bf16 tensor cores.

- **Why the old layout cost what it did:**
  - Checkpoint 1 decodes like Marlin: each E2M1 code `[s e1 e0 m]` is a whole nibble. Its sign is
    moved to bf16 bit 15 and its magnitude to bits 8..6 (`(q << x & SGN) | (q >> y & MAG)`).
  - A LOP3 accepts only one immediate constant, so applying two different masks takes two LOP3s,
    and the sign and magnitude each need their own shift.
  - Compiled, that is about 8 shifts and 8.5 LOP3s per 32-bit word of 8 weights.
- **The new layout:** `prepare` may store weights in any lossless layout, so it now packs each
  16-bit half of a word as four 3-bit magnitudes in bits 0–11 and four sign bits in bits 12–15.
  - For two of the four tensor-core registers, the sign and magnitude then come from the *same*
    shifted copy of the word, so one LOP3 with mask `SGN | MAG` places both.
  - A word decodes in 5 shifts plus 6 LOP3s, the minimum found by an exhaustive search
    (`experiments/stream/v3/layout_search.py`).
- **Still 4 bits per weight:** the weights stay NVFP4 and keep the same size. The scale handling
  and the exact-in-bf16 decode (`code × s × 2⁻⁸`, with 2⁸ folded into the global scale) are
  unchanged.

## Why it is faster

Checkpoint 1 spent most of its issue slots on decode, while DRAM ran at a third of its bandwidth or
less. Checkpoint 2 reads the same bytes with fewer instructions. Per 32-bit word of 8 weights:

| | checkpoint 1 (whole nibbles) | checkpoint 2 (sign and magnitude apart) |
|---|---|---|
| place sign + magnitude bits | ~8 shifts + ~8.5 LOP3 (compiled) | 5 shifts + 6 LOP3 |
| apply block scale | 4 multiplies (HMUL2) | 4 multiplies (HMUL2) |
| broadcast the scale | PRMT + IMAD | PRMT + IMAD |

- **Fewer instructions per weight:** the compiled decode-plus-MMA loop drops from **3.22 to 2.70**
  (−16%).
- **Microbenchmark:** at the kernel's occupancy (16 warps/SM), the loop processes **1.17×** as many
  weights per SM per ns: 54.1 → 63.5 (`experiments/stream/v3/decode_bench.cu`, job 28548). The new
  layout decodes all 524,288 test codes exactly.

## One profiler number (Nsight Compute, GEMM 1, M = 8, cold L2, ncu's locked clock)

| | checkpoint 1 | checkpoint 2 |
|---|---|---|
| **warp instructions executed** | 42.0 M | **36.6 M** (−13%) |
| duration | 112.2 µs | 101.5 µs (−10%) |
| issue slots used | 64% | 64% |

Every GEMM at M=1 and 8 shows the same pattern: 12–13% fewer instructions, the same DRAM bytes, the
same issue rate, and about 10% less time.

## What limits it now, and how far from the limit

The judge's floor is the active experts' weights read at 8 TB/s. Checkpoint 2 is **2.63–4.41×
above it**.

![Whole-call roofline: SGLang, checkpoint 1 and checkpoint 2 at M = 1–256](roofline-whole-call-ckpt2.png)

Every size sits far left of the judge's ridge (3.5–44 FLOP/byte against 281), so HBM bandwidth is
the roof, and the vertical gap to it is the time / floor ratio. Checkpoint 2 narrows that gap at
every size, by 7–12%.

To see why the gap is still large, I profiled at the clock the judge runs at
(`--clock-control none`, job 28683: SMs at 1.6–1.9 GHz, M = 1, 8, 128, 256). There the ridge
between issue-bound and memory-bound is about **0.14 instructions per byte**. ncu's default locked
clock (~1.1 GHz) puts it at 0.085 and overstates the instruction problem.

![Instruction roofline at boost clock: checkpoint 2 GEMMs at M = 1, 8, 128, 256](roofline-instruction-boost-ckpt2.png)

- **Nothing is saturated:** issue slots are 48–62% used while the SMs are active, the integer ALU
  pipe is 45–59% busy, the tensor pipe 13–30%, and weights stream at 1.5–3.0 TB/s (20–40% of HBM).
- **Instruction count matters mainly at large M:**
  - At M=1 and 8, GEMM 1 is at the ridge (0.14–0.15 instructions per byte) and GEMM 2 is at 0.20.
  - At M=128 and 256, the GEMMs need 0.22–0.30, so they would need about 40–55% fewer
    instructions per byte to reach the HBM roof.
- **The main limit is latency hiding:**
  - Only about 25% of warp slots are occupied: 2 CTAs × 9 warps per SM, about 4.5 warps per
    scheduler. That is often too few ready warps to fill an issue slot or keep enough loads in
    flight.
  - At M=256 the top stall is `long_scoreboard` (waiting on memory), with a copy ring only 3
    stages deep.
  - At M=1, each CTA gets about one work item, so the copy pipeline never fills.
- **Next steps:** more warps per SM or more independent work per warp, then a deeper ring at
  large M.

## What I can and can't explain line by line

### Understand
* optimized weight layout minimizes instructions needed per weight, ensures that we can get closer to 8 TB/s HBM streaming target


### Working on understanding
* exact shift + LOP3 instruction sequence that decodes weights