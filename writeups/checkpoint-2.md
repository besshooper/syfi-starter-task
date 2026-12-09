# Checkpoint 2: a cheaper bf16 decode from a smarter bit layout

Tag `checkpoint-2` · `submission.py` · score **1.495×** against SGLang's Marlin W4A16 baseline
(checkpoint 1: 1.384×). All 5 tests pass, with relative L2 ≈ 0.42% (unchanged). Timings are from
Slurm job 28550: 100 paired replays per size, cold L2, on one B200.

| M (tokens) | 1 | 8 | 16 | 32 | 128 | 256 |
|---|---|---|---|---|---|---|
| SGLang (µs) | 59.5 | 114.7 | 151.6 | 206.9 | 537.6 | 745.5 |
| checkpoint 1 (µs) | 28.7 | 92.2 | 131.1 | 189.4 | 382.8 | 523.3 |
| checkpoint 2 (µs) | 26.7 | 84.0 | 116.7 | 169.0 | 354.3 | 490.5 |
| speedup vs SGLang | 2.15× | 1.37× | 1.30× | 1.27× | 1.52× | 1.53× |
| speedup vs checkpoint 1 | 1.07× | 1.10× | 1.12× | 1.12× | 1.08× | 1.07× |
| checkpoint 2 / floor | 3.47× | 2.63× | 2.66× | 2.82× | 3.50× | 4.41× |

The checkpoint 1 times come from an earlier run (job 26505), and SGLang's own times move by a few
percent between runs, so read the "vs checkpoint 1" row as roughly ±5%.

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
  - **Cheaper slots:** for two of the four tensor-core registers, the sign and magnitude then come
    from the *same* shifted copy of the word, so one LOP3 with mask `SGN | MAG` places both.
  - **Cost:** a word decodes in 5 shifts plus 6 LOP3s.
  - **How it was found:** an exhaustive search over shift assignments
    (`experiments/stream/v3/layout_search.py`); none gets below 11 shifts plus LOP3s.
- **Still 4 bits per weight:** the weights stay NVFP4 and keep the same size. The scale handling
  and the exact-in-bf16 decode (`code × s × 2⁻⁸`, with 2⁸ folded into the global scale) are
  unchanged.
- **Start-up self-test:** `prepare` decodes every code in every slot under every FP8 scale through
  the same packing function the repack uses, and compares against the format's table.

## Why it is faster

Checkpoint 1 was limited by instruction issue, not memory:
- 52–64% of issue slots were used, mostly on decode;
- DRAM ran at a third of its bandwidth or less;
- the tensor pipe was busy 12–16% of the time.

Checkpoint 2 reads the same bytes with fewer instructions. Per 32-bit word of 8 weights:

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
- **Fewer registers:** the variant used at small M needs 66 per thread instead of 71–77.

## One profiler number (Nsight Compute, GEMM 1, M = 8, cold L2)

| | checkpoint 1 | checkpoint 2 |
|---|---|---|
| **warp instructions executed** | 42.0 M | **36.6 M** (−13%) |
| duration | 112.2 µs | 101.5 µs (−10%) |
| issue slots used | 64% | 64% |

The other GEMMs show the same pattern: at M=1 and 8, both GEMMs execute 12–13% fewer instructions
and run about 10% faster, while reading the same DRAM bytes. The issue rate is unchanged, so time
fell almost one-for-one with instructions, which is what an issue-bound kernel should do.

## What limits it now, and how far from the limit

The judge's floor is the active experts' weights read at 8 TB/s. Checkpoint 2 is **2.63–4.41×
above it**.

![Whole-call roofline: SGLang, checkpoint 1 and checkpoint 2 at M = 1–256](roofline-whole-call-ckpt2.png)

On the judge's own model, every size sits far left of the ridge (3.5–44 FLOP/byte against 281), so
HBM bandwidth is the roof, and the vertical gap to it is the time / floor ratio. Checkpoint 2
narrows that gap at every size, by 7–12%. The instruction view shows why the gap is still large.

![Instruction roofline: Marlin, checkpoint 1 and checkpoint 2 GEMMs at M = 1 and 8](roofline-instruction-ckpt2.png)

- **Still instruction-issue-bound:**
  - At M=8, 61–64% of issue slots are used.
  - The top stalls are still `not_selected` (warps ready but waiting for a slot) and
    `math_pipe_throttle` (the integer and HMUL2 pipes).
- **Far from the memory roof:**
  - Every GEMM needs 0.13–0.21 warp instructions per DRAM byte, against the 0.085 ridge.
  - To reach the HBM roof, a kernel would need roughly 35–60% fewer instructions per byte than
    today.
  - DRAM runs at 15–39% of peak, and the tensor pipe is busy only 13–18% of the time.
- **Little latency hiding:** only about 25% of warp slots are occupied (2 CTAs × 9 warps per SM).
- **M=1 is latency-bound:** each CTA gets about one work item, so the copy pipeline never fills,
  and GEMM 2's top stall is `long_scoreboard` (waiting on memory).
- **Next steps:**
  - the remaining decode cost is the 4 bf16 multiplies and the scale broadcast per word;
  - split-K at small M;
  - more independent work per warp, or more warps per SM.

## What I can and can't explain line by line

### Understand

### Don't understand yet