r"""NVFP4 MoE expert block: a weight-streaming kernel on bf16 tensor cores.

WHY THIS SHAPE
For M <= 256 tokens the step is memory-bound in principle: every active local expert's ~28 MB of
4-bit weights must cross HBM once, while the arithmetic per weight byte is tiny (3.5-44 FLOP/B,
far left of the B200's ~281 FLOP/B ridge). So the design goal is to read each weight byte exactly
once, keep HBM busy the whole time, and make the per-weight work (decode + multiply) cheap enough
not to become the bottleneck itself.

THREE LAUNCHES PER CALL (SGLang runs about ten), chained with programmatic dependent launch (PDL)
  K1  gemm<W13>  a = bf16(silu(x @ W_gate^T) * (x @ W_up^T)) per route. SiLU is fused into the
                 epilogue, so the gate/up result never makes a round trip through HBM.
  K2  gemm<W2>   y = bf16(a @ W2^T) per route.
  K3  finalize   out[t] = sum over t's routes of  g * rmsnorm(y * (1 + post_norm_w)).
  Every GEMM CTA derives the routing itself from topk_ids, so no routing/sorting kernels run first.
  PDL lets each launch's CTAs get onto the SMs while the previous launch drains, hiding launch
  latency (which matters most at M = 1, where the whole step is ~30 us).

INSIDE A GEMM CTA: 1 producer warp + 8 consumer warps
  * prepare() repacks the weights (lossless, same size) so one 32-row x 512-k block of codes and
    scales is a single contiguous 9 KB chunk, laid out so each lane later needs exactly one
    shared-memory load for its tensor-core operand.
  * The producer warp streams chunks into an S-stage shared-memory ring with cp.async.bulk (the
    bulk-copy / TMA engine), tracked by mbarriers. One thread issues a 9 KB copy; no registers or
    load instructions are spent on moving weights, and the copies run S chunks ahead of the math,
    so HBM latency is hidden behind compute.
  * The consumer warps decode weights to bf16 and run mma.sync.m16n8k16 (bf16 x bf16 -> fp32).
    Weights are the 16-row A operand and routes the 8-wide B operand, so a group of up to 8*NT
    routes shares one decode of every weight. Activations stay bf16, as in SGLang.
  * Decode (Marlin's trick): an E2M1 code's sign and exponent/mantissa bits are masked and shifted
    straight into bf16 bit positions, and one bf16x2 multiply by the block scale normalises and
    scales the pair. prepare() re-encodes each FP8 block scale as a byte b whose bf16 value is
    0x7000 + (b << 4), so broadcasting a scale costs 2 instructions. The decoded weight,
    code * s * 2^-8, is exact in bf16; the 2^8 moves into the global scale.
  * Bit layout (checkpoint 2): prepare() stores each code's sign and magnitude bits apart, at
    positions found by exhaustive search (experiments/stream/v3/layout_search.py), so a word of 8
    codes decodes in 5 shifts + 6 LOP3 instead of ~8 + ~8.5 with whole nibbles. Same 4 bits per
    weight, lossless. Compiled loop: 2.70 instead of 3.22 instructions per weight; 1.17x the
    decode + MMA throughput (experiments/stream/v3/decode_bench.cu).
  * Overlap across the K1 -> K2 boundary: once K1's producers have no more copies to issue, they
    prefetch K2's first weights into L2; K2's producers start loading weights into shared memory
    before PDL lets them read K1's output.

WHAT LIMITS IT NOW: instruction issue (the integer decode), not HBM bandwidth. See
writeups/checkpoint-1.md.

Repacked weight layout per (expert, tile, 512-k chunk), 9216 bytes:
  codes  [warp 8][row-block 2][lane 32][k16-step 4] u32 = the lane's 8 A-fragment codes.
         Within a u32, half h (bits 16h..16h+15) holds A-fragment slot (f, h) for f = 0..3:
         magnitude (code & 7) at bits 3f..3f+2 of the half, sign at bit 13, 12, 15, 14 (f = 0..3).
  scales [warp 8][group 8][row-block 2][k16-step 4][row-half 2] bytes
"""

from __future__ import annotations

import os
from typing import Any

import torch

# Experiment switches (defaults are what the judge runs).
# Bit 0: L2 prefetch of w2 from K1.  Bit 1: K2 loads weights before waiting on K1.
PREFETCH_MODE = int(os.environ.get("STREAM_PREFETCH", "3"))
# Cap on the w2 prefetch: prefetching more than L2 can hold would evict K1's own data and the
# earlier prefetched lines before K2 reads them.
PREFETCH_MB = int(os.environ.get("STREAM_PF_MB", "64"))
NT_OVERRIDE = int(os.environ.get("STREAM_NT", "0"))

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
MAX_M = 512


def _n_tiles(m: int) -> int:
    """NT: 8-route MMA column tiles per work item, i.e. a work item covers up to 8*NT routes.

    Each weight is decoded once per work item, so NT should cover an expert's routes in one
    item: routes per local expert average M / 32 (more for the busiest experts under skewed
    routing). Larger NT costs shared memory (activation rows per stage) and registers, so fewer
    pipeline stages / CTAs fit. Measured (job 26503, M = 64-256): NT=2 matched or beat NT=1, and
    NT=4 was slower at every size because only one CTA fits per SM. Chosen from M only, never from
    the routing itself, to stay CUDA-graph safe.
    """
    if NT_OVERRIDE:
        return NT_OVERRIDE
    if m <= 64:
        return 1
    if m <= 256:
        return 2
    return 4


_CPP = r"""
void init_kernels();
at::Tensor decode_test(at::Tensor q, at::Tensor sb);
at::Tensor moe_forward(at::Tensor x, at::Tensor ids, at::Tensor tw,
                       at::Tensor w13p, at::Tensor gs13, at::Tensor w2p, at::Tensor gs2,
                       at::Tensor norm_w, int64_t expert_offset, int64_t nt,
                       int64_t pf_mode, int64_t pf_bytes, double eps);
"""

_CUDA = r"""
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <stdint.h>

constexpr int NUM_LOCAL = 32;
constexpr int TOP_K = 8;
constexpr int HIDDEN = 4096;
constexpr int INTER = 4096;
constexpr int KDIM = 4096;                       // K of both projections
// Work decomposition. A work item = (local expert, 32-row tile, group of up to 8*NT routes) over
// the full K = 4096. Small tiles give many items (8192/32 = 256 w13 tiles per expert), so even at
// M = 1, with 1-2 active experts, there is enough work to spread over all 148 SMs.
constexpr int KC = 512;                          // K per pipeline chunk
constexpr int NCHUNK = KDIM / KC;                // 8
constexpr int TILE_ROWS = 32;
constexpr int CODE_BYTES = TILE_ROWS * KC / 2;   // 8192
constexpr int SF_BYTES = TILE_ROWS * KC / 16;    // 1024
constexpr int WCHUNK = CODE_BYTES + SF_BYTES;    // 9216: one weight stage, moved by ONE bulk copy
constexpr int XROW = KC * 2;                     // 1024: one route's activations per chunk
// Activation rows sit 1040 B apart, not 1024: with a 1024 B stride the 8 rows one ldmatrix reads
// all start on the same shared-memory bank and the load serialises 8 ways. The 16 B pad puts each
// row on a different bank group.
constexpr int XROWP = XROW + 16;
constexpr int CWARPS = 8;                        // consumer warps (math)
constexpr int CTHREADS = CWARPS * 32;
constexpr int THREADS = CTHREADS + 32;           // + 1 producer warp (copies only)
constexpr int T13 = 2 * INTER / TILE_ROWS;       // 256 tiles of w13
constexpr int T2 = HIDDEN / TILE_ROWS;           // 128 tiles of w2
constexpr long long W2_EXPERT_BYTES = (long long)T2 * NCHUNK * WCHUNK;
constexpr int MAX_M = 512;                       // bounded by K1's per-CTA route list in smem
constexpr int MAX_DYN_SMEM = 232448 - 2048;      // 227 KiB minus room for static smem
// Row stride (floats) of the cross-warp reduction buffer. 36 = 32 + 4 makes both the MMA-fragment
// writes and the row-wise reads bank-conflict-free (bank = 4 * route + row covers 0..31 once).
constexpr int RED_LD = 36;

// ------------------------------------------------------------------------------------------------
// PTX helpers: mbarrier, bulk async copy (TMA without a tensor map), L2 prefetch, PDL.
//
// mbarrier: a shared-memory barrier object that can count both thread arrivals and bytes landed
//   by asynchronous copies ("transaction bytes"). The pipeline uses two per stage:
//   full[s]  - the producer arrives once and declares the bytes it expects (expect_tx); the copy
//              engine counts them down as data lands. Consumers wait until the stage is full.
//   empty[s] - each consumer warp arrives once when done with the stage; the producer waits for
//              all 8 before overwriting it.
//   Waiting is by phase parity, so the same barrier is reused on every lap around the ring.
// cp.async.bulk: one thread hands a contiguous copy (here 9 KB of weights, or one activation row)
//   to the bulk-copy engine. Unlike per-thread loads it costs no registers and ~1 instruction per
//   copy, which keeps the producer warp nearly idle and leaves the issue slots to the math.
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
    const uint32_t a = smem_u32(bar);
    uint32_t done;
    do {
        asm volatile("{\n .reg .pred p;\n"
                     " mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                     " selp.u32 %0, 1, 0, p;\n}"
                     : "=r"(done) : "r"(a), "r"(parity) : "memory");
    } while (!done);
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// Asks the memory system to pull a range into L2 without bringing it into the SM. Used to start
// reading K2's weights from HBM while K1 is still finishing, when HBM would otherwise idle.
__device__ __forceinline__ void prefetch_l2(const void* src, uint32_t bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
// Programmatic dependent launch (PDL). launch_dependents: "the next kernel in the stream may start
// launching its CTAs now". wait: "block until the previous kernel has completed and its memory
// writes are visible". Code before wait (setup, routing, weight loads that don't depend on the
// previous kernel) overlaps with the previous kernel's tail instead of starting after it.
__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
// Named barrier 1 over the 256 consumer threads only (__syncthreads would also wait for the
// producer warp, which has already exited its loop).
__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1, %0;" :: "n"(CTHREADS) : "memory"); }

// ldmatrix: each lane passes one row address; the warp gets four 8x8 bf16 matrices back already
// arranged in the register layout mma.sync expects for its B operand (4 instructions -> 1).
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
// One warp-wide tensor-core op: D[16x8] += A[16x16] * B[16x8], bf16 inputs, fp32 accumulate.
// 2,048 multiply-adds in one instruction; on CUDA cores this would be 2,048 FFMA lane-ops. This
// is what removed the per-route FMA cost: the math is no longer what limits the kernel.
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

// ------------------------------------------------------------------------------------------------
// Dequantisation. This is the kernel's hot loop: it runs once per weight per work item, and it,
// not HBM, is what limits the kernel today. Every instruction here was chosen to be cheap.
//
// The B200 has no instruction that converts FP4 or FP8 straight to bf16, and going through
// FP16 -> FP32 -> bf16 would cost ~4 instructions per pair. Instead the bits are placed by hand:
//
// Broadcast scale: byte k of word -> bf16x2 {S, S}, S = 0x7000 + (b << 4) = s * 2^118.
//   prepare() stored the FP8 scale s as b = (5-bit exponent field f, 3-bit mantissa), chosen so
//   that shifting b into a bf16's exponent/mantissa bits and adding 0x7000 (exponent 224) yields
//   s * 2^118 exactly. PRMT copies byte k into both 16-bit halves; IMAD does the shift and add.
//   2 instructions for a scale both halves of the bf16x2 multiply can use.
template <int K>
__device__ __forceinline__ uint32_t scale_bc(uint32_t word) {
    uint32_t x;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(x) : "r"(word), "n"(0x4040 | K | (K << 8)));
    return x * 16u + 0x70007000u;
}
// 8 E2M1 codes -> A fragment a[0..3]. a0, a2 hold row g (scale sg), a1, a3 row g + 8 (scale sg8);
// the low half of each is the even k, the high half the odd k.
//
// A code's 3 magnitude bits [e1 e0 m] go to bf16 bits 8..6 (the two lowest exponent bits and the
// top mantissa bit) and its sign to bit 15, giving a bf16 whose value is exactly code * 2^-126 (a
// bf16 subnormal for the 0.5 code). The multiply by S = s * 2^118 then both rescales by 2^126 and
// applies the block scale: result code * s * 2^-8, exact in bf16 (<= 6 significant bits). The 2^8
// is folded into the per-expert FP32 global scale in prepare().
//
// Why this bit layout: a LOP3 takes only one immediate, so (x & SGN) | (y & MAG) costs 2 LOP3
// whenever sign and magnitude come from differently shifted copies of q. prepare() stores, in each
// 16-bit half, the four magnitudes in bits 0..11 (slot f at 3f) and the four signs in bits 12..15
// (slot 0 -> 13, 1 -> 12, 2 -> 15, 3 -> 14). Then slots 1 and 2 get sign and magnitude from the
// same copy (q << 3, and q itself: 1 LOP3 each with mask SGN | MAG), and slots 0 and 3 need 2 LOP3:
// 5 shifts + 6 LOP3 per 8 weights. With whole nibbles (checkpoint 1) it was ~8 shifts + ~8.5 LOP3.
// The layout came from an exhaustive search over shift assignments (layout_search.py).
__device__ __forceinline__ void dequant(uint32_t q, uint32_t sg, uint32_t sg8, uint32_t (&a)[4]) {
    constexpr uint32_t SGN = 0x80008000u, MAG = 0x01C001C0u;
    a[0] = mul_bf16x2(((q << 2) & SGN) | ((q << 6) & MAG), sg);    // mag bits 0-2,  sign 13
    a[1] = mul_bf16x2((q << 3) & (SGN | MAG), sg8);                // mag bits 3-5,  sign 12
    a[2] = mul_bf16x2(q & (SGN | MAG), sg);                        // mag bits 6-8,  sign 15
    a[3] = mul_bf16x2(((q << 1) & SGN) | ((q >> 3) & MAG), sg8);   // mag bits 9-11, sign 14
}

// ------------------------------------------------------------------------------------------------
// Routing, computed by every CTA from topk_ids. Route r of local expert e is
// r = off[e] + rank of the token among the tokens routed to e; experts ordered by count.
//
// Why every CTA recomputes it: SGLang runs several small kernels (compare/index/fill elementwise
// ops, moe_align) before its first GEMM, each a launch on the critical path. Here each CTA reads
// topk_ids (M x 8 ints, a few KB) and builds the same table in shared memory with warp ballots
// and prefix sums; in K2 this overlaps with K1's tail through PDL. The numbering is deterministic,
// so K1, K2 and finalize agree on it without communicating; only CTA 0 of K1 writes route_of
// (token slot -> route) to global memory for finalize.
// Why experts are ordered by route count, largest first: big experts have the most work items,
// so scheduling them first evens out the tail; and K1's w2 prefetch uses the same order, so the
// weights K2 reads first are the ones already in L2.
struct RouteSmem {
    int cnt[NUM_LOCAL];
    int off[NUM_LOCAL];
    int order[NUM_LOCAL];        // rank -> local expert
    int gtmp[NUM_LOCAL];
    int gpref[NUM_LOCAL + 1];    // prefix of route groups, in rank order
};

__device__ __forceinline__ void load_ids(const int* __restrict__ ids, int t, int M, int (&id)[TOP_K]) {
    if (t < M) {
        const int4 a = reinterpret_cast<const int4*>(ids + t * TOP_K)[0];
        const int4 b = reinterpret_cast<const int4*>(ids + t * TOP_K)[1];
        id[0] = a.x; id[1] = a.y; id[2] = a.z; id[3] = a.w;
        id[4] = b.x; id[5] = b.y; id[6] = b.z; id[7] = b.w;
    } else {
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) id[k] = -1;
    }
}

// All threads must call. rtok (smem) and route_of (global) may be null.
__device__ void compute_routing(const int* __restrict__ ids, int M, int eoff, int tt,
                                RouteSmem& rs, int* rtok, int* __restrict__ route_of) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (warp < CWARPS) {                                   // warp w owns experts w, w+8, w+16, w+24
        int cnt[4] = {0, 0, 0, 0};
        for (int base = 0; base < M; base += 32) {
            int id[TOP_K];
            load_ids(ids, base + lane, M, id);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int ge = eoff + warp + CWARPS * i;
                bool hit = false;
                #pragma unroll
                for (int k = 0; k < TOP_K; ++k) hit |= (id[k] == ge);
                cnt[i] += __popc(__ballot_sync(0xffffffffu, hit));
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) rs.cnt[warp + CWARPS * i] = cnt[i];
        }
    }
    __syncthreads();
    if (warp == 0) {
        const int c = rs.cnt[lane];
        int rank = 0;
        for (int e = 0; e < NUM_LOCAL; ++e) {
            const int ce = rs.cnt[e];
            rank += (ce > c) || (ce == c && e < lane);
        }
        int inc = c;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += v;
        }
        rs.off[lane] = inc - c;
        rs.order[rank] = lane;
        rs.gtmp[rank] = (c + tt - 1) / tt;
        __syncwarp();
        const int g = rs.gtmp[lane];
        inc = g;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += v;
        }
        rs.gpref[lane] = inc - g;
        if (lane == 31) rs.gpref[NUM_LOCAL] = inc;
    }
    __syncthreads();
    if (rtok != nullptr && warp < CWARPS) {
        int run[4] = {0, 0, 0, 0};
        for (int base = 0; base < M; base += 32) {
            const int t = base + lane;
            int id[TOP_K];
            load_ids(ids, t, M, id);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int e = warp + CWARPS * i;
                const int ge = eoff + e;
                int slot = -1;
                #pragma unroll
                for (int k = 0; k < TOP_K; ++k) if (id[k] == ge) slot = k;
                const unsigned mask = __ballot_sync(0xffffffffu, slot >= 0);
                if (slot >= 0) {
                    const int pos = rs.off[e] + run[i] + __popc(mask & ((1u << lane) - 1u));
                    rtok[pos] = t;
                    if (route_of != nullptr) route_of[t * TOP_K + slot] = pos;
                }
                run[i] += __popc(mask);
            }
            if (route_of != nullptr && warp == 0 && t < M) {
                #pragma unroll
                for (int k = 0; k < TOP_K; ++k)
                    if (static_cast<unsigned>(id[k] - eoff) >= static_cast<unsigned>(NUM_LOCAL))
                        route_of[t * TOP_K + k] = -1;
            }
        }
    }
    __syncthreads();
}

struct Item { int e, tile, nr, rbase; };

// Item order: expert (largest first), then tile, then route group fastest.
// Items are dealt round-robin to the persistent CTAs (item = blockIdx.x, + gridDim.x, ...). With
// route groups varying fastest, the CTAs that need the same weight tile (an expert with more than
// 8*NT routes) run at the same time, so the tile is read from HBM once and served to the others
// from L2.
__device__ __forceinline__ Item decode_item(int item, const RouteSmem& rs, int T, int tt) {
    int j = 0;
    while (item >= T * rs.gpref[j + 1]) ++j;
    const int local = item - T * rs.gpref[j];
    const int gj = rs.gpref[j + 1] - rs.gpref[j];
    const int g = local % gj;
    Item it;
    it.e = rs.order[j];
    it.tile = local / gj;
    it.nr = min(tt, rs.cnt[it.e] - g * tt);
    it.rbase = rs.off[it.e] + g * tt;
    return it;
}

// ------------------------------------------------------------------------------------------------
// One pipeline stage: 32 rows x 512 k of weights and up to 8*NT routes x 512 k of activations.
// Warp w handles k16 steps 4w..4w+3 of the chunk for both 16-row blocks.
//
// Why split K across warps rather than rows: a 32-row tile is only two 16-row MMA blocks, too few
// for 8 warps. Splitting K gives every warp the same amount of decode work on every chunk, and
// all 8 warps finish with a stage at about the same time, so it is freed quickly for the next
// copy. The price is one cross-warp reduction in shared memory per work item (8 chunks), which
// is small next to the decode work.
// Per chunk a lane does: 2 x LDS.128 (its 64 codes), 1 x LDS.128 (its 16 scale bytes, shared
// by the 4 lanes of a row group), 2*NT x ldmatrix (activations), then 8 x (decode + NT mma).
template <int NT>
__device__ __forceinline__ void consume_chunk(const uint8_t* st, int warp, int lane,
                                              float (&acc)[2][NT][4]) {
    const uint4* cw = reinterpret_cast<const uint4*>(st) + warp * 64 + lane;
    const uint4 q0 = cw[0], q1 = cw[32];
    const uint4 sc = *reinterpret_cast<const uint4*>(st + CODE_BYTES + (warp * 8 + (lane >> 2)) * 16);
    const uint8_t* xs = st + WCHUNK;
    uint32_t b[NT][4][2];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt)
        #pragma unroll
        for (int pr = 0; pr < 2; ++pr)
            ldmatrix_x4(b[nt][2 * pr][0], b[nt][2 * pr][1], b[nt][2 * pr + 1][0], b[nt][2 * pr + 1][1],
                        xs + (nt * 8 + (lane & 7)) * XROWP + (warp * 64 + pr * 32 + (lane >> 3) * 8) * 2);
    #pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
        const uint4 qq = rb ? q1 : q0;
        const uint32_t qv[4] = {qq.x, qq.y, qq.z, qq.w};
        const uint32_t sw[2] = {rb ? sc.z : sc.x, rb ? sc.w : sc.y};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t w = sw[ks >> 1];
            const uint32_t sg = (ks & 1) ? scale_bc<2>(w) : scale_bc<0>(w);
            const uint32_t sg8 = (ks & 1) ? scale_bc<3>(w) : scale_bc<1>(w);
            uint32_t a[4];
            dequant(qv[ks], sg, sg8, a);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[rb][nt], a, b[nt][ks][0], b[nt][ks][1]);
        }
    }
}

template <int NT, int S, bool W13, int MINB>
__global__ void __launch_bounds__(THREADS, MINB)
gemm_kernel(const int* __restrict__ ids, int M, int eoff,
            const uint8_t* __restrict__ W, const float* __restrict__ gs,
            const __nv_bfloat16* __restrict__ act,       // W13: hidden_states; W2: a
            __nv_bfloat16* __restrict__ out,             // W13: a; W2: y (both bf16)
            int* __restrict__ route_of,                  // W13: written by CTA 0
            const uint8_t* __restrict__ w2_pf, long long pf_bytes,   // W13: L2 prefetch of w2
            int early) {                                 // W2: load weights before the PDL wait
    constexpr int TT = 8 * NT;
    constexpr int STAGE = WCHUNK + TT * XROWP;
    constexpr int T = W13 ? T13 : T2;
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ __align__(8) uint64_t full_bar[S];
    __shared__ __align__(8) uint64_t empty_bar[S];
    __shared__ RouteSmem rs;

    // Let the next kernel launch immediately. Its CTAs then sit on SMs as ours retire and run
    // their own setup (barriers, routing, early weight loads) before waiting on us.
    griddep_launch();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (threadIdx.x == 0) {
        for (int s = 0; s < S; ++s) { mbar_init(&full_bar[s], 1); mbar_init(&empty_bar[s], CWARPS); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    float* red = reinterpret_cast<float*>(smem + S * STAGE);          // [warp][TT][RED_LD]
    int* rtok = W13 ? reinterpret_cast<int*>(smem + S * STAGE + CWARPS * TT * RED_LD * 4) : nullptr;
    compute_routing(ids, M, eoff, TT, rs, rtok, (W13 && blockIdx.x == 0) ? route_of : nullptr);
    const int n_items = T * rs.gpref[NUM_LOCAL];

    if (warp == CWARPS) {
        // ---------------- producer warp ----------------
        // A dedicated warp only issues copies, so copies never wait behind math and the ring stays
        // S stages ahead of the consumers. For each chunk: wait until the stage is free, declare
        // the bytes coming (weights + nr activation rows), then issue one 9 KB weight copy (lane
        // 0) and one 1 KB row copy per route (lane r copies route r's row).
        //
        // K2 with `early`: K2's weights don't depend on K1, only its activations (`a`) do. So the
        // first S stages get their weight copies issued BEFORE griddep_wait, while K1 is still
        // running; the matching activation rows are issued once K1 has finished.
        bool waited = W13 || !early;
        if (!W13 && !early) griddep_wait();
        auto issue_x = [&](int it_idx, const Item& I) {
            const int s = it_idx % S, c = it_idx % NCHUNK;
            if (lane < I.nr) {
                const int row = W13 ? rtok[I.rbase + lane] : I.rbase + lane;
                bulk_g2s(smem + s * STAGE + WCHUNK + lane * XROWP,
                         act + (size_t)row * KDIM + c * KC, XROW, &full_bar[s]);
            }
        };
        int it = 0;
        for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
            const Item I = decode_item(item, rs, T, TT);
            const uint8_t* wsrc = W + ((size_t)(eoff + I.e) * T + I.tile) * NCHUNK * WCHUNK;
            for (int c = 0; c < NCHUNK; ++c, ++it) {
                const int s = it % S;
                if (!waited && it >= S) {
                    // Stages 0..S-1 hold weights only; their activations come from K1.
                    griddep_wait();
                    for (int j = 0; j < S; ++j) {
                        const int item_j = blockIdx.x + (j / NCHUNK) * gridDim.x;
                        issue_x(j, decode_item(item_j, rs, T, TT));
                    }
                    waited = true;
                }
                if (lane == 0) {
                    mbar_wait(&empty_bar[s], ((it / S) & 1) ^ 1);
                    mbar_arrive_expect_tx(&full_bar[s], WCHUNK + I.nr * XROW);
                    bulk_g2s(smem + s * STAGE, wsrc + c * WCHUNK, WCHUNK, &full_bar[s]);
                }
                __syncwarp();
                if (waited) issue_x(it, I);
            }
        }
        if (!waited) {
            griddep_wait();
            for (int j = 0; j < it; ++j) {
                const int item_j = blockIdx.x + (j / NCHUNK) * gridDim.x;
                issue_x(j, decode_item(item_j, rs, T, TT));
            }
        }
        if (W13 && pf_bytes > 0) {
            // K1's tail: this CTA has issued all its copies, but its consumers (and other CTAs)
            // are still computing, so HBM would go quiet. Use that time to pull the w2 tiles K2
            // will read first (same expert order) into L2. K2 then gets them at L2 speed.
            // Measured on an earlier CUDA-core version of this pipeline: the prefetch and K2's early
            // weight loads together saved ~2 us at M = 1 (32.8 -> 30.7 us), and nothing measurable
            // at larger M, where HBM is rarely idle.
            int n_act = 0;
            for (int j = 0; j < NUM_LOCAL; ++j) n_act += rs.cnt[rs.order[j]] > 0;
            const long long total = min(pf_bytes, (long long)n_act * W2_EXPERT_BYTES);
            constexpr long long PIECE = 32768;
            const long long n_pieces = (total + PIECE - 1) / PIECE;
            for (long long p = blockIdx.x + (long long)lane * gridDim.x; p < n_pieces;
                 p += 32LL * gridDim.x) {
                const long long off = p * PIECE;
                const int j = static_cast<int>(off / W2_EXPERT_BYTES);
                const long long within = off - (long long)j * W2_EXPERT_BYTES;
                const long long bytes = min(PIECE, min(W2_EXPERT_BYTES - within, total - off));
                prefetch_l2(w2_pf + (size_t)(eoff + rs.order[j]) * W2_EXPERT_BYTES + within,
                            static_cast<uint32_t>(bytes));
            }
        }
        return;
    }

    // ---------------- consumer warps ----------------
    // For each work item: accumulate over the 8 chunks in registers (fp32 MMA accumulators), then
    // reduce across warps and run the fused epilogue. Each warp releases a stage (empty barrier)
    // right after its chunk's math; once all 8 have, the producer refills it while the warps work
    // on the next stages.
    const int g = lane >> 2, tq = lane & 3;
    int it = 0;
    for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
        const Item I = decode_item(item, rs, T, TT);
        float acc[2][NT][4];
        #pragma unroll
        for (int rb = 0; rb < 2; ++rb)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[rb][nt][i] = 0.f;
        for (int c = 0; c < NCHUNK; ++c, ++it) {
            const int s = it % S;
            mbar_wait(&full_bar[s], (it / S) & 1);
            consume_chunk<NT>(smem + s * STAGE, warp, lane, acc);
            __syncwarp();
            if (lane == 0) mbar_arrive(&empty_bar[s]);
        }
        // Cross-warp K reduction: red[warp][route n][row], rows 0..31 of the tile.
        #pragma unroll
        for (int rb = 0; rb < 2; ++rb)
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                float* r0 = red + (warp * TT + nt * 8 + 2 * tq) * RED_LD + rb * 16 + g;
                r0[0] = acc[rb][nt][0];
                r0[RED_LD] = acc[rb][nt][1];
                r0[8] = acc[rb][nt][2];
                r0[RED_LD + 8] = acc[rb][nt][3];
            }
        consumer_sync();
        const float gsc = gs[eoff + I.e];
        if (W13) {
            // rows 0..15: gate rows 16*tile + r; rows 16..31: the matching up rows.
            // prepare() put each gate row and its up row in the same tile, so SiLU(gate) * up is
            // computed right here. SGLang writes gate/up to HBM, then reads them back in a separate
            // silu_and_mul kernel; fusing saves that round trip and a launch.
            for (int o = threadIdx.x; o < 16 * TT; o += CTHREADS) {
                const int r = o & 15, n = o >> 4;
                if (n < I.nr) {
                    float gv = 0.f, uv = 0.f;
                    #pragma unroll
                    for (int w = 0; w < CWARPS; ++w) {
                        gv += red[(w * TT + n) * RED_LD + r];
                        uv += red[(w * TT + n) * RED_LD + 16 + r];
                    }
                    // Round gate/up to bf16 first, as SGLang does (its GEMM 1 writes a bf16 buffer).
                    const float gate = __bfloat162float(__float2bfloat16(gv * gsc));
                    const float up = __bfloat162float(__float2bfloat16(uv * gsc));
                    const float silu = gate / (1.f + expf(-gate));
                    out[(size_t)(I.rbase + n) * INTER + 16 * I.tile + r] = __float2bfloat16(silu * up);
                }
            }
        } else {
            for (int o = threadIdx.x; o < 32 * TT; o += CTHREADS) {
                const int r = o & 31, n = o >> 5;
                if (n < I.nr) {
                    float v = 0.f;
                    #pragma unroll
                    for (int w = 0; w < CWARPS; ++w) v += red[(w * TT + n) * RED_LD + r];
                    out[(size_t)(I.rbase + n) * HIDDEN + 32 * I.tile + r] = __float2bfloat16(v * gsc);
                }
            }
        }
        consumer_sync();   // red is rewritten by the next item
    }
}

// ------------------------------------------------------------------------------------------------
// K3: one block (512 threads, 8 columns each) per token; all 8 routes loaded together.
// Why "together": the 8 route indices are read with two 16-byte loads, then the 8 rows of y are
// loaded with no dependency between them, so their memory latencies overlap. Loading one route,
// normalising it, then loading the next would expose 8 memory latencies in a row. Each token needs
// one RMS-norm sum per route; all 8 are reduced in a single block-wide pass (2 barriers in total).
constexpr int FIN_THREADS = 512;
constexpr int FIN_COLS = HIDDEN / FIN_THREADS;   // 8
constexpr int FIN_WARPS = FIN_THREADS / 32;

__device__ __forceinline__ void bf16x8_to_float(uint4 v, float (&f)[8]) {
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = __uint_as_float(u[i] << 16);
        f[2 * i + 1] = __uint_as_float(u[i] & 0xFFFF0000u);
    }
}

__global__ void __launch_bounds__(FIN_THREADS)
finalize_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ route_of,
                const float* __restrict__ tw, const __nv_bfloat16* __restrict__ norm_w,
                float eps, __nv_bfloat16* __restrict__ out) {
    __shared__ float red[FIN_WARPS][TOP_K];
    __shared__ float scale[TOP_K];
    const int t = blockIdx.x;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int c0 = threadIdx.x * FIN_COLS;
    float nw[FIN_COLS];
    bf16x8_to_float(*reinterpret_cast<const uint4*>(norm_w + c0), nw);   // independent of K2
    griddep_wait();
    int r[TOP_K];
    {
        const int4 a = reinterpret_cast<const int4*>(route_of + t * TOP_K)[0];
        const int4 b = reinterpret_cast<const int4*>(route_of + t * TOP_K)[1];
        r[0] = a.x; r[1] = a.y; r[2] = a.z; r[3] = a.w; r[4] = b.x; r[5] = b.y; r[6] = b.z; r[7] = b.w;
    }
    float v[TOP_K][FIN_COLS];
    float ss[TOP_K];
    #pragma unroll
    for (int s = 0; s < TOP_K; ++s) {
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (r[s] >= 0) raw = *reinterpret_cast<const uint4*>(y + (size_t)r[s] * HIDDEN + c0);
        bf16x8_to_float(raw, v[s]);
        ss[s] = 0.f;
        #pragma unroll
        for (int i = 0; i < FIN_COLS; ++i) { v[s][i] *= nw[i]; ss[s] += v[s][i] * v[s][i]; }
    }
    #pragma unroll
    for (int s = 0; s < TOP_K; ++s) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss[s] += __shfl_xor_sync(0xffffffffu, ss[s], o);
    }
    if (lane == 0) {
        #pragma unroll
        for (int s = 0; s < TOP_K; ++s) red[warp][s] = ss[s];
    }
    __syncthreads();
    if (threadIdx.x < TOP_K) {
        const int s = threadIdx.x;
        float tot = 0.f;
        #pragma unroll
        for (int w = 0; w < FIN_WARPS; ++w) tot += red[w][s];
        scale[s] = r[s] >= 0 ? tw[t * TOP_K + s] * rsqrtf(tot / HIDDEN + eps) : 0.f;
    }
    __syncthreads();
    float o[FIN_COLS];
    #pragma unroll
    for (int i = 0; i < FIN_COLS; ++i) o[i] = 0.f;
    #pragma unroll
    for (int s = 0; s < TOP_K; ++s) {
        const float sc = scale[s];
        #pragma unroll
        for (int i = 0; i < FIN_COLS; ++i) o[i] = fmaf(sc, v[s][i], o[i]);
    }
    uint32_t pk[FIN_COLS / 2];
    #pragma unroll
    for (int i = 0; i < FIN_COLS / 2; ++i) {
        const __nv_bfloat162 h = __floats2bfloat162_rn(o[2 * i], o[2 * i + 1]);
        pk[i] = *reinterpret_cast<const uint32_t*>(&h);
    }
    *reinterpret_cast<uint4*>(out + (size_t)t * HIDDEN + c0) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
}

// Decode check: q[i] with scale byte sb[i] for both rows -> 8 floats (a0.lo, a0.hi, ..., a3.hi).
// Run once from prepare(): the bit tricks above are easy to get subtly wrong (e.g. the 0.5 code is
// a bf16 subnormal), so every code in every slot x every scale value is compared against the
// format's table, through the same bit packing prepare() uses (_pack_codes).
__global__ void decode_test_kernel(const uint32_t* q, const uint8_t* sb, int n, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t w = sb[i] | (uint32_t(sb[i]) << 8);
    uint32_t a[4];
    dequant(q[i], scale_bc<0>(w), scale_bc<1>(w), a);
    for (int j = 0; j < 4; ++j) {
        out[8 * i + 2 * j] = __uint_as_float(a[j] << 16);
        out[8 * i + 2 * j + 1] = __uint_as_float(a[j] & 0xFFFF0000u);
    }
}

// ------------------------------------------------------------------------------------------------
// Host side. (NT, stages, min CTAs per SM) per variant.
// Shared memory (228 KB per SM) is the budget being split: pipeline stages (9 KB of weights plus
// 8*NT activation rows each), the reduction buffer, and K1's route list. More stages mean more
// bytes in flight per SM (hides HBM latency); 2 CTAs per SM mean 18 warps instead of 9 (hides
// instruction latency). NT=1 and NT=2 fit both; NT=4's bigger stages leave room for only one CTA.
// MINB also tells the compiler to keep registers <= 65536 / (MINB * 288 threads), so 2 CTAs fit.
#define GEMM_VARIANTS(X) X(1, 5, 2) X(2, 3, 2) X(4, 4, 1)

void init_kernels() {
#define SET_SMEM(nt, s, minb) \
    C10_CUDA_CHECK(cudaFuncSetAttribute(gemm_kernel<nt, s, true, minb>, \
                   cudaFuncAttributeMaxDynamicSharedMemorySize, MAX_DYN_SMEM)); \
    C10_CUDA_CHECK(cudaFuncSetAttribute(gemm_kernel<nt, s, false, minb>, \
                   cudaFuncAttributeMaxDynamicSharedMemorySize, MAX_DYN_SMEM));
    GEMM_VARIANTS(SET_SMEM)
#undef SET_SMEM
}

at::Tensor decode_test(at::Tensor q, at::Tensor sb) {
    const int n = q.size(0);
    auto out = at::empty({n, 8}, q.options().dtype(at::kFloat));
    decode_test_kernel<<<(n + 255) / 256, 256, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        reinterpret_cast<const uint32_t*>(q.data_ptr<int32_t>()), sb.data_ptr<uint8_t>(), n,
        out.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

static int num_sms() {
    static int sms = 0;
    if (sms == 0) {
        int dev;
        C10_CUDA_CHECK(cudaGetDevice(&dev));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    }
    return sms;
}

// cudaLaunchKernelEx instead of <<<>>> so the PDL attribute can be set: with
// programmaticStreamSerializationAllowed, the kernel may begin before the previous kernel in the
// stream has finished (it synchronises itself with griddep_wait). Works under CUDA graph capture.
template <typename Kern, typename... Args>
static void launch(Kern kernel, int grid, int block, size_t smem, cudaStream_t stream, bool pdl,
                   Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(block);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

template <int NT, int S, int MINB>
static void run_gemms(const int* ids, int M, int eoff, const at::Tensor& w13p, const float* gs13,
                      const at::Tensor& w2p, const float* gs2, const __nv_bfloat16* x,
                      __nv_bfloat16* a, __nv_bfloat16* y, int* route_of, long long pf_bytes,
                      int early, cudaStream_t stream) {
    constexpr int TT = 8 * NT;
    constexpr size_t BASE = (size_t)S * (WCHUNK + TT * XROWP) + (size_t)CWARPS * TT * RED_LD * 4;
    const uint8_t* W13 = w13p.data_ptr<uint8_t>();
    const uint8_t* W2 = w2p.data_ptr<uint8_t>();

    // Persistent grid: exactly as many CTAs as fit on the GPU at once (SMs x CTAs per SM), each
    // looping over work items. Every CTA starts immediately (no second wave), and its routing
    // setup is paid once per CTA rather than once per item.
    auto k1 = gemm_kernel<NT, S, true, MINB>;
    const size_t smem1 = BASE + (size_t)M * TOP_K * sizeof(int);
    TORCH_CHECK(smem1 <= (size_t)MAX_DYN_SMEM, "shared memory: ", smem1);
    int occ1 = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ1, k1, THREADS, smem1));
    launch(k1, num_sms() * (occ1 > 0 ? occ1 : 1), THREADS, smem1, stream, false,
           ids, M, eoff, W13, gs13, x, a, route_of, W2, pf_bytes, 0);

    auto k2 = gemm_kernel<NT, S, false, MINB>;
    int occ2 = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ2, k2, THREADS, BASE));
    launch(k2, num_sms() * (occ2 > 0 ? occ2 : 1), THREADS, BASE, stream, true,
           ids, M, eoff, W2, gs2, (const __nv_bfloat16*)a, y,
           (int*)nullptr, (const uint8_t*)nullptr, 0LL, early);
}

at::Tensor moe_forward(at::Tensor x, at::Tensor ids, at::Tensor tw,
                       at::Tensor w13p, at::Tensor gs13, at::Tensor w2p, at::Tensor gs2,
                       at::Tensor norm_w, int64_t expert_offset, int64_t nt,
                       int64_t pf_mode, int64_t pf_bytes, double eps) {
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    const int M = x.size(0);
    TORCH_CHECK(M <= MAX_M, "this kernel supports at most ", MAX_M, " tokens");
    // Buffers are sized from M only (a shape), never from the routing, so the call is CUDA-graph
    // safe: under capture these come from the graph's memory pool with fixed addresses.
    const int R_max = M * TOP_K;
    auto route_of = at::empty({std::max(R_max, 1)}, x.options().dtype(at::kInt));
    auto a = at::empty({std::max(R_max, 1), INTER}, x.options());
    auto y = at::empty({std::max(R_max, 1), HIDDEN}, x.options());
    auto out = at::empty({M, HIDDEN}, x.options());
    if (M == 0) return out;

    const int* idp = ids.data_ptr<int32_t>();
    const int eoff = static_cast<int>(expert_offset);
    auto bf = [](at::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); };
    const long long pfb = (pf_mode & 1) ? (long long)pf_bytes : 0LL;
    const int early = (pf_mode >> 1) & 1;

    bool done = false;
#define CASE(n, s, minb) \
    if (!done && nt == n) { \
        run_gemms<n, s, minb>(idp, M, eoff, w13p, gs13.data_ptr<float>(), w2p, gs2.data_ptr<float>(), \
                              bf(x), bf(a), bf(y), route_of.data_ptr<int>(), pfb, early, stream); \
        done = true; \
    }
    GEMM_VARIANTS(CASE)
#undef CASE
    TORCH_CHECK(done, "nt must be 1, 2 or 4");

    launch(finalize_kernel, M, FIN_THREADS, 0, stream, true,
           (const __nv_bfloat16*)bf(y), (const int*)route_of.data_ptr<int>(),
           (const float*)tw.data_ptr<float>(), (const __nv_bfloat16*)bf(norm_w),
           (float)eps, bf(out));
    return out;
}
"""


def _build():
    from torch.utils.cpp_extension import load_inline

    major, minor = torch.cuda.get_device_capability()
    # Build for the arch-specific target (sm_100a on B200). The current decode uses only portable
    # PTX, so this is not strictly required; it keeps arch-specific instructions available.
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}a" if major >= 9 else f"{major}.{minor}"
    return load_inline(
        name="moe_stream_v3",
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["init_kernels", "decode_test", "moe_forward"],
        extra_cuda_cflags=["-O3", "-lineinfo"],   # no --use_fast_math
    )


# ------------------------------------------------------------------------------------------------
# Lossless repacking (prepare time, untimed). All the layout work is done here, once, so the kernel
# never has to gather or shuffle weights:
#   * rows are reordered so each 32-row tile holds 16 gate rows and their 16 up rows (fused SiLU);
#   * each tile x 512-k chunk becomes one contiguous 9216-byte block (one bulk copy per stage);
#   * within a block, codes are permuted so each lane's 8 A-fragment values for one MMA are one
#     32-bit word, and its 4 consecutive MMAs are one 16-byte shared-memory load;
#   * within a word, each code's sign and magnitude bits are stored apart (see dequant), which
#     makes the decode cheaper;
#   * FP8 block scales are re-encoded to the cheap-to-decode byte format (still 1 byte each).
# The result is the same size as the original (state stays at 6.75 GiB, within the 1 GiB slack).

def _encode_scales(sf: torch.Tensor):
    """FP8 e4m3 block scales -> (byte b with bf16 0x7000 + (b << 4) == |s| * 2^118, sign, zero).

    Lossless: every positive e4m3 value (including subnormals) maps to a distinct byte, checked
    exhaustively in _check_decode. A negative scale is folded into the codes by flipping their
    sign bits, and a zero scale zeroes its 16 codes; neither changes any dequantised weight (and
    NVFP4 quantisation from nvfp4.py never produces either with non-zero codes).
    """
    s = sf.float()
    if torch.isnan(s).any():
        raise ValueError("NaN block scale")
    neg = torch.signbit(s)
    a = s.abs()
    zero = a == 0
    m, e = torch.frexp(a)                       # a = m * 2^e, m in [0.5, 1)
    mant = (m * 16 - 8).round().to(torch.int32)  # 3-bit mantissa of a (exact for e4m3)
    f = e.to(torch.int32) + 20                  # a = 2^(f - 21) * (1 + mant / 8), f in 12..29
    b = torch.where(zero, torch.zeros_like(f), f * 8 + mant).to(torch.uint8)
    return b, neg, zero


def _scale_value(b: torch.Tensor) -> torch.Tensor:
    """Inverse of _encode_scales for non-zero scales: |s| = 2^(f - 21) * (1 + mant / 8)."""
    b = b.to(torch.int32)
    return torch.ldexp(1 + (b & 7).float() / 8, (b >> 3) - 21)


def _layout_indices(device):
    """Flat (row * K + k) source index of every nibble / scale byte of a tile, in packed order."""
    ar = lambda n, *shape: torch.arange(n, device=device).view(*shape)
    c, w, rb = ar(8, 8, 1, 1, 1, 1, 1), ar(8, 1, 8, 1, 1, 1, 1), ar(2, 1, 1, 2, 1, 1, 1)
    lane, ks = ar(32, 1, 1, 1, 32, 1, 1), ar(4, 1, 1, 1, 1, 4, 1)
    # slot p = 2f + h of a lane's u32 (A fragment register f, half h) -> (row offset, k offset) in
    # its 16x16 A tile: a0 = (row g, k 2tq + h), a1 = row g + 8, a2 = k + 8, a3 = both
    rowoff = torch.tensor([0, 0, 8, 8, 0, 0, 8, 8], device=device).view(1, 1, 1, 1, 1, 8)
    koff = torch.tensor([0, 1, 0, 1, 8, 9, 8, 9], device=device).view(1, 1, 1, 1, 1, 8)
    row = rb * 16 + (lane >> 2) + rowoff
    k = 512 * c + 64 * w + 16 * ks + 2 * (lane & 3) + koff
    code_idx = (row * 4096 + k).flatten()
    # scales: [chunk][warp][group][row-block][k16 step][row half]
    c, w, g = ar(8, 8, 1, 1, 1, 1, 1), ar(8, 1, 8, 1, 1, 1, 1), ar(8, 1, 1, 8, 1, 1, 1)
    rb, ks, rh = ar(2, 1, 1, 1, 2, 1, 1), ar(4, 1, 1, 1, 1, 4, 1), ar(2, 1, 1, 1, 1, 1, 2)
    sf_idx = ((rb * 16 + g + 8 * rh) * 256 + 32 * c + 4 * w + ks).flatten()
    assert torch.equal(code_idx.sort().values, torch.arange(32 * 4096, device=device))
    assert torch.equal(sf_idx.sort().values, torch.arange(32 * 256, device=device))
    return code_idx, sf_idx


def _row_perm(n_rows: int, gate_up: bool, device) -> torch.Tensor:
    """Source row of each tile row. w13 tiles: 16 gate rows then the matching 16 up rows."""
    tiles = n_rows // 32
    t = torch.arange(tiles, device=device).view(-1, 1)
    r = torch.arange(32, device=device).view(1, -1)
    if gate_up:
        rows = torch.where(r < 16, 16 * t + r, n_rows // 2 + 16 * t + (r - 16))
    else:
        rows = 32 * t + r
    return rows.flatten()


_SIGN_BIT = (13, 12, 15, 14)    # sign bit of slot f within its 16-bit half (see dequant)


def _pack_codes(slots: torch.Tensor) -> torch.Tensor:
    """[..., 8] E2M1 codes in slot order p = 2f + h -> [..., 4] bytes of the u32 the kernel reads.

    Half h of the word holds slot (f, h) for f = 0..3: magnitude (code & 7) at bits 3f..3f+2 and
    sign (code >> 3) at bit _SIGN_BIT[f]. Each half is built in int32 (< 2^16, no overflow).
    """
    halves = []
    for h in range(2):
        acc = torch.zeros(slots.shape[:-1], dtype=torch.int32, device=slots.device)
        for f in range(4):
            c = slots[..., 2 * f + h].to(torch.int32)
            acc |= ((c & 7) << (3 * f)) | ((c >> 3) << _SIGN_BIT[f])
        halves.append(acc)
    lo, hi = halves
    return torch.stack([lo & 255, lo >> 8, hi & 255, hi >> 8], dim=-1).to(torch.uint8)


def _repack(codes: torch.Tensor, sf: torch.Tensor, gate_up: bool, idx) -> torch.Tensor:
    """[E, N, 2048] codes + [E, N, 256] scales -> [E, N/32 tiles, 8 chunks, 9216] bytes."""
    code_idx, sf_idx = idx
    E, N, _ = codes.shape
    tiles = N // 32
    perm = _row_perm(N, gate_up, codes.device)
    out = torch.empty(E, tiles, 8, 9216, dtype=torch.uint8, device=codes.device)
    step = 8
    for e0 in range(0, E, step):
        c = codes[e0:e0 + step].index_select(1, perm)
        n = len(c)
        nib = torch.stack([c & 15, c >> 4], dim=-1).view(n, N, 256, 16)   # [e, row, block, 16]
        b, neg, zero = _encode_scales(sf[e0:e0 + step].index_select(1, perm))
        nib ^= neg.to(torch.uint8).unsqueeze(-1) << 3          # fold negative scales into codes
        nib *= (~zero).to(torch.uint8).unsqueeze(-1)           # zero scale -> zero codes
        nib = nib.view(n, tiles, 32 * 4096)[:, :, code_idx].view(n, tiles, 8, 2048, 8)
        out[e0:e0 + step, :, :, :8192] = _pack_codes(nib).view(n, tiles, 8, 8192)
        out[e0:e0 + step, :, :, 8192:] = b.view(n, tiles, 32 * 256)[:, :, sf_idx].view(n, tiles, 8, 1024)
        del c, nib, b, neg, zero
    return out


def _check_decode(ops, device):
    """In-kernel dequant of every code in every lane position, for every e4m3 scale magnitude."""
    vals = torch.arange(1, 127, device=device, dtype=torch.uint8)     # positive finite e4m3
    sfv = vals.view(torch.float8_e4m3fn)
    b, _, _ = _encode_scales(sfv)
    if not torch.equal(_scale_value(b), sfv.float()):
        raise RuntimeError("scale re-encoding is not exact")
    g = torch.Generator(device="cpu").manual_seed(0)
    slots = torch.randint(0, 16, (len(vals) * 64, 8), generator=g, dtype=torch.uint8)
    slots[:16] = torch.arange(16, dtype=torch.uint8).view(16, 1)               # every code, every slot
    q = _pack_codes(slots).view(torch.int32).view(-1).to(device)
    bb = b.repeat(64)
    got = ops.decode_test(q, bb).cpu()
    table = torch.tensor(list(_E2M1) + [-v for v in _E2M1])
    want = table[slots.long()] * (sfv.float().cpu().repeat(64) / 256).unsqueeze(1)
    if not torch.equal(got, want):
        bad = (got != want).any(dim=1).nonzero().flatten()[:4].tolist()
        raise RuntimeError(f"dequant mismatch at {bad}: got {got[bad].tolist()}, want {want[bad].tolist()}")


def prepare(weights) -> Any:
    dev = weights["w13"].device
    ops = _build()
    ops.init_kernels()
    _check_decode(ops, dev)
    idx = _layout_indices(dev)
    w13p = _repack(weights.pop("w13"), weights.pop("w13_sf"), True, idx)
    torch.cuda.empty_cache()
    w2p = _repack(weights.pop("w2"), weights.pop("w2_sf"), False, idx)
    torch.cuda.empty_cache()
    return {
        "ops": ops,
        "w13p": w13p,
        "w2p": w2p,
        # decoded weights are code * s * 2^-8 (see dequant); the 2^8 moves into the FP32 global
        # scale, applied once per output in the epilogue instead of once per weight
        "w13_gs": (weights["w13_gs"].float() * 256).contiguous(),
        "w2_gs": (weights["w2_gs"].float() * 256).contiguous(),
        # As SGLang: the effective norm weight is (1 + post_norm_w) rounded to bfloat16.
        "norm_w": (weights["post_norm_w"] + 1.0).to(torch.bfloat16).contiguous(),
    }


def kernel_fn(data, state) -> torch.Tensor:
    cfg = data["config"]
    return state["ops"].moe_forward(
        data["hidden_states"].contiguous(),
        data["topk_ids"].to(torch.int32).contiguous(),
        data["topk_weights"].to(torch.float32).contiguous(),
        state["w13p"], state["w13_gs"], state["w2p"], state["w2_gs"], state["norm_w"],
        cfg["local_expert_offset"], _n_tiles(cfg["M"]),
        PREFETCH_MODE, PREFETCH_MB << 20, cfg["post_norm_eps"],
    )
