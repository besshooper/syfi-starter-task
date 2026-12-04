r"""Stage 2: stream v1's bulk-copy pipeline with the math moved onto bf16 tensor cores.

Same three launches as v1 (K1 gemm<W13> -> K2 gemm<W2> -> K3 finalize, chained with PDL, w2 L2
prefetch from K1, K2 loading weights before its PDL wait). What changed:

  * Math: mma.sync.m16n8k16 bf16 x bf16 -> fp32. Weights are the 16-row A operand, routes are
    the 8-wide B operand (activations stay bf16, as in SGLang). A work item covers 8*NT routes.
  * Weight decode, Marlin-style: E2M1 sign + exponent/mantissa bits are dropped into bf16 bit
    positions (2-4 integer ops per bf16x2, giving code * 2^-126), then one bf16x2 multiply by
    the block scale normalises and scales them. The FP8 block scale is re-encoded in prepare
    into one byte b whose bf16 value s * 2^118 is 0x7000 + (b << 4), so a broadcast bf16x2
    {S, S} costs one PRMT + one IMAD. Product: code * s * 2^-8, exact in bf16; the 2^8 goes into
    the global scale. Zero / negative block scales are folded into the codes (lossless).
  * Each 32-row tile is split along K over the 8 consumer warps (4 k16 steps each per 512-k
    chunk); the warps' partial sums are added in shared memory once per item.
  * gate/up and y are rounded to bf16 where SGLang stores them in bf16 (its GEMM outputs).
    K3 loads all of a token's routes at once.

Repacked weight layout per (expert, tile, 512-k chunk), 9216 bytes:
  codes  [warp 8][row-block 2][lane 32][k16-step 4] u32 = the lane's 8 A-fragment codes
  scales [warp 8][group 8][row-block 2][k16-step 4][row-half 2] bytes
"""

from __future__ import annotations

import os
from typing import Any

import torch

# Bit 0: L2 prefetch of w2 from K1.  Bit 1: K2 loads weights before waiting on K1.
PREFETCH_MODE = int(os.environ.get("STREAM_PREFETCH", "3"))
PREFETCH_MB = int(os.environ.get("STREAM_PF_MB", "64"))
NT_OVERRIDE = int(os.environ.get("STREAM_NT", "0"))

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
MAX_M = 512


def _n_tiles(m: int) -> int:
    """NT: 8-route MMA column tiles per work item. Routes per local expert average M / 32."""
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
constexpr int KC = 512;                          // K per pipeline chunk
constexpr int NCHUNK = KDIM / KC;                // 8
constexpr int TILE_ROWS = 32;
constexpr int CODE_BYTES = TILE_ROWS * KC / 2;   // 8192
constexpr int SF_BYTES = TILE_ROWS * KC / 16;    // 1024
constexpr int WCHUNK = CODE_BYTES + SF_BYTES;    // 9216: one weight stage
constexpr int XROW = KC * 2;                     // 1024: one route's activations per chunk
constexpr int XROWP = XROW + 16;                 // smem row stride: conflict-free ldmatrix
constexpr int CWARPS = 8;                        // consumer warps
constexpr int CTHREADS = CWARPS * 32;
constexpr int THREADS = CTHREADS + 32;           // + 1 producer warp
constexpr int T13 = 2 * INTER / TILE_ROWS;       // 256 tiles of w13
constexpr int T2 = HIDDEN / TILE_ROWS;           // 128 tiles of w2
constexpr long long W2_EXPERT_BYTES = (long long)T2 * NCHUNK * WCHUNK;
constexpr int MAX_M = 512;
constexpr int MAX_DYN_SMEM = 232448 - 2048;      // 227 KiB minus room for static smem
constexpr int RED_LD = 36;                       // red row stride (floats): conflict-free

// ------------------------------------------------------------------------------------------------
// PTX helpers: mbarrier, bulk async copy (TMA without a tensor map), L2 prefetch, PDL.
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
__device__ __forceinline__ void prefetch_l2(const void* src, uint32_t bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1, %0;" :: "n"(CTHREADS) : "memory"); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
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
// Dequantisation.
// Broadcast scale: byte k of word -> bf16x2 {S, S}, S = 0x7000 + (b << 4) = s * 2^118.
template <int K>
__device__ __forceinline__ uint32_t scale_bc(uint32_t word) {
    uint32_t x;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(x) : "r"(word), "n"(0x4040 | K | (K << 8)));
    return x * 16u + 0x70007000u;
}
// 8 E2M1 codes (nibble i at bits 4i) -> A fragment, a[j] = (nibble 3-j, nibble 7-j) * S.
// a0, a2 hold row g (scale sg), a1, a3 row g + 8 (scale sg8).
__device__ __forceinline__ void dequant(uint32_t q, uint32_t sg, uint32_t sg8, uint32_t (&a)[4]) {
    constexpr uint32_t SGN = 0x80008000u, MAG = 0x01C001C0u;
    a[0] = mul_bf16x2(( q        & SGN) | ((q >> 6) & MAG), sg);
    a[1] = mul_bf16x2(((q << 4)  & SGN) | ((q >> 2) & MAG), sg8);
    a[2] = mul_bf16x2(((q << 8)  & SGN) | ((q << 2) & MAG), sg);
    a[3] = mul_bf16x2(((q << 12) & SGN) | ((q << 6) & MAG), sg8);
}

// ------------------------------------------------------------------------------------------------
// Routing, computed by every CTA from topk_ids (identical to v1). Route r of local expert e is
// r = off[e] + rank of the token among the tokens routed to e; experts ordered by count.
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

    griddep_launch();   // let the next kernel's CTAs take SMs as soon as ours retire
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
        // ---------------- producer warp (as v1) ----------------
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
    TORCH_CHECK(M <= MAX_M, "stream v2 supports at most ", MAX_M, " tokens");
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
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}a" if major >= 9 else f"{major}.{minor}"
    return load_inline(
        name="moe_stream_v2",
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["init_kernels", "decode_test", "moe_forward"],
        extra_cuda_cflags=["-O3", "-lineinfo"],   # no --use_fast_math
    )


# ------------------------------------------------------------------------------------------------
# Lossless repacking.

def _encode_scales(sf: torch.Tensor):
    """FP8 e4m3 block scales -> (byte b with bf16 0x7000 + (b << 4) == |s| * 2^118, sign, zero)."""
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
    # nibble i of a lane's u32 -> (row offset, k offset) in its 16x16 A tile
    rowoff = torch.tensor([8, 0, 8, 0, 8, 0, 8, 0], device=device).view(1, 1, 1, 1, 1, 8)
    koff = torch.tensor([8, 8, 0, 0, 9, 9, 1, 1], device=device).view(1, 1, 1, 1, 1, 8)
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
        nib = nib.view(n, tiles, 32 * 4096)[:, :, code_idx].view(n, tiles, 8, 8192, 2)
        out[e0:e0 + step, :, :, :8192] = nib[..., 0] | (nib[..., 1] << 4)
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
    q = torch.randint(-2**31, 2**31, (len(vals) * 64,), generator=g, dtype=torch.int64)
    q[:16] = torch.arange(16).repeat_interleave(1) * 0x11111111                # every code
    q = q.to(torch.int32).to(device)
    bb = b.repeat(64)
    got = ops.decode_test(q, bb).cpu()
    table = torch.tensor(list(_E2M1) + [-v for v in _E2M1])
    qu = q.cpu().to(torch.int64) & 0xFFFFFFFF
    order = [3, 7, 2, 6, 1, 5, 0, 4]                             # nibble behind each output
    nibs = torch.stack([(qu >> (4 * i)) & 15 for i in order], dim=1)
    want = table[nibs] * (sfv.float().cpu().repeat(64) / 256).unsqueeze(1)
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
        # decoded weights are code * s * 2^-8; the 2^8 moves into the (FP32) global scale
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
