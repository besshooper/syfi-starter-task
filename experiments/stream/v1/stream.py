r"""Stage 1: streaming NVFP4 MoE expert block with a TMA-style bulk-copy pipeline and prefetching.

Three launches per call, all graph-safe, chained with programmatic dependent launch (PDL):

  K1  gemm<W13>   Every CTA computes the routing itself (cheap, deterministic), so there is no
                  separate routing launch. Work item = (active expert, 32-row tile, group of TT
                  routes). The tile holds 16 gate rows and the matching 16 up rows, so the
                  epilogue writes a = bf16(silu(gate) * up) directly. After a CTA's producer warp
                  has issued its last weight copy it prefetches w2 tiles into L2 (bit 0 of
                  STREAM_PREFETCH), timed to fill the HBM idle time of K1's tail.
  K2  gemm<W2>    Same kernel. Launched with PDL, so its CTAs start while K1 drains; the producer
                  loads its first pipeline stages of w2 weights into shared memory *before*
                  waiting on K1 (bit 1 of STREAM_PREFETCH). Writes y[route, n] in FP32.
  K3  finalize    One block per token: bf16(y) * (1 + post_norm_w), RMS-normalise, weight by the
                  route weight, sum the token's routes.

Weight layout (repacked once in prepare, lossless, same size): for each expert and tile, the
K dimension is split into 8 chunks of 512; one chunk is a contiguous 9216-byte block
  [32 rows][256 B of codes]  then  [8 warps][32 scale blocks][4 rows] FP8 scales
so one bulk copy moves a whole pipeline stage of weights.

Per CTA: 8 consumer warps (warp w owns tile rows 4w..4w+3) and 1 producer warp that issues
cp.async.bulk copies (weights + the TT activation rows of the chunk) into an S-stage ring
guarded by full/empty mbarriers. Math is FP32 FMA on CUDA cores (tensor cores are stage 2).
"""

from __future__ import annotations

import os
from typing import Any

import torch

# Bit 0: L2 prefetch of w2 from K1.  Bit 1: K2 loads weights before waiting on K1.
PREFETCH_MODE = int(os.environ.get("STREAM_PREFETCH", "3"))
PREFETCH_MB = int(os.environ.get("STREAM_PF_MB", "64"))

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _routes_per_group(m: int) -> int:
    """TT: routes one work item multiplies at once (registers grow with TT)."""
    if m <= 2:
        return 1
    if m <= 16:
        return 2
    if m <= 64:
        return 4
    return 8


_CPP = r"""
void init_kernels();
at::Tensor decode_test(at::Tensor like);
at::Tensor moe_forward(at::Tensor x, at::Tensor ids, at::Tensor tw,
                       at::Tensor w13p, at::Tensor gs13, at::Tensor w2p, at::Tensor gs2,
                       at::Tensor norm_w, int64_t expert_offset, int64_t tt,
                       int64_t pf_mode, int64_t pf_bytes, double eps);
"""

_CUDA = r"""
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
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
constexpr int CWARPS = 8;                        // consumer warps
constexpr int THREADS = (CWARPS + 1) * 32;       // + 1 producer warp
constexpr int T13 = 2 * INTER / TILE_ROWS;       // 256 tiles of w13
constexpr int T2 = HIDDEN / TILE_ROWS;           // 128 tiles of w2
constexpr long long W2_EXPERT_BYTES = (long long)T2 * NCHUNK * WCHUNK;
constexpr int MAX_M = 1024;
constexpr int MAX_DYN_SMEM = 232448 - 2048;      // 227 KiB minus room for static smem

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

// ------------------------------------------------------------------------------------------------
// Decode 8 E2M1 codes (one uint32, element 2i in the low nibble of byte i) to exact floats.
__device__ __forceinline__ void decode8(uint32_t w, float (&f)[8]) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
    uint32_t h[4];
    asm("{\n .reg .b8 b0, b1, b2, b3;\n"
        " mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        " cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        " cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        " cvt.rn.f16x2.e2m1x2 %3, b3;\n}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3]) : "r"(w));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&h[i]));
        f[2 * i] = v.x; f[2 * i + 1] = v.y;
    }
#else
    // Portable fallback: place sign and exponent/mantissa bits into an FP16 (exact, x 2^-14).
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t n = (w >> (4 * i)) & 0xFu;
        const unsigned short b = static_cast<unsigned short>(((n & 8u) << 12) | ((n & 7u) << 9));
        f[i] = __half2float(__ushort_as_half(b)) * 16384.f;
    }
#endif
}

__device__ __forceinline__ void bf16x8_to_float(uint4 v, float (&f)[8]) {
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = __uint_as_float(u[i] << 16);
        f[2 * i + 1] = __uint_as_float(u[i] & 0xFFFF0000u);
    }
}

__device__ __forceinline__ float fp8_to_float(uint32_t byte) {
    __nv_fp8_e4m3 v;
    v.__x = static_cast<__nv_fp8_storage_t>(byte);
    return static_cast<float>(v);
}

// ------------------------------------------------------------------------------------------------
// Routing, computed by every CTA from topk_ids. Deterministic, so all CTAs and both GEMM
// kernels agree on the route numbering: route r of local expert e is r = off[e] + rank of the
// token among the tokens routed to e. Experts are ordered by route count, largest first.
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

// Item order: expert (largest first), then tile, then route group fastest, so CTAs working on
// the same tile at the same time share it through L2.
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
// One pipeline stage: 32 rows x 512 k of weights, TT activation rows of 512 k.
// Lane l covers k = 8l..8l+7 (half 0) and 256+8l..256+8l+7 (half 1): conflict-free shared loads.
template <int TT>
__device__ __forceinline__ void consume_chunk(const uint8_t* st, int warp, int lane,
                                              float (&acc)[4][TT]) {
    const uint8_t* codes = st;
    const uint8_t* sfb = st + CODE_BYTES;
    const uint8_t* xs = st + WCHUNK;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float xf[TT][8];
        #pragma unroll
        for (int t = 0; t < TT; ++t)
            bf16x8_to_float(*reinterpret_cast<const uint4*>(xs + t * XROW + h * 512 + lane * 16), xf[t]);
        const uint32_t s4 = *reinterpret_cast<const uint32_t*>(sfb + (warp * 32 + h * 16 + (lane >> 1)) * 4);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t w = *reinterpret_cast<const uint32_t*>(codes + (warp * 4 + p) * 256 + h * 128 + lane * 4);
            float f[8];
            decode8(w, f);
            const float sc = fp8_to_float((s4 >> (8 * p)) & 0xFFu);
            #pragma unroll
            for (int t = 0; t < TT; ++t) {
                float d = 0.f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) d = fmaf(f[i], xf[t][i], d);
                acc[p][t] = fmaf(sc, d, acc[p][t]);
            }
        }
    }
}

template <int TT, int S, bool W13, int MINB>
__global__ void __launch_bounds__(THREADS, MINB)
gemm_kernel(const int* __restrict__ ids, int M, int eoff,
            const uint8_t* __restrict__ W, const float* __restrict__ gs,
            const __nv_bfloat16* __restrict__ act,       // W13: hidden_states; W2: a
            __nv_bfloat16* __restrict__ a_out,           // W13 output
            float* __restrict__ y_out,                   // W2 output
            int* __restrict__ route_of,                  // W13: written by CTA 0
            const uint8_t* __restrict__ w2_pf, long long pf_bytes,   // W13: L2 prefetch of w2
            int early) {                                 // W2: load weights before the PDL wait
    constexpr int STAGE = WCHUNK + TT * XROW;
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
    int* rtok = W13 ? reinterpret_cast<int*>(smem + S * STAGE) : nullptr;
    compute_routing(ids, M, eoff, TT, rs, rtok, (W13 && blockIdx.x == 0) ? route_of : nullptr);
    const int n_items = T * rs.gpref[NUM_LOCAL];

    if (warp == CWARPS) {
        // ---------------- producer warp ----------------
        bool waited = W13 || !early;
        if (!W13 && !early) griddep_wait();
        auto issue_x = [&](int it_idx, const Item& I) {
            const int s = it_idx % S, c = it_idx % NCHUNK;
            if (lane < I.nr) {
                const int row = W13 ? rtok[I.rbase + lane] : I.rbase + lane;
                bulk_g2s(smem + s * STAGE + WCHUNK + lane * XROW,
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
            // L2 prefetch of the w2 tiles K2 will read first (its experts in the same order),
            // issued once this CTA has no more weight copies to issue.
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
    int it = 0;
    for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
        const Item I = decode_item(item, rs, T, TT);
        float acc[4][TT];
        #pragma unroll
        for (int p = 0; p < 4; ++p)
            #pragma unroll
            for (int t = 0; t < TT; ++t) acc[p][t] = 0.f;
        for (int c = 0; c < NCHUNK; ++c, ++it) {
            const int s = it % S;
            mbar_wait(&full_bar[s], (it / S) & 1);
            consume_chunk<TT>(smem + s * STAGE, warp, lane, acc);
            __syncwarp();
            if (lane == 0) mbar_arrive(&empty_bar[s]);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p)
            #pragma unroll
            for (int t = 0; t < TT; ++t) {
                float v = acc[p][t];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                acc[p][t] = v;
            }
        const float g = gs[eoff + I.e];
        if (W13) {
            // rows p = 0, 1: gate outputs 2w, 2w+1; rows p = 2, 3: the matching up rows.
            float gv = 0.f, uv = 0.f;
            #pragma unroll
            for (int q = 0; q < 2; ++q)
                #pragma unroll
                for (int t = 0; t < TT; ++t)
                    if (lane == q * TT + t) { gv = acc[q][t]; uv = acc[2 + q][t]; }
            if (lane < 2 * TT) {
                const int q = lane / TT, t = lane % TT;
                if (t < I.nr) {
                    const float gate = gv * g, up = uv * g;
                    const float silu = gate / (1.f + expf(-gate));
                    a_out[(size_t)(I.rbase + t) * INTER + 16 * I.tile + 2 * warp + q] =
                        __float2bfloat16(silu * up);
                }
            }
        } else {
            float v = 0.f;
            #pragma unroll
            for (int p = 0; p < 4; ++p)
                #pragma unroll
                for (int t = 0; t < TT; ++t)
                    if (lane == p * TT + t) v = acc[p][t];
            if (lane < 4 * TT) {
                const int p = lane / TT, t = lane % TT;
                if (t < I.nr)
                    y_out[(size_t)(I.rbase + t) * HIDDEN + 32 * I.tile + 4 * warp + p] = v * g;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// K3: one block (256 threads, 16 columns each) per token.
constexpr int FIN_THREADS = 256;
constexpr int FIN_COLS = HIDDEN / FIN_THREADS;

__global__ void __launch_bounds__(FIN_THREADS)
finalize_kernel(const float* __restrict__ y, const int* __restrict__ route_of,
                const float* __restrict__ tw, const __nv_bfloat16* __restrict__ norm_w,
                float eps, __nv_bfloat16* __restrict__ out) {
    griddep_wait();
    __shared__ float red[FIN_THREADS / 32];
    const int t = blockIdx.x;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    float o[FIN_COLS];
    #pragma unroll
    for (int i = 0; i < FIN_COLS; ++i) o[i] = 0.f;
    for (int slot = 0; slot < TOP_K; ++slot) {
        const int r = route_of[t * TOP_K + slot];
        if (r < 0) continue;                     // uniform across the block
        float v[FIN_COLS];
        float ss = 0.f;
        #pragma unroll
        for (int i = 0; i < FIN_COLS; ++i) {
            const int j = threadIdx.x + i * FIN_THREADS;
            float u = __bfloat162float(__float2bfloat16(y[(size_t)r * HIDDEN + j]));   // y = bf16(y)
            u *= __bfloat162float(norm_w[j]);                                           // * (1 + w)
            v[i] = u;
            ss += u * u;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        float tot = 0.f;
        #pragma unroll
        for (int w = 0; w < FIN_THREADS / 32; ++w) tot += red[w];
        __syncthreads();
        const float scale = tw[t * TOP_K + slot] * rsqrtf(tot / HIDDEN + eps);
        #pragma unroll
        for (int i = 0; i < FIN_COLS; ++i) o[i] = fmaf(scale, v[i], o[i]);
    }
    #pragma unroll
    for (int i = 0; i < FIN_COLS; ++i)
        out[(size_t)t * HIDDEN + threadIdx.x + i * FIN_THREADS] = __float2bfloat16(o[i]);
}

__global__ void decode_test_kernel(float* out) {
    const int i = threadIdx.x;
    if (i < 64) {
        const uint32_t w = (4u * i) | ((4u * i + 1) << 8) | ((4u * i + 2) << 16) | ((4u * i + 3) << 24);
        float f[8];
        decode8(w, f);
        for (int j = 0; j < 8; ++j) out[8 * i + j] = f[j];
    }
}

// ------------------------------------------------------------------------------------------------
// Host side. (TT, stages, min CTAs per SM) per variant.
#define GEMM_VARIANTS(X) X(1, 6, 3) X(2, 6, 3) X(4, 8, 2) X(8, 10, 1)

void init_kernels() {
#define SET_SMEM(tt, s, minb) \
    C10_CUDA_CHECK(cudaFuncSetAttribute(gemm_kernel<tt, s, true, minb>, \
                   cudaFuncAttributeMaxDynamicSharedMemorySize, MAX_DYN_SMEM)); \
    C10_CUDA_CHECK(cudaFuncSetAttribute(gemm_kernel<tt, s, false, minb>, \
                   cudaFuncAttributeMaxDynamicSharedMemorySize, MAX_DYN_SMEM));
    GEMM_VARIANTS(SET_SMEM)
#undef SET_SMEM
}

at::Tensor decode_test(at::Tensor like) {
    auto out = at::empty({512}, like.options().dtype(at::kFloat));
    decode_test_kernel<<<1, 64, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(out.data_ptr<float>());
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

template <int TT, int S, int MINB>
static void run_gemms(const int* ids, int M, int eoff, const at::Tensor& w13p, const float* gs13,
                      const at::Tensor& w2p, const float* gs2, const __nv_bfloat16* x,
                      __nv_bfloat16* a, float* y, int* route_of, long long pf_bytes, int early,
                      cudaStream_t stream) {
    constexpr int STAGE = WCHUNK + TT * XROW;
    const uint8_t* W13 = w13p.data_ptr<uint8_t>();
    const uint8_t* W2 = w2p.data_ptr<uint8_t>();

    auto k1 = gemm_kernel<TT, S, true, MINB>;
    const size_t smem1 = (size_t)S * STAGE + (size_t)M * TOP_K * sizeof(int);
    int occ1 = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ1, k1, THREADS, smem1));
    launch(k1, num_sms() * (occ1 > 0 ? occ1 : 1), THREADS, smem1, stream, false,
           ids, M, eoff, W13, gs13, x, a, (float*)nullptr, route_of, W2, pf_bytes, 0);

    auto k2 = gemm_kernel<TT, S, false, MINB>;
    const size_t smem2 = (size_t)S * STAGE;
    int occ2 = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ2, k2, THREADS, smem2));
    launch(k2, num_sms() * (occ2 > 0 ? occ2 : 1), THREADS, smem2, stream, true,
           ids, M, eoff, W2, gs2, (const __nv_bfloat16*)a, (__nv_bfloat16*)nullptr, y,
           (int*)nullptr, (const uint8_t*)nullptr, 0LL, early);
}

at::Tensor moe_forward(at::Tensor x, at::Tensor ids, at::Tensor tw,
                       at::Tensor w13p, at::Tensor gs13, at::Tensor w2p, at::Tensor gs2,
                       at::Tensor norm_w, int64_t expert_offset, int64_t tt,
                       int64_t pf_mode, int64_t pf_bytes, double eps) {
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    const int M = x.size(0);
    TORCH_CHECK(M <= MAX_M, "stream.py supports at most ", MAX_M, " tokens");
    const int R_max = M * TOP_K;
    auto route_of = at::empty({std::max(R_max, 1)}, x.options().dtype(at::kInt));
    auto a = at::empty({std::max(R_max, 1), INTER}, x.options());
    auto y = at::empty({std::max(R_max, 1), HIDDEN}, x.options().dtype(at::kFloat));
    auto out = at::empty({M, HIDDEN}, x.options());
    if (M == 0) return out;

    const int* idp = ids.data_ptr<int32_t>();
    const int eoff = static_cast<int>(expert_offset);
    auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    auto ap = reinterpret_cast<__nv_bfloat16*>(a.data_ptr<at::BFloat16>());
    const long long pfb = (pf_mode & 1) ? (long long)pf_bytes : 0LL;
    const int early = (pf_mode >> 1) & 1;

    bool done = false;
#define CASE(t, s, minb) \
    if (!done && tt == t) { \
        run_gemms<t, s, minb>(idp, M, eoff, w13p, gs13.data_ptr<float>(), w2p, gs2.data_ptr<float>(), \
                              xp, ap, y.data_ptr<float>(), route_of.data_ptr<int>(), pfb, early, stream); \
        done = true; \
    }
    GEMM_VARIANTS(CASE)
#undef CASE
    TORCH_CHECK(done, "tt must be 1, 2, 4 or 8");

    launch(finalize_kernel, M, FIN_THREADS, 0, stream, true,
           (const float*)y.data_ptr<float>(), (const int*)route_of.data_ptr<int>(),
           (const float*)tw.data_ptr<float>(),
           reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr<at::BFloat16>()),
           (float)eps, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
    return out;
}
"""


def _build():
    from torch.utils.cpp_extension import load_inline

    major, minor = torch.cuda.get_device_capability()
    # Arch-specific target (e.g. 10.0a) so the hardware E2M1 -> FP16 conversion is available.
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}a" if major >= 9 else f"{major}.{minor}"
    return load_inline(
        name="moe_stream_v1",
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["init_kernels", "decode_test", "moe_forward"],
        extra_cuda_cflags=["-O3", "-lineinfo"],   # no --use_fast_math
    )


def _check_decode(ops, device):
    """The in-kernel E2M1 decode must match the format's table for every byte."""
    got = ops.decode_test(torch.empty(1, device=device)).view(256, 2).cpu()
    table = list(_E2M1) + [-m for m in _E2M1]
    b = torch.arange(256)
    want = torch.stack([torch.tensor([table[i] for i in (b & 15).tolist()]),
                        torch.tensor([table[i] for i in (b >> 4).tolist()])], dim=1)
    if not torch.equal(got, want):
        bad = (got != want).any(dim=1).nonzero().flatten()[:8].tolist()
        raise RuntimeError(f"E2M1 decode mismatch for bytes {bad}: got {got[bad].tolist()}, "
                           f"want {want[bad].tolist()}")


def _row_perm(n_rows: int, gate_up: bool, device) -> torch.Tensor:
    """Source row of each (tile, warp, p) slot. For w13 a tile holds gate rows 16t+2w+{0,1}
    in slots p=0,1 and the matching up rows (offset 4096) in slots p=2,3."""
    tiles = n_rows // 32
    t = torch.arange(tiles, device=device).view(-1, 1, 1)
    w = torch.arange(8, device=device).view(1, -1, 1)
    p = torch.arange(4, device=device).view(1, 1, -1)
    if gate_up:
        half = n_rows // 2
        rows = torch.where(p < 2, 16 * t + 2 * w + p, half + 16 * t + 2 * w + (p - 2))
    else:
        rows = 32 * t + 4 * w + p
    return rows.flatten()


def _repack(codes: torch.Tensor, sf: torch.Tensor, gate_up: bool) -> torch.Tensor:
    """[E, N, 2048] codes + [E, N, 256] scales -> [E, N/32 tiles, 8 chunks, 9216] bytes."""
    E, N, _ = codes.shape
    tiles = N // 32
    perm = _row_perm(N, gate_up, codes.device)
    out = torch.empty(E, tiles, 8, 9216, dtype=torch.uint8, device=codes.device)
    sf_u8 = sf.view(torch.uint8)
    step = 16
    for e0 in range(0, E, step):
        c = codes[e0:e0 + step].index_select(1, perm)                   # [e, N, 2048]
        c = c.view(-1, tiles, 32, 8, 256).permute(0, 1, 3, 2, 4)        # [e, tile, chunk, row, 256]
        c = c.reshape(-1, tiles, 8, 8192)
        s = sf_u8[e0:e0 + step].index_select(1, perm)                   # [e, N, 256]
        s = s.view(-1, tiles, 8, 4, 8, 32).permute(0, 1, 4, 2, 5, 3)    # [e, tile, chunk, w, blk, p]
        s = s.reshape(-1, tiles, 8, 1024)
        out[e0:e0 + step, :, :, :8192] = c
        out[e0:e0 + step, :, :, 8192:] = s
    return out


def prepare(weights) -> Any:
    dev = weights["w13"].device
    ops = _build()
    ops.init_kernels()
    _check_decode(ops, dev)
    w13p = _repack(weights.pop("w13"), weights.pop("w13_sf"), gate_up=True)
    torch.cuda.empty_cache()
    w2p = _repack(weights.pop("w2"), weights.pop("w2_sf"), gate_up=False)
    torch.cuda.empty_cache()
    return {
        "ops": ops,
        "w13p": w13p,
        "w2p": w2p,
        "w13_gs": weights["w13_gs"].float().contiguous(),
        "w2_gs": weights["w2_gs"].float().contiguous(),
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
        cfg["local_expert_offset"], _routes_per_group(cfg["M"]),
        PREFETCH_MODE, PREFETCH_MB << 20, cfg["post_norm_eps"],
    )
