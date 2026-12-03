r"""Draft v2: route-grouped, split-K NVFP4 MoE expert block on CUDA cores.

Pipeline (five launches, all on the current stream, graph-safe):

  1. route_kernel     one block. For each of the 32 local experts, list the routes that land on
                      it (deterministic order via warp ballots). Writes per-expert counts/offsets,
                      a compact route list (token, expert), route_of[t, slot] -> route or -1, and
                      the GEMM work list: active experts by route count, with chunk prefix sums.
  2. gemm_splitk      w13 projection. Persistent: a fixed grid (what fits on the GPU) takes work
                      items (active expert, 32-row tile, K-slice, chunk of TT routes) from a
                      global counter. An item stages its routes' activations in shared memory,
                      streams its 32 weight rows (16 B per lane per row, next step prefetched)
                      and writes FP32 partial sums P1[s, route, n].
  3. act_kernel       sum the S partials, apply the expert scale, a = bf16(silu(gate) * up).
  4. gemm_splitk      w2 projection on a, same kernel -> P2[s, route, n].
  5. finalize_kernel  one block per token: sum partials, apply scale, round to bf16,
                      * (1 + post_norm_w), RMS-normalise, weight by the route weight, sum the
                      token's routes, write bf16.

SPLIT_K sets S per batch size (a shape branch, which the rules allow). S=1 means no split.

History:
  v0  grid over all (tile, slice, expert); 160 regs -> 1 CTA/SM; most CTAs empty.   score 0.214
  v1  persistent work queue, TT by batch size; 64-119 regs.                        score 0.370
  v2  16 B weight loads per lane, next step prefetched, bigger items (S=1 except M=1),
      next item fetched early, permuted activation layout in shared memory.

Known limits (things to profile, not fixed here):
  - CUDA-core FMAs, no tensor cores: loses to Marlin at M=128/256.
  - Weights are re-read (from L2, hopefully) for every chunk of TT routes of an expert.
  - The decode uses a 16-entry shared-memory table (no hardware FP4 conversion yet).
"""

from __future__ import annotations

import os
from typing import Any

import torch

# K-splits per batch size: 1, 2 or 4 (a warp covers 1024 k per step). The v1 sweep (job 26437)
# found S=2 slightly best at M=1 and S=1 best everywhere else.
SPLIT_K = {1: 2}
DEFAULT_SPLIT_K = 1
# For sweeps: SPLITK_S=<n> forces one split count for every batch size (read once, at import).
_SPLIT_K_OVERRIDE = int(os.environ.get("SPLITK_S", "0"))


def _routes_per_chunk(m: int) -> int:
    """TT: routes a GEMM work item multiplies at once. About the routes per active expert
    (m * 8 / 32 on average, more for popular experts); larger TT costs registers and wastes
    multiply-adds on zero rows when an expert has fewer routes."""
    if m <= 2:
        return 1
    if m <= 16:
        return 2
    if m <= 64:
        return 4
    return 8

_CPP = r"""
void init_kernels();
at::Tensor moe_forward(at::Tensor x, at::Tensor ids, at::Tensor tw,
                       at::Tensor w13, at::Tensor w13_sf, at::Tensor w13_gs,
                       at::Tensor w2, at::Tensor w2_sf, at::Tensor w2_gs,
                       at::Tensor norm_w, int64_t expert_offset, int64_t split_k, int64_t tt,
                       double eps);
"""

_CUDA = r"""
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

constexpr int NUM_LOCAL = 32;
constexpr int TOP_K = 8;
constexpr int HIDDEN = 4096;
constexpr int INTER = 4096;

// ------------------------------------------------------------------------------------------------
// 1. Routing: one block of 32 warps; warp e owns local expert e.
// Besides the route lists it builds the work list for the GEMMs: the active experts sorted by
// route count (largest first), and a prefix sum of their chunk counts (chunk = TT routes).
struct Meta {
    int* counts; int* offsets; int* total; int* n_active; int* act_e; int* act_choff; int* ctr;
    int* route_tok; int* route_exp; int* route_of;
};

__global__ void route_kernel(const int32_t* __restrict__ ids, int M, int expert_offset, int tt,
                             Meta m) {
    __shared__ int s_count[NUM_LOCAL];
    __shared__ int s_off[NUM_LOCAL];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int e = warp;
    const int ge = expert_offset + e;

    for (int i = threadIdx.x; i < M * TOP_K; i += blockDim.x) m.route_of[i] = -1;

    // Pass 1: count.
    int cnt = 0;
    for (int base = 0; base < M; base += 32) {
        const int t = base + lane;
        bool hit = false;
        if (t < M) {
            #pragma unroll
            for (int s = 0; s < TOP_K; ++s) hit |= (ids[t * TOP_K + s] == ge);
        }
        cnt += __popc(__ballot_sync(0xffffffffu, hit));
    }
    if (lane == 0) s_count[e] = cnt;
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int i = 0; i < NUM_LOCAL; ++i) { s_off[i] = acc; acc += s_count[i]; }
        *m.total = acc;
        // Active experts, largest first (selection sort over 32 entries), so long items start early.
        bool used[NUM_LOCAL];
        for (int i = 0; i < NUM_LOCAL; ++i) used[i] = false;
        int n = 0, ch = 0;
        m.act_choff[0] = 0;
        while (true) {
            int best = -1;
            for (int i = 0; i < NUM_LOCAL; ++i)
                if (!used[i] && s_count[i] > 0 && (best < 0 || s_count[i] > s_count[best])) best = i;
            if (best < 0) break;
            used[best] = true;
            m.act_e[n] = best;
            ch += (s_count[best] + tt - 1) / tt;
            m.act_choff[++n] = ch;
        }
        *m.n_active = n;
        m.ctr[0] = 0; m.ctr[1] = 0;
    }
    __syncthreads();
    if (lane == 0) { m.counts[e] = s_count[e]; m.offsets[e] = s_off[e]; }

    // Pass 2: write the route list in token order.
    int rank = s_off[e];
    for (int base = 0; base < M; base += 32) {
        const int t = base + lane;
        int slot = -1;
        if (t < M) {
            #pragma unroll
            for (int s = 0; s < TOP_K; ++s) if (ids[t * TOP_K + s] == ge) slot = s;
        }
        const unsigned mask = __ballot_sync(0xffffffffu, slot >= 0);
        if (slot >= 0) {
            const int r = rank + __popc(mask & ((1u << lane) - 1u));
            m.route_tok[r] = t;
            m.route_exp[r] = e;
            m.route_of[t * TOP_K + slot] = r;
        }
        rank += __popc(mask);
    }
}

// ------------------------------------------------------------------------------------------------
// 2/4. Split-K grouped GEMV-ish kernel, persistent.
//   out[s, r, n] = sum_{k in slice s} act(r)[k] * code(n, k) * sf(n, k/16)   (no expert scale)
// act(r) = x[route_tok[r]] if route_tok else a[r].
// The grid is a fixed number of CTAs (what fits on the GPU). Each CTA takes work items from a
// global counter. An item is (active expert, 32-row tile, K-slice, chunk of TT routes); items
// exist only for experts with routes, so there are no empty CTAs. Chunk is the fastest index,
// so CTAs working at the same time on one expert's chunks read the same weight tile (L2 reuse).
constexpr int RPW = 4;                // weight rows per warp
constexpr int WARPS = 8;
constexpr int ROWS = RPW * WARPS;     // 32 rows per item

__device__ __forceinline__ void bf16x8_to_float(uint4 v, float* f) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 p = __bfloat1622float2(h[i]);
        f[2 * i] = p.x; f[2 * i + 1] = p.y;
    }
}

// Shared-memory position of 8-element group v of a staged activation row. A lane reads
// k = step*1024 + lane*32 + q*8 .. +8 (q = 0..3); stored as is, lanes would be 64 bytes apart and
// 4-way bank conflicted. This permutation puts lane l's part q at group step*128 + q*32 + l, so a
// warp's 16-byte reads of one part are contiguous.
__device__ __forceinline__ int xs_group(int v) {
    const int b = v >> 7, g = v & 127;
    return (b << 7) + ((g & 3) << 5) + (g >> 2);
}

template <int TT, int MINB>
__global__ void __launch_bounds__(WARPS * 32, MINB)
gemm_splitk_kernel(const __nv_bfloat16* __restrict__ act, const int* __restrict__ route_tok,
                   const uint8_t* __restrict__ codes, const uint8_t* __restrict__ sf,
                   Meta m, int* __restrict__ ctr,
                   int expert_offset, int N, int K, int S, int R_max, float* __restrict__ out) {
    static_assert(RPW * TT <= 32, "one output per lane after the warp reduction");
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw);   // [TT][KS], permuted
    __shared__ float lut[16];
    __shared__ int s_e[NUM_LOCAL];
    __shared__ int s_choff[NUM_LOCAL + 1];
    __shared__ int s_item;

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int n_act = *m.n_active;
    if (threadIdx.x < 16) {
        const float mags[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        const float v = mags[threadIdx.x & 7];
        lut[threadIdx.x] = (threadIdx.x & 8) ? -v : v;
    }
    for (int j = threadIdx.x; j <= n_act; j += blockDim.x) {
        s_choff[j] = m.act_choff[j];
        if (j < n_act) s_e[j] = m.act_e[j];
    }
    if (threadIdx.x == 0) s_item = atomicAdd(ctr, 1);
    __syncthreads();

    const int KS = K / S;
    const int steps = KS / 1024;                 // a warp covers 1024 k per step
    const int per_chunk = (N / ROWS) * S;
    const size_t row_bytes = K / 2, row_sf = K / 16;
    const int vec_per_row = KS / 8;
    const int total_items = s_choff[n_act] * per_chunk;

    while (true) {
        const int item = s_item;
        if (item >= total_items) break;          // uniform across the CTA
        int next = 0;
        if (threadIdx.x == 0) next = atomicAdd(ctr, 1);   // latency hidden behind this item

        int j = 0;
        while (item >= s_choff[j + 1] * per_chunk) ++j;
        const int nch = s_choff[j + 1] - s_choff[j];
        const int local = item - s_choff[j] * per_chunk;
        const int chunk = local % nch;
        const int rest = local / nch;
        const int s = rest % S, tile = rest / S;
        const int e = s_e[j];
        const int ge = expert_offset + e;
        const int c0 = chunk * TT;
        const int nc = min(TT, m.counts[e] - c0);
        const int rbase = m.offsets[e] + c0;
        const int k0 = s * KS;
        const int n0 = tile * ROWS + warp * RPW;

        // This lane's codes: 16 bytes (32 k) per row per step; its scales: 2 bytes per row.
        const uint8_t* wl = codes + ((size_t)ge * N + n0) * row_bytes + k0 / 2 + lane * 16;
        const uint8_t* sl = sf + ((size_t)ge * N + n0) * row_sf + k0 / 16 + lane * 2;
        uint4 wc[RPW], wn[RPW];
        uint32_t sc[RPW], sn[RPW];
        #pragma unroll
        for (int p = 0; p < RPW; ++p) {          // step 0 loads start before staging
            wc[p] = __ldg(reinterpret_cast<const uint4*>(wl + p * row_bytes));
            sc[p] = __ldg(reinterpret_cast<const unsigned short*>(sl + p * row_sf));
        }

        // Stage activations for this chunk's routes, K-slice only, 8 bf16 per uint4.
        for (int i = threadIdx.x; i < TT * vec_per_row; i += blockDim.x) {
            const int t = i / vec_per_row, v = i % vec_per_row;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (t < nc) {
                const int r = rbase + t;
                const int row = route_tok ? route_tok[r] : r;
                val = reinterpret_cast<const uint4*>(act + (size_t)row * K + k0)[v];
            }
            reinterpret_cast<uint4*>(xs)[t * vec_per_row + xs_group(v)] = val;
        }
        __syncthreads();

        float acc[RPW][TT];
        #pragma unroll
        for (int p = 0; p < RPW; ++p)
            #pragma unroll
            for (int t = 0; t < TT; ++t) acc[p][t] = 0.f;

        for (int step = 0; step < steps; ++step) {
            if (step + 1 < steps) {              // prefetch the next step
                #pragma unroll
                for (int p = 0; p < RPW; ++p) {
                    wn[p] = __ldg(reinterpret_cast<const uint4*>(wl + p * row_bytes + (step + 1) * 512));
                    sn[p] = __ldg(reinterpret_cast<const unsigned short*>(
                        sl + p * row_sf + (step + 1) * 64));
                }
            }
            float scf[RPW][2];
            #pragma unroll
            for (int p = 0; p < RPW; ++p) {
                const __half2 h = __half2(__nv_cvt_fp8x2_to_halfraw2(
                    (__nv_fp8x2_storage_t)sc[p], __NV_E4M3));
                const float2 f = __half22float2(h);
                scf[p][0] = f.x; scf[p][1] = f.y;
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) {        // 8 k per part; parts 0,1 scale 0, parts 2,3 scale 1
                float v[RPW][8];
                #pragma unroll
                for (int p = 0; p < RPW; ++p) {
                    const uint32_t w = (&wc[p].x)[q];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) v[p][i] = lut[(w >> (4 * i)) & 0xF];  // low nibble = even k
                }
                const int g = step * 128 + q * 32 + lane;
                #pragma unroll
                for (int t = 0; t < TT; ++t) {
                    float xv[8];
                    bf16x8_to_float(reinterpret_cast<const uint4*>(xs + t * KS)[g], xv);
                    #pragma unroll
                    for (int p = 0; p < RPW; ++p) {
                        float d = 0.f;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) d = fmaf(v[p][i], xv[i], d);
                        acc[p][t] = fmaf(scf[p][q >> 1], d, acc[p][t]);
                    }
                }
            }
            #pragma unroll
            for (int p = 0; p < RPW; ++p) { wc[p] = wn[p]; sc[p] = sn[p]; }
        }

        // Butterfly reduce; afterwards every lane holds every sum, lane (p*TT + t) stores one.
        float mine = 0.f;
        #pragma unroll
        for (int p = 0; p < RPW; ++p)
            #pragma unroll
            for (int t = 0; t < TT; ++t) {
                float v = acc[p][t];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == p * TT + t) mine = v;
            }
        if (lane < RPW * TT) {
            const int p = lane / TT, t = lane % TT;
            if (t < nc) out[((size_t)s * R_max + rbase + t) * N + n0 + p] = mine;
        }
        if (threadIdx.x == 0) s_item = next;     // everyone read item before the barrier above
        __syncthreads();                         // before xs and s_item are reused
    }
}

// ------------------------------------------------------------------------------------------------
// 3. a[r, j] = bf16(silu(gate) * up), gate/up = expert scale * sum of S partials.
__global__ void act_kernel(const float* __restrict__ P1, const int* __restrict__ total,
                           const int* __restrict__ route_exp, const float* __restrict__ gs,
                           int expert_offset, int S, int R_max, __nv_bfloat16* __restrict__ a) {
    const int r = blockIdx.x;
    if (r >= *total) return;
    const float g = gs[expert_offset + route_exp[r]];
    for (int j = threadIdx.x; j < INTER; j += blockDim.x) {
        float gate = 0.f, up = 0.f;
        for (int s = 0; s < S; ++s) {
            const float* row = P1 + ((size_t)s * R_max + r) * (2 * INTER);
            gate += row[j];
            up += row[INTER + j];
        }
        gate *= g; up *= g;
        const float silu = gate / (1.f + expf(-gate));
        a[(size_t)r * INTER + j] = __float2bfloat16(silu * up);
    }
}

// ------------------------------------------------------------------------------------------------
// 5. One block (256 threads, 16 columns each) per token.
constexpr int FIN_THREADS = 256;
constexpr int FIN_COLS = HIDDEN / FIN_THREADS;

__global__ void __launch_bounds__(FIN_THREADS)
finalize_kernel(const float* __restrict__ P2, const int* __restrict__ route_of,
                const int* __restrict__ route_exp, const float* __restrict__ tw,
                const float* __restrict__ gs, const __nv_bfloat16* __restrict__ norm_w,
                int expert_offset, int S, int R_max, float eps,
                __nv_bfloat16* __restrict__ out) {
    __shared__ float red[FIN_THREADS / 32];
    const int t = blockIdx.x;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    float o[FIN_COLS];
    #pragma unroll
    for (int i = 0; i < FIN_COLS; ++i) o[i] = 0.f;

    for (int slot = 0; slot < TOP_K; ++slot) {
        const int r = route_of[t * TOP_K + slot];
        if (r < 0) continue;                     // uniform across the block
        const float g = gs[expert_offset + route_exp[r]];
        float y[FIN_COLS];
        float ss = 0.f;
        #pragma unroll
        for (int i = 0; i < FIN_COLS; ++i) {
            const int j = threadIdx.x + i * FIN_THREADS;
            float v = 0.f;
            for (int s = 0; s < S; ++s) v += P2[((size_t)s * R_max + r) * HIDDEN + j];
            v = __bfloat162float(__float2bfloat16(v * g));        // y = bf16(y)
            v *= __bfloat162float(norm_w[j]);                       // * (1 + post_norm_w)
            y[i] = v;
            ss += v * v;
        }
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        float tot = 0.f;
        #pragma unroll
        for (int w = 0; w < FIN_THREADS / 32; ++w) tot += red[w];
        __syncthreads();                         // red is reused by the next slot
        const float scale = tw[t * TOP_K + slot] * rsqrtf(tot / HIDDEN + eps);
        #pragma unroll
        for (int i = 0; i < FIN_COLS; ++i) o[i] = fmaf(scale, y[i], o[i]);
    }
    #pragma unroll
    for (int i = 0; i < FIN_COLS; ++i)
        out[(size_t)t * HIDDEN + threadIdx.x + i * FIN_THREADS] = __float2bfloat16(o[i]);
}

// ------------------------------------------------------------------------------------------------
constexpr int MAX_SMEM = 8 * HIDDEN * 2;   // TT = 8, S = 1: 64 KiB

// Registers decide how many CTAs fit per SM; MINB asks the compiler for at least that many.
#define GEMM_VARIANTS(X) X(1, 3) X(2, 2) X(4, 2) X(8, 2)

void init_kernels() {
#define SET_SMEM(tt, minb) \
    C10_CUDA_CHECK(cudaFuncSetAttribute(gemm_splitk_kernel<tt, minb>, \
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, MAX_SMEM));
    GEMM_VARIANTS(SET_SMEM)
#undef SET_SMEM
}

template <int TT, int MINB>
static void launch_gemm_tt(const __nv_bfloat16* act, const int* route_tok, const at::Tensor& w,
                           const at::Tensor& sf, const Meta& m, int* ctr, int expert_offset,
                           int N, int K, int S, int R_max, float* out, cudaStream_t stream) {
    auto kernel = gemm_splitk_kernel<TT, MINB>;
    const int threads = WARPS * 32;
    const size_t smem = (size_t)TT * (K / S) * sizeof(__nv_bfloat16);
    static int sms = 0;
    if (sms == 0) {
        int dev; C10_CUDA_CHECK(cudaGetDevice(&dev));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    }
    int per_sm = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, threads, smem));
    const int grid = sms * (per_sm > 0 ? per_sm : 1);
    kernel<<<grid, threads, smem, stream>>>(
        act, route_tok, w.data_ptr<uint8_t>(),
        reinterpret_cast<const uint8_t*>(sf.data_ptr()),
        m, ctr, expert_offset, N, K, S, R_max, out);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void launch_gemm(int tt, const __nv_bfloat16* act, const int* route_tok,
                        const at::Tensor& w, const at::Tensor& sf, const Meta& m, int* ctr,
                        int expert_offset, int N, int K, int S, int R_max, float* out,
                        cudaStream_t stream) {
#define CASE(t, minb) \
    if (tt == t) return launch_gemm_tt<t, minb>(act, route_tok, w, sf, m, ctr, expert_offset, \
                                                N, K, S, R_max, out, stream);
    GEMM_VARIANTS(CASE)
#undef CASE
    TORCH_CHECK(false, "tt must be 1, 2, 4 or 8");
}

at::Tensor moe_forward(at::Tensor x, at::Tensor ids, at::Tensor tw,
                       at::Tensor w13, at::Tensor w13_sf, at::Tensor w13_gs,
                       at::Tensor w2, at::Tensor w2_sf, at::Tensor w2_gs,
                       at::Tensor norm_w, int64_t expert_offset, int64_t split_k, int64_t tt,
                       double eps) {
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    const int M = x.size(0);
    const int S = split_k;
    const int R_max = M * TOP_K;
    TORCH_CHECK(HIDDEN % (1024 * S) == 0 && INTER % (1024 * S) == 0, "bad split_k");

    auto i32 = x.options().dtype(at::kInt);
    auto f32 = x.options().dtype(at::kFloat);
    auto meta = at::empty({2 * NUM_LOCAL + 2 + NUM_LOCAL + (NUM_LOCAL + 1) + 2 + 3 * R_max}, i32);
    Meta m;
    m.counts = meta.data_ptr<int>();
    m.offsets = m.counts + NUM_LOCAL;
    m.total = m.offsets + NUM_LOCAL;
    m.n_active = m.total + 1;
    m.act_e = m.n_active + 1;
    m.act_choff = m.act_e + NUM_LOCAL;
    m.ctr = m.act_choff + NUM_LOCAL + 1;
    m.route_tok = m.ctr + 2;
    m.route_exp = m.route_tok + R_max;
    m.route_of = m.route_exp + R_max;

    auto P1 = at::empty({S, R_max, 2 * INTER}, f32);
    auto a = at::empty({R_max, INTER}, x.options());
    auto P2 = at::empty({S, R_max, HIDDEN}, f32);
    auto out = at::empty({M, HIDDEN}, x.options());
    if (M == 0) return out;

    route_kernel<<<1, NUM_LOCAL * 32, 0, stream>>>(ids.data_ptr<int32_t>(), M, expert_offset,
                                                    (int)tt, m);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    auto ap = reinterpret_cast<__nv_bfloat16*>(a.data_ptr<at::BFloat16>());

    launch_gemm(tt, xp, m.route_tok, w13, w13_sf, m, m.ctr + 0, expert_offset,
                2 * INTER, HIDDEN, S, R_max, P1.data_ptr<float>(), stream);

    act_kernel<<<R_max, 256, 0, stream>>>(P1.data_ptr<float>(), m.total, m.route_exp,
                                          w13_gs.data_ptr<float>(), expert_offset, S, R_max, ap);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    launch_gemm(tt, ap, nullptr, w2, w2_sf, m, m.ctr + 1, expert_offset,
                HIDDEN, INTER, S, R_max, P2.data_ptr<float>(), stream);

    finalize_kernel<<<M, FIN_THREADS, 0, stream>>>(
        P2.data_ptr<float>(), m.route_of, m.route_exp, tw.data_ptr<float>(),
        w2_gs.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr<at::BFloat16>()),
        expert_offset, S, R_max, (float)eps,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


def _build():
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name="moe_splitk_v2",
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["init_kernels", "moe_forward"],
        extra_cuda_cflags=["-O3", "-lineinfo"],   # no --use_fast_math
    )


def prepare(weights) -> Any:
    ops = _build()
    ops.init_kernels()
    return {
        "ops": ops,
        "w13": weights["w13"].contiguous(),
        "w13_sf": weights["w13_sf"].contiguous(),
        "w13_gs": weights["w13_gs"].float().contiguous(),
        "w2": weights["w2"].contiguous(),
        "w2_sf": weights["w2_sf"].contiguous(),
        "w2_gs": weights["w2_gs"].float().contiguous(),
        # As SGLang: the effective norm weight is (1 + post_norm_w) rounded to bfloat16.
        "norm_w": (weights["post_norm_w"] + 1.0).to(torch.bfloat16).contiguous(),
    }


def kernel_fn(data, state) -> torch.Tensor:
    cfg = data["config"]
    split_k = _SPLIT_K_OVERRIDE or SPLIT_K.get(cfg["M"], DEFAULT_SPLIT_K)
    return state["ops"].moe_forward(
        data["hidden_states"].contiguous(),
        data["topk_ids"].to(torch.int32).contiguous(),
        data["topk_weights"].to(torch.float32).contiguous(),
        state["w13"], state["w13_sf"], state["w13_gs"],
        state["w2"], state["w2_sf"], state["w2_gs"],
        state["norm_w"], cfg["local_expert_offset"], split_k, _routes_per_chunk(cfg["M"]),
        cfg["post_norm_eps"],
    )
