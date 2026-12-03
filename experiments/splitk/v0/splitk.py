r"""Draft v0: route-grouped, split-K NVFP4 MoE expert block on CUDA cores.

Pipeline (five launches, all on the current stream, graph-safe):

  1. route_kernel     one block. For each of the 32 local experts, list the routes that land on
                      it (deterministic order via warp ballots). Writes per-expert counts/offsets,
                      a compact route list (token, expert), and route_of[t, slot] -> route or -1.
  2. gemm_splitk      w13 projection. Grid (N/32 row tiles, S K-splits, 32 experts). A CTA
                      stages up to TT=8 routes' activations for its K-slice in shared memory,
                      decodes its 32 weight rows once per chunk, and writes FP32 partial sums
                      P1[s, route, n]. CTAs of experts with no routes exit at once.
  3. act_kernel       sum the S partials, apply the expert scale, a = bf16(silu(gate) * up).
  4. gemm_splitk      w2 projection on a, same kernel -> P2[s, route, n].
  5. finalize_kernel  one block per token: sum partials, apply scale, round to bf16,
                      * (1 + post_norm_w), RMS-normalise, weight by the route weight, sum the
                      token's routes, write bf16.

SPLIT_K sets S per batch size (a shape branch, which the rules allow). S=1 means no split.
Split-K shortens each CTA's K loop and shrinks its shared-memory footprint (64 KiB / S), so more
CTAs fit per SM, at the price of writing and re-reading S FP32 partials per route. Measure it.

Known limits of this draft (things to profile, not fixed here):
  - CUDA-core FMAs, no tensor cores: expected to lose to Marlin at M=128/256.
  - Weights are re-read (from L2, hopefully) for every chunk of 8 routes of an expert.
  - The grid always covers 32 experts; empty experts' CTAs exit early but still launch.
  - The decode uses a 16-entry shared-memory table (no ALU tricks yet).
"""

from __future__ import annotations

from typing import Any

import torch

# K-splits per batch size. Must divide 4096 / 256 = 16 (so 1, 2, 4, 8, 16). Tune by measurement.
SPLIT_K = {1: 4, 8: 4, 16: 2, 32: 2, 128: 1, 256: 1}
DEFAULT_SPLIT_K = 1

_CPP = r"""
void init_kernels();
at::Tensor moe_forward(at::Tensor x, at::Tensor ids, at::Tensor tw,
                       at::Tensor w13, at::Tensor w13_sf, at::Tensor w13_gs,
                       at::Tensor w2, at::Tensor w2_sf, at::Tensor w2_gs,
                       at::Tensor norm_w, int64_t expert_offset, int64_t split_k, double eps);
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
__global__ void route_kernel(const int32_t* __restrict__ ids, int M, int expert_offset,
                             int* __restrict__ counts, int* __restrict__ offsets,
                             int* __restrict__ total,
                             int* __restrict__ route_tok, int* __restrict__ route_exp,
                             int* __restrict__ route_of) {
    __shared__ int s_count[NUM_LOCAL];
    __shared__ int s_off[NUM_LOCAL];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int e = warp;
    const int ge = expert_offset + e;

    for (int i = threadIdx.x; i < M * TOP_K; i += blockDim.x) route_of[i] = -1;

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
        *total = acc;
    }
    __syncthreads();
    if (lane == 0) { counts[e] = s_count[e]; offsets[e] = s_off[e]; }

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
            route_tok[r] = t;
            route_exp[r] = e;
            route_of[t * TOP_K + slot] = r;
        }
        rank += __popc(mask);
    }
}

// ------------------------------------------------------------------------------------------------
// 2/4. Split-K grouped GEMV-ish kernel.
//   out[s, r, n] = sum_{k in slice s} act(r)[k] * code(n, k) * sf(n, k/16)   (no expert scale)
// act(r) = x[route_tok[r]] if gather else a[r].
constexpr int TT = 8;                 // routes per chunk
constexpr int RPW = 4;                // weight rows per warp
constexpr int WARPS = 8;
constexpr int ROWS = RPW * WARPS;     // 32 rows per CTA
static_assert(RPW * TT == 32, "one output per lane after the warp reduction");

__device__ __forceinline__ void bf16x8_to_float(uint4 v, float* f) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 p = __bfloat1622float2(h[i]);
        f[2 * i] = p.x; f[2 * i + 1] = p.y;
    }
}

__global__ void __launch_bounds__(WARPS * 32)
gemm_splitk_kernel(const __nv_bfloat16* __restrict__ act, const int* __restrict__ route_tok,
                   const uint8_t* __restrict__ codes, const __nv_fp8_e4m3* __restrict__ sf,
                   const int* __restrict__ counts, const int* __restrict__ offsets,
                   int expert_offset, int N, int K, int R_max, float* __restrict__ out) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw);   // [TT][KS]
    __shared__ float lut[16];

    const int e = blockIdx.z;
    const int cnt = counts[e];
    if (cnt == 0) return;                       // uniform across the CTA
    const int roff = offsets[e];
    const int ge = expert_offset + e;

    const int S = gridDim.y, s = blockIdx.y;
    const int KS = K / S, k0 = s * KS;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int n0 = blockIdx.x * ROWS + warp * RPW;

    if (threadIdx.x < 16) {
        const float mags[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        const float m = mags[threadIdx.x & 7];
        lut[threadIdx.x] = (threadIdx.x & 8) ? -m : m;
    }

    const size_t row_bytes = K / 2, row_sf = K / 16;
    const uint8_t* wrow = codes + ((size_t)ge * N + n0) * row_bytes;
    const __nv_fp8_e4m3* srow = sf + ((size_t)ge * N + n0) * row_sf;

    for (int c0 = 0; c0 < cnt; c0 += TT) {
        const int nc = min(TT, cnt - c0);
        // Stage activations for this chunk's routes, K-slice only, 8 bf16 per uint4.
        const int vec_per_row = KS / 8;
        for (int i = threadIdx.x; i < TT * vec_per_row; i += blockDim.x) {
            const int t = i / vec_per_row, v = i % vec_per_row;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (t < nc) {
                const int r = roff + c0 + t;
                const int row = route_tok ? route_tok[r] : r;
                val = reinterpret_cast<const uint4*>(act + (size_t)row * K + k0)[v];
            }
            reinterpret_cast<uint4*>(xs)[t * vec_per_row + v] = val;
        }
        __syncthreads();

        float acc[RPW][TT];
        #pragma unroll
        for (int p = 0; p < RPW; ++p)
            #pragma unroll
            for (int t = 0; t < TT; ++t) acc[p][t] = 0.f;

        // Each lane covers 8 consecutive k (one uint32 of codes, half a scale block) per step;
        // a warp covers 256 k per step, reading 128 contiguous bytes per row.
        #pragma unroll 2
        for (int kk = lane * 8; kk < KS; kk += 256) {
            float xv[TT][8];
            #pragma unroll
            for (int t = 0; t < TT; ++t)
                bf16x8_to_float(reinterpret_cast<const uint4*>(xs + t * KS + kk)[0], xv[t]);
            const int k = k0 + kk;
            #pragma unroll
            for (int p = 0; p < RPW; ++p) {
                const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(wrow + p * row_bytes + k / 2));
                const float scale = float(srow[p * row_sf + k / 16]);
                float v[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = lut[(w >> (4 * i)) & 0xF];  // low nibble = even k
                #pragma unroll
                for (int t = 0; t < TT; ++t) {
                    float d = 0.f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) d = fmaf(v[i], xv[t][i], d);
                    acc[p][t] = fmaf(scale, d, acc[p][t]);
                }
            }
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
        const int p = lane / TT, t = lane % TT;
        if (t < nc) out[((size_t)s * R_max + roff + c0 + t) * N + n0 + p] = mine;
        __syncthreads();                         // before xs is overwritten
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
constexpr int MAX_SMEM = TT * HIDDEN * 2;   // S = 1: 64 KiB

void init_kernels() {
    C10_CUDA_CHECK(cudaFuncSetAttribute(gemm_splitk_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, MAX_SMEM));
}

static void launch_gemm(const __nv_bfloat16* act, const int* route_tok, const at::Tensor& w,
                        const at::Tensor& sf, const int* counts, const int* offsets,
                        int expert_offset, int N, int K, int S, int R_max, float* out,
                        cudaStream_t stream) {
    const dim3 grid(N / ROWS, S, NUM_LOCAL);
    const size_t smem = (size_t)TT * (K / S) * sizeof(__nv_bfloat16);
    gemm_splitk_kernel<<<grid, WARPS * 32, smem, stream>>>(
        act, route_tok, w.data_ptr<uint8_t>(),
        reinterpret_cast<const __nv_fp8_e4m3*>(sf.data_ptr()),
        counts, offsets, expert_offset, N, K, R_max, out);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor moe_forward(at::Tensor x, at::Tensor ids, at::Tensor tw,
                       at::Tensor w13, at::Tensor w13_sf, at::Tensor w13_gs,
                       at::Tensor w2, at::Tensor w2_sf, at::Tensor w2_gs,
                       at::Tensor norm_w, int64_t expert_offset, int64_t split_k, double eps) {
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    const int M = x.size(0);
    const int S = split_k;
    const int R_max = M * TOP_K;
    TORCH_CHECK(HIDDEN % (256 * S) == 0 && INTER % (256 * S) == 0, "bad split_k");

    auto i32 = x.options().dtype(at::kInt);
    auto f32 = x.options().dtype(at::kFloat);
    auto meta = at::empty({3 * NUM_LOCAL + 1 + 3 * R_max}, i32);
    int* counts = meta.data_ptr<int>();
    int* offsets = counts + NUM_LOCAL;
    int* total = offsets + NUM_LOCAL;
    int* route_tok = total + 1;
    int* route_exp = route_tok + R_max;
    int* route_of = route_exp + R_max;

    auto P1 = at::empty({S, R_max, 2 * INTER}, f32);
    auto a = at::empty({R_max, INTER}, x.options());
    auto P2 = at::empty({S, R_max, HIDDEN}, f32);
    auto out = at::empty({M, HIDDEN}, x.options());
    if (M == 0) return out;

    route_kernel<<<1, NUM_LOCAL * 32, 0, stream>>>(
        ids.data_ptr<int32_t>(), M, expert_offset, counts, offsets, total,
        route_tok, route_exp, route_of);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    auto ap = reinterpret_cast<__nv_bfloat16*>(a.data_ptr<at::BFloat16>());

    launch_gemm(xp, route_tok, w13, w13_sf, counts, offsets, expert_offset,
                2 * INTER, HIDDEN, S, R_max, P1.data_ptr<float>(), stream);

    act_kernel<<<R_max, 256, 0, stream>>>(P1.data_ptr<float>(), total, route_exp,
                                          w13_gs.data_ptr<float>(), expert_offset, S, R_max, ap);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    launch_gemm(ap, nullptr, w2, w2_sf, counts, offsets, expert_offset,
                HIDDEN, INTER, S, R_max, P2.data_ptr<float>(), stream);

    finalize_kernel<<<M, FIN_THREADS, 0, stream>>>(
        P2.data_ptr<float>(), route_of, route_exp, tw.data_ptr<float>(),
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
        name="moe_splitk_v0_frozen",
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
    split_k = SPLIT_K.get(cfg["M"], DEFAULT_SPLIT_K)
    return state["ops"].moe_forward(
        data["hidden_states"].contiguous(),
        data["topk_ids"].to(torch.int32).contiguous(),
        data["topk_weights"].to(torch.float32).contiguous(),
        state["w13"], state["w13_sf"], state["w13_gs"],
        state["w2"], state["w2_sf"], state["w2_gs"],
        state["norm_w"], cfg["local_expert_offset"], split_k, cfg["post_norm_eps"],
    )
