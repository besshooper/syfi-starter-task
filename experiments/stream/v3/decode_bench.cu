// Decode microbenchmark for checkpoint 2: can a different lossless bit layout make checkpoint 1's
// bf16 decode cheaper? Everything stays bf16 (activations and MMA), as the README requires.
//
//   bits     checkpoint 1's decode (Marlin-style). Each nibble is [s e1 e0 m]; per output
//            a = (q<<x & SGN) | (q>>y & MAG). A LOP3 takes one immediate, so the two masks cost
//            2 LOP3 per output, plus ~2 shifts. Compiled: ~8.5 LOP3 + ~8 shifts per word.
//   layout   new layout from prepare(): in each 16-bit half of a code word, the four 3-bit
//            magnitudes sit in bits 0-11 (code j at bits 3j..3j+2) and the four signs in bits
//            12-15 (code 0 -> 13, 1 -> 12, 2 -> 15, 3 -> 14). Chosen by exhaustive search
//            (layout_search.py): outputs 1 and 2 take sign and magnitude from one
//            shifted copy (1 LOP3 with mask SGN|MAG); outputs 0 and 3 need 2 LOP3.
//            5 shifts + 6 LOP3 per word, against ~16.5 compiled for `bits`.
//   layout_asm  the same, written in PTX so the compiler keeps the intended instruction pattern.
//
// Every loop iteration a lane reads one uint4 (4 words = 32 codes) and one scale word from shared
// memory, as the real kernel does, decodes 4 A fragments (bf16x2 multiply by the block scale)
// and issues 4 independent bf16 mma.sync. Run at 16 warps/SM (checkpoint 1's occupancy) and 32.
// Also checks that `layout` and `layout_asm` decode every code in every position exactly.
//
// Build:  nvcc -O3 -gencode arch=compute_100a,code=sm_100a -o decode_bench decode_bench.cu
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cuda_bf16.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); return 1; } } while (0)

constexpr int WORDS = 2048;     // 8 KB of codes in shared memory per CTA
constexpr int ITERS = 4096;
constexpr uint32_t SGN = 0x80008000u, MAG = 0x01C001C0u;

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
    uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Scale broadcast, as checkpoint 1: byte K -> bf16x2 {S, S}, S = 0x7000 + (b << 4) = s * 2^118.
template <int K>
__device__ __forceinline__ uint32_t scale_bc(uint32_t word) {
    uint32_t x;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(x) : "r"(word), "n"(0x4040 | K | (K << 8)));
    return x * 16u + 0x70007000u;
}

// --- raw decodes: 8 codes -> 4 bf16x2 holding code * 2^-126 (before the scale multiply)
__device__ __forceinline__ void raw_bits(uint32_t q, uint32_t (&a)[4]) {      // checkpoint 1
    a[0] = ( q        & SGN) | ((q >> 6) & MAG);
    a[1] = ((q << 4)  & SGN) | ((q >> 2) & MAG);
    a[2] = ((q << 8)  & SGN) | ((q << 2) & MAG);
    a[3] = ((q << 12) & SGN) | ((q << 6) & MAG);
}
__device__ __forceinline__ void raw_layout(uint32_t q, uint32_t (&a)[4]) {
    a[0] = ((q << 2) & SGN) | ((q << 6) & MAG);      // mag bits 0-2,  sign 13
    a[1] = (q << 3) & (SGN | MAG);                   // mag bits 3-5,  sign 12
    a[2] = q & (SGN | MAG);                          // mag bits 6-8,  sign 15
    a[3] = ((q << 1) & SGN) | ((q >> 3) & MAG);      // mag bits 9-11, sign 14
}
__device__ __forceinline__ void raw_layout_asm(uint32_t q, uint32_t (&a)[4]) {
    // lop3 LUT 0xEA = (a & b) | c; 0xC0 = a & b.
    asm("{\n\t.reg .b32 s1, s2, s3, s6, r3, m0, m3;\n\t"
        "shl.b32 s1, %4, 1;\n\t"
        "shl.b32 s2, %4, 2;\n\t"
        "shl.b32 s3, %4, 3;\n\t"
        "shl.b32 s6, %4, 6;\n\t"
        "shr.u32 r3, %4, 3;\n\t"
        "lop3.b32 m0, s6, %5, 0, 0xC0;\n\t"
        "lop3.b32 %0, s2, %6, m0, 0xEA;\n\t"
        "lop3.b32 %1, s3, %7, 0, 0xC0;\n\t"
        "lop3.b32 %2, %4, %7, 0, 0xC0;\n\t"
        "lop3.b32 m3, r3, %5, 0, 0xC0;\n\t"
        "lop3.b32 %3, s1, %6, m3, 0xEA;\n\t}"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
        : "r"(q), "n"(MAG), "n"(SGN), "n"(SGN | MAG));
}
template <int MODE>
__device__ __forceinline__ void raw(uint32_t q, uint32_t (&a)[4]) {
    if (MODE == 0) raw_bits(q, a);
    else if (MODE == 1) raw_layout(q, a);
    else raw_layout_asm(q, a);
}

template <int MODE>
__global__ void __launch_bounds__(256) bench(const uint32_t* __restrict__ src, float* __restrict__ out) {
    __shared__ __align__(16) uint32_t sm[WORDS];
    __shared__ uint32_t ssc[256];
    for (int i = threadIdx.x; i < WORDS; i += blockDim.x) sm[i] = src[i];
    ssc[threadIdx.x] = src[WORDS + threadIdx.x];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const uint32_t b0 = 0x3f803f80u ^ lane, b1 = 0x3f803f80u + lane;
    float d[4][4] = {};
    const uint4* s4 = reinterpret_cast<const uint4*>(sm);
#pragma unroll 2
    for (int it = 0; it < ITERS; ++it) {
        const int idx = (it * 32 + lane) & (WORDS / 4 - 1);
        const uint4 q = s4[idx];
        const uint32_t w = ssc[idx & 255];
        const uint32_t qs[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t sg = (j & 1) ? scale_bc<2>(w) : scale_bc<0>(w);
            const uint32_t sg8 = (j & 1) ? scale_bc<3>(w) : scale_bc<1>(w);
            uint32_t a[4];
            raw<MODE>(qs[j], a);
            a[0] = mul_bf16x2(a[0], sg);
            a[1] = mul_bf16x2(a[1], sg8);
            a[2] = mul_bf16x2(a[2], sg);
            a[3] = mul_bf16x2(a[3], sg8);
            mma_bf16(d[j], a, b0, b1);
        }
    }
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) acc += d[j][0] + d[j][1] + d[j][2] + d[j][3];
    if (__float_as_uint(acc) == 0x9e3779b9u) out[0] = acc;   // ~never true; keeps the loop alive
}

// Exactness of the new layout: raw decode * bf16 2^126 must give exactly the code values.
template <int MODE>
__global__ void exact(const uint32_t* q, float* got, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t a[4];
    raw<MODE>(q[i], a);
    for (int j = 0; j < 4; ++j) {
        const uint32_t v = mul_bf16x2(a[j], 0x7E807E80u);     // bf16 2^126 in both halves
        got[8 * i + 2 * j] = __uint_as_float(v << 16);
        got[8 * i + 2 * j + 1] = __uint_as_float(v & 0xFFFF0000u);
    }
}

static float e2m1(int c) {
    const float mag[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    return (c & 8) ? -mag[c & 7] : mag[c & 7];
}
// Reference for the new layout: output j, half h -> code (sign at SIGNPOS[j], magnitude at 3j).
static float layout_ref(uint32_t q, int j, int h) {
    static const int SIGNPOS[4] = {13, 12, 15, 14};
    const uint32_t half = (q >> (16 * h)) & 0xFFFFu;
    const int code = (int)(((half >> SIGNPOS[j]) & 1u) << 3 | ((half >> (3 * j)) & 7u));
    return e2m1(code);
}

template <int MODE>
static int check(const char* name) {
    const int n = 1 << 16;                       // every 16-bit half pattern, in both halves
    static uint32_t h[1 << 16];
    for (int i = 0; i < n; ++i) h[i] = (uint32_t)i | ((uint32_t)(i * 40503u & 0xFFFFu) << 16);
    uint32_t* dq; float* dg;
    CK(cudaMalloc(&dq, n * 4)); CK(cudaMalloc(&dg, n * 32));
    CK(cudaMemcpy(dq, h, n * 4, cudaMemcpyHostToDevice));
    exact<MODE><<<(n + 255) / 256, 256>>>(dq, dg, n);
    CK(cudaDeviceSynchronize());
    static float got[(1 << 16) * 8];
    CK(cudaMemcpy(got, dg, n * 32, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < 4; ++j)
            for (int hh = 0; hh < 2; ++hh) {
                const float g = got[8 * i + 2 * j + hh], w = layout_ref(h[i], j, hh);
                if (g != w) { if (bad < 3) printf("  %s mismatch word %08x out %d half %d: got %g want %g\n", name, h[i], j, hh, g, w); ++bad; }
            }
    printf("exactness %-10s: %d mismatches over %d codes\n", name, bad, n * 8);
    CK(cudaFree(dq)); CK(cudaFree(dg));
    return 0;
}

template <int MODE>
static int run(const char* name, const uint32_t* src, float* out, int warps_per_sm, int sms) {
    const int ctas_per_sm = warps_per_sm / 8;
    CK(cudaFuncSetAttribute(bench<MODE>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    const int grid = sms * ctas_per_sm;
    bench<MODE><<<grid, 256>>>(src, out);
    CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    float best = 1e30f;
    for (int r = 0; r < 5; ++r) {
        CK(cudaEventRecord(e0));
        bench<MODE><<<grid, 256>>>(src, out);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        if (ms < best) best = ms;
    }
    const double weights = (double)grid * 256 * ITERS * 32;
    printf("  %-10s %2d warps/SM: %8.3f ms  %7.1f Gweight/s  %6.2f weight/ns/SM\n",
           name, warps_per_sm, best, weights / best / 1e6, weights / best / 1e6 / sms);
    return 0;
}

int main() {
    int dev = 0, sms = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    printf("SMs %d\n", sms);
    if (check<1>("layout") || check<2>("layout_asm")) return 1;

    const int n = WORDS + 256;
    static uint32_t h[WORDS + 256];
    uint32_t x = 12345;
    for (int i = 0; i < n; ++i) { x = x * 1664525u + 1013904223u; h[i] = x; }
    for (int i = WORDS; i < n; ++i) h[i] = (h[i] & 0x7f7f7f7fu) | 0x60606060u;  // in-range scale bytes
    uint32_t* src; float* out;
    CK(cudaMalloc(&src, n * 4)); CK(cudaMalloc(&out, 4));
    CK(cudaMemcpy(src, h, n * 4, cudaMemcpyHostToDevice));
    printf("decode + bf16 mma throughput (%d iterations x 32 weights per lane):\n", ITERS);
    for (int w : {16, 32}) {
        if (run<0>("bits", src, out, w, sms)) return 1;
        if (run<1>("layout", src, out, w, sms)) return 1;
        if (run<2>("layout_asm", src, out, w, sms)) return 1;
    }
    return 0;
}
