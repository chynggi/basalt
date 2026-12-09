// tools/convert/mxfp8_cuda.cu - checkpoint.mxfp8_matrix on the GPU: BF16 rows -> MXFP8 (type 46) blocks.
// One thread per 32-value group, the same arithmetic in the same order as the numpy reference (float64 for the scale
// search and the E4M3 rounding, the table read as float32 the way np.searchsorted reads it), so the output is
// bit-identical to it.
// Build (Linux): nvcc -O3 -fmad=false -arch=sm_120 --shared -fPIC -o libmxfp8_cuda.so mxfp8_cuda.cu
// Build (Windows): nvcc -O3 -fmad=false -arch=sm_120 --shared -o libmxfp8_cuda.dll mxfp8_cuda.cu
#include <cuda_runtime.h>

#include <cstdint>

#ifdef _WIN32
#define BASALT_EXPORT __declspec(dllexport)
#else
#define BASALT_EXPORT __attribute__((visibility("default")))
#endif

namespace {

__constant__ float kE4[127];                 // the finite non-negative E4M3 values (codes 0..126), ascending

// E4M3 code nearest x (non-negative, float64), ties to the even code, saturating at 448: checkpoint_qwen35.ue4m3_round.
// x is compared as float32 against the float32 table (np.searchsorted casts the keys), the two neighbours in double.
__device__ inline int ue4m3_round(double xd) {
    const float x = (float) fmin(xd, 448.0);
    int lo = 0, hi = 127;                    // first i with kE4[i] >= x
    while (lo < hi) {
        const int m = (lo + hi) >> 1;
        if (kE4[m] < x) lo = m + 1; else hi = m;
    }
    const int i = min(max(lo, 1), 126);
    const double l = (double) kE4[i - 1], h = (double) kE4[i], v = (double) xd;
    const bool up = (v - l > h - v) || ((v - l == h - v) && (i % 2 == 0));
    return up ? i : i - 1;
}

// UE8M0 exponent for a block: the smallest power of two that brings amax within 448 (checkpoint.mxfp8_matrix).
__device__ inline int ue8m0_exponent(double amax) {
    int e = 0;
    (void) frexp(amax / 448.0, &e);
    if (amax <= ldexp(448.0, e - 1)) --e;
    if (amax > ldexp(448.0, e)) ++e;
    e = amax > 0.0 ? e : -127;
    return max(-127, min(127, e));
}

// blocks: rows * cols / 32 groups; out: a 128-value block is its 4 scale bytes then its 128 code bytes.
__global__ void mxfp8_kernel(const uint16_t* __restrict__ w, int64_t groups, uint8_t* __restrict__ out) {
    const int64_t gi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= groups) return;
    double v[32];
    double amax = 0.0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        v[j] = (double) __uint_as_float((uint32_t) w[gi * 32 + j] << 16);
        const double a = fabs(v[j]);
        amax = fmax(amax, a);
    }
    const int e = ue8m0_exponent(amax);
    uint8_t* blk = out + (gi >> 2) * 132;     // the 128-value block
    const int s = (int) (gi & 3);
    blk[s] = (uint8_t) (e + 127);
    uint8_t* codes = blk + 4 + 32 * s;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const double x = ldexp(v[j], -e);
        const int c = ue4m3_round(fabs(x));
        codes[j] = (uint8_t) (c | ((x < 0.0 && c > 0) ? 0x80 : 0));
    }
}

uint16_t* d_w = nullptr;
uint8_t* d_out = nullptr;
int64_t cap_n = 0;                           // values
int64_t cap_out = 0;                         // bytes

}  // namespace

extern "C" {

// e4: the 127 finite non-negative E4M3 values (float32). 0 on success.
BASALT_EXPORT int mxfp8_init(const float* e4) {
    return cudaMemcpyToSymbol(kE4, e4, sizeof(float) * 127) == cudaSuccess ? 0 : 1;
}

// rows x cols BF16 (host) -> MXFP8 blocks (rows * cols * 132 / 128 bytes). 0 on success.
BASALT_EXPORT int mxfp8_rows(const uint16_t* w, int64_t rows, int64_t cols, uint8_t* out) {
    const int64_t n = rows * cols, groups = n / 32;
    if (n <= 0 || cols % 32 || n % 128) return 2;
    if (n > cap_n || groups * 132 / 4 > cap_out) {
        cudaFree(d_w); cudaFree(d_out);
        if (cudaMalloc(&d_w, n * 2) || cudaMalloc(&d_out, groups * 132 / 4)) return 3;
        cap_n = n;
        cap_out = groups * 132 / 4;
    }
    if (cudaMemcpy(d_w, w, n * 2, cudaMemcpyHostToDevice)) return 4;
    mxfp8_kernel<<<(unsigned) ((groups + 127) / 128), 128>>>(d_w, groups, d_out);
    if (cudaGetLastError()) return 5;
    if (cudaMemcpy(out, d_out, groups * 132 / 4, cudaMemcpyDeviceToHost)) return 6;
    return 0;
}

}
