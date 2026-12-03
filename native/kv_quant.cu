#include <cuda_fp16.h>

// GGML q8_0 and q4_0 blocks. One thread handles one independent block of 32.
extern "C" __global__ void kv_quantize_f16(const __half * src, unsigned char * dst,
                                           int blocks, int type) {
    const int block = blockIdx.x * blockDim.x + threadIdx.x;
    if (block >= blocks) return;
    float x[32];
    float amax = 0.0f;
    float max_with_sign = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        x[i] = __half2float(src[block * 32 + i]);
        const float ax = fabsf(x[i]);
        if (ax > amax) {
            amax = ax;
            max_with_sign = x[i];
        }
    }
    const float d = type == 8 ? amax / 127.0f : max_with_sign / -8.0f;
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    auto * out = dst + block * (type == 8 ? 34 : 18);
    *reinterpret_cast<__half *>(out) = __float2half_rn(d);
    if (type == 8) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            out[2 + i] = static_cast<unsigned char>(static_cast<signed char>(roundf(x[i] * inv)));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int lo = min(15, static_cast<int>(x[i] * inv + 8.5f));
            const int hi = min(15, static_cast<int>(x[i + 16] * inv + 8.5f));
            out[2 + i] = static_cast<unsigned char>(lo | (hi << 4));
        }
    }
}
