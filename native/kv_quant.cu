#include <cuda_fp16.h>

// A block produces one aligned GGML q8_0 or q4_0 block.
__device__ void quantize_block(const float * x, unsigned char * out, int type) {
    float amax = 0.0f;
    float max_with_sign = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float ax = fabsf(x[i]);
        if (ax > amax) {
            amax = ax;
            max_with_sign = x[i];
        }
    }
    const float d = type == 8 ? amax / 127.0f : max_with_sign / -8.0f;
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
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

extern "C" __global__ void kv_quantize_f16(const __half * src, unsigned char * dst, int blocks, int type) {
    const int block = blockIdx.x * blockDim.x + threadIdx.x;
    if (block >= blocks) return;
    float x[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) x[i] = __half2float(src[block * 32 + i]);
    quantize_block(x, dst + block * (type == 8 ? 34 : 18), type);
}

// E4M3FN uses a finite range of [-448, 448] and no infinity code.
__device__ float read_e4m3(unsigned char b) {
    const int exponent = (b >> 3) & 0xf;
    const int mantissa = b & 7;
    if ((b & 0x7f) == 0x7f) return nanf("");
    const float value = exponent ? ldexpf(float(8 + mantissa), exponent - 10) : float(mantissa) / 512.0f;
    return b & 0x80 ? -value : value;
}

__device__ unsigned char write_e4m3(float x) {
    const unsigned char sign = signbit(x) ? 0x80 : 0;
    x = fabsf(x);
    if (isnan(x)) return 0x7f;
    if (x >= 448.0f) return sign | 0x7e;
    if (x < 0.015625f) return sign | __float2int_rn(x * 512.0f);
    int exp;
    const float fraction = frexpf(x, &exp);
    return sign | (((exp + 6) << 3) + __float2int_rn((fraction * 2.0f - 1.0f) * 8.0f));
}

extern "C" __global__ void kv_live_convert(const void * src, void * dst, int blocks, int src_type, int dst_type) {
    const int block = blockIdx.x * blockDim.x + threadIdx.x;
    if (block >= blocks) return;
    const int first = block * 32;
    float x[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int idx = first + i;
        x[i] = src_type == 1 ? __half2float(static_cast<const __half *>(src)[idx])
                            : read_e4m3(static_cast<const unsigned char *>(src)[idx]);
    }
    if (dst_type == 1) {
        for (int i = 0; i < 32; ++i) static_cast<__half *>(dst)[first + i] = __float2half_rn(x[i]);
    } else if (dst_type == 43) {
        for (int i = 0; i < 32; ++i) static_cast<unsigned char *>(dst)[first + i] = write_e4m3(x[i]);
    } else {
        quantize_block(x, static_cast<unsigned char *>(dst) + block * (dst_type == 8 ? 34 : 18), dst_type);
    }
}
