#pragma once
//
// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors
//
// 128-element warp Fast Walsh-Hadamard Transform primitives with zero-roundtrip
// BF16 <-> FP16/FP32 fusion and optional beta=1 residual accumulation.
//
// IMPORTANT: All `*_inner` functions index `scale` directly by lane `t` (no hidden
// `blockIdx.y` offset). Callers must pass `scale` already offset to the 128-element chunk.
//

#include "exl3_common.cuh"

namespace ninfer::ops::exl3 {

#if defined(__CUDACC__)

__device__ __forceinline__ void shuffle_had_f4x32(float& h0, float& h1, float& h2, float& h3,
                                                  int lane_id) {
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        std::uint32_t i0        = __float_as_uint(h0);
        std::uint32_t i1        = __float_as_uint(h1);
        std::uint32_t i2        = __float_as_uint(h2);
        std::uint32_t i3        = __float_as_uint(h3);
        const std::uint64_t h01 = static_cast<std::uint64_t>(i0) |
                                  (static_cast<std::uint64_t>(i1) << 32);
        const std::uint64_t h23 = static_cast<std::uint64_t>(i2) |
                                  (static_cast<std::uint64_t>(i3) << 32);
        const std::uint64_t ph01 = __shfl_xor_sync(0xffffffffu, h01, i);
        const std::uint64_t ph23 = __shfl_xor_sync(0xffffffffu, h23, i);
        const float ph0          = __uint_as_float(static_cast<std::uint32_t>(ph01 & 0xffffffffu));
        const float ph1          = __uint_as_float(static_cast<std::uint32_t>(ph01 >> 32));
        const float ph2          = __uint_as_float(static_cast<std::uint32_t>(ph23 & 0xffffffffu));
        const float ph3          = __uint_as_float(static_cast<std::uint32_t>(ph23 >> 32));
        const std::int32_t sfm   = -static_cast<std::int32_t>(lane_id & i) >> 31;
        i0 ^= static_cast<std::uint32_t>(sfm) & 0x80000000u;
        i1 ^= static_cast<std::uint32_t>(sfm) & 0x80000000u;
        i2 ^= static_cast<std::uint32_t>(sfm) & 0x80000000u;
        i3 ^= static_cast<std::uint32_t>(sfm) & 0x80000000u;
        h0 = __uint_as_float(i0) + ph0;
        h1 = __uint_as_float(i1) + ph1;
        h2 = __uint_as_float(i2) + ph2;
        h3 = __uint_as_float(i3) + ph3;
    }
}

__device__ __forceinline__ void shuffle_had_f2x32(float& v, float& w, int lane_id) {
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const std::uint64_t vw = static_cast<std::uint64_t>(__float_as_uint(v)) |
                                 (static_cast<std::uint64_t>(__float_as_uint(w)) << 32);
        const std::uint64_t pvw = __shfl_xor_sync(0xffffffffu, vw, i);
        const float pv          = __uint_as_float(static_cast<std::uint32_t>(pvw & 0xffffffffu));
        const float pw          = __uint_as_float(static_cast<std::uint32_t>(pvw >> 32));
        std::uint32_t vi        = __float_as_uint(v);
        std::uint32_t wi        = __float_as_uint(w);
        const std::int32_t sfm  = -static_cast<std::int32_t>(lane_id & i) >> 31;
        vi ^= static_cast<std::uint32_t>(sfm) & 0x80000000u;
        wi ^= static_cast<std::uint32_t>(sfm) & 0x80000000u;
        v = __uint_as_float(vi) + pv;
        w = __uint_as_float(wi) + pw;
    }
}

__device__ __forceinline__ half2 shuffle_had_h2x32(half2 v, int lane_id) {
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const half2 pv         = __shfl_xor_sync(0xffffffffu, v, i);
        std::uint32_t* vi      = reinterpret_cast<std::uint32_t*>(&v);
        const std::int32_t sfm = -static_cast<std::int32_t>(lane_id & i) >> 31;
        *vi ^= static_cast<std::uint32_t>(sfm) & 0x80008000u;
        v = __hadd2(v, pv);
    }
    return v;
}

// Fused input transform: BF16[128] * suh[128] -> H128 / sqrt(128) -> FP16[128].
// Multiplication by `suh` happens in FP32 registers so BF16 dynamic range is never clipped
// before the Hadamard spread.
template <bool pre_scale>
__device__ __forceinline__ void had_bf16_to_hf_r_128_inner(const __nv_bfloat16* __restrict__ input_ptr,
                                                           half* __restrict__ output_ptr,
                                                           const half* __restrict__ scale,
                                                           float r_scale) {
    const int t        = threadIdx.x & 31;
    const bfloat164 vb = reinterpret_cast<const bfloat164*>(input_ptr)[t];

    float v0 = __bfloat162float(__low2bfloat16(vb.x));
    float v1 = __bfloat162float(__high2bfloat16(vb.x));
    float v2 = __bfloat162float(__low2bfloat16(vb.y));
    float v3 = __bfloat162float(__high2bfloat16(vb.y));

    if constexpr (pre_scale) {
        const half4 scales = reinterpret_cast<const half4*>(scale)[t];
        v0 *= __low2float(scales.x);
        v1 *= __high2float(scales.x);
        v2 *= __low2float(scales.y);
        v3 *= __high2float(scales.y);
    }

    const float s0 = v0 + v1;
    const float d0 = v0 - v1;
    const float s1 = v2 + v3;
    const float d1 = v2 - v3;
    float h0       = s0 + s1;
    float h1       = d0 + d1;
    float h2       = s0 - s1;
    float h3       = d0 - d1;

    shuffle_had_f4x32(h0, h1, h2, h3, t);

    half4 o;
    o.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
    o.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
    reinterpret_cast<half4*>(output_ptr)[t] = o;
}

// Fused output transform: FP32[128] -> H128 / sqrt(128) * svh[128] -> BF16[128]
// (overwrite when add_residual == false, FP32 residual accumulate when add_residual == true).
template <bool post_scale, bool add_residual>
__device__ __forceinline__ void had_f_to_bf16_r_128_inner(const float* __restrict__ input_ptr,
                                                          __nv_bfloat16* __restrict__ output_ptr,
                                                          const half* __restrict__ scale,
                                                          float r_scale) {
    const int t = threadIdx.x & 31;
    float4 v    = reinterpret_cast<const float4*>(input_ptr)[t];

    const float v0 = v.x;
    const float v1 = v.y;
    const float v2 = v.z;
    const float v3 = v.w;
    const float s0 = v0 + v1;
    const float d0 = v0 - v1;
    const float s1 = v2 + v3;
    const float d1 = v2 - v3;
    v.x            = s0 + s1;
    v.y            = d0 + d1;
    v.z            = s0 - s1;
    v.w            = d0 - d1;

    shuffle_had_f2x32(v.x, v.y, t);
    shuffle_had_f2x32(v.z, v.w, t);
    v.x *= r_scale;
    v.y *= r_scale;
    v.z *= r_scale;
    v.w *= r_scale;

    if constexpr (post_scale) {
        const half4 scales = reinterpret_cast<const half4*>(scale)[t];
        v.x *= __low2float(scales.x);
        v.y *= __high2float(scales.x);
        v.z *= __low2float(scales.y);
        v.w *= __high2float(scales.y);
    }

    if constexpr (add_residual) {
        const bfloat164 prev = reinterpret_cast<const bfloat164*>(output_ptr)[t];
        v.x += __bfloat162float(__low2bfloat16(prev.x));
        v.y += __bfloat162float(__high2bfloat16(prev.x));
        v.z += __bfloat162float(__low2bfloat16(prev.y));
        v.w += __bfloat162float(__high2bfloat16(prev.y));
    }

    bfloat164 o;
    o.x = __floats2bfloat162_rn(v.x, v.y);
    o.y = __floats2bfloat162_rn(v.z, v.w);
    reinterpret_cast<bfloat164*>(output_ptr)[t] = o;
}

#endif // defined(__CUDACC__)

} // namespace ninfer::ops::exl3
