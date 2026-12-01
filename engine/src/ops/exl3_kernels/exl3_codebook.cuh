#pragma once
//
// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors
//
// EXL3 mul1 (cb = 2) procedural codebook decoding.
//

#include "exl3_common.cuh"

namespace ninfer::ops::exl3 {

inline constexpr std::uint32_t kMul1Mult    = 0x83DCD12Du;
inline constexpr std::uint32_t kMul1Dp4aAcc = 0x6400u; // 1024.0 in IEEE fp16
inline constexpr std::uint16_t kMul1KInvU16 = 0x1eeeu; // ~0.00677 = 1 / 147.7
inline constexpr std::uint16_t kMul1KBiasU16 = 0xc931u; // ~-10.39 = (-1024 - 510) * k_inv

#if defined(__CUDACC__)

__device__ __forceinline__ half2 decode_mul1_product_2(std::uint32_t x0, std::uint32_t x1) {
    const std::uint32_t sum0 = __dp4a(x0, 0x01010101u, kMul1Dp4aAcc);
    const std::uint32_t sum1 = __dp4a(x1, 0x01010101u, kMul1Dp4aAcc);
    const half2 k_inv_h2     = __half2half2(__ushort_as_half(kMul1KInvU16));
    const half2 k_bias_h2    = __half2half2(__ushort_as_half(kMul1KBiasU16));
    const half_uint16 h0(static_cast<std::uint16_t>(sum0));
    const half_uint16 h1(static_cast<std::uint16_t>(sum1));
    return __hfma2(__halves2half2(h0.as_half, h1.as_half), k_inv_h2, k_bias_h2);
}

__device__ __forceinline__ half2 decode_mul1_pair(std::uint32_t w0, std::uint32_t w1) {
    return decode_mul1_product_2(w0 * kMul1Mult, w1 * kMul1Mult);
}

#endif // defined(__CUDACC__)

} // namespace ninfer::ops::exl3
