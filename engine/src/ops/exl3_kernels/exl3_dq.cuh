#pragma once
//
// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors
//
// EXL3 trellis bit-window extraction and mul1 codebook dequantization for integer
// bitrates K = 2..6 and half-integer bitrates h1 (1.5), h2 (2.5), h3 (3.5).
//

#include "exl3_codebook.cuh"

namespace ninfer::ops::exl3 {

#if defined(__CUDACC__)

__device__ __forceinline__ std::uint32_t fshift(std::uint32_t b, std::uint32_t a, int shift) {
    const std::uint64_t merged =
        (static_cast<std::uint64_t>(a) << 32) | static_cast<std::uint64_t>(b);
    return static_cast<std::uint32_t>(merged >> shift);
}

template <int bits>
__device__ __forceinline__ void dq4_mul1(const std::uint32_t* ptr, int t_offset, FragB& frag) {
    const int b0 = (t_offset + 257) * bits - 16;
    const int b1 = b0 + 3 * bits;
    const int b2 = b1 + 16;
    const int i0 = b0 / 32;
    const int i2 = (b2 - 1) / 32;
    const int s2 = (i2 + 1) * 32 - b2;

    const std::uint32_t a  = ptr[i0 % (bits * 256 / 32)];
    const std::uint32_t b  = ptr[i2 % (bits * 256 / 32)];
    const std::uint32_t w3 = fshift(b, a, s2) & 0xffffu;
    const std::uint32_t w2 = fshift(b, a, s2 + bits) & 0xffffu;
    const std::uint32_t w1 = fshift(b, a, s2 + bits * 2) & 0xffffu;
    const std::uint32_t w0 = fshift(b, a, s2 + bits * 3) & 0xffffu;
    frag[0]                = decode_mul1_pair(w0, w1);
    frag[1]                = decode_mul1_pair(w2, w3);
}

template <int bits, int align>
__device__ __forceinline__ void dq8_mul1(const std::uint32_t* ptr, int t_offset, FragB& frag0,
                                         FragB& frag1) {
    const int b1 = (t_offset + 257) * bits;
    const int b0 = b1 - 16;
    const int b2 = b1 + bits * 7;
    const int i0 = b0 / 32;
    const int i2 = (b2 - 1) / 32;
    const int s2 = (i2 + 1) * 32 - b2;

    const std::uint32_t a = ptr[i0 % (bits * 256 / 32)];
    const std::uint32_t b = ptr[i2 % (bits * 256 / 32)];
    std::uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (align == 4) {
        w7 = fshift(b, a, s2);
        w6 = w7 >> bits;
        w5 = w6 >> bits;
        w4 = w5 >> bits;
        w3 = fshift(b, a, s2 + bits * 4);
        w2 = w3 >> bits;
        w1 = w2 >> bits;
        w0 = w1 >> bits;
    } else {
        w7 = fshift(b, a, s2);
        w6 = fshift(b, a, s2 + bits);
        w5 = fshift(b, a, s2 + bits * 2);
        w4 = fshift(b, a, s2 + bits * 3);
        w3 = fshift(b, a, s2 + bits * 4);
        w2 = fshift(b, a, s2 + bits * 5);
        w1 = fshift(b, a, s2 + bits * 6);
        w0 = fshift(b, a, s2 + bits * 7);
    }
    frag0[0] = decode_mul1_pair(w0 & 0xffffu, w1 & 0xffffu);
    frag0[1] = decode_mul1_pair(w2 & 0xffffu, w3 & 0xffffu);
    frag1[0] = decode_mul1_pair(w4 & 0xffffu, w5 & 0xffffu);
    frag1[1] = decode_mul1_pair(w6 & 0xffffu, w7 & 0xffffu);
}

__device__ __forceinline__ void dq8_aligned_4bits_mul1(const std::uint32_t* ptr, int t_offset,
                                                       FragB& frag0, FragB& frag1) {
    std::uint32_t s, w0, w1, w2, w3, w4, w5, w6, w7;
    const std::uint32_t i1 = static_cast<std::uint32_t>(t_offset >> 3);
    const std::uint32_t i0 = (i1 + 31u) & 31u;
    const std::uint32_t a  = ptr[i0];
    const std::uint32_t b  = ptr[i1];
    EXL3_FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffffu;
    EXL3_BFE16_IMM(w6, b, 4);
    EXL3_BFE16_IMM(w5, b, 8);
    EXL3_BFE16_IMM(w4, b, 12);
    EXL3_BFE16_IMM(w3, b, 16);
    w2 = s & 0xffffu;
    EXL3_BFE16_IMM(w1, s, 4);
    EXL3_BFE16_IMM(w0, s, 8);
    frag0[0] = decode_mul1_pair(w0, w1);
    frag0[1] = decode_mul1_pair(w2, w3);
    frag1[0] = decode_mul1_pair(w4, w5);
    frag1[1] = decode_mul1_pair(w6, w7);
}

__device__ __forceinline__ void dq8_aligned_2bits_mul1(const std::uint32_t* ptr, int t_offset,
                                                       FragB& frag0, FragB& frag1) {
    std::uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    const std::uint32_t i1 = static_cast<std::uint32_t>(t_offset >> 4);
    const std::uint32_t i0 = (i1 + 15u) & 15u;
    const std::uint32_t a  = ptr[i0];
    std::uint32_t b        = ptr[i1];
    b                      = fshift(b, a, ((~t_offset) & 8) << 1);
    w7                     = b & 0xffffu;
    EXL3_BFE16_IMM(w6, b, 2);
    EXL3_BFE16_IMM(w5, b, 4);
    EXL3_BFE16_IMM(w4, b, 6);
    EXL3_BFE16_IMM(w3, b, 8);
    EXL3_BFE16_IMM(w2, b, 10);
    EXL3_BFE16_IMM(w1, b, 12);
    EXL3_BFE16_IMM(w0, b, 14);
    frag0[0] = decode_mul1_pair(w0, w1);
    frag0[1] = decode_mul1_pair(w2, w3);
    frag1[0] = decode_mul1_pair(w4, w5);
    frag1[1] = decode_mul1_pair(w6, w7);
}

// Half-integer bitrate KA + 0.5 (mul1 codebook): 1.5 (KA=1), 2.5 (KA=2), 3.5 (KA=3).
template <int KA>
__device__ __forceinline__ void dq8_half_mul1(const std::uint32_t* ptr, int t_offset, FragB& frag0,
                                              FragB& frag1) {
    constexpr int bits2 = 2 * KA + 1;
    constexpr int words = 4 * bits2;
    constexpr int gspan = 18 + 3 * KA;
    const int e7        = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
    const int e3        = e7 - 2 * bits2;
    std::uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    {
        const int hi          = (e7 - 1) / 32;
        const int lo          = (e7 - gspan) / 32;
        const int s           = (hi + 1) * 32 - e7;
        const std::uint32_t a = ptr[lo % words];
        const std::uint32_t b = ptr[hi % words];
        w7                    = fshift(b, a, s);
        w6                    = w7 >> (KA + 1);
        w5                    = w6 >> KA;
        w4                    = w5 >> (KA + 1);
    }
    {
        const int hi          = (e3 - 1) / 32;
        const int lo          = (e3 - gspan) / 32;
        const int s           = (hi + 1) * 32 - e3;
        const std::uint32_t a = ptr[lo % words];
        const std::uint32_t b = ptr[hi % words];
        w3                    = fshift(b, a, s);
        w2                    = w3 >> (KA + 1);
        w1                    = w2 >> KA;
        w0                    = w1 >> (KA + 1);
    }
    frag0[0] = decode_mul1_pair(w0 & 0xffffu, w1 & 0xffffu);
    frag0[1] = decode_mul1_pair(w2 & 0xffffu, w3 & 0xffffu);
    frag1[0] = decode_mul1_pair(w4 & 0xffffu, w5 & 0xffffu);
    frag1[1] = decode_mul1_pair(w6 & 0xffffu, w7 & 0xffffu);
}

template <int bits, bool half_k = false>
__device__ __forceinline__ void dq_dispatch_mul1(const std::uint32_t* ptr, int idx, FragB& frag0,
                                                 FragB& frag1) {
    if constexpr (half_k) {
        dq8_half_mul1<bits>(ptr, idx, frag0, frag1);
    } else if constexpr (bits == 2) {
        dq8_aligned_2bits_mul1(ptr, idx, frag0, frag1);
    } else if constexpr (bits == 3) {
        dq8_mul1<3, 4>(ptr, idx, frag0, frag1);
    } else if constexpr (bits == 4) {
        dq8_aligned_4bits_mul1(ptr, idx, frag0, frag1);
    } else if constexpr (bits == 5) {
        dq4_mul1<5>(ptr, idx, frag0);
        dq4_mul1<5>(ptr, idx + 4, frag1);
    } else if constexpr (bits == 6) {
        dq4_mul1<6>(ptr, idx, frag0);
        dq4_mul1<6>(ptr, idx + 4, frag1);
    }
}

#endif // defined(__CUDACC__)

} // namespace ninfer::ops::exl3
