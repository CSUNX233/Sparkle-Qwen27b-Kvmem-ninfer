#pragma once
//
// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors
//
// Tier 1 EXL3 kernels: fused int8-activation dp4a GEMV for mul1 (cb = 2) tensors.
// Supports both non-cooperative per-slice-scale (`sq`) and cooperative (`coop`) launches,
// integer K = 2..6 and half-integer h1 (1.5), h2 (2.5), h3 (3.5), Mode 1 (residual error
// feedback, ~15-16 bit precision) and Mode 2 (plain int8), with zero-roundtrip BF16 input
// and BF16 output (overwrite or FP32 residual accumulate).
//
// Static-state cleanup:
//   - `sq_counters` (<= 4096 ints = 16 KiB) comes from persistent zeroed DevCtx locks.
//   - Transient `qsums` / `partials` / `accs` come from caller-owned WorkspaceArena.
//

#include "exl3_dq.cuh"
#include "exl3_hadamard.cuh"

#include <cooperative_groups.h>

namespace ninfer::ops::exl3 {

inline constexpr int kInt8NumThreads    = 256;
inline constexpr int kGemvStageD        = 4;
inline constexpr int kGemvStageMaxBytes = 8 * kGemvStageD * 16 * 8 * 4;

// Per-slice-scale ("sq") kernel parameters.
inline constexpr int kSqKsplitCap    = 64;
inline constexpr int kSqMinRows      = 16;
inline constexpr int kSqRowsMax      = 512;
inline constexpr int kSqWsQsumsInts  = 2 * kSqKsplitCap * 4; // per-slice-per-row {q_s, s1, s2, pad}, M <= 2

template <int bits, bool HALF>
__host__ __device__ constexpr int gemv_int8_twords() noexcept {
    return HALF ? 4 * (2 * bits + 1) : 8 * bits;
}

__host__ __device__ constexpr bool gemv_int8_stage_smem(int bits, bool half = false) noexcept {
    return half || bits == 3 || bits == 5 || bits == 7;
}

__host__ __device__ constexpr int gemv_int8_stage_bytes(int bits, bool half = false) noexcept {
    return gemv_int8_stage_smem(bits, half)
               ? 8 * kGemvStageD * (half ? 8 * (2 * bits + 1) : 16 * bits) * 4
               : 0;
}

__host__ __device__ constexpr int gemv_int8_sq_rows_max(int M, bool residual) noexcept {
    int cap = (80 * 1024) / (32 + 64 * M * (residual ? 2 : 1));
    cap &= ~7;
    return cap < kSqRowsMax ? cap : kSqRowsMax;
}

__host__ __device__ constexpr std::size_t gemv_int8_sq_smem_bytes(int bits, bool half, int M,
                                                                  bool residual,
                                                                  int rows_per) noexcept {
    const std::size_t stage = static_cast<std::size_t>(gemv_int8_stage_bytes(bits, half));
    const int epilogue_chunks = (2 * M < (kInt8NumThreads >> 5)) ? (2 * M) : (kInt8NumThreads >> 5);
    return static_cast<std::size_t>(rows_per) * 16u * 2u +
           static_cast<std::size_t>(rows_per) * 16u * 4u * static_cast<std::size_t>(M) *
               static_cast<std::size_t>(residual ? 2 : 1) +
           stage + static_cast<std::size_t>(epilogue_chunks * 128 * 4);
}

__host__ __device__ constexpr std::size_t gemv_int8_coop_max_smem_bytes(int bits,
                                                                        bool half) noexcept {
    return static_cast<std::size_t>(768 * 16 * 4) +
           static_cast<std::size_t>(gemv_int8_stage_bytes(bits, half));
}

#if defined(__CUDACC__)

namespace detail_int8 {

template <int bits, bool HALF = false>
__device__ __forceinline__ int wrap_idx(int i) {
    constexpr int words = HALF ? 4 * (2 * bits + 1) : bits * 256 / 32;
    return i >= words ? i - words : i;
}

template <int KA>
__device__ __forceinline__ void ext8w_half(const std::uint32_t* ptr, int t0, std::uint32_t& w0,
                                           std::uint32_t& w1, std::uint32_t& w2, std::uint32_t& w3,
                                           std::uint32_t& w4, std::uint32_t& w5, std::uint32_t& w6,
                                           std::uint32_t& w7) {
    constexpr int bits2 = 2 * KA + 1;
    constexpr int gspan = 18 + 3 * KA;
    const int e7        = ((t0 >> 1) + 4) * bits2 + 128 * bits2;
    const int e3        = e7 - 2 * bits2;
    {
        const int hi          = (e7 - 1) / 32;
        const int lo          = (e7 - gspan) / 32;
        const int s           = (hi + 1) * 32 - e7;
        const std::uint32_t a = ptr[wrap_idx<KA, true>(lo)];
        const std::uint32_t b = ptr[wrap_idx<KA, true>(hi)];
        w7                    = fshift(b, a, s);
        w6                    = w7 >> (KA + 1);
        w5                    = w6 >> KA;
        w4                    = w5 >> (KA + 1);
    }
    {
        const int hi          = (e3 - 1) / 32;
        const int lo          = (e3 - gspan) / 32;
        const int s           = (hi + 1) * 32 - e3;
        const std::uint32_t a = ptr[wrap_idx<KA, true>(lo)];
        const std::uint32_t b = ptr[wrap_idx<KA, true>(hi)];
        w3                    = fshift(b, a, s);
        w2                    = w3 >> (KA + 1);
        w1                    = w2 >> KA;
        w0                    = w1 >> (KA + 1);
    }
    w7 &= 0xffffu;
    w6 &= 0xffffu;
    w5 &= 0xffffu;
    w4 &= 0xffffu;
    w3 &= 0xffffu;
    w2 &= 0xffffu;
    w1 &= 0xffffu;
    w0 &= 0xffffu;
}

template <int bits>
__device__ __forceinline__ void ext4w(const std::uint32_t* ptr, int t0, std::uint32_t& w0,
                                      std::uint32_t& w1, std::uint32_t& w2, std::uint32_t& w3) {
    const int b0          = (t0 + 257) * bits - 16;
    const int b2          = b0 + 3 * bits + 16;
    const int i0          = b0 / 32;
    const int i2          = (b2 - 1) / 32;
    const int s2          = (i2 + 1) * 32 - b2;
    const std::uint32_t a = ptr[wrap_idx<bits>(i0)];
    const std::uint32_t b = ptr[wrap_idx<bits>(i2)];
    w3                    = fshift(b, a, s2) & 0xffffu;
    w2                    = fshift(b, a, s2 + bits) & 0xffffu;
    w1                    = fshift(b, a, s2 + bits * 2) & 0xffffu;
    w0                    = fshift(b, a, s2 + bits * 3) & 0xffffu;
}

template <int bits, bool HALF = false>
__device__ __forceinline__ void ext8w(const std::uint32_t* ptr, int t0, std::uint32_t& w0,
                                      std::uint32_t& w1, std::uint32_t& w2, std::uint32_t& w3,
                                      std::uint32_t& w4, std::uint32_t& w5, std::uint32_t& w6,
                                      std::uint32_t& w7) {
    if constexpr (HALF) {
        ext8w_half<bits>(ptr, t0, w0, w1, w2, w3, w4, w5, w6, w7);
    } else if constexpr (bits == 2) {
        const std::uint32_t i1 = static_cast<std::uint32_t>(t0 >> 4);
        const std::uint32_t i0 = (i1 + 15u) & 15u;
        const std::uint32_t a  = ptr[i0];
        std::uint32_t b        = ptr[i1];
        b                      = fshift(b, a, ((~t0) & 8) << 1);
        w7                     = b & 0xffffu;
        EXL3_BFE16_IMM(w6, b, 2);
        EXL3_BFE16_IMM(w5, b, 4);
        EXL3_BFE16_IMM(w4, b, 6);
        EXL3_BFE16_IMM(w3, b, 8);
        EXL3_BFE16_IMM(w2, b, 10);
        EXL3_BFE16_IMM(w1, b, 12);
        EXL3_BFE16_IMM(w0, b, 14);
    } else if constexpr (bits == 3) {
        const int b1          = (t0 + 257) * bits;
        const int b0          = b1 - 16;
        const int b2          = b1 + bits * 7;
        const int i0          = b0 / 32;
        const int i2          = (b2 - 1) / 32;
        const int s2          = (i2 + 1) * 32 - b2;
        const std::uint32_t a = ptr[wrap_idx<bits>(i0)];
        const std::uint32_t b = ptr[wrap_idx<bits>(i2)];
        w7                    = fshift(b, a, s2);
        w6                    = w7 >> bits;
        w5                    = w6 >> bits;
        w4                    = w5 >> bits;
        w3                    = fshift(b, a, s2 + bits * 4);
        w2                    = w3 >> bits;
        w1                    = w2 >> bits;
        w0                    = w1 >> bits;
        w7 &= 0xffffu;
        w6 &= 0xffffu;
        w5 &= 0xffffu;
        w4 &= 0xffffu;
        w3 &= 0xffffu;
        w2 &= 0xffffu;
        w1 &= 0xffffu;
        w0 &= 0xffffu;
    } else if constexpr (bits == 4) {
        const std::uint32_t i1 = static_cast<std::uint32_t>(t0 >> 3);
        const std::uint32_t i0 = (i1 + 31u) & 31u;
        const std::uint32_t a  = ptr[i0];
        const std::uint32_t b  = ptr[i1];
        std::uint32_t s;
        EXL3_FSHF_IMM(s, b, a, 20);
        w7 = b & 0xffffu;
        EXL3_BFE16_IMM(w6, b, 4);
        EXL3_BFE16_IMM(w5, b, 8);
        EXL3_BFE16_IMM(w4, b, 12);
        EXL3_BFE16_IMM(w3, b, 16);
        w2 = s & 0xffffu;
        EXL3_BFE16_IMM(w1, s, 4);
        EXL3_BFE16_IMM(w0, s, 8);
    } else { // bits == 5 or 6
        ext4w<bits>(ptr, t0, w0, w1, w2, w3);
        ext4w<bits>(ptr, t0 + 4, w4, w5, w6, w7);
    }
}

__device__ __forceinline__ void extract8_4bits_words(std::uint32_t a, std::uint32_t b,
                                                     std::uint32_t& w0, std::uint32_t& w1,
                                                     std::uint32_t& w2, std::uint32_t& w3,
                                                     std::uint32_t& w4, std::uint32_t& w5,
                                                     std::uint32_t& w6, std::uint32_t& w7) {
    std::uint32_t s;
    EXL3_FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffffu;
    EXL3_BFE16_IMM(w6, b, 4);
    EXL3_BFE16_IMM(w5, b, 8);
    EXL3_BFE16_IMM(w4, b, 12);
    EXL3_BFE16_IMM(w3, b, 16);
    w2 = s & 0xffffu;
    EXL3_BFE16_IMM(w1, s, 4);
    EXL3_BFE16_IMM(w0, s, 8);
}

template <bool residual>
__device__ __forceinline__ void gemv_int8_stage_splats(const half* __restrict__ A_had_row, float q,
                                                       std::uint32_t* __restrict__ sh_as,
                                                       std::uint32_t* __restrict__ sh_as2, int kb0,
                                                       int nrows) {
    __syncthreads();
    const float rq  = 1.0f / q;
    const float rq2 = rq * 254.0f;
    for (int i = threadIdx.x; i < nrows * 16; i += kInt8NumThreads) {
        const float a = __half2float(A_had_row[(kb0 << 4) + i]);
        int v         = __float2int_rn(a * rq);
        v             = max(-127, min(127, v));
        sh_as[i]      = static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(v))) * 0x01010101u;
        if constexpr (residual) {
            const float r = a - q * static_cast<float>(v);
            int v2        = __float2int_rn(r * rq2);
            v2            = max(-127, min(127, v2));
            sh_as2[i]     = static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(v2))) * 0x01010101u;
        }
    }
    __syncthreads();
}

template <bool residual>
__device__ __forceinline__ void gemv_int8_row_sums(const half* __restrict__ Ar, float q, int size_k,
                                                   float* __restrict__ qsums_row) {
    __shared__ int sh_s1[32];
    __shared__ int sh_s2[32];
    const int t     = threadIdx.x;
    const float rq  = 1.0f / q;
    const float rq2 = rq * 254.0f;
    int s1          = 0;
    int s2          = 0;
    for (int i = t; i < size_k; i += kInt8NumThreads) {
        const float a = __half2float(Ar[i]);
        int v         = __float2int_rn(a * rq);
        v             = max(-127, min(127, v));
        s1 += v;
        if constexpr (residual) {
            const float r = a - q * static_cast<float>(v);
            int v2        = __float2int_rn(r * rq2);
            s2 += max(-127, min(127, v2));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    }
    if ((t & 31) == 0) {
        sh_s1[t >> 5] = s1;
        sh_s2[t >> 5] = s2;
    }
    __syncthreads();
    if (t < 32) {
        int v1 = t < (kInt8NumThreads >> 5) ? sh_s1[t] : 0;
        int v2 = t < (kInt8NumThreads >> 5) ? sh_s2[t] : 0;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            v1 += __shfl_xor_sync(0xffffffffu, v1, o);
            v2 += __shfl_xor_sync(0xffffffffu, v2, o);
        }
        if (t == 0) {
            qsums_row[0]                        = q;
            reinterpret_cast<int*>(qsums_row)[1] = v1;
            reinterpret_cast<int*>(qsums_row)[2] = v2;
        }
    }
    __syncthreads();
}

template <int M, bool residual, bool atomic_store = true>
__device__ __forceinline__ void gemv_int8_unit_wide(const std::uint16_t* __restrict__ B,
                                                    int* __restrict__ accs, std::size_t acc_stride,
                                                    const std::uint32_t* __restrict__ sh_as,
                                                    int slice_stride, int nb256, int kb0, int nrows,
                                                    int size_n) {
    const int warp            = threadIdx.x >> 5;
    const int lane            = threadIdx.x & 31;
    const int nbp             = nb256 * 8 + warp;
    const int row_stride      = size_n * 2;
    const std::uint32_t* bp   = reinterpret_cast<const std::uint32_t*>(B) +
                                static_cast<std::size_t>(kb0) * row_stride +
                                static_cast<std::size_t>(nbp) * 64 + 2 * lane;
    const int c2              = (lane & 1) ? 4 : 0;
    const int shfl_src        = (lane & 16) | ((lane + 15) & 15);

    int iacc0[M] = {}, iacc1[M] = {}, jacc0[M] = {}, jacc1[M] = {};
    uint2 r0 = *reinterpret_cast<const uint2*>(bp);
    uint2 r1 = {};
    if (nrows > 1) r1 = *reinterpret_cast<const uint2*>(bp + row_stride);

    for (int kb = 0; kb < nrows; ++kb) {
        uint2 r2 = {};
        if (kb + 2 < nrows) {
            r2 = *reinterpret_cast<const uint2*>(bp + static_cast<std::size_t>(kb + 2) * row_stride);
        }
        const std::uint32_t prev = __shfl_sync(0xffffffffu, r0.y, shfl_src);

        std::uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        std::uint32_t v0, v1, v2, v3, v4, v5, v6, v7;
        extract8_4bits_words(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
        extract8_4bits_words(r0.x, r0.y, v0, v1, v2, v3, v4, v5, v6, v7);
        w0 *= kMul1Mult; w1 *= kMul1Mult; w2 *= kMul1Mult; w3 *= kMul1Mult;
        w4 *= kMul1Mult; w5 *= kMul1Mult; w6 *= kMul1Mult; w7 *= kMul1Mult;
        v0 *= kMul1Mult; v1 *= kMul1Mult; v2 *= kMul1Mult; v3 *= kMul1Mult;
        v4 *= kMul1Mult; v5 *= kMul1Mult; v6 *= kMul1Mult; v7 *= kMul1Mult;

#pragma unroll
        for (int r = 0; r < M; ++r) {
            const std::uint32_t* as = sh_as + r * slice_stride + (kb << 4);
            const uint4 as0         = *reinterpret_cast<const uint4*>(as + c2);
            const uint4 as8         = *reinterpret_cast<const uint4*>(as + c2 + 8);
            iacc0[r] = dp4a_us(w0, as0.x, iacc0[r]);
            iacc0[r] = dp4a_us(w1, as0.y, iacc0[r]);
            iacc0[r] = dp4a_us(w2, as8.x, iacc0[r]);
            iacc0[r] = dp4a_us(w3, as8.y, iacc0[r]);
            iacc1[r] = dp4a_us(w4, as0.x, iacc1[r]);
            iacc1[r] = dp4a_us(w5, as0.y, iacc1[r]);
            iacc1[r] = dp4a_us(w6, as8.x, iacc1[r]);
            iacc1[r] = dp4a_us(w7, as8.y, iacc1[r]);
            iacc0[r] = dp4a_us(v0, as0.z, iacc0[r]);
            iacc0[r] = dp4a_us(v1, as0.w, iacc0[r]);
            iacc0[r] = dp4a_us(v2, as8.z, iacc0[r]);
            iacc0[r] = dp4a_us(v3, as8.w, iacc0[r]);
            iacc1[r] = dp4a_us(v4, as0.z, iacc1[r]);
            iacc1[r] = dp4a_us(v5, as0.w, iacc1[r]);
            iacc1[r] = dp4a_us(v6, as8.z, iacc1[r]);
            iacc1[r] = dp4a_us(v7, as8.w, iacc1[r]);
            if constexpr (residual) {
                const std::uint32_t* as2 = sh_as + (M + r) * slice_stride + (kb << 4);
                const uint4 bs0          = *reinterpret_cast<const uint4*>(as2 + c2);
                const uint4 bs8          = *reinterpret_cast<const uint4*>(as2 + c2 + 8);
                jacc0[r] = dp4a_us(w0, bs0.x, jacc0[r]);
                jacc0[r] = dp4a_us(w1, bs0.y, jacc0[r]);
                jacc0[r] = dp4a_us(w2, bs8.x, jacc0[r]);
                jacc0[r] = dp4a_us(w3, bs8.y, jacc0[r]);
                jacc1[r] = dp4a_us(w4, bs0.x, jacc1[r]);
                jacc1[r] = dp4a_us(w5, bs0.y, jacc1[r]);
                jacc1[r] = dp4a_us(w6, bs8.x, jacc1[r]);
                jacc1[r] = dp4a_us(w7, bs8.y, jacc1[r]);
                jacc0[r] = dp4a_us(v0, bs0.z, jacc0[r]);
                jacc0[r] = dp4a_us(v1, bs0.w, jacc0[r]);
                jacc0[r] = dp4a_us(v2, bs8.z, jacc0[r]);
                jacc0[r] = dp4a_us(v3, bs8.w, jacc0[r]);
                jacc1[r] = dp4a_us(v4, bs0.z, jacc1[r]);
                jacc1[r] = dp4a_us(v5, bs0.w, jacc1[r]);
                jacc1[r] = dp4a_us(v6, bs8.z, jacc1[r]);
                jacc1[r] = dp4a_us(v7, bs8.w, jacc1[r]);
            }
        }
        r0 = r1;
        r1 = r2;
    }

#pragma unroll
    for (int r = 0; r < M; ++r) {
        iacc0[r] += __shfl_xor_sync(0xffffffffu, iacc0[r], 1);
        iacc1[r] += __shfl_xor_sync(0xffffffffu, iacc1[r], 1);
        if constexpr (residual) {
            jacc0[r] += __shfl_xor_sync(0xffffffffu, jacc0[r], 1);
            jacc1[r] += __shfl_xor_sync(0xffffffffu, jacc1[r], 1);
        }
    }
    if (!(lane & 1)) {
        const int nb = nbp * 2 + (lane >> 4);
        const int n0 = nb * 16 + ((lane & 15) >> 1);
#pragma unroll
        for (int r = 0; r < M; ++r) {
            int* acc = accs + static_cast<std::size_t>(r) * acc_stride;
            if constexpr (atomic_store) {
                atomicAdd(acc + n0, iacc0[r]);
                atomicAdd(acc + n0 + 8, iacc1[r]);
                if constexpr (residual) {
                    atomicAdd(acc + size_n + n0, jacc0[r]);
                    atomicAdd(acc + size_n + n0 + 8, jacc1[r]);
                }
            } else {
                acc[n0]     = iacc0[r];
                acc[n0 + 8] = iacc1[r];
                if constexpr (residual) {
                    acc[size_n + n0]     = jacc0[r];
                    acc[size_n + n0 + 8] = jacc1[r];
                }
            }
        }
    }
}

template <int bits, int M, bool residual, bool HALF = false>
__device__ __forceinline__ void gemv_int8_pair_row(const std::uint32_t* blockA,
                                                   const std::uint32_t* blockB,
                                                   const std::uint32_t* as_kb, int slice_stride,
                                                   int c2, int t0, int* ia0, int* ia1, int* ib0,
                                                   int* ib1, int* ja0, int* ja1, int* jb0,
                                                   int* jb1) {
    std::uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    ext8w<bits, HALF>(blockA, t0, w0, w1, w2, w3, w4, w5, w6, w7);
    w0 *= kMul1Mult; w1 *= kMul1Mult; w2 *= kMul1Mult; w3 *= kMul1Mult;
    w4 *= kMul1Mult; w5 *= kMul1Mult; w6 *= kMul1Mult; w7 *= kMul1Mult;
#pragma unroll
    for (int r = 0; r < M; ++r) {
        const std::uint32_t* as = as_kb + r * slice_stride;
        const uint2 as01        = *reinterpret_cast<const uint2*>(as + c2);
        const uint2 as89        = *reinterpret_cast<const uint2*>(as + c2 + 8);
        ia0[r] = dp4a_us(w0, as01.x, ia0[r]);
        ia0[r] = dp4a_us(w1, as01.y, ia0[r]);
        ia0[r] = dp4a_us(w2, as89.x, ia0[r]);
        ia0[r] = dp4a_us(w3, as89.y, ia0[r]);
        ia1[r] = dp4a_us(w4, as01.x, ia1[r]);
        ia1[r] = dp4a_us(w5, as01.y, ia1[r]);
        ia1[r] = dp4a_us(w6, as89.x, ia1[r]);
        ia1[r] = dp4a_us(w7, as89.y, ia1[r]);
        if constexpr (residual) {
            const std::uint32_t* as2 = as_kb + (M + r) * slice_stride;
            const uint2 bs01         = *reinterpret_cast<const uint2*>(as2 + c2);
            const uint2 bs89         = *reinterpret_cast<const uint2*>(as2 + c2 + 8);
            ja0[r] = dp4a_us(w0, bs01.x, ja0[r]);
            ja0[r] = dp4a_us(w1, bs01.y, ja0[r]);
            ja0[r] = dp4a_us(w2, bs89.x, ja0[r]);
            ja0[r] = dp4a_us(w3, bs89.y, ja0[r]);
            ja1[r] = dp4a_us(w4, bs01.x, ja1[r]);
            ja1[r] = dp4a_us(w5, bs01.y, ja1[r]);
            ja1[r] = dp4a_us(w6, bs89.x, ja1[r]);
            ja1[r] = dp4a_us(w7, bs89.y, ja1[r]);
        }
    }

    ext8w<bits, HALF>(blockB, t0, w0, w1, w2, w3, w4, w5, w6, w7);
    w0 *= kMul1Mult; w1 *= kMul1Mult; w2 *= kMul1Mult; w3 *= kMul1Mult;
    w4 *= kMul1Mult; w5 *= kMul1Mult; w6 *= kMul1Mult; w7 *= kMul1Mult;
#pragma unroll
    for (int r = 0; r < M; ++r) {
        const std::uint32_t* as = as_kb + r * slice_stride;
        const uint2 as01        = *reinterpret_cast<const uint2*>(as + c2);
        const uint2 as89        = *reinterpret_cast<const uint2*>(as + c2 + 8);
        ib0[r] = dp4a_us(w0, as01.x, ib0[r]);
        ib0[r] = dp4a_us(w1, as01.y, ib0[r]);
        ib0[r] = dp4a_us(w2, as89.x, ib0[r]);
        ib0[r] = dp4a_us(w3, as89.y, ib0[r]);
        ib1[r] = dp4a_us(w4, as01.x, ib1[r]);
        ib1[r] = dp4a_us(w5, as01.y, ib1[r]);
        ib1[r] = dp4a_us(w6, as89.x, ib1[r]);
        ib1[r] = dp4a_us(w7, as89.y, ib1[r]);
        if constexpr (residual) {
            const std::uint32_t* as2 = as_kb + (M + r) * slice_stride;
            const uint2 bs01         = *reinterpret_cast<const uint2*>(as2 + c2);
            const uint2 bs89         = *reinterpret_cast<const uint2*>(as2 + c2 + 8);
            jb0[r] = dp4a_us(w0, bs01.x, jb0[r]);
            jb0[r] = dp4a_us(w1, bs01.y, jb0[r]);
            jb0[r] = dp4a_us(w2, bs89.x, jb0[r]);
            jb0[r] = dp4a_us(w3, bs89.y, jb0[r]);
            jb1[r] = dp4a_us(w4, bs01.x, jb1[r]);
            jb1[r] = dp4a_us(w5, bs01.y, jb1[r]);
            jb1[r] = dp4a_us(w6, bs89.x, jb1[r]);
            jb1[r] = dp4a_us(w7, bs89.y, jb1[r]);
        }
    }
}

template <int M, bool residual, bool atomic_store = true>
__device__ __forceinline__ void gemv_int8_pair_tail(int* __restrict__ accs, std::size_t acc_stride,
                                                    int nbp, int lane, int size_n, int* ia0,
                                                    int* ia1, int* ib0, int* ib1, int* ja0,
                                                    int* ja1, int* jb0, int* jb1) {
#pragma unroll
    for (int r = 0; r < M; ++r) {
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) {
            ia0[r] += __shfl_xor_sync(0xffffffffu, ia0[r], o);
            ia1[r] += __shfl_xor_sync(0xffffffffu, ia1[r], o);
            ib0[r] += __shfl_xor_sync(0xffffffffu, ib0[r], o);
            ib1[r] += __shfl_xor_sync(0xffffffffu, ib1[r], o);
            if constexpr (residual) {
                ja0[r] += __shfl_xor_sync(0xffffffffu, ja0[r], o);
                ja1[r] += __shfl_xor_sync(0xffffffffu, ja1[r], o);
                jb0[r] += __shfl_xor_sync(0xffffffffu, jb0[r], o);
                jb1[r] += __shfl_xor_sync(0xffffffffu, jb1[r], o);
            }
        }
    }
    if ((lane & 3) == 0) {
        const int nA = (nbp * 2) * 16 + (lane >> 2);
        const int nB = nA + 16;
#pragma unroll
        for (int r = 0; r < M; ++r) {
            int* acc = accs + static_cast<std::size_t>(r) * acc_stride;
            if constexpr (atomic_store) {
                atomicAdd(acc + nA, ia0[r]);
                atomicAdd(acc + nA + 8, ia1[r]);
                atomicAdd(acc + nB, ib0[r]);
                atomicAdd(acc + nB + 8, ib1[r]);
                if constexpr (residual) {
                    atomicAdd(acc + size_n + nA, ja0[r]);
                    atomicAdd(acc + size_n + nA + 8, ja1[r]);
                    atomicAdd(acc + size_n + nB, jb0[r]);
                    atomicAdd(acc + size_n + nB + 8, jb1[r]);
                }
            } else {
                acc[nA]     = ia0[r];
                acc[nA + 8] = ia1[r];
                acc[nB]     = ib0[r];
                acc[nB + 8] = ib1[r];
                if constexpr (residual) {
                    acc[size_n + nA]     = ja0[r];
                    acc[size_n + nA + 8] = ja1[r];
                    acc[size_n + nB]     = jb0[r];
                    acc[size_n + nB + 8] = jb1[r];
                }
            }
        }
    }
}

template <int bits, int M, bool residual, bool atomic_store = true, bool HALF = false>
__device__ __forceinline__ void gemv_int8_unit_narrow(const std::uint16_t* __restrict__ B,
                                                      int* __restrict__ accs,
                                                      std::size_t acc_stride,
                                                      const std::uint32_t* __restrict__ sh_as,
                                                      int slice_stride, int nb256, int kb0,
                                                      int nrows, int size_n) {
    const int warp            = threadIdx.x >> 5;
    const int lane            = threadIdx.x & 31;
    constexpr int TWORDS      = gemv_int8_twords<bits, HALF>();
    const int nbp             = nb256 * 8 + warp;
    const int row_stride      = (size_n / 16) * TWORDS;
    const std::uint32_t* bp   = reinterpret_cast<const std::uint32_t*>(B) +
                                static_cast<std::size_t>(kb0) * row_stride +
                                static_cast<std::size_t>(nbp) * (2 * TWORDS);
    const int c2              = 2 * (lane & 3);
    int ia0[M] = {}, ia1[M] = {}, ib0[M] = {}, ib1[M] = {};
    int ja0[M] = {}, ja1[M] = {}, jb0[M] = {}, jb1[M] = {};

    for (int kb = 0; kb < nrows; ++kb) {
        const std::uint32_t* blockA = bp + static_cast<std::size_t>(kb) * row_stride;
        gemv_int8_pair_row<bits, M, residual, HALF>(blockA, blockA + TWORDS, sh_as + (kb << 4),
                                                    slice_stride, c2, lane << 3, ia0, ia1, ib0, ib1,
                                                    ja0, ja1, jb0, jb1);
    }
    gemv_int8_pair_tail<M, residual, atomic_store>(accs, acc_stride, nbp, lane, size_n, ia0, ia1,
                                                   ib0, ib1, ja0, ja1, jb0, jb1);
}

template <int bits, int M, bool residual, bool atomic_store = true, bool HALF = false>
__device__ __forceinline__ void gemv_int8_unit_smem(const std::uint16_t* __restrict__ B,
                                                    int* __restrict__ accs, std::size_t acc_stride,
                                                    const std::uint32_t* __restrict__ sh_as,
                                                    int slice_stride, std::uint32_t* __restrict__ sh_b,
                                                    int nb256, int kb0, int nrows, int size_n) {
    constexpr int D         = kGemvStageD;
    constexpr int TWORDS    = gemv_int8_twords<bits, HALF>();
    constexpr int pairwords = 2 * TWORDS;
    constexpr int chunks    = pairwords / 4;
    const int warp          = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    const int nbp           = nb256 * 8 + warp;
    const int row_stride    = (size_n / 16) * TWORDS;
    const std::uint32_t* bp = reinterpret_cast<const std::uint32_t*>(B) +
                              static_cast<std::size_t>(kb0) * row_stride +
                              static_cast<std::size_t>(nbp) * pairwords;
    std::uint32_t* sb       = sh_b + warp * (D * pairwords);

    auto stage_row = [&](int kb) {
        if (kb < nrows && lane < chunks) {
            cp_async(sb + (kb % D) * pairwords + lane * 4,
                     bp + static_cast<std::size_t>(kb) * row_stride + lane * 4);
        }
        cp_async_fence();
    };
#pragma unroll
    for (int r = 0; r < D - 1; ++r) stage_row(r);

    const int c2 = 2 * (lane & 3);
    int ia0[M] = {}, ia1[M] = {}, ib0[M] = {}, ib1[M] = {};
    int ja0[M] = {}, ja1[M] = {}, jb0[M] = {}, jb1[M] = {};

    for (int kb = 0; kb < nrows; ++kb) {
        cp_async_wait<D - 2>();
        __syncwarp();
        stage_row(kb + D - 1);

        const std::uint32_t* blockA = sb + (kb % D) * pairwords;
        gemv_int8_pair_row<bits, M, residual, HALF>(blockA, blockA + TWORDS, sh_as + (kb << 4),
                                                    slice_stride, c2, lane << 3, ia0, ia1, ib0, ib1,
                                                    ja0, ja1, jb0, jb1);
    }
    gemv_int8_pair_tail<M, residual, atomic_store>(accs, acc_stride, nbp, lane, size_n, ia0, ia1,
                                                   ib0, ib1, ja0, ja1, jb0, jb1);
}

template <bool residual, bool add_residual>
__device__ __forceinline__ void gemv_int8_epilogue_bf16(int* __restrict__ accs,
                                                        __nv_bfloat16* __restrict__ C_row,
                                                        const float* __restrict__ qrow,
                                                        const half* __restrict__ svh,
                                                        float* __restrict__ sh_tmp, int size_n) {
    const int lane       = threadIdx.x & 31;
    const int warps_grid = gridDim.x * (kInt8NumThreads / 32);
    int this_warp        = (threadIdx.x / 32) + (kInt8NumThreads / 32) * blockIdx.x;
    float* tmp           = sh_tmp + (threadIdx.x / 32) * 128;

    const float k_inv  = __half2float(__ushort_as_half(kMul1KInvU16));
    const float k_bias = __half2float(__ushort_as_half(kMul1KBiasU16));
    const float q      = qrow[0];
    const float q2     = q * (1.0f / 254.0f);
    float suma         = q * static_cast<float>(reinterpret_cast<const int*>(qrow)[1]);
    if constexpr (residual) {
        suma += q2 * static_cast<float>(reinterpret_cast<const int*>(qrow)[2]);
    }
    const float corr = (1024.0f * k_inv + k_bias) * suma;

    const int total_chunks = size_n / 128;
    for (; this_warp < total_chunks; this_warp += warps_grid) {
        const int base = this_warp * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = lane * 4 + i;
            float s     = q * static_cast<float>(accs[base + j]);
            accs[base + j] = 0;
            if constexpr (residual) {
                s += q2 * static_cast<float>(accs[size_n + base + j]);
                accs[size_n + base + j] = 0;
            }
            tmp[j] = k_inv * s + corr;
        }
        __syncwarp();
        had_f_to_bf16_r_128_inner<true, add_residual>(tmp, C_row + base, svh + base, kInvSqrt128);
        __syncwarp();
    }
}

template <int M, bool residual>
__device__ __forceinline__ void gemv_int8_stage_slice_bf16(
    const __nv_bfloat16* __restrict__ A, int size_m, int size_k, const half* __restrict__ suh,
    float* __restrict__ qs, half* __restrict__ sh_ah, std::uint32_t* __restrict__ sh_as,
    int slice_stride, float* __restrict__ sh_red, int kb0, int nrows) {
    const int t   = threadIdx.x;
    const int nel = nrows * 16;
#pragma unroll
    for (int r = 0; r < M; ++r) {
        std::uint32_t* as  = sh_as + r * slice_stride;
        std::uint32_t* as2 = sh_as + (M + r) * slice_stride;
        float* qsr         = qs + 4 * r;
        __syncthreads();
        if (r >= size_m) {
            for (int i = t; i < nel; i += kInt8NumThreads) {
                as[i] = 0;
                if constexpr (residual) as2[i] = 0;
            }
            if (t == 0) {
                qsr[0]                           = 1.0f;
                reinterpret_cast<int*>(qsr)[1]   = 0;
                reinterpret_cast<int*>(qsr)[2]   = 0;
            }
            continue;
        }
        const __nv_bfloat16* Ar = A + static_cast<std::size_t>(r) * size_k;
        for (int sp = t >> 5; sp < (nel >> 7); sp += kInt8NumThreads >> 5) {
            had_bf16_to_hf_r_128_inner<true>(Ar + (kb0 << 4) + (sp << 7), sh_ah + (sp << 7),
                                             suh + (kb0 << 4) + (sp << 7), kInvSqrt128);
        }
        __syncthreads();

        float mx = 0.0f;
        for (int i = t; i < nel; i += kInt8NumThreads) {
            mx = fmaxf(mx, fabsf(__half2float(sh_ah[i])));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if ((t & 31) == 0) sh_red[t >> 5] = mx;
        __syncthreads();
        if (t < 32) {
            float v = t < (kInt8NumThreads >> 5) ? sh_red[t] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
            if (t == 0) sh_red[32] = fmaxf(v, 1e-8f) / 127.0f;
        }
        __syncthreads();
        const float q_s = sh_red[32];

        const float rq  = 1.0f / q_s;
        const float rq2 = rq * 254.0f;
        int l1 = 0, l2 = 0;
        for (int i = t; i < nel; i += kInt8NumThreads) {
            const float a = __half2float(sh_ah[i]);
            int v         = __float2int_rn(a * rq);
            v             = max(-127, min(127, v));
            as[i]         = static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(v))) * 0x01010101u;
            l1 += v;
            if constexpr (residual) {
                const float rr = a - q_s * static_cast<float>(v);
                int v2         = __float2int_rn(rr * rq2);
                v2             = max(-127, min(127, v2));
                as2[i]         = static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(v2))) * 0x01010101u;
                l2 += v2;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            l1 += __shfl_xor_sync(0xffffffffu, l1, o);
            l2 += __shfl_xor_sync(0xffffffffu, l2, o);
        }
        if ((t & 31) == 0) {
            reinterpret_cast<int*>(sh_red)[t >> 5] = l1;
            sh_red[16 + (t >> 5)]                  = __int_as_float(l2);
        }
        __syncthreads();
        if (t < 32) {
            int v1 = t < (kInt8NumThreads >> 5) ? reinterpret_cast<int*>(sh_red)[t] : 0;
            int v2 = t < (kInt8NumThreads >> 5) ? __float_as_int(sh_red[16 + t]) : 0;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v1 += __shfl_xor_sync(0xffffffffu, v1, o);
                v2 += __shfl_xor_sync(0xffffffffu, v2, o);
            }
            if (t == 0) {
                qsr[0]                           = sh_red[32];
                reinterpret_cast<int*>(qsr)[1]   = v1;
                reinterpret_cast<int*>(qsr)[2]   = v2;
            }
        }
    }
    __syncthreads();
}

template <int M, bool residual, bool add_residual>
__device__ __forceinline__ void gemv_int8_epilogue_group_sq_bf16(
    const int* __restrict__ partials, const float* __restrict__ qsums, int pstride, int ksplit,
    int size_m, __nv_bfloat16* __restrict__ C, const half* __restrict__ svh,
    float* __restrict__ sh_tmp, int nb256, int size_n) {
    const int warp      = threadIdx.x >> 5;
    const int lane      = threadIdx.x & 31;
    constexpr int nwarp = kInt8NumThreads >> 5;

    const float k_inv  = __half2float(__ushort_as_half(kMul1KInvU16));
    const float k_bias = __half2float(__ushort_as_half(kMul1KBiasU16));
    const float aff    = 1024.0f * k_inv + k_bias;
    float* tmp         = sh_tmp + warp * 128;

    for (int w = warp; w < 2 * M; w += nwarp) {
        const int row = w >> 1;
        if (row >= size_m) break;

        const int base = nb256 * 256 + (w & 1) * 128;
        float acc[4]   = {};
        float corr     = 0.0f;
        for (int sl = 0; sl < ksplit; ++sl) {
            const int idx   = sl * M + row;
            const float q_s = qsums[4 * idx];
            float suma =
                q_s * static_cast<float>(reinterpret_cast<const int*>(qsums)[4 * idx + 1]);
            const int* p = partials + static_cast<std::size_t>(idx) * pstride + base;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i] += q_s * static_cast<float>(__ldcg(p + lane * 4 + i));
            }
            if constexpr (residual) {
                const float q2_s = q_s * (1.0f / 254.0f);
                suma +=
                    q2_s * static_cast<float>(reinterpret_cast<const int*>(qsums)[4 * idx + 2]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i] += q2_s * static_cast<float>(__ldcg(p + size_n + lane * 4 + i));
                }
            }
            corr += aff * suma;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) tmp[lane * 4 + i] = k_inv * acc[i] + corr;
        __syncwarp();
        had_f_to_bf16_r_128_inner<true, add_residual>(
            tmp, C + static_cast<std::size_t>(row) * size_n + base, svh + base, kInvSqrt128);
        __syncwarp();
    }
}

} // namespace detail_int8

// Non-cooperative per-slice-scale ("sq") int8 GEMV kernel.
template <int bits, int M, bool residual, bool add_residual, bool HALF = false>
__global__ __launch_bounds__(kInt8NumThreads) void exl3_gemv_int8_sq_kernel(
    const __nv_bfloat16* __restrict__ A, const std::uint16_t* __restrict__ B,
    __nv_bfloat16* __restrict__ C, int size_m, int size_k, int size_n,
    int* __restrict__ sq_counters, int* __restrict__ ws, const half* __restrict__ suh,
    const half* __restrict__ svh) {
    extern __shared__ std::uint32_t shmem[];

    const int rows_total  = size_k >> 4;
    const int nb256_total = size_n / 256;
    const int r           = exl3_ceil_div(rows_total * nb256_total, static_cast<int>(gridDim.x));
    int rows_per          = (exl3_max(r, exl3_min(2 * r, 32)) + 7) & ~7;
    rows_per              = exl3_max(rows_per, kSqMinRows);
    rows_per              = exl3_min(rows_per, gemv_int8_sq_rows_max(M, residual));
    rows_per              = exl3_min(rows_per, (rows_total + 7) & ~7);
    const int ksplit      = exl3_ceil_div(rows_total, rows_per);
    const int units       = nb256_total * ksplit;
    const int slice_stride = rows_per * 16;
    const int pstride      = size_n * (residual ? 2 : 1);

    float* qsums  = reinterpret_cast<float*>(ws);
    int* partials = ws + kSqWsQsumsInts;

    half* sh_ah          = reinterpret_cast<half*>(shmem);
    std::uint32_t* sh_as = shmem + rows_per * 8;
    std::uint32_t* sh_b  = sh_as + slice_stride * M * (residual ? 2 : 1);
    float* sh_tmp        = reinterpret_cast<float*>(sh_b + gemv_int8_stage_bytes(bits, HALF) / 4);
    __shared__ float sh_red[33];
    __shared__ int sh_last;

    const int t   = threadIdx.x;
    int prev_slice = -1;
    for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
        const int slice = unit / nb256_total;
        const int nb256 = unit % nb256_total;
        const int kb0   = slice * rows_per;
        const int nrows = exl3_min(rows_per, rows_total - kb0);
        if (slice != prev_slice) {
            detail_int8::gemv_int8_stage_slice_bf16<M, residual>(
                A, size_m, size_k, suh, qsums + 4 * slice * M, sh_ah, sh_as, slice_stride, sh_red,
                kb0, nrows);
            prev_slice = slice;
        }
        int* pacc = partials + static_cast<std::size_t>(slice) * M * pstride;
        if constexpr (bits == 4 && !HALF) {
            detail_int8::gemv_int8_unit_wide<M, residual, false>(B, pacc, pstride, sh_as,
                                                                 slice_stride, nb256, kb0, nrows,
                                                                 size_n);
        } else if constexpr (gemv_int8_stage_smem(bits, HALF)) {
            detail_int8::gemv_int8_unit_smem<bits, M, residual, false, HALF>(
                B, pacc, pstride, sh_as, slice_stride, sh_b, nb256, kb0, nrows, size_n);
        } else {
            detail_int8::gemv_int8_unit_narrow<bits, M, residual, false, HALF>(
                B, pacc, pstride, sh_as, slice_stride, nb256, kb0, nrows, size_n);
        }

        __threadfence();
        __syncthreads();
        if (t == 0) sh_last = (atomicAdd(&sq_counters[nb256], 1) == ksplit - 1) ? 1 : 0;
        __syncthreads();
        if (sh_last) {
            detail_int8::gemv_int8_epilogue_group_sq_bf16<M, residual, add_residual>(
                partials, qsums, pstride, ksplit, size_m, C, svh, sh_tmp, nb256, size_n);
            if (t == 0) sq_counters[nb256] = 0;
        }
    }
}

// Cooperative int8 GEMV fallback kernel (when ksplit exceeds SQ_KSPLIT_CAP at m == 1).
template <int bits, bool residual, bool add_residual, bool HALF = false>
__global__ __launch_bounds__(kInt8NumThreads) void exl3_gemv_int8_coop_kernel(
    const __nv_bfloat16* __restrict__ A, const std::uint16_t* __restrict__ B,
    __nv_bfloat16* __restrict__ C, int size_m, int size_k, int size_n, int* __restrict__ ws,
    const half* __restrict__ suh, half* __restrict__ A_had, const half* __restrict__ svh) {
    auto grid = cooperative_groups::this_grid();
    extern __shared__ std::uint32_t shmem[];

    int* accs          = ws;
    float* qsums       = reinterpret_cast<float*>(ws + 2 * size_n);
    float* partial_max = qsums + 4 * size_m;

    // Phase 1a: BF16->FP16 input Hadamard + zero accumulators + per-block max (m == 1).
    {
        __shared__ float sh_m[32];
        const int total_warps = size_m * size_k / 128;
        const int warps_grid  = gridDim.x * (kInt8NumThreads / 32);
        int this_warp         = (threadIdx.x / 32) + (kInt8NumThreads / 32) * blockIdx.x;
        const int lane        = threadIdx.x & 31;
        float mx              = 0.0f;
        for (; this_warp < total_warps; this_warp += warps_grid) {
            had_bf16_to_hf_r_128_inner<true>(A + this_warp * 128, A_had + this_warp * 128,
                                             suh + (this_warp * 128) % size_k, kInvSqrt128);
            if (size_m == 1) {
                __syncwarp();
                const half2* h2 = reinterpret_cast<const half2*>(A_had + this_warp * 128);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const half2 v = h2[lane * 2 + i];
                    mx            = fmaxf(mx, fabsf(__half2float(__low2half(v))));
                    mx            = fmaxf(mx, fabsf(__half2float(__high2half(v))));
                }
            }
        }
        if (size_m == 1) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (lane == 0) sh_m[threadIdx.x >> 5] = mx;
            __syncthreads();
            if (threadIdx.x < 32) {
                float v = threadIdx.x < (kInt8NumThreads >> 5) ? sh_m[threadIdx.x] : 0.0f;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
                if (threadIdx.x == 0) partial_max[blockIdx.x] = v;
            }
        }
        const int tg = blockIdx.x * kInt8NumThreads + threadIdx.x;
        for (int i = tg; i < 2 * size_n; i += gridDim.x * kInt8NumThreads) accs[i] = 0;
    }
    grid.sync();

    if (size_m > 1) {
        __shared__ float sh_r[33];
        for (int row = blockIdx.x; row < size_m; row += gridDim.x) {
            const half* Ar = A_had + static_cast<std::size_t>(row) * size_k;
            const int t    = threadIdx.x;
            float mx       = 0.0f;
            for (int i = t; i < size_k; i += kInt8NumThreads) {
                mx = fmaxf(mx, fabsf(__half2float(Ar[i])));
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if ((t & 31) == 0) sh_r[t >> 5] = mx;
            __syncthreads();
            if (t < 32) {
                float v = t < (kInt8NumThreads >> 5) ? sh_r[t] : 0.0f;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
                if (t == 0) sh_r[32] = fmaxf(v, 1e-8f) / 127.0f;
            }
            __syncthreads();
            detail_int8::gemv_int8_row_sums<residual>(Ar, sh_r[32], size_k, qsums + 4 * row);
        }
        grid.sync();
    }

    const int rows_total    = size_k >> 4;
    const int nb256_total   = size_n / 256;
    const int smem_rows_max = residual ? 384 : 768;
    int ksplit              = exl3_ceil_div(4 * static_cast<int>(gridDim.x), nb256_total);
    ksplit                  = exl3_max(ksplit, exl3_ceil_div(rows_total, smem_rows_max));
    ksplit                  = exl3_min(ksplit, rows_total);
    const int rows_per      = exl3_ceil_div(rows_total, ksplit);
    const int units         = nb256_total * ksplit;

    std::uint32_t* sh_as  = shmem;
    std::uint32_t* sh_as2 = shmem + rows_per * 16;
    std::uint32_t* sh_b   = shmem + rows_per * 16 * (residual ? 2 : 1);

    __shared__ float sh_q[33];

    for (int row = 0; row < size_m; ++row) {
        const half* Ar    = A_had + static_cast<std::size_t>(row) * size_k;
        const float* qrow = qsums + 4 * row;

        float q_row;
        if (size_m == 1) {
            float v = 0.0f;
            for (int i = threadIdx.x; i < static_cast<int>(gridDim.x); i += kInt8NumThreads) {
                v = fmaxf(v, partial_max[i]);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
            if ((threadIdx.x & 31) == 0) sh_q[threadIdx.x >> 5] = v;
            __syncthreads();
            if (threadIdx.x < 32) {
                float w = threadIdx.x < (kInt8NumThreads >> 5) ? sh_q[threadIdx.x] : 0.0f;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, o));
                if (threadIdx.x == 0) sh_q[32] = fmaxf(w, 1e-8f) / 127.0f;
            }
            __syncthreads();
            q_row = sh_q[32];
            if (blockIdx.x == 0) {
                detail_int8::gemv_int8_row_sums<residual>(Ar, q_row, size_k, qsums);
            }
        } else {
            q_row = qrow[0];
        }

        int prev_slice = -1;
        for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
            const int slice = unit / nb256_total;
            const int nb256 = unit % nb256_total;
            const int kb0   = slice * rows_per;
            const int nrows = exl3_min(rows_per, rows_total - kb0);
            if (slice != prev_slice) {
                detail_int8::gemv_int8_stage_splats<residual>(Ar, q_row, sh_as, sh_as2, kb0, nrows);
                prev_slice = slice;
            }
            if constexpr (bits == 4 && !HALF) {
                detail_int8::gemv_int8_unit_wide<1, residual, true>(B, accs, 0, sh_as,
                                                                    rows_per * 16, nb256, kb0,
                                                                    nrows, size_n);
            } else if constexpr (gemv_int8_stage_smem(bits, HALF)) {
                detail_int8::gemv_int8_unit_smem<bits, 1, residual, true, HALF>(
                    B, accs, 0, sh_as, rows_per * 16, sh_b, nb256, kb0, nrows, size_n);
            } else {
                detail_int8::gemv_int8_unit_narrow<bits, 1, residual, true, HALF>(
                    B, accs, 0, sh_as, rows_per * 16, nb256, kb0, nrows, size_n);
            }
        }
        grid.sync();

        detail_int8::gemv_int8_epilogue_bf16<residual, add_residual>(
            accs, C + static_cast<std::size_t>(row) * size_n, qrow, svh,
            reinterpret_cast<float*>(shmem), size_n);

        if (row + 1 < size_m) grid.sync();
    }
}

#endif // defined(__CUDACC__)

#define EXL3_DEFINE_INT8_SQ_SEL(NAME, BITS, HALF)                                          \
    void* NAME(int M, bool residual, bool add_residual) {                                  \
        if (M == 1) {                                                                      \
            if (residual) {                                                                \
                return add_residual                                                        \
                           ? reinterpret_cast<void*>(                                      \
                                 exl3_gemv_int8_sq_kernel<BITS, 1, true, true, HALF>)      \
                           : reinterpret_cast<void*>(                                      \
                                 exl3_gemv_int8_sq_kernel<BITS, 1, true, false, HALF>);    \
            }                                                                              \
            return add_residual                                                            \
                       ? reinterpret_cast<void*>(                                          \
                             exl3_gemv_int8_sq_kernel<BITS, 1, false, true, HALF>)         \
                       : reinterpret_cast<void*>(                                          \
                             exl3_gemv_int8_sq_kernel<BITS, 1, false, false, HALF>);       \
        }                                                                                  \
        if (M == 2 && !residual) {                                                         \
            return add_residual                                                            \
                       ? reinterpret_cast<void*>(                                          \
                             exl3_gemv_int8_sq_kernel<BITS, 2, false, true, HALF>)         \
                       : reinterpret_cast<void*>(                                          \
                             exl3_gemv_int8_sq_kernel<BITS, 2, false, false, HALF>);       \
        }                                                                                  \
        return nullptr;                                                                    \
    }

#define EXL3_DEFINE_INT8_COOP_SEL(NAME, BITS, HALF)                                        \
    void* NAME(bool residual, bool add_residual) {                                         \
        if (residual) {                                                                    \
            return add_residual                                                            \
                       ? reinterpret_cast<void*>(                                          \
                             exl3_gemv_int8_coop_kernel<BITS, true, true, HALF>)           \
                       : reinterpret_cast<void*>(                                          \
                             exl3_gemv_int8_coop_kernel<BITS, true, false, HALF>);         \
        }                                                                                  \
        return add_residual                                                                \
                   ? reinterpret_cast<void*>(                                              \
                         exl3_gemv_int8_coop_kernel<BITS, false, true, HALF>)              \
                   : reinterpret_cast<void*>(                                              \
                         exl3_gemv_int8_coop_kernel<BITS, false, false, HALF>);            \
    }

} // namespace ninfer::ops::exl3
