#pragma once
//
// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors
//
// Tier 2 EXL3 kernels: QTIP-style small-M (m <= 8) FP16 m16n8k16 tensor-core GEMV
// for mul1 (cb = 2), covering integer 2/3/4 bpw and half-integer 1.5/2.5/3.5 bpw.
//
// Provides both:
//   - `exl3_gemv_coop_kernel`: single cooperative launch (fused BF16 input Hadamard,
//     GEMV body to FP32 scratch `C_tmp`, fused FP32->BF16 output Hadamard with beta=0/1).
//   - `exl3_gemv_core_kernel`: identical GEMV body without grid.sync(), paired with
//     standalone input/output Hadamard launches when cooperative CUDA Graph capture is
//     unavailable (e.g. Windows WDDM fallback).
//

#include "exl3_dq.cuh"
#include "exl3_hadamard.cuh"

#include <cooperative_groups.h>

namespace ninfer::ops::exl3 {

inline constexpr int kExl3GemvMaxM = 8;

#if defined(__CUDACC__)

namespace detail_gemv {

__device__ __forceinline__ void mma_ab_h(const FragB& a01, const FragB& a23, const FragB& b,
                                         FragC_h& c) {
    const std::uint32_t* a0 = reinterpret_cast<const std::uint32_t*>(&a01);
    const std::uint32_t* a1 = reinterpret_cast<const std::uint32_t*>(&a23);
    const std::uint32_t* bb = reinterpret_cast<const std::uint32_t*>(&b);
    std::uint32_t* cc       = reinterpret_cast<std::uint32_t*>(&c);
#if NINFER_EXL3_SM75
    asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
        : "+r"(cc[0]), "+r"(cc[1])
        : "r"(a0[0]), "r"(a0[1]), "r"(bb[0]));
    asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
        : "+r"(cc[0]), "+r"(cc[1])
        : "r"(a1[0]), "r"(a1[1]), "r"(bb[1]));
#else
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(cc[0]), "+r"(cc[1])
        : "r"(a0[0]), "r"(a0[1]), "r"(a1[0]), "r"(a1[1]), "r"(bb[0]), "r"(bb[1]));
#endif
}

__device__ __forceinline__ void decode8_mul1(std::uint32_t w0, std::uint32_t w1, std::uint32_t w2,
                                             std::uint32_t w3, std::uint32_t w4, std::uint32_t w5,
                                             std::uint32_t w6, std::uint32_t w7, FragB& f0,
                                             FragB& f1) {
    f0[0] = decode_mul1_pair(w0, w1);
    f0[1] = decode_mul1_pair(w2, w3);
    f1[0] = decode_mul1_pair(w4, w5);
    f1[1] = decode_mul1_pair(w6, w7);
}

__device__ __forceinline__ void dq8_regs_4bits(std::uint32_t a, std::uint32_t b, FragB& f0,
                                               FragB& f1) {
    std::uint32_t s, w0, w1, w2, w3, w4, w5, w6, w7;
    EXL3_FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffffu;
    EXL3_BFE16_IMM(w6, b, 4);
    EXL3_BFE16_IMM(w5, b, 8);
    EXL3_BFE16_IMM(w4, b, 12);
    EXL3_BFE16_IMM(w3, b, 16);
    w2 = s & 0xffffu;
    EXL3_BFE16_IMM(w1, s, 4);
    EXL3_BFE16_IMM(w0, s, 8);
    decode8_mul1(w0, w1, w2, w3, w4, w5, w6, w7, f0, f1);
}

__device__ __forceinline__ void dq8_regs_2bits(std::uint32_t a, std::uint32_t b, int t_offset,
                                               FragB& f0, FragB& f1) {
    std::uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    b  = fshift(b, a, ((~t_offset) & 8) << 1);
    w7 = b & 0xffffu;
    EXL3_BFE16_IMM(w6, b, 2);
    EXL3_BFE16_IMM(w5, b, 4);
    EXL3_BFE16_IMM(w4, b, 6);
    EXL3_BFE16_IMM(w3, b, 8);
    EXL3_BFE16_IMM(w2, b, 10);
    EXL3_BFE16_IMM(w1, b, 12);
    EXL3_BFE16_IMM(w0, b, 14);
    decode8_mul1(w0, w1, w2, w3, w4, w5, w6, w7, f0, f1);
}

__device__ __forceinline__ void dq8_regs_3bits(std::uint32_t a, std::uint32_t b, int s2, FragB& f0,
                                               FragB& f1) {
    std::uint32_t w7 = fshift(b, a, s2);
    std::uint32_t w6 = w7 >> 3;
    std::uint32_t w5 = w6 >> 3;
    std::uint32_t w4 = w5 >> 3;
    std::uint32_t w3 = fshift(b, a, s2 + 12);
    std::uint32_t w2 = w3 >> 3;
    std::uint32_t w1 = w2 >> 3;
    std::uint32_t w0 = w1 >> 3;
    decode8_mul1(w0 & 0xffffu, w1 & 0xffffu, w2 & 0xffffu, w3 & 0xffffu, w4 & 0xffffu,
                 w5 & 0xffffu, w6 & 0xffffu, w7 & 0xffffu, f0, f1);
}

template <int KA>
__device__ __forceinline__ void dq8_regs_half(std::uint32_t a7, std::uint32_t b7, int s7,
                                              std::uint32_t a3, std::uint32_t b3, int s3, FragB& f0,
                                              FragB& f1) {
    std::uint32_t w7 = fshift(b7, a7, s7);
    std::uint32_t w6 = w7 >> (KA + 1);
    std::uint32_t w5 = w6 >> KA;
    std::uint32_t w4 = w5 >> (KA + 1);
    std::uint32_t w3 = fshift(b3, a3, s3);
    std::uint32_t w2 = w3 >> (KA + 1);
    std::uint32_t w1 = w2 >> KA;
    std::uint32_t w0 = w1 >> (KA + 1);
    decode8_mul1(w0 & 0xffffu, w1 & 0xffffu, w2 & 0xffffu, w3 & 0xffffu, w4 & 0xffffu,
                 w5 & 0xffffu, w6 & 0xffffu, w7 & 0xffffu, f0, f1);
}

// Shared GEMV body: reads transformed FP16 A_had [size_m, size_k], multiplies by EXL3 mul1 B,
// writes pre-Hadamard FP32 results into `C_tmp [size_m, size_n]`. No cross-block sync.
template <int bits, int MMODE, int CFG, bool HALF>
__device__ __forceinline__ void exl3_gemv_body(const half* __restrict__ A_had,
                                               const std::uint16_t* __restrict__ B,
                                               float* __restrict__ C_tmp, int size_m, int size_k,
                                               int size_n) {
    static_assert(HALF ? (bits >= 1 && bits <= 3) : (bits == 2 || bits == 3 || bits == 4),
                  "exl3_gemv_body supports 2, 3, 4 bpw and 1.5, 2.5, 3.5 bpw");
    constexpr int WK      = CFG == 0 ? 16 : 8;
    constexpr int WNT     = CFG == 0 ? 2 : 4;
    constexpr int PF      = CFG == 0 ? 4 : 2;
    constexpr int FOLD    = CFG == 0 ? 4 : 2;
    constexpr int THREADS = WK * 32;
    constexpr int ROWS    = MMODE == 0 ? 1 : kExl3GemvMaxM;
    constexpr int COLS    = WNT * 16;

    constexpr int TWORDS       = HALF ? 4 * (2 * bits + 1) : 8 * bits;
    constexpr bool TWO_PER_LOAD = HALF ? bits == 1 : bits == 2;
    constexpr int LOADS        = TWO_PER_LOAD ? WNT / 2 : WNT;
    constexpr int LSTRIDE =
        TWO_PER_LOAD ? 2 * TWORDS : (TWORDS < 32 ? TWORDS : 32);

    const int warp       = threadIdx.x / 32;
    const int lane       = threadIdx.x % 32;
    const int ntiles     = size_n / 16;
    const int kslices    = size_k / 16;
    const int num_groups = size_n / COLS;

    const int chunk = exl3_ceil_div(kslices, WK);
    const int ks0   = warp * chunk;
    const int myn   = max(0, min(chunk, kslices - ks0));

    const std::uint32_t* B32 = reinterpret_cast<const std::uint32_t*>(B);
    const std::size_t slice_stride = static_cast<std::size_t>(ntiles) * TWORDS;
    const half2* A2 = reinterpret_cast<const half2*>(A_had);
    const half2 hzero = __half2half2(__ushort_as_half(0));

    const int r0            = lane >> 2;
    const std::size_t a_row0 = static_cast<std::size_t>(r0) * (size_k / 2);
    const bool r0_ok        = MMODE == 0 ? lane < 4 : r0 < size_m;

    [[maybe_unused]] int x_src_a = 0, x_src_b = 0, x_s2 = 0;
    [[maybe_unused]] std::uint32_t x_pack = 0;
    if constexpr (HALF) {
        constexpr int bits2        = 2 * bits + 1;
        constexpr int gspan        = 18 + 3 * bits;
        const int t_offset         = lane << 3;
        const int e7               = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
        const int e3               = e7 - 2 * bits2;
        const std::uint32_t hi7    = static_cast<std::uint32_t>(((e7 - 1) / 32) % TWORDS);
        const std::uint32_t lo7    = static_cast<std::uint32_t>(((e7 - gspan) / 32) % TWORDS);
        const std::uint32_t s7     = static_cast<std::uint32_t>(((e7 - 1) / 32 + 1) * 32 - e7);
        const std::uint32_t hi3    = static_cast<std::uint32_t>(((e3 - 1) / 32) % TWORDS);
        const std::uint32_t lo3    = static_cast<std::uint32_t>(((e3 - gspan) / 32) % TWORDS);
        const std::uint32_t s3     = static_cast<std::uint32_t>(((e3 - 1) / 32 + 1) * 32 - e3);
        x_pack = lo7 | (hi7 << 5) | (s7 << 10) | (lo3 << 15) | (hi3 << 20) | (s3 << 25);
    } else if constexpr (bits == 2) {
        const int i1 = lane >> 1;
        x_src_b      = i1;
        x_src_a      = (i1 + 15) & 15;
    } else if constexpr (bits == 3) {
        const int t_offset = lane << 3;
        const int b1       = (t_offset + 257) * 3;
        const int b2       = b1 + 21;
        const int i0       = (b1 - 16) / 32;
        const int i2       = (b2 - 1) / 32;
        x_s2               = (i2 + 1) * 32 - b2;
        x_src_a            = i0 % 24;
        x_src_b            = i2 % 24;
    }

    auto xp = [x_pack](int idx) -> int {
        return static_cast<int>((x_pack >> (5 * idx)) & 31u);
    };

    __shared__ float sh_red[WK][ROWS][COLS];

    for (int group = blockIdx.x; group < num_groups; group += gridDim.x) {
        const std::uint32_t* bp =
            B32 + static_cast<std::size_t>(ks0) * slice_stride + group * WNT * TWORDS + lane;

        auto ld_b = [&](int i, int l) -> std::uint32_t {
            if constexpr (LSTRIDE < 32) {
                return lane < LSTRIDE
                           ? __ldcs(bp + static_cast<std::size_t>(i) * slice_stride + l * LSTRIDE)
                           : 0u;
            } else {
                return __ldcs(bp + static_cast<std::size_t>(i) * slice_stride + l * LSTRIDE);
            }
        };

        std::uint32_t pf[PF][LOADS];
#pragma unroll
        for (int d = 0; d < PF; ++d) {
            if (d < myn) {
#pragma unroll
                for (int l = 0; l < LOADS; ++l) pf[d][l] = ld_b(d, l);
            }
        }

        FragC_h ch[WNT][2]   = {};
        float2 acc0[WNT][2]  = {};

        for (int ib = 0; ib < myn; ib += PF) {
#pragma unroll
            for (int d = 0; d < PF; ++d) {
                const int i = ib + d;
                if (i >= myn) break;

                std::uint32_t bw[LOADS];
#pragma unroll
                for (int l = 0; l < LOADS; ++l) bw[l] = pf[d][l];

                if (i + PF < myn) {
#pragma unroll
                    for (int l = 0; l < LOADS; ++l) pf[d][l] = ld_b(i + PF, l);
                }

                const std::size_t a_col = static_cast<std::size_t>(ks0 + i) * 8 + (lane & 3);
                FragB a01, a23;
                a01[0] = r0_ok ? A2[a_row0 + a_col] : hzero;
                a23[0] = r0_ok ? A2[a_row0 + a_col + 4] : hzero;
                a01[1] = hzero;
                a23[1] = hzero;

#pragma unroll
                for (int t = 0; t < WNT; ++t) {
                    FragB f0, f1;
                    if constexpr (HALF) {
                        const std::uint32_t w = TWO_PER_LOAD ? bw[t >> 1] : bw[t];
                        const int base        = TWO_PER_LOAD ? (t & 1) * TWORDS : 0;
                        const std::uint32_t a7 = __shfl_sync(0xffffffffu, w, base + xp(0));
                        const std::uint32_t b7 = __shfl_sync(0xffffffffu, w, base + xp(1));
                        const std::uint32_t a3 = __shfl_sync(0xffffffffu, w, base + xp(3));
                        const std::uint32_t b3 = __shfl_sync(0xffffffffu, w, base + xp(4));
                        dq8_regs_half<bits>(a7, b7, xp(2), a3, b3, xp(5), f0, f1);
                    } else if constexpr (bits == 4) {
                        const std::uint32_t aw = __shfl_sync(0xffffffffu, bw[t], (lane + 31) & 31);
                        dq8_regs_4bits(aw, bw[t], f0, f1);
                    } else if constexpr (bits == 2) {
                        const std::uint32_t w  = bw[t >> 1];
                        const int base         = (t & 1) << 4;
                        const std::uint32_t bwv = __shfl_sync(0xffffffffu, w, base + x_src_b);
                        const std::uint32_t awv = __shfl_sync(0xffffffffu, w, base + x_src_a);
                        dq8_regs_2bits(awv, bwv, lane << 3, f0, f1);
                    } else { // bits == 3
                        const std::uint32_t awv = __shfl_sync(0xffffffffu, bw[t], x_src_a);
                        const std::uint32_t bwv = __shfl_sync(0xffffffffu, bw[t], x_src_b);
                        dq8_regs_3bits(awv, bwv, x_s2, f0, f1);
                    }
                    mma_ab_h(a01, a23, f0, ch[t][0]);
                    mma_ab_h(a01, a23, f1, ch[t][1]);
                }

                if ((d + 1) % FOLD == 0 || i + 1 == myn) {
#pragma unroll
                    for (int t = 0; t < WNT; ++t) {
#pragma unroll
                        for (int f = 0; f < 2; ++f) {
                            acc0[t][f].x += __low2float(ch[t][f][0]);
                            acc0[t][f].y += __high2float(ch[t][f][0]);
                            ch[t][f][0] = hzero;
                        }
                    }
                }
            }
        }

        // Cross-warp k-split reduction into shared memory.
        {
            const int c0      = 2 * (lane & 3);
            const bool store0 = MMODE == 0 ? lane < 4 : r0 < ROWS;
            const int sr0     = MMODE == 0 ? 0 : r0;
            if (store0) {
#pragma unroll
                for (int t = 0; t < WNT; ++t) {
#pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        const int col              = t * 16 + f * 8 + c0;
                        sh_red[warp][sr0][col + 0] = acc0[t][f].x;
                        sh_red[warp][sr0][col + 1] = acc0[t][f].y;
                    }
                }
            }
        }
        __syncthreads();

        const int rows_out = MMODE == 0 ? 1 : min(size_m, ROWS);
        for (int idx = threadIdx.x; idx < COLS * rows_out; idx += THREADS) {
            const int r   = idx / COLS;
            const int c   = idx % COLS;
            float sum     = 0.0f;
#pragma unroll
            for (int j = 0; j < WK; ++j) sum += sh_red[j][r][c];
            const int col = group * COLS + c;
            C_tmp[static_cast<std::size_t>(r) * size_n + col] = sum;
        }
        __syncthreads();
    }
}

} // namespace detail_gemv

// Single cooperative launch: input BF16->FP16 Hadamard + GEMV body + output FP32->BF16 Hadamard.
template <int bits, bool add_residual, int MMODE, int CFG, bool HALF = false, bool BOUND = HALF>
__global__ __launch_bounds__(CFG == 0 ? 512 : 256, CFG == 0 ? (BOUND ? 2 : 1) : (HALF ? 1 : 2))
void exl3_gemv_coop_kernel(const __nv_bfloat16* __restrict__ A,
                           const std::uint16_t* __restrict__ B, __nv_bfloat16* __restrict__ C,
                           float* __restrict__ C_tmp, int size_m, int size_k, int size_n,
                           const half* __restrict__ suh, half* __restrict__ A_had,
                           const half* __restrict__ svh) {
    auto grid = cooperative_groups::this_grid();

    {
        const int total_warps = size_m * size_k / 128;
        const int warps_grid  = gridDim.x * (blockDim.x / 32);
        int this_warp         = (threadIdx.x / 32) + (blockDim.x / 32) * blockIdx.x;
        for (; this_warp < total_warps; this_warp += warps_grid) {
            had_bf16_to_hf_r_128_inner<true>(A + this_warp * 128, A_had + this_warp * 128,
                                             suh + (this_warp * 128) % size_k, kInvSqrt128);
        }
        grid.sync();
    }

    detail_gemv::exl3_gemv_body<bits, MMODE, CFG, HALF>(A_had, B, C_tmp, size_m, size_k, size_n);

    {
        grid.sync();
        const int total_warps = size_m * size_n / 128;
        const int warps_grid  = gridDim.x * (blockDim.x / 32);
        int this_warp         = (threadIdx.x / 32) + (blockDim.x / 32) * blockIdx.x;
        for (; this_warp < total_warps; this_warp += warps_grid) {
            had_f_to_bf16_r_128_inner<true, add_residual>(
                C_tmp + this_warp * 128, C + this_warp * 128, svh + (this_warp * 128) % size_n,
                kInvSqrt128);
        }
    }
}

// Non-cooperative core kernel (paired with standalone had_in / had_out launches for WDDM Graph fallback).
template <int bits, int MMODE, int CFG, bool HALF = false, bool BOUND = HALF>
__global__ __launch_bounds__(CFG == 0 ? 512 : 256, CFG == 0 ? (BOUND ? 2 : 1) : (HALF ? 1 : 2))
void exl3_gemv_core_kernel(const half* __restrict__ A_had, const std::uint16_t* __restrict__ B,
                           float* __restrict__ C_tmp, int size_m, int size_k, int size_n) {
    detail_gemv::exl3_gemv_body<bits, MMODE, CFG, HALF>(A_had, B, C_tmp, size_m, size_k, size_n);
}

#endif // defined(__CUDACC__)

} // namespace ninfer::ops::exl3
