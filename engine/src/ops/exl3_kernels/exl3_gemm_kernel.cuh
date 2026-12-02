#pragma once
//
// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors
//
// Tier 3 EXL3 kernels: general multi-stage cp.async + MMA EXL3 GEMM for mul1 (cb = 2),
// supporting all 8 bitrates (K = 2..6 and h1/h2/h3), shapes 1..7, zero-roundtrip BF16
// input/output, and race-free FP32 split-K partial accumulation (`C_partial`) so beta=1
// residual addition never clobbers the destination tensor `C`.
//

#include "exl3_dq.cuh"
#include "exl3_gemm_instances.cuh"
#include "exl3_hadamard.cuh"

#include <cooperative_groups.h>

namespace ninfer::ops::exl3 {

// On GA10x (sm_86), Ada (sm_89), and GeForce Blackwell (sm_120), FP32-acc HMMA runs at half
// rate compared to FP16-acc HMMA; accumulating MMA in FP16 and folding to FP32 per k-slice
// boosts Tensor Core throughput up to ~2x on Shape 5/6/7 prefill tiles.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
#define NINFER_EXL3_GEMM_H_ACC 1
#else
#define NINFER_EXL3_GEMM_H_ACC 0
#endif

#if defined(__CUDACC__)

template <int bits, bool half_k, bool add_residual, int TILESIZE_M, int TILESIZE_K, int TILESIZE_N,
          int SH_STAGES, int FRAG_STAGES>
__device__ __forceinline__ void exl3_gemm_kernel_inner(
    const half* __restrict__ A, const std::uint16_t* __restrict__ B, __nv_bfloat16* __restrict__ C,
    float* __restrict__ C_partial, int size_m, int size_k, int size_n, int* __restrict__ locks,
    const half* __restrict__ post_scale) {
    constexpr int TILEBLOCKS_M     = TILESIZE_M / 16;
    constexpr int TILEBLOCKS_K     = TILESIZE_K / 16;
    constexpr int TILEBLOCKS_N     = TILESIZE_N / 16;
    constexpr int FRAGS_N_PER_WARP = 2 * TILEBLOCKS_N / (kExl3GemmBaseThreads / 32);

    constexpr int TILE_U16       = 16 * bits + (half_k ? 8 : 0);
    constexpr int sh_a_stage_size = TILESIZE_M * TILESIZE_K;
    constexpr int sh_b_stage_size = TILEBLOCKS_K * TILEBLOCKS_N * TILE_U16;
    constexpr int sh_c_size =
        exl3_max(4 * kExl3GemmBaseThreads * FRAGS_N_PER_WARP * TILEBLOCKS_M,
                 TILESIZE_N * TILESIZE_M);

    constexpr int A_COLS          = TILESIZE_K / 8;
    constexpr int A_SWIZZLE_MASK  = A_COLS - 1;
    constexpr int A_SWIZZLE_SHIFT = (A_COLS <= 2) ? 2 : 1;

    static_assert(kExl3GemmBaseThreads == 256);
    static_assert(TILESIZE_M >= 16 && TILESIZE_M % 16 == 0, "Invalid TILESIZE_M");
    static_assert(TILESIZE_K % 16 == 0, "Invalid TILESIZE_K");
    static_assert(TILESIZE_N % 128 == 0, "Invalid TILESIZE_N");
    static_assert(kExl3SmemMaxDefault >=
                      SH_STAGES * (2 * sh_a_stage_size + 2 * sh_b_stage_size) + 4 * sh_c_size,
                  "Insufficient SMEM_MAX for shape");
    static_assert(exl3_gemm_smem_bytes(TILESIZE_M, TILESIZE_K, TILESIZE_N, SH_STAGES, FRAG_STAGES,
                                       bits, half_k) ==
                      SH_STAGES * (2 * sh_a_stage_size + 2 * sh_b_stage_size) + 4 * sh_c_size,
                  "exl3_gemm_smem_bytes disagrees with kernel layout");

    extern __shared__ half shared[];
    half* sh_a           = shared;
    std::uint16_t* sh_b  = reinterpret_cast<std::uint16_t*>(sh_a + SH_STAGES * sh_a_stage_size);
    float* sh_c          = reinterpret_cast<float*>(sh_b + sh_b_stage_size * SH_STAGES);

    const int t       = threadIdx.x % kExl3GemmBaseThreads;
    const int sub_k   = threadIdx.x / kExl3GemmBaseThreads;
    const int warp_id = t / 32;
    const int lane_id = t % 32;

    const int tiles_k  = size_k / TILESIZE_K;
    const int tiles_n  = size_n / TILESIZE_N;
    const int blocks_n = tiles_n * TILEBLOCKS_N;

    const int num_slices = gridDim.x;
    const int slice_beg  = tiles_k * tiles_n * blockIdx.x / num_slices;
    const int slice_end  = tiles_k * tiles_n * (blockIdx.x + 1) / num_slices;
    const int slice_len  = slice_end - slice_beg;
    if (slice_len < 1) return;

    auto index_k = [tiles_k](int slice_i) { return slice_i % tiles_k; };
    auto index_n = [tiles_k](int slice_i) { return slice_i / tiles_k; };

    // Pipe 0
    int slice0_k     = index_k(slice_beg);
    int slice0_n     = index_n(slice_beg);
    int slice0_iters = slice_len;

    constexpr int gl_a_stride_k  = TILESIZE_K;
    constexpr int sh0_a_stride_m = TILESIZE_M * TILESIZE_K;
    const half* gl_a_ptr         = A + slice0_k * gl_a_stride_k;
    half* sh0_a_ptr              = sh_a + (slice0_iters % SH_STAGES) * sh_a_stage_size;

    constexpr int load_a_iters = exl3_ceil_div(sh0_a_stride_m / 8, kExl3GemmBaseThreads);
    bool pred_a_gl[load_a_iters];
    int load_a_gl[load_a_iters];
    int load_a_sh[load_a_iters];
    for (int i = 0; i < load_a_iters; ++i) {
        const int k  = (i * kExl3GemmBaseThreads + t) % (gl_a_stride_k / 8);
        const int m  = (i * kExl3GemmBaseThreads + t) / (gl_a_stride_k / 8);
        load_a_gl[i] = m * (size_k / 8) + k;
        load_a_sh[i] = m * A_COLS + (k ^ ((m >> A_SWIZZLE_SHIFT) & A_SWIZZLE_MASK));
        pred_a_gl[i] = m < size_m;
    }

    const std::size_t gl_b_stride_k = static_cast<std::size_t>(blocks_n) * TILEBLOCKS_K * TILE_U16;
    constexpr int gl_b_stride_n     = TILEBLOCKS_N * TILE_U16;
    constexpr int sh0_b_stride_k    = TILEBLOCKS_K * TILEBLOCKS_N * TILE_U16;
    const std::uint16_t* gl_b_ptr =
        B + static_cast<std::size_t>(slice0_k) * gl_b_stride_k +
        static_cast<std::size_t>(slice0_n) * gl_b_stride_n;
    std::uint16_t* sh0_b_ptr = sh_b + (slice0_iters % SH_STAGES) * sh_b_stage_size;

    constexpr int load_b_iters = exl3_ceil_div(sh0_b_stride_k / 8, kExl3GemmBaseThreads);
    bool pred_b_gl[load_b_iters];
    std::size_t load_b_gl[load_b_iters];
    for (int i = 0; i < load_b_iters; ++i) {
        const int n  = (i * kExl3GemmBaseThreads + t) % (gl_b_stride_n / 8);
        const int k  = (i * kExl3GemmBaseThreads + t) / (gl_b_stride_n / 8);
        load_b_gl[i] = static_cast<std::size_t>(k) * (static_cast<std::size_t>(blocks_n) * TILE_U16 / 8) + n;
        pred_b_gl[i] = (i * kExl3GemmBaseThreads + t) < (sh0_b_stride_k / 8);
    }

    auto advance0 = [&]() {
        slice0_k++;
        slice0_iters--;
        const int stage = slice0_iters % SH_STAGES;
        sh0_a_ptr       = sh_a + stage * sh_a_stage_size;
        sh0_b_ptr       = sh_b + stage * sh_b_stage_size;
        if (slice0_k >= tiles_k) {
            slice0_k = 0;
            slice0_n++;
            gl_a_ptr = A;
            gl_b_ptr = B + static_cast<std::size_t>(slice0_n) * gl_b_stride_n;
        } else {
            gl_a_ptr += gl_a_stride_k;
            gl_b_ptr += gl_b_stride_k;
        }
    };

    // Pipe 1
    int slice1_k             = slice0_k;
    int slice1_n             = slice0_n;
    int slice1_iters         = slice0_iters;
    half* sh1_a_ptr          = sh_a + (slice1_iters % SH_STAGES) * sh_a_stage_size;
    std::uint16_t* sh1_b_ptr = sh_b + (slice1_iters % SH_STAGES) * sh_b_stage_size;

    auto advance1 = [&]() {
        slice1_k++;
        slice1_iters--;
        const int stage = slice1_iters % SH_STAGES;
        sh1_a_ptr       = sh_a + stage * sh_a_stage_size;
        sh1_b_ptr       = sh_b + stage * sh_b_stage_size;
        if (slice1_k >= tiles_k) {
            slice1_k = 0;
            slice1_n++;
        }
    };

    // Pipe 2
    int slice2_k             = slice0_k;
    int slice2_k0            = slice0_k;
    int slice2_n             = slice0_n;
    int slice2_iters         = slice0_iters;
    constexpr int gl_c_stride_n = TILESIZE_N;

    __nv_bfloat16* gl_c_bf16 = C + static_cast<std::size_t>(slice2_n) * gl_c_stride_n;
    float* gl_c_partial      = C_partial + static_cast<std::size_t>(slice2_n) * gl_c_stride_n;

    FragA frag_a[TILEBLOCKS_M == 1 ? FRAG_STAGES : TILEBLOCKS_M];
    FragB frag_b[FRAG_STAGES][FRAGS_N_PER_WARP];
    FragC frag_c[TILEBLOCKS_M][FRAGS_N_PER_WARP];
#if NINFER_EXL3_GEMM_H_ACC
    FragC_h frag_c_h[TILEBLOCKS_M][FRAGS_N_PER_WARP];
#endif

    auto advance2 = [&]() {
        slice2_k++;
        slice2_iters--;
        if (slice2_k >= tiles_k) {
            slice2_k  = 0;
            slice2_k0 = 0;
            slice2_n++;
            gl_c_bf16 += gl_c_stride_n;
            gl_c_partial += gl_c_stride_n;
        }
    };

    auto async_load_gl = [&]() {
        if (sub_k) {
            cp_async_fence();
            return;
        }
        if (slice0_iters) {
            {
                const int4* gl = reinterpret_cast<const int4*>(gl_a_ptr);
                int4* sh       = reinterpret_cast<int4*>(sh0_a_ptr);
#pragma unroll
                for (int i = 0; i < load_a_iters; ++i) {
                    if (pred_a_gl[i]) cp_async(sh + load_a_sh[i], gl + load_a_gl[i]);
                }
            }
            {
                const int4* gl = reinterpret_cast<const int4*>(gl_b_ptr);
                int4* sh       = reinterpret_cast<int4*>(sh0_b_ptr);
#pragma unroll
                for (int i = 0; i < load_b_iters; ++i) {
                    if (pred_b_gl[i]) cp_async(sh + kExl3GemmBaseThreads * i + t, gl + load_b_gl[i]);
                }
            }
            advance0();
        }
        cp_async_fence();
    };

    auto load_frags = [&](int buf) {
        if (!slice1_iters) return;
        {
            const int r      = (lane_id % 8) + 8 * ((lane_id / 8) % 2);
            const int base_c = lane_id / 16 + sub_k * 2;
#pragma unroll
            for (int m = 0; m < TILEBLOCKS_M; ++m) {
                const int R          = r + m * 16;
                const int c_swizzled = base_c ^ ((R >> A_SWIZZLE_SHIFT) & A_SWIZZLE_MASK);
                ldsm4(frag_a[TILEBLOCKS_M == 1 ? buf : m],
                      reinterpret_cast<int4*>(sh1_a_ptr) + R * A_COLS + c_swizzled);
            }
        }
#pragma unroll
        for (int n2 = 0; n2 < FRAGS_N_PER_WARP; n2 += 2) {
            const int sub_n2 = warp_id * (FRAGS_N_PER_WARP / 2) + (n2 / 2);
            const std::uint32_t* shb = reinterpret_cast<const std::uint32_t*>(
                sh1_b_ptr + (sub_k * TILEBLOCKS_N + sub_n2) * TILE_U16);
            dq_dispatch_mul1<bits, half_k>(shb, lane_id << 3, frag_b[buf][n2], frag_b[buf][n2 + 1]);
        }
        __syncthreads();
        advance1();
    };

    auto clear_frag_c = [&]() {
#pragma unroll
        for (int m = 0; m < TILEBLOCKS_M; ++m) {
#pragma unroll
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n) {
                frag_c[m][n] = {};
#if NINFER_EXL3_GEMM_H_ACC
                frag_c_h[m][n] = {};
#endif
            }
        }
    };

    auto threadblock_reduce = [&]() {
        auto store = [&](int i) {
            if (sub_k == i) {
                float* sh_red = sh_c + (FRAGS_N_PER_WARP * 4 * TILEBLOCKS_M) * t;
#pragma unroll
                for (int m = 0; m < TILEBLOCKS_M; ++m)
#pragma unroll
                    for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
#pragma unroll
                        for (int j = 0; j < 4; ++j) *sh_red++ = frag_c[m][n][j];
            }
            __syncthreads();
        };
        auto add = [&](int i) {
            if (sub_k == i) {
                float* sh_red = sh_c + (FRAGS_N_PER_WARP * 4 * TILEBLOCKS_M) * t;
#pragma unroll
                for (int m = 0; m < TILEBLOCKS_M; ++m)
#pragma unroll
                    for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
#pragma unroll
                        for (int j = 0; j < 4; ++j) frag_c[m][n][j] += *sh_red++;
            }
        };
        auto store_small = [&](int i) {
            if (sub_k == i) {
                float* sh_red = sh_c + (FRAGS_N_PER_WARP * 4 * TILEBLOCKS_M) * t;
#pragma unroll
                for (int m = 0; m < TILEBLOCKS_M; ++m) {
                    const bool row_ok = (m * 16 + lane_id / 4) < size_m;
#pragma unroll
                    for (int n = 0; n < FRAGS_N_PER_WARP; ++n) {
                        if (row_ok) {
                            *sh_red       = frag_c[m][n][0];
                            *(sh_red + 1) = frag_c[m][n][1];
                        }
                        sh_red += 2;
                    }
                }
            }
            __syncthreads();
        };
        auto add_small = [&](int i) {
            if (sub_k == i) {
                float* sh_red = sh_c + (FRAGS_N_PER_WARP * 4 * TILEBLOCKS_M) * t;
#pragma unroll
                for (int m = 0; m < TILEBLOCKS_M; ++m) {
                    const bool row_ok = (m * 16 + lane_id / 4) < size_m;
#pragma unroll
                    for (int n = 0; n < FRAGS_N_PER_WARP; ++n) {
                        if (row_ok) {
                            frag_c[m][n][0] += *sh_red;
                            frag_c[m][n][1] += *(sh_red + 1);
                        }
                        sh_red += 2;
                    }
                }
            }
        };

        if (size_m <= 8) {
            if constexpr (TILEBLOCKS_K == 2) {
                store_small(1);
                add_small(0);
            } else if constexpr (TILEBLOCKS_K == 3) {
                store_small(1);
                add_small(0);
                store_small(2);
                add_small(0);
            } else if constexpr (TILEBLOCKS_K == 4) {
                store_small(3);
                add_small(2);
                store_small(1);
                add_small(0);
                store_small(2);
                add_small(0);
            }
        } else {
            if constexpr (TILEBLOCKS_K == 2) {
                store(1);
                add(0);
            } else if constexpr (TILEBLOCKS_K == 3) {
                store(1);
                add(0);
                store(2);
                add(0);
            } else if constexpr (TILEBLOCKS_K == 4) {
                store(3);
                add(2);
                store(1);
                add(0);
                store(2);
                add(0);
            }
        }
    };

    auto write_sum_tile_sh = [&]() {
        const int n0 = warp_id * FRAGS_N_PER_WARP;
#pragma unroll
        for (int m = 0; m < TILEBLOCKS_M; ++m) {
            const int r0 = m * 16 + lane_id / 4;
            const int r1 = r0 + 8;
            const int c  = (lane_id % 4) * 2;
            if (r0 < size_m) {
#pragma unroll
                for (int n = 0; n < FRAGS_N_PER_WARP; ++n) {
                    float* c_ptr = sh_c + r0 * TILESIZE_N + (n0 + n) * 8 + c;
                    *c_ptr++     = frag_c[m][n][0];
                    *c_ptr++     = frag_c[m][n][1];
                }
            }
            if (r1 < size_m) {
#pragma unroll
                for (int n = 0; n < FRAGS_N_PER_WARP; ++n) {
                    float* c_ptr = sh_c + r1 * TILESIZE_N + (n0 + n) * 8 + c;
                    *c_ptr++     = frag_c[m][n][2];
                    *c_ptr++     = frag_c[m][n][3];
                }
            }
        }
    };

    auto output_had_sh_gl = [&]() {
        int sh_warp                  = warp_id;
        constexpr int active_warps   = kExl3GemmBaseThreads / 32;
        for (;; sh_warp += active_warps) {
            const int col = sh_warp % (TILESIZE_N / 128);
            const int row = sh_warp / (TILESIZE_N / 128);
            if (row >= size_m) break;
            const float* had_in      = sh_c + row * TILESIZE_N + col * 128;
            const half* post_scale_c = post_scale + slice2_n * gl_c_stride_n + col * 128;
            __nv_bfloat16* had_out   = gl_c_bf16 + static_cast<std::size_t>(row) * size_n + col * 128;
            had_f_to_bf16_r_128_inner<true, add_residual>(had_in, had_out, post_scale_c,
                                                          kInvSqrt128);
        }
    };

    // Split-K partials always go through FP32 `C_partial` (never clobbers BF16 residual in `C`).
    auto read_sum_partial = [&]() {
        const int n0 = warp_id * FRAGS_N_PER_WARP;
#pragma unroll
        for (int m = 0; m < TILEBLOCKS_M; ++m) {
#pragma unroll
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n) {
                const int r0 = m * 16 + lane_id / 4;
                const int r1 = r0 + 8;
                const int c  = (lane_id % 4) * 2;
                if (r0 < size_m) {
                    const float* p = gl_c_partial + static_cast<std::size_t>(r0) * size_n +
                                     (n0 + n) * 8 + c;
                    frag_c[m][n][0] += p[0];
                    frag_c[m][n][1] += p[1];
                }
                if (r1 < size_m) {
                    const float* p = gl_c_partial + static_cast<std::size_t>(r1) * size_n +
                                     (n0 + n) * 8 + c;
                    frag_c[m][n][2] += p[0];
                    frag_c[m][n][3] += p[1];
                }
            }
        }
    };

    auto write_sum_partial = [&]() {
        const int n0 = warp_id * FRAGS_N_PER_WARP;
#pragma unroll
        for (int m = 0; m < TILEBLOCKS_M; ++m) {
#pragma unroll
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n) {
                const int r0 = m * 16 + lane_id / 4;
                const int r1 = r0 + 8;
                const int c  = (lane_id % 4) * 2;
                if (r0 < size_m) {
                    float* p = gl_c_partial + static_cast<std::size_t>(r0) * size_n +
                               (n0 + n) * 8 + c;
                    p[0] = frag_c[m][n][0];
                    p[1] = frag_c[m][n][1];
                }
                if (r1 < size_m) {
                    float* p = gl_c_partial + static_cast<std::size_t>(r1) * size_n +
                               (n0 + n) * 8 + c;
                    p[0] = frag_c[m][n][2];
                    p[1] = frag_c[m][n][3];
                }
            }
        }
    };

    auto reduce = [&]() {
#if NINFER_EXL3_GEMM_H_ACC
#pragma unroll
        for (int m = 0; m < TILEBLOCKS_M; ++m) {
#pragma unroll
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n) {
                const float2 f0 = __half22float2(frag_c_h[m][n][0]);
                const float2 f1 = __half22float2(frag_c_h[m][n][1]);
                frag_c[m][n][0] += f0.x;
                frag_c[m][n][1] += f0.y;
                frag_c[m][n][2] += f1.x;
                frag_c[m][n][3] += f1.y;
            }
        }
#endif
        threadblock_reduce();

        const int lock_i = tiles_k - slice2_k - 1;
        const int lock_d = slice2_k - slice2_k0 + 1;
        int* lock        = &locks[slice2_n];

        barrier_acquire(lock, lock_i);

        const bool first = (lock_i == 0);
        const bool last  = (lock_i + lock_d == tiles_k);

        if (!sub_k && !first) read_sum_partial();
        if (!sub_k && !last) write_sum_partial();
        if (!sub_k && last) write_sum_tile_sh();
        if (last) __syncthreads();
        if (!sub_k && last) output_had_sh_gl();

        barrier_release(lock, lock_d, last);
        clear_frag_c();
    };

    auto wait_stage = [&]() {
        cp_async_wait<SH_STAGES - 2>();
        __syncthreads();
    };

    auto matmul = [&](int buf) {
#pragma unroll
        for (int m = 0; m < TILEBLOCKS_M; ++m) {
#pragma unroll
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n) {
                const FragA& fa = frag_a[TILEBLOCKS_M == 1 ? buf : m];
#if NINFER_EXL3_GEMM_H_ACC
                ptx_mma_m16n8k16(fa, frag_b[buf][n], frag_c_h[m][n]);
#else
                ptx_mma_m16n8k16(fa, frag_b[buf][n], frag_c[m][n]);
#endif
            }
        }
    };

#pragma unroll
    for (int i = 0; i < SH_STAGES - 1; ++i) async_load_gl();
    wait_stage();

    clear_frag_c();
    if constexpr (FRAG_STAGES > 1) load_frags(0);

#define EXL3_FSTAGE(_load, _mul)                                                       \
    async_load_gl();                                                                   \
    wait_stage();                                                                      \
    matmul(_mul);                                                                      \
    if (slice2_k == tiles_k - 1 || slice2_iters == 1) {                                \
        reduce();                                                                      \
        slice2_k0 = slice2_k + 1;                                                      \
    }                                                                                  \
    advance2();                                                                        \
    if (!slice2_iters) break;                                                          \
    load_frags(_load);

    if constexpr (FRAG_STAGES == 3) {
        while (true) {
            EXL3_FSTAGE(1, 0);
            EXL3_FSTAGE(2, 1);
            EXL3_FSTAGE(0, 2);
        }
    } else if constexpr (FRAG_STAGES == 5) {
        while (true) {
            EXL3_FSTAGE(1, 0);
            EXL3_FSTAGE(2, 1);
            EXL3_FSTAGE(3, 2);
            EXL3_FSTAGE(4, 3);
            EXL3_FSTAGE(0, 4);
        }
    }
#undef EXL3_FSTAGE
}

// Single cooperative launch: BF16->FP16 input Hadamard + slab loop with fused output Hadamard.
template <int bits, bool half_k, bool add_residual, int TILESIZE_M, int TILESIZE_K, int TILESIZE_N,
          int SH_STAGES, int FRAG_STAGES>
__global__ __launch_bounds__(kExl3GemmBaseThreads * TILESIZE_K / 16) void exl3_gemm_coop_kernel(
    const __nv_bfloat16* __restrict__ A, const std::uint16_t* __restrict__ B,
    __nv_bfloat16* __restrict__ C, float* __restrict__ C_partial, int size_m, int size_k,
    int size_n, int* __restrict__ locks, const half* __restrict__ suh, half* __restrict__ A_had,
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

    int rem_m             = size_m;
    const half* A_slab    = A_had;
    __nv_bfloat16* C_slab = C;

    while (rem_m > 0) {
        exl3_gemm_kernel_inner<bits, half_k, add_residual, TILESIZE_M, TILESIZE_K, TILESIZE_N,
                               SH_STAGES, FRAG_STAGES>(
            A_slab, B, C_slab, C_partial, exl3_min(rem_m, TILESIZE_M), size_k, size_n, locks, svh);
        A_slab += static_cast<std::size_t>(TILESIZE_M) * size_k;
        C_slab += static_cast<std::size_t>(TILESIZE_M) * size_n;
        rem_m -= TILESIZE_M;
        if (rem_m > 0) grid.sync();
    }
}

// Non-cooperative single-slab kernel (paired with standalone had_in launch for WDDM Graph fallback).
template <int bits, bool half_k, bool add_residual, int TILESIZE_M, int TILESIZE_K, int TILESIZE_N,
          int SH_STAGES, int FRAG_STAGES>
__global__ __launch_bounds__(kExl3GemmBaseThreads * TILESIZE_K / 16) void exl3_gemm_slab_kernel(
    const half* __restrict__ A_slab, const std::uint16_t* __restrict__ B,
    __nv_bfloat16* __restrict__ C_slab, float* __restrict__ C_partial, int slab_m, int size_k,
    int size_n, int* __restrict__ locks, const half* __restrict__ svh) {
    exl3_gemm_kernel_inner<bits, half_k, add_residual, TILESIZE_M, TILESIZE_K, TILESIZE_N,
                           SH_STAGES, FRAG_STAGES>(A_slab, B, C_slab, C_partial, slab_m, size_k,
                                                   size_n, locks, svh);
}

#endif // defined(__CUDACC__)

} // namespace ninfer::ops::exl3
