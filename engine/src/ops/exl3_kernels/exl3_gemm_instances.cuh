#pragma once
//
// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors
//
// Shape table, shared-memory layout formula, and selector declarations for Tier-3 EXL3 GEMM.
//

#include "exl3_common.cuh"

namespace ninfer::ops::exl3 {

inline constexpr int kExl3GemmBaseThreads = 256;
inline constexpr int kExl3GemmNumShapes   = 7;

// Shape table: (TILESIZE_M, TILESIZE_K, TILESIZE_N, SH_STAGES, FRAG_STAGES)
#define NINFER_EXL3_GEMM_SHAPE_1 16, 16, 128, 6, 5
#define NINFER_EXL3_GEMM_SHAPE_2 16, 32, 128, 4, 3
#define NINFER_EXL3_GEMM_SHAPE_3 16, 32, 256, 4, 3
#define NINFER_EXL3_GEMM_SHAPE_4 16, 16, 512, 4, 3
#define NINFER_EXL3_GEMM_SHAPE_5 32, 32, 128, 3, 3
#define NINFER_EXL3_GEMM_SHAPE_6 48, 32, 128, 3, 3
#define NINFER_EXL3_GEMM_SHAPE_7 64, 32, 128, 3, 3

inline constexpr int kExl3GemmTileM[kExl3GemmNumShapes + 1]    = {0, 16, 16, 16, 16, 32, 48, 64};
inline constexpr int kExl3GemmTileK[kExl3GemmNumShapes + 1]    = {0, 16, 32, 32, 16, 32, 32, 32};
inline constexpr int kExl3GemmTileN[kExl3GemmNumShapes + 1]    = {0, 128, 128, 256, 512, 128, 128, 128};
inline constexpr int kExl3GemmBlockDim[kExl3GemmNumShapes + 1] = {0, 256, 512, 512, 256, 512, 512, 512};

__host__ __device__ constexpr int exl3_gemm_smem_bytes(int tilesize_m, int tilesize_k,
                                                       int tilesize_n, int sh_stages,
                                                       int frag_stages, int bits,
                                                       bool half_k) noexcept {
    (void)frag_stages;
    const int tileblocks_m     = tilesize_m / 16;
    const int tileblocks_k     = tilesize_k / 16;
    const int tileblocks_n     = tilesize_n / 16;
    const int num_warps        = kExl3GemmBaseThreads / 32;
    const int tile_u16         = 16 * bits + (half_k ? 8 : 0);
    const int frags_n_per_warp = 2 * tileblocks_n / num_warps;
    const int sh_a_stage_size  = tilesize_m * tilesize_k;
    const int sh_b_stage_size  = tileblocks_k * tileblocks_n * tile_u16;
    const int sh_c_reduce      = 4 * kExl3GemmBaseThreads * frags_n_per_warp * tileblocks_m;
    const int sh_c_had         = tilesize_n * tilesize_m;
    const int sh_c_size        = sh_c_had > sh_c_reduce ? sh_c_had : sh_c_reduce;
    return sh_stages * (2 * sh_a_stage_size + 2 * sh_b_stage_size) + 4 * sh_c_size;
}

__host__ __device__ constexpr int exl3_gemm_shape_smem(int shape_idx, int bits,
                                                       bool half_k) noexcept {
    switch (shape_idx) {
        case 1: return exl3_gemm_smem_bytes(NINFER_EXL3_GEMM_SHAPE_1, bits, half_k);
        case 2: return exl3_gemm_smem_bytes(NINFER_EXL3_GEMM_SHAPE_2, bits, half_k);
        case 3: return exl3_gemm_smem_bytes(NINFER_EXL3_GEMM_SHAPE_3, bits, half_k);
        case 4: return exl3_gemm_smem_bytes(NINFER_EXL3_GEMM_SHAPE_4, bits, half_k);
        case 5: return exl3_gemm_smem_bytes(NINFER_EXL3_GEMM_SHAPE_5, bits, half_k);
        case 6: return exl3_gemm_smem_bytes(NINFER_EXL3_GEMM_SHAPE_6, bits, half_k);
        case 7: return exl3_gemm_smem_bytes(NINFER_EXL3_GEMM_SHAPE_7, bits, half_k);
        default: return 0;
    }
}

void* exl3_gemm_coop_sel_k2(int shape_idx, bool add_residual);
void* exl3_gemm_coop_sel_k3(int shape_idx, bool add_residual);
void* exl3_gemm_coop_sel_k4(int shape_idx, bool add_residual);
void* exl3_gemm_coop_sel_k5(int shape_idx, bool add_residual);
void* exl3_gemm_coop_sel_k6(int shape_idx, bool add_residual);
void* exl3_gemm_coop_sel_h1(int shape_idx, bool add_residual);
void* exl3_gemm_coop_sel_h2(int shape_idx, bool add_residual);
void* exl3_gemm_coop_sel_h3(int shape_idx, bool add_residual);

void* exl3_gemm_slab_sel_k2(int shape_idx, bool add_residual);
void* exl3_gemm_slab_sel_k3(int shape_idx, bool add_residual);
void* exl3_gemm_slab_sel_k4(int shape_idx, bool add_residual);
void* exl3_gemm_slab_sel_k5(int shape_idx, bool add_residual);
void* exl3_gemm_slab_sel_k6(int shape_idx, bool add_residual);
void* exl3_gemm_slab_sel_h1(int shape_idx, bool add_residual);
void* exl3_gemm_slab_sel_h2(int shape_idx, bool add_residual);
void* exl3_gemm_slab_sel_h3(int shape_idx, bool add_residual);

inline void* select_gemm_coop_kernel(int bits, bool half_k, int shape_idx, bool add_residual) {
    if (half_k) {
        switch (bits) {
            case 1: return exl3_gemm_coop_sel_h1(shape_idx, add_residual);
            case 2: return exl3_gemm_coop_sel_h2(shape_idx, add_residual);
            case 3: return exl3_gemm_coop_sel_h3(shape_idx, add_residual);
            default: return nullptr;
        }
    }
    switch (bits) {
        case 2: return exl3_gemm_coop_sel_k2(shape_idx, add_residual);
        case 3: return exl3_gemm_coop_sel_k3(shape_idx, add_residual);
        case 4: return exl3_gemm_coop_sel_k4(shape_idx, add_residual);
        case 5: return exl3_gemm_coop_sel_k5(shape_idx, add_residual);
        case 6: return exl3_gemm_coop_sel_k6(shape_idx, add_residual);
        default: return nullptr;
    }
}

inline void* select_gemm_slab_kernel(int bits, bool half_k, int shape_idx, bool add_residual) {
    if (half_k) {
        switch (bits) {
            case 1: return exl3_gemm_slab_sel_h1(shape_idx, add_residual);
            case 2: return exl3_gemm_slab_sel_h2(shape_idx, add_residual);
            case 3: return exl3_gemm_slab_sel_h3(shape_idx, add_residual);
            default: return nullptr;
        }
    }
    switch (bits) {
        case 2: return exl3_gemm_slab_sel_k2(shape_idx, add_residual);
        case 3: return exl3_gemm_slab_sel_k3(shape_idx, add_residual);
        case 4: return exl3_gemm_slab_sel_k4(shape_idx, add_residual);
        case 5: return exl3_gemm_slab_sel_k5(shape_idx, add_residual);
        case 6: return exl3_gemm_slab_sel_k6(shape_idx, add_residual);
        default: return nullptr;
    }
}

} // namespace ninfer::ops::exl3
