#pragma once
//
// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors
//
// Selector declarations for instantiated Tier-1 int8 GEMV kernels (k2 in {3,4,5,6,7,8,10,12}).
//

namespace ninfer::ops::exl3 {

void* exl3_gemv_int8_sq_sel_k2(int M, bool residual, bool add_residual);
void* exl3_gemv_int8_sq_sel_k3(int M, bool residual, bool add_residual);
void* exl3_gemv_int8_sq_sel_k4(int M, bool residual, bool add_residual);
void* exl3_gemv_int8_sq_sel_k5(int M, bool residual, bool add_residual);
void* exl3_gemv_int8_sq_sel_k6(int M, bool residual, bool add_residual);
void* exl3_gemv_int8_sq_sel_h1(int M, bool residual, bool add_residual);
void* exl3_gemv_int8_sq_sel_h2(int M, bool residual, bool add_residual);
void* exl3_gemv_int8_sq_sel_h3(int M, bool residual, bool add_residual);

void* exl3_gemv_int8_coop_sel_k2(bool residual, bool add_residual);
void* exl3_gemv_int8_coop_sel_k3(bool residual, bool add_residual);
void* exl3_gemv_int8_coop_sel_k4(bool residual, bool add_residual);
void* exl3_gemv_int8_coop_sel_k5(bool residual, bool add_residual);
void* exl3_gemv_int8_coop_sel_k6(bool residual, bool add_residual);
void* exl3_gemv_int8_coop_sel_h1(bool residual, bool add_residual);
void* exl3_gemv_int8_coop_sel_h2(bool residual, bool add_residual);
void* exl3_gemv_int8_coop_sel_h3(bool residual, bool add_residual);

inline void* select_gemv_int8_sq_kernel(int bits, bool half_k, int M, bool residual,
                                        bool add_residual) {
    if (half_k) {
        switch (bits) {
            case 1: return exl3_gemv_int8_sq_sel_h1(M, residual, add_residual);
            case 2: return exl3_gemv_int8_sq_sel_h2(M, residual, add_residual);
            case 3: return exl3_gemv_int8_sq_sel_h3(M, residual, add_residual);
            default: return nullptr;
        }
    }
    switch (bits) {
        case 2: return exl3_gemv_int8_sq_sel_k2(M, residual, add_residual);
        case 3: return exl3_gemv_int8_sq_sel_k3(M, residual, add_residual);
        case 4: return exl3_gemv_int8_sq_sel_k4(M, residual, add_residual);
        case 5: return exl3_gemv_int8_sq_sel_k5(M, residual, add_residual);
        case 6: return exl3_gemv_int8_sq_sel_k6(M, residual, add_residual);
        default: return nullptr;
    }
}

inline void* select_gemv_int8_coop_kernel(int bits, bool half_k, bool residual, bool add_residual) {
    if (half_k) {
        switch (bits) {
            case 1: return exl3_gemv_int8_coop_sel_h1(residual, add_residual);
            case 2: return exl3_gemv_int8_coop_sel_h2(residual, add_residual);
            case 3: return exl3_gemv_int8_coop_sel_h3(residual, add_residual);
            default: return nullptr;
        }
    }
    switch (bits) {
        case 2: return exl3_gemv_int8_coop_sel_k2(residual, add_residual);
        case 3: return exl3_gemv_int8_coop_sel_k3(residual, add_residual);
        case 4: return exl3_gemv_int8_coop_sel_k4(residual, add_residual);
        case 5: return exl3_gemv_int8_coop_sel_k5(residual, add_residual);
        case 6: return exl3_gemv_int8_coop_sel_k6(residual, add_residual);
        default: return nullptr;
    }
}

} // namespace ninfer::ops::exl3
