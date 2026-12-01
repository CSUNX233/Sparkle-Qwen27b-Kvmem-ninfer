#pragma once
//
// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors
//
// Selector declarations for Tier-2 FP16 m16n8k16 small-M GEMV kernels (coop & non-coop core).
//

namespace ninfer::ops::exl3 {

void* exl3_gemv_coop_sel_int(int bits, bool add_residual, int mmode, int cfg, bool bound);
void* exl3_gemv_core_sel_int(int bits, int mmode, int cfg, bool bound);

void* exl3_gemv_coop_sel_half(int bits, bool add_residual, int mmode, int cfg);
void* exl3_gemv_core_sel_half(int bits, int mmode, int cfg);

inline void* select_gemv_fp16_coop_kernel(int bits, bool half_k, bool add_residual, int mmode,
                                          int cfg, bool bound) {
    return half_k ? exl3_gemv_coop_sel_half(bits, add_residual, mmode, cfg)
                  : exl3_gemv_coop_sel_int(bits, add_residual, mmode, cfg, bound);
}

inline void* select_gemv_fp16_core_kernel(int bits, bool half_k, int mmode, int cfg, bool bound) {
    return half_k ? exl3_gemv_core_sel_half(bits, mmode, cfg)
                  : exl3_gemv_core_sel_int(bits, mmode, cfg, bound);
}

} // namespace ninfer::ops::exl3
