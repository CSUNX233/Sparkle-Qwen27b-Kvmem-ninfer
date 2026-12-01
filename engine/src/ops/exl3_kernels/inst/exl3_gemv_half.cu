// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors

#include "../exl3_gemv_instances.cuh"
#include "../exl3_gemv_kernel.cuh"

namespace ninfer::ops::exl3 {

void* exl3_gemv_coop_sel_half(int bits, bool add_residual, int mmode, int cfg) {
#define SEL(B, ADD, MM, CFG)                                                                 \
    if (bits == (B) && add_residual == (ADD) && mmode == (MM) && cfg == (CFG))               \
        return reinterpret_cast<void*>(exl3_gemv_coop_kernel<B, ADD, MM, CFG, true, true>);
#define SEL_BITS(B)                                                                          \
    SEL(B, false, 0, 0) SEL(B, false, 0, 1) SEL(B, false, 1, 0) SEL(B, false, 1, 1)          \
    SEL(B, true,  0, 0) SEL(B, true,  0, 1) SEL(B, true,  1, 0) SEL(B, true,  1, 1)
    SEL_BITS(1)
    SEL_BITS(2)
    SEL_BITS(3)
#undef SEL_BITS
#undef SEL
    return nullptr;
}

void* exl3_gemv_core_sel_half(int bits, int mmode, int cfg) {
#define SEL(B, MM, CFG)                                                                      \
    if (bits == (B) && mmode == (MM) && cfg == (CFG))                                        \
        return reinterpret_cast<void*>(exl3_gemv_core_kernel<B, MM, CFG, true, true>);
#define SEL_BITS(B) SEL(B, 0, 0) SEL(B, 0, 1) SEL(B, 1, 0) SEL(B, 1, 1)
    SEL_BITS(1)
    SEL_BITS(2)
    SEL_BITS(3)
#undef SEL_BITS
#undef SEL
    return nullptr;
}

} // namespace ninfer::ops::exl3
