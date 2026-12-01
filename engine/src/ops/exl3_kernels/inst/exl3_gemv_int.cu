// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors

#include "../exl3_gemv_instances.cuh"
#include "../exl3_gemv_kernel.cuh"

namespace ninfer::ops::exl3 {

void* exl3_gemv_coop_sel_int(int bits, bool add_residual, int mmode, int cfg, bool bound) {
#define SEL(B, ADD, MM, CFG)                                                                   \
    if (bits == (B) && add_residual == (ADD) && mmode == (MM) && cfg == (CFG)) {               \
        return ((CFG) == 0 && bound)                                                           \
                   ? reinterpret_cast<void*>(                                                  \
                         exl3_gemv_coop_kernel<B, ADD, MM, CFG, false, true>)                  \
                   : reinterpret_cast<void*>(                                                  \
                         exl3_gemv_coop_kernel<B, ADD, MM, CFG, false, false>);                \
    }
#define SEL_BITS(B)                                                                            \
    SEL(B, false, 0, 0) SEL(B, false, 0, 1) SEL(B, false, 1, 0) SEL(B, false, 1, 1)            \
    SEL(B, true,  0, 0) SEL(B, true,  0, 1) SEL(B, true,  1, 0) SEL(B, true,  1, 1)
    SEL_BITS(2)
    SEL_BITS(3)
    SEL_BITS(4)
#undef SEL_BITS
#undef SEL
    return nullptr;
}

void* exl3_gemv_core_sel_int(int bits, int mmode, int cfg, bool bound) {
#define SEL(B, MM, CFG)                                                                        \
    if (bits == (B) && mmode == (MM) && cfg == (CFG)) {                                        \
        return ((CFG) == 0 && bound)                                                           \
                   ? reinterpret_cast<void*>(exl3_gemv_core_kernel<B, MM, CFG, false, true>)   \
                   : reinterpret_cast<void*>(exl3_gemv_core_kernel<B, MM, CFG, false, false>); \
    }
#define SEL_BITS(B) SEL(B, 0, 0) SEL(B, 0, 1) SEL(B, 1, 0) SEL(B, 1, 1)
    SEL_BITS(2)
    SEL_BITS(3)
    SEL_BITS(4)
#undef SEL_BITS
#undef SEL
    return nullptr;
}

} // namespace ninfer::ops::exl3
