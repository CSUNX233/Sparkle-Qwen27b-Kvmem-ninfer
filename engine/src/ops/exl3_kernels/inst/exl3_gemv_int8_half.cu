// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors

#include "../exl3_gemv_int8_instances.cuh"
#include "../exl3_gemv_int8_kernel.cuh"

namespace ninfer::ops::exl3 {

#define EXL3_INT8_SQ_SEL(NAME, BITS, HALF)                                                 \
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

#define EXL3_INT8_COOP_SEL(NAME, BITS, HALF)                                               \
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

EXL3_INT8_SQ_SEL(exl3_gemv_int8_sq_sel_h1, 1, true)
EXL3_INT8_SQ_SEL(exl3_gemv_int8_sq_sel_h2, 2, true)
EXL3_INT8_SQ_SEL(exl3_gemv_int8_sq_sel_h3, 3, true)
EXL3_INT8_COOP_SEL(exl3_gemv_int8_coop_sel_h1, 1, true)
EXL3_INT8_COOP_SEL(exl3_gemv_int8_coop_sel_h2, 2, true)
EXL3_INT8_COOP_SEL(exl3_gemv_int8_coop_sel_h3, 3, true)

} // namespace ninfer::ops::exl3
