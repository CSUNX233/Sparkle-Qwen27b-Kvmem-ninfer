// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors

#include "../exl3_gemm_instances.cuh"
#include "../exl3_gemm_kernel.cuh"

namespace ninfer::ops::exl3 {

#define EXL3_GEMM_CASE(KERNEL, S, BITS, HALF, ADD)                                        \
    case S:                                                                               \
        return reinterpret_cast<void*>(KERNEL<BITS, HALF, ADD, NINFER_EXL3_GEMM_SHAPE_##S>);

#define EXL3_GEMM_SWITCH(KERNEL, BITS, HALF, ADD)                                         \
    switch (shape_idx) {                                                                  \
        EXL3_GEMM_CASE(KERNEL, 1, BITS, HALF, ADD)                                        \
        EXL3_GEMM_CASE(KERNEL, 2, BITS, HALF, ADD)                                        \
        EXL3_GEMM_CASE(KERNEL, 3, BITS, HALF, ADD)                                        \
        EXL3_GEMM_CASE(KERNEL, 4, BITS, HALF, ADD)                                        \
        EXL3_GEMM_CASE(KERNEL, 5, BITS, HALF, ADD)                                        \
        EXL3_GEMM_CASE(KERNEL, 6, BITS, HALF, ADD)                                        \
        EXL3_GEMM_CASE(KERNEL, 7, BITS, HALF, ADD)                                        \
        default: return nullptr;                                                          \
    }

#define EXL3_GEMM_DEFINE(SUF, BITS, HALF)                                                 \
    void* exl3_gemm_coop_sel_##SUF(int shape_idx, bool add_residual) {                    \
        if (add_residual) {                                                               \
            EXL3_GEMM_SWITCH(exl3_gemm_coop_kernel, BITS, HALF, true)                     \
        }                                                                                 \
        EXL3_GEMM_SWITCH(exl3_gemm_coop_kernel, BITS, HALF, false)                        \
    }                                                                                     \
    void* exl3_gemm_slab_sel_##SUF(int shape_idx, bool add_residual) {                    \
        if (add_residual) {                                                               \
            EXL3_GEMM_SWITCH(exl3_gemm_slab_kernel, BITS, HALF, true)                     \
        }                                                                                 \
        EXL3_GEMM_SWITCH(exl3_gemm_slab_kernel, BITS, HALF, false)                        \
    }

EXL3_GEMM_DEFINE(h1, 1, true)
EXL3_GEMM_DEFINE(h2, 2, true)
EXL3_GEMM_DEFINE(h3, 3, true)

} // namespace ninfer::ops::exl3
