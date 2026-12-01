// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors

#include "../exl3_gemv_int8_instances.cuh"
#include "../exl3_gemv_int8_kernel.cuh"

namespace ninfer::ops::exl3 {

void* exl3_gemv_int8_sq_sel_k4(int M, bool residual, bool add_residual) {
    if (M == 1) {
        if (residual) {
            return add_residual
                       ? reinterpret_cast<void*>(exl3_gemv_int8_sq_kernel<4, 1, true, true, false>)
                       : reinterpret_cast<void*>(
                             exl3_gemv_int8_sq_kernel<4, 1, true, false, false>);
        }
        return add_residual
                   ? reinterpret_cast<void*>(exl3_gemv_int8_sq_kernel<4, 1, false, true, false>)
                   : reinterpret_cast<void*>(exl3_gemv_int8_sq_kernel<4, 1, false, false, false>);
    }
    if (M == 2 && !residual) {
        return add_residual
                   ? reinterpret_cast<void*>(exl3_gemv_int8_sq_kernel<4, 2, false, true, false>)
                   : reinterpret_cast<void*>(exl3_gemv_int8_sq_kernel<4, 2, false, false, false>);
    }
    return nullptr;
}

void* exl3_gemv_int8_coop_sel_k4(bool residual, bool add_residual) {
    if (residual) {
        return add_residual
                   ? reinterpret_cast<void*>(exl3_gemv_int8_coop_kernel<4, true, true, false>)
                   : reinterpret_cast<void*>(exl3_gemv_int8_coop_kernel<4, true, false, false>);
    }
    return add_residual
               ? reinterpret_cast<void*>(exl3_gemv_int8_coop_kernel<4, false, true, false>)
               : reinterpret_cast<void*>(exl3_gemv_int8_coop_kernel<4, false, false, false>);
}

} // namespace ninfer::ops::exl3
