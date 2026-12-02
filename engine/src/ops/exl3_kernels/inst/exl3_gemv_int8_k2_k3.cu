// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors

#include "../exl3_gemv_int8_instances.cuh"
#include "../exl3_gemv_int8_kernel.cuh"

namespace ninfer::ops::exl3 {

EXL3_DEFINE_INT8_SQ_SEL(exl3_gemv_int8_sq_sel_k2, 2, false)
EXL3_DEFINE_INT8_SQ_SEL(exl3_gemv_int8_sq_sel_k3, 3, false)
EXL3_DEFINE_INT8_COOP_SEL(exl3_gemv_int8_coop_sel_k2, 2, false)
EXL3_DEFINE_INT8_COOP_SEL(exl3_gemv_int8_coop_sel_k3, 3, false)

} // namespace ninfer::ops::exl3
