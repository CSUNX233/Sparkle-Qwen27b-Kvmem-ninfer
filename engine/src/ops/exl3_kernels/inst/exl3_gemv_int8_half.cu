// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors

#include "../exl3_gemv_int8_instances.cuh"
#include "../exl3_gemv_int8_kernel.cuh"

namespace ninfer::ops::exl3 {

EXL3_DEFINE_INT8_SQ_SEL(exl3_gemv_int8_sq_sel_h1, 1, true)
EXL3_DEFINE_INT8_SQ_SEL(exl3_gemv_int8_sq_sel_h2, 2, true)
EXL3_DEFINE_INT8_SQ_SEL(exl3_gemv_int8_sq_sel_h3, 3, true)
EXL3_DEFINE_INT8_COOP_SEL(exl3_gemv_int8_coop_sel_h1, 1, true)
EXL3_DEFINE_INT8_COOP_SEL(exl3_gemv_int8_coop_sel_h2, 2, true)
EXL3_DEFINE_INT8_COOP_SEL(exl3_gemv_int8_coop_sel_h3, 3, true)

} // namespace ninfer::ops::exl3
