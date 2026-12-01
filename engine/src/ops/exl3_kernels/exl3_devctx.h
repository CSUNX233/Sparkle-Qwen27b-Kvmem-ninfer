#pragma once
//
// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors
//
// Per-device EXL3 execution context:
//   - Replaces all three upstream file-scope static objects (gemv_ws, gemv_attr_set,
//     gemv_occ_cache) and DevCtx's static 16 MiB `ws`:
//       1. NO persistent scratch workspace (all transient buffers come from caller WorkspaceArena).
//       2. All target kernel cudaFuncSetAttribute calls run ONCE during initialize_device().
//       3. Occupancy & launch-plan caches are populated in exl3_warmup_shape() and accessed
//          strictly read-only under std::shared_mutex during CUDA Graph stream capture.
//   - Retains only the ~4 MiB persistent zeroed locks buffer (+16 KiB self-resetting sq_counters)
//     and a per-device cuBLAS handle.
//

#include "exl3_common.cuh"
#include "exl3_kernels.h"

#include <cublas_v2.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <tuple>
#include <utility>

namespace ninfer::ops::exl3 {

struct PlanCacheKey {
    int m             = 0;
    int k             = 0;
    int n             = 0;
    int k2            = 0;
    bool add_residual = false;
    int int8_mode     = 0;
    bool allow_coop   = true;

    bool operator<(const PlanCacheKey& o) const noexcept {
        return std::tie(m, k, n, k2, add_residual, int8_mode, allow_coop) <
               std::tie(o.m, o.k, o.n, o.k2, o.add_residual, o.int8_mode, o.allow_coop);
    }
};

struct DeviceState {
    bool initialized                = false;
    int num_sms                     = 0;
    int cc                          = 0;
    int smem_max_optin              = 0;
    int smem_request                = 0;
    bool coop_launch_supported      = false;
    bool coop_graph_capture_ok      = false;
    int* locks_and_sq_counters      = nullptr; // [0..kMaxTilesC-1]: gemm locks; [kMaxTilesC..]: sq_counters
    mutable std::mutex cublas_mtx;
    cublasHandle_t cublas_handle    = nullptr;

    mutable std::shared_mutex cache_mtx;
    std::map<std::pair<void*, std::size_t>, int> occ_cache;
    std::map<PlanCacheKey, LaunchPlan> plan_cache;

    [[nodiscard]] int* gemm_locks() const noexcept { return locks_and_sq_counters; }
    [[nodiscard]] int* sq_counters() const noexcept {
        return locks_and_sq_counters ? (locks_and_sq_counters + kMaxTilesC) : nullptr;
    }
};

class Exl3Context {
public:
    static Exl3Context& instance();

    int resolve_device(int device) const;
    DeviceState& ensure_initialized(int device);
    DeviceState& get_initialized_readonly(int device);
    // Returns per-device cuBLAS handle, creating it lazily outside CUDA Graph capture.
    // Caller must hold `st.cublas_mtx`.
    cublasHandle_t ensure_cublas(DeviceState& st, int device, bool capturing);
    void shutdown(int device);

    // Occupancy lookup:
    //   - When `capturing == false`: queries CUDA on miss and caches under unique lock.
    //   - When `capturing == true`: strictly read-only shared lock; returns -1 on miss (never calls CUDA).
    int query_occupancy(DeviceState& st, void* fn, int block_dim, std::size_t smem_bytes,
                        bool capturing);

    bool lookup_plan(const DeviceState& st, const PlanCacheKey& key, LaunchPlan& out) const;
    void store_plan(DeviceState& st, const PlanCacheKey& key, const LaunchPlan& plan);

private:
    Exl3Context() = default;
    std::mutex init_mtx_;
    DeviceState devices_[kMaxDevices];
};

// Standalone Hadamard helpers implemented in exl3_reconstruct.cu.
void launch_had_bf16_to_hf_r_128(const __nv_bfloat16* x, half* x_had, const half* suh, int m, int k,
                                 cudaStream_t stream);
void launch_had_f_to_bf16_r_128(const float* c_tmp, __nv_bfloat16* out, const half* svh, int m,
                                int n, bool add_residual, cudaStream_t stream);

} // namespace ninfer::ops::exl3
