#pragma once
//
// Copyright (c) 2025 Turboderp (ExLlamaV3 EXL3 kernels, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors (NInfer standalone port)
//
// Pure-CUDA standalone EXL3 (mul1 codebook, integer K=2..6 and half-integer h1..h3)
// kernel library for NInfer. Zero PyTorch/ATen dependencies, caller-owned transient
// workspace, explicit load-time attribute setup, and CUDA Graph capture safety.
//

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace ninfer::ops::exl3 {

// Runtime int8-activation GEMV mode (NINFER_EXL3_INT8_MODE=0|1|2, fallback EXL3_INT8_GEMV).
// Auto selects Residual (1) on Hopper/Blackwell (sm_90 / sm_100+ / sm_120a) and Disabled (0)
// on Ampere/Ada/older where FP16 tensor-core paths already saturate memory bandwidth.
enum class Int8Mode : int {
    Auto     = -1,
    Disabled = 0, // FP16 tensor-core funnel only
    Residual = 1, // int8 + error-feedback residual pass (~15-16 bit effective precision)
    Plain    = 2, // plain int8 dp4a
};

enum class RouteKind : std::uint8_t {
    Int8Sq = 0,        // Tier 1a: non-cooperative per-slice-scale int8 dp4a
    Int8Coop,          // Tier 1b: cooperative int8 dp4a
    GemvFp16Coop,      // Tier 2a: cooperative FP16 m16n8k16 small-M GEMV
    GemvFp16Split,     // Tier 2b: non-cooperative split (had_in + gemv_core + had_out)
    GemmCoop,          // Tier 3a: cooperative multi-stage EXL3 GEMM
    GemmSplit,         // Tier 3b: non-cooperative split (had_in + per-slab GEMM)
    ReconstructCublas, // Tier 4: chunked reconstruct_had_bf16 (<= 64 MiB) + cublasGemmEx
};

struct Exl3Bitrate {
    int k2       = 0;     // 2 * bits + (half ? 1 : 0), valid: 3, 4, 5, 6, 7, 8, 10, 12
    int bits     = 0;     // integer part: 1..6
    bool half    = false; // true for 1.5 (k2=3), 2.5 (k2=5), 3.5 (k2=7)
    int tile_u16 = 0;     // 16 * bits + (half ? 8 : 0) == k2 * 8
};

[[nodiscard]] constexpr bool valid_k2(int k2) noexcept {
    return k2 == 3 || k2 == 4 || k2 == 5 || k2 == 6 || k2 == 7 || k2 == 8 || k2 == 10 || k2 == 12;
}

[[nodiscard]] constexpr Exl3Bitrate decode_k2(int k2) noexcept {
    if (!valid_k2(k2)) { return {}; }
    const bool half = (k2 & 1) != 0;
    const int bits  = k2 >> 1;
    return {k2, bits, half, k2 * 8};
}

[[nodiscard]] const char* route_kind_name(RouteKind route) noexcept;

struct LaunchPlan {
    RouteKind route             = RouteKind::ReconstructCublas;
    std::string kernel_name;
    int k2                      = 0;
    int m                       = 0;
    int k                       = 0;
    int n                       = 0;
    bool add_residual           = false;
    Int8Mode resolved_int8_mode = Int8Mode::Disabled;
    void* kernel_ptr            = nullptr;
    int grid                    = 0;
    int block                   = 0;
    std::size_t smem_bytes      = 0;
    int gemm_shape_idx          = 0;
    int reconstruct_chunk_n     = 0;
    std::size_t workspace_bytes = 0;
};

struct LaunchParams {
    const __nv_bfloat16* x       = nullptr; // [M, K] row-major (NInfer [K, M] col-major), 16B aligned
    const std::uint16_t* trellis = nullptr; // [K/16, N/16, k2*8] uint16
    const __half* suh            = nullptr; // [K] fp16
    const __half* svh            = nullptr; // [N] fp16
    __nv_bfloat16* out           = nullptr; // [M, N] row-major (NInfer [N, M] col-major), 16B aligned
    int m                        = 0;       // tokens T (>= 1)
    int k                        = 0;       // input dim (multiple of 128)
    int n                        = 0;       // output dim (multiple of 128)
    int k2                       = 0;       // in {3, 4, 5, 6, 7, 8, 10, 12}
    bool add_residual            = false;   // false: out = x @ W; true: out += x @ W
    void* workspace              = nullptr; // caller-owned transient scratch (256B aligned)
    std::size_t workspace_bytes  = 0;       // capacity of `workspace`
    cudaStream_t stream          = nullptr;
};

// Load-time explicit initialization on `device` (-1 = current CUDA device):
//   - queries SM count, architecture class, opt-in smem limit, and cooperative-launch support
//   - runs a tiny 1-block probe to detect WDDM cooperative CUDA Graph capture capability
//   - allocates persistent zeroed ~4 MiB locks + 16 KiB sq completion counters
//   - calls cudaFuncSetAttribute once on every instantiated EXL3 kernel
//   - initializes per-device cuBLAS handle
void initialize_device(int device = -1);

// Releases persistent per-device locks / cuBLAS handle (optional, e.g. on clean shutdown).
void shutdown_device(int device = -1);

// Resolves active Int8Mode for `device` from override / env / GPU compute capability.
[[nodiscard]] Int8Mode resolve_int8_mode(int device = -1);

// Overrides int8 mode for testing/benchmarking (Int8Mode::Auto restores env/arch default).
void set_int8_mode_override(Int8Mode mode);

// Forces non-cooperative fallback routes (for testing WDDM CUDA Graph split paths).
void set_force_non_cooperative(bool force);
[[nodiscard]] bool force_non_cooperative() noexcept;

// Returns whether the initialized device passed the cooperative CUDA Graph capture probe.
[[nodiscard]] bool device_supports_coop_graph_capture(int device = -1);

// Transient workspace bytes required from the caller's WorkspaceArena for (m, k, n, k2).
// Covers every eligible route (int8 sq/coop, fp16 gemv, exl3 gemm, chunked reconstruct <= 64 MiB).
[[nodiscard]] std::size_t workspace_bytes(int m, int k, int n, int k2, int device = -1);

// Pre-warms and locks the launch plan & occupancy cache for (m, k, n, k2, add_residual).
// Must be called BEFORE cudaStreamBeginCapture so capture remains strictly read-only.
// When `log_route` is true (or env NINFER_EXL3_ROUTE_LOG=1), logs `(N, K, k2, M) -> kernel`.
LaunchPlan exl3_warmup_shape(int m, int k, int n, int k2, bool add_residual,
                             int device = -1, bool log_route = true);

// Executes BF16 EXL3 matmul (out = x @ W or out += x @ W) through the 3-tier funnel +
// chunked reconstruct_had_bf16 + cublasGemmEx fallback.
// Emits stderr trace when EXL3_INT8_GEMV_TRACE=1 and an int8 route executes.
RouteKind exl3_matmul_bf16(const LaunchParams& params);

// Standalone fused reconstruct + both-side 128-dim Hadamard to original-basis BF16 [K, n_cols].
void exl3_reconstruct_had_bf16(const std::uint16_t* trellis, const __half* suh, const __half* svh,
                               __nv_bfloat16* out_bf16, int k, int n_full, int n_offset, int n_cols,
                               int k2, cudaStream_t stream);

} // namespace ninfer::ops::exl3
