// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors
//
// EXL3 3-tier small-M dispatch funnel + chunked reconstruct_had_bf16 + cublasGemmEx:
//   Tier 1: exl3_gemv_int8 (sq non-coop -> coop)  [auto ON on Hopper/Blackwell, OFF on Ampere/Ada]
//   Tier 2: exl3_gemv      (FP16 m16n8k16 coop -> non-coop split fallback)
//   Tier 3: exl3_gemm      (multi-stage MMA coop -> non-coop per-slab fallback)
//   Tier 4: chunked reconstruct_had_bf16 (<= 64 MiB) + cublasGemmEx (large T / ultimate fallback)
//

#include "exl3_devctx.h"
#include "exl3_gemm_instances.cuh"
#include "exl3_gemv_instances.cuh"
#include "exl3_gemv_int8_instances.cuh"
#include "exl3_gemv_int8_kernel.cuh"
#include "exl3_gemv_kernel.cuh"
#include "exl3_kernels.h"

#include <cublas_v2.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::ops::exl3 {

namespace {

std::atomic<int> g_int8_mode_override{static_cast<int>(Int8Mode::Auto)};
std::atomic<bool> g_force_non_cooperative{false};

bool read_env_int(const char* name, int& out) {
#if defined(_MSC_VER)
    char* buf     = nullptr;
    std::size_t n = 0;
    if (_dupenv_s(&buf, &n, name) != 0 || !buf) return false;
    const bool valid = buf[0] != '\0';
    if (valid) out = std::atoi(buf);
    std::free(buf);
    return valid;
#else
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return false;
    out = std::atoi(v);
    return true;
#endif
}

int int8_max_k_for_device(const DeviceState& st) {
    static const int env_max_k = []() {
        int val = 0;
        return (read_env_int("EXL3_INT8_GEMV_MAX_K", val) && val > 0) ? exl3_min(val, 6) : 0;
    }();
    if (env_max_k > 0) { return env_max_k; }
    return (st.cc == kCcHopper || st.cc == kCcBlackwell) ? 6 : 5;
}

int env_int8_mode_cached() {
    static const int cached = []() {
        int env_mode = -1;
        if (read_env_int("NINFER_EXL3_INT8_MODE", env_mode) ||
            read_env_int("EXL3_INT8_GEMV", env_mode)) {
            if (env_mode <= 0) return static_cast<int>(Int8Mode::Disabled);
            if (env_mode == 1) return static_cast<int>(Int8Mode::Residual);
            return static_cast<int>(Int8Mode::Plain);
        }
        return -1;
    }();
    return cached;
}

int gemv_fp16_env_mode() {
    static const int cached = []() {
        int mode = 1;
        if (read_env_int("EXL3_GEMV", mode)) return mode;
        return 1;
    }();
    return cached;
}

int reconstruct_threshold_m() {
    static const int cached = []() {
        int thresh = 256; // T <= 255 -> exl3_gemm (shapes 1..7, incl. prefill chunk 128); >= 256 -> chunked cuBLAS
        if (read_env_int("NINFER_EXL3_RECONSTRUCT_THRESHOLD", thresh) && thresh >= 1) {
            return thresh;
        }
        return 256;
    }();
    return cached;
}

bool int8_trace_enabled() {
    static const bool enabled = []() {
        int v = 0;
        return read_env_int("EXL3_INT8_GEMV_TRACE", v) && v != 0;
    }();
    return enabled;
}

bool route_log_env_enabled() {
    static const bool enabled = []() {
        int v = 0;
        return read_env_int("NINFER_EXL3_ROUTE_LOG", v) && v != 0;
    }();
    return enabled;
}

std::string bitrate_tag(const Exl3Bitrate& br) {
    if (br.half) return "h" + std::to_string(br.bits);
    return "k" + std::to_string(br.bits);
}

int compute_reconstruct_chunk_n(int k, int n) {
    const std::size_t row_bytes = static_cast<std::size_t>(k) * sizeof(__nv_bfloat16);
    if (row_bytes == 0) return 128;
    std::size_t max_cols = kReconstructMaxBytes / row_bytes;
    max_cols &= ~static_cast<std::size_t>(127);
    if (max_cols < 128u) max_cols = 128u;
    return exl3_min(n, static_cast<int>(max_cols));
}

// Mirror of exl3_gemv_int8_sq_kernel work decomposition.
void sq_decomp(int size_k, int size_n, int grid, int M, bool residual, int& ksplit, int& rows_per) {
    const int rows_total = size_k / 16;
    const int nb256      = size_n / 256;
    const int rows_max   = gemv_int8_sq_rows_max(M, residual);
    const int r          = exl3_ceil_div(rows_total * nb256, grid);
    rows_per             = (exl3_max(r, exl3_min(2 * r, 32)) + 7) & ~7;
    rows_per             = exl3_max(rows_per, kSqMinRows);
    rows_per             = exl3_min(rows_per, rows_max);
    rows_per             = exl3_min(rows_per, (rows_total + 7) & ~7);
    ksplit               = exl3_ceil_div(rows_total, rows_per);
}

// Mirror of exl3_gemv_int8_coop_kernel shared memory sizing.
std::size_t coop_int8_smem(int size_k, int size_n, int bits, bool half_k, bool residual, int grid) {
    const int rows_total    = size_k / 16;
    const int nb256         = size_n / 256;
    const int smem_rows_max = residual ? 384 : 768;
    int ksplit              = exl3_ceil_div(4 * grid, nb256);
    ksplit                  = exl3_max(ksplit, exl3_ceil_div(rows_total, smem_rows_max));
    ksplit                  = exl3_min(ksplit, rows_total);
    const int rows_per      = exl3_ceil_div(rows_total, ksplit);
    const std::size_t stage = static_cast<std::size_t>(gemv_int8_stage_bytes(bits, half_k));
    const std::size_t need =
        static_cast<std::size_t>(rows_per) * 16u * 4u * static_cast<std::size_t>(residual ? 2 : 1) +
        stage;
    return need > (8u * 128u * 4u) ? need : (8u * 128u * 4u);
}

// Tier-2 FP16 GEMV heuristic (faithful port of exllamav3 exl3_gemv_cfg).
int exl3_gemv_cfg(int cc, int size_m, int size_k, int size_n, int k_eff, int mode,
                  int narrow_coresident) {
    if (mode == 0) return -1;
    if (k_eff < 2 || k_eff > 4) return -1;
    if (size_m > kExl3GemvMaxM) return -1;
    if (size_k % 128 != 0 || size_n % 128 != 0) return -1;
    if (mode == 2) return size_n <= 8192 ? 0 : 1;
    if (mode == 3) return 0;
    if (mode == 4) return 1;

    if (k_eff == 2) return size_n <= 8192 ? 0 : 1;
    if (k_eff == 3 && (cc == kCcAda || cc == kCcBlackwell)) return size_n <= 8192 ? 0 : 1;
    if (k_eff == 4 && cc == kCcBlackwell && size_n <= 32768) return size_n <= 8192 ? 0 : 1;
    if (size_n / 32 <= narrow_coresident) return 0;
    if (size_k <= 2048 && size_n <= 8192) return 0;
    if (k_eff == 3) return -1;
    if (size_n >= 8192 && size_k <= 4096) return 1;
    if (size_n >= 8192 && size_n <= 10240 && size_k <= 5120 && cc == kCcAmpere) return 1;
    return -1;
}

bool gemm_shape_compat(const DeviceState& st, int shape_idx, int size_m, int size_k, int size_n,
                       int bits, bool half_k) {
    if (shape_idx < 1 || shape_idx > kExl3GemmNumShapes) return false;
    const int tm = kExl3GemmTileM[shape_idx];
    const int tk = kExl3GemmTileK[shape_idx];
    const int tn = kExl3GemmTileN[shape_idx];
    if (size_k % tk != 0 || size_n % tn != 0) return false;
    if (tm > 16 && size_m <= tm / 2) return false;
    const int need = exl3_gemm_shape_smem(shape_idx, bits, half_k);
    return need > 0 && need <= st.smem_request;
}

int select_gemm_shape_heuristic(const DeviceState& st, int size_m, int size_k, int size_n,
                                const Exl3Bitrate& br) {
    // Prefer multi-row shapes for medium M (17..64) so decoded B fragments are shared across rows.
    if (size_m > 16) {
        const int order[3] = {7, 6, 5};
        for (int s : order) {
            if (gemm_shape_compat(st, s, size_m, size_k, size_n, br.bits, br.half)) return s;
        }
    }

    const int k_eff    = br.bits + (br.half ? 1 : 0);
    const bool mod_256 = (size_n % 256 == 0);
    const bool mod_512 = (size_n % 512 == 0);
    int preferred      = 2;

    switch (st.cc) {
        case kCcOld:
        case kCcAmpere:
            // Large N*K with N % 512 == 0: Shape 4 (TILE_K=16, TILE_N=512, 256T, no
            // threadblock_reduce) matches upstream CoopKernelAutotuner's measured winner
            // on Ampere across K=2.5..6 (+18-25% higher DRAM utilization than Shape 3).
            if (mod_512 && static_cast<std::int64_t>(size_n) * size_k > (4096LL * 4096LL) &&
                k_eff <= 6) {
                preferred = 4;
            } else if (mod_256 && k_eff <= 4) {
                preferred = (size_n <= 2048 || size_k <= 2048) ? 2 : 3;
            } else if (mod_256 && size_n < 4096) {
                preferred = (size_k > 8192) ? 3 : 2;
            } else if (mod_256) {
                preferred = 3;
            } else {
                preferred = 2;
            }
            break;

        case kCcAda:
            if (mod_256 && k_eff <= 3) {
                if (size_k <= 2048) preferred = 2;
                else if (size_n < 4096 && size_k <= 12288) preferred = 2;
                else preferred = 3;
            } else if (size_n <= 16384) {
                preferred = 2;
            } else if (mod_512 && size_n >= 32768) {
                preferred = 4;
            } else if (mod_256) {
                preferred = 3;
            } else {
                preferred = 2;
            }
            break;

        case kCcHopper:
        case kCcBlackwell:
            if ((k_eff == 4 || k_eff == 2) && size_k <= 2048) {
                preferred = 1;
            } else if (mod_256 && size_n <= 4096) {
                preferred = (size_k > 8192 && k_eff >= 3) ? 3 : 2;
            } else if (mod_512 && size_n > 16384) {
                preferred = 4;
            } else if (mod_256) {
                preferred = 3;
            } else {
                preferred = 2;
            }
            break;
    }

    if (gemm_shape_compat(st, preferred, size_m, size_k, size_n, br.bits, br.half)) {
        return preferred;
    }
    const int fallback[4] = {3, 2, 4, 1};
    for (int s : fallback) {
        if (gemm_shape_compat(st, s, size_m, size_k, size_n, br.bits, br.half)) return s;
    }
    return 0;
}

void validate_shape_dims(int m, int k, int n, int k2, const char* who) {
    if (!valid_k2(k2)) {
        throw std::invalid_argument(std::string(who) + ": invalid EXL3 k2=" + std::to_string(k2) +
                                    " (expected one of 3,4,5,6,7,8,10,12)");
    }
    if (m <= 0 || k <= 0 || n <= 0) {
        throw std::invalid_argument(std::string(who) + ": m, k, n must all be positive");
    }
    if (k % 128 != 0 || n % 128 != 0) {
        throw std::invalid_argument(std::string(who) + ": k and n must be multiples of 128");
    }
}

LaunchPlan build_launch_plan(DeviceState& st, int m, int k, int n, int k2, bool add_residual,
                             Int8Mode resolved_int8, bool allow_coop, bool capturing) {
    const Exl3Bitrate br = decode_k2(k2);
    const int k_eff      = br.bits + (br.half ? 1 : 0);
    auto& ctx            = Exl3Context::instance();

    LaunchPlan plan;
    plan.k2                 = k2;
    plan.m                  = m;
    plan.k                  = k;
    plan.n                  = n;
    plan.add_residual       = add_residual;
    plan.resolved_int8_mode = resolved_int8;

    // -------------------------------------------------------------------------
    // Tier 4 fast-exit for large M (e.g. --prefill-chunk 128): chunked reconstruct_had_bf16 + cuBLAS
    // -------------------------------------------------------------------------
    if (m >= reconstruct_threshold_m()) {
        const int chunk_n         = compute_reconstruct_chunk_n(k, n);
        plan.route                = RouteKind::ReconstructCublas;
        plan.reconstruct_chunk_n  = chunk_n;
        plan.workspace_bytes      = exl3_align_up(static_cast<std::size_t>(k) * chunk_n * sizeof(__nv_bfloat16), 256u);
        plan.kernel_name          = "exl3_reconstruct_had_bf16_" + bitrate_tag(br) + "+cublasGemmEx" +
                           (add_residual ? "_add" : "");
        return plan;
    }

    // -------------------------------------------------------------------------
    // Tier 1: exl3_gemv_int8 (sq non-coop -> coop)
    // -------------------------------------------------------------------------
    if (resolved_int8 != Int8Mode::Disabled && (n % 256 == 0) && (k % 128 == 0) &&
        st.smem_max_optin >= 80 * 1024 && k_eff <= int8_max_k_for_device(st)) {
        const bool residual = (resolved_int8 == Int8Mode::Residual);

        // Tier 1a: Non-cooperative per-slice-scale (`sq`) — Graph-safe even without cooperative launch!
        if (m <= (residual ? 1 : 2) && (n / 256 <= kSqCountersCap)) {
            if (void* fn = select_gemv_int8_sq_kernel(br.bits, br.half, m, residual, add_residual)) {
                int ksplit = 0, rows_per = 0;
                sq_decomp(k, n, 6 * st.num_sms, m, residual, ksplit, rows_per);
                const std::size_t smem_guess =
                    gemv_int8_sq_smem_bytes(br.bits, br.half, m, residual, rows_per);
                const int maxb =
                    ctx.query_occupancy(st, fn, kInt8NumThreads, smem_guess, capturing);
                if (maxb > 0) {
                    const int grid = exl3_min(maxb * st.num_sms, 1024);
                    sq_decomp(k, n, grid, m, residual, ksplit, rows_per);
                    const std::size_t smem =
                        gemv_int8_sq_smem_bytes(br.bits, br.half, m, residual, rows_per);
                    if (ksplit <= kSqKsplitCap && static_cast<int>(smem) <= st.smem_max_optin) {
                        const int pstride = n * (residual ? 2 : 1);
                        const std::size_t ws_ints =
                            static_cast<std::size_t>(kSqWsQsumsInts) +
                            static_cast<std::size_t>(ksplit) * m * pstride;
                        plan.route           = RouteKind::Int8Sq;
                        plan.kernel_ptr      = fn;
                        plan.grid            = grid;
                        plan.block           = kInt8NumThreads;
                        plan.smem_bytes      = smem;
                        plan.workspace_bytes = exl3_align_up(ws_ints * sizeof(int), 256u);
                        plan.kernel_name     = "exl3_gemv_int8_sq_" + bitrate_tag(br) + "_m" +
                                           std::to_string(m) + (residual ? "_res" : "_plain") +
                                           (add_residual ? "_add" : "");
                        return plan;
                    }
                }
            }
        }

        // Tier 1b: Cooperative int8 GEMV (`coop`) when m == 1 and sq declined.
        if (m == 1 && allow_coop) {
            if (void* fn = select_gemv_int8_coop_kernel(br.bits, br.half, residual, add_residual)) {
                const std::size_t smem_guess =
                    coop_int8_smem(k, n, br.bits, br.half, residual, 6 * st.num_sms);
                const int maxb =
                    ctx.query_occupancy(st, fn, kInt8NumThreads, smem_guess, capturing);
                if (maxb > 0) {
                    const int grid = exl3_min(maxb * st.num_sms, 1024);
                    const std::size_t smem =
                        coop_int8_smem(k, n, br.bits, br.half, residual, grid);
                    if (static_cast<int>(smem) <= st.smem_max_optin) {
                        const std::size_t a_had_bytes =
                            exl3_align_up(static_cast<std::size_t>(m) * k * sizeof(half), 256u);
                        const std::size_t ws_bytes = exl3_align_up(
                            (static_cast<std::size_t>(2 * n) + 4u * m + 1024u) * sizeof(int), 256u);
                        plan.route           = RouteKind::Int8Coop;
                        plan.kernel_ptr      = fn;
                        plan.grid            = grid;
                        plan.block           = kInt8NumThreads;
                        plan.smem_bytes      = smem;
                        plan.workspace_bytes = a_had_bytes + ws_bytes;
                        plan.kernel_name     = "exl3_gemv_int8_coop_" + bitrate_tag(br) +
                                           (residual ? "_res" : "_plain") +
                                           (add_residual ? "_add" : "");
                        return plan;
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Tier 2: exl3_gemv (FP16 m16n8k16, m <= 8, 2 <= k_eff <= 4)
    // -------------------------------------------------------------------------
    if (m <= kExl3GemvMaxM && k_eff >= 2 && k_eff <= 4) {
        const int mode = gemv_fp16_env_mode();
        if (mode != 0) {
            const int mmode = (m == 1) ? 0 : 1;
            void* narrow_fn =
                allow_coop ? select_gemv_fp16_coop_kernel(br.bits, br.half, add_residual, mmode, 0, true)
                           : select_gemv_fp16_core_kernel(br.bits, br.half, mmode, 0, true);
            if (narrow_fn) {
                const int narrow_occ = ctx.query_occupancy(st, narrow_fn, 512, 0, capturing);
                if (narrow_occ > 0) {
                    const int narrow_coresident = narrow_occ * st.num_sms;
                    const int cfg = exl3_gemv_cfg(st.cc, m, k, n, k_eff, mode, narrow_coresident);
                    if (cfg >= 0) {
                        void* kernel = (cfg == 0)
                                           ? narrow_fn
                                           : (allow_coop
                                                  ? select_gemv_fp16_coop_kernel(
                                                        br.bits, br.half, add_residual, mmode, cfg, false)
                                                  : select_gemv_fp16_core_kernel(
                                                        br.bits, br.half, mmode, cfg, false));
                        if (kernel) {
                            if (cfg == 0 && !br.half) {
                                void* unbounded =
                                    allow_coop
                                        ? select_gemv_fp16_coop_kernel(
                                              br.bits, false, add_residual, mmode, 0, false)
                                        : select_gemv_fp16_core_kernel(
                                              br.bits, false, mmode, 0, false);
                                if (unbounded) {
                                    const int u_occ =
                                        ctx.query_occupancy(st, unbounded, 512, 0, capturing);
                                    if (u_occ > 0 && n / 32 <= u_occ * st.num_sms) {
                                        kernel = unbounded;
                                    }
                                }
                            }
                            const int block_dim = (cfg == 0) ? 512 : 256;
                            const int cols      = (cfg == 0) ? 32 : 64;
                            const int occ       = ctx.query_occupancy(st, kernel, block_dim, 0, capturing);
                            if (occ > 0) {
                                const int grid =
                                    allow_coop ? exl3_min(n / cols, occ * st.num_sms) : (n / cols);
                                if (grid >= 1) {
                                    const std::size_t a_had_bytes = exl3_align_up(
                                        static_cast<std::size_t>(m) * k * sizeof(half), 256u);
                                    const std::size_t c_tmp_bytes = exl3_align_up(
                                        static_cast<std::size_t>(m) * n * sizeof(float), 256u);
                                    plan.route           = allow_coop ? RouteKind::GemvFp16Coop
                                                                      : RouteKind::GemvFp16Split;
                                    plan.kernel_ptr      = kernel;
                                    plan.grid            = grid;
                                    plan.block           = block_dim;
                                    plan.smem_bytes      = 0;
                                    plan.workspace_bytes = a_had_bytes + c_tmp_bytes;
                                    plan.kernel_name =
                                        std::string(allow_coop ? "exl3_gemv_fp16_coop_"
                                                               : "exl3_gemv_fp16_split_") +
                                        bitrate_tag(br) + (mmode == 0 ? "_m1" : "_m8") +
                                        (cfg == 0 ? "_narrow" : "_wide") +
                                        (add_residual ? "_add" : "");
                                    return plan;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Tier 3: exl3_gemm (general multi-stage MMA, coop or per-slab split fallback)
    // -------------------------------------------------------------------------
    const int shape = select_gemm_shape_heuristic(st, m, k, n, br);
    if (shape > 0) {
        void* fn = allow_coop ? select_gemm_coop_kernel(br.bits, br.half, shape, add_residual)
                              : select_gemm_slab_kernel(br.bits, br.half, shape, add_residual);
        if (fn) {
            const int block_dim    = kExl3GemmBlockDim[shape];
            const std::size_t smem = static_cast<std::size_t>(
                exl3_gemm_shape_smem(shape, br.bits, br.half));
            const int occ = ctx.query_occupancy(st, fn, block_dim, smem, capturing);
            if (occ >= 1) {
                const int tiles_k    = k / kExl3GemmTileK[shape];
                const int tiles_n    = n / kExl3GemmTileN[shape];
                const int max_slices = exl3_max(tiles_k * tiles_n, 1);
                const int grid       = exl3_max(exl3_min(max_slices, occ * st.num_sms), 1);
                const int slab_m     = exl3_min(m, kExl3GemmTileM[shape]);
                const std::size_t a_had_bytes =
                    exl3_align_up(static_cast<std::size_t>(m) * k * sizeof(half), 256u);
                const std::size_t c_part_bytes =
                    exl3_align_up(static_cast<std::size_t>(slab_m) * n * sizeof(float), 256u);
                plan.route           = allow_coop ? RouteKind::GemmCoop : RouteKind::GemmSplit;
                plan.kernel_ptr      = fn;
                plan.grid            = grid;
                plan.block           = block_dim;
                plan.smem_bytes      = smem;
                plan.gemm_shape_idx  = shape;
                plan.workspace_bytes = a_had_bytes + c_part_bytes;
                plan.kernel_name =
                    std::string(allow_coop ? "exl3_gemm_coop_" : "exl3_gemm_split_") +
                    bitrate_tag(br) + "_s" + std::to_string(shape) + (add_residual ? "_add" : "");
                return plan;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Tier 4 ultimate fallback: chunked reconstruct_had_bf16 + cublasGemmEx
    // -------------------------------------------------------------------------
    const int chunk_n        = compute_reconstruct_chunk_n(k, n);
    plan.route               = RouteKind::ReconstructCublas;
    plan.reconstruct_chunk_n = chunk_n;
    plan.workspace_bytes =
        exl3_align_up(static_cast<std::size_t>(k) * chunk_n * sizeof(__nv_bfloat16), 256u);
    plan.kernel_name = "exl3_reconstruct_had_bf16_" + bitrate_tag(br) + "+cublasGemmEx_fallback" +
                       (add_residual ? "_add" : "");
    return plan;
}

} // namespace

const char* route_kind_name(RouteKind route) noexcept {
    switch (route) {
        case RouteKind::Int8Sq:            return "int8_sq";
        case RouteKind::Int8Coop:          return "int8_coop";
        case RouteKind::GemvFp16Coop:      return "gemv_fp16_coop";
        case RouteKind::GemvFp16Split:     return "gemv_fp16_split";
        case RouteKind::GemmCoop:          return "gemm_coop";
        case RouteKind::GemmSplit:         return "gemm_split";
        case RouteKind::ReconstructCublas: return "reconstruct_cublas";
    }
    return "unknown";
}

Int8Mode resolve_int8_mode(int device) {
    const int ov = g_int8_mode_override.load(std::memory_order_relaxed);
    if (ov == static_cast<int>(Int8Mode::Disabled)) return Int8Mode::Disabled;
    if (ov == static_cast<int>(Int8Mode::Residual)) return Int8Mode::Residual;
    if (ov == static_cast<int>(Int8Mode::Plain)) return Int8Mode::Plain;

    const int env_mode = env_int8_mode_cached();
    if (env_mode >= 0) { return static_cast<Int8Mode>(env_mode); }

    const DeviceState& st = Exl3Context::instance().ensure_initialized(device);
    // RFC Task 1.1: auto ON (Mode 1 residual fidelity) on Hopper/Blackwell; auto OFF on Ampere/Ada.
    if (st.cc == kCcHopper || st.cc == kCcBlackwell) { return Int8Mode::Residual; }
    return Int8Mode::Disabled;
}

void set_int8_mode_override(Int8Mode mode) {
    g_int8_mode_override.store(static_cast<int>(mode), std::memory_order_relaxed);
}

void set_force_non_cooperative(bool force) {
    g_force_non_cooperative.store(force, std::memory_order_relaxed);
}

bool force_non_cooperative() noexcept {
    return g_force_non_cooperative.load(std::memory_order_relaxed);
}

std::size_t workspace_bytes(int m, int k, int n, int k2, int device) {
    validate_shape_dims(m, k, n, k2, "exl3::workspace_bytes");
    (void)device;

    if (m >= reconstruct_threshold_m()) {
        const int chunk_n = compute_reconstruct_chunk_n(k, n);
        return exl3_align_up(static_cast<std::size_t>(k) * chunk_n * sizeof(__nv_bfloat16), 256u);
    }

    std::size_t need = 0;

    // Tier 1a (Int8Sq) upper bound for m <= 2 (evaluating grid = 1024 gives exact worst-case ksplit).
    if (m <= 2 && (n % 256 == 0) && (n / 256 <= kSqCountersCap)) {
        for (bool residual : {false, true}) {
            if (m >= 2 && residual) continue;
            int ksplit = 0, rows_per = 0;
            sq_decomp(k, n, 1024, m, residual, ksplit, rows_per);
            if (ksplit <= kSqKsplitCap) {
                const int pstride = n * (residual ? 2 : 1);
                const std::size_t ws_ints =
                    static_cast<std::size_t>(kSqWsQsumsInts) +
                    static_cast<std::size_t>(ksplit) * m * pstride;
                const std::size_t b = exl3_align_up(ws_ints * sizeof(int), 256u);
                if (b > need) need = b;
            }
        }
    }

    // Tier 1b (Int8Coop) upper bound for m == 1.
    if (m == 1 && (n % 256 == 0)) {
        const std::size_t a_had =
            exl3_align_up(static_cast<std::size_t>(m) * k * sizeof(half), 256u);
        const std::size_t ws =
            exl3_align_up((static_cast<std::size_t>(2 * n) + 4u * m + 1024u) * sizeof(int), 256u);
        if (a_had + ws > need) need = a_had + ws;
    }

    // Tier 2 (FP16 GEMV): A_had + FP32 C_tmp.
    if (m <= kExl3GemvMaxM) {
        const std::size_t a_had =
            exl3_align_up(static_cast<std::size_t>(m) * k * sizeof(half), 256u);
        const std::size_t c_tmp =
            exl3_align_up(static_cast<std::size_t>(m) * n * sizeof(float), 256u);
        if (a_had + c_tmp > need) need = a_had + c_tmp;
    }

    // Tier 3 (EXL3 GEMM): A_had + FP32 C_partial for one slab (min(m, 64) rows).
    {
        const std::size_t a_had =
            exl3_align_up(static_cast<std::size_t>(m) * k * sizeof(half), 256u);
        const int slab_m = exl3_min(m, 64);
        const std::size_t c_part =
            exl3_align_up(static_cast<std::size_t>(slab_m) * n * sizeof(float), 256u);
        if (a_had + c_part > need) need = a_had + c_part;
    }

    return need;
}

LaunchPlan exl3_warmup_shape(int m, int k, int n, int k2, bool add_residual, int device,
                             bool log_route) {
    validate_shape_dims(m, k, n, k2, "exl3_warmup_shape");
    auto& ctx       = Exl3Context::instance();
    DeviceState& st = ctx.ensure_initialized(device);
    const Int8Mode mode = resolve_int8_mode(device);

    const bool allow_coop_eager = st.coop_launch_supported && !force_non_cooperative();
    const bool allow_coop_graph = allow_coop_eager && st.coop_graph_capture_ok;

    // Warm both the eager plan and the capture-mode plan (identical when WDDM supports coop capture,
    // or non-cooperative split fallback if coop capture is unsupported).
    const PlanCacheKey eager_key{
        m, k, n, k2, add_residual, static_cast<int>(mode), allow_coop_eager};
    const LaunchPlan eager_plan =
        build_launch_plan(st, m, k, n, k2, add_residual, mode, allow_coop_eager, false);
    ctx.store_plan(st, eager_key, eager_plan);

    if (allow_coop_graph != allow_coop_eager) {
        const PlanCacheKey graph_key{
            m, k, n, k2, add_residual, static_cast<int>(mode), allow_coop_graph};
        const LaunchPlan graph_plan =
            build_launch_plan(st, m, k, n, k2, add_residual, mode, allow_coop_graph, false);
        ctx.store_plan(st, graph_key, graph_plan);
        if (graph_plan.route == RouteKind::ReconstructCublas) {
            std::lock_guard<std::mutex> blas_lock(st.cublas_mtx);
            (void)ctx.ensure_cublas(st, device, /*capturing=*/false);
        }
    }
    if (eager_plan.route == RouteKind::ReconstructCublas) {
        std::lock_guard<std::mutex> blas_lock(st.cublas_mtx);
        (void)ctx.ensure_cublas(st, device, /*capturing=*/false);
    }

    if (log_route || route_log_env_enabled()) {
        std::fprintf(stderr,
                     "[EXL3_ROUTE] N=%d K=%d k2=%d M=%d add_residual=%d int8_mode=%d -> %s "
                     "(route=%s grid=%d block=%d smem=%zu ws=%zu)\n",
                     n, k, k2, m, add_residual ? 1 : 0, static_cast<int>(mode),
                     eager_plan.kernel_name.c_str(), route_kind_name(eager_plan.route),
                     eager_plan.grid, eager_plan.block, eager_plan.smem_bytes,
                     eager_plan.workspace_bytes);
    }
    return eager_plan;
}

RouteKind exl3_matmul_bf16(const LaunchParams& params) {
    validate_shape_dims(params.m, params.k, params.n, params.k2, "exl3_matmul_bf16");
    if (!params.x || !params.trellis || !params.suh || !params.svh || !params.out) {
        throw std::invalid_argument("exl3_matmul_bf16: null tensor pointer");
    }
    if ((reinterpret_cast<std::uintptr_t>(params.x) & 15u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(params.out) & 15u) != 0) {
        throw std::invalid_argument("exl3_matmul_bf16: x and out must be 16-byte aligned");
    }

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    EXL3_CUDA_CHECK(cudaStreamIsCapturing(params.stream, &cap_status));
    const bool capturing = (cap_status != cudaStreamCaptureStatusNone);

    auto& ctx = Exl3Context::instance();
    int dev   = 0;
    EXL3_CUDA_CHECK(cudaGetDevice(&dev));
    DeviceState& st =
        capturing ? ctx.get_initialized_readonly(dev) : ctx.ensure_initialized(dev);

    // Resolve int8 mode without triggering initialization during capture.
    Int8Mode mode = Int8Mode::Disabled;
    {
        const int ov = g_int8_mode_override.load(std::memory_order_relaxed);
        if (ov >= 0) {
            mode = static_cast<Int8Mode>(ov);
        } else {
            const int env_mode = env_int8_mode_cached();
            if (env_mode >= 0) {
                mode = static_cast<Int8Mode>(env_mode);
            } else {
                mode = (st.cc == kCcHopper || st.cc == kCcBlackwell) ? Int8Mode::Residual
                                                                     : Int8Mode::Disabled;
            }
        }
    }

    const bool allow_coop = st.coop_launch_supported && !force_non_cooperative() &&
                            (!capturing || st.coop_graph_capture_ok);
    const PlanCacheKey key{params.m, params.k, params.n, params.k2, params.add_residual,
                           static_cast<int>(mode), allow_coop};

    LaunchPlan plan;
    if (!ctx.lookup_plan(st, key, plan)) {
        if (capturing) {
            throw std::runtime_error(
                "exl3_matmul_bf16: shape (M=" + std::to_string(params.m) +
                ", K=" + std::to_string(params.k) + ", N=" + std::to_string(params.n) +
                ", k2=" + std::to_string(params.k2) +
                ") was not warmed up before CUDA Graph capture; call exl3_warmup_shape() first");
        }
        plan = build_launch_plan(st, params.m, params.k, params.n, params.k2, params.add_residual,
                                 mode, allow_coop, false);
        ctx.store_plan(st, key, plan);
    }

    if (plan.workspace_bytes > 0) {
        if (!params.workspace || params.workspace_bytes < plan.workspace_bytes) {
            throw std::invalid_argument(
                "exl3_matmul_bf16: workspace too small (need " +
                std::to_string(plan.workspace_bytes) + " B, got " +
                std::to_string(params.workspace_bytes) + " B)");
        }
    }

    auto* ws_bytes = static_cast<std::uint8_t*>(params.workspace);

    switch (plan.route) {
        case RouteKind::Int8Sq: {
            if (int8_trace_enabled()) {
                std::fprintf(stderr,
                             "[EXL3_INT8_GEMV_TRACE] kernel=%s mode=%d k2=%d m=%d k=%d n=%d "
                             "add_residual=%d grid=%d smem=%zu\n",
                             plan.kernel_name.c_str(), static_cast<int>(mode), params.k2, params.m,
                             params.k, params.n, params.add_residual ? 1 : 0, plan.grid,
                             plan.smem_bytes);
            }
            const __nv_bfloat16* A_ptr   = params.x;
            const std::uint16_t* B_ptr   = params.trellis;
            __nv_bfloat16* C_ptr         = params.out;
            int size_m                   = params.m;
            int size_k                   = params.k;
            int size_n                   = params.n;
            int* sq_counters_ptr         = st.sq_counters();
            int* ws_ptr                  = reinterpret_cast<int*>(ws_bytes);
            const half* suh_ptr          = params.suh;
            const half* svh_ptr          = params.svh;
            void* args[] = {&A_ptr, &B_ptr, &C_ptr, &size_m, &size_k, &size_n,
                            &sq_counters_ptr, &ws_ptr, &suh_ptr, &svh_ptr};
            EXL3_CUDA_CHECK(cudaLaunchKernel(plan.kernel_ptr, dim3(plan.grid), dim3(plan.block),
                                             args, plan.smem_bytes, params.stream));
            return RouteKind::Int8Sq;
        }

        case RouteKind::Int8Coop: {
            if (int8_trace_enabled()) {
                std::fprintf(stderr,
                             "[EXL3_INT8_GEMV_TRACE] kernel=%s mode=%d k2=%d m=%d k=%d n=%d "
                             "add_residual=%d grid=%d smem=%zu\n",
                             plan.kernel_name.c_str(), static_cast<int>(mode), params.k2, params.m,
                             params.k, params.n, params.add_residual ? 1 : 0, plan.grid,
                             plan.smem_bytes);
            }
            const std::size_t a_had_bytes =
                exl3_align_up(static_cast<std::size_t>(params.m) * params.k * sizeof(half), 256u);
            const __nv_bfloat16* A_ptr = params.x;
            const std::uint16_t* B_ptr = params.trellis;
            __nv_bfloat16* C_ptr       = params.out;
            int size_m                 = params.m;
            int size_k                 = params.k;
            int size_n                 = params.n;
            half* A_had_ptr            = reinterpret_cast<half*>(ws_bytes);
            int* ws_ptr                = reinterpret_cast<int*>(ws_bytes + a_had_bytes);
            const half* suh_ptr        = params.suh;
            const half* svh_ptr        = params.svh;
            void* args[] = {&A_ptr, &B_ptr, &C_ptr, &size_m, &size_k, &size_n,
                            &ws_ptr, &suh_ptr, &A_had_ptr, &svh_ptr};
            EXL3_CUDA_CHECK(cudaLaunchCooperativeKernel(plan.kernel_ptr, dim3(plan.grid),
                                                        dim3(plan.block), args, plan.smem_bytes,
                                                        params.stream));
            return RouteKind::Int8Coop;
        }

        case RouteKind::GemvFp16Coop: {
            const std::size_t a_had_bytes =
                exl3_align_up(static_cast<std::size_t>(params.m) * params.k * sizeof(half), 256u);
            const __nv_bfloat16* A_ptr = params.x;
            const std::uint16_t* B_ptr = params.trellis;
            __nv_bfloat16* C_ptr       = params.out;
            half* A_had_ptr            = reinterpret_cast<half*>(ws_bytes);
            float* C_tmp_ptr           = reinterpret_cast<float*>(ws_bytes + a_had_bytes);
            int size_m                 = params.m;
            int size_k                 = params.k;
            int size_n                 = params.n;
            const half* suh_ptr        = params.suh;
            const half* svh_ptr        = params.svh;
            void* args[] = {&A_ptr, &B_ptr, &C_ptr, &C_tmp_ptr, &size_m, &size_k, &size_n,
                            &suh_ptr, &A_had_ptr, &svh_ptr};
            EXL3_CUDA_CHECK(cudaLaunchCooperativeKernel(plan.kernel_ptr, dim3(plan.grid),
                                                        dim3(plan.block), args, 0, params.stream));
            return RouteKind::GemvFp16Coop;
        }

        case RouteKind::GemvFp16Split: {
            const std::size_t a_had_bytes =
                exl3_align_up(static_cast<std::size_t>(params.m) * params.k * sizeof(half), 256u);
            half* A_had_ptr  = reinterpret_cast<half*>(ws_bytes);
            float* C_tmp_ptr = reinterpret_cast<float*>(ws_bytes + a_had_bytes);

            launch_had_bf16_to_hf_r_128(params.x, A_had_ptr, params.suh, params.m, params.k,
                                        params.stream);

            const half* A_had_c        = A_had_ptr;
            const std::uint16_t* B_ptr = params.trellis;
            int size_m                 = params.m;
            int size_k                 = params.k;
            int size_n                 = params.n;
            void* args[] = {&A_had_c, &B_ptr, &C_tmp_ptr, &size_m, &size_k, &size_n};
            EXL3_CUDA_CHECK(cudaLaunchKernel(plan.kernel_ptr, dim3(plan.grid), dim3(plan.block),
                                             args, 0, params.stream));

            launch_had_f_to_bf16_r_128(C_tmp_ptr, params.out, params.svh, params.m, params.n,
                                       params.add_residual, params.stream);
            return RouteKind::GemvFp16Split;
        }

        case RouteKind::GemmCoop: {
            const std::size_t a_had_bytes =
                exl3_align_up(static_cast<std::size_t>(params.m) * params.k * sizeof(half), 256u);
            const __nv_bfloat16* A_ptr = params.x;
            const std::uint16_t* B_ptr = params.trellis;
            __nv_bfloat16* C_ptr       = params.out;
            half* A_had_ptr            = reinterpret_cast<half*>(ws_bytes);
            float* C_partial_ptr       = reinterpret_cast<float*>(ws_bytes + a_had_bytes);
            int size_m                 = params.m;
            int size_k                 = params.k;
            int size_n                 = params.n;
            int* locks_ptr             = st.gemm_locks();
            const half* suh_ptr        = params.suh;
            const half* svh_ptr        = params.svh;
            void* args[] = {&A_ptr, &B_ptr, &C_ptr, &C_partial_ptr, &size_m, &size_k, &size_n,
                            &locks_ptr, &suh_ptr, &A_had_ptr, &svh_ptr};
            EXL3_CUDA_CHECK(cudaLaunchCooperativeKernel(plan.kernel_ptr, dim3(plan.grid),
                                                        dim3(plan.block), args, plan.smem_bytes,
                                                        params.stream));
            return RouteKind::GemmCoop;
        }

        case RouteKind::GemmSplit: {
            const std::size_t a_had_bytes =
                exl3_align_up(static_cast<std::size_t>(params.m) * params.k * sizeof(half), 256u);
            half* A_had_ptr      = reinterpret_cast<half*>(ws_bytes);
            float* C_partial_ptr = reinterpret_cast<float*>(ws_bytes + a_had_bytes);

            launch_had_bf16_to_hf_r_128(params.x, A_had_ptr, params.suh, params.m, params.k,
                                        params.stream);

            const int tile_m = kExl3GemmTileM[plan.gemm_shape_idx];
            int rem_m        = params.m;
            int m_off        = 0;
            while (rem_m > 0) {
                int slab_m                 = exl3_min(rem_m, tile_m);
                const half* A_slab         = A_had_ptr + static_cast<std::size_t>(m_off) * params.k;
                const std::uint16_t* B_ptr = params.trellis;
                __nv_bfloat16* C_slab = params.out + static_cast<std::size_t>(m_off) * params.n;
                int size_k            = params.k;
                int size_n            = params.n;
                int* locks_ptr        = st.gemm_locks();
                const half* svh_ptr   = params.svh;
                void* args[] = {&A_slab, &B_ptr, &C_slab, &C_partial_ptr, &slab_m, &size_k,
                                &size_n, &locks_ptr, &svh_ptr};
                EXL3_CUDA_CHECK(cudaLaunchKernel(plan.kernel_ptr, dim3(plan.grid), dim3(plan.block),
                                                 args, plan.smem_bytes, params.stream));
                m_off += tile_m;
                rem_m -= tile_m;
            }
            return RouteKind::GemmSplit;
        }

        case RouteKind::ReconstructCublas: {
            auto* w_chunk       = reinterpret_cast<__nv_bfloat16*>(ws_bytes);
            const int chunk_n   = plan.reconstruct_chunk_n;
            const float alpha   = 1.0f;
            const float beta    = params.add_residual ? 1.0f : 0.0f;

            std::lock_guard<std::mutex> blas_lock(st.cublas_mtx);
            cublasHandle_t blas_handle     = ctx.ensure_cublas(st, dev, capturing);
            const cublasStatus_t stream_st = cublasSetStream(blas_handle, params.stream);
            if (stream_st != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("EXL3 cublasSetStream failed: " +
                                         std::to_string(static_cast<int>(stream_st)));
            }

            for (int n_off = 0; n_off < params.n; n_off += chunk_n) {
                const int n_cols = exl3_min(chunk_n, params.n - n_off);
                exl3_reconstruct_had_bf16(params.trellis, params.suh, params.svh, w_chunk, params.k,
                                          params.n, n_off, n_cols, params.k2, params.stream);

                // Column-major view:
                //   W_chunk row-major [K, n_cols] == col-major [n_cols, K], lda = n_cols
                //   x       row-major [M, K]      == col-major [K, M],      ldb = K
                //   out+off row-major [M, N]      == col-major [n_cols, M], ldc = N
                const cublasStatus_t gemm_st = cublasGemmEx(
                    blas_handle, CUBLAS_OP_N, CUBLAS_OP_N, n_cols, params.m, params.k, &alpha,
                    w_chunk, CUDA_R_16BF, n_cols, params.x, CUDA_R_16BF, params.k, &beta,
                    params.out + n_off, CUDA_R_16BF, params.n, CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (gemm_st != CUBLAS_STATUS_SUCCESS) {
                    throw std::runtime_error("EXL3 cublasGemmEx failed: " +
                                             std::to_string(static_cast<int>(gemm_st)));
                }
            }
            return RouteKind::ReconstructCublas;
        }
    }

    throw std::logic_error("exl3_matmul_bf16: unreachable route kind");
}

} // namespace ninfer::ops::exl3
