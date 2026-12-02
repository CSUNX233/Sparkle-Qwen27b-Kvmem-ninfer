#include "ops/linear/exl3/exl3_linear.h"

#include "core/layout.h"
#include "ops/exl3_kernels/exl3_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

constexpr int kCanonicalExl3K2          = 8;
constexpr int kDefaultReconstructThresh = 256;

bool aligned_to(const void* pointer, std::uintptr_t alignment) noexcept {
    return pointer != nullptr &&
           (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1u)) == 0;
}

bool ranges_overlap(const void* lhs, std::size_t lhs_bytes, const void* rhs,
                    std::size_t rhs_bytes) noexcept {
    if (lhs == nullptr || rhs == nullptr || lhs_bytes == 0 || rhs_bytes == 0) { return false; }
    const auto lhs_begin = reinterpret_cast<std::uintptr_t>(lhs);
    const auto rhs_begin = reinterpret_cast<std::uintptr_t>(rhs);
    if (lhs_begin <= rhs_begin) { return rhs_begin - lhs_begin < lhs_bytes; }
    return lhs_begin - rhs_begin < rhs_bytes;
}

int read_reconstruct_threshold_m() noexcept {
#if defined(_MSC_VER)
    char* buf     = nullptr;
    std::size_t n = 0;
    if (_dupenv_s(&buf, &n, "NINFER_EXL3_RECONSTRUCT_THRESHOLD") != 0 || buf == nullptr) {
        return kDefaultReconstructThresh;
    }
    const int parsed = buf[0] != '\0' ? std::atoi(buf) : 0;
    std::free(buf);
    return parsed >= 1 ? parsed : kDefaultReconstructThresh;
#else
    const char* value = std::getenv("NINFER_EXL3_RECONSTRUCT_THRESHOLD");
    if (value == nullptr || value[0] == '\0') { return kDefaultReconstructThresh; }
    const int parsed = std::atoi(value);
    return parsed >= 1 ? parsed : kDefaultReconstructThresh;
#endif
}

struct Exl3PlaneBytes {
    std::size_t trellis = 0;
    std::size_t suh     = 0;
    std::size_t svh     = 0;
};

Exl3PlaneBytes exl3_plane_bytes(const Weight& w) {
    const auto tiles_k   = static_cast<std::size_t>(w.k / 16);
    const auto tiles_n   = static_cast<std::size_t>(w.n / 16);
    const auto tile_u16  = static_cast<std::size_t>(w.group) * 8u;
    const auto max_size  = std::numeric_limits<std::size_t>::max();
    if (tiles_k > max_size / tiles_n) {
        throw std::overflow_error("exl3 linear: trellis tile count overflows size_t");
    }
    const std::size_t tiles = tiles_k * tiles_n;
    const std::size_t tile_bytes = tile_u16 * sizeof(std::uint16_t);
    if (tiles > max_size / tile_bytes) {
        throw std::overflow_error("exl3 linear: trellis byte size overflows size_t");
    }
    return {
        tiles * tile_bytes,
        static_cast<std::size_t>(w.k) * sizeof(std::uint16_t),
        static_cast<std::size_t>(w.n) * sizeof(std::uint16_t),
    };
}

void validate_exl3_io(const Tensor& x, const Weight& w, const Tensor& out,
                      const Exl3PlaneBytes& planes, const char* label) {
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(label) + ": x and out must be BF16");
    }
    if (x.ne[0] != w.k || x.ne[1] <= 0 || x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument(std::string(label) + ": x must have shape [K,T] with T > 0");
    }
    if (out.ne[0] != w.n || out.ne[1] != x.ne[1] || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument(std::string(label) + ": out must have shape [N,T]");
    }
    if (!x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument(std::string(label) + ": x and out must be contiguous");
    }
    if (!aligned_to(x.data, 16) || !aligned_to(out.data, 16)) {
        throw std::invalid_argument(std::string(label) +
                                    ": x and out must be non-null and 16-byte aligned");
    }
    const std::size_t x_bytes   = x.bytes();
    const std::size_t out_bytes = out.bytes();
    if (ranges_overlap(x.data, x_bytes, out.data, out_bytes)) {
        throw std::invalid_argument(std::string(label) + ": x and out must not overlap");
    }
    if (ranges_overlap(out.data, out_bytes, w.qdata, planes.trellis) ||
        ranges_overlap(out.data, out_bytes, w.qhigh, planes.suh) ||
        ranges_overlap(out.data, out_bytes, w.scales, planes.svh)) {
        throw std::invalid_argument(std::string(label) + ": out must not overlap weight planes");
    }
}

void execute_exl3(const Tensor& x, const Weight& w, Tensor& out, bool add_residual,
                  LinearPolicy policy, WorkspaceArena& workspace, cudaStream_t stream,
                  const char* label) {
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument(std::string(label) + ": invalid compute policy");
    }
    require_exl3_weight(w, label);
    const Exl3PlaneBytes planes = exl3_plane_bytes(w);
    validate_exl3_io(x, w, out, planes, label);

    const std::int32_t tokens   = x.ne[1];
    const std::size_t need      = exl3::workspace_bytes(tokens, w.k, w.n, w.group);
    auto scope                  = workspace.scope();
    DeviceSpan scratch{};
    if (need > 0) {
        scratch = workspace.alloc_bytes(need, 256);
        if (!aligned_to(scratch.data, 256)) {
            throw std::invalid_argument(std::string(label) +
                                        ": workspace allocation must be 256-byte aligned");
        }
        const std::size_t x_bytes   = x.bytes();
        const std::size_t out_bytes = out.bytes();
        if (ranges_overlap(scratch.data, scratch.bytes, x.data, x_bytes) ||
            ranges_overlap(scratch.data, scratch.bytes, out.data, out_bytes) ||
            ranges_overlap(scratch.data, scratch.bytes, w.qdata, planes.trellis) ||
            ranges_overlap(scratch.data, scratch.bytes, w.qhigh, planes.suh) ||
            ranges_overlap(scratch.data, scratch.bytes, w.scales, planes.svh)) {
            throw std::invalid_argument(std::string(label) +
                                        ": workspace must not overlap x, out, or weight planes");
        }
    }

    exl3::LaunchParams params{};
    params.x               = static_cast<const __nv_bfloat16*>(x.data);
    params.trellis         = static_cast<const std::uint16_t*>(w.qdata);
    params.suh             = static_cast<const __half*>(w.qhigh);
    params.svh             = static_cast<const __half*>(w.scales);
    params.out             = static_cast<__nv_bfloat16*>(out.data);
    params.m               = tokens;
    params.k               = w.k;
    params.n               = w.n;
    params.k2              = w.group;
    params.add_residual    = add_residual;
    params.workspace       = scratch.data;
    params.workspace_bytes = scratch.bytes;
    params.stream          = stream;

    (void)exl3::exl3_matmul_bf16(params);
}

} // namespace

void require_exl3_weight(const Weight& w, const char* label) {
    if (!is_exl3(w.qtype) || w.layout != QuantLayout::Exl3Trellis) {
        throw std::invalid_argument(std::string(label) +
                                    ": expected EXL3_MUL1 weight with Exl3Trellis layout");
    }
    if (w.scale_dtype != DType::FP16) {
        throw std::invalid_argument(std::string(label) + ": EXL3 weight scale_dtype must be FP16");
    }
    if (w.group <= 0 || !is_valid_exl3_k2(static_cast<std::uint64_t>(w.group)) ||
        !exl3::valid_k2(w.group)) {
        throw std::invalid_argument(
            std::string(label) +
            ": EXL3 weight group (k2) must be one of {3, 4, 5, 6, 7, 8, 10, 12}");
    }
    if (w.group_size != static_cast<std::uint32_t>(w.group)) {
        throw std::invalid_argument(std::string(label) +
                                    ": EXL3 weight group_size must match group (k2)");
    }
    if (w.n <= 0 || w.k <= 0 || (w.n % 128) != 0 || (w.k % 128) != 0) {
        throw std::invalid_argument(
            std::string(label) +
            ": EXL3 weight requires positive N and K that are multiples of 128");
    }
    if (w.padded_shape[0] != w.n || w.padded_shape[1] != w.k) {
        throw std::invalid_argument(std::string(label) +
                                    ": EXL3 weight padded_shape must match logical [N,K]");
    }
    if (w.input_columns != nullptr) {
        throw std::invalid_argument(std::string(label) +
                                    ": EXL3 weight does not support input_columns gather");
    }
    if (!aligned_to(w.qdata, 16) || !aligned_to(w.qhigh, 16) || !aligned_to(w.scales, 16)) {
        throw std::invalid_argument(
            std::string(label) +
            ": EXL3 trellis/suh/svh planes must be non-null and 16-byte aligned");
    }
    const Exl3PlaneBytes planes = exl3_plane_bytes(w);
    if (ranges_overlap(w.qdata, planes.trellis, w.qhigh, planes.suh) ||
        ranges_overlap(w.qdata, planes.trellis, w.scales, planes.svh) ||
        ranges_overlap(w.qhigh, planes.suh, w.scales, planes.svh)) {
        throw std::invalid_argument(std::string(label) +
                                    ": EXL3 trellis/suh/svh weight planes must not overlap");
    }
}

std::size_t exl3_linear_workspace_capacity_bytes(std::int32_t output_rows, std::int32_t input_rows,
                                                 LinearPolicy policy, std::int32_t min_tokens,
                                                 std::int32_t max_tokens) {
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("exl3 linear workspace: invalid compute policy");
    }
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("exl3 linear workspace: invalid token interval");
    }
    if (output_rows <= 0 || input_rows <= 0 || (output_rows % 128) != 0 ||
        (input_rows % 128) != 0) {
        throw std::invalid_argument(
            "exl3 linear workspace: N and K must be positive multiples of 128");
    }

    // exl3::workspace_bytes is independent of k2 and piecewise-monotone across the dispatch
    // regimes: m=1 (int8 sq/coop), m=2 (int8 sq), m in [3, 8] (fp16 gemv / gemm),
    // m in [9, thresh-1] (gemm), and m >= thresh (chunked reconstruct <= 64 MiB). Checking the
    // endpoints plus every regime boundary inside [min_tokens, max_tokens] gives the exact peak.
    const std::int32_t thresh = read_reconstruct_threshold_m();
    const std::array<std::int32_t, 8> candidates{
        min_tokens, max_tokens, 1, 2, 8, 64, thresh - 1, thresh,
    };

    std::size_t peak = 0;
    for (const std::int32_t tokens : candidates) {
        if (tokens < min_tokens || tokens > max_tokens) { continue; }
        peak = std::max(peak, exl3::workspace_bytes(tokens, input_rows, output_rows,
                                                    kCanonicalExl3K2));
    }

    WorkspaceLayoutBuilder layout;
    if (peak > 0) { (void)layout.alloc_bytes(peak, 256); }
    return layout.peak_bytes(256);
}

void exl3_warmup_weight(const Weight& w, std::int32_t tokens, bool add_residual, bool log_route) {
    const char* label = add_residual ? "exl3 linear_add warmup" : "exl3 linear warmup";
    require_exl3_weight(w, label);
    if (tokens <= 0) {
        throw std::invalid_argument(std::string(label) + ": tokens must be positive");
    }
    (void)exl3::exl3_warmup_shape(tokens, w.k, w.n, w.group, add_residual, /*device=*/-1,
                                  log_route);
}

void exl3_linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                 WorkspaceArena& workspace, cudaStream_t stream) {
    execute_exl3(x, w, out, /*add_residual=*/false, policy, workspace, stream, "exl3 linear");
}

void exl3_linear_add(const Tensor& x, const Weight& w, Tensor& residual_out, LinearPolicy policy,
                     WorkspaceArena& workspace, cudaStream_t stream) {
    execute_exl3(x, w, residual_out, /*add_residual=*/true, policy, workspace, stream,
                 "exl3 linear_add");
}

} // namespace ninfer::ops::detail
