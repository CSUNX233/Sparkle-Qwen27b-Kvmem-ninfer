#pragma once

// EXL3 (QTIP trellis, mul1 codebook) execution routing for ninfer::ops::linear and
// ninfer::ops::linear_add. Bridges NInfer's Weight/Tensor/WorkspaceArena contracts onto the
// standalone ninfer::ops::exl3 kernel library (ops/exl3_kernels/exl3_kernels.h).

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

// Validates that `w` is a resident, 16-byte-aligned EXL3_MUL1 / Exl3Trellis weight with an
// admitted half-bit rate k2 in `w.group` and 128-aligned dimensions (N % 128 == 0, K % 128 == 0).
void require_exl3_weight(const Weight& w, const char* label);

// High-water caller-owned transient workspace bytes required across every token count T in the
// inclusive [min_tokens, max_tokens] interval for both linear and linear_add.
[[nodiscard]] std::size_t exl3_linear_workspace_capacity_bytes(std::int32_t output_rows,
                                                               std::int32_t input_rows,
                                                               LinearPolicy policy,
                                                               std::int32_t min_tokens,
                                                               std::int32_t max_tokens);

// Pre-warms and caches the EXL3 launch plan for (w, tokens, add_residual) before CUDA Graph
// capture. Must be called outside stream capture.
void exl3_warmup_weight(const Weight& w, std::int32_t tokens, bool add_residual,
                        bool log_route = false);

// Computes BF16 out = W @ x for QType::EXL3_MUL1.
void exl3_linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                 WorkspaceArena& workspace, cudaStream_t stream);

// Computes BF16 residual_out += W @ x for QType::EXL3_MUL1.
void exl3_linear_add(const Tensor& x, const Weight& w, Tensor& residual_out, LinearPolicy policy,
                     WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninfer::ops::detail
