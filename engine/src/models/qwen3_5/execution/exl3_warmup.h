#pragma once

#include "models/qwen3_5/execution/parameters.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::models::qwen3_5::execution {

struct Exl3WarmupSummary {
    std::size_t weights_warmed = 0;
    std::size_t unique_shapes  = 0;
    std::size_t width_count    = 0;
};

// Pre-warms every EXL3_MUL1 weight across the given token widths prior to CUDA Graph capture
// and prints one concise route summary line to stderr when EXL3 weights are present.
Exl3WarmupSummary warmup_exl3_weights(const Parameters& parameters,
                                      std::span<const std::int32_t> widths,
                                      bool log_summary = true);

} // namespace ninfer::models::qwen3_5::execution
