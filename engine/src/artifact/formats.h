#pragma once

#include "core/weight.h"

#include <cstdint>
#include <string_view>

namespace ninfer::artifact {

[[nodiscard]] QType parse_format(std::string_view name);
[[nodiscard]] QuantLayout parse_layout(std::string_view name);
[[nodiscard]] std::string_view format_name(QType format) noexcept;
[[nodiscard]] std::string_view layout_name(QuantLayout layout) noexcept;
// EXL3 mul1 half-bit rate (k2 = tile_u16 / 8) encoded in an artifact format spelling; zero if not EXL3.
[[nodiscard]] std::uint64_t exl3_k2_from_format(std::string_view name) noexcept;
// Canonical artifact format spelling for an admitted EXL3 mul1 k2 rate; empty otherwise.
[[nodiscard]] std::string_view exl3_format_name(std::uint64_t k2) noexcept;

inline constexpr std::string_view kRawBytesEncoding = "raw_bytes_v1";

} // namespace ninfer::artifact
