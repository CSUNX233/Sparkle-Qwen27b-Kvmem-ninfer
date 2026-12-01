// EXL3_MUL1 (Exl3Trellis) qualification suite for ninfer::ops::linear_add.
//
// Exercises the public contract in include/ninfer/ops/linear_add.h against the complete fused FP64
// oracle `ideal[n, t] = residual[n, t] + sum_k W_dequant[n, k] * x[k, t]` across:
//   - all 8 admitted half-bit rates k2 in {3, 4, 5, 6, 7, 8, 10, 12} (integer & half-integer);
//   - token extents spanning every dispatch boundary T in {1, 2, 4, 8, 9, 16, 64, 65, 128};
//   - both overloads (A16Only convenience + policy-bearing across all 6 LinearPolicy values);
//   - GuardedDeviceBuffer canaries, input/weight preservation, and exact workspace high-water mark;
//   - WeightParent + WeightView + ops::prepare_linear_weight -> ops::linear_add round-trip;
//   - public ops::linear_add_warmup + CUDA Graph capture/replay (including X=0 identity check);
//   - workspace envelope bounds and strict negative rejection tests.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "core/weight_view.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/weight_input.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

constexpr double kBf16UnitRoundoff = 1.0 / 256.0;

// Matches NInfer's standard A16 linear_add reduction criterion (one BF16 unit roundoff relative-L2,
// two BF16 steps gross relative floor). Both the FP16 funnel and residual-int8 (Mode 1) meet it.
constexpr ReductionCriterion kExl3LinearAddTolerance{
    kBf16UnitRoundoff,
    kBf16UnitRoundoff,
    kBf16GrossRelativeFloor,
};

constexpr std::array<std::int32_t, 8> kAdmittedK2{3, 4, 5, 6, 7, 8, 10, 12};
constexpr std::array<ops::LinearPolicy, 6> kAllPolicies{
    ops::LinearPolicy::A16Only,
    ops::LinearPolicy::AllowA8,
    ops::LinearPolicy::AllowA4,
    ops::LinearPolicy::AllowA8Int,
    ops::LinearPolicy::AllowA8IntDecode,
    ops::LinearPolicy::AllowPrefillCublas,
};

std::vector<std::uint16_t> make_bf16_matrix(std::int32_t rows, std::int32_t cols,
                                            std::uint32_t seed, bool biased, float scale) {
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
    for (std::int32_t c = 0; c < cols; ++c) {
        for (std::int32_t r = 0; r < rows; ++r) {
            std::uint32_t h = seed ^ (static_cast<std::uint32_t>(r) * 0x9e3779b9u) ^
                              (static_cast<std::uint32_t>(c) * 0x85ebca6bu);
            h ^= h >> 16;
            h *= 0x7feb352du;
            h ^= h >> 15;
            h *= 0x846ca68bu;
            h ^= h >> 16;
            const float v = biased ? static_cast<float>(32 + static_cast<int>(h & 0x5fu)) * scale
                                   : static_cast<float>(static_cast<int>(h & 0xffu) - 128) * scale;
            bits[static_cast<std::size_t>(c) * rows + r] = f32_to_bf16(v);
        }
    }
    return bits;
}

std::vector<double> cpu_linear_add_oracle_fp64(const quantized_weight::PackedWeight& packed,
                                               const std::vector<std::uint16_t>& x_bits,
                                               const std::vector<std::uint16_t>& res_bits,
                                               std::int32_t t) {
    const std::int32_t n = packed.weight.n;
    const std::int32_t k = packed.weight.k;
    std::vector<double> out(static_cast<std::size_t>(n) * static_cast<std::size_t>(t), 0.0);
    for (std::int32_t token = 0; token < t; ++token) {
        const std::uint16_t* x_col = x_bits.data() + static_cast<std::size_t>(token) * k;
        const std::uint16_t* r_col = res_bits.data() + static_cast<std::size_t>(token) * n;
        for (std::int32_t row = 0; row < n; ++row) {
            double acc = 0.0;
            for (std::int32_t col = 0; col < k; ++col) {
                acc += quantized_weight::logical_weight_fp64(packed, row, col) *
                       static_cast<double>(bf16_to_f32(x_col[col]));
            }
            // Complete fused formula without intermediate BF16 rounding of W @ x.
            out[static_cast<std::size_t>(token) * n + row] =
                acc + static_cast<double>(bf16_to_f32(r_col[row]));
        }
    }
    return out;
}

int verify_output(const std::string& label, const GuardedDeviceBuffer& out_buf, std::size_t words,
                  std::span<const double> reference) {
    int failures = out_buf.verify_guards(label);
    std::vector<std::uint16_t> raw(words);
    out_buf.copy_to_host(raw.data(), words * sizeof(std::uint16_t));
    std::size_t nonfinite_count = 0;
    std::vector<double> actual(words);
    for (std::size_t i = 0; i < words; ++i) {
        if ((raw[i] & 0x7f80u) == 0x7f80u) { ++nonfinite_count; }
        actual[i] = static_cast<double>(bf16_to_f32(raw[i]));
    }
    if (nonfinite_count != 0) {
        std::cerr << label << ": output contains " << nonfinite_count << " non-finite values\n";
        ++failures;
    }
    failures += verify_reduction(label, actual, reference, kExl3LinearAddTolerance);
    return failures;
}

template <typename Fn>
int expect_invalid_argument(const char* label, Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << label << ": expected std::invalid_argument, got: " << error.what()
                  << '\n';
        return 1;
    }
    std::cerr << "FAIL " << label << ": expected std::invalid_argument but call succeeded\n";
    return 1;
}

int run_bitrate_matrix() {
    int failures                     = 0;
    const std::int32_t widths[]      = {1, 2, 4, 8, 9, 16, 64, 65, 128};
    constexpr std::int32_t kMaxWidth = 128;

    std::uint32_t seed = 5100;
    for (const std::int32_t k2 : kAdmittedK2) {
        constexpr std::int32_t kN = 256;
        constexpr std::int32_t kK = 256;
        const auto host_w         = quantized_weight::make_exl3_mul1_weight(kN, kK, k2, seed++);
        const auto x_bits   = make_bf16_matrix(kK, kMaxWidth, seed++, /*biased=*/false, 1.0f / 256.0f);
        const auto res_bits = make_bf16_matrix(kN, kMaxWidth, seed++, /*biased=*/false, 1.0f / 128.0f);
        const auto ref_all  = cpu_linear_add_oracle_fp64(host_w, x_bits, res_bits, kMaxWidth);

        GuardedDeviceBuffer dev_x(x_bits.size() * sizeof(std::uint16_t));
        dev_x.copy_from_host(x_bits.data(), dev_x.bytes());
        GuardedDeviceBuffer dev_w(host_w.payload.size());
        dev_w.copy_from_host(host_w.payload.data(), host_w.payload.size());
        const Weight w = host_w.device_weight(dev_w.data());

        const std::size_t interval_cap =
            ops::linear_add_workspace_capacity_bytes(QType::EXL3_MUL1, kN, kK, 1, kMaxWidth);
        WorkspaceArena interval_ws(std::max<std::size_t>(interval_cap, 256));

        for (const std::int32_t t : widths) {
            const std::string label = "linear_add EXL3 k2=" + std::to_string(k2) + " [" +
                                      std::to_string(kN) + "," + std::to_string(kK) +
                                      "] T=" + std::to_string(t);
            const std::size_t exact_cap =
                ops::linear_add_workspace_capacity_bytes(QType::EXL3_MUL1, kN, kK, t, t);
            if (exact_cap > interval_cap) {
                std::cerr << label << ": exact workspace " << exact_cap
                          << " exceeds interval capacity " << interval_cap << '\n';
                ++failures;
            }
            WorkspaceArena exact_ws(std::max<std::size_t>(exact_cap, 256));
            const std::size_t out_words = static_cast<std::size_t>(kN) * t;
            GuardedDeviceBuffer dev_out(out_words * sizeof(std::uint16_t));
            dev_out.copy_from_host(res_bits.data(), dev_out.bytes());

            Tensor x(dev_x.data(), DType::BF16, {kK, t});
            Tensor residual_out(dev_out.data(), DType::BF16, {kN, t});
            ops::linear_add(x, w, residual_out, exact_ws, nullptr);
            cuda_synchronize();

            if (exact_ws.used() != 0 || exact_ws.peak_used() != exact_cap) {
                std::cerr << label << ": workspace high-water mismatch used=" << exact_ws.used()
                          << " peak=" << exact_ws.peak_used() << " expected=" << exact_cap << '\n';
                ++failures;
            }
            failures += verify_output(label, dev_out, out_words,
                                      std::span<const double>(ref_all.data(), out_words));

            // Also verify the policy-bearing overload with shared interval workspace.
            interval_ws.reset_peak();
            dev_out.copy_from_host(res_bits.data(), dev_out.bytes());
            ops::linear_add(x, w, residual_out, ops::LinearPolicy::AllowPrefillCublas, interval_ws,
                            nullptr);
            cuda_synchronize();
            if (interval_ws.used() != 0 || interval_ws.peak_used() > interval_cap) {
                std::cerr << label << ": interval workspace overflow\n";
                ++failures;
            }
            failures += verify_output(label + " policy", dev_out, out_words,
                                      std::span<const double>(ref_all.data(), out_words));
        }

        // Verify input activation & persistent weight were untouched.
        failures += dev_x.verify_guards("exl3 linear_add activation guards");
        failures += dev_w.verify_guards("exl3 linear_add weight guards");
        std::vector<std::uint16_t> x_after(x_bits.size());
        dev_x.copy_to_host(x_after.data(), dev_x.bytes());
        if (x_after != x_bits) {
            std::cerr << "EXL3 linear_add k2=" << k2 << ": activation input was modified\n";
            ++failures;
        }
        std::vector<std::uint8_t> w_after(host_w.payload.size());
        dev_w.copy_to_host(w_after.data(), dev_w.bytes());
        if (w_after != host_w.payload) {
            std::cerr << "EXL3 linear_add k2=" << k2 << ": persistent weight was modified\n";
            ++failures;
        }
    }

    // Rectangular shapes + biased one-sign activations + all 6 LinearPolicy values.
    struct RectCase {
        std::int32_t n;
        std::int32_t k;
        std::int32_t k2;
        bool biased;
    };
    const RectCase rect_cases[] = {
        {512, 256, 6, false},
        {256, 512, 7, true},
        {512, 512, 5, true},
    };
    for (const auto& rc : rect_cases) {
        const auto host_w   = quantized_weight::make_exl3_mul1_weight(rc.n, rc.k, rc.k2, seed++);
        const auto x_bits   = make_bf16_matrix(rc.k, 65, seed++, rc.biased, 1.0f / 256.0f);
        const auto res_bits = make_bf16_matrix(rc.n, 65, seed++, false, 1.0f / 128.0f);
        const auto ref_all  = cpu_linear_add_oracle_fp64(host_w, x_bits, res_bits, 65);

        GuardedDeviceBuffer dev_x(x_bits.size() * sizeof(std::uint16_t));
        dev_x.copy_from_host(x_bits.data(), dev_x.bytes());
        GuardedDeviceBuffer dev_w(host_w.payload.size());
        dev_w.copy_from_host(host_w.payload.data(), host_w.payload.size());
        const Weight w = host_w.device_weight(dev_w.data());

        const std::size_t cap =
            ops::linear_add_workspace_capacity_bytes(QType::EXL3_MUL1, rc.n, rc.k, 1, 65);
        WorkspaceArena ws(std::max<std::size_t>(cap, 256));

        for (const std::int32_t t : {1, 4, 65}) {
            const std::size_t out_words = static_cast<std::size_t>(rc.n) * t;
            GuardedDeviceBuffer dev_out(out_words * sizeof(std::uint16_t));
            Tensor x(dev_x.data(), DType::BF16, {rc.k, t});
            Tensor residual_out(dev_out.data(), DType::BF16, {rc.n, t});
            const auto policies =
                (t == 4) ? std::span<const ops::LinearPolicy>(kAllPolicies)
                         : std::span<const ops::LinearPolicy>(kAllPolicies.data(), 1);
            for (const auto policy : policies) {
                dev_out.copy_from_host(res_bits.data(), dev_out.bytes());
                ops::linear_add(x, w, residual_out, policy, ws, nullptr);
                cuda_synchronize();
                const std::string label =
                    "linear_add EXL3 rect k2=" + std::to_string(rc.k2) + " [" +
                    std::to_string(rc.n) + "," + std::to_string(rc.k) + "] T=" + std::to_string(t) +
                    " policy=" + std::to_string(static_cast<int>(policy));
                failures += verify_output(label, dev_out, out_words,
                                          std::span<const double>(ref_all.data(), out_words));
            }
        }
    }
    return failures;
}

int run_weight_view_roundtrip() {
    int failures              = 0;
    constexpr std::int32_t kN = 512;
    constexpr std::int32_t kK = 256;
    constexpr std::int32_t kT = 4;

    for (const std::int32_t k2 : {5, 8}) {
        const auto host_w   = quantized_weight::make_exl3_mul1_weight(kN, kK, k2, 6100u + k2);
        const auto x_bits   = make_bf16_matrix(kK, kT, 6200u + k2, false, 1.0f / 256.0f);
        const auto res_bits = make_bf16_matrix(kN, kT, 6300u + k2, false, 1.0f / 128.0f);
        const auto ref      = cpu_linear_add_oracle_fp64(host_w, x_bits, res_bits, kT);

        DeviceBuffer dev_payload(host_w.payload.size());
        dev_payload.copy_from_host(host_w.payload.data(), host_w.payload.size());

        const std::array<std::uint64_t, 2> shape{static_cast<std::uint64_t>(kN),
                                                 static_cast<std::uint64_t>(kK)};
        WeightParent parent;
        parent.geometry = weight_geometry(QType::EXL3_MUL1, QuantLayout::Exl3Trellis, shape, 1,
                                          static_cast<std::uint64_t>(k2));
        parent.data     = static_cast<const std::byte*>(dev_payload.p);

        WeightView view;
        view.shape = {shape[0], shape[1]};
        view.parts = {{&parent, 0, parent.geometry.elements}};

        const ops::SingleProjectionWeight prepared =
            ops::prepare_linear_weight(ops::WeightInput{view, ops::LinearPolicy::A16Only});

        GuardedDeviceBuffer dev_x(x_bits.size() * sizeof(std::uint16_t));
        dev_x.copy_from_host(x_bits.data(), dev_x.bytes());
        GuardedDeviceBuffer dev_out(res_bits.size() * sizeof(std::uint16_t));
        dev_out.copy_from_host(res_bits.data(), dev_out.bytes());

        const std::size_t cap = ops::linear_add_workspace_capacity_bytes(
            prepared.weight.qtype, kN, kK, prepared.policy, kT, kT);
        WorkspaceArena ws(std::max<std::size_t>(cap, 256));
        Tensor x(dev_x.data(), DType::BF16, {kK, kT});
        Tensor residual_out(dev_out.data(), DType::BF16, {kN, kT});

        ops::linear_add(x, prepared.weight, residual_out, prepared.policy, ws, nullptr);
        cuda_synchronize();

        failures += verify_output("linear_add EXL3 WeightView k2=" + std::to_string(k2), dev_out,
                                  res_bits.size(), ref);
    }
    return failures;
}

int run_graph_capture_replay() {
    int failures              = 0;
    constexpr std::int32_t kN = 512;
    constexpr std::int32_t kK = 256;

    for (const std::int32_t k2 : {7, 8}) {
        const auto host_w = quantized_weight::make_exl3_mul1_weight(kN, kK, k2, 7100u + k2);
        GuardedDeviceBuffer dev_w(host_w.payload.size());
        dev_w.copy_from_host(host_w.payload.data(), host_w.payload.size());
        const Weight w = host_w.device_weight(dev_w.data());

        for (const std::int32_t t : {1, 4}) {
            const auto x_bits   = make_bf16_matrix(kK, t, 7200u + k2 * 10u + t, false, 1.0f / 256.0f);
            const auto res_bits = make_bf16_matrix(kN, t, 7300u + k2 * 10u + t, false, 1.0f / 128.0f);
            const auto ref      = cpu_linear_add_oracle_fp64(host_w, x_bits, res_bits, t);

            GuardedDeviceBuffer dev_x(x_bits.size() * sizeof(std::uint16_t));
            dev_x.copy_from_host(x_bits.data(), dev_x.bytes());
            GuardedDeviceBuffer dev_out(res_bits.size() * sizeof(std::uint16_t));

            const std::size_t cap =
                ops::linear_add_workspace_capacity_bytes(QType::EXL3_MUL1, kN, kK, t, t);
            WorkspaceArena ws(std::max<std::size_t>(cap, 256));
            Tensor x(dev_x.data(), DType::BF16, {kK, t});
            Tensor residual_out(dev_out.data(), DType::BF16, {kN, t});

            // Public warmup locks launch plans & occupancy outside capture.
            ops::linear_add_warmup(w, t, /*log_route=*/false);

            DeviceContext graph_ctx;
            DecodeGraphDefinition def;
            DecodeGraphExecutable exec;
            cuda_synchronize();
            def.capture(graph_ctx.stream, [&] {
                ops::linear_add(x, w, residual_out, ops::LinearPolicy::AllowA4, ws,
                                graph_ctx.stream);
            });
            exec.instantiate(def);

            for (int replay = 0; replay < 3; ++replay) {
                if (replay == 1) {
                    dev_x.fill(0);
                } else {
                    dev_x.copy_from_host(x_bits.data(), dev_x.bytes());
                }
                dev_out.copy_from_host(res_bits.data(), dev_out.bytes());
                cuda_synchronize();
                exec.launch(graph_ctx.stream);
                cuda_synchronize(graph_ctx.stream);

                const std::string label = "linear_add EXL3 graph k2=" + std::to_string(k2) +
                                          " T=" + std::to_string(t) +
                                          " replay=" + std::to_string(replay);
                if (replay == 1) {
                    // For X = 0, exact mathematical result is the original BF16 residual.
                    failures += dev_out.verify_guards(label);
                    std::vector<std::uint16_t> got(res_bits.size());
                    dev_out.copy_to_host(got.data(), dev_out.bytes());
                    for (std::size_t i = 0; i < got.size(); ++i) {
                        if (bf16_to_f32(got[i]) != bf16_to_f32(res_bits[i])) {
                            std::cerr << label << ": X=0 replay did not preserve residual at " << i
                                      << '\n';
                            ++failures;
                            break;
                        }
                    }
                } else {
                    failures += verify_output(label, dev_out, res_bits.size(), ref);
                }
            }
        }
    }
    return failures;
}

int run_workspace_envelopes() {
    int failures = 0;
    const std::pair<std::int32_t, std::int32_t> shapes[] = {
        {128, 128},
        {5120, 6144},
        {5120, 17408},
    };
    const std::pair<std::int32_t, std::int32_t> intervals[] = {
        {1, 1}, {1, 2}, {1, 4}, {2, 8}, {1, 64}, {1, 128}, {64, 65},
    };

    for (const auto [n, k] : shapes) {
        for (const auto [first, last] : intervals) {
            const std::size_t cap_a16 =
                ops::linear_add_workspace_capacity_bytes(QType::EXL3_MUL1, n, k, first, last);
            const std::size_t cap_pol = ops::linear_add_workspace_capacity_bytes(
                QType::EXL3_MUL1, n, k, ops::LinearPolicy::AllowPrefillCublas, first, last);
            if (cap_a16 == 0 || cap_a16 != cap_pol || (cap_a16 % 256u) != 0) {
                std::cerr << "EXL3 linear_add workspace [" << n << "," << k << "] invalid cap\n";
                ++failures;
            }
            for (std::int32_t t = first; t <= last; ++t) {
                const std::size_t point =
                    ops::linear_add_workspace_capacity_bytes(QType::EXL3_MUL1, n, k, t, t);
                if (point > cap_a16) {
                    std::cerr << "EXL3 linear_add workspace [" << n << "," << k << "] interval ["
                              << first << "," << last << "] does not cover T=" << t << '\n';
                    ++failures;
                    break;
                }
            }
        }
    }

    failures += expect_invalid_argument("linear_add ws min_tokens<=0", [] {
        (void)ops::linear_add_workspace_capacity_bytes(QType::EXL3_MUL1, 256, 256, 0, 4);
    });
    failures += expect_invalid_argument("linear_add ws max<min", [] {
        (void)ops::linear_add_workspace_capacity_bytes(QType::EXL3_MUL1, 256, 256, 8, 4);
    });
    failures += expect_invalid_argument("linear_add ws N%128!=0", [] {
        (void)ops::linear_add_workspace_capacity_bytes(QType::EXL3_MUL1, 144, 256, 1, 4);
    });
    failures += expect_invalid_argument("linear_add ws K%128!=0", [] {
        (void)ops::linear_add_workspace_capacity_bytes(QType::EXL3_MUL1, 256, 144, 1, 4);
    });
    return failures;
}

int run_contract_rejections() {
    int failures              = 0;
    constexpr std::int32_t kN = 256;
    constexpr std::int32_t kK = 256;
    constexpr std::int32_t kT = 2;

    const auto host_w = quantized_weight::make_exl3_mul1_weight(kN, kK, 8, 9200);
    DeviceBuffer dev_w(host_w.payload.size());
    dev_w.copy_from_host(host_w.payload.data(), host_w.payload.size());
    const Weight w = host_w.device_weight(dev_w.p);

    DeviceBuffer dev_x(static_cast<std::size_t>(2 * kK) * kT * sizeof(std::uint16_t) + 64);
    DeviceBuffer dev_out(static_cast<std::size_t>(2 * kN) * kT * sizeof(std::uint16_t) + 64);
    const std::size_t cap =
        ops::linear_add_workspace_capacity_bytes(QType::EXL3_MUL1, kN, kK, kT, kT);
    WorkspaceArena ws(std::max<std::size_t>(cap, 256));

    Tensor x(dev_x.p, DType::BF16, {kK, kT});
    Tensor out(dev_out.p, DType::BF16, {kN, kT});

    // 1. Non-contiguous / non-zero extra stride rejection.
    {
        Tensor big_x(dev_x.p, DType::BF16, {2 * kK, kT});
        Tensor sliced_x = big_x.slice(0, 0, kK);
        failures += expect_invalid_argument("linear_add sliced x",
                                            [&] { ops::linear_add(sliced_x, w, out, ws, nullptr); });

        Tensor big_out(dev_out.p, DType::BF16, {2 * kN, kT});
        Tensor sliced_out = big_out.slice(0, 0, kN);
        failures += expect_invalid_argument("linear_add sliced out", [&] {
            ops::linear_add(x, w, sliced_out, ws, nullptr);
        });

        Tensor strided_out = out;
        strided_out.nb[1] += 16;
        failures += expect_invalid_argument("linear_add strided out", [&] {
            ops::linear_add(x, w, strided_out, ws, nullptr);
        });
    }

    // 2. 16-byte alignment rejection.
    {
        Tensor unaligned_x(static_cast<std::uint8_t*>(dev_x.p) + 2, DType::BF16, {kK, kT});
        failures += expect_invalid_argument("linear_add unaligned x", [&] {
            ops::linear_add(unaligned_x, w, out, ws, nullptr);
        });

        Tensor unaligned_out(static_cast<std::uint8_t*>(dev_out.p) + 2, DType::BF16, {kN, kT});
        failures += expect_invalid_argument("linear_add unaligned out", [&] {
            ops::linear_add(x, w, unaligned_out, ws, nullptr);
        });

        Weight bad_qdata = w;
        bad_qdata.qdata  = static_cast<const std::uint8_t*>(w.qdata) + 2;
        failures += expect_invalid_argument("linear_add unaligned qdata", [&] {
            ops::linear_add(x, bad_qdata, out, ws, nullptr);
        });
    }

    // 3. Aliasing rejection.
    {
        Tensor alias_out(dev_x.p, DType::BF16, {kN, kT});
        failures += expect_invalid_argument("linear_add x aliases out", [&] {
            ops::linear_add(x, w, alias_out, ws, nullptr);
        });

        Tensor weight_alias(dev_w.p, DType::BF16, {kN, kT});
        failures += expect_invalid_argument("linear_add out overlaps weight", [&] {
            ops::linear_add(x, w, weight_alias, ws, nullptr);
        });

        DeviceBuffer shared_buf(std::max<std::size_t>(cap, out.bytes()) + 256);
        Tensor shared_out(shared_buf.p, DType::BF16, {kN, kT});
        WorkspaceArena shared_ws(DeviceSpan{shared_buf.p, std::max<std::size_t>(cap, 256)});
        failures += expect_invalid_argument("linear_add workspace overlaps out", [&] {
            ops::linear_add(x, w, shared_out, shared_ws, nullptr);
        });
    }

    // 4. Invalid weight metadata, undersized workspace, and warmup checks.
    {
        Weight bad_k2     = w;
        bad_k2.group      = 9;
        bad_k2.group_size = 9;
        failures += expect_invalid_argument("linear_add invalid k2",
                                            [&] { ops::linear_add(x, bad_k2, out, ws, nullptr); });

        Weight bad_layout = w;
        bad_layout.layout = QuantLayout::Contiguous;
        failures += expect_invalid_argument("linear_add wrong layout", [&] {
            ops::linear_add(x, bad_layout, out, ws, nullptr);
        });

        if (cap >= 512) {
            WorkspaceArena tiny_ws(cap - 256);
            bool threw = false;
            try {
                ops::linear_add(x, w, out, tiny_ws, nullptr);
            } catch (const std::exception&) {
                threw = true;
            }
            if (!threw || tiny_ws.used() != 0) {
                std::cerr << "FAIL linear_add undersized workspace\n";
                ++failures;
            }
        }

        failures += expect_invalid_argument("linear_add_warmup tokens<=0",
                                            [&] { ops::linear_add_warmup(w, 0); });
        failures += expect_invalid_argument("linear_add_warmup invalid k2",
                                            [&] { ops::linear_add_warmup(bad_k2, 1); });
        Weight bf16_w;
        bf16_w.qtype = QType::BF16;
        ops::linear_add_warmup(bf16_w, 1);
    }

    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        int failures = 0;
        failures += run_bitrate_matrix();
        failures += run_weight_view_roundtrip();
        failures += run_graph_capture_replay();
        failures += run_workspace_envelopes();
        failures += run_contract_rejections();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " EXL3 LinearAdd\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "EXL3 LinearAdd: " << error.what() << '\n';
        return 1;
    }
}
