// EXL3_MUL1 (Exl3Trellis) qualification suite for ninfer::ops::linear.
//
// Exercises the public contract in include/ninfer/ops/linear.h against an independent CPU FP64
// mul1 trellis + 128-dim Hadamard oracle across:
//   - all 8 admitted half-bit rates k2 in {3, 4, 5, 6, 7, 8, 10, 12} (integer & half-integer);
//   - token extents spanning every dispatch boundary T in {1, 2, 4, 8, 9, 16, 64, 65, 128};
//   - square & rectangular geometries, centered & biased one-sign activations, all LinearPolicy
//     values, GuardedDeviceBuffer canaries, input/weight preservation, and exact workspace bounds;
//   - WeightParent + WeightView + ops::prepare_linear_weight -> ops::linear round-trip;
//   - public ops::linear_warmup + DecodeGraph capture/replay with live input negation;
//   - strict rejection of workspace-less overload, non-contiguous/non-zero stride views,
//     misalignment, buffer aliasing, invalid k2/layout/dims, and undersized workspace.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "core/weight_view.h"
#include "ninfer/ops/linear.h"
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
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

constexpr double kBf16UnitRoundoff = 1.0 / 256.0;

// Matches NInfer's standard A16 linear reduction criterion (one BF16 unit roundoff relative-L2,
// two BF16 steps gross relative floor). Both the FP16 funnel and residual-int8 (Mode 1) meet it.
constexpr ReductionCriterion kExl3LinearTolerance{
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

std::vector<std::uint16_t> make_activation_bits(std::int32_t k, std::int32_t t, std::uint32_t seed,
                                                bool biased) {
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(k) * static_cast<std::size_t>(t));
    for (std::int32_t token = 0; token < t; ++token) {
        for (std::int32_t col = 0; col < k; ++col) {
            std::uint32_t h = seed ^ (static_cast<std::uint32_t>(col) * 0x9e3779b9u) ^
                              (static_cast<std::uint32_t>(token) * 0x85ebca6bu);
            h ^= h >> 16;
            h *= 0x7feb352du;
            h ^= h >> 15;
            h *= 0x846ca68bu;
            h ^= h >> 16;
            const float v = biased ? static_cast<float>(32 + static_cast<int>(h & 0x5fu)) / 256.0f
                                   : static_cast<float>(static_cast<int>(h & 0xffu) - 128) / 256.0f;
            bits[static_cast<std::size_t>(token) * k + col] = f32_to_bf16(v);
        }
    }
    return bits;
}

std::vector<double> cpu_linear_oracle_fp64(const quantized_weight::PackedWeight& packed,
                                           const std::vector<std::uint16_t>& x_bits,
                                           std::int32_t t) {
    const std::int32_t n = packed.weight.n;
    const std::int32_t k = packed.weight.k;
    std::vector<double> out(static_cast<std::size_t>(n) * static_cast<std::size_t>(t), 0.0);
    for (std::int32_t token = 0; token < t; ++token) {
        const std::uint16_t* x_col = x_bits.data() + static_cast<std::size_t>(token) * k;
        for (std::int32_t row = 0; row < n; ++row) {
            double acc = 0.0;
            for (std::int32_t col = 0; col < k; ++col) {
                acc += quantized_weight::logical_weight_fp64(packed, row, col) *
                       static_cast<double>(bf16_to_f32(x_col[col]));
            }
            out[static_cast<std::size_t>(token) * n + row] = acc;
        }
    }
    return out;
}

int verify_no_poison_and_compare(const std::string& label, const GuardedDeviceBuffer& out_buf,
                                 std::size_t words, std::span<const double> reference) {
    int failures = out_buf.verify_guards(label);
    std::vector<std::uint16_t> raw(words);
    out_buf.copy_to_host(raw.data(), words * sizeof(std::uint16_t));
    std::size_t poison_count    = 0;
    std::size_t nonfinite_count = 0;
    std::vector<double> actual(words);
    for (std::size_t i = 0; i < words; ++i) {
        if (raw[i] == 0xffffu) { ++poison_count; }
        if ((raw[i] & 0x7f80u) == 0x7f80u) { ++nonfinite_count; }
        actual[i] = static_cast<double>(bf16_to_f32(raw[i]));
    }
    if (poison_count != 0) {
        std::cerr << label << ": output retains " << poison_count << " poison values\n";
        ++failures;
    }
    if (nonfinite_count != 0) {
        std::cerr << label << ": output contains " << nonfinite_count << " non-finite values\n";
        ++failures;
    }
    failures += verify_reduction(label, actual, reference, kExl3LinearTolerance);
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

    // 1. All 8 admitted bitrates (integer & half-integer) across every route boundary.
    std::uint32_t seed = 4100;
    for (const std::int32_t k2 : kAdmittedK2) {
        constexpr std::int32_t kN = 256;
        constexpr std::int32_t kK = 256;
        const auto host_w         = quantized_weight::make_exl3_mul1_weight(kN, kK, k2, seed++);
        const auto x_bits         = make_activation_bits(kK, kMaxWidth, seed++, /*biased=*/false);
        const auto ref_all        = cpu_linear_oracle_fp64(host_w, x_bits, kMaxWidth);

        GuardedDeviceBuffer dev_x(x_bits.size() * sizeof(std::uint16_t));
        dev_x.copy_from_host(x_bits.data(), dev_x.bytes());
        GuardedDeviceBuffer dev_w(host_w.payload.size());
        dev_w.copy_from_host(host_w.payload.data(), host_w.payload.size());
        const Weight w = host_w.device_weight(dev_w.data());

        const std::size_t interval_cap = ops::linear_workspace_capacity_bytes(
            QType::EXL3_MUL1, kN, kK, ops::LinearPolicy::A16Only, 1, kMaxWidth);
        WorkspaceArena interval_ws(std::max<std::size_t>(interval_cap, 256));

        for (const std::int32_t t : widths) {
            const std::string label = "linear EXL3 k2=" + std::to_string(k2) + " [" +
                                      std::to_string(kN) + "," + std::to_string(kK) +
                                      "] T=" + std::to_string(t);
            const std::size_t exact_cap = ops::linear_workspace_capacity_bytes(
                QType::EXL3_MUL1, kN, kK, ops::LinearPolicy::A16Only, t, t);
            if (exact_cap > interval_cap) {
                std::cerr << label << ": exact workspace " << exact_cap
                          << " exceeds interval capacity " << interval_cap << '\n';
                ++failures;
            }
            WorkspaceArena exact_ws(std::max<std::size_t>(exact_cap, 256));
            GuardedDeviceBuffer dev_out(static_cast<std::size_t>(kN) * t * sizeof(std::uint16_t));
            dev_out.fill(0xff);

            Tensor x(dev_x.data(), DType::BF16, {kK, t});
            Tensor out(dev_out.data(), DType::BF16, {kN, t});
            ops::linear(x, w, out, ops::LinearPolicy::A16Only, exact_ws, nullptr);
            cuda_synchronize();

            if (exact_ws.used() != 0 || exact_ws.peak_used() != exact_cap) {
                std::cerr << label << ": workspace high-water mismatch used=" << exact_ws.used()
                          << " peak=" << exact_ws.peak_used() << " expected=" << exact_cap << '\n';
                ++failures;
            }
            failures += verify_no_poison_and_compare(
                label, dev_out, static_cast<std::size_t>(kN) * t,
                std::span<const double>(ref_all.data(), static_cast<std::size_t>(kN) * t));

            // Also verify the shared interval workspace covers every T cleanly.
            interval_ws.reset_peak();
            dev_out.fill(0xff);
            ops::linear(x, w, out, ops::LinearPolicy::AllowA4, interval_ws, nullptr);
            cuda_synchronize();
            if (interval_ws.used() != 0 || interval_ws.peak_used() > interval_cap) {
                std::cerr << label << ": interval workspace overflow\n";
                ++failures;
            }
        }

        // Verify input activation & persistent weight were never modified.
        failures += dev_x.verify_guards("exl3 linear activation guards");
        failures += dev_w.verify_guards("exl3 linear weight guards");
        std::vector<std::uint16_t> x_after(x_bits.size());
        dev_x.copy_to_host(x_after.data(), dev_x.bytes());
        if (x_after != x_bits) {
            std::cerr << "EXL3 linear k2=" << k2 << ": activation input was modified\n";
            ++failures;
        }
        std::vector<std::uint8_t> w_after(host_w.payload.size());
        dev_w.copy_to_host(w_after.data(), dev_w.bytes());
        if (w_after != host_w.payload) {
            std::cerr << "EXL3 linear k2=" << k2 << ": persistent weight was modified\n";
            ++failures;
        }
    }

    // 2. Rectangular geometries + biased one-sign activations + all 6 LinearPolicy values.
    struct RectCase {
        std::int32_t n;
        std::int32_t k;
        std::int32_t k2;
        bool biased;
    };
    const RectCase rect_cases[] = {
        {512, 256, 6, false},
        {256, 512, 7, true},
        {1024, 512, 8, false},
        {512, 512, 5, true},
    };
    const std::int32_t rect_widths[] = {1, 4, 16, 65};
    for (const auto& rc : rect_cases) {
        const auto host_w  = quantized_weight::make_exl3_mul1_weight(rc.n, rc.k, rc.k2, seed++);
        const auto x_bits  = make_activation_bits(rc.k, 65, seed++, rc.biased);
        const auto ref_all = cpu_linear_oracle_fp64(host_w, x_bits, 65);

        GuardedDeviceBuffer dev_x(x_bits.size() * sizeof(std::uint16_t));
        dev_x.copy_from_host(x_bits.data(), dev_x.bytes());
        GuardedDeviceBuffer dev_w(host_w.payload.size());
        dev_w.copy_from_host(host_w.payload.data(), host_w.payload.size());
        const Weight w = host_w.device_weight(dev_w.data());

        const std::size_t cap = ops::linear_workspace_capacity_bytes(
            QType::EXL3_MUL1, rc.n, rc.k, ops::LinearPolicy::A16Only, 1, 65);
        WorkspaceArena ws(std::max<std::size_t>(cap, 256));

        for (const std::int32_t t : rect_widths) {
            GuardedDeviceBuffer dev_out(static_cast<std::size_t>(rc.n) * t * sizeof(std::uint16_t));
            Tensor x(dev_x.data(), DType::BF16, {rc.k, t});
            Tensor out(dev_out.data(), DType::BF16, {rc.n, t});
            const auto policies =
                (t == 4) ? std::span<const ops::LinearPolicy>(kAllPolicies)
                         : std::span<const ops::LinearPolicy>(kAllPolicies.data(), 1);
            for (const auto policy : policies) {
                dev_out.fill(0xff);
                ops::linear(x, w, out, policy, ws, nullptr);
                cuda_synchronize();
                const std::string label =
                    "linear EXL3 rect k2=" + std::to_string(rc.k2) + " [" + std::to_string(rc.n) +
                    "," + std::to_string(rc.k) + "] T=" + std::to_string(t) +
                    " policy=" + std::to_string(static_cast<int>(policy));
                failures += verify_no_poison_and_compare(
                    label, dev_out, static_cast<std::size_t>(rc.n) * t,
                    std::span<const double>(ref_all.data(), static_cast<std::size_t>(rc.n) * t));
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

    for (const std::int32_t k2 : {7, 8}) {
        const auto host_w = quantized_weight::make_exl3_mul1_weight(kN, kK, k2, 7700u + k2);
        const auto x_bits = make_activation_bits(kK, kT, 7800u + k2, false);
        const auto ref    = cpu_linear_oracle_fp64(host_w, x_bits, kT);

        DeviceBuffer dev_payload(host_w.payload.size());
        dev_payload.copy_from_host(host_w.payload.data(), host_w.payload.size());

        const std::array<std::uint64_t, 2> shape{static_cast<std::uint64_t>(kN),
                                                 static_cast<std::uint64_t>(kK)};
        WeightParent parent;
        parent.geometry = weight_geometry(QType::EXL3_MUL1, QuantLayout::Exl3Trellis, shape, 1,
                                          static_cast<std::uint64_t>(k2));
        if (parent.geometry.bytes != host_w.payload.size()) {
            std::cerr << "WeightParent EXL3 geometry byte mismatch\n";
            return 1;
        }
        parent.data = static_cast<const std::byte*>(dev_payload.p);

        WeightView view;
        view.shape = {shape[0], shape[1]};
        view.parts = {{&parent, 0, parent.geometry.elements}};

        const ops::SingleProjectionWeight prepared =
            ops::prepare_linear_weight(ops::WeightInput{view, ops::LinearPolicy::A16Only});

        GuardedDeviceBuffer dev_x(x_bits.size() * sizeof(std::uint16_t));
        dev_x.copy_from_host(x_bits.data(), dev_x.bytes());
        GuardedDeviceBuffer dev_out(static_cast<std::size_t>(kN) * kT * sizeof(std::uint16_t));
        dev_out.fill(0xff);

        const std::size_t cap = ops::linear_workspace_capacity_bytes(
            prepared.weight.qtype, kN, kK, prepared.policy, kT, kT);
        WorkspaceArena ws(std::max<std::size_t>(cap, 256));
        Tensor x(dev_x.data(), DType::BF16, {kK, kT});
        Tensor out(dev_out.data(), DType::BF16, {kN, kT});

        ops::linear(x, prepared.weight, out, prepared.policy, ws, nullptr);
        cuda_synchronize();

        failures += verify_no_poison_and_compare("linear EXL3 WeightView k2=" + std::to_string(k2),
                                                 dev_out, static_cast<std::size_t>(kN) * kT, ref);
    }
    return failures;
}

int run_graph_capture_replay() {
    int failures              = 0;
    constexpr std::int32_t kN = 512;
    constexpr std::int32_t kK = 256;

    for (const std::int32_t k2 : {7, 8}) {
        const auto host_w = quantized_weight::make_exl3_mul1_weight(kN, kK, k2, 8100u + k2);
        GuardedDeviceBuffer dev_w(host_w.payload.size());
        dev_w.copy_from_host(host_w.payload.data(), host_w.payload.size());
        const Weight w = host_w.device_weight(dev_w.data());

        for (const std::int32_t t : {1, 4}) {
            const auto x_bits = make_activation_bits(kK, t, 8200u + k2 * 10u + t, false);
            const auto ref    = cpu_linear_oracle_fp64(host_w, x_bits, t);
            std::vector<double> neg_ref(ref.size());
            for (std::size_t i = 0; i < ref.size(); ++i) { neg_ref[i] = -ref[i]; }

            GuardedDeviceBuffer dev_x(x_bits.size() * sizeof(std::uint16_t));
            dev_x.copy_from_host(x_bits.data(), dev_x.bytes());
            GuardedDeviceBuffer dev_out(static_cast<std::size_t>(kN) * t * sizeof(std::uint16_t));

            const std::size_t cap = ops::linear_workspace_capacity_bytes(
                QType::EXL3_MUL1, kN, kK, ops::LinearPolicy::A16Only, t, t);
            WorkspaceArena ws(std::max<std::size_t>(cap, 256));
            Tensor x(dev_x.data(), DType::BF16, {kK, t});
            Tensor out(dev_out.data(), DType::BF16, {kN, t});

            // Public warmup locks launch plans & occupancy outside capture.
            ops::linear_warmup(w, t, /*log_route=*/false);

            DeviceContext graph_ctx;
            DecodeGraphDefinition def;
            DecodeGraphExecutable exec;
            cuda_synchronize();
            def.capture(graph_ctx.stream, [&] {
                ops::linear(x, w, out, ops::LinearPolicy::A16Only, ws, graph_ctx.stream);
            });
            exec.instantiate(def);

            for (int replay = 0; replay < 2; ++replay) {
                if (replay == 1) {
                    auto neg_x = x_bits;
                    for (auto& bits : neg_x) { bits ^= 0x8000u; }
                    dev_x.copy_from_host(neg_x.data(), dev_x.bytes());
                } else {
                    dev_x.copy_from_host(x_bits.data(), dev_x.bytes());
                }
                dev_out.fill(0xff);
                cuda_synchronize();
                exec.launch(graph_ctx.stream);
                cuda_synchronize(graph_ctx.stream);

                const std::string label = "linear EXL3 graph k2=" + std::to_string(k2) +
                                          " T=" + std::to_string(t) +
                                          " replay=" + std::to_string(replay);
                failures += verify_no_poison_and_compare(
                    label, dev_out, static_cast<std::size_t>(kN) * t, replay == 1 ? neg_ref : ref);
            }
        }
    }
    return failures;
}

int run_workspace_envelopes() {
    int failures = 0;
    const std::pair<std::int32_t, std::int32_t> shapes[] = {
        {128, 128},
        {256, 256},
        {5120, 17408},
        {17408, 5120},
        {248320, 5120},
    };
    const std::pair<std::int32_t, std::int32_t> intervals[] = {
        {1, 1}, {1, 2}, {1, 4}, {2, 8}, {1, 64}, {1, 128}, {64, 65}, {65, 256},
    };

    for (const auto [n, k] : shapes) {
        for (const auto policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8,
                                  ops::LinearPolicy::AllowA4, ops::LinearPolicy::AllowA8Int}) {
            for (const auto [first, last] : intervals) {
                const std::size_t cap = ops::linear_workspace_capacity_bytes(
                    QType::EXL3_MUL1, n, k, policy, first, last);
                if (cap == 0 || (cap % 256u) != 0) {
                    std::cerr << "EXL3 linear workspace [" << n << "," << k << "] [" << first << ","
                              << last << "] invalid cap=" << cap << '\n';
                    ++failures;
                }
                for (std::int32_t t = first; t <= last; ++t) {
                    const std::size_t point = ops::linear_workspace_capacity_bytes(
                        QType::EXL3_MUL1, n, k, policy, t, t);
                    if (point > cap) {
                        std::cerr << "EXL3 linear workspace [" << n << "," << k << "] interval ["
                                  << first << "," << last << "] cap=" << cap
                                  << " does not cover T=" << t << " point=" << point << '\n';
                        ++failures;
                        break;
                    }
                }
            }
        }
    }

    // lm_head prefill chunked reconstruct workspace must stay bounded by 64 MiB.
    const std::size_t lm_head_ws = ops::linear_workspace_capacity_bytes(
        QType::EXL3_MUL1, 248320, 5120, ops::LinearPolicy::A16Only, 1, 128);
    constexpr std::size_t k64MiB = std::size_t{64} << 20;
    if (lm_head_ws == 0 || lm_head_ws > k64MiB) {
        std::cerr << "EXL3 lm_head workspace out of bounds: " << lm_head_ws << '\n';
        ++failures;
    }

    // Invalid workspace queries must throw std::invalid_argument.
    failures += expect_invalid_argument("ws min_tokens<=0", [] {
        (void)ops::linear_workspace_capacity_bytes(QType::EXL3_MUL1, 256, 256,
                                                   ops::LinearPolicy::A16Only, 0, 4);
    });
    failures += expect_invalid_argument("ws max<min", [] {
        (void)ops::linear_workspace_capacity_bytes(QType::EXL3_MUL1, 256, 256,
                                                   ops::LinearPolicy::A16Only, 8, 4);
    });
    failures += expect_invalid_argument("ws N%128!=0", [] {
        (void)ops::linear_workspace_capacity_bytes(QType::EXL3_MUL1, 144, 256,
                                                   ops::LinearPolicy::A16Only, 1, 4);
    });
    failures += expect_invalid_argument("ws K%128!=0", [] {
        (void)ops::linear_workspace_capacity_bytes(QType::EXL3_MUL1, 256, 144,
                                                   ops::LinearPolicy::A16Only, 1, 4);
    });
    failures += expect_invalid_argument("ws invalid policy", [] {
        (void)ops::linear_workspace_capacity_bytes(QType::EXL3_MUL1, 256, 256,
                                                   static_cast<ops::LinearPolicy>(99), 1, 4);
    });

    return failures;
}

int run_contract_rejections() {
    int failures              = 0;
    constexpr std::int32_t kN = 256;
    constexpr std::int32_t kK = 256;
    constexpr std::int32_t kT = 2;

    const auto host_w = quantized_weight::make_exl3_mul1_weight(kN, kK, 8, 9100);
    DeviceBuffer dev_w(host_w.payload.size());
    dev_w.copy_from_host(host_w.payload.data(), host_w.payload.size());
    const Weight w = host_w.device_weight(dev_w.p);

    DeviceBuffer dev_x(static_cast<std::size_t>(2 * kK) * kT * sizeof(std::uint16_t) + 64);
    DeviceBuffer dev_out(static_cast<std::size_t>(2 * kN) * kT * sizeof(std::uint16_t) + 64);
    const std::size_t cap = ops::linear_workspace_capacity_bytes(
        QType::EXL3_MUL1, kN, kK, ops::LinearPolicy::A16Only, kT, kT);
    WorkspaceArena ws(std::max<std::size_t>(cap, 256));

    Tensor x(dev_x.p, DType::BF16, {kK, kT});
    Tensor out(dev_out.p, DType::BF16, {kN, kT});

    // 1. Workspace-less overload must reject EXL3_MUL1.
    failures += expect_invalid_argument("workspace-less overload",
                                        [&] { ops::linear(x, w, out, nullptr); });

    // 2. Non-contiguous / non-zero extra stride rejection on x and out.
    {
        Tensor big_x(dev_x.p, DType::BF16, {2 * kK, kT});
        Tensor sliced_x = big_x.slice(0, 0, kK); // nb[1] = 2*K*2 != K*2
        failures += expect_invalid_argument("sliced non-contiguous x", [&] {
            ops::linear(sliced_x, w, out, ops::LinearPolicy::A16Only, ws, nullptr);
        });

        Tensor strided_x = x;
        strided_x.nb[0]  = 4; // non-tight inner stride
        failures += expect_invalid_argument("non-tight nb[0] x", [&] {
            ops::linear(strided_x, w, out, ops::LinearPolicy::A16Only, ws, nullptr);
        });

        Tensor strided_x1 = x;
        strided_x1.nb[1] += 16; // extra column stride
        failures += expect_invalid_argument("non-tight nb[1] x", [&] {
            ops::linear(strided_x1, w, out, ops::LinearPolicy::A16Only, ws, nullptr);
        });

        Tensor big_out(dev_out.p, DType::BF16, {2 * kN, kT});
        Tensor sliced_out = big_out.slice(0, 0, kN);
        failures += expect_invalid_argument("sliced non-contiguous out", [&] {
            ops::linear(x, w, sliced_out, ops::LinearPolicy::A16Only, ws, nullptr);
        });

        Tensor permuted_x = x.permute({1, 0, 2, 3});
        failures += expect_invalid_argument("permuted x", [&] {
            ops::linear(permuted_x, w, out, ops::LinearPolicy::A16Only, ws, nullptr);
        });
    }

    // 3. 16-byte alignment checks on x, out, and all 3 weight planes.
    {
        Tensor unaligned_x(static_cast<std::uint8_t*>(dev_x.p) + 2, DType::BF16, {kK, kT});
        failures += expect_invalid_argument("unaligned x", [&] {
            ops::linear(unaligned_x, w, out, ops::LinearPolicy::A16Only, ws, nullptr);
        });

        Tensor unaligned_out(static_cast<std::uint8_t*>(dev_out.p) + 2, DType::BF16, {kN, kT});
        failures += expect_invalid_argument("unaligned out", [&] {
            ops::linear(x, w, unaligned_out, ops::LinearPolicy::A16Only, ws, nullptr);
        });

        Weight bad_qdata = w;
        bad_qdata.qdata  = static_cast<const std::uint8_t*>(w.qdata) + 2;
        failures += expect_invalid_argument("unaligned qdata", [&] {
            ops::linear(x, bad_qdata, out, ops::LinearPolicy::A16Only, ws, nullptr);
        });

        Weight bad_suh = w;
        bad_suh.qhigh  = static_cast<const std::uint8_t*>(w.qhigh) + 2;
        failures += expect_invalid_argument("unaligned suh", [&] {
            ops::linear(x, bad_suh, out, ops::LinearPolicy::A16Only, ws, nullptr);
        });

        Weight bad_svh = w;
        bad_svh.scales = static_cast<const std::uint8_t*>(w.scales) + 2;
        failures += expect_invalid_argument("unaligned svh", [&] {
            ops::linear(x, bad_svh, out, ops::LinearPolicy::A16Only, ws, nullptr);
        });
    }

    // 4. Aliasing checks (x == out, out overlaps weight planes, workspace overlaps out).
    {
        Tensor alias_out(dev_x.p, DType::BF16, {kN, kT});
        failures += expect_invalid_argument("x aliases out", [&] {
            ops::linear(x, w, alias_out, ops::LinearPolicy::A16Only, ws, nullptr);
        });

        Tensor weight_alias_out(dev_w.p, DType::BF16, {kN, kT});
        failures += expect_invalid_argument("out overlaps weight", [&] {
            ops::linear(x, w, weight_alias_out, ops::LinearPolicy::A16Only, ws, nullptr);
        });

        DeviceBuffer shared_buf(std::max<std::size_t>(cap, out.bytes()) + 256);
        Tensor shared_out(shared_buf.p, DType::BF16, {kN, kT});
        WorkspaceArena shared_ws(DeviceSpan{shared_buf.p, std::max<std::size_t>(cap, 256)});
        failures += expect_invalid_argument("workspace overlaps out", [&] {
            ops::linear(x, w, shared_out, ops::LinearPolicy::A16Only, shared_ws, nullptr);
        });
    }

    // 5. Invalid EXL3 weight metadata & undersized workspace.
    {
        for (const std::int32_t bad_k2 : {0, 1, 2, 9, 11, 14}) {
            Weight bad_w     = w;
            bad_w.group      = bad_k2;
            bad_w.group_size = static_cast<std::uint32_t>(std::max(0, bad_k2));
            failures += expect_invalid_argument("invalid k2", [&] {
                ops::linear(x, bad_w, out, ops::LinearPolicy::A16Only, ws, nullptr);
            });
        }

        Weight bad_group_size     = w;
        bad_group_size.group_size = 6;
        failures += expect_invalid_argument("group_size != group", [&] {
            ops::linear(x, bad_group_size, out, ops::LinearPolicy::A16Only, ws, nullptr);
        });

        Weight bad_layout = w;
        bad_layout.layout = QuantLayout::RowSplit;
        failures += expect_invalid_argument("wrong layout", [&] {
            ops::linear(x, bad_layout, out, ops::LinearPolicy::A16Only, ws, nullptr);
        });

        Weight bad_scale_dtype      = w;
        bad_scale_dtype.scale_dtype = DType::BF16;
        failures += expect_invalid_argument("wrong scale_dtype", [&] {
            ops::linear(x, bad_scale_dtype, out, ops::LinearPolicy::A16Only, ws, nullptr);
        });

        Weight null_suh = w;
        null_suh.qhigh  = nullptr;
        failures += expect_invalid_argument("null suh", [&] {
            ops::linear(x, null_suh, out, ops::LinearPolicy::A16Only, ws, nullptr);
        });

        Weight null_svh = w;
        null_svh.scales = nullptr;
        failures += expect_invalid_argument("null svh", [&] {
            ops::linear(x, null_svh, out, ops::LinearPolicy::A16Only, ws, nullptr);
        });

        Weight k_not_128            = w;
        k_not_128.k                 = 144;
        k_not_128.shape[1]          = 144;
        k_not_128.padded_shape[1]   = 144;
        Tensor x_144(dev_x.p, DType::BF16, {144, kT});
        failures += expect_invalid_argument("K%128!=0 rejected", [&] {
            ops::linear(x_144, k_not_128, out, ops::LinearPolicy::A16Only, ws, nullptr);
        });

        std::int32_t dummy_col = 0;
        Weight gathered        = w;
        gathered.input_columns = &dummy_col;
        failures += expect_invalid_argument("input_columns rejected", [&] {
            ops::linear(x, gathered, out, ops::LinearPolicy::A16Only, ws, nullptr);
        });

        if (cap >= 512) {
            WorkspaceArena tiny_ws(cap - 256);
            bool threw = false;
            try {
                ops::linear(x, w, out, ops::LinearPolicy::A16Only, tiny_ws, nullptr);
            } catch (const std::exception&) {
                threw = true;
            }
            if (!threw || tiny_ws.used() != 0) {
                std::cerr << "FAIL undersized workspace: threw=" << threw
                          << " used=" << tiny_ws.used() << '\n';
                ++failures;
            }
        }
    }

    // 6. Public linear_warmup validation.
    failures += expect_invalid_argument("linear_warmup tokens<=0",
                                        [&] { ops::linear_warmup(w, 0); });
    {
        Weight bad_w = w;
        bad_w.group  = 9;
        bad_w.group_size = 9;
        failures += expect_invalid_argument("linear_warmup invalid k2",
                                            [&] { ops::linear_warmup(bad_w, 1); });
        // Non-EXL3 weights must be a clean no-op.
        Weight bf16_w;
        bf16_w.qtype = QType::BF16;
        ops::linear_warmup(bf16_w, 1);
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
        std::cout << (failures == 0 ? "OK" : "FAIL") << " EXL3 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "EXL3 Linear: " << error.what() << '\n';
        return 1;
    }
}
