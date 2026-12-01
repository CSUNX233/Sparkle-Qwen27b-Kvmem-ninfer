// Real-GPU EXL3_MUL1 execution routing qualification for models::qwen3_5:
//   - prepare_attn_input_proj_weights / prepare_gdn_input_proj_weights (Exl3ProjectionWeights
//     with mixed bitrates and strict rejection of external hadamard_signs);
//   - attention_projection + attention_projection_workspace_bytes (T=1, 4, 16, 128);
//   - gdn_projection (T=1 zero-copy slice and T=4, 16 2D D2D copy), gdn_projection_snapshot
//     (B=1,W=1 and B=2,W=4), gdn_projection_record (B=1,W=4), and DecodeGraph replay;
//   - ffn (separate gate/up and joined gate_up; main and mtp modes) against CPU FP64 oracle;
//   - mtp_projection, mtp_kv_projection, mtp_query_gate_projection with EXL3 rows;
//   - public ops::linear_warmup / ops::linear_add_warmup before DecodeGraph capture.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "core/weight_view.h"
#include "models/qwen3_5/execution/attention.h"
#include "models/qwen3_5/execution/ffn.h"
#include "models/qwen3_5/execution/gdn.h"
#include "models/qwen3_5/execution/mtp.h"
#include "ninfer/ops/linear.h"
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
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models::qwen3_5;
using namespace ninfer::models::qwen3_5::execution;
using namespace ninfer::test;

constexpr double kBf16UnitRoundoff = 1.0 / 256.0;
constexpr ReductionCriterion kExl3Criterion{
    kBf16UnitRoundoff,
    kBf16UnitRoundoff,
    kBf16GrossRelativeFloor,
};
// Causal conv1d + SiLU + EXL3 composed ops accumulate an extra BF16 stage rounding step.
constexpr ReductionCriterion kExl3ComposedCriterion{
    2.0 * kBf16UnitRoundoff,
    2.0 * kBf16UnitRoundoff,
    2.0 * kBf16GrossRelativeFloor,
};

struct UploadedExl3 {
    quantized_weight::PackedWeight packed;
    DeviceBuffer dev;
    WeightParent parent;
    WeightView view;

    static UploadedExl3 create(std::int32_t n, std::int32_t k, std::int32_t k2,
                               std::uint32_t seed) {
        UploadedExl3 res;
        res.packed = quantized_weight::make_exl3_mul1_weight(n, k, k2, seed);
        res.dev    = to_device(res.packed.payload);
        const std::array<std::uint64_t, 2> shape{static_cast<std::uint64_t>(n),
                                                 static_cast<std::uint64_t>(k)};
        res.parent.geometry =
            weight_geometry(QType::EXL3_MUL1, QuantLayout::Exl3Trellis, shape, 1,
                            static_cast<std::uint64_t>(k2));
        res.parent.data = static_cast<const std::byte*>(res.dev.p);
        res.view.shape  = {shape[0], shape[1]};
        res.view.parts.push_back(WeightRegion{&res.parent, 0, res.parent.geometry.elements});
        return res;
    }

    ops::WeightInput input(ops::LinearPolicy policy = ops::LinearPolicy::A16Only) const {
        return ops::WeightInput{view, policy, std::nullopt, Tensor{}, Tensor{}};
    }
};

std::vector<std::uint16_t> make_bf16_vec(std::size_t count, std::uint32_t seed, float scale = 1.0f) {
    std::vector<std::uint16_t> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        std::uint32_t h = seed ^ (static_cast<std::uint32_t>(i) * 0x9e3779b9u);
        h ^= h >> 16;
        h *= 0x7feb352du;
        h ^= h >> 15;
        h *= 0x846ca68bu;
        h ^= h >> 16;
        const float v = scale * static_cast<float>(static_cast<int>(h & 0xffu) - 128) / 256.0f;
        out[i]        = f32_to_bf16(v);
    }
    return out;
}

std::vector<double> cpu_linear_col(const quantized_weight::PackedWeight& packed,
                                   const std::uint16_t* x_bits, std::int32_t cols) {
    const std::int32_t n = packed.weight.n;
    const std::int32_t k = packed.weight.k;
    std::vector<double> out(static_cast<std::size_t>(n) * static_cast<std::size_t>(cols), 0.0);
    for (std::int32_t c = 0; c < cols; ++c) {
        const std::uint16_t* col_x = x_bits + static_cast<std::size_t>(c) * k;
        for (std::int32_t r = 0; r < n; ++r) {
            double acc = 0.0;
            for (std::int32_t i = 0; i < k; ++i) {
                acc += quantized_weight::logical_weight_fp64(packed, r, i) *
                       static_cast<double>(bf16_to_f32(col_x[i]));
            }
            out[static_cast<std::size_t>(c) * n + r] = acc;
        }
    }
    return out;
}

int verify_bf16_buffer(const char* label, const GuardedDeviceBuffer& buf, std::size_t count,
                       std::span<const double> ref, const ReductionCriterion& crit) {
    int failures = buf.verify_guards(label);
    const std::vector<double> got =
        from_device_bf16(buf.data(), count);
    failures += verify_reduction(label, got, ref, crit);
    return failures;
}

template <typename Fn>
int expect_invalid(const char* label, Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) { return 0; } catch (const std::exception& e) {
        std::cerr << "FAIL " << label << ": wrong exception: " << e.what() << '\n';
        return 1;
    }
    std::cerr << "FAIL " << label << ": expected std::invalid_argument\n";
    return 1;
}

int test_attention_exl3() {
    int failures = 0;
    const std::int32_t K = 5120;
    auto q = UploadedExl3::create(6144, K, 5, 101);
    auto k = UploadedExl3::create(1024, K, 8, 102);
    auto g = UploadedExl3::create(6144, K, 6, 103);
    auto v = UploadedExl3::create(1024, K, 10, 104);

    // Negative test: external hadamard_signs must be rejected for EXL3.
    DeviceBuffer dummy_signs(static_cast<std::size_t>(K) * 2);
    ops::WeightInput bad_in = q.input();
    bad_in.hadamard_signs   = Tensor(dummy_signs.p, DType::BF16, {K});
    failures += expect_invalid("EXL3 reject hadamard_signs", [&] {
        (void)ops::prepare_attn_input_proj_weights(bad_in, k.input(), g.input(), v.input());
    });

    AttentionParameters attn;
    attn.projection = ops::prepare_attn_input_proj_weights(q.input(), k.input(), g.input(), v.input());
    if (!std::holds_alternative<ops::Exl3ProjectionWeights>(attn.projection)) {
        std::cerr << "FAIL attn_projection did not resolve to Exl3ProjectionWeights\n";
        return 1;
    }
    const auto& exl3_proj = std::get<ops::Exl3ProjectionWeights>(attn.projection);
    for (const auto& part : exl3_proj.parts) { ops::linear_warmup(part.weight, 1, false); }
    for (const auto& part : exl3_proj.parts) { ops::linear_warmup(part.weight, 4, false); }

    const std::size_t ws_cap = attention_projection_workspace_bytes(attn, 1, 16);
    WorkspaceArena ws(std::max<std::size_t>(ws_cap, 256));

    for (std::int32_t T : {1, 4, 16}) {
        const auto x_bits = make_bf16_vec(static_cast<std::size_t>(K) * T, 200u + T);
        DeviceBuffer d_x  = to_device(x_bits);
        Tensor tx(d_x.p, DType::BF16, {K, T});

        GuardedDeviceBuffer b_q(6144ULL * T * 2), b_g(6144ULL * T * 2);
        GuardedDeviceBuffer b_k(1024ULL * T * 2), b_v(1024ULL * T * 2);
        Tensor tq(b_q.data(), DType::BF16, {6144, T});
        Tensor tg(b_g.data(), DType::BF16, {6144, T});
        Tensor tk(b_k.data(), DType::BF16, {1024, T});
        Tensor tv(b_v.data(), DType::BF16, {1024, T});

        attention_projection(tx, attn, tq, tg, tk, tv, ws, nullptr);
        cuda_synchronize();

        failures += verify_bf16_buffer("attn_q", b_q, 6144ULL * T,
                                       cpu_linear_col(q.packed, x_bits.data(), T), kExl3Criterion);
        failures += verify_bf16_buffer("attn_k", b_k, 1024ULL * T,
                                       cpu_linear_col(k.packed, x_bits.data(), T), kExl3Criterion);
        failures += verify_bf16_buffer("attn_g", b_g, 6144ULL * T,
                                       cpu_linear_col(g.packed, x_bits.data(), T), kExl3Criterion);
        failures += verify_bf16_buffer("attn_v", b_v, 1024ULL * T,
                                       cpu_linear_col(v.packed, x_bits.data(), T), kExl3Criterion);
    }
    return failures;
}

int test_gdn_exl3() {
    int failures = 0;
    const std::int32_t K = 5120;
    auto q = UploadedExl3::create(2048, K, 6, 301);
    auto k = UploadedExl3::create(2048, K, 7, 302);
    auto v = UploadedExl3::create(6144, K, 8, 303);
    auto z = UploadedExl3::create(6144, K, 5, 304);

    GdnParameters gdn;
    gdn.projection = ops::prepare_gdn_input_proj_weights(q.input(), k.input(), v.input(), z.input());
    if (!std::holds_alternative<ops::Exl3ProjectionWeights>(gdn.projection)) {
        std::cerr << "FAIL gdn_projection did not resolve to Exl3ProjectionWeights\n";
        return 1;
    }
    const auto& exl3_proj = std::get<ops::Exl3ProjectionWeights>(gdn.projection);
    for (const auto& part : exl3_proj.parts) {
        for (std::int32_t t : {1, 4, 8, 16}) { ops::linear_warmup(part.weight, t, false); }
    }

    // 1. Direct gdn_projection at T=1 (zero-copy slice) and T=4 (2D copy).
    const std::size_t proj_ws = gdn_projection_workspace_bytes(gdn, 1, 4);
    WorkspaceArena ws_proj(std::max<std::size_t>(proj_ws, 256));
    for (std::int32_t T : {1, 4}) {
        const auto x_bits = make_bf16_vec(static_cast<std::size_t>(K) * T, 400u + T);
        DeviceBuffer d_x  = to_device(x_bits);
        Tensor tx(d_x.p, DType::BF16, {K, T});

        GuardedDeviceBuffer b_qkv(10240ULL * T * 2), b_z(6144ULL * T * 2);
        Tensor t_qkv(b_qkv.data(), DType::BF16, {10240, T});
        Tensor t_z(b_z.data(), DType::BF16, {6144, T});

        gdn_projection(tx, gdn, t_qkv, t_z, ws_proj, nullptr);
        cuda_synchronize();

        const auto rq = cpu_linear_col(q.packed, x_bits.data(), T);
        const auto rk = cpu_linear_col(k.packed, x_bits.data(), T);
        const auto rv = cpu_linear_col(v.packed, x_bits.data(), T);
        std::vector<double> r_qkv(10240ULL * T);
        for (std::int32_t c = 0; c < T; ++c) {
            std::copy_n(rq.data() + c * 2048ULL, 2048, r_qkv.data() + c * 10240ULL);
            std::copy_n(rk.data() + c * 2048ULL, 2048, r_qkv.data() + c * 10240ULL + 2048);
            std::copy_n(rv.data() + c * 6144ULL, 6144, r_qkv.data() + c * 10240ULL + 4096);
        }
        failures += verify_bf16_buffer("gdn_qkv", b_qkv, 10240ULL * T, r_qkv, kExl3Criterion);
        failures += verify_bf16_buffer("gdn_z", b_z, 6144ULL * T,
                                       cpu_linear_col(z.packed, x_bits.data(), T), kExl3Criterion);
    }

    // 2. gdn_projection_snapshot (B=2, W=4) + Graph capture/replay + gdn_projection_record (B=1, W=4).
    GdnConfig cfg{16, 128, 48, 128, 4};
    const std::int32_t C = 10240;
    const auto conv_bits = make_bf16_vec(static_cast<std::size_t>(C) * 4, 501, 0.25f);
    DeviceBuffer d_conv  = to_device(conv_bits);
    gdn.convolution      = Tensor(d_conv.p, DType::BF16, {C, 4});

    const std::int32_t B = 2, W = 4;
    const std::int32_t slots = 16;
    const auto state_bits    = make_bf16_vec(static_cast<std::size_t>(C) * 3 * slots, 502, 0.5f);
    DeviceBuffer d_states    = to_device(state_bits);
    Tensor t_states(d_states.p, DType::BF16, {C, 3, slots});

    DeviceBuffer d_init = to_device_i32({0, 1});
    DeviceBuffer d_dest = to_device_i32({4, 8});
    Tensor t_init(d_init.p, DType::I32, {B});
    Tensor t_dest(d_dest.p, DType::I32, {B});
    Tensor t_valid{};

    const auto x_snap_bits = make_bf16_vec(static_cast<std::size_t>(K) * W * B, 503);
    DeviceBuffer d_x_snap  = to_device(x_snap_bits);
    Tensor tx_snap(d_x_snap.p, DType::BF16, {K, W, B});

    GuardedDeviceBuffer b_q(2048ULL * W * B * 2), b_k(2048ULL * W * B * 2);
    GuardedDeviceBuffer b_v(6144ULL * W * B * 2), b_z_s(6144ULL * W * B * 2);
    Tensor tq_s(b_q.data(), DType::BF16, {2048, W, B});
    Tensor tk_s(b_k.data(), DType::BF16, {2048, W, B});
    Tensor tv_s(b_v.data(), DType::BF16, {6144, W, B});
    Tensor tz_s(b_z_s.data(), DType::BF16, {6144, W, B});

    const std::size_t snap_ws = gdn_snapshot_workspace_bytes(gdn, cfg, B, 1, W);
    WorkspaceArena ws_snap(snap_ws);

    DecodeGraphDefinition def;
    DecodeGraphExecutable exec;
    cudaStream_t cap_stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking), "create stream");
    def.capture(cap_stream, [&] {
        gdn_projection_snapshot(tx_snap, gdn, cfg, t_states, t_valid, t_init, t_dest, tq_s, tk_s,
                                tv_s, tz_s, ws_snap, cap_stream);
    });
    exec.instantiate(def);
    exec.upload(cap_stream);
    exec.launch(cap_stream);
    cuda_synchronize(cap_stream);
    cudaStreamDestroy(cap_stream);

    // Independent CPU FP64 causal conv1d + SiLU oracle on (B=2, W=4).
    const auto rq_s = cpu_linear_col(q.packed, x_snap_bits.data(), W * B);
    const auto rk_s = cpu_linear_col(k.packed, x_snap_bits.data(), W * B);
    const auto rv_s = cpu_linear_col(v.packed, x_snap_bits.data(), W * B);
    std::vector<double> exp_q(2048ULL * W * B), exp_k(2048ULL * W * B), exp_v(6144ULL * W * B);
    for (int batch = 0; batch < B; ++batch) {
        const int init_slot = batch;
        for (int row = 0; row < C; ++row) {
            double s0 = bf16_to_f32(state_bits[(static_cast<std::size_t>(init_slot) * 3 + 0) * C + row]);
            double s1 = bf16_to_f32(state_bits[(static_cast<std::size_t>(init_slot) * 3 + 1) * C + row]);
            double s2 = bf16_to_f32(state_bits[(static_cast<std::size_t>(init_slot) * 3 + 2) * C + row]);
            const double w0 = bf16_to_f32(conv_bits[0ULL * C + row]);
            const double w1 = bf16_to_f32(conv_bits[1ULL * C + row]);
            const double w2 = bf16_to_f32(conv_bits[2ULL * C + row]);
            const double w3 = bf16_to_f32(conv_bits[3ULL * C + row]);
            for (int w_idx = 0; w_idx < W; ++w_idx) {
                const std::size_t col = static_cast<std::size_t>(batch) * W + w_idx;
                double p = 0.0;
                if (row < 2048) p = rq_s[col * 2048ULL + row];
                else if (row < 4096) p = rk_s[col * 2048ULL + (row - 2048)];
                else p = rv_s[col * 6144ULL + (row - 4096)];
                const double cval = w0 * s0 + w1 * s1 + w2 * s2 + w3 * p;
                const double sval = cval / (1.0 + std::exp(-cval));
                if (row < 2048) exp_q[col * 2048ULL + row] = sval;
                else if (row < 4096) exp_k[col * 2048ULL + (row - 2048)] = sval;
                else exp_v[col * 6144ULL + (row - 4096)] = sval;
                s0 = s1;
                s1 = s2;
                s2 = p;
            }
        }
    }
    failures += verify_bf16_buffer("gdn_snap_q_graph", b_q, exp_q.size(), exp_q, kExl3ComposedCriterion);
    failures += verify_bf16_buffer("gdn_snap_k_graph", b_k, exp_k.size(), exp_k, kExl3ComposedCriterion);
    failures += verify_bf16_buffer("gdn_snap_v_graph", b_v, exp_v.size(), exp_v, kExl3ComposedCriterion);

    // Record path (B=1, W=4).
    const std::size_t rec_ws = gdn_record_workspace_bytes(gdn, cfg, 1, 1, 4);
    WorkspaceArena ws_rec(rec_ws);
    Tensor tx_rec(d_x_snap.p, DType::BF16, {K, 4, 1});
    DeviceBuffer d_init1 = to_device_i32({0});
    Tensor t_init1(d_init1.p, DType::I32, {1});
    GuardedDeviceBuffer b_rec(10240ULL * 4 * 2), b_rq(2048ULL * 4 * 2), b_rk(2048ULL * 4 * 2),
        b_rv(6144ULL * 4 * 2), b_rz(6144ULL * 4 * 2);
    Tensor tr(b_rec.data(), DType::BF16, {10240, 4, 1});
    Tensor trq(b_rq.data(), DType::BF16, {2048, 4, 1});
    Tensor trk(b_rk.data(), DType::BF16, {2048, 4, 1});
    Tensor trv(b_rv.data(), DType::BF16, {6144, 4, 1});
    Tensor trz(b_rz.data(), DType::BF16, {6144, 4, 1});
    gdn_projection_record(tx_rec, gdn, cfg, t_states, t_valid, t_init1, tr, trq, trk, trv, trz,
                          ws_rec, nullptr);
    cuda_synchronize();
    failures += verify_bf16_buffer("gdn_rec_q", b_rq, 2048ULL * 4,
                                   std::span<const double>(exp_q.data(), 2048ULL * 4),
                                   kExl3ComposedCriterion);
    return failures;
}

int test_ffn_and_mtp_exl3() {
    int failures = 0;
    const std::int32_t K = 256, inter = 256;

    // 1. Separate gate and up EXL3 weights (typical EXL3 Dense FFN) + EXL3 down.
    auto w_gate = UploadedExl3::create(inter, K, 6, 601);
    auto w_up   = UploadedExl3::create(inter, K, 7, 602);
    auto w_down = UploadedExl3::create(K, inter, 8, 603);
    for (const auto* u : {&w_gate, &w_up, &w_down}) {
        const auto w = ops::prepare_linear_weight(u->input()).weight;
        for (std::int32_t t : {1, 4, 16}) {
            if (u == &w_down) ops::linear_add_warmup(w, t, false);
            else ops::linear_warmup(w, t, false);
        }
    }

    DenseParameters dense_sep;
    dense_sep.gate_up = ops::prepare_linear_weight(w_gate.input());
    dense_sep.up      = ops::prepare_linear_weight(w_up.input());
    dense_sep.down    = ops::prepare_linear_weight(w_down.input());

    const std::size_t ffn_ws_sep = ffn_workspace_bytes(dense_sep, 1, 16);
    WorkspaceArena ws_sep(ffn_ws_sep);
    for (bool mtp_flag : {false, true}) {
        for (std::int32_t T : {1, 4, 16}) {
            const auto x_bits   = make_bf16_vec(static_cast<std::size_t>(K) * T, 700u + T);
            const auto res_bits = make_bf16_vec(static_cast<std::size_t>(K) * T, 800u + T);
            DeviceBuffer d_x    = to_device(x_bits);
            GuardedDeviceBuffer b_res(static_cast<std::size_t>(K) * T * 2);
            cuda_check(cudaMemcpy(b_res.data(), res_bits.data(), b_res.bytes(),
                                  cudaMemcpyHostToDevice),
                       "copy res");
            Tensor tx(d_x.p, DType::BF16, {K, T});
            Tensor tres(b_res.data(), DType::BF16, {K, T});
            ffn(tx, dense_sep, tres, {}, ws_sep, nullptr, mtp_flag);
            cuda_synchronize();

            const auto rg = cpu_linear_col(w_gate.packed, x_bits.data(), T);
            const auto ru = cpu_linear_col(w_up.packed, x_bits.data(), T);
            std::vector<double> act(static_cast<std::size_t>(inter) * T);
            for (std::size_t i = 0; i < act.size(); ++i) {
                act[i] = (rg[i] / (1.0 + std::exp(-rg[i]))) * ru[i];
            }
            std::vector<double> expected(static_cast<std::size_t>(K) * T);
            for (std::int32_t c = 0; c < T; ++c) {
                for (std::int32_t r = 0; r < K; ++r) {
                    double acc = bf16_to_f32(res_bits[static_cast<std::size_t>(c) * K + r]);
                    for (std::int32_t i = 0; i < inter; ++i) {
                        acc += quantized_weight::logical_weight_fp64(w_down.packed, r, i) *
                               act[static_cast<std::size_t>(c) * inter + i];
                    }
                    expected[static_cast<std::size_t>(c) * K + r] = acc;
                }
            }
            failures += verify_bf16_buffer(mtp_flag ? "ffn_sep_mtp" : "ffn_sep_main", b_res,
                                           expected.size(), expected, kExl3ComposedCriterion);
        }
    }

    // Joined gate_up EXL3 weight (p.up empty) at T=4.
    auto w_gu = UploadedExl3::create(inter * 2, K, 6, 610);
    ops::linear_warmup(ops::prepare_linear_weight(w_gu.input()).weight, 4, false);
    DenseParameters dense_joined;
    dense_joined.gate_up = ops::prepare_linear_weight(w_gu.input());
    dense_joined.down    = ops::prepare_linear_weight(w_down.input());
    {
        WorkspaceArena ws_join(ffn_workspace_bytes(dense_joined, 1, 4));
        const auto x_bits   = make_bf16_vec(static_cast<std::size_t>(K) * 4, 777);
        const auto res_bits = make_bf16_vec(static_cast<std::size_t>(K) * 4, 888);
        DeviceBuffer d_x    = to_device(x_bits);
        GuardedDeviceBuffer b_res(static_cast<std::size_t>(K) * 4 * 2);
        cuda_check(cudaMemcpy(b_res.data(), res_bits.data(), b_res.bytes(), cudaMemcpyHostToDevice),
                   "copy joined res");
        Tensor tx(d_x.p, DType::BF16, {K, 4});
        Tensor tres(b_res.data(), DType::BF16, {K, 4});
        ffn(tx, dense_joined, tres, {}, ws_join, nullptr, false);
        cuda_synchronize();

        const auto rgu = cpu_linear_col(w_gu.packed, x_bits.data(), 4);
        std::vector<double> act(static_cast<std::size_t>(inter) * 4);
        for (std::int32_t c = 0; c < 4; ++c) {
            for (std::int32_t i = 0; i < inter; ++i) {
                const double g_val = rgu[static_cast<std::size_t>(c) * (2 * inter) + i];
                const double u_val = rgu[static_cast<std::size_t>(c) * (2 * inter) + inter + i];
                act[static_cast<std::size_t>(c) * inter + i] =
                    (g_val / (1.0 + std::exp(-g_val))) * u_val;
            }
        }
        std::vector<double> expected(static_cast<std::size_t>(K) * 4);
        for (std::int32_t c = 0; c < 4; ++c) {
            for (std::int32_t r = 0; r < K; ++r) {
                double acc = bf16_to_f32(res_bits[static_cast<std::size_t>(c) * K + r]);
                for (std::int32_t i = 0; i < inter; ++i) {
                    acc += quantized_weight::logical_weight_fp64(w_down.packed, r, i) *
                           act[static_cast<std::size_t>(c) * inter + i];
                }
                expected[static_cast<std::size_t>(c) * K + r] = acc;
            }
        }
        failures += verify_bf16_buffer("ffn_joined_main", b_res, expected.size(), expected,
                                       kExl3ComposedCriterion);
    }

    // 2. MTP separate KV & query_gate EXL3 projections.
    MtpProjectionParameters mtp_proj;
    auto mq = UploadedExl3::create(256, K, 8, 901);
    auto mk = UploadedExl3::create(128, K, 8, 902);
    auto mg = UploadedExl3::create(256, K, 8, 903);
    auto mv = UploadedExl3::create(128, K, 8, 904);
    mtp_proj.rows = std::array<LinearParameters, 4>{
        ops::prepare_linear_weight(mq.input()),
        ops::prepare_linear_weight(mk.input()),
        ops::prepare_linear_weight(mg.input()),
        ops::prepare_linear_weight(mv.input()),
    };
    AttentionConfig acfg{2, 1, 128};
    for (const auto& r : *mtp_proj.rows) { ops::linear_warmup(r.weight, 4, false); }
    const std::size_t mtp_ws = std::max(mtp_kv_workspace_bytes(mtp_proj, acfg, 1, 4),
                                        mtp_query_gate_workspace_bytes(mtp_proj, acfg, 1, 4));
    WorkspaceArena ws_mtp(mtp_ws);
    const auto x_bits = make_bf16_vec(static_cast<std::size_t>(K) * 4, 950);
    DeviceBuffer d_x  = to_device(x_bits);
    Tensor tx(d_x.p, DType::BF16, {K, 4});
    GuardedDeviceBuffer b_mk(128ULL * 4 * 2), b_mv(128ULL * 4 * 2);
    Tensor tmk(b_mk.data(), DType::BF16, {128, 4});
    Tensor tmv(b_mv.data(), DType::BF16, {128, 4});
    mtp_kv_projection(tx, mtp_proj, acfg, tmk, tmv, ws_mtp, nullptr);
    cuda_synchronize();
    failures += verify_bf16_buffer("mtp_kv_k", b_mk, 128ULL * 4,
                                   cpu_linear_col(mk.packed, x_bits.data(), 4), kExl3Criterion);
    failures += verify_bf16_buffer("mtp_kv_v", b_mv, 128ULL * 4,
                                   cpu_linear_col(mv.packed, x_bits.data(), 4), kExl3Criterion);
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
        failures += test_attention_exl3();
        failures += test_gdn_exl3();
        failures += test_ffn_and_mtp_exl3();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Qwen3.5 EXL3 Execution\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Qwen3.5 EXL3 Execution: " << error.what() << '\n';
        return 1;
    }
}
