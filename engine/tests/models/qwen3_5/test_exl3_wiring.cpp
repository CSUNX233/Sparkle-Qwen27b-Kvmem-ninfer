// Model-level wiring, numerical oracle, workspace planning, and CUDA Graph capture tests for
// Qwen3.5/3.8 EXL3_MUL1 non-fused execution paths:
//   - empty hadamard_signs enforcement in ops::prepare_linear_weight,
//   - SeparateAttentionProjection (attention_projection + workspace planning),
//   - SeparateGdnProjection (prefill gdn_projection, decode gdn_projection_snapshot, MTP verify
//     gdn_projection_record + causal_conv1d_silu_{snapshot,record}_split),
//   - DenseParameters separate EXL3 gate/up + down FFN (text & MTP + workspace planning),
//   - MtpProjectionParameters unpacked EXL3 K/V (bypassing ops::linear_pair) & Q/gate,
//   - EXL3 warmup + CUDA Graph capture & replay across all four paths.

#include "guarded_main.h"

#include "artifact/fixture.h"
#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight_view.h"
#include "models/qwen3_5/execution/attention.h"
#include "models/qwen3_5/execution/ffn.h"
#include "models/qwen3_5/execution/gdn.h"
#include "models/qwen3_5/execution/linear.h"
#include "models/qwen3_5/execution/mtp.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/execution/rotation.h"
#include "models/qwen3_5/load.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/weight_input.h"
#include "ops/quantized_weight.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::DeviceBuffer;
using ninfer::DeviceContext;
using ninfer::DType;
using ninfer::QType;
using ninfer::QuantLayout;
using ninfer::Tensor;
using ninfer::Weight;
using ninfer::WeightParent;
using ninfer::WeightView;
using ninfer::WorkspaceArena;
using ninfer::models::qwen3_5::AttentionConfig;
using ninfer::models::qwen3_5::GdnConfig;
using ninfer::models::qwen3_5::execution::AttentionParameters;
using ninfer::models::qwen3_5::execution::DenseParameters;
using ninfer::models::qwen3_5::execution::FfnParameters;
using ninfer::models::qwen3_5::execution::GdnParameters;
using ninfer::models::qwen3_5::execution::LinearParameters;
using ninfer::models::qwen3_5::execution::MtpProjectionParameters;
using ninfer::models::qwen3_5::execution::SeparateAttentionProjection;
using ninfer::models::qwen3_5::execution::SeparateGdnProjection;
using ninfer::models::qwen3_5::execution::attention_projection;
using ninfer::models::qwen3_5::execution::attention_projection_workspace_bytes;
using ninfer::models::qwen3_5::execution::ffn;
using ninfer::models::qwen3_5::execution::ffn_input_signs;
using ninfer::models::qwen3_5::execution::ffn_workspace_bytes;
using ninfer::models::qwen3_5::execution::gdn_projection;
using ninfer::models::qwen3_5::execution::gdn_projection_record;
using ninfer::models::qwen3_5::execution::gdn_projection_snapshot;
using ninfer::models::qwen3_5::execution::gdn_projection_workspace_bytes;
using ninfer::models::qwen3_5::execution::gdn_record_workspace_bytes;
using ninfer::models::qwen3_5::execution::gdn_snapshot_workspace_bytes;
using ninfer::models::qwen3_5::execution::mtp_kv_projection;
using ninfer::models::qwen3_5::execution::mtp_kv_workspace_bytes;
using ninfer::models::qwen3_5::execution::mtp_projection;
using ninfer::models::qwen3_5::execution::mtp_projection_workspace_bytes;
using ninfer::models::qwen3_5::execution::mtp_query_gate_projection;
using ninfer::models::qwen3_5::execution::mtp_query_gate_workspace_bytes;
using ninfer::models::qwen3_5::execution::projection_signs;
using ninfer::models::qwen3_5::execution::rotated;
using ninfer::ops::LinearPolicy;
using ninfer::test::quantized_weight::PackedWeight;
using ninfer::test::quantized_weight::make_exl3_mul1_weight;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

std::uint16_t f32_to_bf16_bits(float v) {
    const __nv_bfloat16 h = __float2bfloat16_rn(v);
    std::uint16_t bits    = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float bf16_bits_to_f32(std::uint16_t bits) {
    __nv_bfloat16 h{};
    std::memcpy(&h, &bits, sizeof(bits));
    return __bfloat162float(h);
}

std::vector<std::uint16_t> make_bf16_pattern(std::size_t count, std::uint32_t seed,
                                             float scale = 0.5F) {
    std::vector<std::uint16_t> out(count);
    std::uint64_t state = 0x9e3779b97f4a7c15ULL ^ (static_cast<std::uint64_t>(seed) << 17);
    for (std::size_t i = 0; i < count; ++i) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const auto bucket = static_cast<std::int32_t>((state >> 48) & 0xFFu) - 128;
        out[i]            = f32_to_bf16_bits((static_cast<float>(bucket) / 128.0F) * scale);
    }
    return out;
}

std::vector<double> bf16_to_fp64(const std::vector<std::uint16_t>& bits) {
    std::vector<double> out(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) { out[i] = static_cast<double>(bf16_bits_to_f32(bits[i])); }
    return out;
}

struct Exl3Fixture {
    PackedWeight packed;
    DeviceBuffer buffer;
    LinearParameters linear;

    Exl3Fixture(std::int32_t n, std::int32_t k, std::int32_t k2, std::uint32_t seed)
        : packed(make_exl3_mul1_weight(n, k, k2, seed)), buffer(packed.payload.size()) {
        buffer.copy_from_host(packed.payload.data(), packed.payload.size());
        linear.weight = packed.device_weight(buffer.p);
        linear.policy = LinearPolicy::A16Only;
    }
};

// Evaluates W [N, K] @ X [K, T] in FP64 (column-major storage matching NInfer BF16 [rows, cols]).
std::vector<double> cpu_matmul_fp64(const std::vector<float>& w_nk, std::int32_t n, std::int32_t k,
                                    const std::vector<double>& x_kt, std::int32_t t) {
    std::vector<double> out(static_cast<std::size_t>(n) * static_cast<std::size_t>(t), 0.0);
    for (std::int32_t col = 0; col < t; ++col) {
        for (std::int32_t row = 0; row < n; ++row) {
            double acc = 0.0;
            const std::size_t w_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(k);
            const std::size_t x_base = static_cast<std::size_t>(col) * static_cast<std::size_t>(k);
            for (std::int32_t kk = 0; kk < k; ++kk) {
                acc += static_cast<double>(w_nk[w_base + kk]) * x_kt[x_base + kk];
            }
            out[static_cast<std::size_t>(col) * static_cast<std::size_t>(n) + row] = acc;
        }
    }
    return out;
}

double silu_fp64(double v) { return v / (1.0 + std::exp(-v)); }

void check_rel_l2(const std::vector<std::uint16_t>& actual_bf16, const std::vector<double>& expected,
                  double limit, const std::string& label) {
    if (actual_bf16.size() != expected.size()) {
        check(false, label + ": size mismatch");
        return;
    }
    double err_sq = 0.0;
    double ref_sq = 0.0;
    bool all_finite = true;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double got = static_cast<double>(bf16_bits_to_f32(actual_bf16[i]));
        if (!std::isfinite(got)) { all_finite = false; }
        const double diff = got - expected[i];
        err_sq += diff * diff;
        ref_sq += expected[i] * expected[i];
    }
    const double rel = ref_sq > 0.0 ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
    check(all_finite && rel <= limit,
          label + ": rel_l2=" + std::to_string(rel) + " limit=" + std::to_string(limit));
}

std::vector<std::uint16_t> download_bf16(const DeviceBuffer& buf, std::size_t count) {
    std::vector<std::uint16_t> host(count);
    buf.copy_to_host(host.data(), count * sizeof(std::uint16_t));
    return host;
}

void test_hadamard_signs_rejected() {
    Exl3Fixture fx(128, 128, 8, 101);
    const std::array<std::uint64_t, 2> shape{128, 128};
    WeightParent parent;
    parent.geometry = ninfer::weight_geometry(QType::EXL3_MUL1, QuantLayout::Exl3Trellis, shape,
                                              /*divisors=*/1, /*exl3_k2=*/8);
    parent.data     = static_cast<const std::byte*>(fx.buffer.p);

    WeightView view;
    view.shape = {128, 128};
    view.parts.push_back({&parent, 0, parent.geometry.elements});

    // Empty hadamard_signs must succeed.
    ninfer::ops::WeightInput clean{view, LinearPolicy::A16Only, std::nullopt, Tensor{}, Tensor{}};
    const LinearParameters ok = ninfer::ops::prepare_linear_weight(clean);
    check(!rotated(ok.hadamard_signs), "EXL3 prepare_linear_weight returns empty hadamard_signs");
    check(ok.weight.qtype == QType::EXL3_MUL1 && ok.weight.group == 8,
          "EXL3 prepare_linear_weight preserves format and k2");

    // Non-empty hadamard_signs must throw.
    DeviceBuffer dummy_signs(128 * sizeof(std::uint16_t));
    Tensor signs_tensor(dummy_signs.p, DType::BF16, {128});
    ninfer::ops::WeightInput bad{view, LinearPolicy::A16Only, std::nullopt, signs_tensor, Tensor{}};
    bool threw = false;
    try {
        (void)ninfer::ops::prepare_linear_weight(bad);
    } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "EXL3 prepare_linear_weight rejects non-empty hadamard_signs");
}

void test_model_parameters_and_warmup(DeviceContext& dev) {
    using ninfer::test::artifact_fixture::Fixture;
    using ninfer::test::artifact_fixture::Json;
    namespace artifact = ninfer::artifact;
    namespace qwen     = ninfer::models::qwen3_5;

    Fixture file;
    file.payload.clear();

    const auto add_tensor = [&](const std::string& id, std::vector<std::uint64_t> shape,
                                QType format, QuantLayout layout, std::uint64_t exl3_k2 = 0) {
        const auto geom = ninfer::weight_geometry(format, layout, shape, 1, exl3_k2);
        const std::size_t off = (file.payload.size() + 255) / 256 * 256;
        file.payload.resize(off + static_cast<std::size_t>(geom.bytes));
        const std::string_view fmt_name =
            format == QType::EXL3_MUL1 ? artifact::exl3_format_name(exl3_k2)
                                       : artifact::format_name(format);
        Json obj{{"id", id},
                 {"kind", "tensor"},
                 {"shape", shape},
                 {"format", std::string(fmt_name)},
                 {"layout", artifact::layout_name(layout)},
                 {"offset", off},
                 {"bytes", geom.bytes}};
        file.root["objects"].push_back(std::move(obj));
        return geom;
    };
    const auto add_resource = [&](const std::string& role, const std::string& bytes) {
        const std::size_t off = file.payload.size();
        for (const char c : bytes) { file.payload.push_back(static_cast<std::byte>(c)); }
        file.root["objects"].push_back({{"id", role},
                                        {"kind", "resource"},
                                        {"encoding", "raw_bytes_v1"},
                                        {"offset", off},
                                        {"bytes", bytes.size()}});
        file.root["components"]["text"]["resources"][role] = role;
    };
    const auto add_use = [&](const std::string& name, const std::string& input) {
        file.root["uses"].push_back(
            {{"parameter", name}, {"input", input}, {"activation_policy", "A16Only"}});
    };
    const auto add_direct = [&](const std::string& name, std::vector<std::uint64_t> shape,
                                QType format = QType::BF16) {
        add_tensor(name, std::move(shape), format, QuantLayout::Contiguous);
        file.root["bindings"][name] = {{"object", name}};
    };
    const auto add_exl3 = [&](const std::string& name, std::vector<std::uint64_t> shape,
                              const std::string& input, std::uint64_t k2 = 8) {
        const auto geom = add_tensor(name, std::move(shape), QType::EXL3_MUL1,
                                     QuantLayout::Exl3Trellis, k2);
        file.root["bindings"][name] = {{"object", name}};
        if (!input.empty()) { add_use(name, input); }
        return geom;
    };

    constexpr std::uint64_t kH     = 2048;
    constexpr std::uint64_t kInter = 256;
    constexpr std::uint64_t kVocab = 384;
    file.root = {
        {"components",
         {{"text",
           {{"config",
             {{"architectures", {"Qwen3_5ForCausalLM"}},
              {"model_type", "qwen3_5_text"},
              {"hidden_size", kH},
              {"vocab_size", kVocab},
              {"num_hidden_layers", 2},
              {"max_position_embeddings", 256},
              {"tie_word_embeddings", false},
              {"rms_norm_eps", 1e-6},
              {"layer_types", {"full_attention", "linear_attention"}},
              {"num_attention_heads", 2},
              {"num_key_value_heads", 1},
              {"head_dim", 128},
              {"intermediate_size", kInter},
              {"linear_conv_kernel_dim", 4},
              {"linear_key_head_dim", 128},
              {"linear_value_head_dim", 128},
              {"linear_num_key_heads", 16},
              {"linear_num_value_heads", 32},
              {"rope_parameters",
               {{"rope_theta", 10000},
                {"partial_rotary_factor", 0.5},
                {"mrope_section", {11, 11, 10}}}}}}}},
          {"mtp",
           {{"config", {{"architectures", {"Qwen3_5MTP"}}}}, {"target", "text"}}}}},
        {"objects", Json::array()},
        {"bindings", Json::object()},
        {"uses", Json::array()},
        {"metadata", {{"name", "synthetic-exl3-wiring"}}}};

    add_direct("text/token_embedding", {kVocab, kH}, QType::BF16);
    add_exl3("text/output_head", {kVocab, kH}, "text/final_hidden", 8);
    add_use("text/output_head", "mtp/final_hidden");
    add_direct("text/final_norm", {kH});

    // Layer 0: FullAttention + Dense FFN (all separate EXL3).
    const std::string p0 = "text/layers/0/";
    add_direct(p0 + "input_norm", {kH});
    add_direct(p0 + "post_attention_norm", {kH});
    const auto attn_q_geom = add_exl3(p0 + "attention/query", {256, kH}, p0 + "mixer_input", 8);
    add_exl3(p0 + "attention/key", {128, kH}, p0 + "mixer_input", 6);
    add_exl3(p0 + "attention/gate", {256, kH}, p0 + "mixer_input", 8);
    add_exl3(p0 + "attention/value", {128, kH}, p0 + "mixer_input", 7);
    add_direct(p0 + "attention/query_norm", {128});
    add_direct(p0 + "attention/key_norm", {128});
    add_exl3(p0 + "attention/output", {kH, 256}, p0 + "attention/gated_output", 8);
    add_exl3(p0 + "mlp/gate", {kInter, kH}, p0 + "ffn_input", 8);
    add_exl3(p0 + "mlp/up", {kInter, kH}, p0 + "ffn_input", 6);
    add_exl3(p0 + "mlp/down", {kH, kInter}, p0 + "mlp/product", 8);

    // Layer 1: GDN (Linear Attention) + Dense FFN (all separate EXL3 + BF16 a/b control).
    const std::string p1 = "text/layers/1/";
    add_direct(p1 + "input_norm", {kH});
    add_direct(p1 + "post_attention_norm", {kH});
    const auto gdn_q_geom = add_exl3(p1 + "gdn/query", {2048, kH}, p1 + "mixer_input", 8);
    add_exl3(p1 + "gdn/key", {2048, kH}, p1 + "mixer_input", 8);
    add_exl3(p1 + "gdn/value", {4096, kH}, p1 + "mixer_input", 6);
    add_exl3(p1 + "gdn/z", {4096, kH}, p1 + "mixer_input", 6);
    add_tensor("layer1-gdn-ab", {64, kH}, QType::BF16, QuantLayout::Contiguous);
    file.root["bindings"][p1 + "gdn/a_projection"] = {
        {"parts", Json::array({{{"object", "layer1-gdn-ab"}, {"range", {0, 32 * kH}}}})}};
    file.root["bindings"][p1 + "gdn/b_projection"] = {
        {"parts", Json::array({{{"object", "layer1-gdn-ab"}, {"range", {32 * kH, 64 * kH}}}})}};
    add_use(p1 + "gdn/a_projection", p1 + "mixer_input");
    add_use(p1 + "gdn/b_projection", p1 + "mixer_input");
    add_direct(p1 + "gdn/a_log", {32}, QType::FP32);
    add_direct(p1 + "gdn/dt_bias", {32}, QType::FP32);
    add_direct(p1 + "gdn/convolution", {4, 8192}, QType::BF16);
    add_direct(p1 + "gdn/norm", {128}, QType::BF16);
    add_exl3(p1 + "gdn/output", {kH, 4096}, p1 + "gdn/gated_output", 8);
    add_exl3(p1 + "mlp/gate", {kInter, kH}, p1 + "ffn_input", 8);
    add_exl3(p1 + "mlp/up", {kInter, kH}, p1 + "ffn_input", 8);
    add_exl3(p1 + "mlp/down", {kH, kInter}, p1 + "mlp/product", 8);

    // MTP: input_projection + layer 0 FullAttention + Dense FFN (all separate EXL3).
    add_exl3("mtp/input_projection", {kH, 2 * kH}, "mtp/stem_input", 8);
    add_direct("mtp/embedding_norm", {kH});
    add_direct("mtp/hidden_norm", {kH});
    add_direct("mtp/final_norm", {kH});
    const std::string pm = "mtp/layers/0/";
    add_direct(pm + "input_norm", {kH});
    add_direct(pm + "post_attention_norm", {kH});
    add_exl3(pm + "attention/query", {256, kH}, pm + "mixer_input", 8);
    add_exl3(pm + "attention/key", {128, kH}, pm + "mixer_input", 8);
    add_exl3(pm + "attention/gate", {256, kH}, pm + "mixer_input", 8);
    add_exl3(pm + "attention/value", {128, kH}, pm + "mixer_input", 8);
    add_direct(pm + "attention/query_norm", {128});
    add_direct(pm + "attention/key_norm", {128});
    add_exl3(pm + "attention/output", {kH, 256}, pm + "attention/gated_output", 8);
    add_exl3(pm + "mlp/gate", {kInter, kH}, pm + "ffn_input", 8);
    add_exl3(pm + "mlp/up", {kInter, kH}, pm + "ffn_input", 8);
    add_exl3(pm + "mlp/down", {kH, kInter}, pm + "mlp/product", 8);

    // Minimal BPE tokenizer resources matching test_loading.cpp.
    Json vocab    = Json::object();
    unsigned next = 256;
    for (unsigned byte = 0; byte < 256; ++byte) {
        const bool visible =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        const unsigned cp = visible ? byte : next++;
        std::string token;
        if (cp < 128) {
            token.push_back(static_cast<char>(cp));
        } else {
            token.push_back(static_cast<char>(0xc0 | (cp >> 6)));
            token.push_back(static_cast<char>(0x80 | (cp & 63)));
        }
        vocab[token] = byte;
    }
    Json added                = Json::array();
    Json decoder              = Json::object();
    const std::array specials = {"<|endoftext|>",  "<|im_start|>",  "<|im_end|>",
                                 "<think>",        "</think>",      "<|vision_start|>",
                                 "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"};
    for (std::size_t i = 0; i < specials.size(); ++i) {
        Json tok = {{"id", static_cast<int>(256 + i)},
                    {"content", specials[i]},
                    {"special", true},
                    {"single_word", false},
                    {"lstrip", false},
                    {"rstrip", false},
                    {"normalized", false}};
        if (i < 8) { added.push_back(tok); }
        decoder[std::to_string(256 + i)] = std::move(tok);
    }
    add_resource("tokenizer.json",
                 Json{{"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}},
                      {"added_tokens", added}}
                     .dump());
    add_resource("tokenizer_config.json", Json{{"added_tokens_decoder", decoder}}.dump());
    add_resource("generation_config.json", Json{{"eos_token_id", {256, 258}}}.dump());
    add_resource("chat_template.jinja", "synthetic exl3 test template");
    file.root["files"] =
        Json::array({{{"path", nullptr}, {"payload_bytes", file.payload.size()}}});
    file.write();

    {
        artifact::Reader reader(file.entry);
        ninfer::models::LoadOptions opts;
        opts.speculative = ninfer::SpeculativeBackend::Mtp;
        auto plan        = qwen::plan_load(reader, opts);
        auto model       = qwen::materialize_model(std::move(plan), dev);
        {
            ninfer::models::qwen3_5::execution::Parameters params(*model);

            // Verify layer 0 (FullAttention + Dense FFN).
            const auto& blk0 = params.text.layers.at(0);
            const auto* a0   = std::get_if<AttentionParameters>(&blk0.mixer);
            check(a0 != nullptr && std::holds_alternative<SeparateAttentionProjection>(a0->projection),
                  "Layer 0 FullAttention bound as SeparateAttentionProjection");
            check(blk0.projection_prefetch.next_weight_prefetch_bytes ==
                          static_cast<std::size_t>(attn_q_geom.code_bytes) &&
                      blk0.projection_prefetch.next_weight_prefetch_bytes > 0,
                  "Layer 0 EXL3 prefetch uses Exl3Trellis code_bytes");
            const auto* d0 = std::get_if<DenseParameters>(&blk0.ffn);
            check(d0 != nullptr && d0->up.has_value() && !rotated(d0->gate_up.hadamard_signs) &&
                      !rotated(d0->up->hadamard_signs) && !rotated(d0->down.hadamard_signs),
                  "Layer 0 EXL3 Dense FFN bound with separate gate/up and empty hadamard_signs");

            // Verify layer 1 (GDN + Dense FFN).
            const auto& blk1 = params.text.layers.at(1);
            const auto* g1   = std::get_if<GdnParameters>(&blk1.mixer);
            check(g1 != nullptr && std::holds_alternative<SeparateGdnProjection>(g1->projection),
                  "Layer 1 GDN bound as SeparateGdnProjection");
            check(blk1.projection_prefetch.next_weight_prefetch_bytes ==
                          static_cast<std::size_t>(gdn_q_geom.code_bytes) &&
                      blk1.projection_prefetch.next_weight_prefetch_bytes > 0,
                  "Layer 1 EXL3 prefetch uses Exl3Trellis code_bytes");
            const auto* d1 = std::get_if<DenseParameters>(&blk1.ffn);
            check(d1 != nullptr && d1->up.has_value(), "Layer 1 EXL3 Dense FFN bound separately");

            // Verify MTP binding.
            check(params.mtp.has_value(), "MTP parameters present");
            if (params.mtp) {
                check(params.mtp->projection.packed.weight.qdata == nullptr &&
                          params.mtp->projection.rows.has_value(),
                      "MTP EXL3 attention bound as unpacked rows");
                const auto* dm = std::get_if<DenseParameters>(&params.mtp->ffn);
                check(dm != nullptr && dm->up.has_value(), "MTP EXL3 Dense FFN bound separately");
            }

            // Verify EXL3 Graph warmup across decode (1), verify (4), and prefill (128).
            const std::array<std::int32_t, 3> widths{1, 4, 128};
            const auto summary =
                ninfer::models::qwen3_5::execution::warmup_exl3_parameters(params, widths, &dev, true);
            check(summary.warmed_weights == 26,
                  "warmup_exl3_parameters discovered all 26 unique EXL3 weights (got " +
                      std::to_string(summary.warmed_weights) + ")");
            check(summary.unique_shapes > 0 && summary.unique_shapes <= 26 * 3,
                  "warmup_exl3_parameters deduplicated launch plan shapes (got " +
                      std::to_string(summary.unique_shapes) + ")");
        }
    }
}

void test_ffn_wiring(DeviceContext& dev) {
    constexpr std::int32_t kHidden = 256;
    constexpr std::int32_t kInter  = 256;
    Exl3Fixture gate(kInter, kHidden, 8, 201);
    Exl3Fixture up(kInter, kHidden, 6, 202);
    Exl3Fixture down(kHidden, kInter, 8, 203);

    DenseParameters dense;
    dense.gate_up               = gate.linear;
    dense.up                    = up.linear;
    dense.down                  = down.linear;
    dense.verify_gate_up_policy = LinearPolicy::A16Only;
    FfnParameters params        = dense;

    check(ffn_input_signs(params) == nullptr, "EXL3 FFN has no hadamard_signs");

    for (const std::int32_t t : {1, 4, 65}) {
        ninfer::ops::linear_warmup(gate.linear.weight, t, false);
        ninfer::ops::linear_warmup(up.linear.weight, t, false);
        ninfer::ops::linear_add_warmup(down.linear.weight, t, false);
    }

    for (const bool mtp : {false, true}) {
        const std::size_t planned = ffn_workspace_bytes(params, 1, 65, mtp, false, false);
        check(planned > 0, "EXL3 FFN workspace plan is positive");
        WorkspaceArena arena(planned);
        for (const std::int32_t t : {1, 4, 65}) {
            const auto x_bits   = make_bf16_pattern(static_cast<std::size_t>(kHidden) * t, 300 + t);
            const auto res_bits = make_bf16_pattern(static_cast<std::size_t>(kHidden) * t, 400 + t);
            DeviceBuffer x_buf(x_bits.size() * 2);
            DeviceBuffer res_buf(res_bits.size() * 2);
            x_buf.copy_from_host(x_bits.data(), x_buf.bytes);
            res_buf.copy_from_host(res_bits.data(), res_buf.bytes);

            Tensor x_t(x_buf.p, DType::BF16, {kHidden, t});
            Tensor res_t(res_buf.p, DType::BF16, {kHidden, t});
            arena.reset();
            arena.reset_peak();
            ffn(x_t, params, res_t, {}, arena, dev.stream, mtp, false);
            dev.synchronize();

            check(arena.peak_used() <= planned,
                  "EXL3 FFN peak_used <= planned at T=" + std::to_string(t) +
                      (mtp ? " (mtp)" : " (text)"));

            const auto x_d    = bf16_to_fp64(x_bits);
            const auto res_d  = bf16_to_fp64(res_bits);
            const auto g_d    = cpu_matmul_fp64(gate.packed.dequant, kInter, kHidden, x_d, t);
            const auto u_d    = cpu_matmul_fp64(up.packed.dequant, kInter, kHidden, x_d, t);
            std::vector<double> act_d(g_d.size());
            for (std::size_t i = 0; i < g_d.size(); ++i) { act_d[i] = silu_fp64(g_d[i]) * u_d[i]; }
            auto expected = cpu_matmul_fp64(down.packed.dequant, kHidden, kInter, act_d, t);
            for (std::size_t i = 0; i < expected.size(); ++i) { expected[i] += res_d[i]; }

            check_rel_l2(download_bf16(res_buf, expected.size()), expected, 1.5e-2,
                         "EXL3 FFN T=" + std::to_string(t) + (mtp ? " mtp" : " text"));
        }
    }
}

void test_attention_projection_wiring(DeviceContext& dev) {
    constexpr std::int32_t kHidden = 256;
    constexpr std::int32_t kQ      = 256;
    constexpr std::int32_t kK      = 128;
    Exl3Fixture q_fx(kQ, kHidden, 8, 501);
    Exl3Fixture k_fx(kK, kHidden, 6, 502);
    Exl3Fixture g_fx(kQ, kHidden, 8, 503);
    Exl3Fixture v_fx(kK, kHidden, 7, 504);

    AttentionParameters attn;
    attn.projection =
        SeparateAttentionProjection{q_fx.linear, k_fx.linear, g_fx.linear, v_fx.linear, Tensor{}};
    check(!rotated(projection_signs(attn.projection)),
          "EXL3 SeparateAttentionProjection has empty hadamard_signs");

    const std::size_t planned = attention_projection_workspace_bytes(attn, 1, 16);
    WorkspaceArena arena(std::max<std::size_t>(planned, 256));

    for (const std::int32_t t : {1, 4, 16}) {
        const auto x_bits = make_bf16_pattern(static_cast<std::size_t>(kHidden) * t, 550 + t);
        DeviceBuffer x_buf(x_bits.size() * 2);
        DeviceBuffer q_buf(static_cast<std::size_t>(kQ) * t * 2);
        DeviceBuffer g_buf(static_cast<std::size_t>(kQ) * t * 2);
        DeviceBuffer k_buf(static_cast<std::size_t>(kK) * t * 2);
        DeviceBuffer v_buf(static_cast<std::size_t>(kK) * t * 2);
        x_buf.copy_from_host(x_bits.data(), x_buf.bytes);

        Tensor x_t(x_buf.p, DType::BF16, {kHidden, t});
        Tensor q_t(q_buf.p, DType::BF16, {kQ, t});
        Tensor g_t(g_buf.p, DType::BF16, {kQ, t});
        Tensor k_t(k_buf.p, DType::BF16, {kK, t});
        Tensor v_t(v_buf.p, DType::BF16, {kK, t});

        arena.reset();
        arena.reset_peak();
        attention_projection(x_t, attn, q_t, g_t, k_t, v_t, arena, dev.stream);
        dev.synchronize();

        check(arena.peak_used() <= planned,
              "EXL3 attention_projection peak_used <= planned at T=" + std::to_string(t));

        const auto x_d = bf16_to_fp64(x_bits);
        check_rel_l2(download_bf16(q_buf, static_cast<std::size_t>(kQ) * t),
                     cpu_matmul_fp64(q_fx.packed.dequant, kQ, kHidden, x_d, t), 1.0e-2,
                     "EXL3 attn Q T=" + std::to_string(t));
        check_rel_l2(download_bf16(g_buf, static_cast<std::size_t>(kQ) * t),
                     cpu_matmul_fp64(g_fx.packed.dequant, kQ, kHidden, x_d, t), 1.0e-2,
                     "EXL3 attn Gate T=" + std::to_string(t));
        check_rel_l2(download_bf16(k_buf, static_cast<std::size_t>(kK) * t),
                     cpu_matmul_fp64(k_fx.packed.dequant, kK, kHidden, x_d, t), 1.0e-2,
                     "EXL3 attn K T=" + std::to_string(t));
        check_rel_l2(download_bf16(v_buf, static_cast<std::size_t>(kK) * t),
                     cpu_matmul_fp64(v_fx.packed.dequant, kK, kHidden, x_d, t), 1.0e-2,
                     "EXL3 attn V T=" + std::to_string(t));
    }
}

void test_gdn_projection_wiring(DeviceContext& dev) {
    // Registered split conv channel profile: (2048, 2048, 4096) over C=8192 with K=256.
    constexpr std::int32_t kHidden = 256;
    constexpr std::int32_t kQ      = 2048;
    constexpr std::int32_t kK      = 2048;
    constexpr std::int32_t kV      = 4096;
    constexpr std::int32_t kC      = kQ + kK + kV;

    Exl3Fixture q_fx(kQ, kHidden, 8, 601);
    Exl3Fixture k_fx(kK, kHidden, 8, 602);
    Exl3Fixture v_fx(kV, kHidden, 8, 603);
    Exl3Fixture z_fx(kV, kHidden, 6, 604);

    const auto conv_w_bits = make_bf16_pattern(static_cast<std::size_t>(kC) * 4, 605, 0.25F);
    DeviceBuffer conv_w_buf(conv_w_bits.size() * 2);
    conv_w_buf.copy_from_host(conv_w_bits.data(), conv_w_buf.bytes);

    GdnParameters gdn;
    gdn.projection =
        SeparateGdnProjection{q_fx.linear, k_fx.linear, v_fx.linear, z_fx.linear, Tensor{}};
    gdn.convolution = Tensor(conv_w_buf.p, DType::BF16, {kC, 4});

    GdnConfig cfg{};
    cfg.linear_num_key_heads   = 16;
    cfg.linear_key_head_dim    = 128;
    cfg.linear_num_value_heads = 32;
    cfg.linear_value_head_dim  = 128;

    check(!rotated(projection_signs(gdn.projection)),
          "EXL3 SeparateGdnProjection has empty hadamard_signs");

    // 1. Prefill projection at T=1 (zero-copy slice) and T=4 (staging + cudaMemcpy2DAsync).
    const std::size_t prefill_plan = gdn_projection_workspace_bytes(gdn, 1, 4);
    WorkspaceArena prefill_arena(std::max<std::size_t>(prefill_plan, 256));
    for (const std::int32_t t : {1, 4}) {
        const auto x_bits = make_bf16_pattern(static_cast<std::size_t>(kHidden) * t, 610 + t);
        DeviceBuffer x_buf(x_bits.size() * 2);
        DeviceBuffer qkv_buf(static_cast<std::size_t>(kC) * t * 2);
        DeviceBuffer z_buf(static_cast<std::size_t>(kV) * t * 2);
        x_buf.copy_from_host(x_bits.data(), x_buf.bytes);

        Tensor x_t(x_buf.p, DType::BF16, {kHidden, t});
        Tensor qkv_t(qkv_buf.p, DType::BF16, {kC, t});
        Tensor z_t(z_buf.p, DType::BF16, {kV, t});
        prefill_arena.reset();
        prefill_arena.reset_peak();
        gdn_projection(x_t, gdn, qkv_t, z_t, prefill_arena, dev.stream);
        dev.synchronize();

        check(prefill_arena.peak_used() <= prefill_plan,
              "EXL3 gdn_projection peak_used <= planned at T=" + std::to_string(t));

        const auto x_d    = bf16_to_fp64(x_bits);
        const auto q_exp  = cpu_matmul_fp64(q_fx.packed.dequant, kQ, kHidden, x_d, t);
        const auto k_exp  = cpu_matmul_fp64(k_fx.packed.dequant, kK, kHidden, x_d, t);
        const auto v_exp  = cpu_matmul_fp64(v_fx.packed.dequant, kV, kHidden, x_d, t);
        const auto z_exp  = cpu_matmul_fp64(z_fx.packed.dequant, kV, kHidden, x_d, t);
        std::vector<double> qkv_exp(static_cast<std::size_t>(kC) * t, 0.0);
        for (std::int32_t col = 0; col < t; ++col) {
            std::copy_n(q_exp.data() + static_cast<std::size_t>(col) * kQ, kQ,
                        qkv_exp.data() + static_cast<std::size_t>(col) * kC);
            std::copy_n(k_exp.data() + static_cast<std::size_t>(col) * kK, kK,
                        qkv_exp.data() + static_cast<std::size_t>(col) * kC + kQ);
            std::copy_n(v_exp.data() + static_cast<std::size_t>(col) * kV, kV,
                        qkv_exp.data() + static_cast<std::size_t>(col) * kC + kQ + kK);
        }
        check_rel_l2(download_bf16(qkv_buf, qkv_exp.size()), qkv_exp, 1.0e-2,
                     "EXL3 gdn prefill QKV T=" + std::to_string(t));
        check_rel_l2(download_bf16(z_buf, z_exp.size()), z_exp, 1.0e-2,
                     "EXL3 gdn prefill Z T=" + std::to_string(t));
    }

    // 2. Snapshot (B=2, W=4 with valid_columns={4, 2}) and Record (B=2, W=4 with valid={4, 3}).
    constexpr std::int32_t kB     = 2;
    constexpr std::int32_t kW     = 4;
    constexpr std::int32_t kSlots = 12;
    const auto x_bits      = make_bf16_pattern(static_cast<std::size_t>(kHidden) * kW * kB, 630);
    const auto states_init = make_bf16_pattern(static_cast<std::size_t>(kC) * 3 * kSlots, 631, 0.25F);
    const auto conv_w_d    = bf16_to_fp64(conv_w_bits);
    const auto states_d    = bf16_to_fp64(states_init);

    DeviceBuffer x_buf(x_bits.size() * 2);
    x_buf.copy_from_host(x_bits.data(), x_buf.bytes);

    // Precompute expected pre-conv [C, W, B] in FP64.
    const auto x_d     = bf16_to_fp64(x_bits);
    const auto q_pre   = cpu_matmul_fp64(q_fx.packed.dequant, kQ, kHidden, x_d, kW * kB);
    const auto k_pre   = cpu_matmul_fp64(k_fx.packed.dequant, kK, kHidden, x_d, kW * kB);
    const auto v_pre   = cpu_matmul_fp64(v_fx.packed.dequant, kV, kHidden, x_d, kW * kB);
    const auto z_exp   = cpu_matmul_fp64(z_fx.packed.dequant, kV, kHidden, x_d, kW * kB);
    std::vector<double> proj_exp(static_cast<std::size_t>(kC) * kW * kB, 0.0);
    for (std::int32_t col = 0; col < kW * kB; ++col) {
        std::copy_n(q_pre.data() + static_cast<std::size_t>(col) * kQ, kQ,
                    proj_exp.data() + static_cast<std::size_t>(col) * kC);
        std::copy_n(k_pre.data() + static_cast<std::size_t>(col) * kK, kK,
                    proj_exp.data() + static_cast<std::size_t>(col) * kC + kQ);
        std::copy_n(v_pre.data() + static_cast<std::size_t>(col) * kV, kV,
                    proj_exp.data() + static_cast<std::size_t>(col) * kC + kQ + kK);
    }

    auto eval_conv_oracle = [&](const std::array<std::int32_t, kB>& valid_cols,
                                const std::array<std::int32_t, kB>& init_slots,
                                std::vector<double>& q_out, std::vector<double>& k_out,
                                std::vector<double>& v_out) {
        q_out.assign(static_cast<std::size_t>(kQ) * kW * kB, 0.0);
        k_out.assign(static_cast<std::size_t>(kK) * kW * kB, 0.0);
        v_out.assign(static_cast<std::size_t>(kV) * kW * kB, 0.0);
        for (std::int32_t b = 0; b < kB; ++b) {
            const std::size_t slot_base = static_cast<std::size_t>(init_slots[b]) * kC * 3;
            for (std::int32_t r = 0; r < kC; ++r) {
                double s0      = states_d[slot_base + r];
                double s1      = states_d[slot_base + kC + r];
                double s2      = states_d[slot_base + 2 * kC + r];
                const double w0 = conv_w_d[r];
                const double w1 = conv_w_d[kC + r];
                const double w2 = conv_w_d[2 * kC + r];
                const double w3 = conv_w_d[3 * kC + r];
                for (std::int32_t tok = 0; tok < kW; ++tok) {
                    const std::int32_t col = b * kW + tok;
                    if (tok >= valid_cols[b]) { continue; }
                    const double p = proj_exp[static_cast<std::size_t>(col) * kC + r];
                    const double y = silu_fp64(w0 * s0 + w1 * s1 + w2 * s2 + w3 * p);
                    if (r < kQ) {
                        q_out[static_cast<std::size_t>(col) * kQ + r] = y;
                    } else if (r < kQ + kK) {
                        k_out[static_cast<std::size_t>(col) * kK + (r - kQ)] = y;
                    } else {
                        v_out[static_cast<std::size_t>(col) * kV + (r - kQ - kK)] = y;
                    }
                    s0 = s1;
                    s1 = s2;
                    s2 = p;
                }
            }
        }
    };

    // Snapshot test.
    {
        const std::array<std::int32_t, kB> valid_h{4, 2};
        const std::array<std::int32_t, kB> init_h{0, 1};
        const std::array<std::int32_t, kB> dst_h{2, 6};
        DeviceBuffer states_buf(states_init.size() * 2);
        states_buf.copy_from_host(states_init.data(), states_buf.bytes);
        DeviceBuffer valid_buf(sizeof(valid_h));
        DeviceBuffer init_buf(sizeof(init_h));
        DeviceBuffer dst_buf(sizeof(dst_h));
        valid_buf.copy_from_host(valid_h.data(), valid_buf.bytes);
        init_buf.copy_from_host(init_h.data(), init_buf.bytes);
        dst_buf.copy_from_host(dst_h.data(), dst_buf.bytes);

        DeviceBuffer q_buf(static_cast<std::size_t>(kQ) * kW * kB * 2);
        DeviceBuffer k_buf(static_cast<std::size_t>(kK) * kW * kB * 2);
        DeviceBuffer v_buf(static_cast<std::size_t>(kV) * kW * kB * 2);
        DeviceBuffer z_buf(static_cast<std::size_t>(kV) * kW * kB * 2);

        const std::size_t snap_plan = gdn_snapshot_workspace_bytes(gdn, cfg, kB, 1, kW);
        WorkspaceArena snap_arena(snap_plan);
        Tensor x_t(x_buf.p, DType::BF16, {kHidden, kW, kB});
        Tensor states_t(states_buf.p, DType::BF16, {kC, 3, kSlots});
        Tensor valid_t(valid_buf.p, DType::I32, {kB});
        Tensor init_t(init_buf.p, DType::I32, {kB});
        Tensor dst_t(dst_buf.p, DType::I32, {kB});
        Tensor q_t(q_buf.p, DType::BF16, {kQ, kW, kB});
        Tensor k_t(k_buf.p, DType::BF16, {kK, kW, kB});
        Tensor v_t(v_buf.p, DType::BF16, {kV, kW, kB});
        Tensor z_t(z_buf.p, DType::BF16, {kV, kW, kB});

        snap_arena.reset_peak();
        gdn_projection_snapshot(x_t, gdn, cfg, states_t, valid_t, init_t, dst_t, q_t, k_t, v_t,
                                z_t, snap_arena, dev.stream);
        dev.synchronize();

        check(snap_arena.peak_used() <= snap_plan, "EXL3 gdn_projection_snapshot peak <= planned");

        std::vector<double> q_exp, k_exp, v_exp;
        eval_conv_oracle(valid_h, init_h, q_exp, k_exp, v_exp);
        const auto q_got = download_bf16(q_buf, q_exp.size());
        const auto k_got = download_bf16(k_buf, k_exp.size());
        const auto v_got = download_bf16(v_buf, v_exp.size());
        check_rel_l2(q_got, q_exp, 1.5e-2, "EXL3 gdn snapshot Q");
        check_rel_l2(k_got, k_exp, 1.5e-2, "EXL3 gdn snapshot K");
        check_rel_l2(v_got, v_exp, 1.5e-2, "EXL3 gdn snapshot V");
        check_rel_l2(download_bf16(z_buf, z_exp.size()), z_exp, 1.0e-2, "EXL3 gdn snapshot Z");

        // Verify invalid tail columns (batch 1, tokens 2 and 3) are exact BF16 zero.
        bool tail_zero = true;
        for (std::int32_t tok = 2; tok < kW; ++tok) {
            const std::size_t col = static_cast<std::size_t>(1 * kW + tok);
            for (std::int32_t r = 0; r < kQ; ++r) {
                if (q_got[col * kQ + r] != 0) { tail_zero = false; }
            }
        }
        check(tail_zero, "EXL3 gdn snapshot invalid tail columns are exact zero");
    }

    // Record test (read-only conv_states, writes pre-conv QKV to conv_record).
    {
        const std::array<std::int32_t, kB> valid_h{4, 3};
        const std::array<std::int32_t, kB> init_h{0, 1};
        DeviceBuffer states_buf(states_init.size() * 2);
        states_buf.copy_from_host(states_init.data(), states_buf.bytes);
        DeviceBuffer valid_buf(sizeof(valid_h));
        DeviceBuffer init_buf(sizeof(init_h));
        valid_buf.copy_from_host(valid_h.data(), valid_buf.bytes);
        init_buf.copy_from_host(init_h.data(), init_buf.bytes);

        DeviceBuffer rec_buf(static_cast<std::size_t>(kC) * kW * kB * 2);
        DeviceBuffer q_buf(static_cast<std::size_t>(kQ) * kW * kB * 2);
        DeviceBuffer k_buf(static_cast<std::size_t>(kK) * kW * kB * 2);
        DeviceBuffer v_buf(static_cast<std::size_t>(kV) * kW * kB * 2);
        DeviceBuffer z_buf(static_cast<std::size_t>(kV) * kW * kB * 2);

        const std::size_t rec_plan = gdn_record_workspace_bytes(gdn, cfg, kB, 1, kW);
        WorkspaceArena rec_arena(rec_plan);
        Tensor x_t(x_buf.p, DType::BF16, {kHidden, kW, kB});
        Tensor states_t(states_buf.p, DType::BF16, {kC, 3, kSlots});
        Tensor valid_t(valid_buf.p, DType::I32, {kB});
        Tensor init_t(init_buf.p, DType::I32, {kB});
        Tensor rec_t(rec_buf.p, DType::BF16, {kC, kW, kB});
        Tensor q_t(q_buf.p, DType::BF16, {kQ, kW, kB});
        Tensor k_t(k_buf.p, DType::BF16, {kK, kW, kB});
        Tensor v_t(v_buf.p, DType::BF16, {kV, kW, kB});
        Tensor z_t(z_buf.p, DType::BF16, {kV, kW, kB});

        rec_arena.reset_peak();
        gdn_projection_record(x_t, gdn, cfg, states_t, valid_t, init_t, rec_t, q_t, k_t, v_t, z_t,
                              rec_arena, dev.stream);
        dev.synchronize();

        check(rec_arena.peak_used() <= rec_plan, "EXL3 gdn_projection_record peak <= planned");

        // Verify conv_states was NOT mutated.
        const auto states_after = download_bf16(states_buf, states_init.size());
        check(states_after == states_init, "EXL3 gdn_projection_record does not mutate conv_states");

        std::vector<double> q_exp, k_exp, v_exp;
        eval_conv_oracle(valid_h, init_h, q_exp, k_exp, v_exp);
        check_rel_l2(download_bf16(rec_buf, proj_exp.size()), proj_exp, 1.0e-2,
                     "EXL3 gdn record pre-conv QKV");
        check_rel_l2(download_bf16(q_buf, q_exp.size()), q_exp, 1.5e-2, "EXL3 gdn record Q");
        check_rel_l2(download_bf16(k_buf, k_exp.size()), k_exp, 1.5e-2, "EXL3 gdn record K");
        check_rel_l2(download_bf16(v_buf, v_exp.size()), v_exp, 1.5e-2, "EXL3 gdn record V");
        check_rel_l2(download_bf16(z_buf, z_exp.size()), z_exp, 1.0e-2, "EXL3 gdn record Z");
    }
}

void test_mtp_projection_wiring(DeviceContext& dev) {
    constexpr std::int32_t kHidden = 256;
    constexpr std::int32_t kQ      = 256;
    constexpr std::int32_t kK      = 128;
    Exl3Fixture q_fx(kQ, kHidden, 8, 701);
    Exl3Fixture k_fx(kK, kHidden, 6, 702);
    Exl3Fixture g_fx(kQ, kHidden, 8, 703);
    Exl3Fixture v_fx(kK, kHidden, 7, 704);

    MtpProjectionParameters mtp;
    mtp.rows = std::array<LinearParameters, 4>{q_fx.linear, k_fx.linear, g_fx.linear, v_fx.linear};

    AttentionConfig cfg{};
    cfg.head_dim            = 128;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 1;

    const std::size_t full_plan = mtp_projection_workspace_bytes(mtp, 1, 4);
    const std::size_t kv_plan   = mtp_kv_workspace_bytes(mtp, cfg, 1, 4);
    const std::size_t qg_plan   = mtp_query_gate_workspace_bytes(mtp, cfg, 1, 4);
    WorkspaceArena arena(std::max({full_plan, kv_plan, qg_plan, std::size_t{256}}));

    for (const std::int32_t t : {1, 4}) {
        const auto x_bits = make_bf16_pattern(static_cast<std::size_t>(kHidden) * t, 750 + t);
        const auto x_d    = bf16_to_fp64(x_bits);
        DeviceBuffer x_buf(x_bits.size() * 2);
        DeviceBuffer q_buf(static_cast<std::size_t>(kQ) * t * 2);
        DeviceBuffer g_buf(static_cast<std::size_t>(kQ) * t * 2);
        DeviceBuffer k_buf(static_cast<std::size_t>(kK) * t * 2);
        DeviceBuffer v_buf(static_cast<std::size_t>(kK) * t * 2);
        x_buf.copy_from_host(x_bits.data(), x_buf.bytes);

        Tensor x_t(x_buf.p, DType::BF16, {kHidden, t});
        Tensor q_t(q_buf.p, DType::BF16, {kQ, t});
        Tensor g_t(g_buf.p, DType::BF16, {kQ, t});
        Tensor k_t(k_buf.p, DType::BF16, {kK, t});
        Tensor v_t(v_buf.p, DType::BF16, {kK, t});

        // Full unpacked projection.
        arena.reset();
        arena.reset_peak();
        mtp_projection(x_t, mtp, cfg, q_t, g_t, k_t, v_t, arena, dev.stream);
        dev.synchronize();
        check(arena.peak_used() <= full_plan, "EXL3 mtp_projection peak <= planned");
        check_rel_l2(download_bf16(q_buf, static_cast<std::size_t>(kQ) * t),
                     cpu_matmul_fp64(q_fx.packed.dequant, kQ, kHidden, x_d, t), 1.0e-2,
                     "EXL3 mtp full Q T=" + std::to_string(t));

        // Incremental KV projection (must bypass ops::linear_pair!).
        k_buf.fill(0);
        v_buf.fill(0);
        arena.reset();
        arena.reset_peak();
        mtp_kv_projection(x_t, mtp, cfg, k_t, v_t, arena, dev.stream);
        dev.synchronize();
        check(arena.peak_used() <= kv_plan, "EXL3 mtp_kv_projection peak <= planned");
        check_rel_l2(download_bf16(k_buf, static_cast<std::size_t>(kK) * t),
                     cpu_matmul_fp64(k_fx.packed.dequant, kK, kHidden, x_d, t), 1.0e-2,
                     "EXL3 mtp KV K T=" + std::to_string(t));
        check_rel_l2(download_bf16(v_buf, static_cast<std::size_t>(kK) * t),
                     cpu_matmul_fp64(v_fx.packed.dequant, kK, kHidden, x_d, t), 1.0e-2,
                     "EXL3 mtp KV V T=" + std::to_string(t));

        // Incremental Q/gate projection.
        q_buf.fill(0);
        g_buf.fill(0);
        arena.reset();
        arena.reset_peak();
        mtp_query_gate_projection(x_t, mtp, cfg, q_t, g_t, arena, dev.stream);
        dev.synchronize();
        check(arena.peak_used() <= qg_plan, "EXL3 mtp_query_gate_projection peak <= planned");
        check_rel_l2(download_bf16(g_buf, static_cast<std::size_t>(kQ) * t),
                     cpu_matmul_fp64(g_fx.packed.dequant, kQ, kHidden, x_d, t), 1.0e-2,
                     "EXL3 mtp QG Gate T=" + std::to_string(t));
    }
}

void test_cuda_graph_capture_and_replay(DeviceContext& dev) {
    constexpr std::int32_t kHidden = 256;
    constexpr std::int32_t kInter  = 256;
    constexpr std::int32_t kQ      = 2048;
    constexpr std::int32_t kK      = 2048;
    constexpr std::int32_t kV      = 4096;
    constexpr std::int32_t kC      = kQ + kK + kV;
    constexpr std::int32_t kT      = 4;

    Exl3Fixture attn_q(256, kHidden, 8, 801);
    Exl3Fixture attn_k(128, kHidden, 6, 802);
    Exl3Fixture attn_g(256, kHidden, 8, 803);
    Exl3Fixture attn_v(128, kHidden, 6, 804);
    Exl3Fixture gdn_q(kQ, kHidden, 8, 805);
    Exl3Fixture gdn_k(kK, kHidden, 8, 806);
    Exl3Fixture gdn_v(kV, kHidden, 8, 807);
    Exl3Fixture gdn_z(kV, kHidden, 8, 808);
    Exl3Fixture ffn_gate(kInter, kHidden, 8, 809);
    Exl3Fixture ffn_up(kInter, kHidden, 8, 810);
    Exl3Fixture ffn_down(kHidden, kInter, 8, 811);

    // Pre-warm all EXL3 shapes OUTSIDE CUDA Graph capture.
    for (const Weight* w : {&attn_q.linear.weight, &attn_k.linear.weight, &attn_g.linear.weight,
                            &attn_v.linear.weight, &gdn_q.linear.weight, &gdn_k.linear.weight,
                            &gdn_v.linear.weight, &gdn_z.linear.weight, &ffn_gate.linear.weight,
                            &ffn_up.linear.weight}) {
        ninfer::ops::linear_warmup(*w, 1, false);
        ninfer::ops::linear_warmup(*w, kT, false);
    }
    ninfer::ops::linear_add_warmup(ffn_down.linear.weight, kT, false);

    AttentionParameters attn;
    attn.projection = SeparateAttentionProjection{attn_q.linear, attn_k.linear, attn_g.linear,
                                                  attn_v.linear, Tensor{}};
    const auto conv_w_bits = make_bf16_pattern(static_cast<std::size_t>(kC) * 4, 812, 0.25F);
    DeviceBuffer conv_w_buf(conv_w_bits.size() * 2);
    conv_w_buf.copy_from_host(conv_w_bits.data(), conv_w_buf.bytes);

    GdnParameters gdn;
    gdn.projection = SeparateGdnProjection{gdn_q.linear, gdn_k.linear, gdn_v.linear, gdn_z.linear,
                                           Tensor{}};
    gdn.convolution = Tensor(conv_w_buf.p, DType::BF16, {kC, 4});
    GdnConfig gdn_cfg{};
    gdn_cfg.linear_num_key_heads   = 16;
    gdn_cfg.linear_key_head_dim    = 128;
    gdn_cfg.linear_num_value_heads = 32;
    gdn_cfg.linear_value_head_dim  = 128;

    DenseParameters dense;
    dense.gate_up               = ffn_gate.linear;
    dense.up                    = ffn_up.linear;
    dense.down                  = ffn_down.linear;
    dense.verify_gate_up_policy = LinearPolicy::A16Only;
    FfnParameters ffn_params    = dense;

    MtpProjectionParameters mtp;
    mtp.rows = std::array<LinearParameters, 4>{attn_q.linear, attn_k.linear, attn_g.linear,
                                               attn_v.linear};
    AttentionConfig mtp_cfg{};
    mtp_cfg.head_dim            = 128;
    mtp_cfg.num_attention_heads = 2;
    mtp_cfg.num_key_value_heads = 1;

    const std::size_t arena_bytes = std::max({
        attention_projection_workspace_bytes(attn, 1, kT),
        gdn_snapshot_workspace_bytes(gdn, gdn_cfg, 1, 1, 1),
        gdn_record_workspace_bytes(gdn, gdn_cfg, 1, 1, kT),
        ffn_workspace_bytes(ffn_params, 1, kT, false, true, false),
        mtp_kv_workspace_bytes(mtp, mtp_cfg, 1, kT),
        std::size_t{4096},
    });
    WorkspaceArena arena(arena_bytes);

    const auto x4_bits = make_bf16_pattern(static_cast<std::size_t>(kHidden) * kT, 820);
    const auto x1_bits = make_bf16_pattern(static_cast<std::size_t>(kHidden), 821);
    DeviceBuffer x4_buf(x4_bits.size() * 2);
    DeviceBuffer x1_buf(x1_bits.size() * 2);
    DeviceBuffer res_buf(x4_bits.size() * 2);
    x4_buf.copy_from_host(x4_bits.data(), x4_buf.bytes);
    x1_buf.copy_from_host(x1_bits.data(), x1_buf.bytes);
    res_buf.fill(0);

    DeviceBuffer aq_buf(256ULL * kT * 2);
    DeviceBuffer ag_buf(256ULL * kT * 2);
    DeviceBuffer ak_buf(128ULL * kT * 2);
    DeviceBuffer av_buf(128ULL * kT * 2);
    DeviceBuffer mk_buf(128ULL * kT * 2);
    DeviceBuffer mv_buf(128ULL * kT * 2);

    DeviceBuffer conv_states_buf(static_cast<std::size_t>(kC) * 3 * 4 * 2);
    conv_states_buf.fill(0);
    DeviceBuffer slot0_buf(sizeof(std::int32_t));
    DeviceBuffer slot1_buf(sizeof(std::int32_t));
    const std::int32_t s0 = 0;
    const std::int32_t s1 = 1;
    slot0_buf.copy_from_host(&s0, sizeof(s0));
    slot1_buf.copy_from_host(&s1, sizeof(s1));

    DeviceBuffer gq1_buf(static_cast<std::size_t>(kQ) * 2);
    DeviceBuffer gk1_buf(static_cast<std::size_t>(kK) * 2);
    DeviceBuffer gv1_buf(static_cast<std::size_t>(kV) * 2);
    DeviceBuffer gz1_buf(static_cast<std::size_t>(kV) * 2);

    DeviceBuffer grec_buf(static_cast<std::size_t>(kC) * kT * 2);
    DeviceBuffer gq4_buf(static_cast<std::size_t>(kQ) * kT * 2);
    DeviceBuffer gk4_buf(static_cast<std::size_t>(kK) * kT * 2);
    DeviceBuffer gv4_buf(static_cast<std::size_t>(kV) * kT * 2);
    DeviceBuffer gz4_buf(static_cast<std::size_t>(kV) * kT * 2);

    Tensor x4(x4_buf.p, DType::BF16, {kHidden, kT});
    Tensor x4_3d(x4_buf.p, DType::BF16, {kHidden, kT, 1});
    Tensor x1_3d(x1_buf.p, DType::BF16, {kHidden, 1, 1});
    Tensor res(res_buf.p, DType::BF16, {kHidden, kT});
    Tensor aq(aq_buf.p, DType::BF16, {256, kT});
    Tensor ag(ag_buf.p, DType::BF16, {256, kT});
    Tensor ak(ak_buf.p, DType::BF16, {128, kT});
    Tensor av(av_buf.p, DType::BF16, {128, kT});
    Tensor mk(mk_buf.p, DType::BF16, {128, kT});
    Tensor mv(mv_buf.p, DType::BF16, {128, kT});
    Tensor conv_states(conv_states_buf.p, DType::BF16, {kC, 3, 4});
    Tensor empty_valid;
    Tensor slot0(slot0_buf.p, DType::I32, {1});
    Tensor slot1(slot1_buf.p, DType::I32, {1});
    Tensor gq1(gq1_buf.p, DType::BF16, {kQ, 1, 1});
    Tensor gk1(gk1_buf.p, DType::BF16, {kK, 1, 1});
    Tensor gv1(gv1_buf.p, DType::BF16, {kV, 1, 1});
    Tensor gz1(gz1_buf.p, DType::BF16, {kV, 1, 1});
    Tensor grec(grec_buf.p, DType::BF16, {kC, kT, 1});
    Tensor gq4(gq4_buf.p, DType::BF16, {kQ, kT, 1});
    Tensor gk4(gk4_buf.p, DType::BF16, {kK, kT, 1});
    Tensor gv4(gv4_buf.p, DType::BF16, {kV, kT, 1});
    Tensor gz4(gz4_buf.p, DType::BF16, {kV, kT, 1});

    cudaGraph_t graph      = nullptr;
    cudaGraphExec_t exec   = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(dev.stream, cudaStreamCaptureModeThreadLocal));
    attention_projection(x4, attn, aq, ag, ak, av, arena, dev.stream);
    gdn_projection_snapshot(x1_3d, gdn, gdn_cfg, conv_states, empty_valid, slot0, slot1, gq1, gk1,
                            gv1, gz1, arena, dev.stream);
    gdn_projection_record(x4_3d, gdn, gdn_cfg, conv_states, empty_valid, slot0, grec, gq4, gk4,
                          gv4, gz4, arena, dev.stream);
    ffn(x4, ffn_params, res, {}, arena, dev.stream, false, true);
    mtp_kv_projection(x4, mtp, mtp_cfg, mk, mv, arena, dev.stream);
    CUDA_CHECK(cudaStreamEndCapture(dev.stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Replay twice: first from zero residual, second with fresh zero residual -> bit-identical!
    res_buf.fill(0);
    CUDA_CHECK(cudaGraphLaunch(exec, dev.stream));
    dev.synchronize();
    const auto run1_res = download_bf16(res_buf, x4_bits.size());
    const auto run1_gq4 = download_bf16(gq4_buf, static_cast<std::size_t>(kQ) * kT);

    res_buf.fill(0);
    conv_states_buf.fill(0);
    CUDA_CHECK(cudaGraphLaunch(exec, dev.stream));
    dev.synchronize();
    const auto run2_res = download_bf16(res_buf, x4_bits.size());
    const auto run2_gq4 = download_bf16(gq4_buf, static_cast<std::size_t>(kQ) * kT);

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));

    check(run1_res == run2_res, "EXL3 CUDA Graph FFN replay is bit-identical");
    check(run1_gq4 == run2_gq4, "EXL3 CUDA Graph GDN record replay is bit-identical");
}

int run() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::cout << "SKIP no CUDA device\n";
        return 77;
    }
    DeviceContext dev(0);
    test_hadamard_signs_rejected();
    test_model_parameters_and_warmup(dev);
    test_ffn_wiring(dev);
    test_attention_projection_wiring(dev);
    test_gdn_projection_wiring(dev);
    test_mtp_projection_wiring(dev);
    test_cuda_graph_capture_and_replay(dev);
    std::cout << (failures == 0 ? "OK" : "FAIL")
              << " Qwen3.5 EXL3 non-fused wiring, workspace planning, and CUDA Graph capture\n";
    return failures == 0 ? 0 : 1;
}

} // namespace

NINFER_GUARDED_TEST_MAIN(run)
