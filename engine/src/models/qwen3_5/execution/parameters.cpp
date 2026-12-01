#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/execution/linear.h"
#include "models/qwen3_5/execution/rotation.h"

#include "core/device.h"
#include "core/weight_view.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5::execution {
namespace {

template <class Function>
auto with_context(const std::string& context, Function&& function) {
    try {
        return function();
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(context + ": " + error.what());
    }
}

class Prepare {
public:
    explicit Prepare(const Model& model) : model_(model) {}

    // The integer-activation route is an sm_86 addition: it feeds groupwise-int weights to the s8
    // tensor cores, which Ampere has and which no A16 route uses. It is registered per exact shape
    // rather than per format, because a registered route exists only for the profiles a kernel was
    // written for; any other projection keeps what its Use permits.
    void integer_route(LinearParameters& p, QType format, std::int32_t n, std::int32_t k) const {
#if defined(NINFER_SM8X_COMPAT)
        if (!model_.options().prefill_a8) { return; }
        if (p.policy == ops::LinearPolicy::A16Only && p.weight.qtype == format &&
            p.weight.n == n && p.weight.k == k) {
            // The cuBLAS route is a superset: it admits everything AllowA8Int does and adds the
            // materialise-and-call-cuBLAS path above its width gate, so the resolver still picks
            // the integer mainloop for narrow calls.
            p.policy = model_.options().prefill_cublas ? ops::LinearPolicy::AllowPrefillCublas
                                                       : ops::LinearPolicy::AllowA8Int;
        }
#else
        (void)p; (void)format; (void)n; (void)k;
#endif
    }

    // Split parents reach their Op as a pair rather than a SingleProjectionWeight, so the pair
    // carries the decision. Keyed on both parents' exact shapes, for the same reason.
    void integer_route_pair(ops::ProjectionWeights& projection, QType first_format,
                            std::int32_t first_rows, QType second_format, std::int32_t second_rows,
                            std::int32_t input_rows) const {
#if defined(NINFER_SM8X_COMPAT)
        if (!model_.options().prefill_a8) { return; }
        auto* pair = std::get_if<ops::PairedProjectionWeights>(&projection);
        if (pair == nullptr || pair->policy != ops::LinearPolicy::A16Only) { return; }
        if (pair->first.qtype == first_format && pair->first.n == first_rows &&
            pair->first.k == input_rows && pair->second.qtype == second_format &&
            pair->second.n == second_rows && pair->second.k == input_rows) {
            // The split projections are the separable half of the trade, so they take the cuBLAS
            // policy only when both settings ask for it.
            pair->policy = model_.options().prefill_cublas &&
                                   model_.options().prefill_cublas_projections
                               ? ops::LinearPolicy::AllowPrefillCublas
                               : ops::LinearPolicy::AllowA8Int;
        }
#else
        (void)projection; (void)first_format; (void)first_rows; (void)second_format;
        (void)second_rows; (void)input_rows;
#endif
    }

    LinearParameters linear(WeightId id) const {
        return with_context(model_.weight(id).name,
                            [&] { return ops::prepare_linear_weight(model_.input(id)); });
    }

    LinearParameters linear(WeightUseId id) const {
        return with_context(model_.weight(id.parameter).name,
                            [&] { return ops::prepare_linear_weight(model_.input(id)); });
    }

    // A ternary output or proposal head takes the integer route at decode, verify and draft widths
    // like the text projections (any row count of whole 64-row blocks at the hidden width).
    LinearParameters head(WeightUseId id) const {
        LinearParameters out = rotated_linear(id);
        integer_route(out, QType::T2_G128_FP16, out.weight.n, 5120);
        return out;
    }

    LinearParameters head(WeightId id) const {
        LinearParameters out = rotated_linear(id);
        integer_route(out, QType::T2_G128_FP16, out.weight.n, 5120);
        return out;
    }

    // Sites whose execution rotates the activation of a Hadamard-rotated matrix.
    LinearParameters rotated_linear(WeightId id) const {
        return with_context(model_.weight(id).name,
                            [&] { return ops::prepare_linear_weight(model_.rotated_input(id)); });
    }

    LinearParameters rotated_linear(WeightUseId id) const {
        return with_context(model_.weight(id.parameter).name,
                            [&] { return ops::prepare_linear_weight(model_.rotated_input(id)); });
    }

    Tensor tensor(WeightId id) const {
        const auto& bound = model_.weight(id);
        return with_context(bound.name, [&] {
            const auto& view = bound.view;
            if (view.shape.size() > 4) {
                throw std::invalid_argument("direct parameter exceeds Tensor rank");
            }
            std::array<std::int32_t, 4> axes{1, 1, 1, 1};
            for (std::size_t i = 0; i < view.shape.size(); ++i) {
                const auto extent = view.shape[view.shape.size() - 1 - i];
                if (extent > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
                    throw std::invalid_argument("direct parameter exceeds Tensor extent");
                }
                axes[i] = static_cast<std::int32_t>(extent);
            }
            return weight_tensor(view, {axes[0], axes[1], axes[2], axes[3]});
        });
    }

    static bool gguf(const ops::WeightInput& input) {
        return !input.weight.parts.empty() && input.weight.parts.front().parent != nullptr &&
               is_gguf(input.weight.parts.front().parent->geometry.format);
    }

    static bool exl3(const ops::WeightInput& input) {
        return !input.weight.parts.empty() && input.weight.parts.front().parent != nullptr &&
               is_exl3(input.weight.parts.front().parent->geometry.format);
    }

    template <class TargetVariant>
    static TargetVariant lift_projection(ops::ProjectionWeights&& projection) {
        return std::visit(
            [](auto&& value) -> TargetVariant { return std::forward<decltype(value)>(value); },
            std::move(projection));
    }

    DenseParameters dense(const DenseWeights& w) const {
        const auto gate = model_.rotated_input(w.gate);
        const auto up   = model_.rotated_input(w.up);
        if (exl3(gate) || exl3(up)) {
            return with_context(model_.weight(w.gate).name, [&] {
                DenseParameters out;
                out.gate_up = ops::prepare_linear_weight(gate);
                out.up      = ops::prepare_linear_weight(up);
                out.down    = rotated_linear(w.down);
                if (rotated(out.gate_up.hadamard_signs) || rotated(out.up->hadamard_signs)) {
                    throw std::invalid_argument(
                        "EXL3 separate FFN gate/up cannot carry hadamard_signs");
                }
                out.verify_gate_up_policy = out.gate_up.policy;
                return out;
            });
        }
        if (gguf(gate)) {
            return with_context(model_.weight(w.gate).name, [&] {
                const std::array inputs{gate, up};
                DenseParameters out;
                if (ops::joins(inputs)) {
                    out.gate_up = ops::prepare_linear_swiglu_weight(gate, up);
                } else {
                    out.gate_up = ops::prepare_linear_weight(gate);
                    out.up      = ops::prepare_linear_weight(up);
                }
                out.down                  = rotated_linear(w.down);
                out.verify_gate_up_policy = out.gate_up.policy;
                return out;
            });
        }
        DenseParameters out{with_context(model_.weight(w.gate).name,
                                         [&] {
                                             return ops::prepare_linear_swiglu_weight(gate, up);
                                         }),
                            rotated_linear(w.down)};
        integer_route(out.gate_up, QType::Q4_G64_FP16, 34816, 5120);
        integer_route(out.down, QType::Q5_G64_FP16, 5120, 17408);
        integer_route(out.gate_up, QType::T2_G128_FP16, 34816, 5120);
        integer_route(out.down, QType::T2_G128_FP16, 5120, 17408);
        // --mlp-a8-decode is a separate verify-phase trade from --prefill-a8: it must admit the
        // decode route by this profile's own format/shape, not by whether prefill promotion
        // already ran, so the two flags stay orthogonal as documented.
        out.verify_gate_up_policy = out.gate_up.policy;
#if defined(NINFER_SM8X_COMPAT)
        if (model_.options().mlp_a8_decode && out.gate_up.weight.qtype == QType::Q4_G64_FP16 &&
            out.gate_up.weight.n == 34816 && out.gate_up.weight.k == 5120) {
            out.verify_gate_up_policy = ops::LinearPolicy::AllowA8IntDecode;
        }
#endif
        return out;
    }

    FfnParameters ffn(const BlockWeights& w) const {
        if (const auto* d = std::get_if<DenseWeights>(&w.ffn)) { return dense(*d); }
        const auto& moe = std::get<MoeWeights>(w.ffn);
        if (std::get<MoeConfig>(model_.config().text.ffn).num_experts_per_tok != 8) {
            throw std::invalid_argument("SparseMoe implements top-8 routing");
        }
        std::vector<ops::WeightInput> gate_up, down;
        gate_up.reserve(2 * moe.experts.size());
        down.reserve(moe.experts.size());
        for (const auto& expert : moe.experts) {
            gate_up.push_back(model_.input(expert.gate));
            gate_up.push_back(model_.input(expert.up));
            down.push_back(model_.input(expert.down));
        }
        return with_context(model_.weight(moe.router).name, [&] {
            return ops::prepare_sparse_moe_weights(
                model_.input(moe.router), model_.input(moe.shared_score), gate_up, down,
                model_.input(moe.shared.gate), model_.input(moe.shared.up),
                model_.input(moe.shared.down));
        });
    }

    BlockParameters block(const BlockWeights& w) const {
        BlockParameters out;
        out.input_norm          = tensor(w.input_norm);
        out.post_attention_norm = tensor(w.post_attention_norm);
        out.ffn                 = ffn(w);
        if (const auto* a = std::get_if<AttentionWeights>(&w.mixer)) {
            LinearParameters attention_output = rotated_linear(a->output);
            integer_route(attention_output, QType::Q5_G64_FP16, 5120, 6144);
            integer_route(attention_output, QType::T2_G128_FP16, 5120, 6144);
            const auto q_in = model_.rotated_input(a->query);
            const auto k_in = model_.rotated_input(a->key);
            const auto g_in = model_.rotated_input(a->gate);
            const auto v_in = model_.rotated_input(a->value);
            AttentionProjectionWeights attention_projection;
            if (exl3(q_in) || exl3(k_in) || exl3(g_in) || exl3(v_in)) {
                auto sep = SeparateAttentionProjection{
                    with_context(model_.weight(a->query).name,
                                 [&] { return ops::prepare_linear_weight(q_in); }),
                    with_context(model_.weight(a->key).name,
                                 [&] { return ops::prepare_linear_weight(k_in); }),
                    with_context(model_.weight(a->gate).name,
                                 [&] { return ops::prepare_linear_weight(g_in); }),
                    with_context(model_.weight(a->value).name,
                                 [&] { return ops::prepare_linear_weight(v_in); }),
                    Tensor{},
                };
                if (rotated(sep.query.hadamard_signs) || rotated(sep.key.hadamard_signs) ||
                    rotated(sep.gate.hadamard_signs) || rotated(sep.value.hadamard_signs)) {
                    throw std::invalid_argument(
                        "EXL3 separate attention projection cannot carry hadamard_signs");
                }
                attention_projection = std::move(sep);
            } else {
                ops::ProjectionWeights fused =
                    ops::prepare_attn_input_proj_weights(q_in, k_in, g_in, v_in);
                integer_route_pair(fused, QType::Q4_G64_FP16, 7168, QType::Q5_G64_FP16, 7168, 5120);
                integer_route_pair(fused, QType::T2_G128_FP16, 7168, QType::T2_G128_FP16, 7168,
                                   5120);
                attention_projection =
                    lift_projection<AttentionProjectionWeights>(std::move(fused));
            }
            out.mixer = AttentionParameters{std::move(attention_projection), tensor(a->query_norm),
                                            tensor(a->key_norm), std::move(attention_output)};
            out.projection_prefetch =
                prefetch(std::get<AttentionParameters>(out.mixer).projection, a->query);
        } else {
            const auto& g              = std::get<GdnWeights>(w.mixer);
            LinearParameters gdn_output = rotated_linear(g.output);
            integer_route(gdn_output, QType::Q5_G64_FP16, 5120, 6144);
            integer_route(gdn_output, QType::T2_G128_FP16, 5120, 6144);
            const auto q_in = model_.rotated_input(g.query);
            const auto k_in = model_.rotated_input(g.key);
            const auto v_in = model_.rotated_input(g.value);
            const auto z_in = model_.rotated_input(g.z);
            GdnProjectionWeights gdn_projection;
            if (exl3(q_in) || exl3(k_in) || exl3(v_in) || exl3(z_in)) {
                auto sep = SeparateGdnProjection{
                    with_context(model_.weight(g.query).name,
                                 [&] { return ops::prepare_linear_weight(q_in); }),
                    with_context(model_.weight(g.key).name,
                                 [&] { return ops::prepare_linear_weight(k_in); }),
                    with_context(model_.weight(g.value).name,
                                 [&] { return ops::prepare_linear_weight(v_in); }),
                    with_context(model_.weight(g.z).name,
                                 [&] { return ops::prepare_linear_weight(z_in); }),
                    Tensor{},
                };
                if (rotated(sep.query.hadamard_signs) || rotated(sep.key.hadamard_signs) ||
                    rotated(sep.value.hadamard_signs) || rotated(sep.z.hadamard_signs)) {
                    throw std::invalid_argument(
                        "EXL3 separate GDN projection cannot carry hadamard_signs");
                }
                gdn_projection = std::move(sep);
            } else {
                ops::ProjectionWeights fused =
                    ops::prepare_gdn_input_proj_weights(q_in, k_in, v_in, z_in);
                integer_route_pair(fused, QType::Q4_G64_FP16, 4096, QType::Q5_G64_FP16, 12288,
                                   5120);
                integer_route_pair(fused, QType::T2_G128_FP16, 4096, QType::T2_G128_FP16, 12288,
                                   5120);
                gdn_projection = lift_projection<GdnProjectionWeights>(std::move(fused));
            }
            out.mixer = GdnParameters{
                std::move(gdn_projection),
                ops::prepare_gdn_gating_proj_weights(model_.input(g.a_projection),
                                                         model_.input(g.b_projection)),
                tensor(g.a_log),
                tensor(g.dt_bias),
                tensor(g.convolution),
                tensor(g.norm),
                std::move(gdn_output)};
            out.projection_prefetch =
                prefetch(std::get<GdnParameters>(out.mixer).projection, g.query);
        }
        return out;
    }

    template <class ProjectionVariant>
    ops::SparseMoeHints prefetch(const ProjectionVariant& projection, WeightId query) const {
        const Weight& weight = std::visit(
            [](const auto& p) -> const Weight& {
                using Kind = std::decay_t<decltype(p)>;
                if constexpr (std::is_same_v<Kind, ops::SingleProjectionWeight>) {
                    return p.weight;
                } else if constexpr (std::is_same_v<Kind, ops::PairedProjectionWeights>) {
                    return p.first;
                } else if constexpr (std::is_same_v<Kind, SeparateAttentionProjection> ||
                                     std::is_same_v<Kind, SeparateGdnProjection>) {
                    return p.query.weight;
                } else {
                    return p.parts.front().weight;
                }
            },
            projection);
        const auto& geometry = model_.weight(query).view.parts.front().parent->geometry;
        if (geometry.layout == QuantLayout::Exl3Trellis) {
            return {weight.qdata, static_cast<std::size_t>(geometry.code_bytes)};
        }
        const auto row_bytes = geometry.layout == QuantLayout::Contiguous
                                   ? std::uint64_t(weight.k) * dtype_size(DType::BF16)
                                   : geometry.code_bytes_per_row;
        return {weight.qdata, static_cast<std::size_t>(row_bytes * weight.n)};
    }

    MtpParameters mtp(const MtpWeights& w) const {
        const auto& a = std::get<AttentionWeights>(w.layer.mixer);
        const std::array inputs{model_.input(a.query), model_.input(a.key), model_.input(a.gate),
                                model_.input(a.value)};
        MtpParameters out;
        out.input_projection    = linear(w.input_projection);
        out.embedding_norm      = tensor(w.embedding_norm);
        out.hidden_norm         = tensor(w.hidden_norm);
        out.input_norm          = tensor(w.layer.input_norm);
        out.post_attention_norm = tensor(w.layer.post_attention_norm);
        out.final_norm          = tensor(w.final_norm);
        // A bank whose parts share no contiguous parent -- GGUF parts of different block types, or
        // mixed formats such as Q8 K/V beside BF16 Q/gate -- has no packed form, and the dense
        // rows below serve alone.
        const bool packable = ops::joins(inputs);
        if (!packable && model_.config().text.architecture != Architecture::Qwen3_5) {
            throw std::invalid_argument("MTP attention weights share no contiguous parent");
        }
        if (packable) {
            out.projection.packed = ops::prepare_linear_weight(inputs);
        }
        if (model_.config().text.architecture == Architecture::Qwen3_5) {
            out.projection.rows = {linear(a.query), linear(a.key), linear(a.gate), linear(a.value)};
        }
        out.query_norm  = tensor(a.query_norm);
        out.key_norm    = tensor(a.key_norm);
        out.output      = linear(a.output);
        out.ffn         = ffn(w.layer);
        out.output_head = head(w.output_head_use);
        return out;
    }

    NormParameters norm(const NormWeights& w) const { return {tensor(w.weight), tensor(w.bias)}; }

    std::optional<Tensor> joined_bias(const std::array<WeightId, 3>& ids) const {
        WeightView view;
        std::uint64_t count = 0;
        for (const auto id : ids) {
            const auto& input = model_.weight(id).view;
            count += weight_element_count(input.shape);
            for (const auto& part : input.parts) {
                if (!view.parts.empty() && (view.parts.back().parent != part.parent ||
                                            view.parts.back().end != part.begin)) {
                    return std::nullopt;
                }
                view.parts.push_back(part);
            }
        }
        if (count > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument("Vision bias exceeds Tensor extent");
        }
        view.shape = {count};
        return weight_tensor(view, {static_cast<std::int32_t>(count)});
    }

    VisionParameters vision(const VisionWeights& w) const {
        VisionParameters out;
        out.patch_embedding      = linear(w.patch_embedding);
        out.patch_embedding_bias = tensor(w.patch_embedding_bias);
        out.position_embedding   = tensor(w.position_embedding);
        out.layers.reserve(w.layers.size());
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            out.layers.push_back(with_context("vision/layers/" + std::to_string(i), [&] {
                const auto& layer = w.layers[i];
                const std::array qkv{model_.input(layer.query), model_.input(layer.key),
                                     model_.input(layer.value)};
                const std::array ids{layer.query_bias, layer.key_bias, layer.value_bias};
                const auto bias = joined_bias(ids);
                if (!bias) {
                    throw std::invalid_argument(
                        "Vision QKV bias: this fixed call requires a contiguous bias bank");
                }
                VisionBlockParameters block;
                block.norm1    = norm(layer.norm1);
                block.norm2    = norm(layer.norm2);
                block.qkv_bias = *bias;
                if (!ops::joins(qkv) && (exl3(qkv[0]) || exl3(qkv[1]) || exl3(qkv[2]))) {
                    block.qkv_split = std::array<LinearParameters, 3>{
                        linear(layer.query), linear(layer.key), linear(layer.value)};
                } else {
                    block.qkv = ops::prepare_linear_weight(qkv);
                }
                block.output      = linear(layer.output);
                block.fc1         = linear(layer.fc1);
                block.fc2         = linear(layer.fc2);
                block.output_bias = tensor(layer.output_bias);
                block.fc1_bias    = tensor(layer.fc1_bias);
                block.fc2_bias    = tensor(layer.fc2_bias);
                return block;
            }));
        }
        out.merger_norm     = norm(w.merger_norm);
        out.merger_fc1      = linear(w.merger_fc1);
        out.merger_fc2      = linear(w.merger_fc2);
        out.merger_fc1_bias = tensor(w.merger_fc1_bias);
        out.merger_fc2_bias = tensor(w.merger_fc2_bias);
        return out;
    }

    DynamicConvParameters convolution(const DynamicConvWeights& w) const {
        return {tensor(w.base_kernel), linear(w.kernel_projection)};
    }

    DraftParameters draft(const DraftWeights& w) const {
        DraftParameters out;
        out.feature_projection = linear(w.feature_projection);
        out.context_norm       = tensor(w.context_norm);
        out.final_norm         = tensor(w.final_norm);
        out.output_head        = head(w.output_head_use);
        out.layers.reserve(w.layers.size());
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            out.layers.push_back(with_context(
                std::string(model_.options().speculative_component()) + "/layers/" +
                    std::to_string(i),
                [&] {
                    const auto& layer = w.layers[i];
                    const auto& a     = layer.attention;
                    DraftBlockParameters result;
                    result.input_norm          = tensor(layer.input_norm);
                    result.post_attention_norm = tensor(layer.post_attention_norm);
                    result.query_key_value     = ops::prepare_attn_input_proj_weights(
                        model_.input(a.query), model_.input(a.key), model_.input(a.value));
                    result.context_key   = linear(a.context_key);
                    result.context_value = linear(a.context_value);
                    result.query_norm    = tensor(a.query_norm);
                    result.key_norm      = tensor(a.key_norm);
                    result.output        = linear(a.output);
                    result.mlp           = dense(layer.mlp);
                    if (layer.attention_conv) {
                        result.attention_conv = convolution(*layer.attention_conv);
                    }
                    if (layer.mlp_conv) { result.mlp_conv = convolution(*layer.mlp_conv); }
                    return result;
                }));
        }
        if (w.selector) {
            out.selector = SelectorParameters{linear(w.selector->hidden_projection),
                                              tensor(w.selector->predecessor_codebook),
                                              tensor(w.selector->successor_codebook)};
        }
        return out;
    }

private:
    const Model& model_;
};

} // namespace

Parameters::Parameters(const Model& source) : model(source) {
    const Prepare prepare(model);
    const auto& w        = model.weights();
    text.token_embedding = native_weight(model.weight(w.text.token_embedding).view);
    text.output_head     = prepare.head(w.text.output_head_use);
    if (text.token_embedding.qtype == QType::T2_G128_FP16) {
        // A ternary checkpoint stores its token table rotated by the same hidden-width signs as
        // every 5120-wide input, the output head's among them; the table has no Use of its own.
        if (!rotated(text.output_head.hadamard_signs) ||
            text.output_head.hadamard_signs.ne[0] != text.token_embedding.k) {
            throw std::invalid_argument(
                "a T2 token embedding needs a rotated output head carrying the hidden-width signs");
        }
        text.token_embedding_signs = text.output_head.hadamard_signs;
    }
    text.final_norm      = prepare.tensor(w.text.final_norm);
    text.rank_count = w.text.stages.stages();
    text.stage_begin.clear();
    for (std::size_t stage = 0; stage < w.text.stages.stages(); ++stage) {
        text.stage_begin.push_back(w.text.stages.stage_begin(stage));
    }
    text.layers.reserve(w.text.layers.size());
    for (std::size_t i = 0; i < w.text.layers.size(); ++i) {
        text.layers.push_back(with_context("text/layers/" + std::to_string(i),
                                           [&] { return prepare.block(w.text.layers[i]); }));
        text.layers.back().rank = w.text.stages.placement(static_cast<std::uint32_t>(i)).stage;
    }
    if (w.mtp) {
        mtp = with_context("mtp", [&] { return prepare.mtp(*w.mtp); });
    }
    if (w.vision) {
        vision = with_context("vision", [&] { return prepare.vision(*w.vision); });
    }
    if (w.draft) {
        draft = with_context(std::string(model.options().speculative_component()),
                             [&] { return prepare.draft(*w.draft); });
    }
    if (w.proposal) {
        proposal =
            ProposalParameters{prepare.head(w.proposal->head), std::nullopt, w.proposal->rows};
        if (w.proposal->token_ids) { proposal->token_ids = prepare.tensor(*w.proposal->token_ids); }
    }
}

Exl3WarmupSummary warmup_exl3_parameters(const Parameters& parameters,
                                         std::span<const std::int32_t> widths,
                                         const DeviceContext* device, bool log_routes) {
    Exl3WarmupSummary summary;
    std::vector<std::int32_t> sorted_widths;
    sorted_widths.reserve(widths.size());
    for (const std::int32_t width : widths) {
        if (width > 0) { sorted_widths.push_back(width); }
    }
    std::sort(sorted_widths.begin(), sorted_widths.end());
    sorted_widths.erase(std::unique(sorted_widths.begin(), sorted_widths.end()),
                        sorted_widths.end());
    if (sorted_widths.empty()) { return summary; }

    using ShapeKey =
        std::tuple<std::size_t, std::int32_t, std::int32_t, std::int32_t, std::int32_t, bool>;
    std::set<ShapeKey> warmed_shapes;
    std::set<std::pair<std::size_t, const void*>> seen_weights;

    const auto warm_weight = [&](const Weight& weight, std::size_t rank, bool add_residual) {
        if (!is_exl3(weight.qtype) || weight.qdata == nullptr) { return; }
        if (seen_weights.insert({rank, weight.qdata}).second) { ++summary.warmed_weights; }
        std::optional<DeviceBinding> binding;
        if (device != nullptr && device->size() > 1) {
            binding.emplace(device->rank(rank).device);
        }
        for (const std::int32_t width : sorted_widths) {
            const ShapeKey key{rank, weight.n, weight.k, weight.group, width, add_residual};
            if (!warmed_shapes.insert(key).second) { continue; }
            ++summary.unique_shapes;
            if (add_residual) {
                ops::linear_add_warmup(weight, width, log_routes);
            } else {
                ops::linear_warmup(weight, width, log_routes);
            }
        }
    };

    const auto warm_ffn = [&](const FfnParameters& ffn, std::size_t rank) {
        if (const auto* dense = std::get_if<DenseParameters>(&ffn)) {
            warm_weight(dense->gate_up.weight, rank, false);
            if (dense->up) { warm_weight(dense->up->weight, rank, false); }
            warm_weight(dense->down.weight, rank, true);
        }
    };

    warm_weight(parameters.text.output_head.weight, 0, false);

    for (const BlockParameters& block : parameters.text.layers) {
        if (const auto* attn = std::get_if<AttentionParameters>(&block.mixer)) {
            if (const auto* sep = std::get_if<SeparateAttentionProjection>(&attn->projection)) {
                warm_weight(sep->query.weight, block.rank, false);
                warm_weight(sep->key.weight, block.rank, false);
                warm_weight(sep->gate.weight, block.rank, false);
                warm_weight(sep->value.weight, block.rank, false);
            } else if (const auto* single = std::get_if<LinearParameters>(&attn->projection)) {
                warm_weight(single->weight, block.rank, false);
            }
            warm_weight(attn->output.weight, block.rank, true);
        } else {
            const auto& gdn = std::get<GdnParameters>(block.mixer);
            if (const auto* sep = std::get_if<SeparateGdnProjection>(&gdn.projection)) {
                warm_weight(sep->query.weight, block.rank, false);
                warm_weight(sep->key.weight, block.rank, false);
                warm_weight(sep->value.weight, block.rank, false);
                warm_weight(sep->z.weight, block.rank, false);
            } else if (const auto* single = std::get_if<LinearParameters>(&gdn.projection)) {
                warm_weight(single->weight, block.rank, false);
            }
            warm_weight(gdn.output.weight, block.rank, true);
        }
        warm_ffn(block.ffn, block.rank);
    }

    if (parameters.mtp) {
        const MtpParameters& mtp = *parameters.mtp;
        warm_weight(mtp.input_projection.weight, 0, false);
        if (mtp.projection.packed.weight.qdata != nullptr) {
            warm_weight(mtp.projection.packed.weight, 0, false);
        }
        if (mtp.projection.rows) {
            for (const LinearParameters& row : *mtp.projection.rows) {
                warm_weight(row.weight, 0, false);
            }
        }
        warm_weight(mtp.output.weight, 0, false);
        warm_ffn(mtp.ffn, 0);
        warm_weight(mtp.output_head.weight, 0, false);
    }

    if (parameters.proposal) { warm_weight(parameters.proposal->head.weight, 0, false); }

    if (parameters.draft) {
        const DraftParameters& draft = *parameters.draft;
        warm_weight(draft.feature_projection.weight, 0, false);
        warm_weight(draft.output_head.weight, 0, false);
        for (const DraftBlockParameters& layer : draft.layers) {
            warm_weight(layer.query_key_value.weight, 0, false);
            warm_weight(layer.context_key.weight, 0, false);
            warm_weight(layer.context_value.weight, 0, false);
            warm_weight(layer.output.weight, 0, true);
            warm_weight(layer.mlp.gate_up.weight, 0, false);
            if (layer.mlp.up) { warm_weight(layer.mlp.up->weight, 0, false); }
            warm_weight(layer.mlp.down.weight, 0, true);
        }
        if (draft.selector) { warm_weight(draft.selector->hidden_projection.weight, 0, false); }
    }

    if (log_routes && summary.warmed_weights > 0) {
        std::string widths_text;
        for (std::size_t i = 0; i < sorted_widths.size(); ++i) {
            if (i != 0) { widths_text += ','; }
            widths_text += std::to_string(sorted_widths[i]);
        }
        std::fprintf(stderr,
                     "[EXL3_ROUTE] warmup complete: weights=%zu unique_shapes=%zu widths=[%s]\n",
                     summary.warmed_weights, summary.unique_shapes, widths_text.c_str());
    }
    return summary;
}

} // namespace ninfer::models::qwen3_5::execution
