#include "models/qwen3_5/execution/exl3_warmup.h"

#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_add.h"

#include <algorithm>
#include <cstdio>
#include <set>
#include <tuple>
#include <variant>
#include <vector>

namespace ninfer::models::qwen3_5::execution {
namespace {

using ShapeKey = std::tuple<std::int32_t, std::int32_t, std::int32_t, bool>;

class WarmupVisitor {
public:
    WarmupVisitor(std::span<const std::int32_t> widths, bool log_summary)
        : widths_(widths), log_summary_(log_summary) {
        summary_.width_count = widths_.size();
    }

    void visit_weight(const Weight& w, bool add_residual) {
        if (!is_exl3(w.qtype)) { return; }
        ++summary_.weights_warmed;
        const ShapeKey key{w.n, w.k, w.group, add_residual};
        if (!seen_.insert(key).second) { return; }
        ++summary_.unique_shapes;
        for (const std::int32_t tokens : widths_) {
            if (add_residual) {
                ops::linear_add_warmup(w, tokens, log_summary_);
            } else {
                ops::linear_warmup(w, tokens, log_summary_);
            }
        }
    }

    void visit_projection(const ops::ProjectionWeights& projection) {
        std::visit(
            [&](const auto& proj) {
                using Kind = std::decay_t<decltype(proj)>;
                if constexpr (std::is_same_v<Kind, ops::SingleProjectionWeight>) {
                    visit_weight(proj.weight, /*add_residual=*/false);
                } else if constexpr (std::is_same_v<Kind, ops::PairedProjectionWeights>) {
                    visit_weight(proj.first, /*add_residual=*/false);
                    visit_weight(proj.second, /*add_residual=*/false);
                } else {
                    for (const auto& part : proj.parts) {
                        visit_weight(part.weight, /*add_residual=*/false);
                    }
                }
            },
            projection);
    }

    void visit_ffn(const FfnParameters& ffn, bool mtp) {
        const auto* dense = std::get_if<DenseParameters>(&ffn);
        if (dense == nullptr) { return; }
        visit_weight(dense->gate_up.weight, /*add_residual=*/false);
        if (dense->up) { visit_weight(dense->up->weight, /*add_residual=*/false); }
        visit_weight(dense->down.weight, /*add_residual=*/!mtp || is_exl3(dense->down.weight.qtype));
    }

    [[nodiscard]] const Exl3WarmupSummary& summary() const noexcept { return summary_; }

private:
    std::span<const std::int32_t> widths_;
    bool log_summary_ = false;
    std::set<ShapeKey> seen_;
    Exl3WarmupSummary summary_{};
};

} // namespace

Exl3WarmupSummary warmup_exl3_weights(const Parameters& parameters,
                                      std::span<const std::int32_t> widths,
                                      bool log_summary) {
    std::vector<std::int32_t> unique_widths;
    unique_widths.reserve(widths.size());
    for (const std::int32_t w : widths) {
        if (w > 0) { unique_widths.push_back(w); }
    }
    std::sort(unique_widths.begin(), unique_widths.end());
    unique_widths.erase(std::unique(unique_widths.begin(), unique_widths.end()),
                        unique_widths.end());

    WarmupVisitor visitor(unique_widths, log_summary);
    for (const BlockParameters& layer : parameters.text.layers) {
        if (const auto* attn = std::get_if<AttentionParameters>(&layer.mixer)) {
            visitor.visit_projection(attn->projection);
            visitor.visit_weight(attn->output.weight, /*add_residual=*/true);
        } else {
            const auto& gdn = std::get<GdnParameters>(layer.mixer);
            visitor.visit_projection(gdn.projection);
            visitor.visit_projection(gdn.control);
            visitor.visit_weight(gdn.output.weight, /*add_residual=*/true);
        }
        visitor.visit_ffn(layer.ffn, /*mtp=*/false);
    }
    visitor.visit_weight(parameters.text.output_head.weight, /*add_residual=*/false);

    if (parameters.mtp) {
        const auto& mtp = *parameters.mtp;
        visitor.visit_weight(mtp.input_projection.weight, /*add_residual=*/false);
        visitor.visit_weight(mtp.projection.packed.weight, /*add_residual=*/false);
        if (mtp.projection.rows) {
            for (const auto& r : *mtp.projection.rows) {
                visitor.visit_weight(r.weight, /*add_residual=*/false);
            }
        }
        visitor.visit_weight(mtp.output.weight, /*add_residual=*/true);
        visitor.visit_ffn(mtp.ffn, /*mtp=*/true);
        visitor.visit_weight(mtp.output_head.weight, /*add_residual=*/false);
    }
    if (parameters.proposal) {
        visitor.visit_weight(parameters.proposal->head.weight, /*add_residual=*/false);
    }
    if (parameters.draft) {
        const auto& draft = *parameters.draft;
        visitor.visit_weight(draft.feature_projection.weight, /*add_residual=*/false);
        for (const auto& layer : draft.layers) {
            visitor.visit_weight(layer.query_key_value.weight, /*add_residual=*/false);
            visitor.visit_weight(layer.context_key.weight, /*add_residual=*/false);
            visitor.visit_weight(layer.context_value.weight, /*add_residual=*/false);
            visitor.visit_weight(layer.output.weight, /*add_residual=*/true);
            visitor.visit_weight(layer.mlp.gate_up.weight, /*add_residual=*/false);
            if (layer.mlp.up) { visitor.visit_weight(layer.mlp.up->weight, /*add_residual=*/false); }
            visitor.visit_weight(layer.mlp.down.weight, /*add_residual=*/true);
            if (layer.attention_conv) {
                visitor.visit_weight(layer.attention_conv->kernel_projection.weight,
                                     /*add_residual=*/false);
            }
            if (layer.mlp_conv) {
                visitor.visit_weight(layer.mlp_conv->kernel_projection.weight,
                                     /*add_residual=*/false);
            }
        }
        if (draft.selector) {
            visitor.visit_weight(draft.selector->hidden_projection.weight, /*add_residual=*/false);
        }
        visitor.visit_weight(draft.output_head.weight, /*add_residual=*/false);
    }

    const Exl3WarmupSummary summary = visitor.summary();
    if (log_summary && summary.weights_warmed > 0) {
        std::fprintf(stderr,
                     "[ninfer] exl3 warmup: locked %zu EXL3 weights (%zu unique shapes x %zu widths)\n",
                     summary.weights_warmed, summary.unique_shapes, summary.width_count);
    }
    return summary;
}

} // namespace ninfer::models::qwen3_5::execution
