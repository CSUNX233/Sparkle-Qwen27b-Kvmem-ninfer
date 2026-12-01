#include "models/qwen3_5/execution/gdn.h"
#include "models/qwen3_5/execution/rotation.h"

#include "core/device.h"
#include "core/layout.h"
#include "ninfer/ops/gdn_gating_proj.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/linear.h"
#include "ops/gdn_input_proj/gdn_projected_conv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::models::qwen3_5::execution {

namespace {

std::int32_t projection_input_rows(const ops::ProjectionWeights& projection) {
    if (const auto* single = std::get_if<LinearParameters>(&projection)) {
        return single->weight.k;
    }
    if (const auto* gguf = std::get_if<ops::GgufProjectionWeights>(&projection)) {
        return gguf->parts.front().weight.k;
    }
    if (const auto* exl3 = std::get_if<ops::Exl3ProjectionWeights>(&projection)) {
        return exl3->parts.front().weight.k;
    }
    return std::get<ops::PairedProjectionWeights>(projection).first.k;
}

std::int32_t exl3_qkv_rows(const ops::Exl3ProjectionWeights& exl3) {
    std::int32_t total = 0;
    for (const auto& part : exl3.parts) {
        if (part.output == 0) { total = std::max(total, part.row + part.weight.n); }
    }
    return total;
}

std::size_t exl3_gdn_project_workspace_bytes(const ops::Exl3ProjectionWeights& exl3,
                                             std::int32_t first, std::int32_t last) {
    std::size_t peak = 0;
    for (const auto& part : exl3.parts) {
        const std::size_t linear_ws = ops::linear_workspace_capacity_bytes(
            part.weight.qtype, part.weight.n, part.weight.k, exl3.policy, first, last);
        if (part.output == 0 && last > 1) {
            WorkspaceLayoutBuilder layout;
            (void)layout.alloc(DType::BF16, {part.weight.n, last});
            (void)layout.alloc_bytes(linear_ws);
            peak = std::max(peak, layout.peak_bytes(1));
        } else {
            peak = std::max(peak, linear_ws);
        }
    }
    return peak;
}

void exl3_gdn_project(const Tensor& x_flat, const ops::Exl3ProjectionWeights& exl3, Tensor& qkv,
                      Tensor& z, WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t cols = x_flat.ne[1];
    for (const auto& part : exl3.parts) {
        if (part.output == 1) {
            if (part.row != 0 || part.weight.n != z.ne[0]) {
                throw std::invalid_argument("gdn_projection: EXL3 z part out of bounds");
            }
            auto call = workspace.scope();
            ops::linear(x_flat, part.weight, z, exl3.policy, workspace, stream);
            continue;
        }
        if (part.output != 0 || part.row < 0 || part.row + part.weight.n > qkv.ne[0]) {
            throw std::invalid_argument("gdn_projection: EXL3 qkv part out of bounds");
        }
        if (cols == 1) {
            Tensor dst = qkv.slice(0, part.row, part.weight.n);
            auto call  = workspace.scope();
            ops::linear(x_flat, part.weight, dst, exl3.policy, workspace, stream);
        } else {
            auto call  = workspace.scope();
            Tensor tmp = workspace.alloc(DType::BF16, {part.weight.n, cols});
            {
                auto linear_scope = workspace.scope();
                ops::linear(x_flat, part.weight, tmp, exl3.policy, workspace, stream);
            }
            const std::size_t row_bytes =
                static_cast<std::size_t>(part.weight.n) * sizeof(std::uint16_t);
            const std::size_t dst_pitch =
                static_cast<std::size_t>(qkv.ne[0]) * sizeof(std::uint16_t);
            auto* dst_ptr =
                static_cast<std::byte*>(qkv.data) +
                static_cast<std::size_t>(part.row) * sizeof(std::uint16_t);
            CUDA_CHECK(cudaMemcpy2DAsync(dst_ptr, dst_pitch, tmp.data, row_bytes, row_bytes,
                                         static_cast<std::size_t>(cols), cudaMemcpyDeviceToDevice,
                                         stream));
        }
    }
}

// The native overlap contract takes a disjoint span even for a zero-scratch fused route.
std::size_t snapshot_scratch_bytes(const GdnParameters& parameters, const GdnConfig& config,
                                   std::int32_t batch, std::int32_t first_width,
                                   std::int32_t last_width) {
    std::size_t bytes;
    if (const auto* gguf = std::get_if<ops::GgufProjectionWeights>(&parameters.projection)) {
        bytes = ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(*gguf, batch,
                                                                           first_width, last_width);
    } else if (const auto* exl3 =
                   std::get_if<ops::Exl3ProjectionWeights>(&parameters.projection)) {
        const std::int32_t b        = std::max(batch, 1);
        const std::int32_t qkv_rows = exl3_qkv_rows(*exl3);
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc(DType::BF16, {qkv_rows, b * last_width});
        (void)layout.alloc_bytes(
            exl3_gdn_project_workspace_bytes(*exl3, b * first_width, b * last_width));
        bytes = layout.peak_bytes(1);
    } else if (const auto* pair =
                   std::get_if<ops::PairedProjectionWeights>(&parameters.projection)) {
        bytes = ops::gdn_input_proj_split_conv_snapshot_workspace_capacity_bytes(
            pair->first.qtype, pair->second.qtype, pair->policy, batch, first_width, last_width);
    } else if (const auto& single = std::get<LinearParameters>(parameters.projection);
               single.weight.qtype != QType::Q8_G32_FP16) {
        const auto& w = single.weight;
        bytes         = ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
            w.qtype, w.n, w.k, single.policy, batch, first_width, last_width);
    } else {
        bytes = ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
            static_cast<std::int32_t>(config.key_width()),
            static_cast<std::int32_t>(config.key_width()),
            static_cast<std::int32_t>(config.value_width()), batch, first_width, last_width);
    }
    return std::max(std::size_t{1}, bytes);
}

std::size_t record_scratch_bytes(const GdnParameters& parameters, const GdnConfig& config,
                                 std::int32_t batch, std::int32_t first_width,
                                 std::int32_t last_width) {
    std::size_t bytes;
    if (const auto* gguf = std::get_if<ops::GgufProjectionWeights>(&parameters.projection)) {
        bytes = ops::gdn_input_proj_conv_record_workspace_capacity_bytes(*gguf, batch, first_width,
                                                                         last_width);
    } else if (const auto* exl3 =
                   std::get_if<ops::Exl3ProjectionWeights>(&parameters.projection)) {
        const std::int32_t b = std::max(batch, 1);
        bytes = exl3_gdn_project_workspace_bytes(*exl3, b * first_width, b * last_width);
    } else if (const auto* pair =
                   std::get_if<ops::PairedProjectionWeights>(&parameters.projection)) {
        bytes = ops::gdn_input_proj_split_conv_record_workspace_capacity_bytes(
            pair->first.qtype, pair->second.qtype, pair->policy, batch, first_width, last_width);
    } else if (const auto& single = std::get<LinearParameters>(parameters.projection);
               single.weight.qtype != QType::Q8_G32_FP16) {
        const auto& w = single.weight;
        bytes         = ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
            w.qtype, w.n, w.k, single.policy, batch, first_width, last_width);
    } else {
        bytes = ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
            static_cast<std::int32_t>(config.key_width()),
            static_cast<std::int32_t>(config.key_width()),
            static_cast<std::int32_t>(config.value_width()), batch, first_width, last_width);
    }
    return std::max(std::size_t{1}, bytes);
}

} // namespace

std::size_t gdn_projection_workspace_bytes(const GdnParameters& parameters, std::int32_t first,
                                           std::int32_t last) {
    if (first <= 0 || last < first) {
        throw std::invalid_argument("GDN projection: invalid column interval");
    }
    std::size_t inner;
    if (const auto* single = std::get_if<LinearParameters>(&parameters.projection)) {
        const auto& w = single->weight;
        inner = ops::gdn_input_proj_workspace_capacity_bytes(w.qtype, w.n, w.k, single->policy,
                                                             first, last);
    } else if (const auto* gguf = std::get_if<ops::GgufProjectionWeights>(&parameters.projection)) {
        inner = ops::gdn_input_proj_workspace_capacity_bytes(*gguf, first, last);
    } else if (const auto* exl3 = std::get_if<ops::Exl3ProjectionWeights>(&parameters.projection)) {
        inner = exl3_gdn_project_workspace_bytes(*exl3, first, last);
    } else {
        const auto& pair = std::get<ops::PairedProjectionWeights>(parameters.projection);
        inner            = ops::gdn_input_proj_split_workspace_capacity_bytes(
            pair.first.qtype, pair.first.n, pair.second.qtype, pair.second.n, pair.first.k,
            pair.policy, first, last);
    }
    return rotated_workspace_bytes(projection_signs(parameters.projection),
                                   projection_input_rows(parameters.projection), last, inner);
}

std::size_t gdn_snapshot_workspace_bytes(const GdnParameters& parameters, const GdnConfig& config,
                                         std::int32_t batch, std::int32_t first_width,
                                         std::int32_t last_width) {
    return rotated_workspace_bytes(
        projection_signs(parameters.projection), projection_input_rows(parameters.projection),
        std::max(batch, 1) * last_width,
        snapshot_scratch_bytes(parameters, config, batch, first_width, last_width));
}

std::size_t gdn_record_workspace_bytes(const GdnParameters& parameters, const GdnConfig& config,
                                       std::int32_t batch, std::int32_t first_width,
                                       std::int32_t last_width) {
    return rotated_workspace_bytes(
        projection_signs(parameters.projection), projection_input_rows(parameters.projection),
        std::max(batch, 1) * last_width,
        record_scratch_bytes(parameters, config, batch, first_width, last_width));
}

void gdn_projection(const Tensor& hidden, const GdnParameters& parameters, Tensor& qkv, Tensor& z,
                    WorkspaceArena& workspace, cudaStream_t stream, InputBasis basis) {
    auto scope = workspace.scope();
    const Tensor x =
        rotated_input(hidden, projection_signs(parameters.projection), workspace, stream, basis);
    if (const auto* gguf = std::get_if<ops::GgufProjectionWeights>(&parameters.projection)) {
        ops::gdn_input_proj(x, *gguf, qkv, z, workspace, stream);
    } else if (const auto* exl3 =
                   std::get_if<ops::Exl3ProjectionWeights>(&parameters.projection)) {
        exl3_gdn_project(x, *exl3, qkv, z, workspace, stream);
    } else if (const auto* pair =
                   std::get_if<ops::PairedProjectionWeights>(&parameters.projection)) {
        ops::gdn_input_proj(x, pair->first, pair->second, qkv, z, pair->policy, workspace, stream);
    } else {
        const auto& single = std::get<LinearParameters>(parameters.projection);
        ops::gdn_input_proj(x, single.weight, qkv, z, single.policy, workspace, stream);
    }
}

InputBasis gdn_norm_control(const Tensor& residual, const Tensor& norm, float epsilon,
                            const GdnParameters& parameters, Tensor& hidden, Tensor& g,
                            Tensor& beta, WorkspaceArena& workspace,
                            DeviceExecutionView execution) {
    const Tensor& signs = projection_signs(parameters.projection);
    if (const auto* pair = std::get_if<ops::PairedProjectionWeights>(&parameters.control)) {
        if (rotated(signs)) {
            ops::gdn_norm_gating_proj_rotated(residual, norm, epsilon, pair->first, pair->second,
                                              parameters.a_log, parameters.dt_bias, signs,
                                              workspace, hidden, g, beta, execution);
            return InputBasis::Rotated;
        }
        ops::gdn_norm_gating_proj(residual, norm, epsilon, pair->first, pair->second,
                                  parameters.a_log, parameters.dt_bias, workspace, hidden, g, beta,
                                  execution);
    } else {
        const auto& single = std::get<LinearParameters>(parameters.control);
        ops::gdn_norm_gating_proj(residual, norm, epsilon, single.weight, parameters.a_log,
                                  parameters.dt_bias, workspace, hidden, g, beta, execution);
    }
    return InputBasis::Primal;
}

void gdn_projection_snapshot(const Tensor& hidden, const GdnParameters& parameters,
                             const GdnConfig& config, Tensor& conv_states,
                             const Tensor& valid_columns, const Tensor& initial_slots,
                             const Tensor& destination_slots, Tensor& query, Tensor& key,
                             Tensor& value, Tensor& z, WorkspaceArena& workspace,
                             cudaStream_t stream, InputBasis basis) {
    auto scope = workspace.scope();
    const Tensor x =
        rotated_input(hidden, projection_signs(parameters.projection), workspace, stream, basis);
    WorkspaceArena scratch(workspace.alloc_bytes(
        snapshot_scratch_bytes(parameters, config, hidden.ne[2], hidden.ne[1], hidden.ne[1])));
    if (const auto* gguf = std::get_if<ops::GgufProjectionWeights>(&parameters.projection)) {
        ops::gdn_input_proj_conv_snapshot(x, *gguf, parameters.convolution, conv_states,
                                          valid_columns, initial_slots, destination_slots, query,
                                          key, value, z, scratch, stream);
    } else if (const auto* exl3 =
                   std::get_if<ops::Exl3ProjectionWeights>(&parameters.projection)) {
        const std::int32_t width     = x.ne[1];
        const std::int32_t batch     = x.ne[2];
        const std::int32_t aggregate = width * batch;
        const std::int32_t qkv_rows  = exl3_qkv_rows(*exl3);
        Tensor projected             = scratch.alloc(DType::BF16, {qkv_rows, width, batch});
        Tensor x_flat                = x.view({x.ne[0], aggregate});
        Tensor projected_flat        = projected.view({qkv_rows, aggregate});
        Tensor z_flat                = z.view({z.ne[0], aggregate});
        exl3_gdn_project(x_flat, *exl3, projected_flat, z_flat, scratch, stream);
        ops::detail::gdn_projected_conv_snapshot_launch(
            projected, parameters.convolution, conv_states, valid_columns, initial_slots,
            destination_slots, query, key, value, stream);
    } else if (const auto* pair =
                   std::get_if<ops::PairedProjectionWeights>(&parameters.projection)) {
        ops::gdn_input_proj_conv_snapshot(
            x, pair->first, pair->second, parameters.convolution, conv_states, valid_columns,
            initial_slots, destination_slots, query, key, value, z, pair->policy, scratch, stream);
    } else {
        const auto& single = std::get<LinearParameters>(parameters.projection);
        ops::gdn_input_proj_conv_snapshot(x, single.weight, parameters.convolution, conv_states,
                                          valid_columns, initial_slots, destination_slots, query,
                                          key, value, z, single.policy, scratch, stream);
    }
}

void gdn_projection_record(const Tensor& hidden, const GdnParameters& parameters,
                           const GdnConfig& config, const Tensor& conv_states,
                           const Tensor& valid_columns, const Tensor& initial_slots,
                           Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value,
                           Tensor& z, WorkspaceArena& workspace, cudaStream_t stream,
                           InputBasis basis) {
    auto scope = workspace.scope();
    const Tensor x =
        rotated_input(hidden, projection_signs(parameters.projection), workspace, stream, basis);
    WorkspaceArena scratch(workspace.alloc_bytes(
        record_scratch_bytes(parameters, config, hidden.ne[2], hidden.ne[1], hidden.ne[1])));
    if (const auto* gguf = std::get_if<ops::GgufProjectionWeights>(&parameters.projection)) {
        ops::gdn_input_proj_conv_record(x, *gguf, parameters.convolution, conv_states,
                                        valid_columns, initial_slots, conv_record, query, key,
                                        value, z, scratch, stream);
    } else if (const auto* exl3 =
                   std::get_if<ops::Exl3ProjectionWeights>(&parameters.projection)) {
        const std::int32_t width     = x.ne[1];
        const std::int32_t batch     = x.ne[2];
        const std::int32_t aggregate = width * batch;
        Tensor x_flat                = x.view({x.ne[0], aggregate});
        Tensor record_flat           = conv_record.view({conv_record.ne[0], aggregate});
        Tensor z_flat                = z.view({z.ne[0], aggregate});
        exl3_gdn_project(x_flat, *exl3, record_flat, z_flat, scratch, stream);
        ops::detail::gdn_projected_conv_record_launch(
            conv_record, parameters.convolution, conv_states, valid_columns, initial_slots,
            query, key, value, stream);
    } else if (const auto* pair =
                   std::get_if<ops::PairedProjectionWeights>(&parameters.projection)) {
        ops::gdn_input_proj_conv_record(x, pair->first, pair->second, parameters.convolution,
                                        conv_states, valid_columns, initial_slots, conv_record,
                                        query, key, value, z, pair->policy, scratch, stream);
    } else {
        const auto& single = std::get<LinearParameters>(parameters.projection);
        ops::gdn_input_proj_conv_record(x, single.weight, parameters.convolution, conv_states,
                                        valid_columns, initial_slots, conv_record, query, key,
                                        value, z, single.policy, scratch, stream);
    }
}

} // namespace ninfer::models::qwen3_5::execution
