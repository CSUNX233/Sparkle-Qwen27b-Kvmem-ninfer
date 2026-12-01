#include "models/qwen3_5/execution/gdn.h"
#include "models/qwen3_5/execution/rotation.h"

#include "core/device.h"
#include "core/layout.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/gdn_gating_proj.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/linear.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace ninfer::models::qwen3_5::execution {

namespace {

std::int32_t projection_input_rows(const GdnProjectionWeights& projection) {
    if (const auto* sep = std::get_if<SeparateGdnProjection>(&projection)) {
        return sep->query.weight.k;
    }
    if (const auto* single = std::get_if<LinearParameters>(&projection)) {
        return single->weight.k;
    }
    if (const auto* gguf = std::get_if<ops::GgufProjectionWeights>(&projection)) {
        return gguf->parts.front().weight.k;
    }
    return std::get<ops::PairedProjectionWeights>(projection).first.k;
}

std::size_t separate_qkv_z_workspace_bytes(const SeparateGdnProjection& sep, std::int32_t first,
                                           std::int32_t last) {
    const auto cap = [&](const LinearParameters& p) {
        return ops::linear_workspace_capacity_bytes(p.weight.qtype, p.weight.n, p.weight.k,
                                                    p.policy, first, last);
    };
    const std::size_t z_bytes          = cap(sep.z);
    const std::size_t qkv_linear_bytes = std::max({cap(sep.query), cap(sep.key), cap(sep.value)});
    if (last <= 1) { return std::max(z_bytes, qkv_linear_bytes); }
    WorkspaceLayoutBuilder layout;
    const std::int32_t max_part_rows =
        std::max({sep.query.weight.n, sep.key.weight.n, sep.value.weight.n});
    (void)layout.alloc(DType::BF16, {max_part_rows, last});
    if (qkv_linear_bytes != 0) { (void)layout.alloc_bytes(qkv_linear_bytes); }
    return std::max(z_bytes, layout.peak_bytes(1));
}

void separate_qkv_z_project(const Tensor& x, const SeparateGdnProjection& sep, Tensor& qkv,
                            Tensor& z, WorkspaceArena& workspace, cudaStream_t stream) {
    {
        auto call = workspace.scope();
        ops::linear(x, sep.z.weight, z, sep.z.policy, workspace, stream);
    }
    const std::int32_t columns = x.ne[1];
    const std::int32_t q_rows  = sep.query.weight.n;
    const std::int32_t k_rows  = sep.key.weight.n;
    const std::int32_t v_rows  = sep.value.weight.n;
    const std::array<std::pair<const LinearParameters*, std::int32_t>, 3> parts{{
        {&sep.query, 0},
        {&sep.key, q_rows},
        {&sep.value, q_rows + k_rows},
    }};
    if (columns == 1) {
        for (const auto& [part, row_offset] : parts) {
            auto call = workspace.scope();
            Tensor dst(static_cast<std::byte*>(qkv.data) +
                           static_cast<std::size_t>(row_offset) * dtype_size(DType::BF16),
                       DType::BF16, {part->weight.n, 1});
            ops::linear(x, part->weight, dst, part->policy, workspace, stream);
        }
        return;
    }
    const std::int32_t max_part_rows = std::max({q_rows, k_rows, v_rows});
    Tensor stage                     = workspace.alloc(DType::BF16, {max_part_rows, columns});
    const std::size_t dst_pitch      = static_cast<std::size_t>(qkv.nb[1]);
    for (const auto& [part, row_offset] : parts) {
        const std::int32_t rows = part->weight.n;
        Tensor part_out(stage.data, DType::BF16, {rows, columns});
        {
            auto call = workspace.scope();
            ops::linear(x, part->weight, part_out, part->policy, workspace, stream);
        }
        const std::size_t width_bytes = static_cast<std::size_t>(rows) * dtype_size(DType::BF16);
        auto* dst                     = static_cast<std::byte*>(qkv.data) +
                    static_cast<std::size_t>(row_offset) * dtype_size(DType::BF16);
        CUDA_CHECK(cudaMemcpy2DAsync(dst, dst_pitch, part_out.data,
                                     static_cast<std::size_t>(part_out.nb[1]), width_bytes,
                                     static_cast<std::size_t>(columns), cudaMemcpyDeviceToDevice,
                                     stream));
    }
}

// The native overlap contract takes a disjoint span even for a zero-scratch fused route.
std::size_t snapshot_scratch_bytes(const GdnParameters& parameters, const GdnConfig& config,
                                   std::int32_t batch, std::int32_t first_width,
                                   std::int32_t last_width) {
    if (const auto* sep = std::get_if<SeparateGdnProjection>(&parameters.projection)) {
        const std::int32_t channels =
            sep->query.weight.n + sep->key.weight.n + sep->value.weight.n;
        const std::int32_t first_cols = batch * first_width;
        const std::int32_t last_cols  = batch * last_width;
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc(DType::BF16, {channels, last_width, batch});
        const std::size_t proj_bytes = separate_qkv_z_workspace_bytes(*sep, first_cols, last_cols);
        if (proj_bytes != 0) { (void)layout.alloc_bytes(proj_bytes); }
        return std::max(std::size_t{1}, layout.peak_bytes(1));
    }
    std::size_t bytes;
    if (const auto* gguf = std::get_if<ops::GgufProjectionWeights>(&parameters.projection)) {
        bytes = ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(*gguf, batch,
                                                                           first_width, last_width);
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
    if (const auto* sep = std::get_if<SeparateGdnProjection>(&parameters.projection)) {
        const std::int32_t first_cols = batch * first_width;
        const std::int32_t last_cols  = batch * last_width;
        return std::max(std::size_t{1},
                        separate_qkv_z_workspace_bytes(*sep, first_cols, last_cols));
    }
    std::size_t bytes;
    if (const auto* gguf = std::get_if<ops::GgufProjectionWeights>(&parameters.projection)) {
        bytes = ops::gdn_input_proj_conv_record_workspace_capacity_bytes(*gguf, batch, first_width,
                                                                         last_width);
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
    if (const auto* sep = std::get_if<SeparateGdnProjection>(&parameters.projection)) {
        inner = separate_qkv_z_workspace_bytes(*sep, first, last);
    } else if (const auto* single = std::get_if<LinearParameters>(&parameters.projection)) {
        const auto& w = single->weight;
        inner = ops::gdn_input_proj_workspace_capacity_bytes(w.qtype, w.n, w.k, single->policy,
                                                             first, last);
    } else if (const auto* gguf = std::get_if<ops::GgufProjectionWeights>(&parameters.projection)) {
        inner = ops::gdn_input_proj_workspace_capacity_bytes(*gguf, first, last);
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
    if (const auto* sep = std::get_if<SeparateGdnProjection>(&parameters.projection)) {
        separate_qkv_z_project(x, *sep, qkv, z, workspace, stream);
    } else if (const auto* gguf = std::get_if<ops::GgufProjectionWeights>(&parameters.projection)) {
        ops::gdn_input_proj(x, *gguf, qkv, z, workspace, stream);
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
    if (const auto* sep = std::get_if<SeparateGdnProjection>(&parameters.projection)) {
        const std::int32_t width    = x.ne[1];
        const std::int32_t batch    = x.ne[2];
        const std::int32_t columns  = width * batch;
        const std::int32_t channels = sep->query.weight.n + sep->key.weight.n + sep->value.weight.n;
        Tensor projected            = scratch.alloc(DType::BF16, {channels, width, batch});
        Tensor x_flat               = x.view({x.ne[0], columns});
        Tensor projected_flat       = projected.view({channels, columns});
        Tensor z_flat               = z.view({z.ne[0], columns});
        separate_qkv_z_project(x_flat, *sep, projected_flat, z_flat, scratch, stream);
        ops::causal_conv1d_silu_snapshot_split(projected, parameters.convolution, conv_states,
                                               valid_columns, initial_slots, destination_slots,
                                               query, key, value, stream);
    } else if (const auto* gguf = std::get_if<ops::GgufProjectionWeights>(&parameters.projection)) {
        ops::gdn_input_proj_conv_snapshot(x, *gguf, parameters.convolution, conv_states,
                                          valid_columns, initial_slots, destination_slots, query,
                                          key, value, z, scratch, stream);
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
    if (const auto* sep = std::get_if<SeparateGdnProjection>(&parameters.projection)) {
        const std::int32_t width   = x.ne[1];
        const std::int32_t batch   = x.ne[2];
        const std::int32_t columns = width * batch;
        Tensor x_flat              = x.view({x.ne[0], columns});
        Tensor record_flat         = conv_record.view({conv_record.ne[0], columns});
        Tensor z_flat              = z.view({z.ne[0], columns});
        separate_qkv_z_project(x_flat, *sep, record_flat, z_flat, scratch, stream);
        ops::causal_conv1d_silu_record_split(conv_record, parameters.convolution, conv_states,
                                             valid_columns, initial_slots, query, key, value,
                                             stream);
    } else if (const auto* gguf = std::get_if<ops::GgufProjectionWeights>(&parameters.projection)) {
        ops::gdn_input_proj_conv_record(x, *gguf, parameters.convolution, conv_states,
                                        valid_columns, initial_slots, conv_record, query, key,
                                        value, z, scratch, stream);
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
