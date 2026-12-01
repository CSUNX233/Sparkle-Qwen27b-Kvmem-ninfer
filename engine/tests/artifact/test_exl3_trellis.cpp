#include "artifact/binder.h"
#include "artifact/fixture.h"
#include "artifact/formats.h"
#include "artifact/layouts.h"
#include "artifact/reader.h"
#include "core/weight_view.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::artifact;
using namespace ninfer::test::artifact_fixture;

void format_and_layout_spelling() {
    constexpr std::array<std::pair<std::uint64_t, std::string_view>, 8> kAdmitted{{
        {3, "exl3_mul1_k2_3"},
        {4, "exl3_mul1_k2_4"},
        {5, "exl3_mul1_k2_5"},
        {6, "exl3_mul1_k2_6"},
        {7, "exl3_mul1_k2_7"},
        {8, "exl3_mul1_k2_8"},
        {10, "exl3_mul1_k2_10"},
        {12, "exl3_mul1_k2_12"},
    }};
    for (const auto& [k2, spelling] : kAdmitted) {
        require(parse_format(spelling) == QType::EXL3_MUL1,
                "admitted EXL3 spelling did not parse to QType::EXL3_MUL1");
        require(exl3_k2_from_format(spelling) == k2, "EXL3 k2 extraction drifted");
        require(exl3_format_name(k2) == spelling, "EXL3 reverse spelling drifted");
        require(is_valid_exl3_k2(k2) && exl3_tile_words(k2) == k2 * 8,
                "EXL3 tile word helper drifted");
    }
    require(is_exl3(QType::EXL3_MUL1) && !is_exl3(QType::Q4_G64_FP16), "is_exl3 helper drifted");
    require(format_name(QType::EXL3_MUL1) == "exl3_mul1", "EXL3 base format name drifted");
    require(parse_layout("exl3_trellis_v1") == QuantLayout::Exl3Trellis, "layout spelling drifted");
    require(layout_name(QuantLayout::Exl3Trellis) == "exl3_trellis_v1", "reverse layout drifted");

    for (const auto bad : {"exl3_mul1", "exl3_mul1_k2_0", "exl3_mul1_k2_2", "exl3_mul1_k2_9",
                           "exl3_mul1_k2_11", "exl3_mul1_k2_14"}) {
        require(exl3_k2_from_format(bad) == 0, "unadmitted k2 returned nonzero");
        rejects([&] { (void)parse_format(bad); }, "unadmitted EXL3 format accepted");
    }
}

void trellis_geometry() {
    // Non-128 K with padding: [n=128, k=32] at k2=5 (tile 40, 2.5 bpw):
    // codes = (32/16) * (128/16) * 40 * 2 = 1280 (256-aligned); suh = 64 @ 1280;
    // svh padded past 1344 -> 1536, size 256; total = 1792.
    const auto half_padded = weight_geometry(QType::EXL3_MUL1, QuantLayout::Exl3Trellis,
                                             std::array<std::uint64_t, 2>{128u, 32u}, 1, 5);
    require(half_padded.group_size == 5 && half_padded.code_bytes == 1280 &&
                half_padded.high_offset == 1280 && half_padded.high_bytes == 64 &&
                half_padded.scale_offset == 1536 && half_padded.scale_bytes == 256 &&
                half_padded.bytes == 1792,
            "padded k2=5 trellis geometry differs from container contract");

    // Half-integer k2=7 (tile 56, 3.5 bpw) with codes not 256-aligned:
    // [n=128, k=16]: codes = 1 * 8 * 56 * 2 = 896 -> suh @ 1024 (32 B) -> svh @ 1280 (256 B) -> 1536.
    const auto h3 = weight_geometry(QType::EXL3_MUL1, QuantLayout::Exl3Trellis,
                                    std::array<std::uint64_t, 2>{128u, 16u}, 1, 7);
    require(h3.group_size == 7 && h3.code_bytes == 896 && h3.high_offset == 1024 &&
                h3.high_bytes == 32 && h3.scale_offset == 1280 && h3.scale_bytes == 256 &&
                h3.bytes == 1536,
            "padded k2=7 trellis geometry differs from container contract");

    // SCP_3.00bpw 2.0 bpw (k2=4, tile 32) trunk projection [n=17408, k=5120].
    const auto scp3_2b = weight_geometry(QType::EXL3_MUL1, QuantLayout::Exl3Trellis,
                                         std::array<std::uint64_t, 2>{17408u, 5120u}, 1, 4);
    const std::uint64_t scp3_codes = (5120u / 16u) * (17408u / 16u) * 32u * 2u;
    require(scp3_2b.group_size == 4 && scp3_2b.code_bytes == scp3_codes &&
                scp3_2b.high_offset == scp3_codes && scp3_2b.high_bytes == 5120u * 2u &&
                scp3_2b.scale_offset == scp3_codes + 5120u * 2u &&
                scp3_2b.scale_bytes == 17408u * 2u &&
                scp3_2b.bytes == scp3_codes + 5120u * 2u + 17408u * 2u,
            "SCP_3.00bpw k2=4 trunk geometry drifted");

    // SCP_4.00bpw 4.0 bpw (k2=8, tile 64) trunk projection [n=17408, k=5120].
    const auto scp4_4b = weight_geometry(QType::EXL3_MUL1, QuantLayout::Exl3Trellis,
                                         std::array<std::uint64_t, 2>{17408u, 5120u}, 1, 8);
    const std::uint64_t scp4_codes = (5120u / 16u) * (17408u / 16u) * 64u * 2u;
    require(scp4_4b.group_size == 8 && scp4_4b.bytes == scp4_codes + 5120u * 2u + 17408u * 2u,
            "SCP_4.00bpw k2=8 trunk geometry drifted");

    // Boundary rejections: N%128!=0 (128-dim Hadamard invariant), K%16!=0, invalid k2, wrong format/layout.
    rejects<std::invalid_argument>(
        [&] {
            (void)weight_geometry(QType::EXL3_MUL1, QuantLayout::Exl3Trellis,
                                  std::array<std::uint64_t, 2>{64u, 32u}, 1, 8);
        },
        "N not a multiple of 128 accepted");
    rejects<std::invalid_argument>(
        [&] {
            (void)weight_geometry(QType::EXL3_MUL1, QuantLayout::Exl3Trellis,
                                  std::array<std::uint64_t, 2>{128u, 30u}, 1, 8);
        },
        "K not a multiple of 16 accepted");
    rejects<std::invalid_argument>(
        [&] {
            (void)weight_geometry(QType::EXL3_MUL1, QuantLayout::Exl3Trellis,
                                  std::array<std::uint64_t, 2>{128u, 32u}, 1, 0);
        },
        "missing k2=0 accepted");
    rejects<std::invalid_argument>(
        [&] {
            (void)weight_geometry(QType::EXL3_MUL1, QuantLayout::Exl3Trellis,
                                  std::array<std::uint64_t, 2>{128u, 32u}, 1, 9);
        },
        "invalid odd k2=9 accepted");
    rejects<std::invalid_argument>(
        [&] {
            (void)weight_geometry(QType::Q4_G64_FP16, QuantLayout::Exl3Trellis,
                                  std::array<std::uint64_t, 2>{128u, 32u}, 1, 0);
        },
        "non-EXL3 format accepted for Exl3Trellis");
    rejects<std::invalid_argument>(
        [&] {
            (void)weight_geometry(QType::Q4_G64_FP16, QuantLayout::RowSplit,
                                  std::array<std::uint64_t, 2>{128u, 128u}, 1, 8);
        },
        "nonzero exl3_k2 accepted on non-EXL3 format");
    rejects<std::invalid_argument>(
        [&] {
            (void)weight_geometry(QType::EXL3_MUL1, QuantLayout::RowSplit,
                                  std::array<std::uint64_t, 2>{128u, 128u}, 1, 8);
        },
        "EXL3_MUL1 accepted for RowSplit layout");
}

void complete_parent_binding() {
    std::vector<std::uint8_t> storage(1792, 0);
    WeightParent parent{
        weight_geometry(QType::EXL3_MUL1, QuantLayout::Exl3Trellis,
                        std::array<std::uint64_t, 2>{128u, 32u}, 1, 5),
        reinterpret_cast<const std::byte*>(storage.data())};
    const WeightView full{{128, 32}, {{&parent, 0, 128u * 32u}}};
    const auto weight = native_weight(full);
    require(weight.qtype == QType::EXL3_MUL1 && weight.layout == QuantLayout::Exl3Trellis &&
                weight.n == 128 && weight.k == 32 && weight.group == 5 &&
                weight.group_size == 5 && weight.scale_dtype == DType::FP16 &&
                weight.scale_ne[0] == 128 && weight.scale_nb[0] == 2 &&
                weight.qdata == reinterpret_cast<const void*>(storage.data()) &&
                weight.qhigh == reinterpret_cast<const void*>(storage.data() + 1280) &&
                weight.scales == reinterpret_cast<const void*>(storage.data() + 1536) &&
                weight.payload_bytes == 1792 && weight.high_plane_bytes == 64,
            "complete EXL3 parent binding drifted from Task 0 Weight ABI");

    rejects<std::invalid_argument>(
        [&] { (void)native_weight(WeightView{{64, 32}, {{&parent, 0, 64u * 32u}}}); },
        "partial EXL3 parent accepted");
    WeightRegion region{&parent, 0, 64u * 32u};
    rejects<std::invalid_argument>([&] { (void)weight_row_planes(region); },
                                   "row planes computed for EXL3 trellis grid");
    rejects<std::invalid_argument>([&] { (void)weight_scale_offset(parent.geometry, 0, 0); },
                                   "k-grouped scale offset computed for EXL3 trellis");
}

void described_object() {
    TensorObject object;
    object.id     = "text/layers.0/gdn/value";
    object.shape  = {128, 32};
    object.format = "exl3_mul1_k2_5";
    object.layout = "exl3_trellis_v1";
    object.offset = 256;
    object.bytes  = 1792;
    const auto geometry = describe_tensor(object);
    require(geometry.format == QType::EXL3_MUL1 && geometry.layout == QuantLayout::Exl3Trellis &&
                geometry.group_size == 5 && geometry.bytes == object.bytes,
            "described EXL3 object disagreed with its manifest");

    TensorObject misaligned = object;
    misaligned.offset = 128;
    rejects([&] { (void)describe_tensor(misaligned); }, "misaligned EXL3 object accepted");

    TensorObject short_object = object;
    short_object.bytes = 1536;
    rejects([&] { (void)describe_tensor(short_object); }, "short EXL3 object accepted");
}

void host_writer_fixture(const std::filesystem::path& path) {
    Reader reader(path);
    std::size_t exl3_count = 0;
    for (const auto& [name, binding] : reader.directory().bindings) {
        if (!binding.whole_object) { continue; }
        const auto handle = binding.parts.front().object;
        const auto& obj   = reader.directory().tensor(handle);
        const auto k2     = exl3_k2_from_format(obj.format);
        if (k2 == 0) { continue; }
        const auto geom = reader.geometry(handle);
        require(geom.format == QType::EXL3_MUL1 && geom.layout == QuantLayout::Exl3Trellis &&
                    geom.group_size == k2,
                (name + ": EXL3 geometry did not round-trip from Python writer").c_str());
        const auto bytes = reader.read_object(handle);
        require(bytes.size() == geom.bytes, (name + ": payload byte count mismatch").c_str());
        for (std::uint64_t i = geom.code_bytes; i < geom.high_offset; ++i) {
            require(bytes[i] == std::byte{0},
                    (name + ": nonzero padding between codes and suh").c_str());
        }
        for (std::uint64_t i = geom.high_offset + geom.high_bytes; i < geom.scale_offset; ++i) {
            require(bytes[i] == std::byte{0},
                    (name + ": nonzero padding between suh and svh").c_str());
        }
        WeightParent parent{geom, bytes.data()};
        const auto w = native_weight(WeightView{geom.shape, {{&parent, 0, geom.elements}}});
        require(w.qtype == QType::EXL3_MUL1 && w.layout == QuantLayout::Exl3Trellis &&
                    w.group == static_cast<std::int32_t>(k2) && w.scale_dtype == DType::FP16,
                (name + ": host native_weight ABI mismatch").c_str());
        ++exl3_count;
    }
    require(exl3_count >= 3, "writer fixture contained fewer than 3 EXL3 tensors");
    std::cout << path.filename().string() << ": " << exl3_count
              << " EXL3 host round-trip objects passed\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--writer-fixture") {
            host_writer_fixture(argv[2]);
            return 0;
        }
        if (argc != 1) {
            throw std::invalid_argument("expected [--writer-fixture PATH]");
        }
        format_and_layout_spelling();
        trellis_geometry();
        complete_parent_binding();
        described_object();
        std::cout << "EXL3 trellis format, geometry and binding checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
