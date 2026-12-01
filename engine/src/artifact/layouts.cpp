#include "artifact/layouts.h"

#include "artifact/formats.h"
#include "artifact/schema.h"

namespace ninfer::artifact {

WeightGeometry describe_tensor(const TensorObject& object) {
    try {
        const auto format  = parse_format(object.format);
        const auto exl3_k2 = format == QType::EXL3_MUL1 ? exl3_k2_from_format(object.format) : 0;
        auto geometry      = weight_geometry(format, parse_layout(object.layout), object.shape,
                                             object.divisors, exl3_k2);
        if (geometry.bytes != object.bytes || object.offset % geometry.alignment) {
            throw ArtifactError("encoded size or object alignment differs from layout");
        }
        return geometry;
    } catch (const std::exception& error) { throw ArtifactError(object.id + ": " + error.what()); }
}

} // namespace ninfer::artifact
