"""Exercise the production Python writer through the C++ reader and materializer."""

from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.artifact.layouts import exl3_trellis_geometry
from tools.artifact.schema import TensorSpec
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import ArtifactWriter


def _pattern(length: int, mult: int, bias: int) -> bytes:
    return bytes((index * mult + bias) % 251 for index in range(length))


def main() -> int:
    executable = sys.argv[1]
    data = _pattern(130 * 130 * 2, 37, 11)
    # Cover integer rates (k2=4 for 2.0b, k2=8 for 4.0b) and half-integer rates (k2=5 for 2.5b,
    # k2=7 for 3.5b), including shapes that exercise 256-byte inter-plane padding.
    exl3_cases = (
        ("exl3_k2_8", (128, 128), "exl3_mul1_k2_8", 13),
        ("exl3_k2_5", (128, 32), "exl3_mul1_k2_5", 17),
        ("exl3_k2_7", (128, 48), "exl3_mul1_k2_7", 23),
        ("exl3_k2_4", (128, 64), "exl3_mul1_k2_4", 29),
    )
    specs = [TensorSpec("matrix", (130, 130), "bf16", "contiguous_le_v1")]
    bindings = {
        "whole": {"object": "matrix"},
        "reordered_rows": {
            "parts": [
                {"object": "matrix", "range": [16770, 16900]},
                {"object": "matrix", "range": [130, 260]},
            ]
        },
    }
    for obj_id, shape, fmt, _ in exl3_cases:
        specs.append(TensorSpec(obj_id, shape, fmt, "exl3_trellis_v1"))
        bindings[obj_id] = {"object": obj_id}

    with tempfile.TemporaryDirectory(prefix="ninfer-writer-interop-") as temporary:
        for label, limit in (("single", 1_000_000), ("sharded", 12288)):
            path = Path(temporary) / f"{label}.ninfer"
            with ArtifactWriter(
                path,
                specs,
                components={"text": {"config": {}}},
                bindings=bindings,
                max_file_bytes=limit,
            ) as writer:
                writer.write_object("matrix", data)
                for obj_id, shape, fmt, seed in exl3_cases:
                    g = exl3_trellis_geometry(fmt, shape)
                    codes = _pattern(g.codes_bytes, seed, 3)
                    suh = _pattern(g.suh_bytes, seed + 2, 5)
                    svh = _pattern(g.svh_bytes, seed + 4, 7)
                    TensorOutput(writer, obj_id).write_exl3_planes(codes, suh, svh)
            result = subprocess.run([executable, "--writer-fixture", str(path)])
            if result.returncode:
                return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
