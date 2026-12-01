"""Import an EXL3 (QTIP mul1 Trellis) checkpoint into a NInfer v3 artifact (pure CPU).

Implements RFC Task 2 (``docs/EXL3_KVMEM_RFC.md``):
- Strict ``quantization_config`` validation (``quant_method == "exl3"``, ``codebook == "mul1"``,
  ``version >= 1.6.6``), rejection of legacy ``.mcg`` codebooks, per-module ``.mul1`` marker
  verification (``0x83DCD12D``, stripped on write), and safetensors ``data_offsets`` continuity
  checks.
- Authoritative on-disk ``.trellis`` discovery cross-checked against ``tensor_storage`` (so
  unregistered visual/MTP modules and sidecar overlays are never silently dropped).
- Native FP16 ``.suh``/``.svh`` reads plus legacy int16 packed bitfield ``.su``/``.sv``
  unpacking, with actual read forms logged and recorded in provenance.
- 128-row Hadamard-aligned window slicing, zero-copy k-major trellis relocation, and
  ``grouped_mse`` compression for ``text/token_embedding`` (Q4 for 12GB, Q5 for 16GB).
- Safe ``--proposal`` generation (never row-slices EXL3 ``text/output_head``: reads a BF16
  ``--proposal-source`` / ``--source proposal=`` when supplied, or dequantizes shortlisted
  128-row Hadamard blocks on CPU and encodes with ``grouped_mse``).
- Independent MTP head source (``--source mtp=<path>``), optional ``--mtp-fc-format`` (e.g.
  ``q8_g32_fp16``), and ordered sidecar overlays (``--overlay <zz-*.safetensors>``).
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
from math import prod
from pathlib import Path
import re
import struct
import sys
from typing import Mapping, Sequence

from tools.artifact.formats import EXL3_FORMATS, QuantFormat, get_format
from tools.convert import qwen3_5 as _builder_module
from tools.convert.model import Model
from tools.convert.pipeline import convert
from tools.convert.proposal import DEFAULT_RANKING, add_exl3_proposal
from tools.convert.recipe import Recipe
from tools.convert.sources.exl3 import (
    ADMITTED_TILES,
    HADAMARD_BLOCK,
    MUL1_MARKER,
    Exl3ModuleInfo,
    exl3_dequant_source,
    exl3_source,
)
from tools.convert.sources.safetensors import SafetensorsSource, tensor_source

MIN_EXL3_VERSION = (1, 6, 6)

PRESET_EMBED_FORMAT = {
    "12gb": "q4_g64_fp16",
    "16gb": "q6_g64_fp16",
    "bf16": "bf16",
}

# Embedding formats implemented by NInfer's ops::embedding gather kernels.
SUPPORTED_EMBED_FORMATS = frozenset(("bf16", "q4_g64_fp16", "q6_g64_fp16", "q8_g32_fp16"))


@dataclass(frozen=True)
class _AddRecord:
    """One architecture builder ``add()`` call, captured for window reconstruction."""

    source_name: str
    shape: tuple[int, ...]
    offset: int
    rows: tuple[tuple[int, int], ...] | None
    transposed: bool
    store: SafetensorsSource


def parse_semver(value: object) -> tuple[int, int, int]:
    """Parse an EXL3 semantic version string such as ``'1.6.7'`` into ``(major, minor, patch)``."""
    if not isinstance(value, str):
        raise ValueError(f"EXL3 version must be a string, got {value!r}")
    match = re.match(r"^\s*(\d+)\.(\d+)\.(\d+)(?:[.\-+].*)?$", value)
    if match is None:
        raise ValueError(f"unparseable EXL3 version {value!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def load_exl3_manifest(root: Path, store: SafetensorsSource) -> dict:
    """Load and cross-check ``quantization_config.json`` and ``config.json`` EXL3 metadata."""
    qcfg_path = root / "quantization_config.json"
    file_manifest = (
        json.loads(qcfg_path.read_text(encoding="utf-8")) if qcfg_path.is_file() else None
    )
    cfg_qcfg = store.config.get("quantization_config")
    if file_manifest is None and not isinstance(cfg_qcfg, Mapping):
        raise FileNotFoundError(
            f"{root}: missing quantization_config.json and config.json quantization_config"
        )
    if file_manifest is not None and not isinstance(file_manifest, Mapping):
        raise ValueError(f"{qcfg_path}: quantization_config.json must be a JSON object")
    manifest = dict(file_manifest) if file_manifest is not None else dict(cfg_qcfg)
    if file_manifest is not None and isinstance(cfg_qcfg, Mapping):
        for field in ("quant_method", "codebook", "version"):
            v_file = file_manifest.get(field)
            v_cfg = cfg_qcfg.get(field)
            if v_file is not None and v_cfg is not None and v_file != v_cfg:
                raise ValueError(
                    f"{root}: quantization_config.json {field}={v_file!r} disagrees with "
                    f"config.json {field}={v_cfg!r}"
                )
            if v_file is None and v_cfg is not None:
                manifest[field] = v_cfg
    return manifest


def validate_exl3_config(manifest: Mapping, store: SafetensorsSource) -> dict:
    """Validate EXL3 quantization_config fields, absence of ``.mcg``, and shard continuity."""
    method = manifest.get("quant_method")
    if method != "exl3":
        raise ValueError(f"expected quant_method == 'exl3', got {method!r}")
    codebook = manifest.get("codebook")
    if codebook != "mul1":
        raise ValueError(f"expected codebook == 'mul1' (cb=2), got {codebook!r}")
    version_str = manifest.get("version")
    version = parse_semver(version_str)
    if version < MIN_EXL3_VERSION:
        min_text = ".".join(str(x) for x in MIN_EXL3_VERSION)
        raise ValueError(
            f"EXL3 format version {version_str!r} is older than required {min_text}"
        )
    mcg_keys = sorted(name for name in store.weight_map if name.endswith(".mcg"))
    if mcg_keys:
        shown = ", ".join(mcg_keys[:6])
        raise ValueError(
            f"{store.path}: legacy .mcg codebook tensors are not supported: {shown}"
        )
    store.validate_shards()
    return {
        "method": method,
        "version": version_str,
        "codebook": codebook,
        "bits": manifest.get("bits"),
        "out_scales": manifest.get("out_scales"),
    }


def _inspect_scale_plane(
    store: SafetensorsSource,
    base: str,
    unpacked_suffix: str,
    packed_suffix: str,
    expected_len: int,
) -> tuple[str, bool]:
    """Locate and validate either FP16 ``.suh/.svh`` or legacy packed I16 ``.su/.sv``."""
    unpacked_name = base + unpacked_suffix
    packed_name = base + packed_suffix
    if store.has(unpacked_name):
        info = store.describe(unpacked_name)
        if info.dtype != "F16":
            raise ValueError(f"{unpacked_name}: expected dtype F16, got {info.dtype}")
        if tuple(info.shape) != (expected_len,):
            raise ValueError(
                f"{unpacked_name}: expected shape ({expected_len},), got {tuple(info.shape)}"
            )
        if info.bytes != expected_len * 2:
            raise ValueError(
                f"{unpacked_name}: byte size {info.bytes} disagrees with F16 length {expected_len}"
            )
        return unpacked_name, False
    if store.has(packed_name):
        info = store.describe(packed_name)
        if info.dtype != "I16":
            raise ValueError(f"{packed_name}: expected legacy packed dtype I16, got {info.dtype}")
        expected_words = expected_len // 16
        if tuple(info.shape) != (expected_words,):
            raise ValueError(
                f"{packed_name}: expected packed shape ({expected_words},), got {tuple(info.shape)}"
            )
        if info.bytes != expected_words * 2:
            raise ValueError(
                f"{packed_name}: byte size {info.bytes} disagrees with I16 length {expected_words}"
            )
        return packed_name, True
    raise ValueError(f"{base}: missing scale plane ({unpacked_suffix} or {packed_suffix})")


def discover_modules(
    store: SafetensorsSource,
    manifest: Mapping | None = None,
    *,
    overridden_keys: frozenset[str] = frozenset(),
) -> dict[str, Exl3ModuleInfo]:
    """Enumerate all on-disk EXL3 ``.trellis`` modules and validate every plane and marker.

    Safetensors headers are authoritative because exporters omit visual/MTP layers from
    ``quantization_config.json::tensor_storage`` and sidecar overlays can replace layers.
    When ``manifest`` carries ``tensor_storage``, every non-overridden entry is cross-checked
    so manifest/disk contradictions still fail loudly.
    """
    mcg_keys = sorted(name for name in store.weight_map if name.endswith(".mcg"))
    if mcg_keys:
        raise ValueError(
            f"{store.path}: legacy .mcg codebook tensors are rejected: {', '.join(mcg_keys[:6])}"
        )

    storage = manifest.get("tensor_storage") if isinstance(manifest, Mapping) else None
    if storage is not None and not isinstance(storage, Mapping):
        raise ValueError("manifest tensor_storage must be a JSON object")

    modules: dict[str, Exl3ModuleInfo] = {}
    problems: list[str] = []

    for name in sorted(store.weight_map):
        if not name.endswith(".trellis"):
            continue
        key = name[: -len(".trellis")]
        try:
            t_info = store.describe(name)
        except ValueError as error:
            problems.append(f"{key}: unreadable trellis header ({error})")
            continue
        if t_info.dtype not in ("I16", "U16"):
            problems.append(f"{key}: trellis dtype must be I16/U16, got {t_info.dtype}")
            continue
        if len(t_info.shape) != 3 or any(dim <= 0 for dim in t_info.shape):
            problems.append(f"{key}: invalid trellis shape {t_info.shape!r}")
            continue
        k_tiles, n_tiles, tile = t_info.shape
        if tile not in ADMITTED_TILES:
            problems.append(
                f"{key}: trellis tile {tile} (k2={tile / 8:g}) outside admitted mul1 rates"
            )
            continue
        k = k_tiles * 16
        n = n_tiles * 16
        if n % HADAMARD_BLOCK != 0 or k % 16 != 0:
            problems.append(
                f"{key}: EXL3 matrix [{n}, {k}] violates N%128==0 and K%16==0"
            )
            continue
        expected_trellis_bytes = k_tiles * n_tiles * tile * 2
        if t_info.bytes != expected_trellis_bytes:
            problems.append(
                f"{key}: trellis bytes {t_info.bytes} != expected {expected_trellis_bytes}"
            )
            continue
        if store.has(key + ".mcg"):
            problems.append(f"{key}: forbidden .mcg marker present")
            continue
        if not store.has(key + ".mul1"):
            problems.append(f"{key}: missing required .mul1 codebook marker")
            continue
        try:
            m_info = store.describe(key + ".mul1")
            if m_info.dtype != "I32" or m_info.shape not in ((), (1,)):
                problems.append(
                    f"{key}: .mul1 marker must be scalar I32, got {m_info.dtype} {m_info.shape}"
                )
                continue
            marker_raw = store.read_raw(key + ".mul1")
        except ValueError as error:
            problems.append(f"{key}: unreadable .mul1 marker ({error})")
            continue
        if len(marker_raw) != 4 or struct.unpack("<I", marker_raw)[0] != MUL1_MARKER:
            problems.append(
                f"{key}: .mul1 marker {marker_raw.hex()} != {MUL1_MARKER:#x}"
            )
            continue
        try:
            suh_key, suh_packed = _inspect_scale_plane(store, key, ".suh", ".su", k)
            svh_key, svh_packed = _inspect_scale_plane(store, key, ".svh", ".sv", n)
        except ValueError as error:
            problems.append(str(error))
            continue

        info = Exl3ModuleInfo(
            key=key,
            n=n,
            k=k,
            tile_u16=tile,
            suh_key=suh_key,
            svh_key=svh_key,
            suh_packed=suh_packed,
            svh_packed=svh_packed,
        )
        if info.format_name not in EXL3_FORMATS:
            problems.append(f"{key}: unregistered format {info.format_name}")
            continue

        if storage is not None and key in storage and key not in overridden_keys:
            entry = storage[key]
            tensors = entry.get("stored_tensors", {}) if isinstance(entry, Mapping) else {}
            m_trellis = tensors.get(key + ".trellis")
            if m_trellis is None:
                problems.append(
                    f"{key}: manifest registers the module without a trellis payload, "
                    f"but {name} exists on disk"
                )
                continue
            if m_trellis.get("shape") != [k_tiles, n_tiles, tile]:
                problems.append(
                    f"{key}: manifest trellis shape {m_trellis.get('shape')} disagrees "
                    f"with on-disk shape {[k_tiles, n_tiles, tile]}"
                )
                continue

        modules[key] = info

    if storage is not None:
        for key, entry in storage.items():
            if key in modules or key in overridden_keys:
                continue
            tensors = entry.get("stored_tensors", {}) if isinstance(entry, Mapping) else {}
            if (key + ".trellis") in tensors:
                problems.append(
                    f"{key}: manifest declares {key}.trellis but it is missing on disk"
                )

    if problems:
        raise ValueError("EXL3 module verification failed:\n  " + "\n  ".join(problems))
    if not modules:
        raise ValueError(f"{store.path}: checkpoint contains no EXL3-quantized modules")
    return modules


def summarize_scale_forms(modules: Mapping[str, Exl3ModuleInfo]) -> dict[str, int]:
    """Count FP16 vs legacy packed I16 scale planes across discovered modules."""
    return {
        "suh_f16": sum(1 for m in modules.values() if not m.suh_packed),
        "su_i16": sum(1 for m in modules.values() if m.suh_packed),
        "svh_f16": sum(1 for m in modules.values() if not m.svh_packed),
        "sv_i16": sum(1 for m in modules.values() if m.svh_packed),
    }


def _record_builder_adds():
    original_add = _builder_module._Builder.add
    records: dict[str, _AddRecord] = {}

    def recording_add(
        self,
        name,
        store,
        source_name,
        shape,
        *,
        inputs=(),
        direct="bf16",
        source_shape=None,
        offset=0,
        rows=None,
        transpose=None,
    ):
        records[name] = _AddRecord(
            source_name=source_name,
            shape=tuple(shape),
            offset=offset,
            rows=None if rows is None else tuple(tuple(span) for span in rows),
            transposed=transpose is not None,
            store=store,
        )
        return original_add(
            self,
            name,
            store,
            source_name,
            shape,
            inputs=inputs,
            direct=direct,
            source_shape=source_shape,
            offset=offset,
            rows=rows,
            transpose=transpose,
        )

    return original_add, recording_add, records


def build_model_recording(
    base: SafetensorsSource,
    *,
    components: Sequence[str],
    companions: Mapping[str, SafetensorsSource] | None = None,
    resource_overrides: Mapping[str, str | Path] | None = None,
) -> tuple[Model, dict[str, _AddRecord]]:
    """Build the Qwen3.5 logical model while recording every builder ``add()`` call."""
    original_add, recording_add, records = _record_builder_adds()
    _builder_module._Builder.add = recording_add
    try:
        model = _builder_module.build_model(
            base,
            components=tuple(components),
            companions=companions,
            resource_overrides=resource_overrides,
        )
    finally:
        _builder_module._Builder.add = original_add
    return model, records


def _module_for(
    record: _AddRecord, modules: Mapping[str, Exl3ModuleInfo]
) -> Exl3ModuleInfo | None:
    for candidate in (record.source_name, record.source_name.removesuffix(".weight")):
        if candidate in modules:
            return modules[candidate]
    return None


def windows_for(
    record: _AddRecord, info: Exl3ModuleInfo
) -> tuple[tuple[int, int], ...] | None:
    """Return 128-row aligned spans of ``info`` consumed by ``record``, or None if incompatible."""
    if record.transposed or len(record.shape) != 2:
        return None
    width = record.shape[1]
    if info.k != width:
        return None
    if record.rows is not None:
        spans = record.rows
    elif record.offset != 0:
        if record.offset % width:
            return None
        first = record.offset // width
        count = prod(record.shape) // width
        spans = ((first, first + count),)
    else:
        spans = ((0, info.n),)
    total = sum(last - first for first, last in spans)
    if total != record.shape[0]:
        return None
    for first, last in spans:
        if first % HADAMARD_BLOCK or (last - first) % HADAMARD_BLOCK or last - first <= 0:
            return None
        if not 0 <= first < last <= info.n:
            return None
    return spans


def _split_qkv_assignments(
    records: Mapping[str, _AddRecord], modules: Mapping[str, Exl3ModuleInfo]
) -> dict[str, tuple[str, tuple[tuple[int, int], ...]]]:
    """Map vision builder ``attn.qkv.weight`` bands onto separate ``q/k/v_proj`` EXL3 modules."""
    by_source: dict[str, list[tuple[str, _AddRecord]]] = {}
    for name, record in records.items():
        if record.transposed or len(record.shape) != 2 or record.rows is None:
            continue
        if record.source_name.endswith(".weight"):
            by_source.setdefault(record.source_name, []).append((name, record))
    assignments: dict[str, tuple[str, tuple[tuple[int, int], ...]]] = {}
    for source, users in by_source.items():
        if not source.endswith(".attn.qkv.weight") or len(users) != 3:
            continue
        if source[: -len(".weight")] in modules:
            continue
        widths = {record.shape[1] for _, record in users}
        if len(widths) != 1 or any(len(record.rows) != 1 for _, record in users):
            continue
        bands = sorted(record.rows[0] + (name,) for name, record in users)
        height = bands[0][1] - bands[0][0]
        if (
            height <= 0
            or height % HADAMARD_BLOCK != 0
            or any(last - first != height for first, last, _ in bands)
        ):
            continue
        if bands[0][0] != 0 or any(bands[i][1] != bands[i + 1][0] for i in range(2)):
            continue
        width = widths.pop()
        prefix = source[: -len("qkv.weight")]
        ok = True
        for letter, _ in zip("qkv", bands):
            info = modules.get(prefix + letter + "_proj")
            if info is None or info.k != width or info.n != height:
                ok = False
                break
        if ok:
            for letter, (_, _, name) in zip("qkv", bands):
                assignments[name] = (prefix + letter + "_proj", ((0, height),))
    return assignments


def _vision_intermediate_from_disk(modules: Mapping[str, Exl3ModuleInfo]) -> int | None:
    fc1_rows: set[int] = set()
    fc2_cols: set[int] = set()
    for key, info in modules.items():
        if "model.visual.blocks." not in key:
            continue
        if key.endswith(".mlp.linear_fc1"):
            fc1_rows.add(info.n)
        elif key.endswith(".mlp.linear_fc2"):
            fc2_cols.add(info.k)
    if len(fc1_rows) != 1 or len(fc2_cols) != 1 or fc1_rows != fc2_cols:
        return None
    return fc1_rows.pop()


def _align_config_to_disk(
    store: SafetensorsSource,
    components: Sequence[str],
    modules: Mapping[str, Exl3ModuleInfo],
) -> dict[str, list]:
    """Align ``vision_config.intermediate_size`` when exllamav3 padded weights to 128-alignment."""
    corrections: dict[str, list] = {}
    if "vision" not in components:
        return corrections
    vision_cfg = store.config.get("vision_config")
    if not isinstance(vision_cfg, dict):
        return corrections
    disk_width = _vision_intermediate_from_disk(modules)
    if disk_width is None:
        return corrections
    recorded = vision_cfg.get("intermediate_size")
    if recorded != disk_width:
        vision_cfg["intermediate_size"] = disk_width
        corrections["vision_config.intermediate_size"] = [recorded, disk_width]
    return corrections


def _module_component(module_key: str) -> str:
    if module_key.startswith("model.visual.") or module_key.startswith("visual."):
        return "vision"
    if module_key.startswith("mtp."):
        return "mtp"
    return "text"


def _verify_partition(
    modules: Mapping[str, Exl3ModuleInfo],
    coverage: Mapping[str, list[tuple[str, tuple[tuple[int, int], ...]]]],
    active_components: frozenset[str],
    *,
    ignore_unmapped: bool,
    label: str,
) -> None:
    for key, entries in coverage.items():
        info = modules[key]
        flat = sorted(span for _, spans in entries for span in spans)
        merged: list[list[int]] = []
        for first, last in flat:
            if merged and first == merged[-1][1]:
                merged[-1][1] = last
            elif merged and first < merged[-1][1]:
                owners = ", ".join(name for name, _ in entries)
                raise ValueError(
                    f"{label}: module {key} windows overlap at row {first} (parameters: {owners})"
                )
            else:
                merged.append([first, last])
        if merged != [[0, info.n]]:
            owners = ", ".join(name for name, _ in entries)
            raise ValueError(
                f"{label}: module {key} windows {merged} do not partition its {info.n} rows "
                f"(parameters: {owners})"
            )
    if ignore_unmapped:
        return
    unmapped = sorted(
        key
        for key in modules
        if key not in coverage and _module_component(key) in active_components
    )
    if unmapped:
        shown = ", ".join(unmapped[:8])
        more = f" (+{len(unmapped) - 8} more)" if len(unmapped) > 8 else ""
        raise ValueError(
            f"{label}: {len(unmapped)} quantized modules in active components are not consumed: "
            f"{shown}{more}; pass ignore_unmapped=True to override"
        )


def apply_exl3(
    model: Model,
    recipe: Recipe,
    records: Mapping[str, _AddRecord],
    modules: Mapping[str, Exl3ModuleInfo],
    store: SafetensorsSource,
    *,
    embed_format: str = "q6_g64_fp16",
    mtp_store: SafetensorsSource | None = None,
    mtp_modules: Mapping[str, Exl3ModuleInfo] | None = None,
    mtp_fc_format: str | None = None,
    ignore_unmapped: bool = False,
) -> dict[str, list[str]]:
    """Assign EXL3 windows, embedding grouped_mse quantization, and optional MTP overrides."""
    base_cache: dict[str, tuple[bytes, bytes, bytes]] = {}
    base_refs: dict[str, int] = {}
    mtp_cache: dict[str, tuple[bytes, bytes, bytes]] = {}
    mtp_refs: dict[str, int] = {}

    base_coverage: dict[str, list[tuple[str, tuple[tuple[int, int], ...]]]] = {}
    mtp_coverage: dict[str, list[tuple[str, tuple[tuple[int, int], ...]]]] = {}

    # 1. Assign text/token_embedding compression (Q4 for 12GB, Q6 for 16GB, or BF16).
    if "text/token_embedding" in model.parameters:
        if embed_format not in SUPPORTED_EMBED_FORMATS:
            supported = ", ".join(sorted(SUPPORTED_EMBED_FORMATS))
            raise ValueError(
                f"embed_format must be supported by ops::embedding ({supported}), got {embed_format!r}"
            )
        if embed_format != "bf16":
            recipe.assign("text/token_embedding", format=embed_format, method="grouped_mse")

    # 2. Assign EXL3 windows per logical parameter (matching the store that built each param).
    for name in model.parameters:
        record = records.get(name)
        if record is None:
            continue
        if mtp_store is not None and record.store is mtp_store:
            if mtp_modules is None:
                continue  # companion MTP source is float/unquantized
            info = _module_for(record, mtp_modules)
            if info is None:
                continue
            spans = windows_for(record, info)
            if spans is None:
                continue
            source = exl3_source(mtp_store, info, spans, mtp_cache, refcounts=mtp_refs)
            recipe.separate(name)
            recipe.assign(
                name,
                format=info.format_name,
                layout="exl3_trellis_v1",
                method="import_exl3_trellis",
                source=source,
            )
            mtp_coverage.setdefault(info.key, []).append((name, spans))
            continue

        info = _module_for(record, modules)
        if info is None:
            continue
        spans = windows_for(record, info)
        if spans is None:
            continue
        source = exl3_source(store, info, spans, base_cache, refcounts=base_refs)
        recipe.separate(name)
        recipe.assign(
            name,
            format=info.format_name,
            layout="exl3_trellis_v1",
            method="import_exl3_trellis",
            source=source,
        )
        base_coverage.setdefault(info.key, []).append((name, spans))

    # 3. Vision split QKV fallback (maps fused builder attn.qkv onto q/k/v_proj EXL3 modules).
    for name, (key, spans) in _split_qkv_assignments(records, modules).items():
        info = modules[key]
        source = exl3_source(store, info, spans, base_cache, refcounts=base_refs)
        recipe.separate(name)
        recipe.assign(
            name,
            format=info.format_name,
            layout="exl3_trellis_v1",
            method="import_exl3_trellis",
            source=source,
        )
        base_coverage.setdefault(key, []).append((name, spans))

    # 4. Verify row partitions on base store (and companion MTP store if EXL3).
    active_base = frozenset(
        c for c in model.components if not (c == "mtp" and mtp_store is not None)
    )
    _verify_partition(
        modules,
        base_coverage,
        active_base,
        ignore_unmapped=ignore_unmapped,
        label=str(store.path),
    )
    if mtp_store is not None and mtp_modules is not None:
        _verify_partition(
            mtp_modules,
            mtp_coverage,
            frozenset(("mtp",)),
            ignore_unmapped=ignore_unmapped,
            label=str(mtp_store.path),
        )

    # 5. Optional mtp/input_projection (mtp.fc) NInfer grouped_mse override (e.g. Q8).
    if mtp_fc_format is not None and "mtp/input_projection" in model.parameters:
        spec = get_format(mtp_fc_format)
        if not isinstance(spec, QuantFormat):
            raise ValueError(
                f"mtp_fc_format must be a grouped QuantFormat (e.g. q8_g32_fp16), got {mtp_fc_format!r}"
            )
        sel = recipe.selections["mtp/input_projection"]
        if len(sel) == 1 and getattr(sel[0].source, "exl3_planes", None) is not None:
            planes = sel[0].source.exl3_planes
            dequant_fc = exl3_dequant_source(planes.store, planes.info)
            planes.release()
            recipe.assign(
                "mtp/input_projection",
                format=mtp_fc_format,
                layout="auto",
                method="grouped_mse",
                source=dequant_fc,
            )
        else:
            recipe.assign(
                "mtp/input_projection",
                format=mtp_fc_format,
                layout="auto",
                method="grouped_mse",
            )

    # 6. Guarantee EXL3 uses carry no NInfer 1024-dim hadamard_signs auxiliary.
    for (param_name, _, role) in list(recipe.auxiliary_overrides):
        if role == "hadamard_signs" and any(
            s.format in EXL3_FORMATS for s in recipe.selections.get(param_name, ())
        ):
            raise ValueError(
                f"{param_name}: EXL3 weights must not carry hadamard_signs auxiliaries"
            )

    combined = {k: [n for n, _ in v] for k, v in base_coverage.items()}
    for k, v in mtp_coverage.items():
        combined[f"mtp:{k}"] = [n for n, _ in v]
    return combined


def _bf16_lm_head_source(store: SafetensorsSource, model: Model):
    """Locate a dense float ``lm_head.weight`` on ``store`` for ``--proposal``."""
    shape = model.parameters["text/output_head"].shape
    for candidate in ("lm_head.weight", "model.language_model.lm_head.weight"):
        if store.has(candidate):
            return tensor_source(store, candidate, shape)
    raise ValueError(
        f"{store.path}: proposal source has no dense lm_head.weight tensor"
    )


def _open_mtp_companion(
    mtp_path: Path, stack: ExitStack
) -> tuple[SafetensorsSource, dict[str, Exl3ModuleInfo] | None, dict | None]:
    """Open an independent MTP source; validate EXL3 if it contains ``.trellis`` planes."""
    mtp_store = stack.enter_context(SafetensorsSource(mtp_path))
    has_trellis = any(name.endswith(".trellis") for name in mtp_store.weight_map)
    if not has_trellis:
        mtp_store.validate_shards()
        return mtp_store, None, {"path": str(mtp_path), "kind": "float"}
    manifest = load_exl3_manifest(mtp_store.root, mtp_store)
    qmeta = validate_exl3_config(manifest, mtp_store)
    mtp_modules = discover_modules(mtp_store, manifest)
    scale_forms = summarize_scale_forms(mtp_modules)
    return (
        mtp_store,
        mtp_modules,
        {
            "path": str(mtp_path),
            "kind": "exl3",
            "quantization": qmeta,
            "scale_forms": scale_forms,
            "modules": len(mtp_modules),
        },
    )


def prepare_base_for_cli(
    base: SafetensorsSource,
    components: Sequence[str],
    *,
    overridden_keys: frozenset[str] = frozenset(),
) -> tuple[dict, dict[str, Exl3ModuleInfo], dict[str, list]]:
    """Validate EXL3 checkpoint metadata/modules and align vision config before ``build_model``."""
    manifest = load_exl3_manifest(base.root, base)
    qmeta = validate_exl3_config(manifest, base)
    modules = discover_modules(base, manifest, overridden_keys=overridden_keys)
    corrections = _align_config_to_disk(base, components, modules)
    return qmeta, modules, corrections


_CLI_CONTEXTS: dict[int, tuple[Mapping[str, _AddRecord], Mapping[str, Exl3ModuleInfo], Mapping[str, Exl3ModuleInfo] | None]] = {}


def register_cli_context(
    model: Model,
    records: Mapping[str, _AddRecord],
    modules: Mapping[str, Exl3ModuleInfo],
    mtp_modules: Mapping[str, Exl3ModuleInfo] | None = None,
) -> None:
    _CLI_CONTEXTS[id(model)] = (records, modules, mtp_modules)


def unregister_cli_context(model: Model) -> None:
    _CLI_CONTEXTS.pop(id(model), None)


def _make_recipe(embed_format: str):
    def configure(model: Model, recipe: Recipe, sources: Mapping) -> None:
        base: SafetensorsSource = sources["base"]
        ctx = _CLI_CONTEXTS.get(id(model))
        if ctx is None:
            raise ValueError(
                "EXL3 recipes require EXL3 model preparation (use tools.convert or tools.convert.exl3_import)"
            )
        records, modules, mtp_modules = ctx
        available = set(sources)
        mtp_store = sources["mtp"] if "mtp" in available and "mtp" in model.components else None
        apply_exl3(
            model,
            recipe,
            records,
            modules,
            base,
            embed_format=embed_format,
            mtp_store=mtp_store,
            mtp_modules=mtp_modules,
        )

    return configure


RECIPES = {
    "exl3_12gb": _make_recipe("q4_g64_fp16"),
    "qwen3_8_27b_exl3_12gb": _make_recipe("q4_g64_fp16"),
    "exl3_16gb": _make_recipe("q6_g64_fp16"),
    "qwen3_8_27b_exl3_16gb": _make_recipe("q6_g64_fp16"),
    "exl3_bf16_embed": _make_recipe("bf16"),
}


def convert_checkpoint(
    checkpoint: str | Path,
    output: str | Path,
    *,
    name: str | None = None,
    preset: str = "16gb",
    embed_format: str | None = None,
    components: Sequence[str] = ("text", "mtp"),
    overlays: Sequence[str | Path] = (),
    mtp_source: str | Path | None = None,
    mtp_fc_format: str | None = None,
    proposal: bool = False,
    proposal_format: str = "q4_g64_fp16",
    proposal_rows: int = 131072,
    proposal_source: str | Path | None = None,
    ranking: str | Path = DEFAULT_RANKING,
    device: str = "cpu",
    rows_per_chunk: int = 512,
    max_file_bytes: int | None = None,
    ignore_unmapped: bool = False,
    progress=None,
) -> dict:
    """Convert an EXL3 mul1 safetensors checkpoint into a complete NInfer v3 collection."""
    if embed_format is None:
        if preset not in PRESET_EMBED_FORMAT:
            raise ValueError(
                f"unknown preset {preset!r}; choose from {tuple(PRESET_EMBED_FORMAT)}"
            )
        embed_format = PRESET_EMBED_FORMAT[preset]

    root = Path(checkpoint)
    with ExitStack() as stack:
        store = stack.enter_context(SafetensorsSource(root))
        overlay_records: list[dict] = []
        overridden_module_keys: set[str] = set()
        for ov_path in overlays:
            applied = store.apply_overlay(ov_path)
            for tname in applied:
                for suffix in (".trellis", ".weight", ".suh", ".svh", ".su", ".sv", ".mul1"):
                    if tname.endswith(suffix):
                        overridden_module_keys.add(tname[: -len(suffix)])
                        break
            overlay_records.append({"path": str(ov_path), "tensors": len(applied)})

        qmeta, modules, corrections = prepare_base_for_cli(
            store,
            components,
            overridden_keys=frozenset(overridden_module_keys),
        )
        scale_forms = summarize_scale_forms(modules)
        print(
            f"[exl3_import] validated {len(modules)} EXL3 modules "
            f"(version={qmeta['version']}, codebook={qmeta['codebook']}, "
            f"scales: suh_f16={scale_forms['suh_f16']} su_i16={scale_forms['su_i16']} "
            f"svh_f16={scale_forms['svh_f16']} sv_i16={scale_forms['sv_i16']})",
            flush=True,
        )

        companions: dict[str, SafetensorsSource] = {}
        mtp_store = None
        mtp_modules = None
        mtp_meta = None
        if mtp_source is not None and "mtp" in components:
            mtp_store, mtp_modules, mtp_meta = _open_mtp_companion(Path(mtp_source), stack)
            companions["mtp"] = mtp_store
            print(
                f"[exl3_import] companion mtp source: {mtp_meta}",
                flush=True,
            )

        model, records = build_model_recording(
            store, components=components, companions=companions or None
        )
        recipe = Recipe(model)
        coverage = apply_exl3(
            model,
            recipe,
            records,
            modules,
            store,
            embed_format=embed_format,
            mtp_store=mtp_store,
            mtp_modules=mtp_modules,
            mtp_fc_format=mtp_fc_format,
            ignore_unmapped=ignore_unmapped,
        )

        proposal_meta = None
        if proposal:
            prop_head_source = None
            if proposal_source is not None:
                prop_store = stack.enter_context(SafetensorsSource(proposal_source))
                prop_head_source = _bf16_lm_head_source(prop_store, model)
                proposal_mode = f"bf16:{proposal_source}"
            else:
                proposal_mode = "cpu_exl3_dequant"
            add_exl3_proposal(
                recipe,
                ranking=ranking,
                rows=proposal_rows,
                source=prop_head_source,
                format=proposal_format,
            )
            proposal_meta = {
                "rows": proposal_rows,
                "format": proposal_format,
                "method": "grouped_mse",
                "mode": proposal_mode,
            }

        provenance: dict = {
            "converter": "ninfer-v3-exl3",
            "source": str(root),
            "preset": preset,
            "embed_format": embed_format,
            "quantization": qmeta,
            "scale_forms": scale_forms,
            "exl3_modules": len(modules),
            "exl3_parameters": sum(len(names) for names in coverage.values()),
        }
        if overlay_records:
            provenance["overlays"] = overlay_records
        if mtp_meta is not None:
            provenance["mtp_source"] = mtp_meta
        if mtp_fc_format is not None:
            provenance["mtp_fc_format"] = mtp_fc_format
        if proposal_meta is not None:
            provenance["proposal"] = proposal_meta
        if corrections:
            provenance["config_corrections"] = corrections

        kwargs: dict = {"rows_per_chunk": rows_per_chunk}
        if max_file_bytes is not None:
            kwargs["max_file_bytes"] = max_file_bytes
        if progress is not None:
            kwargs["progress"] = progress
        return convert(
            model,
            recipe,
            output,
            name=name or root.name,
            provenance=provenance,
            device=device,
            **kwargs,
        )


def _parse_sources(pairs: Sequence[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for item in pairs:
        key, sep, val = item.partition("=")
        if not sep or not key or not val or key in result:
            raise ValueError("--source requires unique NAME=PATH entries")
        result[key] = Path(val)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import an EXL3 (mul1 Trellis) safetensors checkpoint into a .ninfer v3 collection."
    )
    parser.add_argument("checkpoint", help="EXL3 checkpoint directory")
    parser.add_argument("output", help="output .ninfer path")
    parser.add_argument("--name", default=None, help="collection name recorded in metadata")
    parser.add_argument(
        "--preset",
        choices=("12gb", "16gb", "bf16"),
        default="16gb",
        help="embedding compression preset: 12gb=Q4, 16gb=Q6, bf16=raw (default: 16gb)",
    )
    parser.add_argument(
        "--embed-format",
        default=None,
        help="override text/token_embedding format (bf16, q4_g64_fp16, q6_g64_fp16, q8_g32_fp16)",
    )
    parser.add_argument(
        "--components",
        default="text,mtp",
        help="comma-separated component list (default: text,mtp; add vision if needed)",
    )
    parser.add_argument(
        "--overlay",
        action="append",
        default=[],
        metavar="PATH",
        help="sidecar overlay .safetensors file or directory (repeatable, applied in order)",
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="companion source: mtp=PATH (high-precision MTP) or proposal=PATH (BF16 lm_head)",
    )
    parser.add_argument(
        "--mtp-fc-format",
        default=None,
        help="optional NInfer grouped_mse format for mtp/input_projection (e.g. q8_g32_fp16)",
    )
    parser.add_argument(
        "--proposal",
        action="store_true",
        help="build indexed proposal/head (grouped_mse from BF16 source or CPU EXL3 dequant)",
    )
    parser.add_argument("--proposal-format", default="q4_g64_fp16")
    parser.add_argument("--proposal-rows", type=int, default=131072)
    parser.add_argument("--ranking", type=Path, default=DEFAULT_RANKING)
    parser.add_argument("--device", default="cpu", help="conversion device (default: cpu)")
    parser.add_argument("--rows-per-chunk", type=int, default=512)
    parser.add_argument("--max-file-bytes", type=int, default=None)
    parser.add_argument("--ignore-unmapped", action="store_true")
    args = parser.parse_args(argv)

    components = tuple(part.strip() for part in args.components.split(",") if part.strip())
    sources = _parse_sources(args.source)
    unknown = set(sources) - {"mtp", "proposal"}
    if unknown:
        raise ValueError(f"unsupported --source keys: {sorted(unknown)}")

    report = convert_checkpoint(
        args.checkpoint,
        args.output,
        name=args.name,
        preset=args.preset,
        embed_format=args.embed_format,
        components=components,
        overlays=args.overlay,
        mtp_source=sources.get("mtp"),
        mtp_fc_format=args.mtp_fc_format,
        proposal=args.proposal,
        proposal_format=args.proposal_format,
        proposal_rows=args.proposal_rows,
        proposal_source=sources.get("proposal"),
        ranking=args.ranking,
        device=args.device,
        rows_per_chunk=args.rows_per_chunk,
        max_file_bytes=args.max_file_bytes,
        ignore_unmapped=args.ignore_unmapped,
    )
    summary = {
        k: report[k]
        for k in ("output", "parameters", "objects", "formats", "payload_bytes", "seconds")
        if k in report
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
