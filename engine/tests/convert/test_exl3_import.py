from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from tools.artifact.formats import EXL3_FORMATS, exl3_k2
from tools.artifact.layouts import exl3_trellis_geometry
from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorObject, TensorSpec, binding_parts
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import ArtifactWriter
from tools.convert.exl3_import import (
    PRESET_EMBED_FORMAT,
    SUPPORTED_EMBED_FORMATS,
    _AddRecord,
    _align_config_to_disk,
    _split_qkv_assignments,
    _vision_intermediate_from_disk,
    convert_checkpoint,
    discover_modules,
    parse_semver,
    summarize_scale_forms,
    validate_exl3_config,
    windows_for,
)
from tools.convert.methods import MethodInput, PrepareRequest, import_exl3_trellis
from tools.convert.model import Model, Parameter
from tools.convert.proposal import add_exl3_proposal, add_official_proposal, add_proposal
from tools.convert.recipe import Recipe
from tools.convert.sources.exl3 import (
    ADMITTED_K2,
    MUL1_MARKER,
    Exl3ModuleInfo,
    Exl3ModulePlanes,
    dequantize_exl3_block,
    exl3_dequant_source,
    exl3_gather_dequant_source,
    exl3_source,
    unpack_sign_bitfield,
)
from tools.convert.sources.logical import array_source
from tools.convert.sources.safetensors import SafetensorsSource

N, K, TILE = 384, 128, 40  # 3x128 rows, 1x128 cols, k2=5 (2.5 bpw)


def _i32_marker(value: int) -> torch.Tensor:
    signed = value - 0x100000000 if value > 0x7FFFFFFF else value
    return torch.tensor(signed, dtype=torch.int32)


def _pack_signs_i16(signs_f16: torch.Tensor) -> torch.Tensor:
    """Pack {-1.0, +1.0} float16 signs into exllamav3 legacy int16 bitfield."""
    bits = (signs_f16.numpy() < 0).astype(np.uint16).reshape(-1, 16)
    weights = (np.uint16(1) << np.arange(16, dtype=np.uint16))[None, :]
    words = np.bitwise_or.reduce(bits * weights, axis=1).astype(np.uint16)
    return torch.from_numpy(words.view(np.int16).copy())


def _module_tensors(
    key: str,
    *,
    n: int = N,
    k: int = K,
    tile: int = TILE,
    marker: int = MUL1_MARKER,
    legacy_scales: bool = False,
    add_mcg: bool = False,
) -> dict[str, torch.Tensor]:
    k_tiles, n_tiles = k // 16, n // 16
    words = ((torch.arange(k_tiles * n_tiles * tile, dtype=torch.int64) * 3 + 1) % 32767).to(
        torch.int16
    ).view(k_tiles, n_tiles, tile)
    if legacy_scales:
        suh_signs = torch.where(
            (torch.arange(k) % 3) == 0,
            torch.tensor(-1.0, dtype=torch.float16),
            torch.tensor(1.0, dtype=torch.float16),
        )
        svh_signs = torch.where(
            (torch.arange(n) % 5) == 0,
            torch.tensor(-1.0, dtype=torch.float16),
            torch.tensor(1.0, dtype=torch.float16),
        )
        scale_map = {
            f"{key}.su": _pack_signs_i16(suh_signs),
            f"{key}.sv": _pack_signs_i16(svh_signs),
        }
    else:
        suh = (1.0 + (torch.arange(k, dtype=torch.float32) % 7) * 0.05).to(torch.float16)
        svh = (1.0 + (torch.arange(n, dtype=torch.float32) % 11) * 0.05).to(torch.float16)
        scale_map = {f"{key}.suh": suh, f"{key}.svh": svh}
    out = {
        f"{key}.trellis": words,
        **scale_map,
        f"{key}.mul1": _i32_marker(marker),
    }
    if add_mcg:
        out[f"{key}.mcg"] = _i32_marker(0xCBAC1FED)
    return out


def _write_checkpoint(
    root: Path,
    *,
    tile: int = TILE,
    marker: int = MUL1_MARKER,
    version: str = "1.6.7",
    codebook: str = "mul1",
    quant_method: str = "exl3",
    legacy_scales: bool = False,
    add_mcg: bool = False,
    unregistered: Sequence[dict[str, torch.Tensor]] = (),
):
    k_tiles, n_tiles = K // 16, N // 16
    tensors = _module_tensors(
        "proj",
        n=N,
        k=K,
        tile=tile,
        marker=marker,
        legacy_scales=legacy_scales,
        add_mcg=add_mcg,
    )
    for extra in unregistered:
        tensors.update(extra)
    save_file(tensors, str(root / "model.safetensors"))
    stored = {
        "proj.trellis": {"shape": [k_tiles, n_tiles, tile], "dtype": "i16"},
        "proj.mul1": {"shape": [], "dtype": "i32"},
    }
    if legacy_scales:
        stored["proj.su"] = {"shape": [K // 16], "dtype": "i16"}
        stored["proj.sv"] = {"shape": [N // 16], "dtype": "i16"}
    else:
        stored["proj.suh"] = {"shape": [K], "dtype": "f16"}
        stored["proj.svh"] = {"shape": [N], "dtype": "f16"}
    manifest = {
        "quant_method": quant_method,
        "version": version,
        "codebook": codebook,
        "bits": tile / 16.0,
        "tensor_storage": {"proj": {"stored_tensors": stored}},
    }
    (root / "quantization_config.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tensors


def _grid_bytes(words: torch.Tensor, a: int, b_first: int, b_last: int) -> bytes:
    return words[a, b_first:b_last].flatten().contiguous().numpy().tobytes()


def test_admitted_k2_rates_include_1_5_and_2_0_bpw(tmp_path):
    assert ADMITTED_K2 == frozenset((3, 4, 5, 6, 7, 8, 10, 12))
    for k2 in sorted(ADMITTED_K2):
        sub = tmp_path / f"k2_{k2}"
        sub.mkdir()
        _write_checkpoint(sub, tile=8 * k2)
        manifest = json.loads((sub / "quantization_config.json").read_text(encoding="utf-8"))
        with SafetensorsSource(sub) as store:
            validate_exl3_config(manifest, store)
            modules = discover_modules(store, manifest)
        info = modules["proj"]
        assert info.k2 == k2 and info.tile_u16 == 8 * k2
        assert info.format_name == f"exl3_mul1_k2_{k2}"
        assert info.format_name in EXL3_FORMATS
        assert exl3_k2(info.format_name) == k2
        geom = exl3_trellis_geometry(info.format_name, (N, K))
        assert geom.codes_bytes == (K // 16) * (N // 16) * (8 * k2) * 2


def test_config_validation_rejects_bad_version_codebook_and_mcg(tmp_path):
    for label, kwargs, match in (
        ("old_ver", {"version": "1.6.5"}, "older than required 1.6.6"),
        ("bad_cb", {"codebook": "mcg"}, "codebook == 'mul1'"),
        ("bad_method", {"quant_method": "gptq"}, "quant_method == 'exl3'"),
        ("has_mcg", {"add_mcg": True}, r"\.mcg"),
    ):
        sub = tmp_path / label
        sub.mkdir()
        _write_checkpoint(sub, **kwargs)
        manifest = json.loads((sub / "quantization_config.json").read_text(encoding="utf-8"))
        with SafetensorsSource(sub) as store:
            with pytest.raises(ValueError, match=match):
                validate_exl3_config(manifest, store)
    assert parse_semver("1.6.6") == (1, 6, 6)
    assert parse_semver("1.6.7.dev0") == (1, 6, 7)


def test_safetensors_integrity_rejects_truncation_gap_overlap_and_stale_index(tmp_path):
    # 1. Truncated payload (caught eagerly on single-file open and via validate_shards on indexed shards)
    trunc_dir = tmp_path / "trunc"
    trunc_dir.mkdir()
    _write_checkpoint(trunc_dir)
    shard = trunc_dir / "model.safetensors"
    raw = shard.read_bytes()
    shard.write_bytes(raw[:-16])
    with pytest.raises(ValueError, match="exceed payload|invalid source range"):
        with SafetensorsSource(trunc_dir) as store:
            store.validate_shards()

    trunc_idx_dir = tmp_path / "trunc_idx"
    trunc_idx_dir.mkdir()
    save_file({"a": torch.zeros(16, dtype=torch.float16)}, str(trunc_idx_dir / "part.safetensors"))
    (trunc_idx_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "part.safetensors"}}), encoding="utf-8"
    )
    p = trunc_idx_dir / "part.safetensors"
    p.write_bytes(p.read_bytes()[:-4])
    with SafetensorsSource(trunc_idx_dir) as store:
        with pytest.raises(ValueError, match="exceed payload"):
            store.validate_shards()

    # 2. Non-contiguous gap in data_offsets
    gap_dir = tmp_path / "gap"
    gap_dir.mkdir()
    hdr = json.dumps({"a": {"dtype": "F16", "shape": [4], "data_offsets": [8, 16]}}).encode()
    (gap_dir / "model.safetensors").write_bytes(
        struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 16
    )
    with SafetensorsSource(gap_dir) as store:
        with pytest.raises(ValueError, match="non-contiguous"):
            store.validate_shards()

    # 3. Overlapping data_offsets
    ov_dir = tmp_path / "overlap"
    ov_dir.mkdir()
    hdr = json.dumps(
        {
            "a": {"dtype": "F16", "shape": [4], "data_offsets": [0, 8]},
            "b": {"dtype": "F16", "shape": [4], "data_offsets": [4, 12]},
        }
    ).encode()
    (ov_dir / "model.safetensors").write_bytes(
        struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 12
    )
    with SafetensorsSource(ov_dir) as store:
        with pytest.raises(ValueError, match="overlap"):
            store.validate_shards()

    # 4. Stale model.safetensors.index.json pointing to missing tensor
    stale_dir = tmp_path / "stale"
    stale_dir.mkdir()
    save_file({"a": torch.zeros(4, dtype=torch.float16)}, str(stale_dir / "shard.safetensors"))
    (stale_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "shard.safetensors", "ghost": "shard.safetensors"}}),
        encoding="utf-8",
    )
    with SafetensorsSource(stale_dir) as store:
        with pytest.raises(ValueError, match="stale safetensors index"):
            store.validate_shards()


def test_legacy_su_sv_bitfield_unpacking_matches_exllamav3(tmp_path):
    tensors = _write_checkpoint(tmp_path, legacy_scales=True)
    manifest = json.loads((tmp_path / "quantization_config.json").read_text(encoding="utf-8"))
    with SafetensorsSource(tmp_path) as store:
        modules = discover_modules(store, manifest)
        forms = summarize_scale_forms(modules)
        assert forms == {"suh_f16": 0, "su_i16": 1, "svh_f16": 0, "sv_i16": 1}
        info = modules["proj"]
        assert info.suh_packed and info.svh_packed
        planes = Exl3ModulePlanes(store, info, {})
        _, suh_bytes, svh_bytes = planes.window(((0, N),))

    # Independent exllamav3 unpack_bf oracle formula
    def oracle_unpack(t: torch.Tensor) -> bytes:
        u16 = t.view(torch.uint16).to(torch.int)
        masks = 1 << torch.arange(16)
        expanded = ((u16.unsqueeze(-1) & masks) > 0).flatten()
        return (1.0 - expanded.to(torch.float16) * 2.0).contiguous().numpy().tobytes()

    assert suh_bytes == oracle_unpack(tensors["proj.su"])
    assert svh_bytes == oracle_unpack(tensors["proj.sv"])
    with pytest.raises(ValueError, match="expected"):
        unpack_sign_bitfield(b"\x00", 16)


def test_window_128_alignment_and_k_major_ordering(tmp_path):
    tensors = _write_checkpoint(tmp_path)
    words, suh, svh = tensors["proj.trellis"], tensors["proj.suh"], tensors["proj.svh"]
    with SafetensorsSource(tmp_path) as store:
        info = Exl3ModuleInfo("proj", N, K, TILE)
        planes = Exl3ModulePlanes(store, info, {})
        # Reordered 128-row bands
        codes, suh_bytes, svh_bytes = planes.window(((256, 384), (0, 128)))
        expected = b"".join(
            _grid_bytes(words, a, 16, 24) + _grid_bytes(words, a, 0, 8)
            for a in range(K // 16)
        )
        assert codes == expected
        assert suh_bytes == suh.numpy().tobytes()
        assert svh_bytes == (svh[256:384].numpy().tobytes() + svh[0:128].numpy().tobytes())

        # Non-128 aligned spans (even if 16-aligned!) MUST be rejected to protect had_n=128
        for bad_span in (((0, 16),), ((16, 144),), ((0, 64),), ((384, 512),)):
            with pytest.raises(ValueError, match="128-row aligned|escapes"):
                planes.window(bad_span)


def test_source_read_encoded_row_semantics_and_subspan_offset(tmp_path):
    tensors = _write_checkpoint(tmp_path)
    words, suh, svh = tensors["proj.trellis"], tensors["proj.suh"], tensors["proj.svh"]
    with SafetensorsSource(tmp_path) as store:
        info = Exl3ModuleInfo("proj", N, K, TILE)
        # Single span starting at non-zero row 128 (rows 128..384, logical length 256)
        source = exl3_source(store, info, ((128, 384),), {})
        assert source.shape == (256, K)
        # Read second half of the span: logical rows [128, 256) -> module rows [256, 384)
        sub = source.read_encoded(128, 256)
        expected = b"".join(_grid_bytes(words, a, 16, 24) for a in range(K // 16))
        assert bytes(sub.codes.numpy()) == expected
        assert torch.equal(sub.scales, suh)
        assert sub.extra == svh[256:384].numpy().tobytes()
        # Misaligned or out-of-range row reads rejected
        with pytest.raises(ValueError, match="128-row aligned"):
            source.read_encoded(0, 16)
        with pytest.raises(ValueError, match="exceeds"):
            source.read_encoded(128, 384)
        with pytest.raises(TypeError):
            source.values()


def test_import_exl3_trellis_multi_window_preserves_k_major_grid(tmp_path):
    tensors = _write_checkpoint(tmp_path)
    words = tensors["proj.trellis"]
    with SafetensorsSource(tmp_path) as store:
        info = Exl3ModuleInfo("proj", N, K, TILE)
        cache: dict = {}
        refs: dict = {}
        src_a = exl3_source(store, info, ((256, 384),), cache, refcounts=refs)
        src_b = exl3_source(store, info, ((0, 128),), cache, refcounts=refs)
        spec = TensorSpec("weight/000000", (256, K), "exl3_mul1_k2_5", "exl3_trellis_v1")
        request = PrepareRequest(
            spec,
            (MethodInput("p_a", src_a, ()), MethodInput("p_b", src_b, ())),
            {},
            {},
            device="cpu",
        )
        prepared = import_exl3_trellis(request)
        out_path = tmp_path / "multi.ninfer"
        with ArtifactWriter(
            out_path,
            [spec],
            components={"text": {"config": {}}},
            bindings={"p": {"object": spec.id}},
        ) as writer:
            prepared.produce(TensorOutput(writer, spec.id))
        assert cache == {}  # refcount hit 0 and freed plane cache
    expected_codes = b"".join(
        _grid_bytes(words, a, 16, 24) + _grid_bytes(words, a, 0, 8)
        for a in range(K // 16)
    )
    g = exl3_trellis_geometry("exl3_mul1_k2_5", (256, K))
    with Artifact(out_path) as art:
        payload = art.read_object(spec.id)
    assert payload[: g.codes_bytes] == expected_codes


def test_cpu_dequantizer_and_proposal_guard(tmp_path):
    # Test CPU dequantizer on both integer (k2=4) and half-integer (k2=5)
    for k2 in (3, 4, 5, 7, 8):
        sub = tmp_path / f"dq_{k2}"
        sub.mkdir()
        tensors = _write_checkpoint(sub, tile=8 * k2)
        info = Exl3ModuleInfo("proj", N, K, 8 * k2)
        with SafetensorsSource(sub) as store:
            grid = tensors["proj.trellis"].numpy()
            suh = tensors["proj.suh"].numpy().astype(np.float32)
            svh = tensors["proj.svh"].numpy().astype(np.float32)
            b0 = dequantize_exl3_block(grid, suh, svh, k2, 0)
            b2 = dequantize_exl3_block(grid, suh, svh, k2, 2)
            assert b0.shape == (128, K) and np.isfinite(b0).all()

            dq_src = exl3_dequant_source(store, info)
            got_row = dq_src.values(257 * K, 258 * K).numpy()
            np.testing.assert_allclose(got_row, b2[1], rtol=0, atol=0)

            ids = torch.tensor([257, 3, 260, 0], dtype=torch.int32)
            g_src = exl3_gather_dequant_source(store, info, ids)
            got = g_src.values().reshape(4, K).numpy()
            np.testing.assert_allclose(got[0], b2[1], rtol=0, atol=0)
            np.testing.assert_allclose(got[1], b0[3], rtol=0, atol=0)
            np.testing.assert_allclose(got[2], b2[4], rtol=0, atol=0)
            np.testing.assert_allclose(got[3], b0[0], rtol=0, atol=0)

    # Proposal guard: add_proposal MUST reject row-slicing an EXL3 text/output_head
    sub = tmp_path / "prop"
    sub.mkdir()
    _write_checkpoint(sub, tile=64)  # k2=8
    ranking = tmp_path / "ranking.i64"
    np.arange(N, 0, -1, dtype="<i8").tofile(ranking)
    with SafetensorsSource(sub) as store:
        info = Exl3ModuleInfo("proj", N, K, 64)
        model = Model(
            {"text": {"config": {"vocab_size": N}}, "mtp": {"config": {}, "target": "text"}},
            token_count=N,
        )
        exl3_head = exl3_source(store, info, ((0, N),), {})
        model.add(Parameter("text/output_head", (N, K), exl3_head, inputs=("text/final_hidden",)))
        recipe = Recipe(model)
        recipe.assign(
            "text/output_head",
            format="exl3_mul1_k2_8",
            layout="exl3_trellis_v1",
            method="import_exl3_trellis",
            source=exl3_head,
        )
        with pytest.raises(ValueError, match="cannot be row-sliced"):
            add_proposal(recipe, ranking=ranking, rows=16)
        with pytest.raises(ValueError, match="cannot be row-sliced"):
            add_proposal(recipe, ranking=ranking, rows=16, source=exl3_head)

        # Safe EXL3 proposal path: offline CPU dequant + grouped_mse
        add_official_proposal(recipe, ranking=ranking, rows=16, format="q4_g64_fp16")
        sel = recipe.selections["proposal/head"][0]
        assert sel.format == "q4_g64_fp16" and sel.method.__name__ == "grouped_mse"
        vals = model.parameters["proposal/head"].source.values().reshape(16, K)
        assert vals.shape == (16, K) and torch.isfinite(vals).all()

        # Safe EXL3 proposal path with explicit BF16 lm_head source
        model2 = Model(
            {"text": {"config": {"vocab_size": N}}, "mtp": {"config": {}, "target": "text"}},
            token_count=N,
        )
        model2.add(Parameter("text/output_head", (N, K), exl3_head, inputs=("text/final_hidden",)))
        recipe2 = Recipe(model2)
        recipe2.assign(
            "text/output_head",
            format="exl3_mul1_k2_8",
            layout="exl3_trellis_v1",
            method="import_exl3_trellis",
            source=exl3_head,
        )
        bf16_head = torch.arange(N * K, dtype=torch.float32).reshape(N, K).to(torch.bfloat16)
        add_exl3_proposal(
            recipe2,
            ranking=ranking,
            rows=16,
            source=array_source(bf16_head, "bf16_lm_head"),
            format="q5_g64_fp16",
        )
        sel2 = recipe2.selections["proposal/head"][0]
        assert sel2.format == "q5_g64_fp16" and sel2.method.__name__ == "grouped_mse"


def test_overlay_upgrades_bitrate_and_replaces_with_bf16(tmp_path):
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    _write_checkpoint(
        base_dir,
        tile=40,
        unregistered=[_module_tensors("layer1", n=128, k=128, tile=40)],
    )
    manifest = json.loads((base_dir / "quantization_config.json").read_text(encoding="utf-8"))

    # Overlay 1: upgrade proj from k2=5 (tile 40) to k2=8 (tile 64)
    ov_dir = tmp_path / "overlays"
    ov_dir.mkdir()
    save_file(_module_tensors("proj", n=N, k=K, tile=64), str(ov_dir / "zz-01-proj-4b.safetensors"))
    # Overlay 2: replace layer1 EXL3 with BF16 direct weight
    save_file(
        {"layer1.weight": torch.ones((128, 128), dtype=torch.bfloat16)},
        str(ov_dir / "zz-02-layer1-bf16.safetensors"),
    )

    with SafetensorsSource(base_dir) as store:
        applied = store.apply_overlay(ov_dir)
        assert "proj.trellis" in applied and "layer1.weight" in applied
        assert not store.has("layer1.trellis") and store.has("layer1.weight")
        modules = discover_modules(store, manifest, overridden_keys=frozenset(("proj", "layer1")))
        assert set(modules) == {"proj"}
        assert modules["proj"].k2 == 8 and modules["proj"].format_name == "exl3_mul1_k2_8"


def test_synthetic_end_to_end_12gb_16gb_mtp_proposal_and_cli(tmp_path):
    """Full synthetic Qwen3.5 EXL3 model converted via both convert_checkpoint() and tools.convert CLI."""
    h, inter, vocab, d = 128, 128, 128, 128
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    cfg = {
        "architectures": ["Qwen3_5ForCausalLM"],
        "hidden_size": h,
        "vocab_size": vocab,
        "num_hidden_layers": 1,
        "max_position_embeddings": 128,
        "layer_types": ["full_attention"],
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": d,
        "intermediate_size": inter,
        "tie_word_embeddings": False,
        "rope_parameters": {"partial_rotary_factor": 0.25, "mrope_section": [6, 5, 5]},
        "quantization_config": {
            "quant_method": "exl3",
            "version": "1.6.7",
            "codebook": "mul1",
            "bits": 3.0,
        },
    }
    (ckpt / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    for fname, obj in (
        ("tokenizer.json", {"model": {"vocab": {str(i): i for i in range(vocab)}}}),
        ("tokenizer_config.json", {}),
        ("generation_config.json", {}),
    ):
        (ckpt / fname).write_text(json.dumps(obj), encoding="utf-8")
    (ckpt / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")

    # Mix integer (k2=4 = 2.0b, k2=8 = 4.0b) and half-integer (k2=5 = 2.5b, k2=7 = 3.5b)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": (
            torch.randn(vocab, h, dtype=torch.float32) * 0.1
        ).to(torch.bfloat16),
        "model.norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones(h, dtype=torch.bfloat16),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(h, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_norm.weight": torch.ones(d, dtype=torch.bfloat16),
        "model.layers.0.self_attn.k_norm.weight": torch.ones(d, dtype=torch.bfloat16),
        # Unregistered MTP norms
        "mtp.pre_fc_norm_embedding.weight": torch.ones(h, dtype=torch.bfloat16),
        "mtp.pre_fc_norm_hidden.weight": torch.ones(h, dtype=torch.bfloat16),
        "mtp.norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "mtp.layers.0.input_layernorm.weight": torch.ones(h, dtype=torch.bfloat16),
        "mtp.layers.0.post_attention_layernorm.weight": torch.ones(h, dtype=torch.bfloat16),
        "mtp.layers.0.self_attn.q_norm.weight": torch.ones(d, dtype=torch.bfloat16),
        "mtp.layers.0.self_attn.k_norm.weight": torch.ones(d, dtype=torch.bfloat16),
    }
    layer_specs = [
        ("model.layers.0.self_attn.q_proj", 2 * d, h, 40),   # 2.5b (k2=5), split into query + gate
        ("model.layers.0.self_attn.k_proj", d, h, 64),       # 4.0b (k2=8)
        ("model.layers.0.self_attn.v_proj", d, h, 64),       # 4.0b (k2=8)
        ("model.layers.0.self_attn.o_proj", h, d, 56),       # 3.5b (k2=7)
        ("model.layers.0.mlp.gate_proj", inter, h, 32),      # 2.0b (k2=4) - SCP_3.00bpw rate!
        ("model.layers.0.mlp.up_proj", inter, h, 32),        # 2.0b (k2=4)
        ("model.layers.0.mlp.down_proj", h, inter, 48),      # 3.0b (k2=6)
        ("lm_head", vocab, h, 80),                           # 5.0b (k2=10)
        # MTP layer (unregistered in tensor_storage)
        ("mtp.fc", h, 2 * h, 64),
        ("mtp.layers.0.self_attn.q_proj", 2 * d, h, 64),
        ("mtp.layers.0.self_attn.k_proj", d, h, 64),
        ("mtp.layers.0.self_attn.v_proj", d, h, 64),
        ("mtp.layers.0.self_attn.o_proj", h, d, 64),
        ("mtp.layers.0.mlp.gate_proj", inter, h, 64),
        ("mtp.layers.0.mlp.up_proj", inter, h, 64),
        ("mtp.layers.0.mlp.down_proj", h, inter, 64),
    ]
    for key, n_dim, k_dim, tile in layer_specs:
        tensors.update(_module_tensors(key, n=n_dim, k=k_dim, tile=tile))
    save_file(tensors, str(ckpt / "model.safetensors"))

    # Independent high-precision MTP companion source (5.0 bpw = tile 80)
    mtp_hi = tmp_path / "mtp_5b"
    mtp_hi.mkdir()
    (mtp_hi / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    mtp_tensors = {k: v for k, v in tensors.items() if k.startswith("mtp.")}
    for key, n_dim, k_dim, _ in layer_specs:
        if key.startswith("mtp."):
            mtp_tensors.update(_module_tensors(key, n=n_dim, k=k_dim, tile=80))
    save_file(mtp_tensors, str(mtp_hi / "model.safetensors"))

    ranking = tmp_path / "ranking.i64"
    np.arange(vocab, 0, -1, dtype="<i8").tofile(ranking)

    # 1. convert_checkpoint with 12gb preset + companion 5b MTP + mtp.fc Q8 + offline CPU proposal
    out_12 = tmp_path / "model_12gb.ninfer"
    report = convert_checkpoint(
        ckpt,
        out_12,
        preset="12gb",
        components=("text", "mtp"),
        mtp_source=mtp_hi,
        mtp_fc_format="q8_g32_fp16",
        proposal=True,
        proposal_format="q4_g64_fp16",
        proposal_rows=32,
        ranking=ranking,
        device="cpu",
    )
    assert report["formats"]["q4_g64_fp16"] == 2  # token_embedding + proposal/head
    assert report["formats"]["q8_g32_fp16"] == 1  # mtp/input_projection
    assert report["formats"]["exl3_mul1_k2_4"] == 2  # 2.0 bpw gate + up
    assert report["formats"]["exl3_mul1_k2_5"] == 2  # 2.5 bpw query + gate windows
    assert report["formats"]["exl3_mul1_k2_10"] == 9  # lm_head (1) + companion 5b MTP (8 windows: q+gate+k+v+o+gate+up+down)
    with Artifact(out_12) as art:
        emb_id = binding_parts(art.directory.bindings["text/token_embedding"], art.by_id)[0][0]
        assert art.object(emb_id).format == "q4_g64_fp16"
        prop_id = binding_parts(art.directory.bindings["proposal/head"], art.by_id)[0][0]
        assert art.object(prop_id).format == "q4_g64_fp16"
        fc_id = binding_parts(art.directory.bindings["mtp/input_projection"], art.by_id)[0][0]
        assert art.object(fc_id).format == "q8_g32_fp16"
        # Verify no hadamard_signs auxiliaries were attached to EXL3 uses
        for use in art.directory.uses:
            assert "hadamard_signs" not in use.get("auxiliaries", {})

    # 2. Unified `python -m tools.convert` CLI with --recipe exl3_16gb --proposal --overlay
    ov_file = tmp_path / "zz-upgrade-down.safetensors"
    save_file(
        _module_tensors("model.layers.0.mlp.down_proj", n=h, k=inter, tile=80),
        str(ov_file),
    )
    out_cli = tmp_path / "model_16gb_cli.ninfer"
    engine_root = Path(__file__).resolve().parents[2]
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "tools.convert",
        "--model",
        str(ckpt),
        "--recipe",
        "exl3_16gb",
        "--components",
        "text,mtp",
        "--overlay",
        str(ov_file),
        "--proposal",
        "--proposal-rows",
        "32",
        "--ranking",
        str(ranking),
        "--out",
        str(out_cli),
        "--device",
        "cpu",
    ]
    proc = subprocess.run(
        cmd,
        cwd=engine_root,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert proc.returncode == 0, proc.stderr
    with Artifact(out_cli) as art:
        emb_id = binding_parts(art.directory.bindings["text/token_embedding"], art.by_id)[0][0]
        assert art.object(emb_id).format == "q6_g64_fp16"
        down_id = binding_parts(art.directory.bindings["text/layers/0/mlp/down"], art.by_id)[0][0]
        assert art.object(down_id).format == "exl3_mul1_k2_10"  # upgraded by overlay!
        assert "proposal/head" in art.directory.bindings

    # 3. Unsupported embedding format (such as q5_g64_fp16) must fail fast at convert time.
    with pytest.raises(ValueError, match="ops::embedding"):
        convert_checkpoint(
            ckpt,
            tmp_path / "bad_embed.ninfer",
            embed_format="q5_g64_fp16",
            components=("text",),
            device="cpu",
        )


def test_discover_unregistered_and_vision_helpers(tmp_path):
    extra = _module_tensors("mtp.proj", n=128, k=128, tile=64)
    _write_checkpoint(tmp_path, unregistered=[extra])
    manifest = json.loads((tmp_path / "quantization_config.json").read_text(encoding="utf-8"))
    with SafetensorsSource(tmp_path) as store:
        modules = discover_modules(store, manifest)
    assert set(modules) == {"proj", "mtp.proj"}
    assert modules["mtp.proj"].k2 == 8

    # Vision intermediate alignment helper
    vis_mods = {
        "model.visual.blocks.0.mlp.linear_fc1": Exl3ModuleInfo("fc1", 4352, 1152, 96),
        "model.visual.blocks.0.mlp.linear_fc2": Exl3ModuleInfo("fc2", 1152, 4352, 96),
    }
    assert _vision_intermediate_from_disk(vis_mods) == 4352
    (tmp_path / "config.json").write_text(
        json.dumps({"vision_config": {"intermediate_size": 4304}}), encoding="utf-8"
    )
    with SafetensorsSource(tmp_path) as store:
        corr = _align_config_to_disk(store, ("text", "vision"), vis_mods)
        assert corr == {"vision_config.intermediate_size": [4304, 4352]}
        assert store.config["vision_config"]["intermediate_size"] == 4352

    # Vision split qkv mapping (128-aligned height=128)
    base = "model.visual.blocks.0"
    with SafetensorsSource(tmp_path) as store:
        records = {
            "vision/layers/0/attention/query": _AddRecord(
                f"{base}.attn.qkv.weight", (128, 128), 0, ((0, 128),), False, store
            ),
            "vision/layers/0/attention/key": _AddRecord(
                f"{base}.attn.qkv.weight", (128, 128), 0, ((128, 256),), False, store
            ),
            "vision/layers/0/attention/value": _AddRecord(
                f"{base}.attn.qkv.weight", (128, 128), 0, ((256, 384),), False, store
            ),
        }
    qkv_mods = {
        f"{base}.attn.{c}_proj": Exl3ModuleInfo(f"{base}.attn.{c}_proj", 128, 128, 96)
        for c in "qkv"
    }
    assert _split_qkv_assignments(records, qkv_mods) == {
        "vision/layers/0/attention/query": (f"{base}.attn.q_proj", ((0, 128),)),
        "vision/layers/0/attention/key": (f"{base}.attn.k_proj", ((0, 128),)),
        "vision/layers/0/attention/value": (f"{base}.attn.v_proj", ((0, 128),)),
    }

    # windows_for enforces 128-row alignment
    info = Exl3ModuleInfo("proj", 384, 128, 40)
    with SafetensorsSource(tmp_path) as store:
        assert windows_for(_AddRecord("proj", (128, 128), 128 * 128, None, False, store), info) == (
            (128, 256),
        )
        assert windows_for(_AddRecord("proj", (16, 128), 0, None, False, store), info) is None
        assert windows_for(_AddRecord("proj", (128, 128), 16 * 128, None, False, store), info) is None


def test_embed_format_presets_and_validation():
    assert PRESET_EMBED_FORMAT["12gb"] == "q4_g64_fp16"
    assert PRESET_EMBED_FORMAT["16gb"] == "q6_g64_fp16"
    assert PRESET_EMBED_FORMAT["bf16"] == "bf16"
    assert set(PRESET_EMBED_FORMAT.values()).issubset(SUPPORTED_EMBED_FORMATS)
    assert "q5_g64_fp16" not in SUPPORTED_EMBED_FORMATS
