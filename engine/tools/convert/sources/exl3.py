"""EXL3 (QTIP mul1 Trellis) module planes, 128-row aligned window sources, and CPU dequantizer.

A stored EXL3 mul1 linear carries:
- ``<key>.trellis``: int16/uint16 grid of shape ``[k / 16, n / 16, 8 * k2]`` where
  ``k2 = 2 * K_int + half_k`` in ``{3, 4, 5, 6, 7, 8, 10, 12}``.
- ``<key>.suh`` (fp16, length ``k``) or legacy ``<key>.su`` (int16 packed sign bitfield,
  length ``k / 16``, 1 bit per sign unpacked to ``{+1.0, -1.0}`` in fp16).
- ``<key>.svh`` (fp16, length ``n``) or legacy ``<key>.sv`` (int16 packed sign bitfield,
  length ``n / 16``).
- ``<key>.mul1``: int32 codebook marker equal to ``0x83DCD12D`` (validated and stripped).

Both input (``k``) and output (``n``) axes are rotated by 128-wide block-diagonal Walsh-Hadamard
transforms during quantization, so row-window slicing along ``n`` is mathematically exact if and
only if every span begins and ends on a 128-row boundary.

The mul1 codebook constants (0x83DCD12D, 0x1EEE, 0xC931) and 16x16 trellis tile layout follow
turboderp-org/exllamav3 (Copyright (c) 2025 Turboderp, MIT License).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Sequence

import numpy as np
import torch

from .logical import EncodedRows, LogicalSource
from .safetensors import SafetensorsSource

MUL1_MARKER = 0x83DCD12D
ADMITTED_K2 = frozenset((3, 4, 5, 6, 7, 8, 10, 12))
ADMITTED_TILES = frozenset(8 * k2 for k2 in ADMITTED_K2)
HADAMARD_BLOCK = 128


def unpack_sign_bitfield(raw: bytes, length: int) -> bytes:
    """Unpack legacy EXL3 int16 bitfield (.su / .sv) into fp16 {-1.0, +1.0} vector bytes.

    Each uint16 word packs 16 signs (LSB first): bit 0 -> +1.0f16, bit 1 -> -1.0f16,
    matching exllamav3 ``LinearEXL3.unpack_bf``.
    """
    if length <= 0 or length % 16 != 0:
        raise ValueError(f"packed sign bitfield length must be a positive multiple of 16, got {length}")
    expected_bytes = (length // 16) * 2
    if len(raw) != expected_bytes:
        raise ValueError(
            f"packed sign bitfield has {len(raw)} bytes, expected {expected_bytes} for {length} signs"
        )
    words = np.frombuffer(raw, dtype="<u2")
    bits = (words[:, None] >> np.arange(16, dtype=np.uint16)[None, :]) & np.uint16(1)
    signs = (1.0 - bits.reshape(-1).astype(np.float16) * np.float16(2.0)).astype("<f2")
    return signs.tobytes()


@lru_cache(maxsize=1)
def _mul1_lut() -> np.ndarray:
    """65536-entry fp16 lookup table for the EXL3 mul1 (cb=2) procedural codebook."""
    idx = np.arange(65536, dtype=np.uint32)
    prod = (idx * np.uint32(MUL1_MARKER)) & np.uint32(0xFFFFFFFF)
    bsum = (
        (prod & np.uint32(0xFF))
        + ((prod >> np.uint32(8)) & np.uint32(0xFF))
        + ((prod >> np.uint32(16)) & np.uint32(0xFF))
        + ((prod >> np.uint32(24)) & np.uint32(0xFF))
    )
    k_inv = float(np.uint16(0x1EEE).view(np.float16))
    k_bias = float(np.uint16(0xC931).view(np.float16))
    return ((1024.0 + bsum.astype(np.float64)) * k_inv + k_bias).astype(np.float16)


@lru_cache(maxsize=1)
def _tensor_core_perm_coords() -> tuple[np.ndarray, np.ndarray]:
    """Row and column coordinates in a 16x16 tile for trellis positions 0..255."""
    perm_r = np.empty(256, dtype=np.int32)
    perm_c = np.empty(256, dtype=np.int32)
    for lane in range(32):
        r0 = (lane % 4) * 2
        c0 = lane // 4
        coords = (
            (r0, c0),
            (r0 + 1, c0),
            (r0 + 8, c0),
            (r0 + 9, c0),
            (r0, c0 + 8),
            (r0 + 1, c0 + 8),
            (r0 + 8, c0 + 8),
            (r0 + 9, c0 + 8),
        )
        for q, (r, c) in enumerate(coords):
            perm_r[lane * 8 + q] = r
            perm_c[lane * 8 + q] = c
    return perm_r, perm_c


@lru_cache(maxsize=1)
def _hadamard_128() -> np.ndarray:
    """Normalized 128x128 symmetric Walsh-Hadamard matrix (H / sqrt(128)) in float32."""
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(128.0)).astype(np.float32)


@lru_cache(maxsize=16)
def _bitstream_schedule(k2: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precomputed (i0, i1, shift) arrays for extracting 256 16-bit codebook indices per tile."""
    if k2 not in ADMITTED_K2:
        raise ValueError(f"unsupported EXL3 mul1 rate k2={k2}")
    words = 4 * k2
    t = np.arange(256, dtype=np.int64)
    if (k2 & 1) == 0:
        bits = k2 // 2
        b1 = t * bits + bits + 256 * bits
    else:
        ka = k2 // 2
        j = t // 2
        b1 = np.where((t & 1) == 0, j * k2 + ka, (j + 1) * k2) + 128 * k2
    b0 = b1 - 16
    i0 = (b0 // 32) % words
    i1 = ((b1 - 1) // 32) % words
    shift = ((((b1 - 1) // 32) + 1) * 32 - b1).astype(np.uint64)
    return i0, i1, shift


def dequantize_exl3_block(
    trellis_grid: np.ndarray,
    suh_f32: np.ndarray,
    svh_f32: np.ndarray,
    k2: int,
    block_index: int,
) -> np.ndarray:
    """Dequantize one 128-row output block ``[block*128 : (block+1)*128, K]`` on CPU.

    ``trellis_grid`` has shape ``[K/16, N/16, 8*k2]`` (dtype ``<u2`` or ``<i2``).
    Returns a contiguous float32 array of shape ``[128, K]``.
    """
    kt, nt, tile_u16 = trellis_grid.shape
    k = kt * 16
    n = nt * 16
    if tile_u16 != 8 * k2:
        raise ValueError(f"trellis tile width {tile_u16} disagrees with k2={k2}")
    if k % HADAMARD_BLOCK != 0 or n % HADAMARD_BLOCK != 0:
        raise ValueError(f"EXL3 Hadamard dequantization requires 128-aligned [N, K], got [{n}, {k}]")
    tile_n_start = block_index * 8
    tile_n_end = tile_n_start + 8
    if not 0 <= tile_n_start < tile_n_end <= nt:
        raise ValueError(f"block_index {block_index} out of range for N={n}")

    slab = np.ascontiguousarray(trellis_grid[:, tile_n_start:tile_n_end, :])
    u32 = slab.view("<u4").reshape(kt * 8, 4 * k2)
    i0, i1, shift = _bitstream_schedule(k2)
    a = u32[:, i0].astype(np.uint64)
    b = u32[:, i1].astype(np.uint64)
    w_idx = (((a << np.uint64(32)) | b) >> shift[None, :]) & np.uint64(0xFFFF)

    decoded = _mul1_lut()[w_idx.astype(np.int32)]  # [kt*8, 256] fp16
    perm_r, perm_c = _tensor_core_perm_coords()
    tiles = np.empty((kt * 8, 16, 16), dtype=np.float16)
    tiles[:, perm_r, perm_c] = decoded
    # [kt, 8, 16, 16] -> [K, 128] float32
    w = tiles.reshape(kt, 8, 16, 16).transpose(0, 2, 1, 3).reshape(k, 128).astype(np.float32)

    h128 = _hadamard_128()
    w = (h128 @ w.reshape(k // 128, 128, 128)).reshape(k, 128)
    w *= suh_f32[:, None]
    w = w @ h128.T
    row0 = block_index * 128
    w *= svh_f32[row0 : row0 + 128][None, :]
    return np.ascontiguousarray(w.T)


@dataclass(frozen=True)
class Exl3ModuleInfo:
    """Validated metadata for one stored EXL3 mul1 module."""

    key: str
    n: int
    k: int
    tile_u16: int
    suh_key: str = ""
    svh_key: str = ""
    suh_packed: bool = False
    svh_packed: bool = False

    def __post_init__(self) -> None:
        if not self.suh_key:
            object.__setattr__(self, "suh_key", self.key + (".su" if self.suh_packed else ".suh"))
        if not self.svh_key:
            object.__setattr__(self, "svh_key", self.key + (".sv" if self.svh_packed else ".svh"))

    @property
    def k2(self) -> int:
        return self.tile_u16 // 8

    @property
    def bpw(self) -> float:
        return self.k2 / 2.0

    @property
    def half_k(self) -> bool:
        return (self.k2 & 1) != 0

    @property
    def format_name(self) -> str:
        return f"exl3_mul1_k2_{self.k2}"


class Exl3ModulePlanes:
    """Lazy raw-byte holder for one stored EXL3 module with refcounted cache eviction."""

    def __init__(
        self,
        store: SafetensorsSource,
        info: Exl3ModuleInfo,
        cache: dict[str, tuple[bytes, bytes, bytes]],
        refcounts: dict[str, int] | None = None,
    ) -> None:
        self.store = store
        self.info = info
        self.cache = cache
        self._refcounts = refcounts
        self._released = False
        if self._refcounts is not None:
            self._refcounts[self.info.key] = self._refcounts.get(self.info.key, 0) + 1

    @property
    def planes(self) -> tuple[bytes, bytes, bytes]:
        hit = self.cache.get(self.info.key)
        if hit is not None:
            return hit
        base = self.info.key
        trellis = self.store.read_raw(base + ".trellis")
        suh_raw = self.store.read_raw(self.info.suh_key)
        svh_raw = self.store.read_raw(self.info.svh_key)
        suh = unpack_sign_bitfield(suh_raw, self.info.k) if self.info.suh_packed else suh_raw
        svh = unpack_sign_bitfield(svh_raw, self.info.n) if self.info.svh_packed else svh_raw

        expected_trellis = (self.info.k // 16) * (self.info.n // 16) * self.info.tile_u16 * 2
        if len(trellis) != expected_trellis:
            raise ValueError(
                f"{base}: trellis payload is {len(trellis)} bytes, "
                f"expected {expected_trellis} for [{self.info.n}, {self.info.k}] "
                f"at tile {self.info.tile_u16}"
            )
        if len(suh) != self.info.k * 2 or len(svh) != self.info.n * 2:
            raise ValueError(
                f"{base}: unpacked scale planes have [{len(suh) // 2}, {len(svh) // 2}] fp16 values, "
                f"expected [{self.info.k}, {self.info.n}]"
            )
        hit = (trellis, suh, svh)
        self.cache[self.info.key] = hit
        return hit

    def window(self, spans: Sequence[tuple[int, int]]) -> tuple[bytes, bytes, bytes]:
        """Return ``(codes, suh, svh)`` for 128-row aligned output spans in k-major grid order.

        Every span ``[first, last)`` must be aligned to ``HADAMARD_BLOCK`` (128) rows because
        EXL3 applies a 128-wide block-diagonal Hadamard rotation across the output dimension.
        The emitted trellis grid has shape ``[k / 16, sum(span_rows) / 16, tile_u16]``.
        """
        info = self.info
        if not spans:
            raise ValueError(f"{info.key}: empty EXL3 window")
        trellis, suh, svh = self.planes
        k_tiles = info.k // 16
        n_tiles = info.n // 16
        block_rows: list[int] = []
        svh_parts: list[bytes] = []
        for first, last in spans:
            if first % HADAMARD_BLOCK or (last - first) % HADAMARD_BLOCK or last - first <= 0:
                raise ValueError(
                    f"{info.key}: span [{first}, {last}) must be nonempty and 128-row aligned "
                    f"(output Hadamard block size is {HADAMARD_BLOCK})"
                )
            if not 0 <= first < last <= info.n:
                raise ValueError(
                    f"{info.key}: span [{first}, {last}) escapes the module's {info.n} rows"
                )
            block_rows.extend(range(first // 16, last // 16))
            svh_parts.append(svh[first * 2 : last * 2])

        if len(spans) == 1 and spans[0] == (0, info.n):
            return trellis, suh, svh

        grid = np.frombuffer(trellis, dtype="<u2").reshape(k_tiles, n_tiles, info.tile_u16)
        if len(spans) == 1:
            first, last = spans[0]
            sliced = np.ascontiguousarray(grid[:, first // 16 : last // 16, :])
        else:
            sliced = np.ascontiguousarray(grid[:, block_rows, :])
        return sliced.tobytes(), suh, b"".join(svh_parts)

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        if self._refcounts is None:
            self.cache.pop(self.info.key, None)
            return
        remaining = self._refcounts.get(self.info.key, 1) - 1
        if remaining <= 0:
            self._refcounts.pop(self.info.key, None)
            self.cache.pop(self.info.key, None)
        else:
            self._refcounts[self.info.key] = remaining


class Exl3Source:
    """Logical EXL3 window view over 128-row aligned spans of one stored EXL3 module.

    Refuses value reads so CPU relocation never silently decodes weights.
    ``read_encoded(begin_row, end_row)`` follows ``LogicalSource.read_encoded`` row-index
    semantics.
    """

    def __init__(
        self,
        shape: tuple[int, int],
        label: str,
        module_key: str,
        spans: tuple[tuple[int, int], ...],
        planes: Exl3ModulePlanes,
        format_name: str,
    ) -> None:
        self.shape = tuple(shape)
        self.label = label
        self.exl3_module_key = module_key
        self.exl3_spans = tuple(spans)
        self.exl3_planes = planes
        self.exl3_format = format_name
        self.weight_divisor = None
        self.input_divisor = None

    def values(self, begin: int = 0, end: int | None = None) -> torch.Tensor:
        raise TypeError(
            f"{self.label}: EXL3 sources are stored trellis byte streams and cannot be row-sliced "
            "or read as dense values; use an explicit float source or offline dequantizer"
        )

    def read_values(self, begin: int, end: int) -> torch.Tensor:
        raise TypeError(f"{self.label}: EXL3 sources are stored trellis byte streams")

    def read_encoded(self, begin_row: int, end_row: int) -> EncodedRows:
        """Read 128-aligned logical rows ``[begin_row, end_row)`` in k-major trellis form."""
        n_rows = self.shape[0]
        if not 0 <= begin_row < end_row <= n_rows:
            raise ValueError(
                f"{self.label}: encoded row range [{begin_row}, {end_row}) exceeds [0, {n_rows})"
            )
        if begin_row % HADAMARD_BLOCK or (end_row - begin_row) % HADAMARD_BLOCK:
            raise ValueError(
                f"{self.label}: encoded row range [{begin_row}, {end_row}) must be 128-row aligned"
            )
        chosen: list[tuple[int, int]] = []
        cursor = 0
        for first, last in self.exl3_spans:
            span_len = last - first
            if cursor >= end_row:
                break
            if cursor + span_len > begin_row:
                lo = first + max(0, begin_row - cursor)
                hi = min(last, first + (end_row - cursor))
                chosen.append((lo, hi))
            cursor += span_len
        codes, suh, svh = self.exl3_planes.window(chosen)
        return EncodedRows(
            self.exl3_planes.info.format_name,
            torch.frombuffer(bytearray(codes), dtype=torch.uint8),
            torch.frombuffer(bytearray(suh), dtype=torch.float16),
            None,
            svh,
        )


def exl3_source(
    store: SafetensorsSource,
    info: Exl3ModuleInfo,
    spans: Sequence[tuple[int, int]],
    cache: dict[str, tuple[bytes, bytes, bytes]],
    refcounts: dict[str, int] | None = None,
) -> Exl3Source:
    """Build an EXL3 encoded-read source for 128-aligned row spans of a stored module."""
    planes = Exl3ModulePlanes(store, info, cache, refcounts=refcounts)
    row_count = sum(last - first for first, last in spans)
    label = (
        f"{store.path}:{info.key}[spans "
        + ", ".join(f"{first}:{last}" for first, last in spans)
        + f" of {info.n}]"
    )
    return Exl3Source(
        (row_count, info.k),
        label,
        info.key,
        tuple(spans),
        planes,
        info.format_name,
    )


def exl3_dequant_source(
    store: SafetensorsSource,
    info: Exl3ModuleInfo,
    *,
    max_cached_blocks: int = 128,
) -> LogicalSource:
    """Pure-CPU lazy dequantizing ``LogicalSource`` for an EXL3 mul1 module.

    Decodes only the 128-row output Hadamard blocks touched by each ``values(begin, end)`` call
    using a bounded LRU block cache. Used when a downstream target (such as ``proposal/head``
    or an explicitly re-quantized ``mtp/input_projection``) requires dense float rows from an
    EXL3-only checkpoint.
    """
    cache: dict[str, tuple[bytes, bytes, bytes]] = {}
    planes = Exl3ModulePlanes(store, info, cache)
    block_cache: OrderedDict[int, np.ndarray] = OrderedDict()
    parsed: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def _arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not parsed:
            trellis, suh, svh = planes.planes
            grid = np.frombuffer(trellis, dtype="<u2").reshape(
                info.k // 16, info.n // 16, info.tile_u16
            )
            suh_f32 = np.frombuffer(suh, dtype="<f2").astype(np.float32)
            svh_f32 = np.frombuffer(svh, dtype="<f2").astype(np.float32)
            parsed.append((grid, suh_f32, svh_f32))
        return parsed[0]

    def _get_block(block_idx: int) -> np.ndarray:
        hit = block_cache.get(block_idx)
        if hit is not None:
            block_cache.move_to_end(block_idx)
            return hit
        grid, suh_f32, svh_f32 = _arrays()
        block = dequantize_exl3_block(grid, suh_f32, svh_f32, info.k2, block_idx)
        block_cache[block_idx] = block
        if len(block_cache) > max_cached_blocks:
            block_cache.popitem(last=False)
        return block

    def read(begin: int, end: int) -> torch.Tensor:
        if begin == end:
            return torch.empty(0, dtype=torch.float32)
        k = info.k
        first_row = begin // k
        last_row = (end - 1) // k
        out = np.empty(end - begin, dtype=np.float32)
        dst = 0
        for row in range(first_row, last_row + 1):
            block = _get_block(row // HADAMARD_BLOCK)
            row_vec = block[row % HADAMARD_BLOCK]
            col_lo = begin - row * k if row == first_row else 0
            col_hi = end - row * k if row == last_row else k
            count = col_hi - col_lo
            out[dst : dst + count] = row_vec[col_lo:col_hi]
            dst += count
        return torch.from_numpy(out)

    return LogicalSource((info.n, info.k), f"dequant_exl3({store.path}:{info.key})", read)


def exl3_gather_dequant_source(
    store: SafetensorsSource,
    info: Exl3ModuleInfo,
    row_ids: torch.Tensor | Sequence[int],
    *,
    max_cached_blocks: int = 256,
) -> LogicalSource:
    """Pure-CPU gathered dequantizing ``LogicalSource`` for an EXL3 module (e.g. proposal/head).

    Frequency-sorted shortlists scatter row indices across nearly every 128-row Hadamard block,
    so chunk-by-chunk LRU decoding would repeatedly decode the same blocks. Instead, on first
    multi-row read this decodes each touched 128-row block at most once in ascending block order
    and scatters the selected rows into one compact host buffer (float16 above 32M elements,
    matching EXL3's native half weight precision in ~1.25 GiB for 131K x 5120; float32 for
    smaller matrices), releasing the trellis immediately after scatter.
    """
    del max_cached_blocks
    ids = np.asarray(
        row_ids.detach().cpu().numpy() if isinstance(row_ids, torch.Tensor) else row_ids,
        dtype=np.int64,
    ).reshape(-1)
    if ids.size == 0 or int(ids.min()) < 0 or int(ids.max()) >= info.n:
        raise ValueError(f"{info.key}: gather indices outside [0, {info.n})")

    total_elements = int(ids.size) * info.k
    buffer_holder: list[np.ndarray | None] = [None]

    def _materialize_all() -> np.ndarray:
        buf = buffer_holder[0]
        if buf is not None:
            return buf
        cache: dict[str, tuple[bytes, bytes, bytes]] = {}
        planes = Exl3ModulePlanes(store, info, cache)
        trellis, suh, svh = planes.planes
        grid = np.frombuffer(trellis, dtype="<u2").reshape(
            info.k // 16, info.n // 16, info.tile_u16
        )
        suh_f32 = np.frombuffer(suh, dtype="<f2").astype(np.float32)
        svh_f32 = np.frombuffer(svh, dtype="<f2").astype(np.float32)

        by_block: dict[int, list[tuple[int, int]]] = {}
        for local_i, orig_row in enumerate(ids.tolist()):
            b, r = divmod(orig_row, HADAMARD_BLOCK)
            by_block.setdefault(b, []).append((local_i, r))

        out_dtype = np.float16 if total_elements > 32_000_000 else np.float32
        out = np.empty((int(ids.size), info.k), dtype=out_dtype)
        for block_idx in sorted(by_block):
            block = dequantize_exl3_block(grid, suh_f32, svh_f32, info.k2, block_idx)
            items = by_block[block_idx]
            dst_idx = [p[0] for p in items]
            src_idx = [p[1] for p in items]
            out[dst_idx] = block[src_idx].astype(out_dtype, copy=False)
        planes.release()
        buffer_holder[0] = out
        return out

    def read(begin: int, end: int) -> torch.Tensor:
        if begin == end:
            return torch.empty(0, dtype=torch.float32)
        # Fast preflight probe (e.g. methods._preflight reading values(0, 1)) avoids decoding
        # all 1,940 blocks before ArtifactWriter even opens.
        if buffer_holder[0] is None and (end - begin) <= info.k:
            k = info.k
            r0 = begin // k
            r1 = (end - 1) // k
            if r0 == r1:
                cache: dict[str, tuple[bytes, bytes, bytes]] = {}
                planes = Exl3ModulePlanes(store, info, cache)
                trellis, suh, svh = planes.planes
                grid = np.frombuffer(trellis, dtype="<u2").reshape(
                    info.k // 16, info.n // 16, info.tile_u16
                )
                suh_f32 = np.frombuffer(suh, dtype="<f2").astype(np.float32)
                svh_f32 = np.frombuffer(svh, dtype="<f2").astype(np.float32)
                orig_row = int(ids[r0])
                block = dequantize_exl3_block(
                    grid, suh_f32, svh_f32, info.k2, orig_row // HADAMARD_BLOCK
                )
                planes.release()
                c0, c1 = begin - r0 * k, end - r0 * k
                return torch.from_numpy(block[orig_row % HADAMARD_BLOCK, c0:c1].copy())
        buf = _materialize_all()
        flat = buf.reshape(-1)[begin:end]
        result = torch.from_numpy(flat.astype(np.float32, copy=True))
        if end == total_elements:
            buffer_holder[0] = None
        return result

    return LogicalSource(
        (int(ids.size), info.k),
        f"dequant_exl3_gather({store.path}:{info.key}, {ids.size} rows)",
        read,
    )
