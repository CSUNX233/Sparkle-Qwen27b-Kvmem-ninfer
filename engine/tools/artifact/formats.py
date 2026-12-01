"""Closed registry of persistent NInfer tensor numeric formats."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from types import MappingProxyType
from typing import TypeAlias


@dataclass(frozen=True, slots=True)
class DirectFormat:
    """One fixed-width word per logical tensor element."""

    name: str
    word_bytes: int


@dataclass(frozen=True, slots=True)
class QuantFormat:
    """Signed grouped codes with one binary16 multiplier per group."""

    name: str
    bits: int
    group_size: int
    qmin: int
    qmax: int


@dataclass(frozen=True, slots=True)
class Nvfp4Format:
    """E2M1 weights with one E4M3FN scale word per K-axis group."""

    name: str
    group_size: int


@dataclass(frozen=True, slots=True)
class Fp8RowFormat:
    """E4M3FN weights with one BF16 multiplier per logical row."""

    name: str


@dataclass(frozen=True, slots=True)
class GgufFormat:
    """One ggml block type, stored as the exporter wrote its blocks: whole blocks per row.

    `ggml_type` is the block type's id in the GGUF tensor directory. A row of K elements is
    K / block_elements consecutive blocks of block_bytes each, so a row subset is a byte copy.
    """

    name: str
    ggml_type: int
    block_elements: int
    block_bytes: int


@dataclass(frozen=True, slots=True)
class Exl3Format:
    """EXL3 (QTIP trellis, mul1 codebook) weights kept byte for byte.

    `k2` is the half-bit rate `tile_u16 // 8 = 2 * K_int + half_k`: integer K=2..6
    (`k2 = 4, 6, 8, 10, 12`) plus half-integer 1.5 / 2.5 / 3.5 bpw (`k2 = 3, 5, 7`).
    Each 16x16 trellis tile stores `8 * k2` uint16 words, accompanied by fp16 `suh`
    (length K) and fp16 `svh` (length N) vectors.
    """

    name: str
    k2: int

    @property
    def bpw(self) -> float:
        return self.k2 / 2.0

    @property
    def tile_u16(self) -> int:
        return 8 * self.k2

    @property
    def half_k(self) -> bool:
        return (self.k2 & 1) != 0


NumericFormat: TypeAlias = (
    DirectFormat | QuantFormat | Nvfp4Format | Fp8RowFormat | GgufFormat | Exl3Format
)


BF16 = DirectFormat("bf16", 2)
FP32 = DirectFormat("fp32", 4)
INT32 = DirectFormat("int32", 4)

Q4_G64_FP16 = QuantFormat("q4_g64_fp16", 4, 64, -8, 7)
Q5_G64_FP16 = QuantFormat("q5_g64_fp16", 5, 64, -16, 15)
Q6_G64_FP16 = QuantFormat("q6_g64_fp16", 6, 64, -32, 31)
Q8_G32_FP16 = QuantFormat("q8_g32_fp16", 8, 32, -127, 127)
# Ternary: two-bit two's-complement codes over {-1, 0, +1} (0b10 is outside the language),
# one binary16 multiplier per 128 columns; the native form of ternary checkpoints.
T2_G128_FP16 = QuantFormat("t2_g128_fp16", 2, 128, -1, 1)
NVFP4 = Nvfp4Format("nvfp4", 16)
FP8_E4M3FN_ROW_BF16 = Fp8RowFormat("fp8_e4m3fn_row_bf16")

# EXL3 mul1-codebook rates: integer K=2..6 (k2=4,6,8,10,12) and half-integer
# 1.5/2.5/3.5 bpw (k2=3,5,7).
EXL3_MUL1_K2_3 = Exl3Format("exl3_mul1_k2_3", 3)
EXL3_MUL1_K2_4 = Exl3Format("exl3_mul1_k2_4", 4)
EXL3_MUL1_K2_5 = Exl3Format("exl3_mul1_k2_5", 5)
EXL3_MUL1_K2_6 = Exl3Format("exl3_mul1_k2_6", 6)
EXL3_MUL1_K2_7 = Exl3Format("exl3_mul1_k2_7", 7)
EXL3_MUL1_K2_8 = Exl3Format("exl3_mul1_k2_8", 8)
EXL3_MUL1_K2_10 = Exl3Format("exl3_mul1_k2_10", 10)
EXL3_MUL1_K2_12 = Exl3Format("exl3_mul1_k2_12", 12)

# ggml block types (ggml-common.h), kept byte for byte.
GGUF_Q2_K = GgufFormat("gguf_q2_k", 10, 256, 84)
GGUF_Q3_K = GgufFormat("gguf_q3_k", 11, 256, 110)
GGUF_Q4_K = GgufFormat("gguf_q4_k", 12, 256, 144)
GGUF_Q5_K = GgufFormat("gguf_q5_k", 13, 256, 176)
GGUF_Q6_K = GgufFormat("gguf_q6_k", 14, 256, 210)
GGUF_IQ2_XXS = GgufFormat("gguf_iq2_xxs", 16, 256, 66)
GGUF_IQ2_XS = GgufFormat("gguf_iq2_xs", 17, 256, 74)
GGUF_IQ3_XXS = GgufFormat("gguf_iq3_xxs", 18, 256, 98)
GGUF_IQ1_S = GgufFormat("gguf_iq1_s", 19, 256, 50)
GGUF_IQ4_NL = GgufFormat("gguf_iq4_nl", 20, 32, 18)
GGUF_IQ3_S = GgufFormat("gguf_iq3_s", 21, 256, 110)
GGUF_IQ2_S = GgufFormat("gguf_iq2_s", 22, 256, 82)
GGUF_IQ4_XS = GgufFormat("gguf_iq4_xs", 23, 256, 136)
GGUF_IQ1_M = GgufFormat("gguf_iq1_m", 29, 256, 56)
GGUF_Q8_0 = GgufFormat("gguf_q8_0", 8, 32, 34)


DIRECT_FORMATS = MappingProxyType({item.name: item for item in (BF16, FP32, INT32)})
QUANT_FORMATS = MappingProxyType(
    {
        item.name: item
        for item in (Q4_G64_FP16, Q5_G64_FP16, Q6_G64_FP16, Q8_G32_FP16, T2_G128_FP16)
    }
)
NVFP4_FORMATS = MappingProxyType({NVFP4.name: NVFP4})
FP8_ROW_FORMATS = MappingProxyType({FP8_E4M3FN_ROW_BF16.name: FP8_E4M3FN_ROW_BF16})
EXL3_FORMATS = MappingProxyType(
    {
        item.name: item
        for item in (
            EXL3_MUL1_K2_3,
            EXL3_MUL1_K2_4,
            EXL3_MUL1_K2_5,
            EXL3_MUL1_K2_6,
            EXL3_MUL1_K2_7,
            EXL3_MUL1_K2_8,
            EXL3_MUL1_K2_10,
            EXL3_MUL1_K2_12,
        )
    }
)
EXL3_FORMATS_BY_K2 = MappingProxyType(
    {item.k2: item for item in EXL3_FORMATS.values()}
)
GGUF_FORMATS = MappingProxyType(
    {
        item.name: item
        for item in (
            GGUF_Q2_K,
            GGUF_Q3_K,
            GGUF_Q4_K,
            GGUF_Q5_K,
            GGUF_Q6_K,
            GGUF_IQ2_XXS,
            GGUF_IQ2_XS,
            GGUF_IQ3_XXS,
            GGUF_IQ1_S,
            GGUF_IQ4_NL,
            GGUF_IQ3_S,
            GGUF_IQ2_S,
            GGUF_IQ4_XS,
            GGUF_IQ1_M,
            GGUF_Q8_0,
        )
    }
)
GGUF_FORMATS_BY_TYPE = MappingProxyType(
    {item.ggml_type: item for item in GGUF_FORMATS.values()}
)
NUMERIC_FORMATS = MappingProxyType(
    {
        **DIRECT_FORMATS,
        **QUANT_FORMATS,
        **NVFP4_FORMATS,
        **FP8_ROW_FORMATS,
        **EXL3_FORMATS,
        **GGUF_FORMATS,
    }
)


_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def decode_e2m1_word(word: int) -> float:
    """Decode one exact four-bit E2M1 word, including signed zero."""

    if type(word) is not int or not 0 <= word <= 0xF:
        raise ValueError("E2M1 word must be an integer in [0, 15]")
    magnitude = _E2M1_MAGNITUDES[word & 0x7]
    return math.copysign(magnitude, -1.0 if word & 0x8 else 1.0)


def decode_e4m3fn_word(word: int) -> float:
    """Decode one exact eight-bit E4M3FN word."""

    if type(word) is not int or not 0 <= word <= 0xFF:
        raise ValueError("E4M3FN word must be an integer in [0, 255]")
    sign = -1.0 if word & 0x80 else 1.0
    exponent = (word >> 3) & 0xF
    fraction = word & 0x7
    if exponent == 0:
        if fraction == 0:
            return math.copysign(0.0, sign)
        return sign * fraction * (2.0**-9)
    if exponent == 0xF and fraction == 0x7:
        return math.copysign(math.nan, sign)
    return sign * (1.0 + fraction / 8.0) * (2.0 ** (exponent - 7))


def valid_nvfp4_scale_word(word: int) -> bool:
    """Return whether *word* is an admitted nonnegative finite E4M3FN scale."""

    return type(word) is int and 0 <= word <= 0xFF and word & 0x80 == 0 and word != 0x7F


def valid_fp8_weight_word(word: int) -> bool:
    """Return whether *word* is a finite E4M3FN weight code."""

    return type(word) is int and 0 <= word <= 0xFF and (word & 0x7F) != 0x7F


def valid_fp8_row_scale_word(word: int) -> bool:
    """Return whether *word* is a nonnegative finite BF16 multiplier."""

    if type(word) is not int or not 0 <= word <= 0xFFFF or word & 0x8000:
        return False
    value = struct.unpack("<f", struct.pack("<I", word << 16))[0]
    return math.isfinite(value)


def valid_positive_fp32_word(word: int) -> bool:
    """Return whether an IEEE binary32 word represents a finite positive value."""

    if type(word) is not int or not 0 <= word <= 0xFFFFFFFF:
        return False
    value = struct.unpack("<f", struct.pack("<I", word))[0]
    return math.isfinite(value) and value > 0.0


def get_format(name: str) -> NumericFormat:
    """Return the registered format named *name*."""

    try:
        return NUMERIC_FORMATS[name]
    except KeyError:
        raise ValueError(f"unknown numeric format: {name!r}") from None


def exl3_k2(name: str) -> int:
    """Return the EXL3 mul1 half-bit rate `k2` of *name*, or raise if it is not EXL3."""

    spec = get_format(name)
    if not isinstance(spec, Exl3Format):
        raise ValueError(f"{name!r} is not an EXL3 mul1 format")
    return spec.k2


__all__ = [
    "BF16",
    "FP32",
    "INT32",
    "Q4_G64_FP16",
    "Q5_G64_FP16",
    "Q6_G64_FP16",
    "Q8_G32_FP16",
    "NVFP4",
    "FP8_E4M3FN_ROW_BF16",
    "EXL3_MUL1_K2_3",
    "EXL3_MUL1_K2_4",
    "EXL3_MUL1_K2_5",
    "EXL3_MUL1_K2_6",
    "EXL3_MUL1_K2_7",
    "EXL3_MUL1_K2_8",
    "EXL3_MUL1_K2_10",
    "EXL3_MUL1_K2_12",
    "DIRECT_FORMATS",
    "QUANT_FORMATS",
    "NVFP4_FORMATS",
    "FP8_ROW_FORMATS",
    "EXL3_FORMATS",
    "EXL3_FORMATS_BY_K2",
    "GGUF_FORMATS",
    "GGUF_FORMATS_BY_TYPE",
    "NUMERIC_FORMATS",
    "DirectFormat",
    "QuantFormat",
    "Nvfp4Format",
    "Fp8RowFormat",
    "Exl3Format",
    "GgufFormat",
    "NumericFormat",
    "get_format",
    "exl3_k2",
    "decode_e2m1_word",
    "decode_e4m3fn_word",
    "valid_fp8_row_scale_word",
    "valid_fp8_weight_word",
    "valid_nvfp4_scale_word",
    "valid_positive_fp32_word",
]
