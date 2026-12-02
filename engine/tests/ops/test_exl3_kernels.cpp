// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors
//
// Standalone C++ qualification, CUDA Graph, and bandwidth test suite for ninfer_exl3:
//   1. Independent FP64 CPU mul1 trellis oracle across all 8 bitrates k2 in {3,4,5,6,7,8,10,12},
//      T in {1, 2, 4, 16, 128}, beta=0 (overwrite) & beta=1 (residual add),
//      all 4 tiers (Int8Sq/Coop Mode 1 & 2, GemvFp16 Coop/Split, Gemm Coop/Split,
//      Reconstruct+cuBLAS <= 64 MiB), plus direct reconstruct_had_bf16 slice parity.
//   2. Workspace capacity bounds (<= 64 MiB cap at lm_head prefill) and error checks.
//   3. 100x cudaGraphLaunch stability (eager parity + reset invariance, default & split modes).
//   4. Large-matrix (5120 x 17408) T=1 effective bandwidth gate (>= 65% GPU theoretical peak)
//      and apples-to-apples 3.0 bpw (k2=6) vs 3.5 bpw (k2=7) throughput at T=1,4,16,128.
//   5. Optional `--fixture <path>` mode to verify real SCP safetensors layers exported against
//      Python exllamav3 reference outputs.
//

#include "ops/exl3_kernels/exl3_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer::ops::exl3;

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

struct GpuBuf {
    void* ptr         = nullptr;
    std::size_t bytes = 0;

    GpuBuf() = default;
    explicit GpuBuf(std::size_t n) : bytes(n) {
        if (n > 0) check_cuda(cudaMalloc(&ptr, n), "cudaMalloc");
    }
    ~GpuBuf() {
        if (ptr) cudaFree(ptr);
    }
    GpuBuf(const GpuBuf&)            = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;
    GpuBuf(GpuBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
        o.ptr   = nullptr;
        o.bytes = 0;
    }
    GpuBuf& operator=(GpuBuf&& o) noexcept {
        if (this != &o) {
            if (ptr) cudaFree(ptr);
            ptr     = o.ptr;
            bytes   = o.bytes;
            o.ptr   = nullptr;
            o.bytes = 0;
        }
        return *this;
    }
    void upload(const void* src, std::size_t n) {
        if (n > bytes) throw std::out_of_range("GpuBuf::upload overflow");
        if (n > 0) check_cuda(cudaMemcpy(ptr, src, n, cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    }
    void download(void* dst, std::size_t n) const {
        if (n > bytes) throw std::out_of_range("GpuBuf::download overflow");
        if (n > 0) check_cuda(cudaMemcpy(dst, ptr, n, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    }
};

// --- Host FP16 / BF16 conversion helpers ------------------------------------

float fp16_bits_to_f32(std::uint16_t h) {
    const std::uint32_t sign = (h >> 15) & 1u;
    const std::uint32_t exp  = (h >> 10) & 0x1fu;
    const std::uint32_t frac = h & 0x3ffu;
    std::uint32_t u          = 0;
    if (exp == 0) {
        if (frac == 0) {
            u = sign << 31;
        } else {
            float v = std::ldexp(static_cast<float>(frac), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        u = (sign << 31) | 0x7f800000u | (frac << 13);
    } else {
        u = (sign << 31) | ((exp + 112u) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

std::uint16_t f32_to_fp16_bits(float f) {
    const __half h = __float2half_rn(f);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float bf16_bits_to_f32(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float out             = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

std::uint16_t f32_to_bf16_bits(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}

// --- Independent Pure-CPU FP64 EXL3 mul1 Reference Oracle -------------------

// Matches exllamav3 codebook_mul1_decode bit-for-bit:
//   x = idx * 0x83DCD12D
//   byte_sum = sum of 4 unsigned bytes of x
//   val = fp16(1024 + byte_sum) * fp16(0x1eee) + fp16(0xc931)
double decode_mul1_cpu(std::uint16_t idx) {
    const std::uint32_t x = static_cast<std::uint32_t>(idx) * 0x83DCD12Du;
    const std::uint32_t bsum = (x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) +
                               ((x >> 24) & 0xffu);
    const std::uint16_t sum_h_bits = static_cast<std::uint16_t>(0x6400u + bsum);
    const double sum_f             = static_cast<double>(fp16_bits_to_f32(sum_h_bits));
    const double k_inv             = static_cast<double>(fp16_bits_to_f32(0x1eeeu));
    const double k_bias            = static_cast<double>(fp16_bits_to_f32(0xc931u));
    return sum_f * k_inv + k_bias;
}

std::uint16_t extract_window_from_tile(const std::uint32_t* words, int nwords, int t, int k2) {
    const int total_bits = nwords * 32;
    int end_bit          = 0;
    if ((k2 & 1) == 0) {
        const int bits = k2 >> 1;
        end_bit        = (t + 1) * bits;
    } else {
        const int ka    = k2 >> 1;
        const int bits2 = 2 * ka + 1;
        // Even position t takes ka bits, odd position takes ka+1 bits.
        const int pair = t >> 1;
        end_bit        = pair * bits2 + ((t & 1) ? bits2 : ka);
    }
    // EXL3 trellis packs stream bit 0 at MSB (bit 31) of word[0], matching fshift(b, a, s).
    const int start_bit = end_bit - 16 + total_bits;
    std::uint16_t w     = 0;
    for (int b = 0; b < 16; ++b) {
        const int pos           = (start_bit + b) % total_bits;
        const int word_idx      = pos / 32;
        const int bit_in_word   = pos % 32;
        const std::uint32_t bit = (words[word_idx] >> (31 - bit_in_word)) & 1u;
        w                       = static_cast<std::uint16_t>((w << 1) | bit);
    }
    return w;
}

// Reconstructs the 16x16 tile layout matching exllamav3 reconstruct_kernel / MMA FragB mapping.
// Within a 16x16 tile, lane l (0..31) decodes t = 8*l .. 8*l+7 into FragB f0 (cols 0..7) and
// f1 (cols 8..15), where:
//   row0 = (l%4)*2, row1 = row0+1, row2 = row0+8, row3 = row0+9
//   col  = l/4 (for f0) and l/4 + 8 (for f1)
//   t+0 -> (row0, col), t+1 -> (row1, col), t+2 -> (row2, col), t+3 -> (row3, col)
//   t+4 -> (row0, col+8), t+5 -> (row1, col+8), t+6 -> (row2, col+8), t+7 -> (row3, col+8)
void fwht_128_inplace(double* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] *= inv;
}

// Dequantizes full EXL3 mul1 weight to original basis W[k, n] in FP64:
//   W = diag(suh) * H128 * W_hat * H128 * diag(svh).
std::vector<double> dequantize_exl3_cpu_fp64(const std::vector<std::uint16_t>& trellis,
                                             const std::vector<std::uint16_t>& suh_u16,
                                             const std::vector<std::uint16_t>& svh_u16, int k,
                                             int n, int k2) {
    const int tile_u16 = k2 * 8;
    const int nwords   = tile_u16 / 2;
    const int kb_total = k / 16;
    const int nb_total = n / 16;

    std::vector<double> w(static_cast<std::size_t>(k) * n, 0.0);
    std::vector<std::uint32_t> words(static_cast<std::size_t>(nwords));

    for (int kb = 0; kb < kb_total; ++kb) {
        for (int nb = 0; nb < nb_total; ++nb) {
            const std::uint16_t* tile =
                trellis.data() +
                static_cast<std::size_t>(kb * nb_total + nb) * static_cast<std::size_t>(tile_u16);
            std::memcpy(words.data(), tile, static_cast<std::size_t>(tile_u16) * 2u);

            for (int lane = 0; lane < 32; ++lane) {
                const int r0 = (lane % 4) * 2;
                const int r1 = r0 + 1;
                const int r2 = r0 + 8;
                const int r3 = r0 + 9;
                const int c0 = lane / 4;
                const int c1 = c0 + 8;
                const int t0 = lane * 8;

                const int rows[4] = {kb * 16 + r0, kb * 16 + r1, kb * 16 + r2, kb * 16 + r3};
                for (int j = 0; j < 4; ++j) {
                    const std::uint16_t w_lo = extract_window_from_tile(words.data(), nwords, t0 + j, k2);
                    const std::uint16_t w_hi = extract_window_from_tile(words.data(), nwords, t0 + 4 + j, k2);
                    w[static_cast<std::size_t>(rows[j]) * n + nb * 16 + c0] = decode_mul1_cpu(w_lo);
                    w[static_cast<std::size_t>(rows[j]) * n + nb * 16 + c1] = decode_mul1_cpu(w_hi);
                }
            }
        }
    }

    // Apply left Hadamard (per 128 rows of each column) and right Hadamard (per 128 cols of each row).
    std::array<double, 128> buf{};
    for (int col = 0; col < n; ++col) {
        for (int kb = 0; kb < k; kb += 128) {
            for (int i = 0; i < 128; ++i) buf[i] = w[static_cast<std::size_t>(kb + i) * n + col];
            fwht_128_inplace(buf.data());
            for (int i = 0; i < 128; ++i) w[static_cast<std::size_t>(kb + i) * n + col] = buf[i];
        }
    }
    for (int row = 0; row < k; ++row) {
        const double su = static_cast<double>(fp16_bits_to_f32(suh_u16[row]));
        for (int nb = 0; nb < n; nb += 128) {
            for (int j = 0; j < 128; ++j) buf[j] = w[static_cast<std::size_t>(row) * n + nb + j];
            fwht_128_inplace(buf.data());
            for (int j = 0; j < 128; ++j) {
                const double sv = static_cast<double>(fp16_bits_to_f32(svh_u16[nb + j]));
                w[static_cast<std::size_t>(row) * n + nb + j] = buf[j] * su * sv;
            }
        }
    }
    return w;
}

struct ErrorMetrics {
    double rel_l2  = 0.0;
    double max_abs = 0.0;
    double cos_sim = 0.0;
};

ErrorMetrics compare_bf16_to_ref(const std::vector<std::uint16_t>& got_bf16,
                                 const std::vector<double>& ref) {
    double err2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0, max_abs = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double g = static_cast<double>(bf16_bits_to_f32(got_bf16[i]));
        const double r = ref[i];
        if (!std::isfinite(g)) {
            throw std::runtime_error("Non-finite GPU output at index " + std::to_string(i));
        }
        const double d = g - r;
        err2 += d * d;
        ref2 += r * r;
        got2 += g * g;
        dot += g * r;
        max_abs = std::max(max_abs, std::abs(d));
    }
    ErrorMetrics m;
    m.rel_l2  = ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    m.max_abs = max_abs;
    m.cos_sim = (ref2 > 0.0 && got2 > 0.0) ? (dot / std::sqrt(ref2 * got2)) : 1.0;
    return m;
}

struct SyntheticLayer {
    int k  = 0;
    int n  = 0;
    int k2 = 0;
    std::vector<std::uint16_t> trellis;
    std::vector<std::uint16_t> suh;
    std::vector<std::uint16_t> svh;
};

SyntheticLayer make_synthetic_layer(int k, int n, int k2, std::uint32_t seed) {
    std::mt19937 rng(seed);
    SyntheticLayer layer;
    layer.k  = k;
    layer.n  = n;
    layer.k2 = k2;
    const std::size_t trellis_elems =
        static_cast<std::size_t>(k / 16) * (n / 16) * static_cast<std::size_t>(k2 * 8);
    layer.trellis.resize(trellis_elems);
    for (auto& v : layer.trellis) v = static_cast<std::uint16_t>(rng());

    std::uniform_real_distribution<float> scale_dist(0.02f, 0.08f);
    layer.suh.resize(static_cast<std::size_t>(k));
    for (auto& v : layer.suh) {
        const float sign = (rng() & 1u) ? 1.0f : -1.0f;
        v                = f32_to_fp16_bits(sign * (0.5f + 10.0f * scale_dist(rng)));
    }
    layer.svh.resize(static_cast<std::size_t>(n));
    for (auto& v : layer.svh) {
        const float sign = (rng() & 1u) ? 1.0f : -1.0f;
        v                = f32_to_fp16_bits(sign * scale_dist(rng));
    }
    return layer;
}

std::vector<std::uint16_t> make_bf16_vec(std::size_t count, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<std::uint16_t> out(count);
    for (auto& v : out) v = f32_to_bf16_bits(dist(rng));
    return out;
}

// --- Test 1: Full Oracle Parity Across All 8 k2, All Tiers, beta=0/1 --------

void test_cpu_oracle_all_bitrates_and_routes() {
    std::cout << "[Test 1] CPU FP64 oracle parity across all 8 bitrates (k2=3,4,5,6,7,8,10,12) "
                 "and all execution tiers...\n";

    constexpr std::array<int, 8> kAllK2 = {3, 4, 5, 6, 7, 8, 10, 12};
    const int K = 256;
    const int N = 512;

    for (int k2 : kAllK2) {
        const auto layer = make_synthetic_layer(K, N, k2, 1000u + static_cast<std::uint32_t>(k2));
        const auto w_ref = dequantize_exl3_cpu_fp64(layer.trellis, layer.suh, layer.svh, K, N, k2);

        GpuBuf d_trellis(layer.trellis.size() * 2);
        GpuBuf d_suh(layer.suh.size() * 2);
        GpuBuf d_svh(layer.svh.size() * 2);
        d_trellis.upload(layer.trellis.data(), d_trellis.bytes);
        d_suh.upload(layer.suh.data(), d_suh.bytes);
        d_svh.upload(layer.svh.data(), d_svh.bytes);

        // 1a. Verify direct reconstruct_had_bf16 (full & column-sliced n_offset = 128).
        {
            GpuBuf d_w(static_cast<std::size_t>(K) * N * 2);
            exl3_reconstruct_had_bf16(static_cast<const std::uint16_t*>(d_trellis.ptr),
                                      static_cast<const __half*>(d_suh.ptr),
                                      static_cast<const __half*>(d_svh.ptr),
                                      static_cast<__nv_bfloat16*>(d_w.ptr), K, N, 0, N, k2,
                                      nullptr);
            check_cuda(cudaDeviceSynchronize(), "sync reconstruct full");
            std::vector<std::uint16_t> got(static_cast<std::size_t>(K) * N);
            d_w.download(got.data(), d_w.bytes);
            const auto err = compare_bf16_to_ref(got, w_ref);
            if (err.rel_l2 > 6e-3) {
                throw std::runtime_error("reconstruct_had_bf16 full failed for k2=" +
                                         std::to_string(k2) + " rel_l2=" + std::to_string(err.rel_l2));
            }

            // Sliced reconstruct: columns [128, 384)
            const int n_off = 128, n_cols = 256;
            GpuBuf d_ws(static_cast<std::size_t>(K) * n_cols * 2);
            exl3_reconstruct_had_bf16(static_cast<const std::uint16_t*>(d_trellis.ptr),
                                      static_cast<const __half*>(d_suh.ptr),
                                      static_cast<const __half*>(d_svh.ptr),
                                      static_cast<__nv_bfloat16*>(d_ws.ptr), K, N, n_off, n_cols,
                                      k2, nullptr);
            check_cuda(cudaDeviceSynchronize(), "sync reconstruct slice");
            std::vector<std::uint16_t> got_s(static_cast<std::size_t>(K) * n_cols);
            d_ws.download(got_s.data(), d_ws.bytes);
            std::vector<double> ref_s(static_cast<std::size_t>(K) * n_cols);
            for (int r = 0; r < K; ++r) {
                for (int c = 0; c < n_cols; ++c) {
                    ref_s[static_cast<std::size_t>(r) * n_cols + c] =
                        w_ref[static_cast<std::size_t>(r) * N + n_off + c];
                }
            }
            const auto err_s = compare_bf16_to_ref(got_s, ref_s);
            if (err_s.rel_l2 > 6e-3) {
                throw std::runtime_error("reconstruct_had_bf16 slice failed for k2=" +
                                         std::to_string(k2) +
                                         " rel_l2=" + std::to_string(err_s.rel_l2));
            }
        }

        // 1b. Verify matmul across T = {1, 2, 4, 16, 128}, add_residual = {false, true},
        //     and route configs: Disabled (FP16 coop), Residual (int8 Mode 1), Plain (int8 Mode 2),
        //     and Disabled + force_non_cooperative (WDDM split fallback).
        struct ModeCase {
            const char* label;
            Int8Mode mode;
            bool force_non_coop;
            double max_rel_l2;
        };
        const std::array<ModeCase, 4> mode_cases = {{
            {"fp16_coop", Int8Mode::Disabled, false, 1.2e-2},
            {"int8_mode1_res", Int8Mode::Residual, false, 1.2e-2},
            {"int8_mode2_plain", Int8Mode::Plain, false, 2.5e-2},
            {"fp16_non_coop_split", Int8Mode::Disabled, true, 1.2e-2},
        }};

        for (int T : {1, 2, 4, 16, 128, 256}) {
            const auto x_bf16    = make_bf16_vec(static_cast<std::size_t>(T) * K, 2000u + T + k2);
            const auto res_bf16  = make_bf16_vec(static_cast<std::size_t>(T) * N, 3000u + T + k2);
            std::vector<double> ref_beta0(static_cast<std::size_t>(T) * N, 0.0);
            std::vector<double> ref_beta1(static_cast<std::size_t>(T) * N, 0.0);

            for (int t = 0; t < T; ++t) {
                for (int n_i = 0; n_i < N; ++n_i) {
                    double acc = 0.0;
                    for (int k_i = 0; k_i < K; ++k_i) {
                        acc += static_cast<double>(bf16_bits_to_f32(x_bf16[t * K + k_i])) *
                               w_ref[static_cast<std::size_t>(k_i) * N + n_i];
                    }
                    ref_beta0[t * N + n_i] = acc;
                    ref_beta1[t * N + n_i] =
                        acc + static_cast<double>(bf16_bits_to_f32(res_bf16[t * N + n_i]));
                }
            }

            GpuBuf d_x(x_bf16.size() * 2);
            GpuBuf d_out(res_bf16.size() * 2);
            d_x.upload(x_bf16.data(), d_x.bytes);

            const std::size_t ws_cap = workspace_bytes(T, K, N, k2);
            GpuBuf d_ws(ws_cap);

            for (const auto& mc : mode_cases) {
                // Only run T=256 on one config to verify Tier 4 reconstruct+cuBLAS without slowing Test 1.
                if (T == 256 && mc.mode != Int8Mode::Disabled) continue;
                if (T == 256 && mc.force_non_coop) continue;
                // Mode 1 runs at M <= 2 (residual M=1), Mode 2 plain sq runs at M <= 2.
                if (mc.mode == Int8Mode::Residual && T > 2) continue;
                if (mc.mode == Int8Mode::Plain && T > 2) continue;

                set_int8_mode_override(mc.mode);
                set_force_non_cooperative(mc.force_non_coop);

                for (bool add_res : {false, true}) {
                    if (add_res) {
                        d_out.upload(res_bf16.data(), d_out.bytes);
                    } else {
                        check_cuda(cudaMemset(d_out.ptr, 0x7f, d_out.bytes), "poison out");
                    }

                    const LaunchPlan plan = exl3_warmup_shape(T, K, N, k2, add_res, -1, false);
                    LaunchParams lp;
                    lp.x               = static_cast<const __nv_bfloat16*>(d_x.ptr);
                    lp.trellis         = static_cast<const std::uint16_t*>(d_trellis.ptr);
                    lp.suh             = static_cast<const __half*>(d_suh.ptr);
                    lp.svh             = static_cast<const __half*>(d_svh.ptr);
                    lp.out             = static_cast<__nv_bfloat16*>(d_out.ptr);
                    lp.m               = T;
                    lp.k               = K;
                    lp.n               = N;
                    lp.k2              = k2;
                    lp.add_residual    = add_res;
                    lp.workspace       = d_ws.ptr;
                    lp.workspace_bytes = ws_cap;
                    lp.stream          = nullptr;

                    const RouteKind ran = exl3_matmul_bf16(lp);
                    check_cuda(cudaDeviceSynchronize(), "sync matmul");
                    if (ran != plan.route) {
                        throw std::runtime_error("Route mismatch vs warmup plan");
                    }

                    std::vector<std::uint16_t> got(static_cast<std::size_t>(T) * N);
                    d_out.download(got.data(), d_out.bytes);
                    const auto& ref = add_res ? ref_beta1 : ref_beta0;
                    const auto err  = compare_bf16_to_ref(got, ref);
                    if (err.rel_l2 > mc.max_rel_l2 || err.cos_sim < 0.999) {
                        std::ostringstream oss;
                        oss << "Parity failure k2=" << k2 << " T=" << T << " mode=" << mc.label
                            << " add_res=" << add_res << " route=" << route_kind_name(ran)
                            << " rel_l2=" << err.rel_l2 << " cos=" << err.cos_sim;
                        throw std::runtime_error(oss.str());
                    }
                }
            }
        }
        std::cout << "  PASS k2=" << std::setw(2) << k2 << " (all T=1,2,4,16,128; beta=0/1; "
                  << "FP16 coop/split + int8 Mode 1/2 + reconstruct)\n";
    }

    // 1c. Large-K (K = 17408, N = 512, T = 128) FP64 oracle parity check for H_ACC = 1 accumulation.
    {
        const int big_k = 17408, big_n = 512, big_t = 128, k2 = 6;
        const auto layer = make_synthetic_layer(big_k, big_n, k2, 42424u);
        const auto w_ref = dequantize_exl3_cpu_fp64(layer.trellis, layer.suh, layer.svh, big_k, big_n, k2);
        const auto x_bf16   = make_bf16_vec(static_cast<std::size_t>(big_t) * big_k, 51515u);
        const auto res_bf16 = make_bf16_vec(static_cast<std::size_t>(big_t) * big_n, 61616u);

        GpuBuf d_t(layer.trellis.size() * 2), d_su(layer.suh.size() * 2), d_sv(layer.svh.size() * 2);
        GpuBuf d_x(x_bf16.size() * 2), d_out(res_bf16.size() * 2);
        d_t.upload(layer.trellis.data(), d_t.bytes);
        d_su.upload(layer.suh.data(), d_su.bytes);
        d_sv.upload(layer.svh.data(), d_sv.bytes);
        d_x.upload(x_bf16.data(), d_x.bytes);

        const std::size_t ws_cap = workspace_bytes(big_t, big_k, big_n, k2);
        GpuBuf d_ws(ws_cap);

        set_int8_mode_override(Int8Mode::Disabled);
        set_force_non_cooperative(false);
        const std::array<int, 3> check_rows = {{0, 64, 127}};
        for (bool add_res : {false, true}) {
            if (add_res) d_out.upload(res_bf16.data(), d_out.bytes);
            else check_cuda(cudaMemset(d_out.ptr, 0, d_out.bytes), "clear big_k out");

            const LaunchPlan plan = exl3_warmup_shape(big_t, big_k, big_n, k2, add_res, -1, false);
            if (plan.route != RouteKind::GemmCoop) {
                throw std::runtime_error("Expected GemmCoop for large-K T=128 test, got " +
                                         std::string(route_kind_name(plan.route)));
            }
            LaunchParams lp;
            lp.x               = static_cast<const __nv_bfloat16*>(d_x.ptr);
            lp.trellis         = static_cast<const std::uint16_t*>(d_t.ptr);
            lp.suh             = static_cast<const __half*>(d_su.ptr);
            lp.svh             = static_cast<const __half*>(d_sv.ptr);
            lp.out             = static_cast<__nv_bfloat16*>(d_out.ptr);
            lp.m               = big_t;
            lp.k               = big_k;
            lp.n               = big_n;
            lp.k2              = k2;
            lp.add_residual    = add_res;
            lp.workspace       = d_ws.ptr;
            lp.workspace_bytes = ws_cap;
            lp.stream          = nullptr;
            (void)exl3_matmul_bf16(lp);
            check_cuda(cudaDeviceSynchronize(), "sync big_k");

            std::vector<std::uint16_t> got(static_cast<std::size_t>(big_t) * big_n);
            d_out.download(got.data(), d_out.bytes);

            std::vector<std::uint16_t> sub_got;
            std::vector<double> sub_ref;
            sub_got.reserve(check_rows.size() * big_n);
            sub_ref.reserve(check_rows.size() * big_n);
            for (int r : check_rows) {
                for (int n_i = 0; n_i < big_n; ++n_i) {
                    double acc = 0.0;
                    for (int k_i = 0; k_i < big_k; ++k_i) {
                        acc += static_cast<double>(bf16_bits_to_f32(x_bf16[r * big_k + k_i])) *
                               w_ref[static_cast<std::size_t>(k_i) * big_n + n_i];
                    }
                    if (add_res) acc += static_cast<double>(bf16_bits_to_f32(res_bf16[r * big_n + n_i]));
                    sub_got.push_back(got[static_cast<std::size_t>(r) * big_n + n_i]);
                    sub_ref.push_back(acc);
                }
            }
            const auto err = compare_bf16_to_ref(sub_got, sub_ref);
            if (err.rel_l2 > 1.5e-2 || err.cos_sim < 0.999) {
                std::ostringstream oss;
                oss << "Large-K H_ACC parity failed add_res=" << add_res
                    << " rel_l2=" << err.rel_l2 << " cos=" << err.cos_sim;
                throw std::runtime_error(oss.str());
            }
        }
        std::cout << "  PASS large-K H_ACC oracle (K=" << big_k << " N=" << big_n << " T=" << big_t
                  << " k2=" << k2 << " beta=0/1)\n";
    }

    set_int8_mode_override(Int8Mode::Auto);
    set_force_non_cooperative(false);
}

// --- Test 2: Workspace Bounds & Error Handling ------------------------------

void test_workspace_bounds_and_errors() {
    std::cout << "[Test 2] Workspace bounds (<= 64 MiB prefill cap) and argument guards...\n";

    const std::size_t ws_lm_head_prefill = workspace_bytes(128, 5120, 248320, 10);
    if (ws_lm_head_prefill > (64u << 20)) {
        throw std::runtime_error("lm_head prefill workspace exceeded 64 MiB: " +
                                 std::to_string(ws_lm_head_prefill));
    }
    const std::size_t ws_decode = workspace_bytes(1, 5120, 17408, 8);
    if (ws_decode > (8u << 20)) {
        throw std::runtime_error("T=1 decode workspace unexpectedly large: " +
                                 std::to_string(ws_decode));
    }

    // Invalid k2 must throw.
    bool threw = false;
    try {
        (void)workspace_bytes(1, 5120, 17408, 9);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) throw std::runtime_error("Expected invalid_argument for k2=9");

    // Undersized workspace must throw.
    auto layer = make_synthetic_layer(256, 256, 8, 42);
    GpuBuf d_t(layer.trellis.size() * 2), d_su(layer.suh.size() * 2), d_sv(layer.svh.size() * 2);
    GpuBuf d_x(256 * 2), d_out(256 * 2), d_tiny(64);
    LaunchParams lp;
    lp.x               = static_cast<const __nv_bfloat16*>(d_x.ptr);
    lp.trellis         = static_cast<const std::uint16_t*>(d_t.ptr);
    lp.suh             = static_cast<const __half*>(d_su.ptr);
    lp.svh             = static_cast<const __half*>(d_sv.ptr);
    lp.out             = static_cast<__nv_bfloat16*>(d_out.ptr);
    lp.m               = 1;
    lp.k               = 256;
    lp.n               = 256;
    lp.k2              = 8;
    lp.workspace       = d_tiny.ptr;
    lp.workspace_bytes = 64;
    threw              = false;
    try {
        (void)exl3_matmul_bf16(lp);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) throw std::runtime_error("Expected invalid_argument for undersized workspace");

    std::cout << "  PASS (lm_head T=128 ws=" << (ws_lm_head_prefill >> 20)
              << " MiB <= 64 MiB; decode T=1 ws=" << (ws_decode >> 10) << " KiB)\n";
}

// --- Test 3: 100x cudaGraphLaunch Stability ---------------------------------

void test_cuda_graph_100x() {
    std::cout << "[Test 3] 100x cudaGraphLaunch stability (coop_graph_capture_ok="
              << (device_supports_coop_graph_capture() ? "true" : "false") << ")...\n";

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");

    struct GraphCase {
        const char* name;
        int m, k, n, k2;
        bool add_residual;
        Int8Mode mode;
        bool force_non_coop;
    };
    const std::array<GraphCase, 6> cases = {{
        {"int8_sq_mode1_k2_8_m1", 1, 512, 512, 8, false, Int8Mode::Residual, false},
        {"int8_sq_mode1_k2_7_m1_add", 1, 512, 512, 7, true, Int8Mode::Residual, false},
        {"int8_sq_mode2_k2_6_m2_add", 2, 512, 512, 6, true, Int8Mode::Plain, false},
        {"fp16_gemv_k2_6_m1", 1, 512, 512, 6, false, Int8Mode::Disabled, false},
        {"fp16_gemv_split_k2_7_m4_add", 4, 512, 512, 7, true, Int8Mode::Disabled, true},
        {"fp16_gemm_k2_10_m4_add", 4, 512, 512, 10, true, Int8Mode::Disabled, false},
    }};

    for (const auto& gc : cases) {
        set_int8_mode_override(gc.mode);
        set_force_non_cooperative(gc.force_non_coop);

        const auto layer = make_synthetic_layer(gc.k, gc.n, gc.k2, 7777u + gc.k2 + gc.m);
        const auto x_h   = make_bf16_vec(static_cast<std::size_t>(gc.m) * gc.k, 8888u + gc.k2);
        const auto r_h   = make_bf16_vec(static_cast<std::size_t>(gc.m) * gc.n, 9999u + gc.k2);

        GpuBuf d_t(layer.trellis.size() * 2), d_su(layer.suh.size() * 2), d_sv(layer.svh.size() * 2);
        GpuBuf d_x(x_h.size() * 2), d_out(r_h.size() * 2), d_ref(r_h.size() * 2);
        d_t.upload(layer.trellis.data(), d_t.bytes);
        d_su.upload(layer.suh.data(), d_su.bytes);
        d_sv.upload(layer.svh.data(), d_sv.bytes);
        d_x.upload(x_h.data(), d_x.bytes);

        const std::size_t ws_cap = workspace_bytes(gc.m, gc.k, gc.n, gc.k2);
        GpuBuf d_ws(ws_cap);

        // Warmup BEFORE graph capture (strictly required so capture is read-only).
        const LaunchPlan plan =
            exl3_warmup_shape(gc.m, gc.k, gc.n, gc.k2, gc.add_residual, -1, false);

        LaunchParams lp;
        lp.x               = static_cast<const __nv_bfloat16*>(d_x.ptr);
        lp.trellis         = static_cast<const std::uint16_t*>(d_t.ptr);
        lp.suh             = static_cast<const __half*>(d_su.ptr);
        lp.svh             = static_cast<const __half*>(d_sv.ptr);
        lp.out             = static_cast<__nv_bfloat16*>(d_ref.ptr);
        lp.m               = gc.m;
        lp.k               = gc.k;
        lp.n               = gc.n;
        lp.k2              = gc.k2;
        lp.add_residual    = gc.add_residual;
        lp.workspace       = d_ws.ptr;
        lp.workspace_bytes = ws_cap;
        lp.stream          = stream;

        // Eager reference (1 call).
        d_ref.upload(r_h.data(), d_ref.bytes);
        (void)exl3_matmul_bf16(lp);
        check_cuda(cudaStreamSynchronize(stream), "sync eager graph ref");
        std::vector<std::uint16_t> eager_out(r_h.size());
        d_ref.download(eager_out.data(), d_ref.bytes);

        // Capture into CUDA Graph.
        lp.out = static_cast<__nv_bfloat16*>(d_out.ptr);
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                   "BeginCapture");
        const RouteKind captured_route = exl3_matmul_bf16(lp);
        cudaGraph_t graph              = nullptr;
        check_cuda(cudaStreamEndCapture(stream, &graph), "EndCapture");

        cudaGraphExec_t exec = nullptr;
        check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "GraphInstantiate");

        // Replay 100 times; verify exact match on iteration 1 and iteration 100.
        for (int iter = 0; iter < 100; ++iter) {
            if (gc.add_residual && (iter == 0 || iter == 99)) {
                check_cuda(cudaMemcpyAsync(d_out.ptr, r_h.data(), d_out.bytes,
                                           cudaMemcpyHostToDevice, stream),
                           "reset residual");
            } else if (!gc.add_residual && (iter == 0 || iter == 99)) {
                check_cuda(cudaMemsetAsync(d_out.ptr, 0, d_out.bytes, stream), "clear out");
            }
            check_cuda(cudaGraphLaunch(exec, stream), "cudaGraphLaunch");
            if (iter == 0 || iter == 99) {
                check_cuda(cudaStreamSynchronize(stream), "sync graph iter");
                std::vector<std::uint16_t> got(r_h.size());
                d_out.download(got.data(), d_out.bytes);
                std::vector<double> ref_d(r_h.size());
                for (std::size_t i = 0; i < r_h.size(); ++i) {
                    ref_d[i] = static_cast<double>(bf16_bits_to_f32(eager_out[i]));
                }
                const auto err = compare_bf16_to_ref(got, ref_d);
                if (err.rel_l2 > 1e-5) {
                    cudaGraphExecDestroy(exec);
                    cudaGraphDestroy(graph);
                    cudaStreamDestroy(stream);
                    throw std::runtime_error(std::string("Graph mismatch for ") + gc.name +
                                             " at iter " + std::to_string(iter) +
                                             " rel_l2=" + std::to_string(err.rel_l2));
                }
            }
        }
        check_cuda(cudaStreamSynchronize(stream), "sync graph 100");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        std::cout << "  PASS " << gc.name << " (100x replay, captured_route="
                  << route_kind_name(captured_route) << ", plan=" << plan.kernel_name << ")\n";
    }

    // Verify un-warmed shape during capture throws cleanly instead of querying CUDA.
    {
        set_int8_mode_override(Int8Mode::Disabled);
        set_force_non_cooperative(false);
        GpuBuf d_x(384 * 2), d_t((384 / 16) * (384 / 16) * 64 * 2), d_su(384 * 2), d_sv(384 * 2),
            d_out(384 * 2), d_ws(workspace_bytes(1, 384, 384, 8));
        LaunchParams lp;
        lp.x               = static_cast<const __nv_bfloat16*>(d_x.ptr);
        lp.trellis         = static_cast<const std::uint16_t*>(d_t.ptr);
        lp.suh             = static_cast<const __half*>(d_su.ptr);
        lp.svh             = static_cast<const __half*>(d_sv.ptr);
        lp.out             = static_cast<__nv_bfloat16*>(d_out.ptr);
        lp.m               = 1;
        lp.k               = 384;
        lp.n               = 384;
        lp.k2              = 8;
        lp.workspace       = d_ws.ptr;
        lp.workspace_bytes = d_ws.bytes;
        lp.stream          = stream;

        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                   "BeginCapture unwarmed");
        bool threw = false;
        try {
            (void)exl3_matmul_bf16(lp);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        cudaGraph_t g = nullptr;
        cudaStreamEndCapture(stream, &g);
        if (g) cudaGraphDestroy(g);
        cudaGetLastError();
        if (!threw) {
            cudaStreamDestroy(stream);
            throw std::runtime_error("Expected throw for un-warmed shape during capture");
        }
        std::cout << "  PASS un-warmed capture guard rejected cleanly\n";
    }

    cudaStreamDestroy(stream);
    set_int8_mode_override(Int8Mode::Auto);
    set_force_non_cooperative(false);
}

// --- Test 4: Bandwidth Gate & 3.0 bpw vs 3.5 bpw Benchmark ------------------

double measure_ms(const LaunchParams& lp, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) (void)exl3_matmul_bf16(lp);
    check_cuda(cudaStreamSynchronize(lp.stream), "bench warmup sync");

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    check_cuda(cudaEventCreate(&ev0), "event create 0");
    check_cuda(cudaEventCreate(&ev1), "event create 1");
    check_cuda(cudaEventRecord(ev0, lp.stream), "event record 0");
    for (int i = 0; i < iters; ++i) (void)exl3_matmul_bf16(lp);
    check_cuda(cudaEventRecord(ev1, lp.stream), "event record 1");
    check_cuda(cudaEventSynchronize(ev1), "event sync 1");
    float ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "event elapsed");
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return static_cast<double>(ms) / static_cast<double>(iters);
}

void test_bandwidth_gate_and_half_k_bench() {
    std::cout << "[Test 4] Large-matrix (5120 x 17408) T=1 bandwidth gate & "
                 "3.0 bpw (k2=6) vs 3.5 bpw (k2=7) comparison...\n";

    int dev = 0;
    check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    int mem_clk_khz = 0, bus_width_bits = 0;
    check_cuda(cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, dev),
               "memClockRate");
    check_cuda(cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, dev),
               "busWidth");
    const double peak_gbps =
        2.0 * static_cast<double>(mem_clk_khz) * 1e3 * (static_cast<double>(bus_width_bits) / 8.0) /
        1e9;
    std::cout << "  GPU: " << prop.name << " (sm_" << prop.major << prop.minor << ", "
              << prop.multiProcessorCount << " SMs, theoretical peak " << std::fixed
              << std::setprecision(1) << peak_gbps << " GB/s, default int8_mode="
              << static_cast<int>(resolve_int8_mode(dev)) << ")\n";

    set_int8_mode_override(Int8Mode::Auto);
    set_force_non_cooperative(false);

    const int K = 5120;
    const int N = 17408;

    // 4a. T=1 bandwidth gate on 4.0 bpw (k2=8, 44.56 MB trellis > L2) + 3.0/3.5 bpw comparison.
    double best_bw_pct = 0.0;
    for (int k2 : {6, 7, 8}) {
        const std::size_t trellis_bytes =
            static_cast<std::size_t>(K / 16) * (N / 16) * static_cast<std::size_t>(k2 * 8) * 2u;
        GpuBuf d_t(trellis_bytes);
        GpuBuf d_su(static_cast<std::size_t>(K) * 2u);
        GpuBuf d_sv(static_cast<std::size_t>(N) * 2u);
        check_cuda(cudaMemset(d_t.ptr, 0x5a, trellis_bytes), "init bench trellis");
        check_cuda(cudaMemset(d_su.ptr, 0x3c, d_su.bytes), "init bench suh");
        check_cuda(cudaMemset(d_sv.ptr, 0x3c, d_sv.bytes), "init bench svh");

        const double bpw = static_cast<double>(k2) * 0.5;
        std::cout << "  --- Shape (" << K << " x " << N << ") @ " << std::fixed
                  << std::setprecision(1) << bpw << " bpw (k2=" << k2
                  << ", weight=" << std::setprecision(2) << (trellis_bytes / (1024.0 * 1024.0))
                  << " MiB) ---\n";

        for (int T : {1, 4, 16, 128}) {
            GpuBuf d_x(static_cast<std::size_t>(T) * K * 2u);
            GpuBuf d_out(static_cast<std::size_t>(T) * N * 2u);
            check_cuda(cudaMemset(d_x.ptr, 0x3f, d_x.bytes), "init bench x");
            const std::size_t ws_cap = workspace_bytes(T, K, N, k2);
            GpuBuf d_ws(ws_cap);

            const LaunchPlan plan = exl3_warmup_shape(T, K, N, k2, false, dev, true);

            LaunchParams lp;
            lp.x               = static_cast<const __nv_bfloat16*>(d_x.ptr);
            lp.trellis         = static_cast<const std::uint16_t*>(d_t.ptr);
            lp.suh             = static_cast<const __half*>(d_su.ptr);
            lp.svh             = static_cast<const __half*>(d_sv.ptr);
            lp.out             = static_cast<__nv_bfloat16*>(d_out.ptr);
            lp.m               = T;
            lp.k               = K;
            lp.n               = N;
            lp.k2              = k2;
            lp.add_residual    = false;
            lp.workspace       = d_ws.ptr;
            lp.workspace_bytes = ws_cap;
            lp.stream          = nullptr;

            const double ms = measure_ms(lp, 10, T == 128 ? 20 : 60);
            const double total_bytes =
                static_cast<double>(trellis_bytes + (K + N) * 2u + T * (K + N) * 2u);
            const double eff_gbps = (total_bytes / 1e9) / (ms * 1e-3);
            const double pct_peak = peak_gbps > 0.0 ? (100.0 * eff_gbps / peak_gbps) : 0.0;
            const double tflops   = (2.0 * T * K * N / 1e12) / (ms * 1e-3);

            std::cout << "    T=" << std::setw(3) << T << "  " << std::setw(7)
                      << std::setprecision(3) << ms << " ms  " << std::setw(6)
                      << std::setprecision(1) << eff_gbps << " GB/s (" << std::setw(5) << pct_peak
                      << "% peak)  " << std::setw(5) << std::setprecision(2) << tflops
                      << " TFLOP/s  [" << plan.kernel_name << "]\n";
            if (T == 1 && k2 == 8) { best_bw_pct = pct_peak; }
        }
    }

    if (peak_gbps > 0.0 && best_bw_pct < 65.0) {
        std::ostringstream oss;
        oss << "T=1 bandwidth gate FAILED: measured " << best_bw_pct
            << "% of theoretical peak (< 65% gate)";
        throw std::runtime_error(oss.str());
    }
    std::cout << "  PASS T=1 effective bandwidth gate: " << std::fixed << std::setprecision(1)
              << best_bw_pct << "% of theoretical peak (>= 65% required)\n";
}

// --- Optional Mode 5: Real SCP Layer Fixture Parity + Graph + Benchmark -----
// Binary fixture layout (little-endian):
//   magic[8] = "EXL3FIX1"
//   int32 K, N, k2, num_T
//   uint16 trellis[(K/16)*(N/16)*(k2*8)]
//   uint16 suh[K]
//   uint16 svh[N]
//   For each t_idx in 0..num_T-1:
//     int32 T
//     uint16 x_bf16[T * K]
//     float32 ref_out[T * N]   (from Python exllamav3 LinearEXL3)

void run_fixture_mode(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open fixture file: " + path);

    char magic[8] = {};
    in.read(magic, 8);
    if (std::memcmp(magic, "EXL3FIX1", 8) != 0) {
        throw std::runtime_error("Invalid fixture magic in " + path);
    }
    std::int32_t K = 0, N = 0, k2 = 0, num_T = 0;
    in.read(reinterpret_cast<char*>(&K), 4);
    in.read(reinterpret_cast<char*>(&N), 4);
    in.read(reinterpret_cast<char*>(&k2), 4);
    in.read(reinterpret_cast<char*>(&num_T), 4);

    const std::size_t trellis_elems =
        static_cast<std::size_t>(K / 16) * (N / 16) * static_cast<std::size_t>(k2 * 8);
    std::vector<std::uint16_t> trellis(trellis_elems), suh(K), svh(N);
    in.read(reinterpret_cast<char*>(trellis.data()), trellis.size() * 2);
    in.read(reinterpret_cast<char*>(suh.data()), suh.size() * 2);
    in.read(reinterpret_cast<char*>(svh.data()), svh.size() * 2);
    if (!in) throw std::runtime_error("Truncated fixture weights: " + path);

    GpuBuf d_t(trellis.size() * 2), d_su(suh.size() * 2), d_sv(svh.size() * 2);
    d_t.upload(trellis.data(), d_t.bytes);
    d_su.upload(suh.data(), d_su.bytes);
    d_sv.upload(svh.data(), d_sv.bytes);

    int dev = 0;
    check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
    int mem_clk_khz = 0, bus_width_bits = 0;
    check_cuda(cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, dev), "clk");
    check_cuda(cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, dev), "bus");
    const double peak_gbps =
        2.0 * static_cast<double>(mem_clk_khz) * 1e3 * (static_cast<double>(bus_width_bits) / 8.0) /
        1e9;

    std::cout << "[Fixture] " << path << "  K=" << K << " N=" << N << " k2=" << k2
              << " (" << std::fixed << std::setprecision(1) << (k2 * 0.5) << " bpw)\n";

    for (int ti = 0; ti < num_T; ++ti) {
        std::int32_t T = 0;
        in.read(reinterpret_cast<char*>(&T), 4);
        std::vector<std::uint16_t> x_bf16(static_cast<std::size_t>(T) * K);
        std::vector<float> ref_f32(static_cast<std::size_t>(T) * N);
        in.read(reinterpret_cast<char*>(x_bf16.data()), x_bf16.size() * 2);
        in.read(reinterpret_cast<char*>(ref_f32.data()), ref_f32.size() * 4);
        if (!in) throw std::runtime_error("Truncated fixture T case");

        std::vector<double> ref_d(ref_f32.size());
        for (std::size_t i = 0; i < ref_f32.size(); ++i) ref_d[i] = static_cast<double>(ref_f32[i]);

        GpuBuf d_x(x_bf16.size() * 2), d_out(ref_f32.size() * 2);
        d_x.upload(x_bf16.data(), d_x.bytes);
        const std::size_t ws_cap = workspace_bytes(T, K, N, k2);
        GpuBuf d_ws(ws_cap);

        struct Cfg {
            const char* name;
            Int8Mode mode;
            double max_rel_l2;
        };
        const std::array<Cfg, 3> cfgs = {{
            {"default", Int8Mode::Auto, 1.5e-2},
            {"int8_m1", Int8Mode::Residual, 1.5e-2},
            {"int8_m2", Int8Mode::Plain, 3.0e-2},
        }};

        for (const auto& c : cfgs) {
            if (c.mode != Int8Mode::Auto && T > 2) continue;
            set_int8_mode_override(c.mode);
            set_force_non_cooperative(false);

            const LaunchPlan plan = exl3_warmup_shape(T, K, N, k2, false, dev, c.mode == Int8Mode::Auto);
            LaunchParams lp;
            lp.x               = static_cast<const __nv_bfloat16*>(d_x.ptr);
            lp.trellis         = static_cast<const std::uint16_t*>(d_t.ptr);
            lp.suh             = static_cast<const __half*>(d_su.ptr);
            lp.svh             = static_cast<const __half*>(d_sv.ptr);
            lp.out             = static_cast<__nv_bfloat16*>(d_out.ptr);
            lp.m               = T;
            lp.k               = K;
            lp.n               = N;
            lp.k2              = k2;
            lp.add_residual    = false;
            lp.workspace       = d_ws.ptr;
            lp.workspace_bytes = ws_cap;
            lp.stream          = nullptr;

            (void)exl3_matmul_bf16(lp);
            check_cuda(cudaDeviceSynchronize(), "sync fixture");
            std::vector<std::uint16_t> got(ref_f32.size());
            d_out.download(got.data(), d_out.bytes);
            const auto err = compare_bf16_to_ref(got, ref_d);

            const double ms = measure_ms(lp, 10, T == 128 ? 20 : 60);
            const double bytes = static_cast<double>(trellis.size() * 2 + (K + N) * 2 +
                                                     static_cast<std::size_t>(T) * (K + N) * 2);
            const double eff_gbps = (bytes / 1e9) / (ms * 1e-3);
            const double pct_peak = peak_gbps > 0.0 ? (100.0 * eff_gbps / peak_gbps) : 0.0;

            std::cout << "  T=" << std::setw(3) << T << " [" << std::setw(7) << c.name << "] "
                      << "rel_l2=" << std::scientific << std::setprecision(3) << err.rel_l2
                      << " cos=" << std::fixed << std::setprecision(6) << err.cos_sim
                      << " route=" << plan.kernel_name << "  " << std::setprecision(3) << ms
                      << " ms  " << std::setprecision(1) << eff_gbps << " GB/s (" << pct_peak
                      << "% peak)\n";

            if (err.rel_l2 > c.max_rel_l2 || err.cos_sim < 0.999) {
                throw std::runtime_error("Real fixture parity FAILED");
            }
        }
    }
    set_int8_mode_override(Int8Mode::Auto);
}

} // namespace

int main(int argc, char** argv) {
    try {
        int device_count = 0;
        const cudaError_t e = cudaGetDeviceCount(&device_count);
        if (e != cudaSuccess || device_count <= 0) {
            std::cout << "SKIP: no CUDA GPU available\n";
            return 77;
        }

        initialize_device();

        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--fixture" && i + 1 < argc) {
                run_fixture_mode(argv[++i]);
                return 0;
            }
        }

        test_cpu_oracle_all_bitrates_and_routes();
        test_workspace_bounds_and_errors();
        test_cuda_graph_100x();
        test_bandwidth_gate_and_half_k_bench();

        std::cout << "ALL EXL3 KERNEL TESTS PASSED\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << "\n";
        return 1;
    }
}
