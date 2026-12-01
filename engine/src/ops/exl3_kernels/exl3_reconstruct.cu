// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors
//
// Fused reconstruct + both-side 128-dim Hadamard emitting original-basis BF16 [K, n_cols]
// weights for chunked cuBLAS prefill (<= 64 MiB transient VRAM), plus standalone BF16/FP32
// Hadamard kernels for non-cooperative WDDM CUDA Graph split fallbacks.
//

#include "exl3_dq.cuh"
#include "exl3_hadamard.cuh"
#include "exl3_kernels.h"

#include <stdexcept>

namespace ninfer::ops::exl3 {

namespace {

constexpr int kRhThreads = 256;

template <int K, bool HALF>
__global__ __launch_bounds__(kRhThreads) void reconstruct_had_bf16_kernel(
    __nv_bfloat16* __restrict__ g_unpacked, const std::uint16_t* __restrict__ g_packed,
    const half* __restrict__ suh, const half* __restrict__ svh, int packed_blocks_n,
    int packed_n_offset) {
    constexpr int packed_size = 16 * K + (HALF ? 8 : 0);

    const int t       = threadIdx.x;
    const int lane_id = t % 32;
    const int warp_id = t / 32;
    const int kb      = blockIdx.y;
    const int nb      = blockIdx.x;
    const int n       = nb * 8;
    const int row_len = gridDim.x * 128;

    __shared__ std::uint32_t s_packed[8][8][packed_size / 2];
    __shared__ half2 stile[128 * 64];

    auto tix = [](int R, int q, int p) -> int {
        return R * 64 + (q ^ ((R >> 2) & 31)) * 2 + p;
    };

    constexpr int j_int4 = packed_size / 8;
    for (int u = t; u < 8 * 8 * j_int4; u += kRhThreads) {
        const int j = u / (8 * j_int4);
        const int r = u % (8 * j_int4);
        const std::uint16_t* gp =
            g_packed + static_cast<std::size_t>((kb * 8 + j) * packed_blocks_n + packed_n_offset + n) *
                           packed_size;
        reinterpret_cast<int4*>(s_packed[j])[r] = reinterpret_cast<const int4*>(gp)[r];
    }
    __syncthreads();

    for (int jj = 0; jj < 8 * 8 / (kRhThreads / 32); ++jj) {
        const int j  = (warp_id / 8) * (8 / (kRhThreads / 256)) + jj;
        const int wn = warp_id % 8;
        FragB frag[2];
        dq_dispatch_mul1<K, HALF>(s_packed[j][wn], lane_id * 8, frag[0], frag[1]);

        const half2 n0 = __shfl_down_sync(0xffffffffu, frag[0][0], 4, 32);
        const half2 n1 = __shfl_down_sync(0xffffffffu, frag[0][1], 4, 32);
        const half2 n2 = __shfl_down_sync(0xffffffffu, frag[1][0], 4, 32);
        const half2 n3 = __shfl_down_sync(0xffffffffu, frag[1][1], 4, 32);

        if (!(lane_id & 4)) {
            const half2 m0 = __halves2half2(__low2half(frag[0][0]), __low2half(n0));
            const half2 m1 = __halves2half2(__high2half(frag[0][0]), __high2half(n0));
            const half2 m2 = __halves2half2(__low2half(frag[0][1]), __low2half(n1));
            const half2 m3 = __halves2half2(__high2half(frag[0][1]), __high2half(n1));
            const half2 m4 = __halves2half2(__low2half(frag[1][0]), __low2half(n2));
            const half2 m5 = __halves2half2(__high2half(frag[1][0]), __high2half(n2));
            const half2 m6 = __halves2half2(__low2half(frag[1][1]), __low2half(n3));
            const half2 m7 = __halves2half2(__high2half(frag[1][1]), __high2half(n3));
            const int r0   = j * 16 + (lane_id % 4) * 2;
            const int r1   = r0 + 1;
            const int r2   = r0 + 8;
            const int r3   = r0 + 9;
            const int c0   = lane_id / 8;
            const int q0   = (wn * 8 + c0) >> 1;
            const int p0   = c0 & 1;
            const int q1   = (wn * 8 + c0 + 4) >> 1;
            const int p1   = c0 & 1;
            stile[tix(r0, q0, p0)] = m0;
            stile[tix(r1, q0, p0)] = m1;
            stile[tix(r2, q0, p0)] = m2;
            stile[tix(r3, q0, p0)] = m3;
            stile[tix(r0, q1, p1)] = m4;
            stile[tix(r1, q1, p1)] = m5;
            stile[tix(r2, q1, p1)] = m6;
            stile[tix(r3, q1, p1)] = m7;
        }
    }
    __syncthreads();

    const half2 rs2           = __float2half2_rn(kInvSqrt128);
    constexpr int kChunksPerW = 32 / (kRhThreads / 32);
#pragma unroll
    for (int qq = 0; qq < kChunksPerW; ++qq) {
        const int q  = warp_id * kChunksPerW + qq;
        const int qs = q ^ lane_id;
        half2 a[4], b[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const half4 v = *reinterpret_cast<const half4*>(stile + (lane_id * 4 + i) * 64 + qs * 2);
            a[i]          = v.x;
            b[i]          = v.y;
        }
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            half2* v        = (x == 0) ? a : b;
            const half2 s0  = __hadd2(v[0], v[1]);
            const half2 d0  = __hsub2(v[0], v[1]);
            const half2 s1  = __hadd2(v[2], v[3]);
            const half2 d1  = __hsub2(v[2], v[3]);
            v[0]            = __hmul2(__hadd2(s0, s1), rs2);
            v[1]            = __hmul2(__hadd2(d0, d1), rs2);
            v[2]            = __hmul2(__hsub2(s0, s1), rs2);
            v[3]            = __hmul2(__hsub2(d0, d1), rs2);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = shuffle_had_h2x32(v[i], lane_id);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half4 v(a[i], b[i]);
            *reinterpret_cast<half4*>(stile + (lane_id * 4 + i) * 64 + qs * 2) = v;
        }
    }
    __syncthreads();

    constexpr int kRowsPerW = 128 / (kRhThreads / 32);
    const half4 sv4         = reinterpret_cast<const half4*>(svh)[nb * 32 + lane_id];
    const float2 sv01       = __half22float2(sv4.x);
    const float2 sv23       = __half22float2(sv4.y);
#pragma unroll
    for (int rr = 0; rr < kRowsPerW; ++rr) {
        const int R         = warp_id * kRowsPerW + rr;
        const int base      = R * 64 + (lane_id ^ ((R >> 2) & 31)) * 2;
        const half2 v01     = stile[base];
        const half2 v23     = stile[base + 1];
        const float v0      = __low2float(v01);
        const float v1      = __high2float(v01);
        const float v2      = __low2float(v23);
        const float v3      = __high2float(v23);
        const float s0      = v0 + v1;
        const float d0      = v0 - v1;
        const float s1      = v2 + v3;
        const float d1      = v2 - v3;
        half2 h01           = __hmul2(__floats2half2_rn(s0 + s1, d0 + d1), rs2);
        half2 h23           = __hmul2(__floats2half2_rn(s0 - s1, d0 - d1), rs2);
        h01                 = shuffle_had_h2x32(h01, lane_id);
        h23                 = shuffle_had_h2x32(h23, lane_id);
        const float su      = __half2float(suh[kb * 128 + R]);
        const float2 f01    = __half22float2(h01);
        const float2 f23    = __half22float2(h23);
        bfloat164 out_v;
        out_v.x = __floats2bfloat162_rn(f01.x * su * sv01.x, f01.y * su * sv01.y);
        out_v.y = __floats2bfloat162_rn(f23.x * su * sv23.x, f23.y * su * sv23.y);
        *reinterpret_cast<bfloat164*>(g_unpacked +
                                      static_cast<std::size_t>(kb * 128 + R) * row_len +
                                      nb * 128 + lane_id * 4) = out_v;
    }
}

__global__ __launch_bounds__(32) void had_bf16_to_hf_r_128_standalone_kernel(
    const __nv_bfloat16* __restrict__ input_ptr, half* __restrict__ output_ptr,
    const half* __restrict__ suh) {
    const std::size_t off =
        static_cast<std::size_t>(gridDim.y) * 128u * blockIdx.x + static_cast<std::size_t>(blockIdx.y) * 128u;
    had_bf16_to_hf_r_128_inner<true>(input_ptr + off, output_ptr + off,
                                     suh + static_cast<std::size_t>(blockIdx.y) * 128u,
                                     kInvSqrt128);
}

template <bool add_residual>
__global__ __launch_bounds__(32) void had_f_to_bf16_r_128_standalone_kernel(
    const float* __restrict__ input_ptr, __nv_bfloat16* __restrict__ output_ptr,
    const half* __restrict__ svh) {
    const std::size_t off =
        static_cast<std::size_t>(gridDim.y) * 128u * blockIdx.x + static_cast<std::size_t>(blockIdx.y) * 128u;
    had_f_to_bf16_r_128_inner<true, add_residual>(input_ptr + off, output_ptr + off,
                                                  svh + static_cast<std::size_t>(blockIdx.y) * 128u,
                                                  kInvSqrt128);
}

} // namespace

void launch_had_bf16_to_hf_r_128(const __nv_bfloat16* x, half* x_had, const half* suh, int m, int k,
                                 cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>(m), static_cast<unsigned int>(k / 128));
    had_bf16_to_hf_r_128_standalone_kernel<<<grid, dim3(32), 0, stream>>>(x, x_had, suh);
    EXL3_CUDA_CHECK(cudaGetLastError());
}

void launch_had_f_to_bf16_r_128(const float* c_tmp, __nv_bfloat16* out, const half* svh, int m,
                                int n, bool add_residual, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>(m), static_cast<unsigned int>(n / 128));
    if (add_residual) {
        had_f_to_bf16_r_128_standalone_kernel<true><<<grid, dim3(32), 0, stream>>>(c_tmp, out, svh);
    } else {
        had_f_to_bf16_r_128_standalone_kernel<false><<<grid, dim3(32), 0, stream>>>(c_tmp, out, svh);
    }
    EXL3_CUDA_CHECK(cudaGetLastError());
}

void exl3_reconstruct_had_bf16(const std::uint16_t* trellis, const __half* suh, const __half* svh,
                               __nv_bfloat16* out_bf16, int k, int n_full, int n_offset, int n_cols,
                               int k2, cudaStream_t stream) {
    if (!valid_k2(k2)) { throw std::invalid_argument("exl3_reconstruct_had_bf16: invalid k2"); }
    if (k <= 0 || k % 128 != 0 || n_full <= 0 || n_full % 128 != 0 || n_offset < 0 ||
        n_offset % 128 != 0 || n_cols <= 0 || n_cols % 128 != 0 || n_offset + n_cols > n_full) {
        throw std::invalid_argument(
            "exl3_reconstruct_had_bf16: dims and slice must be positive multiples of 128");
    }

    const dim3 grid(static_cast<unsigned int>(n_cols / 128), static_cast<unsigned int>(k / 128));
    const dim3 block(kRhThreads);
    const int packed_blocks_n = n_full / 16;
    const int packed_n_offset = n_offset / 16;
    const half* svh_slice     = svh + n_offset;

    switch (k2) {
        case 3:
            reconstruct_had_bf16_kernel<1, true><<<grid, block, 0, stream>>>(
                out_bf16, trellis, suh, svh_slice, packed_blocks_n, packed_n_offset);
            break;
        case 4:
            reconstruct_had_bf16_kernel<2, false><<<grid, block, 0, stream>>>(
                out_bf16, trellis, suh, svh_slice, packed_blocks_n, packed_n_offset);
            break;
        case 5:
            reconstruct_had_bf16_kernel<2, true><<<grid, block, 0, stream>>>(
                out_bf16, trellis, suh, svh_slice, packed_blocks_n, packed_n_offset);
            break;
        case 6:
            reconstruct_had_bf16_kernel<3, false><<<grid, block, 0, stream>>>(
                out_bf16, trellis, suh, svh_slice, packed_blocks_n, packed_n_offset);
            break;
        case 7:
            reconstruct_had_bf16_kernel<3, true><<<grid, block, 0, stream>>>(
                out_bf16, trellis, suh, svh_slice, packed_blocks_n, packed_n_offset);
            break;
        case 8:
            reconstruct_had_bf16_kernel<4, false><<<grid, block, 0, stream>>>(
                out_bf16, trellis, suh, svh_slice, packed_blocks_n, packed_n_offset);
            break;
        case 10:
            reconstruct_had_bf16_kernel<5, false><<<grid, block, 0, stream>>>(
                out_bf16, trellis, suh, svh_slice, packed_blocks_n, packed_n_offset);
            break;
        case 12:
            reconstruct_had_bf16_kernel<6, false><<<grid, block, 0, stream>>>(
                out_bf16, trellis, suh, svh_slice, packed_blocks_n, packed_n_offset);
            break;
        default:
            throw std::invalid_argument("exl3_reconstruct_had_bf16: unsupported k2");
    }
    EXL3_CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::exl3
