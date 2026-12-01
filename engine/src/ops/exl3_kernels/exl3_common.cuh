#pragma once
//
// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors
//
// Pure-CUDA common types, architecture gates, and PTX primitives for EXL3 kernels.
//

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::exl3 {

// Architecture capability classes (matching ExLlamaV3 DevCtx).
inline constexpr int kCcOld       = 1;
inline constexpr int kCcAmpere    = 2;
inline constexpr int kCcAda       = 3;
inline constexpr int kCcHopper    = 4;
inline constexpr int kCcBlackwell = 5;

inline constexpr int kMaxDevices = 16;

// Dynamic shared memory ceiling the EXL3 GEMM shapes are static_asserted against (90 KiB).
inline constexpr int kExl3SmemMaxDefault = 90 * 1024;
inline constexpr int kExl3SmemMaxSm75    = 64 * 1024;

// Chunked reconstruct_had_bf16 temporary buffer cap (RFC Task 1: <= 64 MiB).
inline constexpr std::size_t kReconstructMaxBytes = 64u << 20;

// Persistent per-device lock buffer dimensions (~4 MiB locks + 16 KiB sq completion counters).
inline constexpr std::size_t kMaxTilesC        = 1024u * 1024u;
inline constexpr int kSqCountersCap            = 4096; // supports size_n up to 1,048,576
inline constexpr std::size_t kLockBufferInts   = kMaxTilesC + static_cast<std::size_t>(kSqCountersCap);

// 1 / sqrt(128)
inline constexpr float kInvSqrt128 = 0.08838834764831845f;

// Compile-time sm_75 fallback gate (NInfer targets sm_80/86/89/120a, kept for completeness).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
#define NINFER_EXL3_SM75 1
#else
#define NINFER_EXL3_SM75 0
#endif

__host__ __device__ constexpr int exl3_ceil_div(int x, int y) noexcept {
    return (x + y - 1) / y;
}

__host__ __device__ constexpr int exl3_min(int a, int b) noexcept {
    return a < b ? a : b;
}

__host__ __device__ constexpr int exl3_max(int a, int b) noexcept {
    return a > b ? a : b;
}

__host__ __device__ constexpr std::size_t exl3_align_up(std::size_t v, std::size_t align) noexcept {
    return (v + align - 1u) & ~(align - 1u);
}

inline void exl3_cuda_check(cudaError_t code, const char* expr, const char* file, int line) {
    if (code != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("EXL3 CUDA error in ") + expr + ": " +
                                 cudaGetErrorString(code) + " (" + file + ":" +
                                 std::to_string(line) + ")");
    }
}

#define EXL3_CUDA_CHECK(expr) \
    ::ninfer::ops::exl3::exl3_cuda_check((expr), #expr, __FILE__, __LINE__)

// Packed 4-element vector types.
struct __align__(8) half4 {
    half2 x;
    half2 y;
    half4() = default;
    __device__ half4(half2 x_, half2 y_) : x(x_), y(y_) {}
};

struct __align__(8) bfloat164 {
    __nv_bfloat162 x;
    __nv_bfloat162 y;
    bfloat164() = default;
    __device__ bfloat164(__nv_bfloat162 x_, __nv_bfloat162 y_) : x(x_), y(y_) {}
};

union half_uint16 {
    std::uint16_t as_uint16;
    half as_half;
    __device__ half_uint16(std::uint16_t val) : as_uint16(val) {}
    __device__ half_uint16(half val) : as_half(val) {}
    __device__ half_uint16() : as_uint16(0) {}
};

// Tensor core MMA fragments.
template <typename T, int N>
struct Vec {
    T elems[N];
    __device__ __forceinline__ T& operator[](int i) { return elems[i]; }
    __device__ __forceinline__ const T& operator[](int i) const { return elems[i]; }
};

using FragA   = Vec<half2, 4>;
using FragB   = Vec<half2, 2>;
using FragC   = Vec<float, 4>;
using FragC_h = Vec<half2, 2>;

#if defined(__CUDACC__)

// FP16 @ FP16 + FP32 -> FP32 (m16n8k16)
__device__ __forceinline__ void ptx_mma_m16n8k16(const FragA& frag_a, const FragB& frag_b,
                                                 FragC& frag_c) {
    const std::uint32_t* a = reinterpret_cast<const std::uint32_t*>(&frag_a);
    const std::uint32_t* b = reinterpret_cast<const std::uint32_t*>(&frag_b);
    float* c               = reinterpret_cast<float*>(&frag_c);
    const float* d         = reinterpret_cast<const float*>(&frag_c);
#if NINFER_EXL3_SM75
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]), "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
        : "r"(a[2]), "r"(a[3]), "r"(b[1]), "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
#else
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(d[0]), "f"(d[1]),
          "f"(d[2]), "f"(d[3]));
#endif
}

// FP16 @ FP16 + FP16 -> FP16 (m16n8k16)
__device__ __forceinline__ void ptx_mma_m16n8k16(const FragA& frag_a, const FragB& frag_b,
                                                 FragC_h& frag_c) {
    const std::uint32_t* a = reinterpret_cast<const std::uint32_t*>(&frag_a);
    const std::uint32_t* b = reinterpret_cast<const std::uint32_t*>(&frag_b);
    std::uint32_t* c       = reinterpret_cast<std::uint32_t*>(&frag_c);
    const std::uint32_t* d = reinterpret_cast<const std::uint32_t*>(&frag_c);
#if NINFER_EXL3_SM75
    asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
        : "=r"(c[0]), "=r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(d[0]), "r"(d[1]));
    asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
        : "=r"(c[0]), "=r"(c[1])
        : "r"(a[2]), "r"(a[3]), "r"(b[1]), "r"(d[0]), "r"(d[1]));
#else
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
        : "=r"(c[0]), "=r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(d[0]), "r"(d[1]));
#endif
}

__device__ __forceinline__ void barrier_acquire(int* lock, int stage) {
    if (threadIdx.x == 0) {
        volatile int state = -1;
        do {
            asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\n" : "=r"(state) : "l"(lock));
        } while (state != stage);
    }
    __syncthreads();
}

__device__ __forceinline__ void barrier_release(int* lock, int val, bool reset) {
    __syncthreads();
    if (threadIdx.x == 0) {
        if (reset) {
            *lock = 0;
            return;
        }
        asm volatile("fence.acq_rel.gpu;\n");
        asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" : : "l"(lock), "r"(val));
    }
}

__device__ __forceinline__ void cp_async(void* smem_ptr, const void* glob_ptr) {
#if NINFER_EXL3_SM75
    uint4 v                             = *reinterpret_cast<const uint4*>(glob_ptr);
    *reinterpret_cast<uint4*>(smem_ptr) = v;
#else
    constexpr int bytes = 16;
    std::uint32_t smem  = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("{\n"
                 "   cp.async.cg.shared.global [%0], [%1], %2;\n"
                 "}\n" :: "r"(smem),
                 "l"(glob_ptr), "n"(bytes));
#endif
}

__device__ __forceinline__ void cp_async_fence() {
#if !NINFER_EXL3_SM75
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if !NINFER_EXL3_SM75
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ void ldsm4(FragA& frag_a, const void* smem_ptr) {
    std::uint32_t* a   = reinterpret_cast<std::uint32_t*>(&frag_a);
    std::uint32_t smem = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(smem));
}

__device__ __forceinline__ int dp4a_us(std::uint32_t a, std::uint32_t b, int c) {
    int d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

#define EXL3_FSHF_IMM(dst, lo, hi, imm) \
    asm("shf.r.wrap.b32 %0, %1, %2, " #imm ";" : "=r"(dst) : "r"(lo), "r"(hi))
#define EXL3_BFE16_IMM(dst, src, imm) \
    asm("bfe.u32 %0, %1, " #imm ", 16;" : "=r"(dst) : "r"(src))

#endif // defined(__CUDACC__)

} // namespace ninfer::ops::exl3
