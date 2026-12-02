// Copyright (c) 2025 Turboderp (ExLlamaV3, MIT License)
// Copyright (c) 2026 Sparkle-Qwen27b-Kvmem-ninfer contributors
//
// Per-device initialization: queries hardware facts, probes cooperative CUDA Graph
// capture safety on Windows WDDM / Linux, allocates persistent zeroed locks + sq_counters,
// configures cudaFuncSetAttribute ONCE for every instantiated EXL3 kernel, and initializes
// a per-device cuBLAS handle.
//

#include "exl3_devctx.h"
#include "exl3_gemm_instances.cuh"
#include "exl3_gemv_int8_instances.cuh"
#include "exl3_gemv_int8_kernel.cuh"

#include <cooperative_groups.h>

#include <array>
#include <stdexcept>

namespace ninfer::ops::exl3 {

namespace {

__global__ void exl3_coop_graph_probe_kernel(int* flag) {
    auto grid = cooperative_groups::this_grid();
    grid.sync();
    if (blockIdx.x == 0 && threadIdx.x == 0 && flag) { *flag = 1; }
}

bool probe_coop_graph_capture(int device) {
    int prev_dev = 0;
    EXL3_CUDA_CHECK(cudaGetDevice(&prev_dev));
    if (prev_dev != device) { EXL3_CUDA_CHECK(cudaSetDevice(device)); }

    cudaStream_t stream     = nullptr;
    cudaGraph_t graph       = nullptr;
    cudaGraphExec_t exec    = nullptr;
    int* d_flag             = nullptr;
    bool ok                 = false;

    do {
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) break;
        if (cudaMalloc(&d_flag, sizeof(int)) != cudaSuccess) break;
        if (cudaMemsetAsync(d_flag, 0, sizeof(int), stream) != cudaSuccess) break;

        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) break;
        void* args[] = {&d_flag};
        const cudaError_t launch_err = cudaLaunchCooperativeKernel(
            reinterpret_cast<void*>(exl3_coop_graph_probe_kernel), dim3(1), dim3(32), args, 0,
            stream);
        const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
        if (launch_err != cudaSuccess || end_err != cudaSuccess || !graph) {
            cudaGetLastError();
            break;
        }
        if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
            cudaGetLastError();
            break;
        }
        if (cudaGraphLaunch(exec, stream) != cudaSuccess) {
            cudaGetLastError();
            break;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            cudaGetLastError();
            break;
        }
        int h_flag = 0;
        if (cudaMemcpy(&h_flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess &&
            h_flag == 1) {
            ok = true;
        }
    } while (false);

    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    if (d_flag) cudaFree(d_flag);
    if (stream) cudaStreamDestroy(stream);
    if (prev_dev != device) { cudaSetDevice(prev_dev); }
    return ok;
}

void configure_all_kernel_attributes(const DeviceState& st) {
    // 1. Tier-1 int8 GEMV kernels (sq + coop) for all 8 bitrates.
    constexpr std::array<int, 8> kAllK2 = {3, 4, 5, 6, 7, 8, 10, 12};
    for (int k2 : kAllK2) {
        const Exl3Bitrate br = decode_k2(k2);
        for (bool residual : {false, true}) {
            for (bool add_res : {false, true}) {
                // sq: M = 1 (both residual=false/true), M = 2 (residual=false only)
                for (int M : {1, 2}) {
                    if (M >= 2 && residual) continue;
                    void* fn = select_gemv_int8_sq_kernel(br.bits, br.half, M, residual, add_res);
                    if (!fn) continue;
                    const int rows_max = gemv_int8_sq_rows_max(M, residual);
                    const int req_smem = static_cast<int>(
                        gemv_int8_sq_smem_bytes(br.bits, br.half, M, residual, rows_max));
                    if (req_smem <= st.smem_max_optin) {
                        EXL3_CUDA_CHECK(cudaFuncSetAttribute(
                            fn, cudaFuncAttributeMaxDynamicSharedMemorySize, req_smem));
                        EXL3_CUDA_CHECK(cudaFuncSetAttribute(
                            fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                            cudaSharedmemCarveoutMaxShared));
                    }
                }
                // coop
                void* fn = select_gemv_int8_coop_kernel(br.bits, br.half, residual, add_res);
                if (fn) {
                    const int req_smem =
                        static_cast<int>(gemv_int8_coop_max_smem_bytes(br.bits, br.half));
                    if (req_smem <= st.smem_max_optin) {
                        EXL3_CUDA_CHECK(cudaFuncSetAttribute(
                            fn, cudaFuncAttributeMaxDynamicSharedMemorySize, req_smem));
                        EXL3_CUDA_CHECK(cudaFuncSetAttribute(
                            fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                            cudaSharedmemCarveoutMaxShared));
                    }
                }
            }
        }
    }

    // 2. Tier-3 EXL3 GEMM kernels (coop + split slab) for all 8 bitrates x 7 shapes.
    for (int k2 : kAllK2) {
        const Exl3Bitrate br = decode_k2(k2);
        for (int shape = 1; shape <= kExl3GemmNumShapes; ++shape) {
            const int need = exl3_gemm_shape_smem(shape, br.bits, br.half);
            if (need <= 0 || need > st.smem_request) continue;
            for (bool add_res : {false, true}) {
                if (void* fn = select_gemm_coop_kernel(br.bits, br.half, shape, add_res)) {
                    EXL3_CUDA_CHECK(cudaFuncSetAttribute(
                        fn, cudaFuncAttributeMaxDynamicSharedMemorySize, st.smem_request));
                }
                if (void* fn = select_gemm_slab_kernel(br.bits, br.half, shape, add_res)) {
                    EXL3_CUDA_CHECK(cudaFuncSetAttribute(
                        fn, cudaFuncAttributeMaxDynamicSharedMemorySize, st.smem_request));
                }
            }
        }
    }
}

} // namespace

Exl3Context& Exl3Context::instance() {
    static Exl3Context ctx;
    return ctx;
}

int Exl3Context::resolve_device(int device) const {
    if (device < 0) { EXL3_CUDA_CHECK(cudaGetDevice(&device)); }
    if (device < 0 || device >= kMaxDevices) {
        throw std::out_of_range("EXL3 device index out of range");
    }
    return device;
}

DeviceState& Exl3Context::ensure_initialized(int device) {
    const int dev = resolve_device(device);
    std::lock_guard<std::mutex> lock(init_mtx_);
    DeviceState& st = devices_[dev];
    if (st.initialized) return st;

    int prev_dev = 0;
    EXL3_CUDA_CHECK(cudaGetDevice(&prev_dev));
    if (prev_dev != dev) { EXL3_CUDA_CHECK(cudaSetDevice(dev)); }

    try {
        cudaDeviceProp prop{};
        EXL3_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        st.num_sms = prop.multiProcessorCount;
        if (prop.major >= 10) st.cc = kCcBlackwell;
        else if (prop.major >= 9) st.cc = kCcHopper;
        else if (prop.major >= 8 && prop.minor >= 9) st.cc = kCcAda;
        else if (prop.major >= 8) st.cc = kCcAmpere;
        else st.cc = kCcOld;

        int optin = 0;
        EXL3_CUDA_CHECK(
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        st.smem_max_optin = optin;
        st.smem_request   = exl3_min(optin, kExl3SmemMaxDefault);

        int coop_attr = 0;
        EXL3_CUDA_CHECK(cudaDeviceGetAttribute(&coop_attr, cudaDevAttrCooperativeLaunch, dev));
        st.coop_launch_supported = (coop_attr != 0);
        st.coop_graph_capture_ok =
            st.coop_launch_supported ? probe_coop_graph_capture(dev) : false;

        const std::size_t lock_bytes = kLockBufferInts * sizeof(int);
        EXL3_CUDA_CHECK(cudaMalloc(&st.locks_and_sq_counters, lock_bytes));
        EXL3_CUDA_CHECK(cudaMemset(st.locks_and_sq_counters, 0, lock_bytes));

        // cuBLAS handle is created lazily on first Tier 4 (reconstruct + cuBLAS) warmup or use
        // so decode-only or tight-VRAM workloads avoid persistent extra handle memory.
        configure_all_kernel_attributes(st);
        st.initialized = true;
    } catch (...) {
        if (st.cublas_handle) {
            cublasDestroy(st.cublas_handle);
            st.cublas_handle = nullptr;
        }
        if (st.locks_and_sq_counters) {
            cudaFree(st.locks_and_sq_counters);
            st.locks_and_sq_counters = nullptr;
        }
        if (prev_dev != dev) { cudaSetDevice(prev_dev); }
        throw;
    }

    if (prev_dev != dev) { EXL3_CUDA_CHECK(cudaSetDevice(prev_dev)); }
    return st;
}

DeviceState& Exl3Context::get_initialized_readonly(int device) {
    const int dev = resolve_device(device);
    DeviceState& st = devices_[dev];
    if (!st.initialized) {
        throw std::runtime_error(
            "EXL3 device was not initialized before CUDA Graph capture; call initialize_device() "
            "and exl3_warmup_shape() prior to cudaStreamBeginCapture");
    }
    return st;
}

cublasHandle_t Exl3Context::ensure_cublas(DeviceState& st, int device, bool capturing) {
    if (st.cublas_handle != nullptr) { return st.cublas_handle; }
    if (capturing) {
        throw std::runtime_error(
            "EXL3 cuBLAS handle was not initialized before CUDA Graph capture; call "
            "exl3_warmup_shape() prior to cudaStreamBeginCapture");
    }
    const int dev = resolve_device(device);
    int prev_dev  = 0;
    EXL3_CUDA_CHECK(cudaGetDevice(&prev_dev));
    if (prev_dev != dev) { EXL3_CUDA_CHECK(cudaSetDevice(dev)); }
    try {
        const cublasStatus_t blas_status = cublasCreate(&st.cublas_handle);
        if (blas_status != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("EXL3 cublasCreate failed with status " +
                                     std::to_string(static_cast<int>(blas_status)));
        }
    } catch (...) {
        if (prev_dev != dev) { cudaSetDevice(prev_dev); }
        throw;
    }
    if (prev_dev != dev) { EXL3_CUDA_CHECK(cudaSetDevice(prev_dev)); }
    return st.cublas_handle;
}

void Exl3Context::shutdown(int device) {
    const int dev = resolve_device(device);
    std::lock_guard<std::mutex> lock(init_mtx_);
    DeviceState& st = devices_[dev];
    if (!st.initialized) return;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != dev) cudaSetDevice(dev);

    if (st.cublas_handle) {
        cublasDestroy(st.cublas_handle);
        st.cublas_handle = nullptr;
    }
    if (st.locks_and_sq_counters) {
        cudaFree(st.locks_and_sq_counters);
        st.locks_and_sq_counters = nullptr;
    }
    {
        std::unique_lock<std::shared_mutex> cache_lock(st.cache_mtx);
        st.occ_cache.clear();
        st.plan_cache.clear();
    }
    st.initialized = false;

    if (prev_dev != dev) cudaSetDevice(prev_dev);
}

int Exl3Context::query_occupancy(DeviceState& st, void* fn, int block_dim, std::size_t smem_bytes,
                                 bool capturing) {
    const auto key = std::make_pair(fn, smem_bytes);
    {
        std::shared_lock<std::shared_mutex> rlock(st.cache_mtx);
        const auto it = st.occ_cache.find(key);
        if (it != st.occ_cache.end()) return it->second;
    }
    if (capturing) return -1;

    int max_blocks = 1;
    EXL3_CUDA_CHECK(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks, fn, block_dim, smem_bytes));
    {
        std::unique_lock<std::shared_mutex> wlock(st.cache_mtx);
        st.occ_cache[key] = max_blocks;
    }
    return max_blocks;
}

bool Exl3Context::lookup_plan(const DeviceState& st, const PlanCacheKey& key,
                              LaunchPlan& out) const {
    std::shared_lock<std::shared_mutex> rlock(st.cache_mtx);
    const auto it = st.plan_cache.find(key);
    if (it == st.plan_cache.end()) return false;
    out = it->second;
    return true;
}

void Exl3Context::store_plan(DeviceState& st, const PlanCacheKey& key, const LaunchPlan& plan) {
    std::unique_lock<std::shared_mutex> wlock(st.cache_mtx);
    st.plan_cache[key] = plan;
}

void initialize_device(int device) {
    (void)Exl3Context::instance().ensure_initialized(device);
}

void shutdown_device(int device) {
    Exl3Context::instance().shutdown(device);
}

bool device_supports_coop_graph_capture(int device) {
    return Exl3Context::instance().ensure_initialized(device).coop_graph_capture_ok;
}

} // namespace ninfer::ops::exl3
