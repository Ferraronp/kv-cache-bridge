#include "kv_cuda.h"

#include <cuda_runtime_api.h>
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#endif
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>

namespace {
thread_local char error[256];
int fail(const char * message) {
    std::snprintf(error, sizeof(error), "%s", message);
    return 1;
}
int check(cudaError_t status) {
    return status == cudaSuccess ? 0 : fail(cudaGetErrorString(status));
}
#define TRY_CUDA(expr) do { if (check(expr)) return 1; } while (false)

int device_ptr(const void * ptr) {
    cudaPointerAttributes attr{};
    TRY_CUDA(cudaPointerGetAttributes(&attr, ptr));
    return attr.type == cudaMemoryTypeDevice && attr.device == 0 && attr.devicePointer
        ? 0 : fail("Expected ordinary CUDA device memory on visible GPU 0");
}
void range_push(const char * name) {
#if __has_include(<nvtx3/nvToolsExt.h>)
    nvtxRangePushA(name);
#else
    (void) name;
#endif
}
void range_pop() {
#if __has_include(<nvtx3/nvToolsExt.h>)
    nvtxRangePop();
#endif
}
struct Phase {
    cudaStream_t stream{};
    cudaEvent_t start{};
    cudaEvent_t stop{};
    bool range{};
    ~Phase() {
        if (stream) cudaStreamSynchronize(stream);
        if (range) range_pop();
        if (stop) cudaEventDestroy(stop);
        if (start) cudaEventDestroy(start);
        if (stream) cudaStreamDestroy(stream);
    }
};
}

int kv_init() {
    TRY_CUDA(cudaSetDevice(0));
    return check(cudaFree(nullptr));
}
const char * kv_error() { return error; }
int kv_uuid(char * hex) {
    cudaDeviceProp prop{};
    TRY_CUDA(cudaGetDeviceProperties(&prop, 0));
    for (size_t i = 0; i < sizeof(prop.uuid.bytes); ++i) {
        std::snprintf(hex + 2 * i, 3, "%02x", static_cast<unsigned char>(prop.uuid.bytes[i]));
    }
    return 0;
}
int kv_versions(int * driver, int * runtime) {
    TRY_CUDA(cudaDriverGetVersion(driver));
    return check(cudaRuntimeGetVersion(runtime));
}
int kv_alloc(size_t bytes, void ** ptr, void * handle64) {
    static_assert(sizeof(cudaIpcMemHandle_t) == 64);
    cudaIpcMemHandle_t handle{};
    TRY_CUDA(cudaMalloc(ptr, bytes));
    if (check(cudaIpcGetMemHandle(&handle, *ptr))) {
        cudaFree(*ptr);
        *ptr = nullptr;
        return 1;
    }
    std::memcpy(handle64, &handle, sizeof(handle));
    return 0;
}
int kv_open(const void * handle64, void ** ptr) {
    cudaIpcMemHandle_t handle{};
    std::memcpy(&handle, handle64, sizeof(handle));
    TRY_CUDA(cudaIpcOpenMemHandle(ptr, handle, cudaIpcMemLazyEnablePeerAccess));
    if (device_ptr(*ptr)) {
        cudaIpcCloseMemHandle(*ptr);
        *ptr = nullptr;
        return 1;
    }
    return 0;
}
int kv_close(void * ptr) { return check(cudaIpcCloseMemHandle(ptr)); }
int kv_free(void * ptr) { return check(cudaFree(ptr)); }
int kv_begin(const char * name, void ** phase) {
    auto p = std::unique_ptr<Phase>(new (std::nothrow) Phase);
    if (!p) return fail("Allocating CUDA measurement state failed");
    range_push(name);
    p->range = true;
    TRY_CUDA(cudaStreamCreateWithFlags(&p->stream, cudaStreamNonBlocking));
    TRY_CUDA(cudaEventCreate(&p->start));
    TRY_CUDA(cudaEventCreate(&p->stop));
    TRY_CUDA(cudaEventRecord(p->start, p->stream));
    *phase = p.release();
    return 0;
}
int kv_copy(void * phase, void * dst, const void * src, size_t bytes) {
    if (!bytes) return fail("Expected a nonempty device copy");
    if (device_ptr(dst) || device_ptr(src)) return 1;
    return check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice,
                                static_cast<Phase *>(phase)->stream));
}
int kv_end(void * phase, float * gpu_ms) {
    std::unique_ptr<Phase> p(static_cast<Phase *>(phase));
    TRY_CUDA(cudaEventRecord(p->stop, p->stream));
    TRY_CUDA(cudaEventSynchronize(p->stop));
    return check(cudaEventElapsedTime(gpu_ms, p->start, p->stop));
}
int kv_download(void * host, const void * dev, size_t bytes) {
    if (device_ptr(dev)) return 1;
    range_push("kv_archive_d2h");
    const int result = check(cudaMemcpy(host, dev, bytes, cudaMemcpyDeviceToHost));
    range_pop();
    return result;
}
int kv_fill(void * ptr, int value, size_t bytes) {
    if (device_ptr(ptr)) return 1;
    TRY_CUDA(cudaMemset(ptr, value, bytes));
    return check(cudaDeviceSynchronize());
}

#include <cuda.h>
#include <dlfcn.h>
#include <climits>

namespace {
CUmodule quant_module{};
CUfunction quant_kernel{};
CUfunction live_kernel{};
decltype(&cuLaunchKernel) launch_quant = nullptr;
int check_driver(CUresult status) {
    if (status == CUDA_SUCCESS) return 0;
    std::snprintf(error, sizeof(error), "CUDA driver status %d", static_cast<int>(status));
    return 1;
}
}

int kv_load_quant(const char * cubin) {
    if (quant_kernel) return 0;
    void * driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!driver) return fail(dlerror());
    auto load = reinterpret_cast<decltype(&cuModuleLoad)>(dlsym(driver, "cuModuleLoad"));
    auto get_function = reinterpret_cast<decltype(&cuModuleGetFunction)>(dlsym(driver, "cuModuleGetFunction"));
    launch_quant = reinterpret_cast<decltype(&cuLaunchKernel)>(dlsym(driver, "cuLaunchKernel"));
    if (!load || !get_function || !launch_quant) return fail("CUDA driver is missing module entry points");
    if (check_driver(load(&quant_module, cubin))) return 1;
    if (check_driver(get_function(&quant_kernel, quant_module, "kv_quantize_f16"))) return 1;
    get_function(&live_kernel, quant_module, "kv_live_convert");
    return 0;
}

int kv_quant(void * phase, void * dst, const void * src, size_t values, int type) {
    if (!quant_kernel || !values || values % 32 || values / 32 > INT_MAX || (type != 8 && type != 2)) {
        return fail("Invalid GPU quantization request");
    }
    if (device_ptr(dst) || device_ptr(src)) return 1;
    int blocks = static_cast<int>(values / 32);
    void * args[] = {&src, &dst, &blocks, &type};
    return check_driver(launch_quant(quant_kernel, (blocks + 127) / 128, 1, 1, 128, 1, 1, 0,
                                    static_cast<Phase *>(phase)->stream, args, nullptr));
}

int kv_upload_probe(void * dst, const void * host, size_t bytes) {
    if (device_ptr(dst)) return 1;
    return check(cudaMemcpy(dst, host, bytes, cudaMemcpyHostToDevice));
}

int kv_export_range(const void * ptr, size_t bytes, void * handle64, size_t * offset, size_t * capacity) {
    if (!bytes || device_ptr(ptr)) return 1;
    void * driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!driver) return fail(dlerror());
    auto address_range = reinterpret_cast<decltype(&cuMemGetAddressRange)>(dlsym(driver, "cuMemGetAddressRange_v2"));
    CUdeviceptr base = 0;
    const auto address = reinterpret_cast<CUdeviceptr>(ptr);
    const int result = address_range ? check_driver(address_range(&base, capacity, address))
                                     : fail("CUDA driver is missing cuMemGetAddressRange_v2");
    dlclose(driver);
    if (result) return 1;
    if (address < base || address - base > *capacity || bytes > *capacity - (address - base)) {
        return fail("KV receive range is outside its CUDA allocation");
    }
    cudaIpcMemHandle_t handle{};
    TRY_CUDA(cudaIpcGetMemHandle(&handle, reinterpret_cast<void *>(base)));
    std::memcpy(handle64, &handle, sizeof(handle));
    *offset = address - base;
    return 0;
}

int kv_convert_live(void * phase, void * dst, const void * src, size_t values, int src_type, int dst_type) {
    if (!live_kernel || !values || values % 32 || values / 32 > INT_MAX ||
            (src_type != 1 && src_type != 43) || (dst_type != 1 && dst_type != 43 && dst_type != 8 && dst_type != 2)) {
        return fail("Invalid live GPU KV conversion request");
    }
    if (device_ptr(dst) || device_ptr(src)) return 1;
    int blocks = static_cast<int>(values / 32);
    void * args[] = {&src, &dst, &blocks, &src_type, &dst_type};
    return check_driver(launch_quant(live_kernel, (blocks + 127) / 128, 1, 1, 128, 1, 1, 0,
                                    static_cast<Phase *>(phase)->stream, args, nullptr));
}
