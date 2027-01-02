#include "native.h"
#include <stdio.h>
#include <stdatomic.h>

static CUresult as_driver(cudaError_t e) {
    switch (e) {
    case cudaSuccess:
        return CUDA_SUCCESS;
    case cudaErrorNoDevice:
        return CUDA_ERROR_NO_DEVICE;
    case cudaErrorInvalidDevice:
        return CUDA_ERROR_INVALID_DEVICE;
    case cudaErrorMemoryAllocation:
        return CUDA_ERROR_OUT_OF_MEMORY;
    case cudaErrorInvalidResourceHandle:
        return CUDA_ERROR_INVALID_HANDLE;
    case cudaErrorNotReady:
        return CUDA_ERROR_NOT_READY;
    case cudaErrorNotSupported:
        return CUDA_ERROR_NOT_SUPPORTED;
    case cudaErrorInvalidValue:
    case cudaErrorInvalidMemcpyDirection:
        return CUDA_ERROR_INVALID_VALUE;
    default:
        return CUDA_ERROR_UNKNOWN;
    }
}
CUresult cuGetErrorName(CUresult e, const char **s) {
    if (!s)
        return CUDA_ERROR_INVALID_VALUE;
#define NAME(x)                                                                                              \
    case x:                                                                                                  \
        *s = #x;                                                                                             \
        return CUDA_SUCCESS
    switch (e) {
        NAME(CUDA_SUCCESS);
        NAME(CUDA_ERROR_INVALID_VALUE);
        NAME(CUDA_ERROR_OUT_OF_MEMORY);
        NAME(CUDA_ERROR_NOT_INITIALIZED);
        NAME(CUDA_ERROR_NO_DEVICE);
        NAME(CUDA_ERROR_INVALID_DEVICE);
        NAME(CUDA_ERROR_INVALID_CONTEXT);
        NAME(CUDA_ERROR_INVALID_HANDLE);
        NAME(CUDA_ERROR_NOT_FOUND);
        NAME(CUDA_ERROR_INVALID_IMAGE);
        NAME(CUDA_ERROR_NOT_SUPPORTED);
        NAME(CUDA_ERROR_NOT_READY);
        NAME(CUDA_ERROR_LAUNCH_FAILED);
        NAME(CUDA_ERROR_FILE_NOT_FOUND);
        NAME(CUDA_ERROR_UNKNOWN);
    default:
        *s = NULL;
        return CUDA_ERROR_INVALID_VALUE;
    }
#undef NAME
}
CUresult cuGetErrorString(CUresult e, const char **s) { return cuGetErrorName(e, s); }
CUresult cuInit(unsigned flags) {
    if (flags)
        return CUDA_ERROR_INVALID_VALUE;
    return available() ? CUDA_SUCCESS : CUDA_ERROR_NO_DEVICE;
}
CUresult cuDriverGetVersion(int *v) { return as_driver(cudaDriverGetVersion(v)); }
CUresult cuDeviceGetCount(int *n) { return as_driver(cudaGetDeviceCount(n)); }
CUresult cuDeviceGet(CUdevice *dev, int d) {
    if (!dev)
        return CUDA_ERROR_INVALID_VALUE;
    if (d || !available())
        return CUDA_ERROR_INVALID_DEVICE;
    *dev = 0;
    return CUDA_SUCCESS;
}
CUresult cuDeviceGetName(char *name, int len, CUdevice d) {
    if (!name || len <= 0)
        return CUDA_ERROR_INVALID_VALUE;
    struct cudaDeviceProp p;
    cudaError_t e = cudaGetDeviceProperties(&p, d);
    if (!e)
        snprintf(name, len, "%s", p.name);
    return as_driver(e);
}
CUresult cuDeviceGetAttribute(int *v, CUdevice_attribute a, CUdevice d) {
    if (a == CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED && !d && v) {
        *v = 0;
        return CUDA_SUCCESS;
    }
    return as_driver(cudaDeviceGetAttribute(v, (enum cudaDeviceAttr)a, d));
}
CUresult cuDeviceTotalMem(size_t *n, CUdevice d) {
    if (d)
        return CUDA_ERROR_INVALID_DEVICE;
    size_t f;
    return as_driver(cudaMemGetInfo(&f, n));
}

// Single-device primary context. Driver and runtime use the same tinynv queue.
static _Thread_local CUcontext current;
static atomic_uint retained;
CUresult cuDevicePrimaryCtxRetain(CUcontext *ctx, CUdevice d) {
    if (!ctx)
        return CUDA_ERROR_INVALID_VALUE;
    if (d || !available())
        return CUDA_ERROR_INVALID_DEVICE;
    atomic_fetch_add(&retained, 1);
    *ctx = (CUcontext)tinycudart_device();
    return CUDA_SUCCESS;
}
CUresult cuDevicePrimaryCtxRelease(CUdevice d) {
    if (d)
        return CUDA_ERROR_INVALID_DEVICE;
    unsigned n = atomic_load(&retained);
    while (n && !atomic_compare_exchange_weak(&retained, &n, n - 1)) {
    }
    return n ? CUDA_SUCCESS : CUDA_ERROR_INVALID_CONTEXT;
}
CUresult cuCtxGetCurrent(CUcontext *ctx) {
    if (!ctx)
        return CUDA_ERROR_INVALID_VALUE;
    *ctx = current;
    return CUDA_SUCCESS;
}
CUresult cuCtxSetCurrent(CUcontext ctx) {
    if (ctx && (!available() || ctx != (CUcontext)tinycudart_device()))
        return CUDA_ERROR_INVALID_CONTEXT;
    current = ctx;
    return CUDA_SUCCESS;
}
CUresult cuCtxGetDevice(CUdevice *dev) { return cuDeviceGet(dev, 0); }
CUresult cuCtxSynchronize(void) {
    return available() ? as_driver(cudaDeviceSynchronize()) : CUDA_ERROR_NO_DEVICE;
}
CUresult cuMemGetInfo(size_t *f, size_t *t) { return as_driver(cudaMemGetInfo(f, t)); }
CUresult cuMemAlloc(CUdeviceptr *p, size_t n) {
    if (!p)
        return CUDA_ERROR_INVALID_VALUE;
    void *v = NULL;
    CUresult err = as_driver(cudaMalloc(&v, n));
    *p = (uintptr_t)v;
    return err;
}
CUresult cuMemFree(CUdeviceptr p) { return as_driver(cudaFree((void *)p)); }
#define COPY(op, D, S, kind)                                                                                 \
    CUresult op(D dst, S src, size_t n) {                                                                    \
        return as_driver(cudaMemcpy((void *)dst, (const void *)src, n, kind));                               \
    }                                                                                                        \
    CUresult op##Async(D dst, S src, size_t n, CUstream stream) {                                            \
        return as_driver(cudaMemcpyAsync((void *)dst, (const void *)src, n, kind, stream));                  \
    }
COPY(cuMemcpyHtoD, CUdeviceptr, const void *, cudaMemcpyHostToDevice)
COPY(cuMemcpyDtoH, void *, CUdeviceptr, cudaMemcpyDeviceToHost)
COPY(cuMemcpyDtoD, CUdeviceptr, CUdeviceptr, cudaMemcpyDeviceToDevice)
COPY(cuMemcpy, CUdeviceptr, CUdeviceptr, cudaMemcpyDefault)
#undef COPY

CUresult cuMemsetD8(CUdeviceptr p, unsigned char v, size_t n) {
    return as_driver(cudaMemset((void *)p, v, n));
}
CUresult cuMemsetD8Async(CUdeviceptr p, unsigned char v, size_t n, CUstream s) {
    return as_driver(cudaMemsetAsync((void *)p, v, n, s));
}
CUresult cuStreamCreate(CUstream *s, unsigned flags) {
    if (!s || flags > CU_STREAM_NON_BLOCKING)
        return CUDA_ERROR_INVALID_VALUE;
    return available() ? as_driver(cudaStreamCreateWithFlags(s, flags)) : CUDA_ERROR_NO_DEVICE;
}
CUresult cuStreamSynchronize(CUstream s) { return as_driver(cudaStreamSynchronize(s)); }
CUresult cuStreamQuery(CUstream s) { return as_driver(cudaStreamQuery(s)); }
CUresult cuStreamDestroy(CUstream s) { return as_driver(cudaStreamDestroy(s)); }
CUresult cuStreamWaitEvent(CUstream s, CUevent e, unsigned flags) {
    return as_driver(cudaStreamWaitEvent(s, e, flags));
}
CUresult cuEventCreate(CUevent *e, unsigned flags) {
    if (!e)
        return CUDA_ERROR_INVALID_VALUE;
    return available() ? as_driver(cudaEventCreateWithFlags(e, flags)) : CUDA_ERROR_NO_DEVICE;
}
CUresult cuEventRecord(CUevent e, CUstream s) { return as_driver(cudaEventRecord(e, s)); }
CUresult cuEventSynchronize(CUevent e) { return as_driver(cudaEventSynchronize(e)); }
CUresult cuEventQuery(CUevent e) { return as_driver(cudaEventQuery(e)); }
CUresult cuEventDestroy(CUevent e) { return as_driver(cudaEventDestroy(e)); }
CUresult cuEventElapsedTime(float *ms, CUevent a, CUevent b) {
    return as_driver(cudaEventElapsedTime(ms, a, b));
}

static _Thread_local CUcontext previous[32];
static _Thread_local unsigned depth;
CUresult cuCtxPushCurrent(CUcontext ctx) {
    if (!ctx || !available() || ctx != (CUcontext)tinycudart_device())
        return CUDA_ERROR_INVALID_CONTEXT;
    if (depth == 32)
        return CUDA_ERROR_OUT_OF_MEMORY;
    previous[depth++] = current;
    current = ctx;
    return CUDA_SUCCESS;
}
CUresult cuCtxPopCurrent(CUcontext *out) {
    if (!out)
        return CUDA_ERROR_INVALID_VALUE;
    if (!current)
        return CUDA_ERROR_INVALID_CONTEXT;
    *out = current;
    current = depth ? previous[--depth] : NULL;
    return CUDA_SUCCESS;
}
CUresult cuCtxCreate(CUcontext *out, CUctxCreateParams *options, unsigned flags, CUdevice dev) {
    if (options || flags)
        return CUDA_ERROR_NOT_SUPPORTED;
    CUresult err = cuDevicePrimaryCtxRetain(out, dev);
    if (err)
        return err;
    err = cuCtxPushCurrent(*out);
    if (err)
        cuDevicePrimaryCtxRelease(dev);
    return err;
}
CUresult cuCtxCreate_v3(CUcontext *out, CUexecAffinityParam *params, int count, unsigned flags,
                        CUdevice dev) {
    if (params || count)
        return CUDA_ERROR_NOT_SUPPORTED;
    return cuCtxCreate(out, NULL, flags, dev);
}
CUresult cuCtxCreate_v2(CUcontext *out, unsigned flags, CUdevice dev) {
    return cuCtxCreate(out, NULL, flags, dev);
}
CUresult cuCtxDestroy(CUcontext ctx) {
    if (!ctx || !available() || ctx != (CUcontext)tinycudart_device())
        return CUDA_ERROR_INVALID_CONTEXT;
    CUresult err = cuDevicePrimaryCtxRelease(0);
    if (!err && current == ctx)
        return cuCtxPopCurrent(&ctx);
    return err;
}
CUresult cuCtxGetDevice_v2(CUdevice *d, CUcontext ctx) {
    if (!ctx || !available() || ctx != (CUcontext)tinycudart_device())
        return CUDA_ERROR_INVALID_CONTEXT;
    return cuDeviceGet(d, 0);
}
CUresult cuDevicePrimaryCtxGetState(CUdevice d, unsigned *flags, int *active) {
    if (d)
        return CUDA_ERROR_INVALID_DEVICE;
    if (!flags || !active)
        return CUDA_ERROR_INVALID_VALUE;
    *flags = 0;
    *active = atomic_load(&retained) > 0;
    return CUDA_SUCCESS;
}
CUresult cuMemAllocHost(void **p, size_t bytes) {
    if (!available())
        return CUDA_ERROR_NO_DEVICE;
    return as_driver(cudaMallocHost(p, bytes));
}
CUresult cuMemFreeHost(void *p) { return as_driver(cudaFreeHost(p)); }
CUresult cuStreamCreateWithPriority(CUstream *s, unsigned flags, int priority) {
    return as_driver(cudaStreamCreateWithPriority(s, flags, priority));
}

// cudaTypedefs.h defines the version cutovers for incompatible call signatures.
#undef cuGetProcAddress
CUresult cuGetProcAddress(const char *, void **, int, cuuint64_t);
CUresult cuGetProcAddress_v2(const char *name, void **out, int version, cuuint64_t flags,
                             CUdriverProcAddressQueryResult *status) {
    if (!name || !out || flags > 2 || version <= 0)
        return CUDA_ERROR_INVALID_VALUE;
    *out = NULL;
    if (status)
        *status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    struct entry {
        const char *name;
        int since;
        void *fn;
    };
#define ENTRY(fn, ver)                                                                                       \
    {                                                                                                        \
        #fn, ver, (void *)&fn                                                                                \
    }
    static const struct entry entries[] = {{"cuCtxCreate", 12050, (void *)&cuCtxCreate_v4},
                                           {"cuCtxCreate", 11040, (void *)&cuCtxCreate_v3},
                                           {"cuCtxCreate", 3020, (void *)&cuCtxCreate_v2},
                                           {"cuCtxGetDevice", 13000, (void *)&cuCtxGetDevice_v2},
                                           {"cuGetProcAddress", 12000, (void *)&cuGetProcAddress_v2},
                                           ENTRY(cuGetProcAddress, 11030),
                                           ENTRY(cuInit, 2000),
                                           ENTRY(cuDeviceGetCount, 2000),
                                           ENTRY(cuDeviceGet, 2000),
                                           ENTRY(cuDeviceGetName, 2000),
                                           ENTRY(cuDeviceTotalMem, 3020),
                                           ENTRY(cuDriverGetVersion, 2020),
                                           ENTRY(cuDeviceGetAttribute, 2000),
                                           ENTRY(cuDevicePrimaryCtxRetain, 7000),
                                           ENTRY(cuDevicePrimaryCtxRelease, 11000),
                                           ENTRY(cuDevicePrimaryCtxGetState, 7000),
                                           ENTRY(cuGetErrorName, 6000),
                                           ENTRY(cuGetErrorString, 6000),
                                           ENTRY(cuCtxGetCurrent, 4000),
                                           ENTRY(cuCtxSetCurrent, 4000),
                                           ENTRY(cuCtxSynchronize, 2000),
                                           ENTRY(cuCtxPushCurrent, 4000),
                                           ENTRY(cuCtxPopCurrent, 4000),
                                           ENTRY(cuCtxDestroy, 4000),
                                           ENTRY(cuCtxGetDevice, 2000),
                                           ENTRY(cuMemGetInfo, 3020),
                                           ENTRY(cuMemGetAddressRange, 3020),
                                           ENTRY(cuMemAlloc, 3020),
                                           ENTRY(cuMemFree, 3020),
                                           ENTRY(cuMemAllocHost, 3020),
                                           ENTRY(cuMemFreeHost, 2000),
                                           ENTRY(cuMemcpyHtoD, 3020),
                                           ENTRY(cuMemcpyDtoH, 3020),
                                           ENTRY(cuMemcpyDtoD, 3020),
                                           ENTRY(cuMemcpyHtoDAsync, 3020),
                                           ENTRY(cuMemcpyDtoHAsync, 3020),
                                           ENTRY(cuMemcpyDtoDAsync, 3020),
                                           ENTRY(cuMemcpy, 4000),
                                           ENTRY(cuMemcpyAsync, 4000),
                                           ENTRY(cuMemsetD8, 3020),
                                           ENTRY(cuMemsetD8Async, 3020),
                                           ENTRY(cuModuleLoad, 2000),
                                           ENTRY(cuModuleLoadData, 2000),
                                           ENTRY(cuModuleLoadDataEx, 2010),
                                           ENTRY(cuModuleUnload, 2000),
                                           ENTRY(cuModuleGetFunction, 2000),
                                           ENTRY(cuFuncGetAttribute, 2020),
                                           ENTRY(cuFuncSetAttribute, 9000),
                                           ENTRY(cuFuncGetParamInfo, 12040),
                                           ENTRY(cuLaunchKernel, 4000),
                                           ENTRY(cuLaunchKernelEx, 11060),
                                           ENTRY(cuStreamCreate, 2000),
                                           ENTRY(cuStreamCreateWithPriority, 5050),
                                           ENTRY(cuStreamDestroy, 4000),
                                           ENTRY(cuStreamQuery, 2000),
                                           ENTRY(cuStreamSynchronize, 2000),
                                           ENTRY(cuStreamWaitEvent, 3020),
                                           ENTRY(cuEventCreate, 2000),
                                           ENTRY(cuEventRecord, 2000),
                                           ENTRY(cuEventQuery, 2000),
                                           ENTRY(cuEventSynchronize, 2000),
                                           ENTRY(cuEventDestroy, 4000),
                                           ENTRY(cuEventElapsedTime, 2000)};
#undef ENTRY
    for (size_t i = 0; i < sizeof(entries) / sizeof(entries[0]); i++) {
        if (strcmp(entries[i].name, name))
            continue;
        if (version >= entries[i].since) {
            *out = entries[i].fn;
            if (status)
                *status = CU_GET_PROC_ADDRESS_SUCCESS;
            break;
        }
        if (status)
            *status = CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT;
    }
    return CUDA_SUCCESS;
}
CUresult cuGetProcAddress(const char *name, void **out, int version, cuuint64_t flags) {
    return cuGetProcAddress_v2(name, out, version, flags, NULL);
}
cudaError_t cudaGetDriverEntryPointByVersion(const char *name, void **out, unsigned version,
                                             unsigned long long flags,
                                             enum cudaDriverEntryPointQueryResult *status) {
    CUdriverProcAddressQueryResult st;
    if (cuGetProcAddress_v2(name, out, version, flags, &st))
        return cudaErrorInvalidValue;
    if (status)
        *status = (enum cudaDriverEntryPointQueryResult)st;
    return cudaSuccess;
}
cudaError_t cudaGetDriverEntryPoint(const char *name, void **out, unsigned long long flags,
                                    enum cudaDriverEntryPointQueryResult *status) {
    return cudaGetDriverEntryPointByVersion(name, out, CUDA_VERSION, flags, status);
}
