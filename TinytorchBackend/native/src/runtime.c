#include "native.h"
#include "memory_fill.h"
#include <pthread.h>
#include <stdatomic.h>

extern cudaError_t base_cudaGetDeviceProperties_v2(struct cudaDeviceProp *, int);
extern cudaError_t base_cudaDeviceGetAttribute(int *, enum cudaDeviceAttr, int);
extern cudaError_t base_cudaMemcpyAsync(void *, const void *, size_t, enum cudaMemcpyKind, cudaStream_t);
extern cudaError_t base_cudaMemcpy(void *, const void *, size_t, enum cudaMemcpyKind);
extern cudaError_t base_cudaSetDevice(int);

// The upstream shim has a host-only test device. Never expose it to applications.
tinynv_status_t base_tinynv_init(void) {
    const char *s = getenv("TINYNV_SOCKET");
    return s && *s ? tinynv_init() : TINYNV_ERR_NODEV;
}

static cudaError_t result(cudaError_t e) {
    if (e)
        tinycudart_set_error(e);
    return e;
}

cudaError_t cudaGetDeviceCount(int *n) {
    if (!n)
        return result(cudaErrorInvalidValue);
    *n = available() ? 1 : 0;
    return cudaSuccess;
}
cudaError_t cudaSetDevice(int d) {
    if (d)
        return result(cudaErrorInvalidDevice);
    return available() ? base_cudaSetDevice(d) : result(cudaErrorNoDevice);
}
static atomic_uint device_flags;

cudaError_t cudaSetDeviceFlags(unsigned flags) {
    const unsigned schedule = flags & cudaDeviceScheduleMask;
    const unsigned supported = cudaDeviceScheduleMask | cudaDeviceLmemResizeToMax;
    if (schedule != cudaDeviceScheduleAuto && schedule != cudaDeviceScheduleSpin &&
        schedule != cudaDeviceScheduleYield && schedule != cudaDeviceScheduleBlockingSync)
        return result(cudaErrorInvalidValue);
    if (flags & ~supported)
        return result((flags & ~supported) == cudaDeviceMapHost ? cudaErrorNotSupported
                                                                : cudaErrorInvalidValue);
    if (!available())
        return result(cudaErrorNoDevice);
    atomic_store(&device_flags, flags);
    return cudaSuccess;
}

cudaError_t cudaGetDeviceFlags(unsigned *flags) {
    if (!flags)
        return result(cudaErrorInvalidValue);
    if (!available())
        return result(cudaErrorNoDevice);
    *flags = atomic_load(&device_flags);
    return cudaSuccess;
}

cudaError_t cudaRuntimeGetVersion(int *v) {
    if (!v)
        return result(cudaErrorInvalidValue);
    *v = CUDART_VERSION;
    return cudaSuccess;
}
cudaError_t cudaDriverGetVersion(int *v) { return cudaRuntimeGetVersion(v); }

#undef cudaGetDeviceProperties
cudaError_t cudaGetDeviceProperties_v2(struct cudaDeviceProp *p, int d) {
    if (!p)
        return result(cudaErrorInvalidValue);
    if (d)
        return result(cudaErrorInvalidDevice);
    if (!available())
        return result(cudaErrorNoDevice);
    cudaError_t status = base_cudaGetDeviceProperties_v2(p, d);
    if (status)
        return status;
    if (!p->major)
        return result(cudaErrorInitializationError);
    // The launcher checks PCI 10de:2704. tinynv reports the full die's SM count.
    if (p->major == 8 && p->minor == 9 && getenv("EGPU_GPU_DEVID") &&
        !strcmp(getenv("EGPU_GPU_DEVID"), "0x2704")) {
        p->multiProcessorCount = 76;
        p->maxThreadsPerMultiProcessor = 1536;
        p->l2CacheSize = 64 << 20;
        p->memoryBusWidth = 256;
        p->maxBlocksPerMultiProcessor = 24;
        p->unifiedAddressing = 1;
    }
    return cudaSuccess;
}
cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp *p, int d) {
    return cudaGetDeviceProperties_v2(p, d);
}
cudaError_t cudaDeviceGetAttribute(int *v, enum cudaDeviceAttr a, int d) {
    if (!v)
        return result(cudaErrorInvalidValue);
    if (d)
        return result(cudaErrorInvalidDevice);
    if (!available())
        return result(cudaErrorNoDevice);
    if (getenv("EGPU_GPU_DEVID") && !strcmp(getenv("EGPU_GPU_DEVID"), "0x2704")) {
        switch ((int)a) {
        case cudaDevAttrMultiProcessorCount:
            *v = 76;
            return cudaSuccess;
        case cudaDevAttrMaxBlocksPerMultiprocessor:
            *v = 24;
            return cudaSuccess;
        case cudaDevAttrL2CacheSize:
            *v = 64 << 20;
            return cudaSuccess;
        case cudaDevAttrGlobalMemoryBusWidth:
            *v = 256;
            return cudaSuccess;
        case cudaDevAttrClockRate:
            *v = 2505000;
            return cudaSuccess;
        case cudaDevAttrMemoryClockRate:
            *v = 11200000;
            return cudaSuccess;
        case cudaDevAttrStreamPrioritiesSupported:
        case cudaDevAttrConcurrentKernels:
        case cudaDevAttrCanMapHostMemory:
            *v = 0;
            return cudaSuccess;
        }
    }
    return base_cudaDeviceGetAttribute(v, a, d);
}

typedef struct allocation {
    uintptr_t ptr;
    size_t size;
    struct allocation *next;
} allocation;
static allocation *live;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

// One registry for runtime and driver pointers, including interior addresses.
static int locate(const void *p, size_t n, allocation *out) {
    int found = 0;
    pthread_mutex_lock(&lock);
    for (allocation *a = live; a; a = a->next) {
        uintptr_t offset = (uintptr_t)p - a->ptr;
        if (offset < a->size) {
            if (out)
                *out = *a;
            found = n <= a->size - offset ? 1 : -1;
            break;
        }
    }
    pthread_mutex_unlock(&lock);
    return found;
}
cudaError_t cudaMalloc(void **ptr, size_t n) {
    if (!ptr || !n)
        return result(cudaErrorInvalidValue);
    *ptr = NULL;
    if (!available())
        return result(cudaErrorNoDevice);
    allocation *a = malloc(sizeof(*a));
    if (!a)
        return result(cudaErrorMemoryAllocation);
    tinynv_devptr_t device = 0;
    tinynv_status_t st = tinynv_malloc(tinycudart_device(), n, &device);
    if (st) {
        free(a);
        return result(st == TINYNV_ERR_OOM ? cudaErrorMemoryAllocation : cudaErrorUnknown);
    }
    pthread_mutex_lock(&lock);
    *a = (allocation){device, n, live};
    live = a;
    pthread_mutex_unlock(&lock);
    *ptr = (void *)device;
    return cudaSuccess;
}
cudaError_t cudaFree(void *ptr) {
    if (!available())
        return result(cudaErrorNoDevice);
    if (!ptr)
        return cudaSuccess;
    pthread_mutex_lock(&lock);
    allocation **slot = &live;
    while (*slot && (*slot)->ptr != (uintptr_t)ptr)
        slot = &(*slot)->next;
    allocation *a = *slot;
    if (a)
        *slot = a->next;
    pthread_mutex_unlock(&lock);
    if (!a)
        return result(cudaErrorInvalidValue);
    tinynv_status_t s = tinynv_free(tinycudart_device(), a->ptr);
    free(a);
    return result(s ? cudaErrorUnknown : cudaSuccess);
}
cudaError_t cudaMemGetInfo(size_t *f, size_t *t) {
    if (!f || !t)
        return result(cudaErrorInvalidValue);
    if (!available())
        return result(cudaErrorNoDevice);
    uint64_t free_bytes, total;
    if (tinynv_mem_info(tinycudart_device(), &free_bytes, &total))
        return result(cudaErrorUnknown);
    *f = free_bytes;
    *t = total;
    return cudaSuccess;
}
CUresult cuMemGetAddressRange(CUdeviceptr *base, size_t *size, CUdeviceptr p) {
    allocation a;
    if (!locate((void *)p, 1, &a))
        return CUDA_ERROR_INVALID_VALUE;
    if (base)
        *base = a.ptr;
    if (size)
        *size = a.size;
    return CUDA_SUCCESS;
}
cudaError_t cudaPointerGetAttributes(struct cudaPointerAttributes *attr, const void *ptr) {
    if (!attr || !ptr)
        return result(cudaErrorInvalidValue);
    memset(attr, 0, sizeof(*attr));
    if (locate(ptr, 1, NULL)) {
        attr->type = cudaMemoryTypeDevice;
        attr->devicePointer = (void *)ptr;
    } else {
        attr->type = cudaMemoryTypeUnregistered;
        attr->hostPointer = (void *)ptr;
    }
    return cudaSuccess;
}
static cudaError_t copy(void *dst, const void *src, size_t n, enum cudaMemcpyKind kind, cudaStream_t stream,
                        int async) {
    if (!n)
        return cudaSuccess;
    if (!dst || !src)
        return result(cudaErrorInvalidValue);
    int d = locate(dst, n, NULL), s = locate(src, n, NULL);
    if (d < 0 || s < 0)
        return result(cudaErrorInvalidValue);
    enum cudaMemcpyKind inferred = (enum cudaMemcpyKind)(d + 2 * s);
    if (kind == cudaMemcpyDefault)
        kind = inferred;
    if (kind != inferred)
        return result(cudaErrorInvalidMemcpyDirection);
    if (!d && !s) {
        memmove(dst, src, n);
        return cudaSuccess;
    }
    return async ? base_cudaMemcpyAsync(dst, src, n, kind, stream) : base_cudaMemcpy(dst, src, n, kind);
}
cudaError_t cudaMemcpy(void *d, const void *s, size_t n, enum cudaMemcpyKind k) {
    return copy(d, s, n, k, NULL, 0);
}
cudaError_t cudaMemcpyAsync(void *d, const void *s, size_t n, enum cudaMemcpyKind k, cudaStream_t stream) {
    return copy(d, s, n, k, stream, 1);
}
cudaError_t cudaStreamCreate(cudaStream_t *s) {
    return s && available() ? cudaStreamCreateWithFlags(s, 0)
                            : result(s ? cudaErrorNoDevice : cudaErrorInvalidValue);
}
cudaError_t cudaStreamCreateWithPriority(cudaStream_t *s, unsigned flags, int priority) {
    if (priority)
        return result(cudaErrorNotSupported);
    if (!s || !available())
        return result(s ? cudaErrorNoDevice : cudaErrorInvalidValue);
    return cudaStreamCreateWithFlags(s, flags);
}
cudaError_t cudaDeviceGetStreamPriorityRange(int *lo, int *hi) {
    if (lo)
        *lo = 0;
    if (hi)
        *hi = 0;
    return cudaSuccess;
}
cudaError_t cudaEventCreate(cudaEvent_t *e) {
    return e && available() ? cudaEventCreateWithFlags(e, 0)
                            : result(e ? cudaErrorNoDevice : cudaErrorInvalidValue);
}

cudaError_t cudaEventQuery(cudaEvent_t e) {
    int done;
    if (tinynv_event_query((tinynv_event_t)e, &done))
        return result(cudaErrorInvalidResourceHandle);
    return done ? cudaSuccess : cudaErrorNotReady;
}

cudaError_t cudaStreamQuery(cudaStream_t s) {
    cudaEvent_t e = NULL;
    cudaError_t err = cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    if (!err)
        err = cudaEventRecord(e, s);
    if (!err)
        err = cudaEventQuery(e);
    if (e)
        cudaEventDestroy(e);
    return err;
}
cudaError_t cudaLaunchKernel(const void *f, dim3 g, dim3 b, void **args, size_t smem, cudaStream_t s) {
    cudaLaunchConfig_t config = {.gridDim = g, .blockDim = b, .dynamicSmemBytes = smem, .stream = s};
    return cudaLaunchKernelExC(&config, f, args);
}
cudaError_t cudaGetKernel(cudaKernel_t *out, const void *fn) {
    if (!out || !tinycudart_kernel_for(fn))
        return result(cudaErrorInvalidDeviceFunction);
    *out = (cudaKernel_t)fn;
    return cudaSuccess;
}
cudaError_t cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *mode) {
    static _Thread_local enum cudaStreamCaptureMode current = cudaStreamCaptureModeGlobal;
    if (!mode || (unsigned)*mode > cudaStreamCaptureModeRelaxed)
        return result(cudaErrorInvalidValue);
    enum cudaStreamCaptureMode old = current;
    current = *mode;
    *mode = old;
    return cudaSuccess;
}
const char *cudaGetErrorName(cudaError_t e) {
#define NAME(x)                                                                                              \
    case x:                                                                                                  \
        return #x
    switch (e) {
        NAME(cudaSuccess);
        NAME(cudaErrorInvalidValue);
        NAME(cudaErrorMemoryAllocation);
        NAME(cudaErrorInvalidDevice);
        NAME(cudaErrorNoDevice);
        NAME(cudaErrorInvalidDeviceFunction);
        NAME(cudaErrorInvalidResourceHandle);
        NAME(cudaErrorNotSupported);
        NAME(cudaErrorNotReady);
        NAME(cudaErrorInvalidMemcpyDirection);
        NAME(cudaErrorInitializationError);
    default:
        return "cudaErrorUnknown";
    }
#undef NAME
}

// A cubin may have launched via the driver or cuBLAS without passing through
// the runtime copy tracker. A synchronization boundary must retire that work.
extern int tinycudart_capturing_nv(tinynv_stream_t);
extern cudaError_t base_cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    if (!available())
        return result(cudaErrorNoDevice);
    tinynv_stream_t s = stream_of(stream);
    if (tinycudart_capturing_nv(s))
        return base_cudaStreamSynchronize(stream);
    return result(tinynv_stream_sync(s) ? cudaErrorUnknown : cudaSuccess);
}

extern __typeof__(cudaStreamCreateWithFlags) base_cudaStreamCreateWithFlags;
extern __typeof__(cudaMemset) base_cudaMemset;
extern __typeof__(cudaMemsetAsync) base_cudaMemsetAsync;

cudaError_t cudaDeviceSynchronize(void) { return cudaStreamSynchronize(NULL); }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *s, unsigned flags) {
    if (!s || flags > cudaStreamNonBlocking)
        return result(cudaErrorInvalidValue);
    return available() ? base_cudaStreamCreateWithFlags(s, flags) : result(cudaErrorNoDevice);
}

static pthread_once_t fill_once = PTHREAD_ONCE_INIT;
static CUfunction fill_kernel;

static void load_fill_kernel(void) {
    CUmodule module;
    if (cuModuleLoadData(&module, memory_fill_image) != CUDA_SUCCESS)
        return;
    if (cuModuleGetFunction(&fill_kernel, module, "fill_bytes") != CUDA_SUCCESS)
        cuModuleUnload(module);
}

static cudaError_t fill_async(void *ptr, int value, size_t bytes, cudaStream_t stream) {
    if ((unsigned char)value && bytes >= (64 << 10) && !tinycudart_capturing_nv(stream_of(stream))) {
        pthread_once(&fill_once, load_fill_kernel);
        if (fill_kernel) {
            unsigned pattern = (unsigned char)value;
            size_t blocks = bytes / (16 * 256) + 1;
            unsigned grid = blocks > 608 ? 608 : (unsigned)blocks;
            void *params[] = {&ptr, &pattern, &bytes};
            const CUresult status =
                cuLaunchKernel(fill_kernel, grid, 1, 1, 256, 1, 1, 0, stream, params, NULL);
            return status ? result(cudaErrorLaunchFailure) : cudaSuccess;
        }
    }
    return base_cudaMemsetAsync(ptr, value, bytes, stream);
}

cudaError_t cudaMemset(void *p, int v, size_t n) {
    if (!n)
        return cudaSuccess;
    if (locate(p, n, NULL) != 1)
        return result(cudaErrorInvalidValue);
    if (!(unsigned char)v || n < (64 << 10))
        return base_cudaMemset(p, v, n);
    cudaError_t status = fill_async(p, v, n, NULL);
    return status ? status : cudaStreamSynchronize(NULL);
}
cudaError_t cudaMemsetAsync(void *p, int v, size_t n, cudaStream_t s) {
    if (!n)
        return cudaSuccess;
    if (locate(p, n, NULL) != 1)
        return result(cudaErrorInvalidValue);
    return fill_async(p, v, n, s);
}

cudaError_t cudaMemset2DAsync(void *ptr, size_t pitch, int value, size_t width, size_t height,
                              cudaStream_t stream) {
    if (width > pitch)
        return result(cudaErrorInvalidValue);
    if (!width || !height)
        return cudaSuccess;
    if (height - 1 > (SIZE_MAX - width) / pitch || locate(ptr, (height - 1) * pitch + width, NULL) != 1)
        return result(cudaErrorInvalidValue);
    if (pitch == width)
        return cudaMemsetAsync(ptr, value, width * height, stream);
    for (size_t row = 0; row < height; ++row) {
        const cudaError_t status = base_cudaMemsetAsync((char *)ptr + row * pitch, value, width, stream);
        if (status)
            return status;
    }
    return cudaSuccess;
}
