#include "native.h"
#include "event_timestamp.h"
#include <pthread.h>

extern __typeof__(cudaEventCreateWithFlags) base_cudaEventCreateWithFlags;
extern __typeof__(cudaEventRecord) base_cudaEventRecord;

typedef struct timed_event {
    cudaEvent_t handle;
    tinynv_devptr_t stamp;
    int recorded;
    struct timed_event *next;
} timed_event;

static pthread_mutex_t events_lock = PTHREAD_MUTEX_INITIALIZER;
static timed_event *timed_events;
static pthread_once_t timestamp_once = PTHREAD_ONCE_INIT;
static CUfunction timestamp_kernel;

static void load_timestamp_kernel(void) {
    CUmodule module;
    if (cuModuleLoadData(&module, event_timestamp_image) != CUDA_SUCCESS)
        return;
    if (cuModuleGetFunction(&timestamp_kernel, module, "event_timestamp") != CUDA_SUCCESS)
        cuModuleUnload(module);
}

// A timed event remains a tinynv event so existing stream waits and queries can
// use it directly. Only timed events own timestamp storage.
static timed_event **find_timed_event(cudaEvent_t handle) {
    timed_event **entry = &timed_events;
    while (*entry && (*entry)->handle != handle)
        entry = &(*entry)->next;
    return entry;
}

cudaError_t cudaEventCreateWithFlags(cudaEvent_t *event, unsigned flags) {
    if (!event || (flags & ~(cudaEventBlockingSync | cudaEventDisableTiming)))
        return cudaErrorInvalidValue;
    if (!available())
        return cudaErrorNoDevice;
    if (flags & cudaEventDisableTiming)
        return base_cudaEventCreateWithFlags(event, flags);

    timed_event *entry = calloc(1, sizeof(*entry));
    if (!entry)
        return cudaErrorMemoryAllocation;
    cudaError_t status = base_cudaEventCreateWithFlags(&entry->handle, flags);
    if (status == cudaSuccess &&
        tinynv_malloc(tinycudart_device(), sizeof(uint64_t), &entry->stamp) != TINYNV_OK)
        status = cudaErrorMemoryAllocation;
    if (status != cudaSuccess) {
        if (entry->handle)
            tinynv_event_destroy((tinynv_event_t)entry->handle);
        free(entry);
        return status;
    }
    pthread_mutex_lock(&events_lock);
    entry->next = timed_events;
    timed_events = entry;
    *event = entry->handle;
    pthread_mutex_unlock(&events_lock);
    return cudaSuccess;
}

cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    if (!event)
        return cudaErrorInvalidResourceHandle;
    pthread_mutex_lock(&events_lock);
    timed_event *entry = *find_timed_event(event);
    if (!entry) {
        pthread_mutex_unlock(&events_lock);
        return base_cudaEventRecord(event, stream);
    }
    pthread_once(&timestamp_once, load_timestamp_kernel);
    cudaError_t status = cudaErrorNotSupported;
    if (timestamp_kernel) {
        void *params[] = {&entry->stamp};
        CUresult launch = cuLaunchKernel(timestamp_kernel, 1, 1, 1, 1, 1, 1, 0, stream, params, NULL);
        if (launch == CUDA_SUCCESS)
            status = base_cudaEventRecord(event, stream);
        else if (launch != CUDA_ERROR_NOT_SUPPORTED)
            status = cudaErrorLaunchFailure;
    }
    entry->recorded = status == cudaSuccess;
    pthread_mutex_unlock(&events_lock);
    return status;
}

cudaError_t cudaEventDestroy(cudaEvent_t event) {
    if (!event)
        return cudaErrorInvalidResourceHandle;
    pthread_mutex_lock(&events_lock);
    timed_event **slot = find_timed_event(event);
    timed_event *entry = *slot;
    if (entry && tinynv_free(tinycudart_device(), entry->stamp) != TINYNV_OK) {
        pthread_mutex_unlock(&events_lock);
        return cudaErrorUnknown;
    }
    if (entry) {
        *slot = entry->next;
        free(entry);
    }
    pthread_mutex_unlock(&events_lock);
    return tinynv_event_destroy((tinynv_event_t)event) == TINYNV_OK ? cudaSuccess
                                                                    : cudaErrorInvalidResourceHandle;
}

cudaError_t cudaEventElapsedTime(float *milliseconds, cudaEvent_t start, cudaEvent_t end) {
    if (!milliseconds)
        return cudaErrorInvalidValue;
    pthread_mutex_lock(&events_lock);
    const timed_event *first = *find_timed_event(start);
    const timed_event *last = *find_timed_event(end);
    cudaError_t status = cudaErrorInvalidResourceHandle;
    if (first && last && first->recorded && last->recorded) {
        status = cudaEventQuery(start);
        if (!status)
            status = cudaEventQuery(end);
        if (!status) {
            uint64_t a, b;
            tinynv_stream_t stream = tinycudart_default_stream();
            const tinynv_status_t first_copy = tinynv_memcpy_dtoh(stream, &a, first->stamp, sizeof(a));
            const tinynv_status_t last_copy = tinynv_memcpy_dtoh(stream, &b, last->stamp, sizeof(b));
            const tinynv_status_t sync = tinynv_stream_sync(stream);
            if (first_copy != TINYNV_OK || last_copy != TINYNV_OK || sync != TINYNV_OK) {
                status = cudaErrorUnknown;
            } else {
                *milliseconds = (float)((b >= a ? (double)(b - a) : -(double)(a - b)) / 1e6);
            }
        }
    }
    pthread_mutex_unlock(&events_lock);
    return status;
}
