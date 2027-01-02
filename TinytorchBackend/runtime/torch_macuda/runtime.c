#include <cuda.h>
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <string.h>

static _Thread_local cudaError_t last_error;

static cudaError_t result(cudaError_t error) {
  if (error != cudaSuccess) last_error = error;
  return error;
}

static cudaError_t driver_result(CUresult error) {
  switch (error) {
    case CUDA_SUCCESS: return cudaSuccess;
    case CUDA_ERROR_INVALID_VALUE: return result(cudaErrorInvalidValue);
    case CUDA_ERROR_OUT_OF_MEMORY: return result(cudaErrorMemoryAllocation);
    case CUDA_ERROR_NOT_INITIALIZED: return result(cudaErrorInitializationError);
    case CUDA_ERROR_NO_DEVICE: return result(cudaErrorNoDevice);
    case CUDA_ERROR_INVALID_DEVICE: return result(cudaErrorInvalidDevice);
    case CUDA_ERROR_INVALID_HANDLE: return result(cudaErrorInvalidResourceHandle);
    case CUDA_ERROR_NOT_READY: return result(cudaErrorNotReady);
    case CUDA_ERROR_NOT_SUPPORTED: return result(cudaErrorNotSupported);
    case CUDA_ERROR_LAUNCH_FAILED: return result(cudaErrorLaunchFailure);
    default: return result(cudaErrorUnknown);
  }
}

cudaError_t cudaGetLastError(void) {
  cudaError_t error = last_error;
  last_error = cudaSuccess;
  return error;
}

cudaError_t cudaPeekAtLastError(void) {
  return last_error;
}

// NVCC host stubs can ignore the return value and check cudaGetLastError instead.
// Report unsupported registered launches through both paths. Raw cubins use cuLaunchKernel.
cudaError_t cudaLaunchKernel(const void *function, dim3 grid, dim3 block, void **arguments,
                             size_t shared_memory, cudaStream_t stream) {
  (void)function;
  (void)grid;
  (void)block;
  (void)arguments;
  (void)shared_memory;
  (void)stream;
  return result(cudaErrorNotSupported);
}

cudaError_t __cudaLaunchKernel(cudaKernel_t function, dim3 grid, dim3 block, void **arguments,
                               size_t shared_memory, cudaStream_t stream) {
  return cudaLaunchKernel(function, grid, block, arguments, shared_memory, stream);
}

cudaError_t cudaLaunchKernel_ptsz(const void *function, dim3 grid, dim3 block, void **arguments,
                                  size_t shared_memory, cudaStream_t stream) {
  return cudaLaunchKernel(function, grid, block, arguments, shared_memory, stream);
}

cudaError_t __cudaLaunchKernel_ptsz(cudaKernel_t function, dim3 grid, dim3 block, void **arguments,
                                    size_t shared_memory, cudaStream_t stream) {
  return cudaLaunchKernel(function, grid, block, arguments, shared_memory, stream);
}

cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t *config, const void *function, void **arguments) {
  (void)config;
  (void)function;
  (void)arguments;
  return result(cudaErrorNotSupported);
}

cudaError_t cudaLaunchKernelExC_ptsz(const cudaLaunchConfig_t *config, const void *function, void **arguments) {
  return cudaLaunchKernelExC(config, function, arguments);
}

cudaError_t cudaDriverGetVersion(int *version) {
  return driver_result(cuDriverGetVersion(version));
}

cudaError_t cudaGetDriverEntryPointByVersion(const char *name, void **entry,
                                           unsigned int version, unsigned long long flags,
                                           enum cudaDriverEntryPointQueryResult *status) {
  if (!name || !entry) return result(cudaErrorInvalidValue);
  CUdriverProcAddressQueryResult query = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  CUresult ret = cuGetProcAddress(name, entry, (int)version, flags, &query);
  if (status) *status = (enum cudaDriverEntryPointQueryResult)query;
  if (ret == CUDA_ERROR_NOT_SUPPORTED && query == CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND) {
    return cudaSuccess;
  }
  return driver_result(ret);
}

cudaError_t cudaGetDeviceCount(int *count) {
  if (!count) return result(cudaErrorInvalidValue);
  *count = 0;
  CUresult status = cuInit(0);
  if (status != CUDA_SUCCESS) return driver_result(status);
  int major = 0;
  status = cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, 0);
  if (status != CUDA_SUCCESS) return driver_result(status);
  if (major == 0) return cudaSuccess;  // The macuda null device has no compute capability.
  return driver_result(cuDeviceGetCount(count));
}

static cudaError_t check_device(int device) {
  if (device != 0) return result(cudaErrorInvalidDevice);
  int count;
  cudaError_t status = cudaGetDeviceCount(&count);
  if (status != cudaSuccess) return status;
  return count == 1 ? cudaSuccess : result(cudaErrorNoDevice);
}

cudaError_t cudaSetDevice(int device) {
  cudaError_t status = check_device(device);
  if (status != cudaSuccess) return status;
  CUcontext context;
  CUresult ret = cuDevicePrimaryCtxRetain(&context, device);
  if (ret != CUDA_SUCCESS) return driver_result(ret);
  return driver_result(cuCtxSetCurrent(context));
}

cudaError_t cudaGetDevice(int *device) {
  if (!device) return result(cudaErrorInvalidValue);
  cudaError_t status = check_device(0);
  if (status == cudaSuccess) *device = 0;
  return status;
}

cudaError_t cudaDeviceGetAttribute(int *value, enum cudaDeviceAttr attribute, int device) {
  cudaError_t status = check_device(device);
  if (status != cudaSuccess) return status;
  return driver_result(cuDeviceGetAttribute(value, (CUdevice_attribute)attribute, device));
}

cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp *props, int device) {
  if (!props) return result(cudaErrorInvalidValue);
  cudaError_t status = check_device(device);
  if (status != cudaSuccess) return status;
  memset(props, 0, sizeof(*props));
  CUresult ret = cuDeviceGetName(props->name, sizeof(props->name), device);
  if (ret != CUDA_SUCCESS) return driver_result(ret);
  ret = cuDeviceTotalMem(&props->totalGlobalMem, device);
  if (ret != CUDA_SUCCESS) return driver_result(ret);
  int shared_mem;
  int constant_mem;
  int shared_optin;
  int shared_per_sm;
  struct {
    CUdevice_attribute attribute;
    int *value;
  } attributes[] = {
    { CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, &props->major },
    { CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, &props->minor },
    { CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, &props->multiProcessorCount },
    { CU_DEVICE_ATTRIBUTE_WARP_SIZE, &props->warpSize },
    { CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, &props->maxThreadsPerBlock },
    { CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, &props->maxThreadsDim[0] },
    { CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y, &props->maxThreadsDim[1] },
    { CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z, &props->maxThreadsDim[2] },
    { CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, &props->maxGridSize[0] },
    { CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, &props->maxGridSize[1] },
    { CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z, &props->maxGridSize[2] },
    { CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, &shared_mem },
    { CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, &shared_optin },
    { CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, &shared_per_sm },
    { CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY, &constant_mem },
  };
  for (size_t i = 0; i < sizeof(attributes) / sizeof(attributes[0]); ++i) {
    ret = cuDeviceGetAttribute(attributes[i].value, attributes[i].attribute, device);
    if (ret != CUDA_SUCCESS) return driver_result(ret);
  }
  props->sharedMemPerBlock = (size_t)shared_mem;
  props->sharedMemPerBlockOptin = (size_t)shared_optin;
  props->sharedMemPerMultiprocessor = (size_t)shared_per_sm;
  props->totalConstMem = (size_t)constant_mem;
  if (props->major == 8 && props->minor == 9) props->maxThreadsPerMultiProcessor = 1536;
  return cudaSuccess;
}

cudaError_t cudaMalloc(void **pointer, size_t bytes) {
  if (!pointer) return result(cudaErrorInvalidValue);
  *pointer = NULL;
  if (!bytes) return cudaSuccess;
  cudaError_t status = check_device(0);
  if (status != cudaSuccess) return status;
  CUdeviceptr address = 0;
  CUresult ret = cuMemAlloc(&address, bytes);
  if (ret == CUDA_SUCCESS) *pointer = (void *)(uintptr_t)address;
  return driver_result(ret);
}

cudaError_t cudaFree(void *pointer) {
  return pointer ? driver_result(cuMemFree((CUdeviceptr)(uintptr_t)pointer)) : check_device(0);
}

cudaError_t cudaMemGetInfo(size_t *free_bytes, size_t *total_bytes) {
  return driver_result(cuMemGetInfo(free_bytes, total_bytes));
}

cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t bytes,
                            enum cudaMemcpyKind kind, cudaStream_t stream) {
  if (!bytes) return cudaSuccess;
  if (!dst || !src) return result(cudaErrorInvalidValue);
  CUdeviceptr to = (CUdeviceptr)(uintptr_t)dst;
  CUdeviceptr from = (CUdeviceptr)(uintptr_t)src;
  if (kind == cudaMemcpyDefault) {
    CUdeviceptr base;
    size_t size;
    int dest_device = cuMemGetAddressRange(&base, &size, to) == CUDA_SUCCESS;
    int src_device = cuMemGetAddressRange(&base, &size, from) == CUDA_SUCCESS;
    if (dest_device) kind = src_device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    else kind = src_device ? cudaMemcpyDeviceToHost : cudaMemcpyHostToHost;
  }
  switch (kind) {
    case cudaMemcpyHostToHost: memmove(dst, src, bytes); return cudaSuccess;
    case cudaMemcpyHostToDevice: return driver_result(cuMemcpyHtoDAsync(to, src, bytes, stream));
    case cudaMemcpyDeviceToHost: return driver_result(cuMemcpyDtoHAsync(dst, from, bytes, stream));
    case cudaMemcpyDeviceToDevice: return driver_result(cuMemcpyDtoDAsync(to, from, bytes, stream));
    default: return result(cudaErrorInvalidMemcpyDirection);
  }
}

cudaError_t cudaMemcpy(void *dst, const void *src, size_t bytes, enum cudaMemcpyKind kind) {
  cudaError_t status = cudaMemcpyAsync(dst, src, bytes, kind, NULL);
  if (status != cudaSuccess || !bytes || kind == cudaMemcpyHostToHost) return status;
  return driver_result(cuStreamSynchronize(NULL));
}

cudaError_t cudaMemsetAsync(void *pointer, int value, size_t bytes, cudaStream_t stream) {
  return driver_result(cuMemsetD8Async((CUdeviceptr)(uintptr_t)pointer, (unsigned char)value, bytes, stream));
}

cudaError_t cudaMemset(void *pointer, int value, size_t bytes) {
  return driver_result(cuMemsetD8((CUdeviceptr)(uintptr_t)pointer, (unsigned char)value, bytes));
}

cudaError_t cudaDeviceSynchronize(void) {
  return driver_result(cuCtxSynchronize());
}

cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  return driver_result(cuStreamSynchronize(stream));
}

cudaError_t cudaStreamQuery(cudaStream_t stream) {
  return driver_result(cuStreamQuery(stream));
}

cudaError_t cudaStreamCreateWithPriority(cudaStream_t *stream, unsigned int flags, int priority) {
  return driver_result(cuStreamCreateWithPriority(stream, flags, priority));
}

cudaError_t cudaStreamCreateWithFlags(cudaStream_t *stream, unsigned int flags) {
  return driver_result(cuStreamCreate(stream, flags));
}

cudaError_t cudaStreamDestroy(cudaStream_t stream) {
  return driver_result(cuStreamDestroy(stream));
}

cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags) {
  return driver_result(cuStreamWaitEvent(stream, event, flags));
}

cudaError_t cudaEventCreateWithFlags(cudaEvent_t *event, unsigned int flags) {
  if (flags & ~(cudaEventBlockingSync | cudaEventDisableTiming)) return result(cudaErrorNotSupported);
  return driver_result(cuEventCreate(event, flags));
}

cudaError_t cudaEventDestroy(cudaEvent_t event) {
  return driver_result(cuEventDestroy(event));
}

cudaError_t cudaEventElapsedTime(float *milliseconds, cudaEvent_t start, cudaEvent_t end) {
  return driver_result(cuEventElapsedTime(milliseconds, start, end));
}

cudaError_t cudaEventQuery(cudaEvent_t event) {
  return driver_result(cuEventQuery(event));
}

cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  return driver_result(cuEventRecord(event, stream));
}

cudaError_t cudaEventSynchronize(cudaEvent_t event) {
  return driver_result(cuEventSynchronize(event));
}

cudaError_t cudaStreamIsCapturing(cudaStream_t stream, enum cudaStreamCaptureStatus *status) {
  (void)stream;
  if (!status) return result(cudaErrorInvalidValue);
  *status = cudaStreamCaptureStatusNone;
  return cudaSuccess;
}

cudaError_t cudaStreamGetCaptureInfo(cudaStream_t stream, enum cudaStreamCaptureStatus *status,
                                     unsigned long long *id, cudaGraph_t *graph,
                                     const cudaGraphNode_t **dependencies,
                                     const cudaGraphEdgeData **edges, size_t *count) {
  cudaError_t ret = cudaStreamIsCapturing(stream, status);
  if (ret != cudaSuccess) return ret;
  if (id) *id = 0;
  if (graph) *graph = NULL;
  if (dependencies) *dependencies = NULL;
  if (edges) *edges = NULL;
  if (count) *count = 0;
  return cudaSuccess;
}

cudaError_t cudaDeviceGetStreamPriorityRange(int *least, int *greatest) {
  if (!least || !greatest) return result(cudaErrorInvalidValue);
  *least = *greatest = 0;
  return check_device(0);
}
