#pragma once
#include <cuda_runtime.h>
// Clang's Darwin CUDA host target still emits the classic launch ABI.
extern "C" {
cudaError_t cudaConfigureCall(dim3, dim3, size_t = 0, cudaStream_t = 0);
cudaError_t cudaSetupArgument(const void *, size_t, size_t);
cudaError_t cudaLaunch(const void *);
}
