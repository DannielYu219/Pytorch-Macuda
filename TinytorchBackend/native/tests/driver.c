#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include <assert.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#define OK(x)                                                                                                \
    do {                                                                                                     \
        int code = (x);                                                                                      \
        if (code) {                                                                                          \
            fprintf(stderr, "%s failed %d\n", #x, code);                                                     \
            return 1;                                                                                        \
        }                                                                                                    \
    } while (0)
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
int main(void) {
    OK(cuInit(0));
    CUcontext ctx;
    OK(cuCtxCreate(&ctx, NULL, 0, 0));
    void *address;
    CUdriverProcAddressQueryResult status;
    OK(cuGetProcAddress("cuMemAlloc", &address, CUDA_VERSION, 0, &status));
    assert(address == (void *)&cuMemAlloc && status == CU_GET_PROC_ADDRESS_SUCCESS);
    OK(cuGetProcAddress("cuNotPresent", &address, CUDA_VERSION, 0, &status));
    assert(!address && status == CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND);
    enum { n = 8192 };
    size_t bytes = 2UL * n * n;
    uint16_t *data = malloc(bytes);
    for (int i = 0; i < n * n; i++)
        data[i] = (i % 2 ? 0xbf80 : 0x3f80);
    void *a, *b, *c;
    OK(cudaMalloc(&a, bytes));
    OK(cudaMalloc(&b, bytes));
    OK(cudaMalloc(&c, bytes));
    OK(cudaMemcpy(a, data, bytes, cudaMemcpyDefault));
    OK(cudaMemcpy(b, data, bytes, cudaMemcpyDefault));
    free(data);
    cublasHandle_t h;
    OK(cublasCreate(&h));
    float alpha = 1, beta = 0;
    double start = 0;
    for (int i = -3; i < 80; i++) {
        if (i == 0) {
            OK(cuCtxSynchronize());
            start = now();
        }
        OK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &alpha, a, CUDA_R_16BF, n, b, CUDA_R_16BF, n,
                        &beta, c, CUDA_R_16BF, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
    OK(cuCtxSynchronize());
    double elapsed = now() - start;
    uint16_t first;
    OK(cudaMemcpy(&first, c, sizeof(first), cudaMemcpyDefault));
    assert(first == 0x4600); // BF16 8192
    printf("PASS context, symbol lookup and BF16 cuBLAS, 80 calls %.2f TFLOPS\n",
           2e-12 * n * n * n * 80 / elapsed);
    OK(cublasDestroy(h));
    OK(cudaFree(a));
    OK(cudaFree(b));
    OK(cudaFree(c));
    OK(cuCtxDestroy(ctx));
}
