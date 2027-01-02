#include "native.h"
#include <cublas_v2.h>
#include <pthread.h>
#include "gemm.h"
#include "bf16.h"

extern __typeof__(cublasGemmEx) base_cublasGemmEx;
extern __typeof__(cublasSetStream_v2) base_cublasSetStream_v2;
static pthread_once_t once = PTHREAD_ONCE_INIT;
static CUmodule module;
static CUfunction gemm;

static void initialize(void) {
    CUfunction f;
    if (cuModuleLoadData(&module, image))
        return;
    if (cuModuleGetFunction(&f, module, symbol) ||
        cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared_bytes)) {
        cuModuleUnload(module);
        return;
    }
    gemm = f;
}

static pthread_once_t bf_once = PTHREAD_ONCE_INIT;
static CUfunction bf_gemm;
static void initialize_bf(void) {
    CUmodule mod;
    CUfunction f;
    if (cuModuleLoadData(&mod, bf_image))
        return;
    if (cuModuleGetFunction(&f, mod, bf_symbol) ||
        cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bf_shared)) {
        cuModuleUnload(mod);
        return;
    }
    bf_gemm = f;
}

cublasStatus_t cublasSetStream_v2(cublasHandle_t h, cudaStream_t s) {
    if (!h)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    return base_cublasSetStream_v2(h, (cudaStream_t)stream_of(s));
}
cublasStatus_t cublasGetStream_v2(cublasHandle_t h, cudaStream_t *s) {
    if (!h)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!s)
        return CUBLAS_STATUS_INVALID_VALUE;
    // The shipped tinyblas_handle stores its tinynv_stream_t in the first field.
    tinynv_stream_t raw;
    memcpy(&raw, h, sizeof raw);
    *s = raw == tinycudart_default_stream() ? NULL : (cudaStream_t)raw;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGemmEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                            const void *alpha, const void *a, cudaDataType_t at, int lda, const void *b,
                            cudaDataType_t bt, int ldb, const void *beta, void *c, cudaDataType_t ct, int ldc,
                            cublasComputeType_t compute, cublasGemmAlgo_t algo) {
    if (!h)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    if (m < 0 || n < 0 || k < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (!m || !n)
        return CUBLAS_STATUS_SUCCESS;
    if (!alpha || !beta || !c || (k && (!a || !b)))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (at == CUDA_R_16BF && bt == CUDA_R_16BF && ct == CUDA_R_16BF && compute == CUBLAS_COMPUTE_32F &&
        ta == CUBLAS_OP_T && tb == CUBLAS_OP_N && lda == k && ldb == k && ldc == m && k > 0 && k % 16 == 0 &&
        (int64_t)m * k <= INT32_MAX && (int64_t)n * k <= INT32_MAX && (int64_t)m * n <= INT32_MAX &&
        !(((uintptr_t)a | (uintptr_t)b | (uintptr_t)c) % 16) && *(const float *)alpha == 1.f &&
        *(const float *)beta == 0.f) {
        cudaStream_t s;
        cublasGetStream_v2(h, &s);
        extern int tinycudart_capturing_nv(tinynv_stream_t);
        if (!tinycudart_capturing_nv(stream_of(s))) {
            pthread_once(&bf_once, initialize_bf);
            if (!bf_gemm)
                return CUBLAS_STATUS_NOT_INITIALIZED;
            // Two trailing scratch pointers are part of Triton 3.7's launch ABI.
            void *scratch = NULL;
            void *args[] = {&b, &a, &c, &n, &m, &k, &scratch, &scratch};
            unsigned grid = (1 + (n - 1) / bf_m) * (1 + (m - 1) / bf_n);
            CUresult r = cuLaunchKernel(bf_gemm, grid, 1, 1, bf_threads, 1, 1, bf_shared, s, args, NULL);
            return r ? CUBLAS_STATUS_EXECUTION_FAILED : CUBLAS_STATUS_SUCCESS;
        }
    }
    if (at != CUDA_R_8I || bt != CUDA_R_8I)
        return base_cublasGemmEx(h, ta, tb, m, n, k, alpha, a, at, lda, b, bt, ldb, beta, c, ct, ldc, compute,
                                 algo);
    if (ct != CUDA_R_32I || compute != CUBLAS_COMPUTE_32I || ta != CUBLAS_OP_T || tb != CUBLAS_OP_N ||
        lda != k || ldb != k || ldc != m || !k || k % 16 || m % 8 || ((uintptr_t)a | (uintptr_t)b) % 16 ||
        (uintptr_t)c % 16 || *(const int *)alpha != 1 || *(const int *)beta != 0)
        return CUBLAS_STATUS_NOT_SUPPORTED;

    // Column-major C = A^T B is row-major C^T = B^T A. Reverse operands and M,N.
    pthread_once(&once, initialize);
    if (!gemm)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    cudaStream_t s;
    cublasGetStream_v2(h, &s);
    void *args[] = {&b, &a, &c, &n, &m, &k};
    unsigned rows = 1 + (n - 1) / tile_m, cols = 1 + (m - 1) / tile_n;
    unsigned group = cols >= 6 ? 8 : cols >= 3 ? 4 : cols >= 2 ? 2 : 1;
    CUresult r = cuLaunchKernel(gemm, rows * group, (cols + group - 1) / group, 1, threads, 1, 1,
                                shared_bytes, s, args, NULL);
    if (r == CUDA_ERROR_NOT_SUPPORTED)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    return r ? CUBLAS_STATUS_EXECUTION_FAILED : CUBLAS_STATUS_SUCCESS;
}

extern __typeof__(cublasCreate_v2) base_cublasCreate_v2;
cublasStatus_t cublasCreate_v2(cublasHandle_t *h) {
    if (!h)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (!available())
        return CUBLAS_STATUS_NOT_INITIALIZED;
    return base_cublasCreate_v2(h);
}
