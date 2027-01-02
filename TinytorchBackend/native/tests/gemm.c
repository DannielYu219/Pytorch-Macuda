#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include <assert.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include <tinynv.h>

#define OK(expr)                                                                                             \
    do {                                                                                                     \
        int err = (expr);                                                                                    \
        if (err) {                                                                                           \
            fprintf(stderr, "%s failed (%d) %s\n", #expr, err, tinynv_last_error());                         \
            exit(1);                                                                                         \
        }                                                                                                    \
    } while (0)
static int one = 1, zero = 0;
static cublasHandle_t handle;
static cudaStream_t stream;
static void matmul(int m, int n, int k, void *a, void *b, void *c) {
    OK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one, b, CUDA_R_8I, k, a, CUDA_R_8I, k, &zero,
                    c, CUDA_R_32I, n, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
}
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static void check(void *a, void *b, void *c) {
    enum { M = 137, N = 264, K = 192 };
    int8_t left[M * K], right[N * K];
    int32_t actual[M * N];
    for (int i = 0; i < M * K; i++)
        left[i] = (i * 17 + i / 31) % 101 - 50;
    for (int i = 0; i < N * K; i++)
        right[i] = (i * 13 + i / 47) % 117 - 58;
    OK(cuMemcpyHtoDAsync((uintptr_t)a, left, sizeof left, stream));
    OK(cudaMemcpyAsync(b, right, sizeof right, cudaMemcpyDefault, stream));
    matmul(M, N, K, a, b, c);
    OK(cuMemcpyDtoHAsync(actual, (uintptr_t)c, sizeof actual, stream));
    OK(cudaStreamSynchronize(stream));
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            int ref = 0;
            for (int t = 0; t < K; t++)
                ref += left[i * K + t] * right[j * K + t];
            if (actual[i * N + j] != ref) {
                fprintf(stderr, "[%d,%d] actual=%d expected=%d\n", i, j, actual[i * N + j], ref);
                exit(1);
            }
        }
    printf("PASS: INT8 -> INT32 %d x %d x %d, all %d outputs exact\n", M, N, K, M * N);
}
int main(int argc, char **argv) {
    int rounds = argc == 2 ? atoi(argv[1]) : 5;
    if (rounds < 1 || rounds > 1000)
        return 2;
    setbuf(stdout, NULL);
    OK(cuInit(0));
    CUdevice dev;
    CUcontext ctx;
    OK(cuDeviceGet(&dev, 0));
    OK(cuDevicePrimaryCtxRetain(&ctx, dev));
    OK(cuCtxSetCurrent(ctx));
    OK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    OK(cublasCreate(&handle));
    OK(cublasSetStream(handle, stream));
    cudaStream_t bound;
    OK(cublasGetStream(handle, &bound));
    assert(bound == stream);
    enum { N = 8192, S = N * N };
    CUdeviceptr ptr;
    void *a, *b, *c;
    OK(cuMemAlloc(&ptr, S));
    a = (void *)ptr;
    OK(cudaMalloc(&b, S));
    OK(cudaMalloc(&c, S * 4));
    check(a, b, c);
    int8_t *data = malloc(S);
    for (int i = 0; i < S; i++)
        data[i] = (i * 73 + i / 23) % 127 - 63;
    OK(cudaMemcpy(a, data, S, cudaMemcpyHostToDevice));
    OK(cudaMemcpy(b, data, S, cudaMemcpyHostToDevice));
    int expected = 0;
    for (int i = 0; i < N; i++)
        expected += data[i] * data[i];
    free(data);
    tinynv_device_t gpu;
    OK(tinynv_device_get(&gpu, 0));
    for (int j = 0; j < 3; j++)
        matmul(N, N, N, a, b, c);
    OK(cuStreamSynchronize(stream));
    double total = 0;
    int runs = 0;
    for (int round = 0; round <= rounds; round++) {
        int count = round ? 64 : 7;
        double t = now();
        for (int j = 0; j < count; j++)
            matmul(N, N, N, a, b, c);
        OK(cuStreamSynchronize(stream));
        double dt = now() - t;
        if (round) {
            total += dt;
            runs += count;
        }
        tinynv_sensors_t sensors = {0};
        tinynv_sensors(gpu, &sensors);
        printf("round=%d n=%d ms=%.4f TOPS=%.2f sm_MHz=%u temp_C=%.1f watts=%.1f\n", round, count,
               dt * 1000 / count, 2e-12 * N * N * N * count / dt, sensors.sm_mhz, sensors.gpu_temp_c,
               sensors.gpu_power_mw / 1000.);
    }
    int first;
    OK(cuMemcpyDtoH(&first, (uintptr_t)c, sizeof first));
    assert(first == expected);
    double tops = 2e-12 * N * N * N * runs / total;
    printf("sustained %d launches %.2f TOPS, %.2f%% of 389.9 TOPS, target 350.91 %s\n", runs, tops,
           100 * tops / 389.9, tops >= 350.91 ? "PASS" : "BELOW");
    OK(cudaFree(c));
    OK(cudaFree(b));
    OK(cuMemFree(ptr));
    OK(cublasDestroy(handle));
    OK(cuStreamDestroy(stream));
    OK(cuDevicePrimaryCtxRelease(dev));
}
