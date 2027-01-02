#include <cuda_runtime_api.h>
#include <stdio.h>
#include <assert.h>
#include <string.h>
#define OK(x)                                                                                                \
    do {                                                                                                     \
        cudaError_t e = (x);                                                                                 \
        if (e) {                                                                                             \
            fprintf(stderr, "%s: %s\n", #x, cudaGetErrorName(e));                                            \
            return 1;                                                                                        \
        }                                                                                                    \
    } while (0)

int main(int argc, char **argv) {
    int count;
    OK(cudaGetDeviceCount(&count));
    if (argc == 2 && !strcmp(argv[1], "--offline")) {
        assert(count == 0);
        void *d = NULL;
        assert(cudaMalloc(&d, 64) == cudaErrorNoDevice);
        puts("offline: no simulated GPU");
        return 0;
    }
    assert(count == 1);
    struct cudaDeviceProp prop;
    OK(cudaGetDeviceProperties(&prop, 0));
    printf("%s SMs=%d\n", prop.name, prop.multiProcessorCount);
    assert(prop.major == 8 && prop.minor == 9 && prop.multiProcessorCount == 76);
    size_t before, after, total;
    OK(cudaMemGetInfo(&before, &total));
    void *d;
    OK(cudaMalloc(&d, 1 << 20));
    OK(cudaMemGetInfo(&after, &total));
    assert(before > after);
    unsigned char a[4096], b[4096];
    for (int i = 0; i < 4096; i++)
        a[i] = (i * 7) ^ 13;
    cudaStream_t s;
    cudaEvent_t e1;
    OK(cudaStreamCreate(&s));
    unsigned flags;
    OK(cudaGetDeviceFlags(&flags));
    assert(flags == cudaDeviceScheduleAuto);
    OK(cudaSetDeviceFlags(cudaDeviceScheduleYield));
    OK(cudaGetDeviceFlags(&flags));
    assert(flags == cudaDeviceScheduleYield);
    OK(cudaEventCreateWithFlags(&e1, cudaEventDisableTiming));
    OK(cudaMemcpyAsync((char *)d + 128, a, sizeof a, cudaMemcpyDefault, s));
    OK(cudaMemcpyAsync(b, (char *)d + 128, sizeof b, cudaMemcpyDefault, s));
    OK(cudaEventRecord(e1, s));
    OK(cudaEventSynchronize(e1));
    OK(cudaEventQuery(e1));

    assert(!memcmp(a, b, sizeof a));
    OK(cudaMemsetAsync(d, 0, 64, s));
    OK(cudaMemset2DAsync(d, 16, 0xA5, 8, 4, s));
    OK(cudaMemcpyAsync(b, d, 64, cudaMemcpyDeviceToHost, s));
    OK(cudaStreamSynchronize(s));
    for (int i = 0; i < 64; ++i)
        assert(b[i] == (i % 16 < 8 ? 0xA5 : 0));
    OK(cudaEventDestroy(e1));
    OK(cudaStreamDestroy(s));
    assert(cudaMemcpy(d, a, (1 << 20) + 1, cudaMemcpyHostToDevice) == cudaErrorInvalidValue);
    assert(cudaFree((char *)d + 1) == cudaErrorInvalidValue);
    OK(cudaFree(d));
    OK(cudaMemGetInfo(&after, &total));
    assert(before == after);
    cudaEvent_t start, stop;
    float elapsed = 0.0f;
    OK(cudaEventCreate(&start));
    OK(cudaEventCreate(&stop));
    assert(cudaEventElapsedTime(&elapsed, start, stop) == cudaErrorInvalidResourceHandle);
    OK(cudaEventRecord(start, NULL));
    OK(cudaEventRecord(stop, NULL));
    OK(cudaEventSynchronize(stop));
    OK(cudaEventElapsedTime(&elapsed, start, stop));
    assert(elapsed > 0.0f);
    unsigned char edges[16];
    OK(cudaMalloc(&d, 1 << 20));
    OK(cudaMemset(d, 0, 1 << 20));
    OK(cudaMemsetAsync((char *)d + 3, 0xa5, (1 << 20) - 9, NULL));
    OK(cudaDeviceSynchronize());
    OK(cudaMemcpy(edges, d, sizeof(edges), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 16; ++i)
        assert(edges[i] == (i < 3 ? 0 : 0xa5));
    OK(cudaMemcpy(edges, (char *)d + (1 << 20) - 16, sizeof(edges), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 16; ++i)
        assert(edges[i] == (i < 10 ? 0xa5 : 0));
    OK(cudaFree(d));
    printf("GPU event interval %.4f ms\n", elapsed);
    OK(cudaEventDestroy(start));
    OK(cudaEventDestroy(stop));
    printf("runtime PASS, %zu bytes available\n", after);
}
