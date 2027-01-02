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
    OK(cudaEventCreate(&e1));
    OK(cudaMemcpyAsync((char *)d + 128, a, sizeof a, cudaMemcpyDefault, s));
    OK(cudaMemcpyAsync(b, (char *)d + 128, sizeof b, cudaMemcpyDefault, s));
    OK(cudaEventRecord(e1, s));
    OK(cudaEventSynchronize(e1));
    OK(cudaEventQuery(e1));
    assert(!memcmp(a, b, sizeof a));
    OK(cudaEventDestroy(e1));
    OK(cudaStreamDestroy(s));
    assert(cudaMemcpy(d, a, (1 << 20) + 1, cudaMemcpyHostToDevice) == cudaErrorInvalidValue);
    assert(cudaFree((char *)d + 1) == cudaErrorInvalidValue);
    OK(cudaFree(d));
    OK(cudaMemGetInfo(&after, &total));
    assert(before == after);
    printf("runtime PASS, %zu bytes available\n", after);
}
