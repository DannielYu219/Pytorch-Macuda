// No project-specific headers or calls.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

__global__ void axpy(float *y, const float *x, float alpha, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        y[i] += alpha * x[i];
}

#define OK(expr)                                                                                             \
    do {                                                                                                     \
        auto err = (expr);                                                                                   \
        if (err) {                                                                                           \
            std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorName(err));                                  \
            return 1;                                                                                        \
        }                                                                                                    \
    } while (0)
int main() {
    int n = 100003;
    std::vector<float> x(n), y(n);
    for (int i = 0; i < n; i++)
        x[i] = float(i % 1021) - 512;
    float *dx = nullptr, *dy = nullptr;
    float alpha = 2.0f;
    size_t bytes = n * sizeof(float);
    cudaStream_t s;
    OK(cudaStreamCreate(&s));
    OK(cudaMalloc(&dx, bytes));
    OK(cudaMalloc(&dy, bytes));
    OK(cudaMemcpyAsync(dx, x.data(), bytes, cudaMemcpyHostToDevice, s));
    OK(cudaMemsetAsync(dy, 0, bytes, s));
    dim3 grid((n + 255) / 256), block(256);
    axpy<<<grid, block, 0, s>>>(dy, dx, alpha, n);
    OK(cudaGetLastError());
    void *args[] = {&dy, &dx, &alpha, &n};
    OK(cudaLaunchKernel((const void *)axpy, grid, block, args, 0, s));
    OK(cudaMemcpyAsync(y.data(), dy, bytes, cudaMemcpyDeviceToHost, s));
    OK(cudaStreamSynchronize(s));
    for (int i = 0; i < n; i++)
        if (y[i] != 4 * x[i])
            return 2;
    OK(cudaFree(dx));
    OK(cudaFree(dy));
    OK(cudaStreamDestroy(s));
    std::printf("PASS CUDA C++ <<<>>> and cudaLaunchKernel: %d exact outputs\n", n);
}
