extern "C" __global__ void matmul(
    const float *a, const float *b, const float *bias, float *out,
    long long m, long long n, long long k, long long as0, long long as1,
    long long bs0, long long bs1, long long cs0, long long cs1,
    float alpha, float beta) {
    __shared__ float a_tile[16][16];
    __shared__ float b_tile[16][16];
    int x = threadIdx.x;
    int y = threadIdx.y;
    long long row = 16LL * blockIdx.y + y;
    long long col = 16LL * blockIdx.x + x;
    float acc = 0.0f;
    if (alpha != 0.0f) {
        for (long long start = 0; start < k; start += 16) {
            a_tile[y][x] = row < m && start + x < k ? a[row * as0 + (start + x) * as1] : 0.0f;
            b_tile[y][x] = col < n && start + y < k ? b[(start + y) * bs0 + col * bs1] : 0.0f;
            __syncthreads();
            for (int i = 0; i < 16; ++i) acc = fmaf(a_tile[y][i], b_tile[i][x], acc);
            __syncthreads();
        }
    }
    if (row < m && col < n) {
        float base = beta == 0.0f ? 0.0f : beta * bias[row * cs0 + col * cs1];
        out[row * n + col] = k == 0 ? base : fmaf(alpha, acc, base);
    }
}

extern "C" __global__ void elementwise(const float *a, const float *b, float *out,
                                       long long count, int kind, float alpha) {
    for (long long i = 1LL * blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += 1LL * gridDim.x * blockDim.x) {
        float x = a[i];
        switch (kind) {
            case 0: out[i] = fmaf(alpha, b[i], x); break;
            case 1: out[i] = x <= 0.0f ? 0.0f : x; break;
            case 2: out[i] = 0.5f * x * (1.0f + erff(x * 0.70710678118f)); break;
            case 3: out[i] = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); break;
            case 4: out[i] = x / (1.0f + expf(-x)); break;
        }
    }
}
