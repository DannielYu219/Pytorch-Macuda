extern "C" __global__ void fill_bytes(unsigned char *data, unsigned value,
                                      unsigned long long bytes) {
    const unsigned long long thread =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    unsigned long long prefix = (16 - (reinterpret_cast<unsigned long long>(data) & 15)) & 15;
    prefix = prefix < bytes ? prefix : bytes;
    if (thread < prefix)
        data[thread] = static_cast<unsigned char>(value);
    auto *vectors = reinterpret_cast<uint4 *>(data + prefix);
    const unsigned long long count = (bytes - prefix) / 16;
    const unsigned word = (value & 255) * 0x01010101u;
    const uint4 pattern = {word, word, word, word};
    for (unsigned long long index = thread; index < count; index += stride)
        vectors[index] = pattern;
    const unsigned long long tail = prefix + count * 16 + thread;
    if (tail < bytes)
        data[tail] = static_cast<unsigned char>(value);
}
