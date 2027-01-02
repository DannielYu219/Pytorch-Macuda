#include "native.h"
#include <stdio.h>

// cuModuleLoadData has no length parameter. Accept raw CUDA ELF64 images only.
// cuModuleLoad additionally bounds-checks the section table against the actual file.
struct CUmod_st {
    tinynv_module_t module;
    CUfunction functions;
};
struct CUfunc_st {
    tinynv_kernel_t kernel;
    tinynv_kernel_info_t info;
    int shared, limit;
    size_t bytes;
    CUfunction next;
};

static uint16_t u16(const unsigned char *p) {
    uint16_t v;
    memcpy(&v, p, sizeof v);
    return v;
}
static uint64_t u64(const unsigned char *p) {
    uint64_t v;
    memcpy(&v, p, sizeof v);
    return v;
}
static CUresult load(CUmodule *out, const unsigned char *p, size_t size) {
    if (!p || !out)
        return CUDA_ERROR_INVALID_VALUE;
    *out = NULL;
    if (size < 64 || memcmp(p, "\177ELF", 4) || p[4] != 2 || p[5] != 1 || u16(p + 18) != 190)
        return CUDA_ERROR_INVALID_IMAGE;
    size_t off = u64(p + 40), stride = u16(p + 58), count = u16(p + 60);
    if (off < 64 || off > size || stride < 64 || !count || count > (size - off) / stride ||
        u16(p + 62) >= count)
        return CUDA_ERROR_INVALID_IMAGE;
    size_t end = off + count * stride;
    for (size_t i = 0; i < count; i++) {
        const unsigned char *sh = p + off + i * stride;
        if (sh[4] == 8)
            continue; // SHT_NOBITS
        size_t start = u64(sh + 24), len = u64(sh + 32);
        if (start > size || len > size - start)
            return CUDA_ERROR_INVALID_IMAGE;
        if (end < start + len)
            end = start + len;
    }
    if (!available())
        return CUDA_ERROR_NO_DEVICE;
    CUmodule m = calloc(1, sizeof *m);
    if (!m)
        return CUDA_ERROR_OUT_OF_MEMORY;
    if (tinynv_module_load(tinycudart_device(), p, end, &m->module)) {
        free(m);
        return CUDA_ERROR_INVALID_IMAGE;
    }
    *out = m;
    return CUDA_SUCCESS;
}
CUresult cuModuleLoadData(CUmodule *out, const void *p) { return load(out, p, 1UL << 30); }
CUresult cuModuleLoadDataEx(CUmodule *out, const void *p, unsigned n, CUjit_option *opts, void **values) {
    (void)opts;
    (void)values;
    return n ? CUDA_ERROR_NOT_SUPPORTED : cuModuleLoadData(out, p);
}
CUresult cuModuleLoad(CUmodule *out, const char *filename) {
    if (!out || !filename)
        return CUDA_ERROR_INVALID_VALUE;
    FILE *fp = fopen(filename, "rb");
    if (!fp)
        return CUDA_ERROR_FILE_NOT_FOUND;
    CUresult r = CUDA_ERROR_INVALID_IMAGE;
    if (!fseek(fp, 0, SEEK_END)) {
        long n = ftell(fp);
        rewind(fp);
        if (n >= 64 && n <= (1L << 30)) {
            unsigned char *buf = malloc(n);
            if (!buf)
                r = CUDA_ERROR_OUT_OF_MEMORY;
            else if (fread(buf, 1, n, fp) == (size_t)n)
                r = load(out, buf, n);
            free(buf);
        }
    }
    fclose(fp);
    return r;
}
CUresult cuModuleUnload(CUmodule m) {
    if (!m)
        return CUDA_ERROR_INVALID_HANDLE;
    if (tinynv_module_unload(m->module))
        return CUDA_ERROR_UNKNOWN;
    while (m->functions) {
        CUfunction f = m->functions;
        m->functions = f->next;
        free(f);
    }
    free(m);
    return CUDA_SUCCESS;
}
CUresult cuModuleGetFunction(CUfunction *out, CUmodule m, const char *name) {
    if (!m || !name || !out)
        return CUDA_ERROR_INVALID_VALUE;
    tinynv_kernel_t k;
    if (tinynv_get_kernel(m->module, name, &k))
        return CUDA_ERROR_NOT_FOUND;
    for (CUfunction f = m->functions; f; f = f->next)
        if (f->kernel == k) {
            *out = f;
            return CUDA_SUCCESS;
        }
    tinynv_kernel_info_t info = {0};
    if (tinynv_kernel_info(k, &info) || (unsigned)info.num_params > 64)
        return CUDA_ERROR_INVALID_IMAGE;
    size_t bytes = 0;
    for (int i = 0; i < info.num_params; i++) {
        unsigned offset = info.params[i].offset, size = info.params[i].size;
        if (offset > 4096 || size > 4096 - offset)
            return CUDA_ERROR_NOT_SUPPORTED;
        if (bytes < offset + size)
            bytes = offset + size;
    }
    struct cudaDeviceProp props;
    if (cudaGetDeviceProperties(&props, 0))
        return CUDA_ERROR_NO_DEVICE;
    CUfunction f = calloc(1, sizeof *f);
    if (!f)
        return CUDA_ERROR_OUT_OF_MEMORY;
    f->kernel = k;
    f->info = info;
    f->bytes = bytes;
    f->limit = (int)props.sharedMemPerBlockOptin - info.static_smem;
    f->shared = (int)props.sharedMemPerBlock - info.static_smem;
    f->next = m->functions;
    m->functions = f;
    *out = f;
    return CUDA_SUCCESS;
}
CUresult cuFuncGetParamInfo(CUfunction f, size_t i, size_t *off, size_t *len) {
    if (!f || !off || !len || i >= (size_t)f->info.num_params)
        return CUDA_ERROR_INVALID_VALUE;
    *off = f->info.params[i].offset;
    *len = f->info.params[i].size;
    return CUDA_SUCCESS;
}
CUresult cuFuncGetAttribute(int *v, CUfunction_attribute a, CUfunction f) {
    if (!f || !v)
        return CUDA_ERROR_INVALID_VALUE;
    switch (a) {
    case CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
        *v = f->info.max_threads;
        break;
    case CU_FUNC_ATTRIBUTE_NUM_REGS:
        *v = f->info.regs;
        break;
    case CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES:
        *v = f->info.static_smem;
        break;
    case CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES:
        *v = f->shared;
        break;
    default:
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    return CUDA_SUCCESS;
}
CUresult cuFuncSetAttribute(CUfunction f, CUfunction_attribute attr, int value) {
    if (!f)
        return CUDA_ERROR_INVALID_HANDLE;
    if (attr != CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)
        return CUDA_ERROR_NOT_SUPPORTED;
    if (value < 0 || value > f->limit)
        return CUDA_ERROR_INVALID_VALUE;
    f->shared = value;
    return CUDA_SUCCESS;
}
extern int tinycudart_capturing_nv(tinynv_stream_t);
CUresult cuLaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                        unsigned bz, unsigned smem, CUstream stream, void **args, void **extra) {
    if (!f)
        return CUDA_ERROR_INVALID_HANDLE;
    if (!gx || !gy || !gz || !bx || !by || !bz || gx > INT32_MAX || gy > 65535 || gz > 65535 || bx > 1024 ||
        by > 1024 || bz > 64 || bx * by * bz > 1024 ||
        (f->info.max_threads > 0 && bx * by * bz > (unsigned)f->info.max_threads) ||
        smem > (unsigned)f->shared || (args && extra))
        return CUDA_ERROR_INVALID_VALUE;
    unsigned char blob[4096];
    const void *params = blob;
    if (extra) {
        void *buffer = NULL;
        size_t length = 0;
        for (unsigned i = 0; extra[i] != CU_LAUNCH_PARAM_END; i += 2) {
            if (!extra[i + 1])
                return CUDA_ERROR_INVALID_VALUE;
            if (extra[i] == CU_LAUNCH_PARAM_BUFFER_POINTER)
                buffer = extra[i + 1];
            else if (extra[i] == CU_LAUNCH_PARAM_BUFFER_SIZE)
                length = *(size_t *)extra[i + 1];
            else
                return CUDA_ERROR_INVALID_VALUE;
        }
        if (!buffer || length < f->bytes)
            return CUDA_ERROR_INVALID_VALUE;
        params = buffer;
    } else {
        memset(blob, 0, f->bytes);
        for (int i = 0; i < f->info.num_params; i++) {
            if (!args || !args[i])
                return CUDA_ERROR_INVALID_VALUE;
            memcpy(blob + f->info.params[i].offset, args[i], f->info.params[i].size);
        }
    }
    tinynv_stream_t s = stream_of(stream);
    if (tinycudart_capturing_nv(s))
        return CUDA_ERROR_NOT_SUPPORTED;
    tinynv_status_t st = tinynv_launch(s, f->kernel, gx, gy, gz, bx, by, bz, smem, params, f->bytes);
    return st ? CUDA_ERROR_LAUNCH_FAILED : CUDA_SUCCESS;
}
CUresult cuLaunchKernelEx(const CUlaunchConfig *c, CUfunction f, void **args, void **extra) {
    if (!c)
        return CUDA_ERROR_INVALID_VALUE;
    if (c->numAttrs)
        return CUDA_ERROR_NOT_SUPPORTED;
    return cuLaunchKernel(f, c->gridDimX, c->gridDimY, c->gridDimZ, c->blockDimX, c->blockDimY, c->blockDimZ,
                          c->sharedMemBytes, c->hStream, args, extra);
}
