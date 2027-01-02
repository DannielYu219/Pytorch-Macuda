"""Interleave the original and newly compiled CUDA images on identical resident inputs."""

import ctypes as C
import statistics
import sys
import time
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
from sm89_cutlass import Kernel
from sm89_cutlass.loader import _configure_driver

lib = C.CDLL(str(root / "build/libcuda.dylib"))
_configure_driver(lib)


def check(status):
    if status:
        raise RuntimeError(f"CUDA error {status}")


def alloc(n):
    p = C.c_void_p()
    check(lib.cudaMalloc(C.byref(p), C.c_size_t(n)))
    return p


def run():
    kernels = {"original": Kernel("int8_int32", lib)}
    for path in sorted((root / "build/tune").glob("*.cubin")):
        bm, bn, stages, _vec = map(int, path.stem.split("_"))
        kernel = Kernel.__new__(Kernel)
        kernel.module = C.c_void_p()
        kernel.func = C.c_void_p()
        kernel.driver = lib
        kernel.bm, kernel.bn = bm, bn
        kernel.threads = bm * bn // 128
        kernel.shared = (bm + bn) * 64 * stages
        check(lib.cuModuleLoad(C.byref(kernel.module), bytes(path)))
        check(lib.cuModuleGetFunction(C.byref(kernel.func), kernel.module, b"cutlass_int8_gemm"))
        check(lib.cuFuncSetAttribute(kernel.func, 8, kernel.shared))
        kernels[path.stem] = kernel
    n = 8192
    rng = np.random.default_rng(42)
    a, b, c = alloc(n * n), alloc(n * n), alloc(n * n * 4)
    for p in (a, b):
        data = rng.integers(-128, 128, n * n, dtype=np.int8)
        check(lib.cudaMemcpy(p, C.c_void_p(data.ctypes.data), data.nbytes, 1))
    ptrs = (a.value, b.value, c.value)
    out = np.empty((137, 264), dtype=np.int32)
    for key, kernel in kernels.items():
        kernel.launch(*ptrs, *out.shape, 192)
        check(lib.cudaDeviceSynchronize())
        check(lib.cudaMemcpy(C.c_void_p(out.ctypes.data), c, out.nbytes, 2))
        if key == "original":
            expected = out.copy()
        np.testing.assert_array_equal(out, expected)
    results = {key: [] for key in kernels}
    for turn in range(6):
        for key in list(kernels) if turn % 2 == 0 else list(reversed(kernels)):
            kernel = kernels[key]
            start = time.monotonic()
            for _ in range(16):
                kernel.launch(*ptrs, n, n, n)
            check(lib.cudaDeviceSynchronize())
            results[key].append(round(2e-12 * n**3 * 16 / (time.monotonic() - start), 2))
    for key, samples in results.items():
        print(key, statistics.median(samples), samples)
    for kernel in kernels.values():
        kernel.close()
    for p in (a, b, c):
        check(lib.cudaFree(p))


if __name__ == "__main__":
    run()
