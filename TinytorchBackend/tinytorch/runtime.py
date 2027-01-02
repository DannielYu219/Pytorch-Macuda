"""macOS client for the in-tree CUDA Driver API and cuBLAS subset."""

import atexit
import ctypes as C
import functools
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
lib = C.CDLL(str(root / "native/build/libcuda.dylib"))
P, I, U, Z = C.c_void_p, C.c_int, C.c_uint, C.c_size_t
for fn, args in {
    "cuInit": [U],
    "cudaDeviceSynchronize": [],
    "cudaMalloc": [C.POINTER(P), Z],
    "cudaFree": [P],
    "cudaMemcpy": [P, P, Z, I],
    "cuModuleLoad": [C.POINTER(P), C.c_char_p],
    "cuModuleUnload": [P],
    "cuModuleGetFunction": [C.POINTER(P), P, C.c_char_p],
    "cuFuncGetParamInfo": [P, Z, C.POINTER(Z), C.POINTER(Z)],
    "cuFuncSetAttribute": [P, I, I],
    "cuLaunchKernel": [P, U, U, U, U, U, U, U, P, P, P],
    "cublasCreate_v2": [C.POINTER(P)],
    "cublasDestroy_v2": [P],
    "cublasGemmEx": [P, I, I, I, I, I, P, P, I, I, P, I, I, P, P, I, I, I, I],
}.items():
    getattr(lib, fn).argtypes = args


def check(status):
    if status:
        lib.tinynv_last_error.restype = C.c_char_p
        raise RuntimeError(
            f"CUDA call failed ({status}), driver: {lib.tinynv_last_error().decode()}"
        )


def synchronize():
    check(lib.cudaDeviceSynchronize())


class Storage:
    def __init__(self, nbytes):
        self.ptr = P()
        if nbytes:
            check(lib.cudaMalloc(C.byref(self.ptr), nbytes))
        self._release = lib.cudaFree

    def __del__(self):
        if self.ptr:
            self._release(self.ptr)


@functools.cache
def handle():
    h = P()
    check(lib.cublasCreate_v2(C.byref(h)))
    atexit.register(lib.cublasDestroy_v2, h)
    return h


one, zero = I(1), I(0)


def int_mm(a, b, c, m, n, k):
    # CUDA 13 library_types.h and cublas_api.h: T,N; R_8I, R_32I; COMPUTE_32I.
    status = lib.cublasGemmEx(
        handle(), 1, 0, n, m, k, C.byref(one), b, 3, k, a, 3, k, C.byref(zero), c, 10, n, 72, -1
    )
    if status:
        raise RuntimeError(f"cublasGemmEx failed ({status})")


TRITON = root / "sm89_triton"
manifest = json.loads((TRITON / "manifest.json").read_text())


@functools.cache
def kernel(key):
    meta = manifest[key]
    mod, fn = P(), P()
    check(lib.cuModuleLoad(C.byref(mod), bytes(TRITON / meta["cubin"])))
    atexit.register(lib.cuModuleUnload, mod)
    check(lib.cuModuleGetFunction(C.byref(fn), mod, meta["symbol"].encode()))
    if meta["shared"]:
        check(lib.cuFuncSetAttribute(fn, 8, meta["shared"]))
    params = []
    offset, size = Z(), Z()
    while not lib.cuFuncGetParamInfo(fn, len(params), C.byref(offset), C.byref(size)):
        params.append(size.value)
    types = [P if a.startswith("*") else I if a == "i32" else C.c_float for a in meta["args"]]
    # Triton emits trailing global/profile scratch pointers for these kernels.
    scratch = len(params) - len(types)
    if scratch not in (0, 1, 2) or params != [C.sizeof(t) for t in types] + [8] * scratch:
        raise RuntimeError(f"{key} unexpected parameter layout {params}")
    return fn, types, scratch


def launch(key, grid, *values):
    meta = manifest[key]
    fn, types, scratch = kernel(key)
    data = [t(v) for t, v in zip(types, values, strict=True)] + [P() for _ in range(scratch)]
    params = (P * len(data))(*(C.addressof(x) for x in data))
    check(lib.cuLaunchKernel(fn, *grid, meta["threads"], 1, 1, meta["shared"], None, params, None))


@functools.cache
def scaled_kernel(fp8):
    from sm89_cutlass import ScaledKernel

    # Use a separate ctypes handle to avoid changing the Driver API signatures above.
    driver = C.CDLL(str(root / "native/build/libcuda.dylib"))
    op = ScaledKernel("fp8_bf16_scaled" if fp8 else "int8_bf16_scaled", driver)
    atexit.register(op.close)
    return op
