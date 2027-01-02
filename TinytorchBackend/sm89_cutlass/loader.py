"""Thin ctypes launcher for the sm_89 CUTLASS GEMM cubins in this directory.

The cubins have a fixed layout convention:
  A: row-major [M, K]
  B: row-major [N, K] (this is a K x N GEMM operand in column-major layout)
  C: row-major [M, N]
They perform C = A @ B.T with alpha=1, beta=0 only.  Shapes are expected to be
multiples of the tile sizes; the swizzle grid below matches
cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>.
"""

from __future__ import annotations

import ctypes as ct
import json
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_MANIFEST = json.loads((_HERE / "manifest.json").read_text())


class Kernel:
    """Load one cubin entry and launch it through the active CUDA driver bridge."""

    def __init__(self, kind: str, driver=None):
        if kind not in _MANIFEST["kernels"]:
            raise KeyError(f"unknown kernel {kind!r}; choose from {sorted(_MANIFEST['kernels'])}")
        self.kind = kind
        self.meta = _MANIFEST["kernels"][kind]
        self.driver = driver or ct.CDLL("libcuda.so.1")
        d = self.driver
        d.cuInit(0)
        d.cuModuleLoadData.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p]
        d.cuModuleLoadData.restype = ct.c_int
        d.cuModuleGetFunction.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p]
        d.cuModuleGetFunction.restype = ct.c_int
        d.cuFuncSetAttribute.argtypes = [ct.c_void_p, ct.c_int, ct.c_int]
        d.cuFuncSetAttribute.restype = ct.c_int
        d.cuLaunchKernel.argtypes = [ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_uint,
                                     ct.c_uint, ct.c_uint, ct.c_uint, ct.c_uint,
                                     ct.c_void_p, ct.c_void_p, ct.c_void_p]
        d.cuLaunchKernel.restype = ct.c_int
        d.cuModuleUnload.argtypes = [ct.c_void_p]
        d.cuModuleUnload.restype = ct.c_int

        image = (_HERE / self.meta["cubin"]).read_bytes()
        self._image = ct.create_string_buffer(image)
        self.module = ct.c_void_p()
        self._check(d.cuModuleLoadData(ct.byref(self.module), self._image), "cuModuleLoadData")
        self.func = ct.c_void_p()
        self._check(d.cuModuleGetFunction(ct.byref(self.func), self.module,
                                          self.meta["symbol"].encode()), "cuModuleGetFunction")
        status = d.cuFuncSetAttribute(self.func, 8, int(self.meta["shared_bytes"]))
        if status:
            self._check(status, "cuFuncSetAttribute")
        self.bm = int(self.meta["tile_m"])
        self.bn = int(self.meta["tile_n"])
        self.threads = int(self.meta["threads"])
        self.shared = int(self.meta["shared_bytes"])

    def _check(self, status: int, op: str) -> None:
        if status:
            try:
                d = self.driver
                d.cuGetErrorName.argtypes = [ct.c_int, ct.POINTER(ct.c_char_p)]
                d.cuGetErrorName.restype = ct.c_int
                name = ct.c_char_p()
                d.cuGetErrorName(status, ct.byref(name))
                detail = name.value.decode() if name.value else str(status)
            except Exception:
                detail = str(status)
            raise RuntimeError(f"{op} failed: {detail}")

    def grid(self, m: int, n: int) -> tuple[int, int, int]:
        """Return the CUTLASS GemmIdentityThreadblockSwizzle<8> launch grid."""
        tm = (m + self.bm - 1) // self.bm
        tn = (n + self.bn - 1) // self.bn
        if tn >= 6:
            log_tile = 3
        elif tn >= 3:
            log_tile = 2
        elif tn >= 2:
            log_tile = 1
        else:
            log_tile = 0
        tile = 1 << log_tile
        return (tm * tile, (tn + tile - 1) // tile, 1)

    def launch(self, a_ptr: int, b_ptr: int, c_ptr: int,
               m: int, n: int, k: int, stream: int = 0) -> None:
        """Launch C = A @ B.T using raw device pointers and a CUDA stream handle."""
        values = (ct.c_uint64(a_ptr), ct.c_uint64(b_ptr), ct.c_uint64(c_ptr),
                  ct.c_int32(m), ct.c_int32(n), ct.c_int32(k))
        args = (ct.c_void_p * len(values))(*(ct.addressof(v) for v in values))
        gx, gy, gz = self.grid(m, n)
        self._check(self.driver.cuLaunchKernel(
            self.func, gx, gy, gz, self.threads, 1, 1, self.shared,
            ct.c_void_p(stream), args, None), "cuLaunchKernel")

    def close(self) -> None:
        if getattr(self, "module", None):
            self._check(self.driver.cuModuleUnload(self.module), "cuModuleUnload")
            self.module = ct.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------------------------------------------------------------------------
# Fused per-token x per-channel scale epilogue kernels
# ---------------------------------------------------------------------------

def _configure_driver(driver):
    d = driver
    d.cuInit(0)
    d.cuModuleLoadData.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p]
    d.cuModuleLoadData.restype = ct.c_int
    d.cuModuleGetFunction.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p]
    d.cuModuleGetFunction.restype = ct.c_int
    d.cuFuncSetAttribute.argtypes = [ct.c_void_p, ct.c_int, ct.c_int]
    d.cuFuncSetAttribute.restype = ct.c_int
    d.cuLaunchKernel.argtypes = [ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_uint,
                                 ct.c_uint, ct.c_uint, ct.c_uint, ct.c_uint,
                                 ct.c_void_p, ct.c_void_p, ct.c_void_p]
    d.cuLaunchKernel.restype = ct.c_int
    d.cuModuleUnload.argtypes = [ct.c_void_p]
    d.cuModuleUnload.restype = ct.c_int


def _check_driver(driver, status: int, op: str) -> None:
    if status:
        d = driver
        d.cuGetErrorName.argtypes = [ct.c_int, ct.POINTER(ct.c_char_p)]
        d.cuGetErrorName.restype = ct.c_int
        name = ct.c_char_p()
        d.cuGetErrorName(status, ct.byref(name))
        detail = name.value.decode() if name.value else str(status)
        raise RuntimeError(f"{op} failed: {detail}")


class _LoadedVariant:
    """One loaded cubin/entry pair (used by ScaledKernel's large/small variants)."""

    def __init__(self, meta: dict, driver):
        self.meta = meta
        self.driver = driver
        _configure_driver(driver)
        self.bm = int(meta["tile_m"])
        self.bn = int(meta["tile_n"])
        self.threads = int(meta["threads"])
        self.shared = int(meta["shared_bytes"])
        image = (_HERE / meta["cubin"]).read_bytes()
        self._image = ct.create_string_buffer(image)
        self.module = ct.c_void_p()
        _check_driver(driver, driver.cuModuleLoadData(ct.byref(self.module), self._image),
                      "cuModuleLoadData")
        self.func = ct.c_void_p()
        _check_driver(driver, driver.cuModuleGetFunction(
            ct.byref(self.func), self.module, meta["symbol"].encode()), "cuModuleGetFunction")
        _check_driver(driver, driver.cuFuncSetAttribute(self.func, 8, self.shared),
                      "cuFuncSetAttribute")

    def grid(self, m: int, n: int) -> tuple[int, int, int]:
        tm = (m + self.bm - 1) // self.bm
        tn = (n + self.bn - 1) // self.bn
        if tn >= 6:
            log_tile = 3
        elif tn >= 3:
            log_tile = 2
        elif tn >= 2:
            log_tile = 1
        else:
            log_tile = 0
        tile = 1 << log_tile
        return (tm * tile, (tn + tile - 1) // tile, 1)

    def launch(self, a_ptr: int, b_ptr: int, c_ptr: int,
               row_scale_ptr: int, col_scale_ptr: int, bias_ptr: int,
               m: int, n: int, k: int, stream: int = 0) -> None:
        values = (ct.c_uint64(a_ptr), ct.c_uint64(b_ptr), ct.c_uint64(c_ptr),
                  ct.c_uint64(row_scale_ptr), ct.c_uint64(col_scale_ptr),
                  ct.c_uint64(bias_ptr), ct.c_int32(m), ct.c_int32(n), ct.c_int32(k))
        args = (ct.c_void_p * len(values))(*(ct.addressof(v) for v in values))
        gx, gy, gz = self.grid(m, n)
        _check_driver(self.driver, self.driver.cuLaunchKernel(
            self.func, gx, gy, gz, self.threads, 1, 1, self.shared,
            ct.c_void_p(stream), args, None), "cuLaunchKernel")

    def close(self) -> None:
        if getattr(self, "module", None) and self.module.value:
            _check_driver(self.driver, self.driver.cuModuleUnload(self.module), "cuModuleUnload")
            self.module = ct.c_void_p()


class ScaledKernel:
    """Load a fused-scale kernel and dispatch large/small tile variants by M.

    Supported kinds: ``int8_bf16_scaled`` and ``fp8_bf16_scaled``.
    ``C[m,n] = bf16(float(acc[m,n]) * row_scale[m] * col_scale[n] + bias[n])``
    where row_scale/col_scale are FP32 and bias is optional BF16.
    Pass 0 for a null bias pointer. Passing 0 for either scale pointer means 1.0.
    """

    def __init__(self, kind: str, driver=None):
        if kind not in _MANIFEST["kernels"]:
            raise KeyError(f"unknown kernel {kind!r}")
        meta = _MANIFEST["kernels"][kind]
        if "variants" not in meta:
            raise KeyError(f"kernel {kind!r} is not a fused-scale kernel")
        self.kind = kind
        self.meta = meta
        self.driver = driver or ct.CDLL("libcuda.so.1")
        self.small_m_max = int(meta.get("small_m_max", 0))
        self.variants = {}
        for name, v in meta["variants"].items():
            vm = dict(v)
            vm["symbol"] = meta["symbol"]
            self.variants[name] = _LoadedVariant(vm, self.driver)

    def select(self, m: int) -> _LoadedVariant:
        """Choose the measured tile variant for this M."""
        if "small" in self.variants and self.small_m_max and m <= self.small_m_max:
            return self.variants["small"]
        return self.variants["large"]

    def launch(self, a_ptr: int, b_ptr: int, c_ptr: int,
               row_scale_ptr: int, col_scale_ptr: int, bias_ptr: int,
               m: int, n: int, k: int, stream: int = 0, variant: str | None = None) -> None:
        if m <= 0 or n <= 0 or k <= 0:
            raise ValueError("m, n and k must be positive")
        # 16-byte alignment requirements of the CUTLASS A/B iterators and the
        # 8-element BF16 vector stores/scale loads used by the epilogue.
        if k % 16:
            raise ValueError("k must be a multiple of 16")
        if n % 8:
            raise ValueError("n must be a multiple of 8")
        if variant is None:
            v = self.select(m)
        else:
            v = self.variants[variant]
        v.launch(a_ptr, b_ptr, c_ptr, row_scale_ptr, col_scale_ptr, bias_ptr,
                 m, n, k, stream)

    def close(self) -> None:
        for v in getattr(self, "variants", {}).values():
            v.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
