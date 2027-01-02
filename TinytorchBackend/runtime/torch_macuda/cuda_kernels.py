"""Compile and load CUDA kernels through the macuda driver bridge."""

from contextlib import contextmanager
import ctypes as C
import os
from pathlib import Path
import subprocess
import sys
import sysconfig


def compile_kernel(source):
    nvrtc = C.CDLL("libnvrtc.so.13")
    nvrtc.nvrtcGetErrorString.restype = C.c_char_p

    def check(code):
        if code:
            raise RuntimeError(f"NVRTC error {code}: {nvrtc.nvrtcGetErrorString(code).decode()}")

    program = C.c_void_p()
    check(nvrtc.nvrtcCreateProgram(C.byref(program), source, b"macuda.cu", 0, None, None))
    try:
        options = (C.c_char_p * 1)(b"--gpu-architecture=sm_89")
        status = nvrtc.nvrtcCompileProgram(program, len(options), options)
        if status:
            size = C.c_size_t()
            check(nvrtc.nvrtcGetProgramLogSize(program, C.byref(size)))
            log = C.create_string_buffer(size.value)
            check(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.value.decode())
        size = C.c_size_t()
        check(nvrtc.nvrtcGetCUBINSize(program, C.byref(size)))
        image = C.create_string_buffer(size.value)
        check(nvrtc.nvrtcGetCUBIN(program, image))
        return image.raw
    finally:
        nvrtc.nvrtcDestroyProgram(C.byref(program))


class KernelModule:
    def __init__(self, driver, image):
        self.driver = driver
        self.handle = C.c_void_p()
        self.functions = {}
        self.check("cuModuleLoadData", C.byref(self.handle), C.create_string_buffer(image))

    def check(self, operation, *args):
        status = getattr(self.driver, operation)(*args)
        if status:
            error = C.c_char_p()
            self.driver.cuGetErrorName(status, C.byref(error))
            detail = error.value.decode() if error.value else status
            raise RuntimeError(f"{operation} failed with {detail}")

    def function(self, name):
        if name not in self.functions:
            function = C.c_void_p()
            self.check("cuModuleGetFunction", C.byref(function), self.handle, name.encode())
            self.functions[name] = function
        return self.functions[name]

    def launch(self, name, grid, block, stream, *values):
        arguments = (C.c_void_p * len(values))(*(C.addressof(value) for value in values))
        self.check("cuLaunchKernel", self.function(name), *grid, *block, 0, C.c_void_p(stream),
                   arguments, None)


@contextmanager
def load_kernels(source, driver=None):
    # NVRTC must resolve the vendor runtime in an isolated compiler process.
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    env.pop("MACUDA_RPC_UNIX", None)
    env["LD_LIBRARY_PATH"] = str(Path(sysconfig.get_path("purelib")) / "nvidia/cu13/lib")
    image = subprocess.check_output([sys.executable, __file__], input=source, env=env)
    if driver is None:
        driver = C.CDLL("libcuda.so.1")
    module = KernelModule(driver, image)
    try:
        yield module
    finally:
        module.check("cuModuleUnload", module.handle)


if __name__ == "__main__":
    sys.stdout.buffer.write(compile_kernel(sys.stdin.buffer.read()))
