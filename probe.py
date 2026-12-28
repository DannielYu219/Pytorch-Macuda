import argparse
from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import subprocess
import sys


KERNEL = b"""
extern "C" __global__ void add(const float *a, const float *b, float *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}
"""


def check(status):
    if status:
        raise RuntimeError(f"CUDA error {status}")


def driver_probe():
    cuda = ctypes.CDLL("libcuda.so.1")
    count = ctypes.c_int()
    name = ctypes.create_string_buffer(256)
    for operation, arguments in (
        (cuda.cuInit, (0,)),
        (cuda.cuDeviceGetCount, (ctypes.byref(count),)),
        (cuda.cuDeviceGetName, (name, len(name), 0)),
    ):
        status = operation(*arguments)
        if status:
            raise RuntimeError(f"{operation.__name__} returned CUDA error {status}")
    if count.value != 1:
        raise RuntimeError(f"Expected one macuda device, found {count.value}")
    print(f"CUDA Driver API: {name.value.decode()}", flush=True)
    return cuda, name.value.decode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("driver", "offline", "gpu-driver", "gpu", "compile"))
    args = parser.parse_args()
    if args.mode == "compile":
        sys.stdout.buffer.write(compile_kernel())
        return
    cuda, name = driver_probe()
    expected_gpu = args.mode in ("gpu", "gpu-driver")
    if name.startswith("tinynv-null") == expected_gpu:
        raise RuntimeError(f"Unexpected device in {args.mode} mode: {name}")
    runtime = ctypes.CDLL(None)
    count = ctypes.c_int(-1)
    status = runtime.cudaGetDeviceCount(ctypes.byref(count))
    if status or count.value != int(expected_gpu):
        raise RuntimeError(f"cudaGetDeviceCount returned {status}, count {count.value}")
    print(f"CUDA Runtime API: {count.value} compute device(s)", flush=True)
    if args.mode == "driver":
        driver_roundtrip(cuda, hardware=False)
        return
    if args.mode == "gpu-driver":
        runtime_roundtrip(runtime)
        driver_roundtrip(cuda, hardware=True)
        return
    import torch

    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}", flush=True)
    if torch.version.cuda is None:
        raise RuntimeError("Expected a CUDA-enabled PyTorch build")
    if not expected_gpu:
        assert torch.cuda.device_count() == 0
        print("PyTorch correctly reports no CUDA compute device", flush=True)
        with load_add_kernel(cuda):
            print("Offline NVRTC compilation and cuModuleLoadData passed", flush=True)
        return
    torch.cuda.init()
    print(torch.cuda.get_device_properties(0), flush=True)
    assert torch.cuda.get_device_capability(0) == (8, 9)
    source = torch.arange(1024, dtype=torch.float32)
    tensor = source.to("cuda")
    torch.testing.assert_close(tensor.cpu(), source, rtol=0, atol=0)
    print("CUDA tensor allocation and CPU → GPU → CPU copy passed", flush=True)

    output = torch.empty_like(tensor)
    with load_add_kernel(cuda) as function:
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        values = (ctypes.c_uint64(tensor.data_ptr()), ctypes.c_uint64(tensor.data_ptr()),
                  ctypes.c_uint64(output.data_ptr()), ctypes.c_int(tensor.numel()))
        arguments = (ctypes.c_void_p * len(values))(*(ctypes.addressof(value) for value in values))
        check(cuda.cuLaunchKernel(function, 4, 1, 1, 256, 1, 1, 0, stream, arguments, None))
        torch.cuda.synchronize()
    assert output.device.type == "cuda"
    torch.testing.assert_close(output.cpu(), source + source, rtol=0, atol=0)
    print("NVRTC vector addition over PyTorch CUDA tensors passed", flush=True)


def compile_kernel():
    nvrtc = ctypes.CDLL("libnvrtc.so.13")
    program = ctypes.c_void_p()
    check(nvrtc.nvrtcCreateProgram(ctypes.byref(program), KERNEL, b"add.cu", 0, None, None))
    try:
        options = (ctypes.c_char_p * 1)(b"--gpu-architecture=sm_89")
        status = nvrtc.nvrtcCompileProgram(program, len(options), options)
        if status:
            log_size = ctypes.c_size_t()
            check(nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(log_size)))
            log = ctypes.create_string_buffer(log_size.value)
            check(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(f"NVRTC compilation error {status}: {log.value.decode()}")
        size = ctypes.c_size_t()
        check(nvrtc.nvrtcGetCUBINSize(program, ctypes.byref(size)))
        cubin = ctypes.create_string_buffer(size.value)
        check(nvrtc.nvrtcGetCUBIN(program, cubin))
        return cubin.raw
    finally:
        check(nvrtc.nvrtcDestroyProgram(ctypes.byref(program)))


@contextmanager
def load_add_kernel(cuda):
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    env.pop("MACUDA_RPC_UNIX", None)
    cuda_directory = Path(sys.prefix) / "lib/python3.12/site-packages/nvidia/cu13/lib"
    env["LD_LIBRARY_PATH"] = str(cuda_directory)
    image = subprocess.check_output([sys.executable, __file__, "compile"], env=env)
    module = ctypes.c_void_p()
    cubin = ctypes.create_string_buffer(image)
    check(cuda.cuModuleLoadData(ctypes.byref(module), cubin))
    try:
        function = ctypes.c_void_p()
        check(cuda.cuModuleGetFunction(ctypes.byref(function), module, b"add"))
        yield function
    finally:
        check(cuda.cuModuleUnload(module))


def driver_roundtrip(cuda, *, hardware):
    source = ctypes.create_string_buffer(bytes(range(256)) * 16)
    returned = ctypes.create_string_buffer(len(source))
    size = ctypes.c_size_t(len(source))
    first = ctypes.c_uint64()
    second = ctypes.c_uint64()
    check(cuda.cuMemAlloc_v2(ctypes.byref(first), size))
    try:
        check(cuda.cuMemcpyHtoD_v2(first, source, size))
        check(cuda.cuMemcpyDtoH_v2(returned, first, size))
        assert returned.raw == source.raw
        module = ctypes.c_void_p()
        check(cuda.cuModuleLoad(ctypes.byref(module), b"/work/.build/copy1d.sm_86.cubin"))
        try:
            function = ctypes.c_void_p()
            check(cuda.cuModuleGetFunction(ctypes.byref(function), module, b"tinycudart_copy1d"))
            for index in range(3):
                offset = ctypes.c_size_t()
                param_size = ctypes.c_size_t()
                check(cuda.cuFuncGetParamInfo(function, ctypes.c_size_t(index),
                                            ctypes.byref(offset), ctypes.byref(param_size)))
                assert offset.value == 8 * index and param_size.value == 8
            if hardware:
                check(cuda.cuMemAlloc_v2(ctypes.byref(second), size))
                arguments = (ctypes.c_void_p * 3)(*(ctypes.addressof(value) for value in (second, first, size)))
                check(cuda.cuLaunchKernel(function, 1, 1, 1, 256, 1, 1, 0, None, arguments, None))
                check(cuda.cuCtxSynchronize())
                check(cuda.cuMemcpyDtoH_v2(returned, second, size))
                assert returned.raw == source.raw
        finally:
            check(cuda.cuModuleUnload(module))
    finally:
        if second.value:
            check(cuda.cuMemFree_v2(second))
        check(cuda.cuMemFree_v2(first))
    if hardware:
        print("Driver API cubin launch and byte-for-byte GPU copy passed", flush=True)
    else:
        print("Null device memory round trip and cubin parameter lookup passed", flush=True)


def runtime_roundtrip(runtime):
    check(runtime.cudaSetDevice(0))
    source = ctypes.create_string_buffer(bytes(range(256)) * 16)
    returned = ctypes.create_string_buffer(len(source))
    device = ctypes.c_void_p()
    size = ctypes.c_size_t(len(source))
    check(runtime.cudaMalloc(ctypes.byref(device), size))
    try:
        check(runtime.cudaMemcpy(device, source, size, 1))
        check(runtime.cudaMemcpy(returned, device, size, 2))
        assert returned.raw == source.raw
    finally:
        check(runtime.cudaFree(device))
    print("CUDA Runtime allocation and byte-for-byte GPU round trip passed", flush=True)


if __name__ == "__main__":
    main()
