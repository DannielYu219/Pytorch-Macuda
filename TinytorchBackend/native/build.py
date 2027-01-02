"""Build the Darwin arm64 runtime against CUDA 13 headers."""

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BIN = ROOT.parent / "runtime/bin"
KERNELS = ROOT / "kernels"
OUT = ROOT / "build"
SDK = Path(os.getenv("CUDA_HOME", OUT / "cuda-13"))
LLVM = Path(os.getenv("LLVM_HOME", "/opt/homebrew/opt/llvm"))
FLAGS = [
    "-O3",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-I",
    ROOT / "include",
    "-isystem",
    SDK / "include",
    "-isystem",
    SDK / "include/cccl",
]
LINK = ["-L", OUT, "-lcuda", "-lcudart", "-lcublas", "-Wl,-rpath,@loader_path"]


def run(*args):
    subprocess.run(args, check=True, cwd=ROOT)


def archive(name, replacements):
    # Change only a private copy of the shipped archive.
    run(
        LLVM / "bin/llvm-objcopy",
        *(f"--redefine-sym=_{s}=_base_{s}" for s in replacements),
        BIN / name,
        OUT / name,
    )


def hashes():
    result = {}
    for name in ("libtinynv.a", "libtinycublas.a", "libtinycudart.a"):
        path = BIN / name
        if path.resolve() != path:
            raise RuntimeError(f"Expected an in-tree archive at {path}")
        result[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def audit(inputs):
    objects = (OUT / "link.map").read_text().split("# Sections:")[0]
    archives = set(re.findall(r"\] (.+?\.a)\(", objects))
    expected = {
        str(BIN / "libtinynv.a"),
        str(OUT / "libtinycudart.a"),
        str(OUT / "libtinycublas.a"),
    }
    if archives != expected or inputs != hashes():
        raise RuntimeError(f"Unexpected or changed runtime libraries: {archives}")
    report = {
        "sha256": inputs,
        "linked": sorted(archives),
        "dylib_sha256": hashlib.sha256((OUT / "libcuda.dylib").read_bytes()).hexdigest(),
    }
    (OUT / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")


def build():
    inputs = hashes()
    OUT.mkdir(exist_ok=True)
    archive(
        "libtinycudart.a",
        [
            "cudaStreamCreateWithFlags",
            "cudaEventCreateWithFlags",
            "cudaEventRecord",
            "cudaDeviceSynchronize",
            "cudaMemset",
            "cudaMemsetAsync",
            "cudaMalloc",
            "cudaFree",
            "cudaMemcpy",
            "cudaMemcpyAsync",
            "cudaMemGetInfo",
            "cudaGetDeviceCount",
            "cudaGetDeviceProperties",
            "cudaGetDeviceProperties_v2",
            "cudaSetDevice",
            "cudaSetDeviceFlags",
            "cudaStreamSynchronize",
            "cudaDeviceGetAttribute",
            "cudaEventDestroy",
            "tinynv_init",
        ],
    )
    run("ar", "d", OUT / "libtinycudart.a", "demangle.o")
    archive("libtinycublas.a", ["cublasCreate_v2", "cublasGemmEx", "cublasSetStream_v2"])
    meta = json.loads((KERNELS / "int8.json").read_text())
    image = (KERNELS / meta["cubin"]).read_bytes()
    (OUT / "gemm.h").write_text(
        "static const unsigned char image[] __attribute__((aligned(16)))={"
        + ",".join(map(str, image))
        + "};\n"
        + f'static const char symbol[]="{meta["symbol"]}";\n'
        + "enum {"
        + ",".join(f"{k}={meta[k]}" for k in ("tile_m", "tile_n", "threads", "shared_bytes"))
        + "};\n"
    )
    triton = ROOT.parent / "sm89_triton"
    bf = json.loads((triton / "manifest.json").read_text())["mm_128_256"]
    bf_image = (triton / bf["cubin"]).read_bytes()
    (OUT / "bf16.h").write_text(
        "static const unsigned char bf_image[] __attribute__((aligned(16)))={"
        + ",".join(map(str, bf_image))
        + "};\n"
        + f'static const char bf_symbol[]="{bf["symbol"]}";\n'
        + f"enum {{bf_threads={bf['threads']},bf_shared={bf['shared']},"
        + f"bf_m={bf['consts']['BM']},bf_n={bf['consts']['BN']}}};\n"
    )
    for name in ("event_timestamp", "memory_fill"):
        data = (KERNELS / f"{name}.sm_89.cubin").read_bytes()
        (OUT / f"{name}.h").write_text(
            f"static const unsigned char {name}_image[] __attribute__((aligned(16)))={{"
            + ",".join(map(str, data))
            + "};\n"
        )
    run(
        "xcrun",
        "clang",
        "-std=c11",
        *FLAGS,
        "-I",
        OUT,
        "-dynamiclib",
        "-install_name",
        "@rpath/libcuda.dylib",
        *sorted((ROOT / "src").glob("*.c")),
        "-Wl,-force_load," + str(OUT / "libtinycudart.a"),
        "-Wl,-force_load," + str(OUT / "libtinycublas.a"),
        BIN / "libtinynv.a",
        "-Wl,-map," + str(OUT / "link.map"),
        "-lc++",
        "-o",
        OUT / "libcuda.dylib",
    )
    audit(inputs)
    for lib in ("libcudart.dylib", "libcublas.dylib"):
        link = OUT / lib
        if not link.is_symlink():
            link.symlink_to("libcuda.dylib")
    for test in sorted((ROOT / "tests").glob("*.c")):
        run("xcrun", "clang", "-std=c11", *FLAGS, test, *LINK, "-o", OUT / test.stem)


if __name__ == "__main__":
    build()
