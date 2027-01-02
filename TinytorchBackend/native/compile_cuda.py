"""Compile a standalone CUDA C++ translation unit into a Darwin arm64 executable or object."""

import argparse
import os
import subprocess
import tarfile
from pathlib import Path

from build import LLVM, OUT, ROOT, SDK


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("-o", type=Path, required=True)
    cli.add_argument("-c", action="store_true")
    cli.add_argument("--container", default=os.getenv("NVCC_CONTAINER"))
    cli.add_argument(
        "--fatbin", type=Path, help="existing uncompressed sm_89 image for host-only builds"
    )
    args = cli.parse_args()
    src = args.source.resolve()
    output = args.o.resolve()
    if args.fatbin is None:
        if not args.container:
            cli.error("provide --container or --fatbin")
        prefix = ["container", "exec", "-i", args.container]
        script = """set -eu
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
cd "$tmp"
tar xf -
/usr/local/cuda-13.0/bin/nvcc -std=c++17 -O3 -arch=sm_89 --fatbin --compress-mode=none -Iinclude -Iinclude/cccl main.cu -o device.fatbin
cat device.fatbin"""
        fatbin = Path(str(output) + ".fatbin")
        with (
            fatbin.open("wb") as f,
            subprocess.Popen(
                prefix + ["sh", "-c", script], stdin=subprocess.PIPE, stdout=f
            ) as proc,
        ):
            with tarfile.open(fileobj=proc.stdin, mode="w|") as tf:
                tf.add(SDK / "include", arcname="include")
                tf.add(src, arcname="main.cu")
            proc.stdin.close()
            if proc.wait():
                raise SystemExit("device compilation failed")
    else:
        fatbin = args.fatbin.resolve()
    sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    obj = output if args.c else Path(str(output) + ".o")
    subprocess.run(
        [
            LLVM / "bin/clang++",
            "-x",
            "cuda",
            "-std=c++17",
            "-O3",
            "--cuda-host-only",
            "--offload-arch=sm_89",
            f"--cuda-path={SDK}",
            "-nocudalib",
            "-Wno-unknown-cuda-version",
            "-isysroot",
            sdk,
            "-I",
            SDK / "include",
            "-I",
            SDK / "include/cccl",
            "-include",
            ROOT / "include/clang_launch.h",
            "-Xclang",
            "-fcuda-include-gpubinary",
            "-Xclang",
            fatbin,
            src,
            "-c",
            "-o",
            obj,
        ],
        check=True,
    )
    if not args.c:
        subprocess.run(
            [
                "xcrun",
                "clang++",
                obj,
                "-L",
                OUT,
                "-lcudart",
                "-lcublas",
                "-lcuda",
                "-Wl,-rpath,@loader_path",
                "-o",
                output,
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
