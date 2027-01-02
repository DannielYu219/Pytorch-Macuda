"""Optional build-time only. Compile trials from the local kernel with nvcc 13 and CUTLASS headers."""

import os
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(__file__).resolve().parent
dest = root / "build/tune"
dest.mkdir(parents=True, exist_ok=True)
container = os.environ["NVCC_CONTAINER"]


def execute(*args, data=None):
    return subprocess.run(
        ["container", "exec", "-i", container, *args],
        input=data or b"",
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


tmp = execute("mktemp", "-d").decode().strip()
with subprocess.Popen(
    ["container", "exec", "-i", container, "tar", "xf", "-", "-C", tmp], stdin=subprocess.PIPE
) as cmd:
    with tarfile.open(fileobj=cmd.stdin, mode="w|") as tf:
        tf.add(root / "build/cuda-13/include", arcname="include")
    cmd.stdin.close()
    if cmd.wait():
        raise RuntimeError("header staging failed")


def variant(shape):
    m, n, stages, vec = shape
    key = f"{m}_{n}_{stages}_{vec}"
    source = (root.parent / "sm89_cutlass/src/gemm_int8_int32.cu").read_text()
    source = source.replace("LinearCombination<int32_t, 1,", f"LinearCombination<int32_t, {vec},")
    cmd = f"""set -e
cd {tmp}
cat > {key}.cu
/usr/local/cuda-13.0/bin/nvcc -std=c++17 --cubin -arch=sm_89 -O3 -Iinclude -Iinclude/cccl -I/tmp/cutlass_include -DBM={m} -DBN={n} -DSTAGES={stages} -Xptxas=-v {key}.cu -o {key}.cubin 2>{key}.log || {{ tail -20 {key}.log >&2; exit 1; }}
cat {key}.cubin"""
    blob = execute("sh", "-c", cmd, data=source.encode())
    if not blob.startswith(b"\x7fELF"):
        raise ValueError(key)
    (dest / f"{key}.cubin").write_bytes(blob)
    print(key, execute("tail", "-4", tmp + "/" + key + ".log").decode(), flush=True)


trials = [
    (128, 128, 4, 4),
    (128, 256, 3, 4),
    (256, 128, 3, 4),
    (128, 128, 5, 4),
    (128, 128, 3, 4),
    (128, 256, 4, 4),
    (256, 128, 4, 4),
    (128, 256, 3, 1),
]
try:
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(variant, trials))
finally:
    execute("sh", "-c", f"cd {tmp} && find . -depth -mindepth 1 -delete && cd / && rmdir {tmp}")
