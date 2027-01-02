#!/usr/bin/env python3
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import tempfile
import time

from build import BUILD, MACUDA, ROOT, SMI_MEMORY_STATE, bootstrap, compile_bridge

IMAGE = "docker.io/library/python@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76"
VOLUME = "torch-macuda-cu130"
TINYGPU = Path("/Applications/TinyGPU.app/Contents/MacOS/TinyGPU")
RUNTIME_BIN = Path(__file__).resolve().parents[1] / "bin"


def container(*args):
    return ["container", "run", "--rm", "--platform", "linux/arm64", *args]


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def wait_for_socket(process, socket, timeout):
    deadline = time.monotonic() + timeout
    while not socket.is_socket():
        if process.poll() is not None or time.monotonic() >= deadline:
            raise RuntimeError(f"{process.args[0]} did not open {socket}")
        time.sleep(0.05)


def run_guest(command, *, tinygpu_socket=None, with_torch=True):
    with tempfile.TemporaryDirectory(prefix="torch-macuda-", dir="/tmp") as directory:
        socket = Path(directory) / "rpc.sock"
        host_env = {k: v for k, v in os.environ.items() if not k.startswith("TINYNV_")}
        host_env.pop("TINYNV_PCI", None)
        host_env.pop("TINYNV_SOCKET", None)
        host_env.pop("MACUDA_SMI_MEMORY_FILE", None)
        if tinygpu_socket is not None:
            host_env["TINYNV_SOCKET"] = str(tinygpu_socket)
            host_env["MACUDA_SMI_MEMORY_FILE"] = str(SMI_MEMORY_STATE)
            host_env.setdefault("TINYNV_CHAIN_DEPTH", "64")
            host_env.setdefault("TINYNV_ARENA_DMA", "0")
            host_env.setdefault("TINYNV_INLINE_UPLOAD", "0")
        driver = subprocess.Popen([RUNTIME_BIN / "macuda-driverd", socket], env=host_env)
        try:
            wait_for_socket(driver, socket, 20)
            guest_env = dict(os.environ, SSH_AUTH_SOCK=str(socket))
            volume = ["--mount", f"type=volume,source={VOLUME},target=/venv"] if with_torch else []
            result = subprocess.run(
                container(
                    "--ssh",
                    "--mount", f"type=bind,source={RUNTIME_BIN},target=/macuda,readonly",
                    "--mount", f"type=bind,source={ROOT},target=/work,readonly",
                    *volume,
                    "--workdir", "/work",
                    IMAGE, "sh", "-ec",
                    'export MACUDA_RPC_UNIX="${SSH_AUTH_SOCK:?missing forwarded socket}"; '
                    'unset SSH_AUTH_SOCK; export LD_LIBRARY_PATH=/macuda; '
                    'export LD_PRELOAD=/macuda/libmacuda-runtime.so; '
                    'export PATH="/venv/bin:$PATH"; exec "$@"',
                    "torch-macuda", *command,
                ),
                env=guest_env,
            )
            try:
                driver.wait(timeout=15)
            except subprocess.TimeoutExpired:
                if result.returncode == 0:
                    raise RuntimeError("the CUDA client did not close the macuda driver session") from None
            return result.returncode or driver.returncode or 0
        finally:
            stop(driver)


def run_hardware(macuda, command, *, with_torch=True):
    if not TINYGPU.is_file():
        raise RuntimeError(f"TinyGPU is missing at {TINYGPU}")
    with (Path(tempfile.gettempdir()) / "nv_usb4.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        SMI_MEMORY_STATE.unlink(missing_ok=True)
        with tempfile.TemporaryDirectory(prefix="torch-tinygpu-", dir="/tmp") as directory:
            # Use a per-run observation while preserving the original macuda checkout's device records.
            preflight_env = dict(os.environ, DART_STALE=str(Path(directory) / "dart-stale"),
                                 DEXT_SEEN=str(Path(directory) / "dext-seen"), EGPU_GPU_DEVID="0x2704")
            health = subprocess.run(["sh", macuda / "tools" / "preflight.sh"], env=preflight_env)
            if health.returncode:
                return health.returncode
            socket = Path(directory) / "gpu.sock"
            tinygpu = subprocess.Popen([TINYGPU, "server", socket])
            try:
                wait_for_socket(tinygpu, socket, 10)
                return run_guest(command, tinygpu_socket=socket, with_torch=with_torch)
            finally:
                try:
                    stop(tinygpu)
                finally:
                    SMI_MEMORY_STATE.unlink(missing_ok=True)


def install(wheelhouse):
    volumes = subprocess.check_output(["container", "volume", "list"], text=True)
    if not any(line.split()[0] == VOLUME for line in volumes.splitlines() if line.split()):
        subprocess.run(["container", "volume", "create", VOLUME], check=True)
    mount = []
    package_source = ["--index-url", "https://download.pytorch.org/whl/cu130",
                      "--extra-index-url", "https://pypi.org/simple",
                      "--extra-index-url", "https://pypi.nvidia.com"]
    if wheelhouse is not None:
        mount = ["--mount", f"type=bind,source={wheelhouse.resolve()},target=/wheels,readonly"]
        package_source = ["--no-index", "--find-links", "/wheels"]
    subprocess.run(container(
        "--cpus", "4", "--memory", "6g",
        "--mount", f"type=volume,source={VOLUME},target=/venv",
        "--mount", f"type=bind,source={ROOT},target=/work,readonly",
        *mount,
        IMAGE, "sh", "-ec",
        'python -m venv /venv; exec /venv/bin/pip install --disable-pip-version-check '
        '--no-cache-dir --progress-bar off --only-binary=:all: --require-hashes '
        '-r /work/requirements-linux-arm64.lock "$@"',
        "torch-macuda", *package_source,
    ), check=True)


def main():
    parser = argparse.ArgumentParser(description="Run Linux ARM64 PyTorch through macuda on this Mac.")
    parser.add_argument("--macuda", type=Path, default=MACUDA, help="use an existing macuda source checkout")
    subparsers = parser.add_subparsers(dest="mode", required=True)
    subparsers.add_parser("bootstrap", help="fetch and build the pinned macuda and CUDA dependencies")
    installer = subparsers.add_parser("install", help="install the pinned CUDA PyTorch wheel in a Linux container volume")
    installer.add_argument("--wheelhouse", type=Path, help="install only from this directory of Linux ARM64 wheels")
    subparsers.add_parser("driver", help="check the CUDA Driver and Runtime APIs with the macuda null device")
    subparsers.add_parser("gpu-driver", help="test allocation and transfer on the RTX 4080 without PyTorch")
    smi_parser = subparsers.add_parser("smi", help="show live or freshly published RTX 4080 telemetry")
    smi_parser.add_argument("-w", "--watch", action="store_true")
    smi_parser.add_argument("-n", "--interval", type=float, default=1.0, metavar="SECONDS")
    for mode, help_text in (
        ("offline", "verify the CUDA PyTorch installation against the macuda null device"),
        ("gpu", "run a CUDA PyTorch command on the RTX 4080"),
    ):
        subparsers.add_parser(mode, help=help_text).add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    macuda = args.macuda.resolve()
    if args.mode == "bootstrap":
        bootstrap(macuda)
        return 0
    if args.mode == "install":
        install(args.wheelhouse)
        return 0
    if args.mode == "smi":
        import smi

        return smi.main(args.watch, args.interval)
    compile_bridge(macuda)
    if args.mode == "driver":
        return run_guest(["python", "/work/probe.py", "driver"], with_torch=False)
    if args.mode == "gpu-driver":
        return run_hardware(macuda, ["python", "/work/probe.py", "gpu-driver"], with_torch=False)
    command = args.command or ["/venv/bin/python", "/work/probe.py", args.mode]
    if command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("expected a command after --")
    if args.mode == "gpu":
        return run_hardware(macuda, command)
    return run_guest(command)


if __name__ == "__main__":
    raise SystemExit(main())
