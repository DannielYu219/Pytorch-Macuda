#!/usr/bin/env python3
"""Read live TinyGPU sensor data without pre-empting another GPU client."""

import argparse
import fcntl
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from build import BUILD, MACUDA


TINYGPU = Path("/Applications/TinyGPU.app/Contents/MacOS/TinyGPU")


def main(watch=None, interval=None):
    parser = argparse.ArgumentParser(description="Read RTX 4080 sensors through TinyGPU and macuda.")
    parser.add_argument("-w", "--watch", action="store_true")
    parser.add_argument("-n", type=float, default=1.0, metavar="SECONDS")
    if watch is None and interval is None:
        args = parser.parse_args()
        watch, interval = args.watch, args.n
    if interval <= 0:
        parser.error("-n must be greater than zero")

    executable = BUILD / "tinynv-smi"
    if not executable.is_file():
        raise SystemExit("Sensor utility is not built. Run python3 run.py bootstrap.")
    # The native utility reads a fresh published sensor sample before attempting
    # a direct read. With a macuda session lock, let it print that sample or a
    # busy message without touching the one-client TinyGPU broker.
    macuda = Path(os.environ.get("MACUDA_SHARED_ROOT", os.environ.get("EGPU_ROOT", MACUDA)))
    lock = macuda / ".gpu-lock"
    if lock.exists():
        watch_args = ["-w", "-n", str(interval)] if watch else []
        return subprocess.run([executable, *watch_args],
                              env=dict(os.environ, EGPU_ROOT=str(macuda))).returncode
    if not TINYGPU.is_file():
        raise SystemExit(f"TinyGPU is missing at {TINYGPU}")

    with tempfile.TemporaryDirectory(prefix="torch-tinygpu-smi-", dir="/tmp") as directory:
        socket = Path(directory) / "gpu.sock"
        server = subprocess.Popen([TINYGPU, "server", socket])
        try:
            deadline = time.monotonic() + 10
            while not socket.is_socket():
                if server.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("TinyGPU server did not start")
                time.sleep(0.05)
            env = dict(os.environ, EGPU_ROOT=str(macuda), TINYNV_SOCKET=str(socket))
            watch_args = ["-w", "-n", str(interval)] if watch else []
            return subprocess.run([executable, *watch_args],
                                  env=env).returncode
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    raise SystemExit(main())
