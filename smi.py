#!/usr/bin/env python3
"""Read live TinyGPU sensor data without pre-empting another GPU client."""

import argparse
import fcntl
import os
from pathlib import Path
import re
import sys
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from build import BUILD, MACUDA


TINYGPU = Path("/Applications/TinyGPU.app/Contents/MacOS/TinyGPU")
METRIC = re.compile(r"^\s*(gpu_temp_c|mem_temp_c|gpu_power_w|power_limit_w|graphics_mhz|memory_mhz|gpu_busy_pct|mem_busy_pct|throttle)\s+(.+?)\s*$")
TABLE_WIDTHS = (22, 10, 21, 10, 12)


def parse_sample(output):
    sample = {}
    for line in output.splitlines():
        match = METRIC.match(line)
        if match:
            sample[match.group(1)] = match.group(2)
    return sample


def formatted_sample(sample):
    temperature = f"{sample['gpu_temp_c']} C" if "gpu_temp_c" in sample else "N/A"
    power = (f"{sample['gpu_power_w']} W / {sample['power_limit_w']} W"
             if "gpu_power_w" in sample and "power_limit_w" in sample else "N/A")
    values = ("0 RTX 4080 (AD103)", temperature, power,
              f"{sample.get('gpu_busy_pct', 'N/A')} %", f"{sample.get('mem_busy_pct', 'N/A')} %")
    return "| " + " | ".join(f"{value:>{width}}" if index else f"{value:<{width}}"
                             for index, (value, width) in enumerate(zip(values, TABLE_WIDTHS))) + " |"


def render(sample):
    border = "+" + "+".join("-" * (width + 2) for width in TABLE_WIDTHS) + "+"
    inner_width = sum(TABLE_WIDTHS) + 3 * (len(TABLE_WIDTHS) - 1)
    print(border)
    print(f"| {'NVIDIA-SMI 1.0        Driver Version: macuda        CUDA Version: 13.0':<{inner_width}} |")
    print(border)
    headings = ("GPU Name", "Temp", "Power Usage", "GPU-Util", "Memory-Util")
    print("| " + " | ".join(f"{heading:<{width}}" for heading, width in zip(headings, TABLE_WIDTHS)) + " |")
    divisions = "+" + "+".join("-" * (width + 2) for width in TABLE_WIDTHS) + "+"
    print(divisions)
    print(formatted_sample(sample))
    print(border)
    print(f"| Fan N/A | Memory Usage N/A | Graphics Clock {sample.get('graphics_mhz', 'N/A')} MHz | "
          f"Memory Clock {sample.get('memory_mhz', 'N/A')} MHz | Throttle {sample.get('throttle', 'N/A')} |")
    print(flush=True)


def show_status(output):
    messages = [line.strip() for line in output.splitlines()
                if line.strip().startswith(("the last reading is", "the card is held", "nothing is publishing",
                                            "the published reading is timestamped", "the card is open but reports"))]
    print(messages[-1] if messages else "GPU telemetry is unavailable.")


def read_published_sample():
    sensor_path = os.environ.get("TINYNV_SENSOR_FILE")
    if sensor_path is None:
        sensor_path = str(Path(os.environ.get("TMPDIR", "/tmp")) / "tinynv-sensors")
    try:
        contents = Path(sensor_path).read_text()
    except OSError:
        return None, "no published sensor sample"
    sample = parse_sample(contents)
    match = re.search(r"^time\s+([\d.]+)$", contents, re.MULTILINE)
    if not match:
        return None, "the published sensor sample has no valid timestamp"
    age = time.time() - float(match.group(1))
    if age < -1 or age > 5:
        return None, f"the last sensor sample is {age:.0f} seconds old"
    return sample, None


def show_published_or_busy(reason):
    sample, stale_reason = read_published_sample()
    if sample:
        render(sample)
        return 0
    print(f"NVIDIA-SMI: GPU is busy; {stale_reason or reason}. No live reading is available.")
    return 0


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
    has_lock = lock.exists()
    try:
        host_lock = Path(tempfile.gettempdir()) / "nv_usb4.lock"
        with host_lock.open("a") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if has_lock:
                return show_published_or_busy("macuda holds the device")
            sample, _ = read_published_sample()
            if sample:
                render(sample)
                return 0
            if not TINYGPU.is_file():
                raise SystemExit(f"TinyGPU is missing at {TINYGPU}")
            preflight = subprocess.run(["sh", macuda / "tools" / "preflight.sh"],
                                       env=dict(os.environ, EGPU_GPU_DEVID="0x2704"),
                                       capture_output=True, text=True)
            if preflight.returncode:
                verdict = next((line for line in preflight.stdout.splitlines() if line.startswith("VERDICT:")),
                               "VERDICT: ABORT")
                reason = verdict.partition("[")[2].rstrip("]") or "device preflight refused access"
                print(f"NVIDIA-SMI: GPU access refused by macuda preflight ({reason}).")
                return preflight.returncode
            return read_live(executable, macuda, watch, interval)
    except BlockingIOError:
        return show_published_or_busy("another process holds the TinyGPU device lock")


def read_live(executable, macuda, watch, interval):
    def show_with_environment(env):
        watch_args = ["-w", "-n", str(interval)] if watch else []
        process = subprocess.Popen([executable, *watch_args], env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        output = []
        try:
            for line in process.stdout:
                if "\x1b[H\x1b[2J" in line:
                    if output:
                        sample = parse_sample("".join(output))
                        if sample:
                            print("\033[H\033[2J", end="", flush=True)
                            render(sample)
                        output.clear()
                output.append(line.replace("\x1b[H\x1b[2J", ""))
                if not watch:
                    continue
            sample = parse_sample("".join(output))
            if sample:
                render(sample)
            elif not watch:
                show_status("".join(output))
            return process.wait()
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    env = dict(os.environ, EGPU_ROOT=str(macuda))
    with tempfile.TemporaryDirectory(prefix="torch-tinygpu-smi-", dir="/tmp") as directory:
        socket = Path(directory) / "gpu.sock"
        server = subprocess.Popen([TINYGPU, "server", socket], stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 10
            while not socket.is_socket():
                if server.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("TinyGPU server did not start")
                time.sleep(0.05)
            env["TINYNV_SOCKET"] = str(socket)
            return show_with_environment(env)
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
