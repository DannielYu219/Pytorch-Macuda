#!/usr/bin/env python3
"""Read live TinyGPU sensor data without pre-empting another GPU client."""

import argparse
import fcntl
import math
import os
from pathlib import Path
import re
import sys
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from build import BUILD, MACUDA, SMI_MEMORY_STATE


TINYGPU = Path("/Applications/TinyGPU.app/Contents/MacOS/TinyGPU")
METRIC = re.compile(r"^\s*(gpu_temp_c|mem_temp_c|gpu_power_w|power_limit_w|graphics_mhz|memory_mhz|"
                    r"gpu_busy_pct|mem_busy_pct|throttle|vram_used_bytes|vram_total_bytes|client_vram_bytes|pid)"
                    r"\s+(.+?)\s*$")
TABLE_WIDTHS = (22, 7, 19, 23, 8, 10)
MIB = 1024 ** 2


def parse_sample(output):
    sample = {}
    for line in output.splitlines():
        match = METRIC.match(line)
        if match:
            sample[match.group(1)] = match.group(2)
    return sample


def byte_count(sample, key):
    value = sample.get(key, "")
    return int(value) if re.fullmatch(r"[0-9]{1,20}", value) else None


def mib(value):
    if value is None:
        return "N/A"
    return "<1 MiB" if 0 < value < MIB else f"{value // MIB} MiB"


def metric(sample, key, unit):
    return f"{sample[key]} {unit}" if key in sample else "N/A"


def formatted_sample(sample):
    temperature = f"{sample['gpu_temp_c']} C" if "gpu_temp_c" in sample else "N/A"
    power = (f"{sample['gpu_power_w']} W / {sample['power_limit_w']} W"
             if "gpu_power_w" in sample and "power_limit_w" in sample else "N/A")
    used, total = (byte_count(sample, key) for key in ("vram_used_bytes", "vram_total_bytes"))
    memory = f"{mib(used)} / {mib(total)}" if used is not None and total and used <= total else "N/A"
    values = ("0 RTX 4080 (AD103)", temperature, power, memory,
              metric(sample, "gpu_busy_pct", "%"), metric(sample, "mem_busy_pct", "%"))
    return "| " + " | ".join(f"{value:>{width}}" if index else f"{value:<{width}}"
                             for index, (value, width) in enumerate(zip(values, TABLE_WIDTHS))) + " |"


def process_name(pid):
    if not pid or pid > 2**31 - 1:
        return None
    result = subprocess.run(["/bin/ps", "-p", str(pid), "-o", "state=", "-o", "comm="],
                            capture_output=True, text=True)
    fields = result.stdout.strip().split(maxsplit=1)
    if result.returncode == 0 and len(fields) == 2 and not fields[0].startswith("Z"):
        return Path(fields[1]).name
    return None


def render(sample, *, idle=False):
    border = "+" + "+".join("-" * (width + 2) for width in TABLE_WIDTHS) + "+"
    inner_width = sum(TABLE_WIDTHS) + 3 * (len(TABLE_WIDTHS) - 1)
    print(border)
    print(f"| {'NVIDIA-SMI 1.0        Driver Version: macuda        CUDA Version: 13.0':<{inner_width}} |")
    print(border)
    headings = ("GPU Name", "Temp", "Power Usage", "Memory-Usage", "GPU-Util", "Memory-IO%")
    print("| " + " | ".join(f"{heading:<{width}}" for heading, width in zip(headings, TABLE_WIDTHS)) + " |")
    print(border)
    print(formatted_sample(sample))
    print(border)
    print(f"Graphics Clock {metric(sample, 'graphics_mhz', 'MHz')} | "
          f"Memory Clock {metric(sample, 'memory_mhz', 'MHz')} | Throttle {sample.get('throttle', 'N/A')}")
    print("\nProcesses")
    pid = byte_count(sample, "pid")
    name = process_name(pid)
    if name:
        print(f"{'GPU':>3}  {'PID':>8}  {'Process name (macOS)':<32}  {'GPU Memory':>12}")
        print(f"{0:>3}  {pid:>8}  {name:<32}  {mib(byte_count(sample, 'client_vram_bytes')):>12}")
    else:
        print("No running GPU client" if idle else "GPU process information unavailable")
    print(flush=True)


def read_published_sample():
    try:
        memory = parse_sample(SMI_MEMORY_STATE.read_text())
    except OSError:
        memory = {}
    if not process_name(byte_count(memory, "pid")):
        memory = {}

    sensor_path = os.environ.get("TINYNV_SENSOR_FILE", str(Path(tempfile.gettempdir()) / "tinynv-sensors"))
    if not sensor_path:
        return memory, "sensor publication is disabled"
    try:
        contents = Path(sensor_path).read_text()
    except OSError:
        return memory, "no published sensor sample"
    sample = parse_sample(contents)
    match = re.search(r"^time[ \t]+(\d+(?:\.\d+)?)$", contents, re.MULTILINE)
    if not match:
        return memory, "the published sensor sample has no valid timestamp"
    age = time.time() - float(match.group(1))
    if age < -1 or age > 5:
        return memory, f"the last sensor sample is {age:.0f} seconds old"
    if memory and sample.get("pid") != memory.get("pid"):
        return memory, "no matching sensor sample for the current session"
    if not memory and not process_name(byte_count(sample, "pid")):
        return {}, "the last publisher has exited"
    return sample | memory, None


def show_published_or_busy(reason):
    sample, stale_reason = read_published_sample()
    if sample:
        render(sample)
        return 0
    print(f"NVIDIA-SMI: GPU is busy; {stale_reason or reason}. No live reading is available.")
    return 0


def watch_published(interval):
    try:
        while True:
            sample, reason = read_published_sample()
            if sys.stdout.isatty():
                print("\033[H\033[2J", end="")
            if sample:
                render(sample)
            else:
                print(f"NVIDIA-SMI: waiting for a running GPU client ({reason}).", flush=True)
            time.sleep(interval)
    except KeyboardInterrupt:
        return 0


def main(watch=None, interval=None):
    parser = argparse.ArgumentParser(description="Read RTX 4080 sensors through TinyGPU and macuda.")
    parser.add_argument("-w", "--watch", action="store_true", help="refresh telemetry published by a running GPU client")
    parser.add_argument("-n", "--interval", type=float, default=1.0, metavar="SECONDS")
    if watch is None and interval is None:
        args = parser.parse_args()
        watch, interval = args.watch, args.interval
    if not math.isfinite(interval) or interval <= 0:
        parser.error("-n must be a finite number greater than zero")
    if watch:
        return watch_published(interval)

    executable = BUILD / "macuda-smi-probe"
    macuda = Path(os.environ.get("MACUDA_SHARED_ROOT", os.environ.get("EGPU_ROOT", MACUDA)))
    lock = Path(os.environ.get("GPU_LOCK") or macuda / ".gpu-lock")
    try:
        host_lock = Path(tempfile.gettempdir()) / "nv_usb4.lock"
        with host_lock.open("a") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if lock.exists():
                return show_published_or_busy("macuda holds the device")
            sample, _ = read_published_sample()
            if sample:
                render(sample)
                return 0
            if not executable.is_file():
                raise SystemExit("Sensor utility is not built. Run python3 run.py bootstrap.")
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
            return read_live(executable)
    except BlockingIOError:
        return show_published_or_busy("another process holds the TinyGPU device lock")


def read_live(executable):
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
            env = dict(os.environ, TINYNV_SOCKET=str(socket))
            result = subprocess.run([executable], env=env, capture_output=True, text=True)
            if result.returncode:
                message = next((line for line in reversed(result.stderr.splitlines())
                                if line.startswith("Device ")), "GPU telemetry is unavailable.")
                print(message)
                return result.returncode
            render(parse_sample(result.stdout), idle=True)
            return 0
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
