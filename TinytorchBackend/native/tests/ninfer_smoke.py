import argparse
import json
import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("server", type=Path)
parser.add_argument("model", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--spec", default="dflash2")
parser.add_argument("--kv", default="bf16")
parser.add_argument("--draft-tokens", default="7")
parser.add_argument("--port", type=int, default=18743)
parser.add_argument("--device-profile", default="off")
parser.add_argument("--ready-timeout", type=int, default=150)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
url = f"http://127.0.0.1:{args.port}"
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(path, data=None, timeout=90):
    req = urllib.request.Request(
        url + path,
        None if data is None else json.dumps(data).encode(),
        {"Content-Type": "application/json"},
    )
    with http.open(req, timeout=timeout) as response:
        return json.load(response)


def benchmark():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
    command = [
        str(args.server),
        str(args.model),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--model-id",
        "muse-glimmer",
        "--max-context",
        "4096",
        "--kv-capacity",
        "4096",
        "--max-concurrency",
        "1",
        "--prefill-chunk",
        "2048",
        "--kv-dtype",
        args.kv,
        "--embedding-residency",
        "device",
        "--spec",
        args.spec,
        "--no-cuda-graph",
        "--no-prefix-reuse",
        "--device-profile",
        args.device_profile,
        "--device-profile-path",
        str(args.output / "routes.json"),
    ]
    if args.spec == "dflash2":
        command += [
            "--draft-tokens",
            args.draft_tokens,
            "--draft-min-p",
            "0",
            "--lookup-ngram",
            "8",
            "--lookup-draft-tokens",
            "15",
            "--ngram-draft-tokens",
            "0",
        ]
    (args.output / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    failed_requests = 0
    with (args.output / "server.log").open("w") as log:
        env = dict(os.environ)
        env.setdefault("NINFER_MUSE_MLP_ROWS", "2048")
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + args.ready_timeout
            while time.monotonic() < deadline and server.poll() is None:
                try:
                    request("/health", timeout=2)
                    models = request("/v1/models", timeout=2)
                    print("Models:", models["data"][0]["id"], flush=True)
                    break
                except (OSError, urllib.error.URLError):
                    time.sleep(0.5)
            else:
                raise SystemExit(f"Ninfer launch failed ({server.poll()}), see {log.name}")
            prompts = [
                ("warmup", "Write four bullet points about the CPU cache.", 32),
                (
                    "short",
                    "Write a clear tutorial about building software for heterogeneous devices. Use headings and detailed examples.",
                    128,
                ),
                (
                    "prefill",
                    "Use this reference to write a detailed technical overview.\n"
                    + (
                        "A GPU executes many threads using warps. Its memory hierarchy includes registers, shared memory, caches, and device memory. "
                        "Data transfer and synchronization affect overall throughput. The benchmark should measure realistic workloads and steady-state performance.\n"
                        * 34
                    ),
                    128,
                ),
            ]
            for title, prompt, tokens in prompts:
                try:
                    result = request(
                        "/v1/chat/completions",
                        {
                            "model": "muse-glimmer",
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0,
                            "max_tokens": tokens,
                        },
                    )
                except urllib.error.HTTPError as exc:
                    message = exc.read().decode()
                    (args.output / (title + ".error.json")).write_text(message + "\n")
                    print(title, exc.code, message, flush=True)
                    failed_requests += 1
                    continue
                (args.output / (title + ".json")).write_text(json.dumps(result, indent=2) + "\n")
                assert result["usage"]["completion_tokens"] > 0
                print(
                    title,
                    json.dumps(
                        {
                            "usage": result["usage"],
                            "timings": result.get("timings"),
                            "finish": result["choices"][0]["finish_reason"],
                        }
                    ),
                    flush=True,
                )
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGTERM)
                try:
                    server.wait(timeout=18)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()

    if failed_requests:
        raise SystemExit(f"{failed_requests} Ninfer request(s) failed")


if __name__ == "__main__":
    benchmark()
