#!/usr/bin/env python3
"""Capture CPU-only Gemma chat fixtures from a pinned llama-server build."""

import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import tempfile
import time

MANIFEST = Path(__file__).resolve().parents[1] / "bench/gemma/models.tsv"
PROMPTS = (
    "What is 2 + 2? Answer with one number.",
    "Write one sentence about an orchid.",
)
BUILD = "build 12977, commit 1579b0254"


class LocalConnection(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=120)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(self.path))


def request(connection, endpoint, payload=None):
    method = "GET" if payload is None else "POST"
    connection.request(method, endpoint, json.dumps(payload) if payload is not None else None,
                       {"Content-Type": "application/json"})
    reply = connection.getresponse()
    if reply.status != 200:
        raise RuntimeError(f"{endpoint} returned {reply.status}: {reply.read().decode()}")
    return reply


def wait_ready(connection, server):
    deadline = time.monotonic() + 120
    while server.poll() is None and time.monotonic() < deadline:
        try:
            if json.load(request(connection, "/health"))["status"] == "ok":
                return
        except (OSError, RuntimeError, http.client.HTTPException):
            connection.close()
            time.sleep(0.05)
    raise RuntimeError("llama-server failed to become ready")


def generate(connection, message):
    messages = [{"role": "user", "content": message}]
    rendered = json.load(request(connection, "/apply-template", {"messages": messages}))["prompt"]
    ids = json.load(request(connection, "/tokenize", {
        "content": rendered, "add_special": True, "parse_special": True,
    }))["tokens"]
    start = time.monotonic()
    reply = request(connection, "/completion", {
        "prompt": ids, "temperature": 0, "n_predict": 24,
        "return_tokens": True, "cache_prompt": False, "stream": True,
    })

    generated, pieces = [], []
    first_ms = visible_ms = None
    final = None
    for line in reply:
        if not line.startswith(b"data: "):
            continue
        event = json.loads(line[6:])
        if event["tokens"] and first_ms is None:
            first_ms = (time.monotonic() - start) * 1000
        if event["content"] and visible_ms is None:
            visible_ms = (time.monotonic() - start) * 1000
        generated.extend(event["tokens"])
        pieces.append(event["content"])
        if event["stop"]:
            final = event
    if final is None or final["truncated"] or not generated or len(generated) != final["tokens_predicted"]:
        raise RuntimeError(f"Incomplete generation for {message!r}")
    if final["timings"]["cache_n"] != 0:
        raise RuntimeError("Unexpected prompt cache hit")
    return {
        "message": message, "rendered_prompt": rendered, "prompt_ids": ids,
        "generated_ids": generated, "text": "".join(pieces), "stop": final["stop_type"],
        "first_token_ms": round(first_ms, 2),
        "first_text_ms": round(visible_ms, 2) if visible_ms is not None else None,
        "timings": final["timings"],
    }


def process_peak_kib(pid):
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
    raise RuntimeError("VmHWM missing from Linux process status")


def run_model(executable, model, threads):
    with tempfile.TemporaryDirectory(prefix="gemma-oracle-") as temp:
        path = Path(temp) / "server.sock"
        connection = LocalConnection(path)
        with tempfile.TemporaryFile() as log:
            start = time.monotonic()
            server = subprocess.Popen([
                str(executable), "-m", str(model), "--host", str(path),
                "-ngl", "0", "-c", "512", "-np", "1", "-t", str(threads),
                "-tb", str(threads), "--fit", "off", "--no-ui",
                "--chat-template-kwargs", '{"enable_thinking":false}',
            ], stdout=log, stderr=log)
            try:
                wait_ready(connection, server)
                ready_ms = (time.monotonic() - start) * 1000
                cases = [generate(connection, prompt) for prompt in PROMPTS]
                return {"server_ready_ms": round(ready_ms, 2),
                        "peak_rss_kib": process_peak_kib(server.pid), "cases": cases}
            except Exception as error:
                log.seek(0)
                raise RuntimeError(log.read().decode(errors="replace")) from error
            finally:
                connection.close()
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model", choices=("270m", "1b", "e2b", "all"), default="all")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    executable = args.server.resolve(strict=True)
    version = subprocess.run([executable, "--version"], capture_output=True, text=True, check=True)
    if BUILD not in version.stdout + version.stderr:
        parser.error(f"expected llama-server {BUILD}")
    cpu = next((line.partition(":")[2].strip() for line in
                Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),
               platform.machine())
    report = {"build": BUILD, "cpu": cpu, "affinity_cpus": len(os.sched_getaffinity(0)),
              "threads": args.threads, "context": 512, "gpu_layers": 0,
              "models": [], "enable_thinking": False}
    for line in MANIFEST.read_text().splitlines():
        repository, revision, name, digest = line.split()
        if args.model != "all" and args.model not in name.lower().split("-"):
            continue
        model = (args.weights / name).resolve(strict=True)
        with model.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise RuntimeError(f"SHA-256 mismatch for {name}")
        report["models"].append({
            "file": name, "bytes": model.stat().st_size, "sha256": digest,
            "repository": repository, "revision": revision,
            **run_model(executable, model, args.threads),
        })
    if not report["models"]:
        raise RuntimeError("No matching model in the manifest")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
