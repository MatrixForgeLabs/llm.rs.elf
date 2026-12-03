#!/usr/bin/env python3
"""Measure model and keyboard readiness in paired QEMU boots."""

import argparse
import hashlib
import json
import os
import selectors
import statistics
import struct
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests/fixtures/tiny-llama.zappm"
MARKERS = {
    b"P2 model_ready_tsc_ticks ": "model_ready",
    b"P2 first_token_tsc_ticks ": "first_token",
    b"P2 complete": "self_test_complete",
    b"console ready": "keyboard_ready",
}


def sample(command, stop, timeout):
    times = {}
    start = time.perf_counter_ns()
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          stdin=subprocess.DEVNULL) as guest, selectors.DefaultSelector() as sel:
        sel.register(guest.stdout, selectors.EVENT_READ)
        pending = b""
        try:
            while sel.select(max(0, timeout - (time.perf_counter_ns() - start) / 1e9)):
                data = os.read(guest.stdout.fileno(), 4096)
                arrival = (time.perf_counter_ns() - start) / 1e6
                if not data:
                    break
                *lines, pending = (pending + data).split(b"\n")
                for line in lines:
                    if line.startswith((b"P2 error", b"P2 panic", b"P2 exception", b"console unavailable")):
                        raise RuntimeError(line.decode())
                    for marker, key in MARKERS.items():
                        if line.startswith(marker):
                            times[key] = arrival
                    if stop in times:
                        return times
            raise RuntimeError(f"No {stop} marker. Observed {times!r}")
        finally:
            guest.terminate()
            try:
                guest.wait(timeout=3)
            except subprocess.TimeoutExpired:
                guest.kill()
                guest.wait()


def stats(values):
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("headless", type=Path)
    parser.add_argument("graphical", type=Path)
    parser.add_argument("--full-model", type=Path)
    parser.add_argument("--qemu", default="qemu-system-x86_64")
    parser.add_argument("--firmware-dir", type=Path)
    args = parser.parse_args()
    images = {name: getattr(args, name).resolve(strict=True)
              for name in ("headless", "graphical")}
    base = [
        args.qemu, "-accel", "tcg", "-cpu", "qemu64", "-vga", "std", "-smp", "1",
        "-display", "none", "-serial", "stdio", "-monitor", "none", "-nic", "none", "-no-reboot",
    ]
    if args.firmware_dir:
        base += ["-L", str(args.firmware_dir)]
    with tempfile.TemporaryDirectory() as directory:
        if args.full_model:
            weights = args.full_model.resolve(strict=True)
            size = weights.stat().st_size
            with weights.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            if size != 2684620800 or digest != "26aa8cdfbf9337be7cd187ce3044d05b6a0346519ef0736496c5062111dd6511":
                parser.error("expected the pinned MiniCPM5-2B model")
            descriptor = Path(directory) / "model.pmem"
            descriptor.write_bytes(struct.pack("<8sQQ", b"MFLPMEM1", 1 << 32, size))
            base += [
                "-machine", "pc,nvdimm=on", "-m", "3G,slots=2,maxmem=8G",
                "-object", f"memory-backend-file,id=zmodel,mem-path={weights},size={size},readonly=on",
                "-device", "nvdimm,id=nv1,memdev=zmodel,unarmed=on",
                "-append", "model=nvdimm", "-initrd", str(descriptor),
            ]
        else:
            digest = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
            base += ["-m", "128M", "-initrd", str(FIXTURE)]
        commands = {key: [*base, "-kernel", str(path)] for key, path in images.items()}
        # All paired runs terminate at the same early marker.
        for command in commands.values():
            sample(command, "model_ready", 20)
        pairs = []
        for i in range(10):
            order = ("headless", "graphical") if i % 2 == 0 else ("graphical", "headless")
            pairs.append({key: sample(commands[key], "model_ready", 20) for key in order})
        runs = [sample(commands["graphical"], "keyboard_ready", 360 if args.full_model else 20)
                for _ in range(10)]
    if any("first_token" in run or "self_test_complete" in run for run in runs):
        raise RuntimeError("inference ran before keyboard readiness")
    print(json.dumps({
        "qemu": subprocess.check_output([args.qemu, "--version"], text=True).splitlines()[0],
        "weights_sha256": digest, "commands": commands,
        "images": {key: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                   for key, p in images.items()},
        "paired_model_ready_ms": pairs, "graphical_complete_ms": runs,
        "paired_summary_ms": {key: stats([pair[key]["model_ready"] for pair in pairs])
                              for key in images},
        "graphical_summary_ms": {key: stats([run[key] for run in runs]) for key in runs[0]},
        "model_to_keyboard_ms": stats([run["keyboard_ready"] - run["model_ready"] for run in runs]),
    }, indent=2))


if __name__ == "__main__":
    main()
