#!/usr/bin/env python3
"""Measure launch, interactive inference and QEMU RSS for the Rust console."""

import argparse
import json
import queue
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path


def rss(pid):
    fields = Path(f"/proc/{pid}/status").read_text().splitlines()
    return int(next(line.split()[1] for line in fields if line.startswith("VmHWM:")))


def run(args, module, pmem, infer):
    command = [
        args.qemu, "-accel", "tcg", "-cpu", "qemu64", "-m",
        "512M,slots=2,maxmem=8G" if pmem else "512M", "-smp", "1",
        "-vga", "none" if args.headless else "std", "-display", "none", "-monitor", "none", "-qmp", "stdio",
        "-serial", "file:/dev/stderr", "-nic", "none", "-no-reboot",
        "-kernel", str(args.image.resolve()), "-initrd", str(module),
    ]
    if pmem:
        model, length = pmem
        command += [
            "-machine", "pc,nvdimm=on",
            "-object", f"memory-backend-file,id=weights,mem-path={model},size={length},readonly=on",
            "-device", "nvdimm,memdev=weights,unarmed=on", "-append", "model=nvdimm",
        ]
    start = time.monotonic()
    guest = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True)
    serial = queue.Queue()

    def read_serial():
        for line in guest.stderr:
            serial.put((time.monotonic(), line.strip()))
        serial.put((time.monotonic(), None))

    threading.Thread(target=read_serial, daemon=True).start()
    observed = []

    def event(deadline):
        try:
            stamp, line = serial.get(timeout=max(0, deadline - time.monotonic()))
        except queue.Empty as error:
            raise RuntimeError(f"serial timeout: {observed}") from error
        if line is None:
            raise RuntimeError(f"QEMU closed serial: {observed}")
        observed.append(line)
        return stamp, line

    def qmp(name, **arguments):
        guest.stdin.write(json.dumps({"execute": name, "arguments": arguments}) + "\n")
        guest.stdin.flush()
        while True:
            line = guest.stdout.readline()
            if not line:
                raise RuntimeError("QMP disconnected")
            reply = json.loads(line)
            if "event" not in reply and "QMP" not in reply:
                if "return" not in reply:
                    raise RuntimeError(reply)
                return

    def send_key(key, shift=False):
        keys = ["shift", key] if shift else [key]
        qmp("send-key", keys=[{"type": "qcode", "data": item} for item in keys],
            **{"hold-time": 40})

    try:
        entry = None
        marker = "Gemma model_ready_tsc_ticks " if args.headless else "console ready"
        stage = "model_ready" if args.headless else "keyboard"
        while True:
            when, line = event(start + 60)
            if line == "P2 boot":
                entry = when
            if line.startswith(marker) and entry is not None:
                break
        result = {
            "launch_to_entry_ms": (entry - start) * 1000,
            f"entry_to_{stage}_ms": (when - entry) * 1000,
            f"launch_to_{stage}_ms": (when - start) * 1000,
            "boot_peak_qemu_rss_kib": rss(guest.pid),
        }
        if not infer:
            return result

        qmp("qmp_capabilities")
        for char in args.prompt:
            key = {" ": "spc", ".": "dot", "?": "slash", "+": "equal"}.get(char, char.lower())
            send_key(key, shift=char.isupper() or char in "?+")
            time.sleep(0.10)
        submit = time.monotonic()
        send_key("ret")
        tokens = []
        prefill = None
        heap_bytes = None
        finish = None
        while len(tokens) < args.tokens:
            when, line = event(submit + args.timeout)
            if line.startswith("console heap bytes "):
                heap_bytes = int(line.split()[-1])
            elif line == "console prefill started":
                prefill = when
                if args.setup_only:
                    return {**result, "prompt": args.prompt, "heap_bytes": heap_bytes,
                            "submit_to_prefill_ms": (prefill - submit) * 1000}
            elif line.startswith("console chat token "):
                tokens.append({"id": int(line.split()[-1]), "since_submit_ms": (when - submit) * 1000})
                print(json.dumps({"model": str(args.model), "token": tokens[-1]}), flush=True)
            elif line.startswith("console chat finished "):
                finish = line
                if not line.startswith("console chat finished Ok("):
                    raise RuntimeError(finish)
                break
        if not tokens or prefill is None:
            raise RuntimeError(f"No visible Gemma output: {observed}")
        first = tokens[0]["since_submit_ms"]
        span = tokens[-1]["since_submit_ms"] - first
        result.update(
            prompt=args.prompt, submit_to_prefill_ms=(prefill - submit) * 1000,
            submit_to_first_token_ms=first, decode_tokens_per_second=(len(tokens) - 1) * 1000 / span
            if span > 0 else None, visible_tokens=tokens, finish=finish or "sample limit",
            inference_peak_qemu_rss_kib=rss(guest.pid), heap_bytes=heap_bytes,
        )
        return result
    finally:
        guest.terminate()
        try:
            guest.wait(timeout=5)
        except subprocess.TimeoutExpired:
            guest.kill()
            guest.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--qemu", default="qemu-system-x86_64")
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--padded-backing", type=Path,
                   help="read-only file with the model followed by zero padding to a 4 KiB boundary")
    p.add_argument("--logical-bytes", type=int, help="unaligned model length for a padded backing")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--boots", type=int, default=5)
    p.add_argument("--prompt", default="story")
    p.add_argument("--tokens", type=int, default=4)
    p.add_argument("--timeout", type=int, default=1200)
    p.add_argument("--boot-only", action="store_true")
    p.add_argument("--setup-only", action="store_true", help="stop after first-prompt setup")
    p.add_argument("--headless", action="store_true", help="wait for the headless model-ready marker")
    p.add_argument("--comparison-image", type=Path, help="alternate paired boots with this image")
    args = p.parse_args()
    if args.boots < 1 or not 1 <= args.tokens <= 16 or args.timeout <= 0:
        p.error("use positive boots and timeout and 1–16 output tokens")
    if not args.prompt or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .?+" for c in args.prompt):
        p.error("the prompt must use ASCII letters, digits, spaces, periods, question marks or plus signs")
    if (args.padded_backing is None) != (args.logical_bytes is None):
        p.error("the padded backing and its logical length are required together")
    if (args.comparison_image or args.headless) and not args.boot_only:
        p.error("--comparison-image and --headless require --boot-only")
    with tempfile.TemporaryDirectory() as temp:
        module = args.model.resolve(strict=True)
        pmem = None
        if args.padded_backing:
            size = args.logical_bytes
            padded = args.padded_backing.resolve(strict=True)
            aligned = (size + 4095) & ~4095
            if size <= 0 or padded.stat().st_size != aligned:
                p.error("incorrect padded backing size")
            with padded.open("rb") as file:
                file.seek(size)
                if any(file.read()):
                    p.error("backing padding must be zero")
            module = Path(temp) / "descriptor"
            module.write_bytes(struct.pack("<8sQQ", b"MFLPMEM1", 1 << 32, size))
            pmem = padded, aligned

        report = {"model": args.model.name, "image": args.image.name,
                  "image_bytes": args.image.stat().st_size,
                  "qemu": subprocess.check_output([args.qemu, "--version"], text=True).splitlines()[0],
                  "vcpus": 1, "guest_ram_mib": 512, "boot_samples": []}
        image = args.image
        compare = args.comparison_image
        if compare:
            report["comparison"] = {
                "image": compare.name, "image_bytes": compare.stat().st_size,
                "boot_samples": [],
            }
        primary = report["boot_samples"]
        secondary = report["comparison"]["boot_samples"] if compare else []
        pairs = [(image, primary), (compare, secondary)] if compare else [(image, primary)]
        for index in range(args.boots):
            for candidate, samples in (pairs if index % 2 == 0 else reversed(pairs)):
                args.image = candidate
                samples.append(run(args, module, pmem, False))
        args.image = image
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        if not args.boot_only:
            report["inference"] = run(args, module, pmem, True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
