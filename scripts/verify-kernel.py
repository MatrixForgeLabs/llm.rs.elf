#!/usr/bin/env python3
"""Compare Multiboot guest serial records with the checked-in and hosted fixture."""

import argparse
import hashlib
import json
import os
import re
import selectors
import struct
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests/fixtures/tiny-llama.zappm"
TERMINAL = re.compile(rb"^P2 (?:complete|error [^\r\n]+|panic[^\r\n]*|exception)\r?\n", re.M)


def run_guest(base, module, timeout=20):
    cmd = [*base]
    if module is not None:
        cmd += ["-initrd", str(module)]
    output = bytearray()
    deadline = time.monotonic() + timeout
    with subprocess.Popen(
        cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    ) as guest, selectors.DefaultSelector() as selector:
        selector.register(guest.stdout, selectors.EVENT_READ)
        try:
            while not TERMINAL.search(output):
                if not selector.select(max(0, deadline - time.monotonic())):
                    break
                data = os.read(guest.stdout.fileno(), 4096)
                if not data:
                    break
                output.extend(data)
        finally:
            if guest.poll() is None:
                guest.terminate()
                try:
                    guest.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    guest.kill()
                    guest.wait()
    serial = output.decode("utf-8", errors="replace")
    print(serial, end="", flush=True)
    if not TERMINAL.search(output):
        raise SystemExit("guest reached no terminal serial marker")
    return serial.splitlines()


def verify_exception(base, serial_file):
    # QMP uses stdin/stdout so this test needs no listening socket.
    cmd = base.copy()
    cmd[cmd.index("-serial") + 1] = f"file:{serial_file}"
    cmd += ["-initrd", str(FIXTURE), "-qmp", "stdio"]

    def wait_for(marker):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and guest.poll() is None:
            try:
                serial = serial_file.read_bytes()
            except FileNotFoundError:
                serial = b""
            if marker in serial.splitlines():
                return serial
            time.sleep(0.02)
        raise SystemExit(f"missing guest marker {marker!r}")

    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as guest:
        try:
            wait_for(b"P2 complete")
            commands = b"".join(
                json.dumps({"execute": command}).encode() + b"\n"
                for command in ("qmp_capabilities", "inject-nmi")
            )
            guest.stdin.write(commands)
            guest.stdin.flush()
            serial = wait_for(b"P2 exception")
        finally:
            guest.kill()
            responses, _ = guest.communicate()
    replies = [json.loads(line) for line in responses.splitlines()]
    if sum("return" in reply for reply in replies) != 2:
        raise SystemExit(f"QMP did not acknowledge both commands: {replies}")
    print(serial.decode(), end="", flush=True)


def require(lines, condition, message):
    if not condition(lines):
        raise SystemExit(message)


def verify_full_model(base, runner, model, timeout):
    size = 2_684_620_800
    expected_hash = "26aa8cdfbf9337be7cd187ce3044d05b6a0346519ef0736496c5062111dd6511"
    model = model.resolve(strict=True)
    if "," in str(model) or model.stat().st_size != size:
        raise SystemExit("expected the pinned NVDIMM file size and a path without commas")
    with model.open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    if digest != expected_hash:
        raise SystemExit("NVDIMM weight digest mismatch")
    print(f"Model SHA-256 {digest}", flush=True)

    expected = [("0", "0", "5"), ("1", "5", "7")]
    hosted = subprocess.check_output([str(runner.resolve()), str(model), "0", "5"], text=True)
    if [tuple(row.split()) for row in hosted.splitlines()] != expected:
        raise SystemExit("hosted full-model predictions differ from the P1 oracle")
    print("Hosted predictions " + repr(expected), flush=True)

    cmd = base.copy()
    cmd[cmd.index("-m") + 1] = "3G,slots=2,maxmem=8G"
    cmd += [
        "-machine", "pc,nvdimm=on",
        "-object", f"memory-backend-file,id=zmodel,mem-path={model},size={size},readonly=on",
        "-device", "nvdimm,id=nv1,memdev=zmodel,unarmed=on",
        "-append", "model=nvdimm",
    ]
    print(subprocess.list2cmdline(cmd), flush=True)
    with tempfile.TemporaryDirectory() as folder:
        descriptor = Path(folder) / "weights.pmem"
        descriptor.write_bytes(struct.pack("<8sQQ", b"MFLPMEM1", 1 << 32, size))
        lines = run_guest(cmd, descriptor, timeout)
    predictions = [tuple(line.split()[2:]) for line in lines if line.startswith("P2 token ")]
    if lines.count("P2 complete") != 1 or predictions != expected:
        raise SystemExit(f"guest full-model predictions differ from host or oracle: {predictions!r}")
    markers = ["model_ready", "first_token", "elapsed"]
    stamps = []
    for name in markers:
        prefix = f"P2 {name}_tsc_ticks "
        values = [int(line.removeprefix(prefix)) for line in lines if line.startswith(prefix)]
        if len(values) != 1:
            raise SystemExit(f"expected exactly one marker for {name}")
        stamps += values
    if not 0 < stamps[0] < stamps[1] < stamps[2]:
        raise SystemExit(f"unexpected startup marker order: {stamps!r}")
    print("PASS: pinned MiniCPM5-2B token parity and startup markers")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    parser.add_argument("host_runner", type=Path)
    parser.add_argument("--qemu", default="qemu-system-x86_64")
    parser.add_argument("--firmware-dir", type=Path)
    parser.add_argument("--full-model", type=Path)
    parser.add_argument("--full-model-timeout", type=int, default=360)
    args = parser.parse_args()
    base = [
        args.qemu, "-accel", "tcg", "-cpu", "qemu64", "-m", "128M", "-smp", "1",
        "-display", "none", "-serial", "stdio", "-monitor", "none", "-nic", "none",
        "-no-reboot", "-kernel", str(args.kernel),
    ]
    if args.firmware_dir:
        base.extend(["-L", str(args.firmware_dir)])
    print(subprocess.check_output([args.qemu, "--version"], text=True).splitlines()[0])
    print(subprocess.list2cmdline(base), flush=True)

    if args.full_model:
        verify_full_model(base, args.host_runner, args.full_model, args.full_model_timeout)
        return

    pairs = [row.split()[:2] for row in FIXTURE.with_suffix(".tsv").read_text().splitlines()]
    expected = [(str(i), token, prediction) for i, (token, prediction) in enumerate(pairs)]
    hosted = subprocess.check_output(
        [str(args.host_runner.resolve()), str(FIXTURE), *(token for token, _ in pairs)], text=True
    )
    if [tuple(row.split()) for row in hosted.splitlines()] != expected:
        raise SystemExit("hosted predictions differ from fixture oracle")

    for attempt in range(2):
        print(f"Fixture boot {attempt + 1}", flush=True)
        lines = run_guest(base, FIXTURE)
        predictions = [tuple(line.split()[2:]) for line in lines if line.startswith("P2 token ")]
        require(lines, lambda rows: rows.count("P2 complete") == 1, "fixture run failed")
        if predictions != expected:
            raise SystemExit(f"guest predictions differ from host or oracle: {predictions!r}")

    print("Missing module", flush=True)
    require(
        run_guest(base, None), lambda rows: "P2 error handoff expected one model module" in rows,
        "guest accepted missing module",
    )

    with tempfile.TemporaryDirectory() as folder:
        damaged = Path(folder) / "invalid.zappm"
        damaged.write_bytes(b"truncated weights")
        print("Truncated model", flush=True)
        require(
            run_guest(base, damaged), lambda rows: "P2 error inference Header" in rows,
            "guest accepted truncated model",
        )
        image = bytearray(FIXTURE.read_bytes())
        struct.pack_into("<Q", image, 80, len(image) + 1)
        damaged.write_bytes(image)
        print("Out-of-bounds tensor directory", flush=True)
        require(
            run_guest(base, damaged), lambda rows: "P2 error inference Bounds" in rows,
            "guest accepted out-of-bounds directory",
        )
        print("Invalid NVDIMM descriptor", flush=True)
        damaged.write_bytes(struct.pack("<8sQQ", b"MFLPMEM1", 1 << 32, 4096))
        require(
            run_guest([*base, "-append", "model=nvdimm"], damaged),
            lambda rows: "P2 error handoff invalid NVDIMM descriptor" in rows,
            "guest accepted invalid NVDIMM descriptor",
        )
        print("Exception handler via QMP NMI", flush=True)
        verify_exception(base, Path(folder) / "nmi-serial.log")
    print("PASS: token parity, malformed module rejection and exception reporting")


if __name__ == "__main__":
    main()
