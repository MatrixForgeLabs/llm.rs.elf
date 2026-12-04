#!/usr/bin/env python3
"""Boot the fixture, edit a draft over PS/2, and capture the framebuffer."""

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


def captures_answer(model, serial, guest):
    """Decode emitted IDs from the same packed vocabulary the guest uses."""
    deadline = time.monotonic() + 1500
    response = bytearray()
    decoded = 0
    with model.open("rb") as weights:
        header = weights.read(148)
        offsets, lengths, pool = struct.unpack_from("<QQQ", header, 96)
        while time.monotonic() < deadline and guest.poll() is None:
            lines = serial.read_text().split("\n")[:-1]
            ids = [int(line.split()[-1]) for line in lines if line.startswith("console chat token ")]
            for token in ids[decoded:]:
                weights.seek(offsets + token * 4)
                offset, = struct.unpack("<I", weights.read(4))
                weights.seek(lengths + token * 2)
                length, = struct.unpack("<H", weights.read(2))
                weights.seek(pool + offset)
                response.extend(weights.read(length))
                print(f"Guest token {token}, reply so far: {bytes(response)!r}", flush=True)
            decoded = len(ids)
            if re.search(rb"(?<![0-9])4(?![0-9])", response):
                return bytes(response)
            if any(line.startswith("console chat finished ") for line in lines):
                raise RuntimeError(f"model finished without the expected answer: {bytes(response)!r}")
            time.sleep(0.25)
    raise RuntimeError(f"no arithmetic answer observed: {bytes(response)!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("capture", type=Path)
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--chat-model", type=Path)
    models.add_argument("--full-model", type=Path)
    models.add_argument("--gemma-model", type=Path)
    parser.add_argument("--wait-first-token", action="store_true",
                        help="wait for the pinned full-model console to emit one token under TCG")
    parser.add_argument("--arithmetic-demo", action="store_true",
                        help="type 2+2? into full-model chat and capture once it replies with 4")
    parser.add_argument("--gemma-repeat", action="store_true", help="verify a second independent Gemma turn")
    parser.add_argument("--qemu", default="qemu-system-x86_64")
    parser.add_argument("--firmware-dir", type=Path)
    args = parser.parse_args()
    if args.gemma_repeat and not args.gemma_model:
        parser.error("--gemma-repeat requires --gemma-model")
    if args.wait_first_token and not args.full_model:
        parser.error("--wait-first-token requires --full-model")
    if args.arithmetic_demo and (not args.full_model or args.wait_first_token):
        parser.error("--arithmetic-demo requires --full-model and replaces --wait-first-token")
    capture = args.capture.resolve()
    gemma_expected = None
    if args.gemma_model:
        reference = json.loads((ROOT / "bench/gemma/cpu-reference.json").read_text())
        with args.gemma_model.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        pinned = next((model for model in reference["models"] if model["sha256"] == digest), None)
        if pinned is None:
            parser.error("expected a pinned Gemma GGUF")
        arithmetic = pinned["cases"][0]
        # The final ID is the turn-end marker and is consumed by the console.
        gemma_expected = arithmetic["generated_ids"][:-1]


    with tempfile.TemporaryDirectory() as directory:
        serial = Path(directory) / "serial.txt"
        command = [
            args.qemu, "-accel", "tcg", "-cpu", "qemu64", "-m", "128M", "-smp", "1",
            "-vga", "std", "-display", "none", "-monitor", "none", "-qmp", "stdio",
            "-serial", f"file:{serial}", "-nic", "none", "-no-reboot",
            "-kernel", str(args.image.resolve()),
            "-initrd", str(args.chat_model or ROOT / "tests/fixtures/tiny-llama.zappm"),
        ]
        if args.gemma_model:
            size_mib = (args.gemma_model.stat().st_size + (1 << 20) - 1) >> 20
            command[command.index("-m") + 1] = f"{max(512, size_mib + 256)}M"
            command[command.index("-initrd") + 1] = str(args.gemma_model.resolve())
        if args.full_model:
            model = args.full_model.resolve(strict=True)
            size = model.stat().st_size
            with model.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            if size != 2684620800 or digest != "26aa8cdfbf9337be7cd187ce3044d05b6a0346519ef0736496c5062111dd6511":
                parser.error("expected the pinned MiniCPM5-2B weights")
            descriptor = Path(directory) / "model.pmem"
            descriptor.write_bytes(struct.pack("<8sQQ", b"MFLPMEM1", 1 << 32, size))
            command[command.index("-m") + 1] = "3G,slots=2,maxmem=8G"
            command[command.index("-initrd") + 1] = str(descriptor)
            command += [
                "-machine", "pc,nvdimm=on",
                "-object", f"memory-backend-file,id=zmodel,mem-path={model},size={size},readonly=on",
                "-device", "nvdimm,id=nv1,memdev=zmodel,unarmed=on",
                "-append", "model=nvdimm",
            ]
        if args.firmware_dir:
            command += ["-L", str(args.firmware_dir)]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as guest, \
                selectors.DefaultSelector() as selector:
            selector.register(guest.stdout, selectors.EVENT_READ)
            pending = b""

            def qmp_message():
                nonlocal pending
                deadline = time.monotonic() + 5
                while b"\n" not in pending:
                    if not selector.select(max(0, deadline - time.monotonic())):
                        raise RuntimeError("QMP timeout")
                    data = os.read(guest.stdout.fileno(), 4096)
                    if not data:
                        raise RuntimeError("QEMU exited")
                    pending += data
                line, pending = pending.split(b"\n", 1)
                return json.loads(line)

            def qmp(name, **arguments):
                payload = {"execute": name, "arguments": arguments}
                guest.stdin.write(json.dumps(payload).encode() + b"\n")
                guest.stdin.flush()
                while (reply := qmp_message()).get("event"):
                    pass
                if "return" not in reply:
                    raise RuntimeError(reply)

            def wait_for(marker, count=1, timeout=15, prefix=False):
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline and guest.poll() is None:
                    if serial.exists():
                        lines = serial.read_text().splitlines()
                        matches = sum(line.startswith(marker) if prefix else line == marker
                                      for line in lines)
                        if matches >= count:
                            return
                    time.sleep(0.03)
                raise RuntimeError(f"missing {marker!r} on guest serial")

            try:
                if "QMP" not in qmp_message():
                    raise RuntimeError("unexpected QMP greeting")
                qmp("qmp_capabilities")
                wait_for("console ready")
                if "P2 token " in serial.read_text():
                    raise RuntimeError("inference ran before keyboard readiness")
                before = Path(directory) / "before.ppm"
                qmp("screendump", filename=str(before))
                keys_to_type = (
                    [("2",), ("shift", "equal"), ("2",), ("shift", "slash"), ("ret",)]
                    if args.arithmetic_demo
                    else [("shift", "h"), ("i",), ("x",), ("backspace",), ("ret",)]
                )
                if args.gemma_model:
                    shifted = {"?": "slash", "+": "equal"}
                    keys_to_type = []
                    for char in arithmetic["message"]:
                        if char in shifted:
                            keys_to_type.append(("shift", shifted[char]))
                        elif char.isupper():
                            keys_to_type.append(("shift", char.lower()))
                        else:
                            keys_to_type.append(({" ": "spc", ".": "dot"}.get(char, char),))
                    keys_to_type.append(("ret",))
                def type_prompt():
                    for keys in keys_to_type:
                        qmp("send-key", keys=[{"type": "qcode", "data": key} for key in keys],
                            **{"hold-time": 40})
                        time.sleep(0.12)

                type_prompt()
                if args.gemma_model:
                    turns = 2 if args.gemma_repeat else 1
                    for turn in range(1, turns + 1):
                        wait_for("console prefill started", count=turn, timeout=30)
                        print(f"Gemma turn {turn} prefill started.", flush=True)
                        wait_for("console chat finished ", count=turn, timeout=900, prefix=True)
                        lines = serial.read_text().splitlines()
                        ids = [int(line.split()[-1]) for line in lines if line.startswith("console chat token ")]
                        if ids != gemma_expected * turn or lines.count("console chat finished Ok(End)") != turn:
                            raise RuntimeError(f"Gemma guest token mismatch: {lines}")
                        if turn < turns:
                            type_prompt()
                    if turns > 1:
                        heaps = [int(line.split()[-1]) for line in lines if line.startswith("console heap bytes ")]
                        if len(heaps) != turns or len(set(heaps)) != 1:
                            raise RuntimeError(f"Gemma session was not reused: {heaps}")
                    qmp("screendump", filename=str(capture))
                    print(serial.read_text(), end="")
                    print(f"PASS: Gemma guest matched the arithmetic fixture: {ids}")
                    return
                if args.full_model:
                    wait_for("console prefill started")
                    if args.arithmetic_demo:
                        print("Typed 2+2? into the guest. Prefill started.", flush=True)
                        answer = captures_answer(model, serial, guest)
                        time.sleep(0.2)
                        qmp("screendump", filename=str(capture))
                        print(serial.read_text(), end="")
                        print(f"PASS: captured the on-screen answer {answer!r}")
                        return
                    if args.wait_first_token:
                        print("Full-model prefill started; waiting for first reply token", flush=True)
                        wait_for("console chat token ", timeout=900, prefix=True)
                    qmp("screendump", filename=str(capture))
                    print(serial.read_text(), end="")
                    if args.wait_first_token:
                        print("PASS: typed prompt produced a full-model reply token")
                    else:
                        print("PASS: typed prompt encoded and full-model prefill started")
                    return
                if args.chat_model:
                    wait_for("console chat finished Ok(End)")
                    if "console chat token 6" not in serial.read_text().splitlines():
                        raise RuntimeError("missing the fixture reply token")
                    qmp("screendump", filename=str(capture))
                    for key in ("a", "ret"):
                        qmp("send-key", keys=[{"type": "qcode", "data": key}], **{"hold-time": 40})
                        time.sleep(0.12)
                    wait_for("console chat finished Ok(End)", count=2)
                    if serial.read_text().splitlines().count("console chat token 6") != 2:
                        raise RuntimeError("missing the fixture follow-up reply token")
                    print(serial.read_text(), end="")
                    print("PASS: Enter submits, two turns decode OK and stop at EOS")
                    return
                wait_for("console chat unavailable Token, draft bytes 2")
                qmp("screendump", filename=str(capture))
                pixels = capture.read_bytes()
                if not pixels.startswith(b"P6\n960 600\n255\n") or pixels == before.read_bytes():
                    raise RuntimeError("framebuffer mode or draft update not observed")
                qmp("send-key", keys=[{"type": "qcode", "data": "esc"}])
                time.sleep(0.3)
                cleared = Path(directory) / "cleared.ppm"
                qmp("screendump", filename=str(cleared))
                if cleared.read_bytes() != before.read_bytes():
                    raise RuntimeError("Escape did not restore the empty composer")
                qmp("send-key", keys=[{"type": "qcode", "data": "f2"}])
                wait_for("P2 complete")
                lines = serial.read_text().splitlines()
                expected = [f"P2 token {i} {row.split()[0]} {row.split()[1]}"
                            for i, row in enumerate((ROOT / "tests/fixtures/tiny-llama.tsv").read_text().splitlines())]
                if [line for line in lines if line.startswith("P2 token ")] != expected:
                    raise RuntimeError("requested self-test differs from fixture oracle")
                print(serial.read_text(), end="")
                print("PASS: 960x600 framebuffer, PS/2 typing, Backspace, Enter, Escape, and F2 inference")
            finally:
                guest.terminate()
                try:
                    guest.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    guest.kill()
                    guest.wait()


if __name__ == "__main__":
    main()
