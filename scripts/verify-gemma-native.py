#!/usr/bin/env python3
"""Compare native Rust chat tokenization and generation with pinned CPU fixtures."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]


def checked_ids(command):
    output = subprocess.check_output(command, text=True, timeout=600)
    return [int(line) for line in output.splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model", choices=("270m", "1b", "e2b", "all"), default="all")
    args = parser.parse_args()
    reference = json.loads((ROOT / "bench/gemma/cpu-reference.json").read_text())
    tested = []
    for model in reference["models"]:
        file = model["file"]
        if args.model != "all" and args.model not in file.lower().split("-"):
            continue
        weights = args.weights / file
        with weights.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != model["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch for {file}")
        base = [str(args.runner.resolve(strict=True)), str(weights)]
        for i, case in enumerate(model["cases"]):
            prompt = checked_ids([*base, "--encode", case["message"]])
            if prompt != case["prompt_ids"]:
                raise RuntimeError(f"Prompt token mismatch for {file}: {case['message']}")
            expected = case["generated_ids"][:8]
            start = monotonic()
            actual = checked_ids([*base, str(len(expected)), *map(str, prompt)])
            elapsed = monotonic() - start
            record = {
                "model": file, "prompt": case["message"], "expected": expected,
                "actual": actual, "wall_seconds": round(elapsed, 2),
            }
            tested.append(record)
            print(json.dumps(record), flush=True)
            if i == 0 and actual != expected:
                raise RuntimeError(f"Arithmetic smoke token mismatch for {file}")
    if not tested:
        raise RuntimeError("No models checked")


if __name__ == "__main__":
    main()
