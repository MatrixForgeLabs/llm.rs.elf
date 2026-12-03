#!/usr/bin/env python3
"""Compare ASCII prompt IDs against the publisher's tokenizer.json."""

import argparse
import hashlib
import subprocess
from pathlib import Path

from tokenizers import Tokenizer

PROMPTS = [
    "Hi", "Say hello.", "I'd say 12,345 + 6.", "a  b", 'He said: "Hello!"',
    "  indented\n\nnext line", "127001", "It's\tfine.  ", "One\r\nTwo",
    "don't we'll I've I'll I'D", "Try -12.3% please.", "x\x0by",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("runner", type=Path)
    args = parser.parse_args()
    oracle = Tokenizer.from_file(str(args.tokenizer))
    print("Tokenizer SHA-256", hashlib.sha256(args.tokenizer.read_bytes()).hexdigest())
    for prompt in PROMPTS:
        formatted = (
            "<s><|im_start|>user\n" + prompt
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        expected = oracle.encode(formatted, add_special_tokens=False).ids
        text = subprocess.check_output(
            [str(args.runner.resolve()), str(args.weights), "--encode", prompt], text=True
        )
        actual = [int(value) for value in text.split()]
        if actual != expected:
            raise SystemExit(f"{prompt!r}: expected {expected}; got {actual}")
        print(f"{prompt!r}: {actual}")
    print(f"PASS: {len(PROMPTS)} prompts matched the publisher tokenizer")


if __name__ == "__main__":
    main()
