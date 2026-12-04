#!/usr/bin/env python3
"""Compare two Rust runners on identical prompts and retain their token IDs."""

import argparse
import json
import subprocess
from pathlib import Path


def sample(runner, model, prompt, tokens, near_limit):
    command = [str(runner.resolve(strict=True)), str(model)]
    ids = subprocess.check_output([*command, "--encode", prompt], text=True, timeout=30).split()
    if near_limit:
        # Extend the user content while preserving the end-of-turn and model
        # header. With four output slots this reaches the 128-position admission boundary.
        if prompt != "story" or len(ids) != 10 or tokens != 4:
            raise ValueError("near-limit fixture requires the 10-token story turn and four outputs")
        ids = ids[:5] + [ids[4]] * (124 - len(ids)) + ids[5:]
    result = subprocess.run([*command, "--benchmark", str(tokens), *ids],
                            capture_output=True, text=True, check=True, timeout=900)
    return {
        "ids": [int(token) for token in result.stdout.split()],
        "prompt_ids": [int(token) for token in ids],
        "metrics": result.stderr.strip(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompt", default="story")
    parser.add_argument("--tokens", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=1)
    parser.add_argument("--near-limit", action="store_true")
    args = parser.parse_args()
    if args.pairs < 1 or not 1 <= args.tokens <= 16:
        parser.error("use positive pairs and 1–16 generated tokens")
    endpoints = [("baseline", args.baseline), ("candidate", args.candidate)]
    for index in range(args.pairs):
        order = endpoints if index % 2 == 0 else list(reversed(endpoints))
        result = {name: sample(path, args.model, args.prompt, args.tokens, args.near_limit)
                  for name, path in order}
        before, after = result["baseline"], result["candidate"]
        match = (before["prompt_ids"], before["ids"]) == (after["prompt_ids"], after["ids"])
        print(json.dumps({"model": args.model.name, "prompt": args.prompt, "pair": index,
                          "near_limit": args.near_limit, "match": match, **result}), flush=True)
        if not match:
            raise SystemExit("token sequence differs from the baseline")


if __name__ == "__main__":
    main()
