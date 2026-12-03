#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
fixture=$(mktemp -d)
trap 'rm -rf -- "$fixture"' EXIT
"${PYTHON:-python3}" scripts/generate-llama-fixture.py "$fixture"
cmp "$fixture/tiny-llama.zappm" tests/fixtures/tiny-llama.zappm
cmp "$fixture/tiny-llama.tsv" tests/fixtures/tiny-llama.tsv
cargo test --offline --locked --release --test llama -- --nocapture
