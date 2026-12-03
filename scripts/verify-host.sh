#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cargo fmt --check
cargo clippy --offline --all-targets -- -D warnings
cargo test --offline --locked
cargo test --offline --locked --release
