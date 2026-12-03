#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in
    "") feature=kernel; default_dir=target ;;
    --chat-console) feature=chat-console; default_dir=target/chat ;;
    *) echo "usage: $0 [--chat-console]" >&2; exit 2 ;;
esac
target_dir=${CARGO_TARGET_DIR:-$default_dir}
if [[ "$target_dir" != /* ]]; then
    target_dir="$PWD/$target_dir"
fi
export CARGO_TARGET_DIR="$target_dir"
if [[ "$feature" == chat-console ]]; then
    export CARGO_PROFILE_RELEASE_OPT_LEVEL=${CARGO_PROFILE_RELEASE_OPT_LEVEL:-z}
fi
cargo rustc --locked --offline --target x86_64-unknown-none --release \
    --features "$feature" --bin kernel-x86 -- \
    -C relocation-model=static -C code-model=small
image="$target_dir/x86_64-unknown-none/release/kernel-x86"
# QEMU's Multiboot direct loader uses an ELF32 container; the entry
# trampoline transfers control to 64-bit Rust.
objcopy --strip-all -O elf32-i386 "$image" "$image.multiboot.elf"
printf '%s\n' "$image.multiboot.elf"
