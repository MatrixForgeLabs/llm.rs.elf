#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in
    "") feature=kernel; default_dir=target ;;
    --chat-console) feature=chat-console; default_dir=target/chat ;;
    --gemma-smoke) feature=gemma-smoke; default_dir=target/gemma ;;
    --gemma-chat) feature=gemma-chat; default_dir=target/gemma-chat ;;
    *) echo "usage: $0 [--chat-console | --gemma-smoke | --gemma-chat]" >&2; exit 2 ;;
esac
target_dir=${CARGO_TARGET_DIR:-$default_dir}
if [[ "$target_dir" != /* ]]; then
    target_dir="$PWD/$target_dir"
fi
export CARGO_TARGET_DIR="$target_dir"
kernel_flags=(-C relocation-model=static)
case "$feature" in
    gemma-chat)
        # Use the target's code model to match Rust's prebuilt alloc crate.
        export CARGO_PROFILE_RELEASE_LTO=${CARGO_PROFILE_RELEASE_LTO:-thin}
        ;;
    chat-console)
        export CARGO_PROFILE_RELEASE_OPT_LEVEL=${CARGO_PROFILE_RELEASE_OPT_LEVEL:-z}
        kernel_flags+=(-C code-model=small)
        ;;
    *)
        kernel_flags+=(-C code-model=small)
        ;;
esac
cargo rustc --locked --offline --target x86_64-unknown-none --release \
    --features "$feature" --bin kernel-x86 -- \
    "${kernel_flags[@]}"
image="$target_dir/x86_64-unknown-none/release/kernel-x86"
# QEMU's Multiboot direct loader uses an ELF32 container; the entry
# trampoline transfers control to 64-bit Rust.
objcopy --strip-all -O elf32-i386 "$image" "$image.multiboot.elf"
printf '%s\n' "$image.multiboot.elf"
