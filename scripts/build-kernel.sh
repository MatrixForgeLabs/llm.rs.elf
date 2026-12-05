#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in
    "") feature=kernel; default_dir=target ;;
    --chat-console|--minicpm-chat) feature=chat-console; default_dir=target/chat ;;
    --gemma-smoke) feature=gemma-smoke; default_dir=target/gemma ;;
    --gemma-chat|--all-models-chat) feature=gemma-chat; default_dir=target/gemma-chat ;;
    --gemma3-chat) feature=chat-console,gemma3-backend; default_dir=target/gemma3-chat ;;
    --gemma4-chat) feature=chat-console,gemma4-backend; default_dir=target/gemma4-chat ;;
    *) echo "usage: $0 [--minicpm-chat | --gemma3-chat | --gemma4-chat | --all-models-chat | --gemma-smoke]" >&2; exit 2 ;;
esac
target_dir=${CARGO_TARGET_DIR:-$default_dir}
if [[ "$target_dir" != /* ]]; then
    target_dir="$PWD/$target_dir"
fi
export CARGO_TARGET_DIR="$target_dir"
kernel_flags=(-C relocation-model=static)
case "$feature" in
    gemma-chat|chat-console,gemma?-backend)
        # Use the target's code model to match Rust's prebuilt alloc crate.
        export CARGO_PROFILE_RELEASE_LTO=${CARGO_PROFILE_RELEASE_LTO:-thin}
        export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=${CARGO_PROFILE_RELEASE_CODEGEN_UNITS:-1}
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
