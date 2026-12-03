# Build and reproduce

Use Linux, Rust 1.91.1, GNU objcopy, Python 3.11 or newer, and QEMU x86-64 with BIOS firmware.

```bash
rustup target add x86_64-unknown-none
cargo fetch --locked
scripts/verify-host.sh
cargo build --locked --offline --release --bin host-runner --bin chat-runner
headless="$(scripts/build-kernel.sh)"
graphical="$(scripts/build-kernel.sh --chat-console)"
python3 scripts/verify-kernel.py "$headless" target/release/host-runner
python3 scripts/verify-chat-console.py "$graphical" /tmp/llm-chat-fixture.ppm \
  --chat-model tests/fixtures/tiny-chat.zappm
```

For a visible fixture boot, use the following command. The tiny generated chat model responds with OK and ends the turn. The full model produces general text.

```bash
qemu-system-x86_64 -accel tcg -cpu qemu64 -m 128M -smp 1 -vga std \
  -serial stdio -monitor none -nic none -kernel "$graphical" \
  -initrd tests/fixtures/tiny-chat.zappm
```

The full-model tests use the MiniCPM5-2B Q8_0 ZAPPM asset in the pinned model repository. Download `zappm/minicpm5-2b-zeroapp-v21-q8_0.zappm` separately and verify its SHA-256. [Pinned model files](https://huggingface.co/alesha-pro/I-Deleted-Linux-ZeroApp-2B/tree/e3dd18c9f97bda59264b8b9010fb4e5d3d2e6ede/zappm)

```bash
model=/absolute/path/to/minicpm5-2b-zeroapp-v21-q8_0.zappm
printf '%s  %s\n' 26aa8cdfbf9337be7cd187ce3044d05b6a0346519ef0736496c5062111dd6511 "$model" | sha256sum -c -
printf 'Say hello.\n' | target/release/chat-runner "$model" 12
python3 scripts/verify-chat-console.py "$graphical" /tmp/llm-chat-full.ppm \
  --full-model "$model" --arithmetic-demo
```

The full-model capture can take many minutes in software emulation. The guest loads weights read-only through a QEMU NVDIMM. Enter submits a prompt, Escape cancels between tokens, and F3 clears the chat context.
