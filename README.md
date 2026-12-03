# llm.rs.elf

A bare-metal LLM inference kernel in Rust.

Boot an x86-64 kernel in QEMU, type a prompt into **Kernel Chat**, and watch a local model generate a reply directly in the guest. The kernel owns the framebuffer, keyboard input, and model memory. The guest requires no Linux installation, browser, or inference server. The same Rust inference engine also runs as a normal Linux program for testing and comparison.

[Try it in QEMU](#quick-start) · [Build with the full model](REPRODUCE.md) · [Download the alpha source](https://github.com/MatrixForgeLabs/llm.rs.elf/releases/tag/v0.1.0-alpha.1)

![Kernel Chat showing the user prompt 2+2? and the streamed answer 2 + 2 = 4](bench/results/chat-demo/arithmetic.png)

The screenshot came directly from the booted kernel's framebuffer. It shows the pinned **MiniCPM5-2B Q8_0** model streaming `2 + 2 = 4`. The capture stopped as soon as the answer appeared, while generation was still active. [Guest serial transcript](bench/results/chat-demo/qemu.log)

## Quick start

Use Linux, the pinned Rust 1.91.1 toolchain, GNU binutils for `objcopy`, and QEMU x86-64 with BIOS firmware. Python 3.11 or newer is required for the automated verification scripts.

```bash
git clone https://github.com/MatrixForgeLabs/llm.rs.elf.git
cd llm.rs.elf
rustup target add x86_64-unknown-none
cargo fetch --locked
image="$(scripts/build-kernel.sh --chat-console)"
qemu-system-x86_64 -accel tcg -cpu qemu64 -m 128M -smp 1 \
  -vga std -serial stdio -monitor none -nic none \
  -kernel "$image" -initrd tests/fixtures/tiny-chat.zappm
```

Type a short prompt and press **Enter**. The included fixture is a tiny generated model that produces `OK` and ends the turn. It exercises the real keyboard-to-inference path in seconds and requires no large download.

| Key | Action |
|---|---|
| Enter | Send a prompt or follow-up |
| Escape | Clear the draft while idle or cancel generation between tokens |
| F2 | Run the inference self-test once and print the results over serial |
| F3 | Clear the conversation context |

## Run the full model

The tested model is a separate **2.50 GiB** MiniCPM5-2B Q8_0 ZAPPM file. Download it at the pinned revision, verify its checksum, and attach it as a read-only QEMU NVDIMM. The [reproduction guide](REPRODUCE.md) includes the exact asset, digest, full-model screenshot command, and hosted runner command. The hosted runner is a faster way to experiment with prompts on a Linux machine. Full-model replies in QEMU software emulation can take several minutes.

## How it works

1. **Boot.** A small assembly entry point accepts the Multiboot handoff, sets up x86-64 long mode and page tables, and transfers control to Rust. The kernel validates the memory map and model range, then marks the model pages read-only. Mutable working memory stays separate.
2. **Load.** The ZAPPM reader checks the tensor directory, shapes, offsets, and supported weight types before exposing them to the engine. The full weights are mapped separately from the executable.
3. **Infer.** The shared Llama-style engine uses FP32 working values, a KV cache, Q8_0 weight blocks, and greedy token selection. The kernel uses a small SSE2 routine for the scalar Q8_0 reduction.
4. **Chat.** The console becomes ready before inference starts. Enter encodes the draft with the model's byte-level tokenizer, adds chat delimiters, and streams generated token pieces to the framebuffer. Completed turns remain in the KV cache for follow-ups.

| Code | Role |
|---|---|
| [`src/bin/kernel-x86/`](src/bin/kernel-x86/) | Boot, memory mapping, serial and exception handling, VGA and PS/2 console |
| [`src/llama.rs`](src/llama.rs), [`src/zappm.rs`](src/zappm.rs), [`src/q8.rs`](src/q8.rs) | Model loading and inference |
| [`src/chat.rs`](src/chat.rs), [`src/tokenizer.rs`](src/tokenizer.rs) | Prompt encoding, turn state and streaming |
| [`src/bin/chat-runner.rs`](src/bin/chat-runner.rs), [`src/bin/host-runner.rs`](src/bin/host-runner.rs) | Hosted chat and token-level comparison |
| [`tests/`](tests/), [`scripts/`](scripts/) | Generated fixtures, hosted tests and QEMU verification |

## Alpha status

- **Verified** under QEMU TCG on x86-64. The verification suite checks headless token parity, malformed-module rejection, exception reporting, and two graphical fixture turns. The full-model demo records a real generated answer.
- **Current chat limits.** ASCII prompts, one inference stream, 128 token positions of context, and up to 16 output tokens per turn. The screen displays the current exchange while the engine retains earlier turns in context.
- **Research still open.** Physical hardware boot, matched startup and inference performance, longer conversations, richer display and input, and a hosted Android/Termux build. QEMU results describe the emulated setup.

If you report a bug, include your commit or release tag, Rust and QEMU versions, the command you ran, and the relevant serial output. Run [the verification commands](REPRODUCE.md) to reproduce the checked alpha paths.

## License and credit

Project source is available under the [MIT License](LICENSE). The public `llm.asm` project informed the ZAPPM compatibility work and served as the independent assembly reference. Full model weights are distributed separately under the publisher's terms. [Third-party notices](THIRD_PARTY_NOTICES.md)
