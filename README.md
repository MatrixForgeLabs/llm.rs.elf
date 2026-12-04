# llm.rs.elf

A bare-metal LLM inference kernel in Rust.

Boot an x86-64 kernel in QEMU, type a prompt into **Kernel Chat**, and watch a local model generate a reply directly in the guest. The kernel owns the framebuffer, keyboard input, and model memory. The guest requires no Linux installation, browser, or inference server. The same Rust inference engine also runs as a normal Linux program for testing and comparison.

[Try it in QEMU](#quick-start) · [Build with the full model](REPRODUCE.md) · [Download the alpha source](https://github.com/MatrixForgeLabs/llm.rs.elf/releases/tag/v0.1.0-alpha.1)

![Kernel Chat showing the user prompt 2+2? and the streamed answer 2 + 2 = 4](bench/results/chat-demo/arithmetic.png)

The screenshot came directly from the booted kernel's framebuffer. It shows the pinned **MiniCPM5-2B Q8_0** model streaming `2 + 2 = 4`. The capture stopped as soon as the answer appeared, while generation was still active. [Guest serial transcript](bench/results/chat-demo/qemu.log)

## Gemma support

The CPU-only build supports the pinned Gemma 3 270M and 1B models and Gemma 4 E2B. The default Gemma graphical ELF is **218,352 bytes**, and the size-optimized build is **150,480 bytes**. Use `scripts/build-kernel.sh --gemma-chat` for the graphical image.

| E2B on the measured test setup | Result |
|---|---:|
| Hosted Rust decode, one CPU thread | 1.022 tok/s |
| Hosted Rust first token after setup | 2.18 s |
| QEMU TCG launch to keyboard, median | 215.6 ms |
| QEMU TCG Enter to first token, median | 138.3 s |
| QEMU TCG decode, median | 0.0216 tok/s |

The inference workload uses a short prompt and four generated tokens. Physical kernel performance remains unmeasured. [Gemma setup](docs/gemma.md) · [Benchmark methodology and raw samples](docs/gemma-optimization.md)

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

## MiniCPM boot time, image size, and inference metrics

| Metric | Recorded result |
|---|---:|
| Full model ready, headless | 102.5 ms median across 10 QEMU boots |
| Full model ready, graphical | 116.2 ms median across 10 QEMU boots |
| Keyboard ready, graphical | **108.6 ms median** across a separate batch of 10 boots (92.4–119.8 ms) |
| Model ready to keyboard ready, graphical | 3.02 ms median within the keyboard-ready batch |
| Headless boot ELF | 59,112 bytes |
| Graphical boot ELF, size profile | **72,536 bytes** |
| Graphical boot ELF, speed profile | 96,376 bytes |
| External MiniCPM5-2B Q8_0 weights | 2,684,620,800 bytes (2.50 GiB) |
| Prefill throughput, decode throughput, and time to first token | Controlled MiniCPM inference benchmark pending |

Startup figures use QEMU 10.0.13 TCG, one qemu64 vCPU, 3 GiB of guest RAM, and the same pinned read-only NVDIMM weights. The host measures from QEMU launch to each serial marker, including emulator and firmware startup. Model ready means the guest has validated the model layout and allocated an inference session. Keyboard ready means the console accepts typing. Neither marker measures generation. The keyboard-ready batch differs from the paired headless/graphical batch, so the two columns should not be subtracted to calculate render time. To repeat these measurements, use [the startup measurement script](scripts/measure-console-startup.py).

In an earlier paired QEMU experiment, the headless Rust prototype reached its model-ready marker in **87.9 ms median** versus **199.7 ms** for the pinned ASM Phase 06 build. The ELF files were **72,256** and **115,160 bytes**, respectively. Both used the same weights and QEMU settings across ten alternating pairs. Each kernel performed its own startup work. The Assembly build prepared a larger runtime context and initialized its graphical console, so the result describes those two configurations. [Pinned ASM reference](https://github.com/alesha-pro/llm.asm/tree/cb3d23cc96f0e5e1274bc9c92691125b34b912f4/06-zero-app-os)

For a future performance comparison, report **prefill tokens/s** for prompt processing, **decode tokens/s** for generated output after the first token, and **time to first token** for the user-visible wait. Compare identical model files, prompts, thread counts and caching conditions on the same hardware. The QEMU demo verifies inference and the UI.

## Alpha status

- **Verified** under QEMU TCG on x86-64. The verification suite checks headless token parity, malformed-module rejection, exception reporting, and two graphical fixture turns. The full-model demo records a real generated answer.
- **Current chat limits.** ASCII prompts, one inference stream, 128 token positions of context, and up to 16 output tokens per turn. The screen displays the current exchange while the engine retains earlier turns in context.
- **Research still open.** Physical hardware boot, matched startup and inference performance, longer conversations, richer display and input, and a hosted Android/Termux build. QEMU results describe the emulated setup.

If you report a bug, include your commit or release tag, Rust and QEMU versions, the command you ran, and the relevant serial output. Run [the verification commands](REPRODUCE.md) to reproduce the checked alpha paths.

## License and credit

Project source is available under the [MIT License](LICENSE). The public `llm.asm` project informed the ZAPPM compatibility work and served as the independent assembly reference. Full model weights are distributed separately under the publisher's terms. [Third-party notices](THIRD_PARTY_NOTICES.md)
