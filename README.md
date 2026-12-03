# llm.rs.elf

A bare-metal LLM inference kernel in Rust.

This alpha boots on x86-64 under QEMU and runs MiniCPM5-2B Q8_0. The **Kernel Chat** console accepts ASCII prompts and streams replies. The hosted runner shares the inference engine. The current chat context holds 128 positions and generates up to 16 tokens per turn.

[QEMU screenshot](bench/results/chat-demo/arithmetic.png) · [Serial transcript](bench/results/chat-demo/qemu.log) · [Build and reproduction instructions](REPRODUCE.md)

The screenshot shows the kernel answering `2+2?` using the full model. It was captured while the seven-token answer was streaming. This alpha has been validated under QEMU TCG. Physical boot and performance remain unverified.

[Third-party notices](THIRD_PARTY_NOTICES.md)

The project source is distributed under the [MIT License](LICENSE).
