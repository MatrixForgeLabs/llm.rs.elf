# Gemma CPU research build

[First-party Rust performance and QEMU measurements](gemma-performance.md)
Choose which architectures to include with the [model backend build profiles](model-backends.md).
The first Gemma pass covers Gemma 3 270M IT, Gemma 3 1B IT and Gemma 4 E2B IT. The three pinned GGUFs are in [the model manifest](../bench/gemma/models.tsv). Keep them outside Git.

The Rust runner and the opt-in x86-64 guest share the inference graph. The guest uses SSE2 dot products for the supported packed formats. The guest accepts a read-only Multiboot module or, for the pinned sizes, a read-only QEMU NVDIMM. The desktop console initializes the tokenizer and inference session when the first prompt is submitted. It supports ASCII prompts, independent turns, a 128-position context and up to 16 generated tokens per turn. The hosted runner supports up to 512 positions and uses a read-only file mapping on Linux. Keep the input file immutable while the runner is using it.

## Get the pinned models

Run from the repository root. The three model files total about 3.62 GiB.

```sh
mkdir -p weights
while read -r repository revision file digest; do
    curl --fail --location --retry 2 \
        "https://huggingface.co/$repository/resolve/$revision/$file" \
        -o "weights/$file.part" || break
    printf '%s  %s\n' "$digest" "weights/$file.part" | sha256sum --check || break
    mv "weights/$file.part" "weights/$file"
done < bench/gemma/models.tsv
```

For the shortest download, use only the Gemma 3 270M entry. Use the model publishers' terms for the weights.

## Run on Linux

```sh
cargo build --locked --release --bin gemma-runner
target/release/gemma-runner weights/gemma-3-1b-it-Q4_K_M.gguf \
    16 --prompt 'What is 2 + 2? Answer with one number.'
python3 scripts/verify-gemma-native.py \
    --runner target/release/gemma-runner --weights weights
```

The parity script checks both prompts' rendered token IDs across all three models and requires exact greedy output IDs on the arithmetic fixture. It prints the first eight orchid output IDs for comparison.

Use the Linux x86-64 build of [llama.cpp b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977) to regenerate the independent fixture. The script verifies every model digest and starts the reference on a temporary Unix socket.

```sh
python3 scripts/verify-gemma-reference.py \
    --server /path/to/llama-server --weights weights > gemma-reference.json
```

## Boot Kernel Chat

Use QEMU x86-64 with BIOS firmware and standard VGA. The command below uses TCG for reproducibility. Full-model prefill takes minutes under TCG on the Cloud CPU.

```sh
rustup target add x86_64-unknown-none
cargo fetch --locked
image=$(scripts/build-kernel.sh --gemma-chat)
qemu-system-x86_64 -accel tcg -cpu qemu64 -smp 1 -m 512M \
    -vga std -serial stdio -nic none -kernel "$image" \
    -initrd weights/gemma-3-270m-it-Q4_K_M.gguf
```

For Gemma 3 1B, use its GGUF and at least `-m 1024M`. To test with an automated key sequence and capture the framebuffer, run:

```sh
python3 scripts/verify-chat-console.py "$image" gemma-270m.ppm \
    --gemma-model weights/gemma-3-270m-it-Q4_K_M.gguf
```

The headless `scripts/build-kernel.sh --gemma-smoke` path runs the arithmetic fixture directly and prints token IDs. To avoid QEMU copying the E2B file into guest RAM at boot, make a page-padded copy of the checksum-verified file for a read-only NVDIMM. The descriptor carries the original byte length and the QEMU backend uses the padded length.

```sh
cp --reflink=auto weights/gemma-4-E2B-it-Q4_0.gguf e2b.padded.gguf
truncate -s 2841481216 e2b.padded.gguf
python3 -c 'import struct; open("e2b.pmem", "wb").write(struct.pack("<8sQQ", b"MFLPMEM1", 1 << 32, 2841481184))'
image=$(scripts/build-kernel.sh --gemma-smoke)
qemu-system-x86_64 -machine pc,nvdimm=on,accel=tcg -cpu qemu64 \
    -m 512M,slots=2,maxmem=8G -smp 1 -display none -serial stdio -nic none \
    -kernel "$image" -initrd e2b.pmem -append model=nvdimm \
    -object memory-backend-file,id=weights,mem-path=e2b.padded.gguf,size=2841481216,readonly=on \
    -device nvdimm,memdev=weights,unarmed=on
```

To use the same E2B mapping with Kernel Chat, build `--gemma-chat` and replace `-display none` with `-vga std` in the launch command.

## Results and implementation decisions

The [CPU fixture](../bench/gemma/cpu-reference.json) provides the expected token IDs for the numerical checks below. [Rust performance measurements](gemma-performance.md) report boot latency, throughput and memory for our implementation.

All six Rust tokenizer fixtures matched. The arithmetic output matched exactly for all models. Gemma 3 270M replied `2` in both implementations. Gemma 3 1B and Gemma 4 E2B replied `4`. On the orchid prompt, Rust matched the first eight output tokens for 1B and differed from the first token on 270M and E2B. The Rust scalar graph dequantizes weights and multiplies FP32 activations. llama.cpp uses optimized quantized dot products. For 270M, both engines ranked “A” and “An” first and second in opposite order. The reference favored “A” by 0.25 log-probability units, while Rust favored “An” by 0.85 logit units. A layer-by-layer numerical check is still required to attribute those divergences. Hosted Rust and TCG throughput remain research-build performance.

Gemma 3 and Gemma 4 use distinct tokenizer rules and plain-text turn markers. Gemma 4 adds per-layer embeddings, V normalization, layer output scales, varying head widths, shared KV and proportional RoPE in the global layers. The implementation retains only the KV caches owned by the first 15 E2B layers. Headless Gemma and graphical Gemma are explicit build options. The existing MiniCPM kernel variants keep their own entry points. The Gemma kernel builds use SSE2 for packed matrix dot products and four arithmetic helpers that preserve the target's integer-register soft-float calling convention. Boot sets MXCSR before those operations run. Hosted tests compare the packed SSE2 calculations against scalar dequantization.

Implementation references include [Gemma 3 in llama.cpp](https://github.com/ggml-org/llama.cpp/blob/1579b0254/src/models/gemma3.cpp), [Gemma 4 in llama.cpp](https://github.com/ggml-org/llama.cpp/blob/1579b0254/src/models/gemma4.cpp), [the GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), and [llama.cpp's quantization layout](https://github.com/ggml-org/llama.cpp/blob/1579b0254/ggml/src/ggml-quants.c).

The Gemma 3 270M QEMU graphical run booted, accepted the arithmetic prompt through PS/2, emitted the expected two visible token IDs, and stopped at turn end. The guest produced the same incorrect answer as the hosted reference. [Serial log](../bench/gemma/qemu-270m.log) · [Framebuffer capture](../bench/gemma/qemu-270m.png)

Gemma 3 1B passed the same graphical check and displayed `4`. Both Gemma 3 variants ran from a Multiboot module under QEMU 10.0.13 TCG. [1B serial log](../bench/gemma/qemu-1b.log) · [1B framebuffer capture](../bench/gemma/qemu-1b.png)

The headless Gemma 4 E2B run mapped the weights read-only under QEMU 10.0.13 TCG and emitted `236812 → 106` (the digit `4`, then turn end). That matches the hosted reference. The multi-minute TCG run establishes guest correctness for this fixture. [Serial log](../bench/gemma/qemu-e2b.log)

The original build sizes and boot timings are recorded in the [Rust performance baseline](gemma-performance.md). The [optimization report](gemma-optimization.md) records the selected profile, kernel size and matched comparisons for the optimized build.
