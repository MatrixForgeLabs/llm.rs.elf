# Rust Gemma performance

These measurements exercise llm.rs.elf and its hosted Rust runner. The tests use the initial Gemma implementation with timing instrumentation in the hosted runner. Guest measurements use the existing release boot ELFs. The Cloud environment exposed an AMD EPYC 9V74 CPU and a two-CPU quota. QEMU 10.0.13 ran one qemu64 vCPU under TCG with 512 MiB of base guest RAM.

## File sizes

| Build | Bootable ELF | ELF with symbols | Reserved guest heap |
|---|---:|---:|---:|
| MiniCPM graphical | 72,656 B | 101,776 B | 13 MiB |
| Gemma headless | 130,696 B | 157,000 B | 8 MiB |
| Gemma graphical | 218,520 B | 258,592 B | 128 MiB |

The boot image is a stripped ELF written by the build script. These are the build-script defaults, which use Rust size optimization (`z`) for MiniCPM graphical and release speed optimization (`3`) for the Gemma variants. The heap is zero-filled at boot in the ELF's BSS segment. It occupies guest RAM and adds no heap payload to the file.

| Model | GGUF weights | Weights plus Gemma graphical ELF |
|---|---:|---:|
| Gemma 3 270M | 253,114,496 B | 253,333,016 B |
| Gemma 3 1B | 806,058,240 B | 806,276,760 B |
| Gemma 4 E2B | 2,841,481,184 B | 2,841,699,704 B |

## Boot and inference

Measurements and raw samples are indexed below. For boot, launch starts immediately before starting QEMU. Entry is the first kernel serial marker, after serial and exception setup. Keyboard readiness is the console marker after framebuffer initialization. The GGUF directory has been parsed by then. Tokenizer and inference session construction occur on the first submission.

Guest first token starts at the QMP Enter command and includes session setup, prompt processing, the first output projection and serial delivery. Guest decode rate is the number of token intervals divided by the elapsed time from first to last sampled token. QEMU RSS is Linux `VmHWM` for the entire emulator process, including resident pages of the mapped weights. The base guest RAM and mapped model file size are separate from that process measurement.

Hosted prefill rate measures the 15 prefix tokens before the last prompt-token forward pass. That last forward pass produces the first generated token and is included in hosted first-token latency. Hosted decode counts intervals between output tokens and excludes the stop token. Hosted process RSS includes resident weights, tokenizer, session and executable. It is a separate measurement from QEMU RSS.

### QEMU boot results

Five boots per Gemma model with page-padded read-only NVDIMM weights. These samples have warm model files.

| Model | QEMU launch to keyboard, median (range) | Entry marker to keyboard, median | QEMU peak RSS at keyboard, median |
|---|---:|---:|---:|
| Gemma 3 270M | 249.8 ms (192.3–295.7) | 50.8 ms | 317 MiB |
| Gemma 3 1B | 209.1 ms (182.9–229.5) | 51.9 ms | 317 MiB |
| Gemma 4 E2B | 279.6 ms (264.5–355.2) | 103.8 ms | 319 MiB |

The paired comparison used the same small ZAPPM fixture with both graphical images, alternating order over ten pairs. Median launch to keyboard was **110.2 ms** for the MiniCPM-only image and **196.4 ms** for the Gemma-enabled image. The median paired increase was **80.0 ms**. Median launch to entry was **105.8 ms** and **182.3 ms**, respectively. Most of the observed increase was before the first kernel serial marker. The Gemma-enabled image reserves a larger zero-filled heap, which the loader has to provision before the kernel runs. The timing samples measure the whole loader phase.

### Headless QEMU boot results

Five boots per model under the same 512 MiB base RAM and read-only NVDIMM configuration, with VGA disabled. The headless marker follows GGUF parsing and allocation of the 32-position smoke-test session.

| Model | QEMU launch to model ready, median (range) | Entry marker to model ready, median | Peak QEMU RSS at ready, median |
|---|---:|---:|---:|
| Gemma 3 270M | 126.1 ms (120.6–149.8) | 39.7 ms | 71 MiB |
| Gemma 3 1B | 204.4 ms (139.2–292.5) | 48.8 ms | 71 MiB |
| Gemma 4 E2B | 202.9 ms (195.3–273.0) | 108.3 ms | 75 MiB |

### Hosted Rust inference results

One CPU thread, a 128-token context, the text prompt “Write one sentence about an orchid.” and 12 generated tokens. Each model encoded the complete turn to 16 prompt tokens. Model files were already present in local RAM-backed storage. Each row reports one run of the Rust runner’s scalar inference path.

| Model | GGUF parse + map | Runner start to session ready | Prefill | First generated token after session ready | Decode | Peak Rust RSS |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 3 270M | 13.7 ms | 145.9 ms | 4.56 tok/s | 3.71 s | 2.324 tok/s | 261 MiB |
| Gemma 3 1B | 8.3 ms | 150.7 ms | 0.59 tok/s | 27.55 s | 0.514 tok/s | 790 MiB |
| Gemma 4 E2B | 15.5 ms | 419.9 ms | 0.69 tok/s | 27.00 s | 0.199 tok/s | 1495 MiB |

### Booted Rust kernel inference results

One graphical run per model using the typed prompt “story”, which encodes to 10 prompt tokens including the chat template. The console used its standard 128-token context. Each interval rate uses the first four output tokens. The harness stopped the VM after recording token four. The overlapping QEMU runs were pinned to separate Cloud CPUs.

| Model | Enter to prefill | Enter to first token | Enter to fourth token | Decode | Peak QEMU RSS |
|---|---:|---:|---:|---:|---:|
| Gemma 3 270M | 1.60 s | 38.9 s | 59.5 s | 0.1453 tok/s | 544 MiB |
| Gemma 3 1B | 1.28 s | 258.5 s | 355.5 s | 0.0309 tok/s | 1069 MiB |
| Gemma 4 E2B | 3.85 s | 269.2 s | 497.0 s | 0.0132 tok/s | 1752 MiB |

## Reproduce

Build and measure the hosted runner with the checksum-verified models from the manifest.

```sh
cargo build --release --locked --bin gemma-runner
target/release/gemma-runner weights/gemma-4-E2B-it-Q4_0.gguf \
    --benchmark 12 --prompt 'Write one sentence about an orchid.'
```

Build the guest with `scripts/build-kernel.sh --gemma-chat`. For NVDIMM, use a separate copy of the checksum-verified weights, zero-extend it to the next 4 KiB boundary and pass both paths and the original logical byte count.

```sh
python3 scripts/measure-gemma-console.py \
    --image target/gemma-chat/x86_64-unknown-none/release/kernel-x86.multiboot.elf \
    --model weights/gemma-4-E2B-it-Q4_0.gguf \
    --padded-backing e2b.padded.gguf --logical-bytes 2841481184 \
    --prompt story --tokens 4 --boots 5 --output gemma-e2b-performance.json
```

For boot-only runs pass `--boot-only`. To time headless model readiness, add `--headless` and use the image built by `scripts/build-kernel.sh --gemma-smoke`. For the paired boot comparison, build with `--chat-console` as well and pass the other ELF as `--comparison-image`. Use `tests/fixtures/tiny-chat.zappm` and omit NVDIMM options on the fixture.

[Raw first-party benchmark data](../bench/gemma/performance/) · [Pinned weights](../bench/gemma/models.tsv)
