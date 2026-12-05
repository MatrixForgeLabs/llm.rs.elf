# Model selection in Kernel Chat

The x86-64 kernel owns boot, read-only weight mapping, keyboard input and framebuffer output. Statically linked model backends own inference and the details that differ by family, including tokenization, prompt formatting and conversation state. Kernel Chat submits text and receives streamed reply events through a common interface. MiniCPM retains turn history within its context limit. Gemma currently processes each turn independently.

Choose which backends go into the ELF when building. Choose the model weights when booting. The kernel identifies MiniCPM's ZAPPM format by its header and reads `general.architecture` from GGUF to distinguish Gemma 3 from Gemma 4. It prints the selected backend on serial and reports a specific error when it recognizes a backend that was left out. Each boot uses one model. To switch models with the all-models build, reboot with a different weights file and keep the same ELF.

Static linking lets a single-backend build omit unused model code and avoids defining a binary plugin interface early. The boot module carries weight data. The executable code for each backend is linked into the ELF.

## Build and boot

Install the `x86_64-unknown-none` Rust target, then run `cargo fetch --locked`. Each build prints the path to its stripped Multiboot image. The older `--chat-console` and `--gemma-chat` flags remain available.

| Build flag | Models | Stripped ELF |
| --- | --- | ---: |
| `--minicpm-chat` | MiniCPM ZAPPM | 76,648 B |
| `--gemma3-chat` | Gemma 3 GGUF | 156,776 B |
| `--gemma4-chat` | Gemma 4 GGUF | 173,208 B |
| `--all-models-chat` | MiniCPM, Gemma 3 and Gemma 4 | 206,040 B |

The all-models image is 12,312 bytes smaller than the previous 218,352-byte mixed build. The Gemma graphical profiles use speed optimization, thin LTO and one codegen unit to fit the ELF size budget. The MiniCPM graphical profile uses size optimization. These sizes exclude weights. The four images rebuilt byte-for-byte in the original measurement workspace. A separate clean public export reproduced all four lengths and matched the Gemma 3 and Gemma 4 checksums. Its MiniCPM-only and all-models ELFs had different checksums. [Measured ELF checksums](../bench/model-backends/elf-sha256.txt)

```sh
image=$(scripts/build-kernel.sh --all-models-chat)
weights=tests/fixtures/tiny-chat.zappm
qemu-system-x86_64 -accel tcg -cpu qemu64 -smp 1 -m 512M \
    -vga std -serial stdio -nic none -kernel "$image" -initrd "$weights"
```

Reboot the same ELF with `weights/gemma-3-270m-it-Q4_K_M.gguf` as the boot module to select Gemma 3. The pinned Gemma 4 E2B weights use the existing read-only NVDIMM setup. [Weight manifest and E2B commands](gemma.md)

## QEMU measurements

Each row uses five alternating launches per image on the same Cloud environment, with one emulated x86-64 CPU, QEMU TCG and 512 MiB guest RAM. Times are host wall-clock medians in milliseconds. Compare the two builds within each row. The fixture, direct GGUF module and file-backed NVDIMM involve different work before the kernel starts.

| Same weights for both builds | Launch to keyboard, single / all | Kernel entry to keyboard, single / all |
| --- | ---: | ---: |
| MiniCPM synthetic ZAPPM fixture | 99.2 / 166.2 ms | 6.5 / 7.9 ms |
| Gemma 3 270M direct GGUF | 271.6 / 339.0 ms | 34.5 / 45.5 ms |
| Gemma 4 E2B read-only NVDIMM | 278.4 / 303.0 ms | 118.2 / 127.8 ms |

Launch timings varied across samples. Use the raw data to see the spread. These measurements describe keyboard readiness and do not measure decoding. [MiniCPM samples](../bench/model-backends/minicpm.json) · [Gemma 3 samples](../bench/model-backends/gemma3.json) · [Gemma 4 samples](../bench/model-backends/gemma4.json)

Reproduce a paired boot measurement with the two ELFs and one weights file.

```sh
single=$(scripts/build-kernel.sh --gemma3-chat)
all=$(scripts/build-kernel.sh --all-models-chat)
python3 scripts/measure-gemma-console.py --image "$single" \
    --comparison-image "$all" --boot-only --boots 5 \
    --model weights/gemma-3-270m-it-Q4_K_M.gguf --output gemma3-boots.json
```

## Correctness checks

The same all-models ELF was checked through the graphical keyboard path with the MiniCPM-compatible fixture and the pinned Gemma 3 270M weights. The MiniCPM fixture produced two typed replies and stopped at EOS each time. Gemma 3 emitted the expected arithmetic fixture IDs `236778, 107`. They render the digit `2` and a newline, matching the pinned model's existing incorrect answer to the arithmetic prompt. The MiniCPM-only image passed the same fixture. The full-size MiniCPM weights were unavailable for this checkpoint. [MiniCPM serial](../bench/model-backends/minicpm-chat.log) · [Gemma 3 serial](../bench/model-backends/gemma3-chat.log)

Negative boots checked that images reject backends omitted at build time and that the all-models image reports an unknown GGUF architecture. [Rejection log](../bench/model-backends/rejections.log)

The legacy headless MiniCPM test preserved its token sequence, invalid-module rejection and exception reporting. Formatting, Clippy and all 17 hosted tests passed. [Headless fixture log](../bench/model-backends/legacy-headless.log)

The Gemma 4-only ELF matched the previous E2B first token, ID `818`, from a typed `story` prompt. The single QEMU run took 134.5 seconds from Enter to the first visible token, with 1.57 GiB peak QEMU RSS. The check sampled one token, so it provides no new steady-state decode rate. [Gemma 4 first-token result](../bench/model-backends/gemma4-first-token.json)
