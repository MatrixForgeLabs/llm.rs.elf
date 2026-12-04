# Gemma FP32 optimization

The control is the initial Gemma implementation. The models, prompts, context limits and activation precision are fixed for the comparisons. Hosted Linux runs and QEMU TCG runs have separate token fixtures and datasets. The kernel is measured with one vCPU and read-only NVDIMM weights. The Cloud machine has x86-64 EPYC cores and a two-CPU quota.

## Where the time went

A temporary instrumented baseline build attributed the `story` prefix forward passes by GGUF storage type and timed the output projection separately. The packed Q4_0 matrices accounted for 49.7 of 51.2 seconds of prefix wall time in that profiling run, and the BF16 projection accounted for 1.4 seconds. The two output projections totaled 4.3 seconds, included in the Q8_0 matrix time. Other Cloud work shared the CPU quota during this diagnostic run. Use its proportions for attribution and the paired uninstrumented runs for performance comparisons. Tokenizer/session setup is timed separately in the hosted and guest logs. [Profile sample](../bench/gemma/optimization/host-e2b-baseline-profile.txt)

## Changes

- Packed Q4_0 rows now unpack nibbles and multiply FP32 activations inside one SSE2 routine per row. BF16 rows widen to FP32 in registers. Both paths run in the hosted Linux runner and the freestanding kernel. The existing packed Q5_0, Q4_K and Q6_K dot products are selected once per matrix operation and shared with the hosted runner. The scalar decoder remains available for unsupported layouts and differential tests.
- Prefix-only steps write the final KV-owning layer's keys and values without computing that layer's unused queries, attention output or feed-forward result. Gemma 4 still skips the shared-KV tail for these steps. Decode and the last prompt step run the full graph.
- Gemma 4 merge records borrow GGUF strings and store 32-bit offsets and ranks in an in-place sorted vector. Duplicate merge keys preserve the last rank. This eliminates the large temporary collection and tree retained by the bump allocator. The measured E2B first-turn high-water mark moved from 97,839,696 to 36,235,480 bytes. Rounding 25% headroom up to a power of two gives a 64 MiB guest heap. The console keeps the same tokenizer and session across independent turns.
- Thin LTO uses the target's default code model so it can import the prebuilt Rust allocation library. Applying the former explicit small model to this link raised a code-model mismatch. The MiniCPM-only build keeps its original profile.

## Measurement protocol

Build and retain the baseline and candidate before changing the development checkout. Use `scripts/compare-gemma-runners.py` with both binaries and one verified GGUF to record token IDs and phase timings. Use `--pairs 5` for the hosted E2B comparison and `--near-limit` for the 128-position admission boundary. Use `scripts/measure-gemma-console.py` with `--comparison-image --boot-only --boots 10` for alternating boot samples. Use the same NVDIMM-backed weights for kernel decode, with one typed `story` turn and four sampled tokens. Calculate decode across three intervals. The kernel runs can overlap when pinned to separate Cloud cores. That schedule and CPU quota apply to the wall-clock results.

## Initial profile decision and results

The profile trials selected release optimization level 3 and thin LTO. The first selected image was 218,344 bytes and rebuilt byte-for-byte. The later Q5_0 fix below keeps that profile. The level 3 trial with only Cargo’s local LTO measured 218,536 bytes, 16 bytes over the cap. The smallest trial yielded a 31.1% size reduction, and can be built with `CARGO_PROFILE_RELEASE_OPT_LEVEL=z scripts/build-kernel.sh --gemma-chat`.

| Build | Stripped ELF | Pilot E2B first token | Pilot E2B decode |
|---|---:|---:|---:|
| Level 3, original | 218,520 B | 334.1 s | 0.00806 tok/s |
| Level 3, thin LTO | 218,344 B | 201.6 s | 0.01381 tok/s |
| Level 2, thin LTO | 206,056 B | 234.0 s | 0.01293 tok/s |
| Level z, thin LTO | 150,472 B | 248.0 s | 0.01275 tok/s |

These single runs shared the Cloud quota with other checks. The median boot times below come from a new ten-pair run after those checks had finished. Both boots used the pinned E2B weights and the same 512 MiB QEMU base RAM.

| Hosted E2B, five alternating pairs | Baseline median (range) | Optimized median (range) |
|---|---:|---:|
| Runner start to session ready | 320.2 ms (295.9–346.8) | 309.7 ms (259.5–348.1) |
| Prefix prefill | 0.695 tok/s (0.678–0.704) | 7.583 tok/s (7.297–7.757) |
| First token after setup | 18.38 s (18.07–18.79) | 2.18 s (2.15–2.29) |
| Decode | 0.182 tok/s (0.179–0.193) | 1.022 tok/s (0.968–1.053) |
| Peak process RSS | 1,494 MiB | 1,484 MiB |

| E2B QEMU boot, ten alternating pairs | Baseline median (range) | Optimized median (range) |
|---|---:|---:|
| Launch to keyboard ready | 250.4 ms (233.2–408.2) | 214.0 ms (197.1–443.7) |
| Launch to kernel entry marker | 156.6 ms | 120.0 ms |
| Peak QEMU RSS at keyboard ready | 320 MiB | 194 MiB |
| Reserved guest heap | 128 MiB | 64 MiB |

The hosted arithmetic and orchid cases, the near-limit cases for all three models, and five hosted E2B timing pairs preserved prompt IDs and emitted token IDs, including stop IDs when reached. The selected guest passed two independent 270M turns at a constant 20,386,744-byte allocator high-water mark. The selected image also passed the MiniCPM two-turn console fixture. Formatting, Clippy, and all 16 Rust tests passed.

## Booted E2B generation

Each run used the same QEMU, release workload, backing file, context and four sampled tokens. The three baseline runs were queued separately from the selected repeats. The first profile pilot and the first two controls overlapped other Cloud work. The two selected repeats ran on separate cores with no other inference work sharing the two-CPU quota. Wall-time ranges capture that scheduling variation. The samples establish the speed direction and token parity. They leave a strict isolated, alternating guest A/B gate open.

| E2B QEMU, three runs per build | Baseline median (range) | Optimized median (range) |
|---|---:|---:|
| Enter to first token (s) | 334.1 (277.2–456.1) | 128.4 (127.8–201.6) |
| Decode (tok/s) | 0.0081 (0.0077–0.0131) | 0.0245 (0.0138–0.0248) |
| Peak QEMU RSS (MiB) | 1750 (1743–1751) | 1624 (1623–1624) |

All six runs generated `[818, 3925, 611, 1461]`. The prior lower-contention control in this batch measured 277.2 s and 0.0131 tok/s. The two lower-contention optimized repeats measured 127.8 and 128.4 s to the first token, with decode at 0.0248 and 0.0245 tok/s.

The first E2B orchid token matched the guest control at ID `818`. The optimized 1B guest matched the first two recorded story tokens `[19058, 236764]`. Its first token took 297.8 s and its one sampled decode interval was 35.1 s. Physical-machine performance remains unmeasured.

## Q5_0 follow-up and current build

A fresh 1B control confirmed a regression in the first optimized build. The model has about 456 million Q5_0 values, its largest group of matrix weights. Unpacking the low nibbles and high-bit words directly into SSE2 registers avoids the temporary integer array for each block. The new block dot product matches the previous packed reduction bit for bit across the tested scales and payloads.

| 1B QEMU, same story prompt | First token | Decode across the first interval |
|---|---:|---:|
| Baseline | 231.4 s | 0.0339 tok/s |
| First optimized image | 297.8 s | 0.0285 tok/s |
| With direct Q5_0 unpacking | 199.2 s | 0.0439 tok/s |

All three runs emitted `[19058, 236764]`. The hosted 270M and 1B story fixtures also kept their prompt and output IDs after the Q5_0 change. The updated image passed the MiniCPM two-turn regression and all 17 Rust tests passed.

The current **218,352-byte** default ELF rebuilt byte-for-byte and stays 168 bytes below the cap. The same source builds a **150,480-byte** size-optimized variant. In the final ten alternating E2B boot pairs, median launch to keyboard was **258.9 ms** for the control and **215.6 ms** for the new image. Ranges were 239.4–488.4 ms and 202.7–465.2 ms respectively. Median QEMU peak RSS at the keyboard fell from 321 to 194 MiB.

The first E2B verification on this exact image emitted the same four tokens, with **168.3 s** to the first token and **0.0219 tok/s** decode. E2B uses Q4_0, BF16 and Q8_0 matrices, so its inference graph does not execute the new Q5_0 routine.

The current default was measured three times on the four-token E2B workload. Across those runs, first token was **138.3 (137.3–168.3) s**, decode was **0.0216 (0.0216–0.0219) tok/s**, and peak QEMU RSS was **1625 (1621–1625) MiB**. All three runs preserved the four baseline token IDs. The earlier unthrottled control was 277.2 s and 0.0131 tok/s. Guest samples used the same machine and QEMU configuration, with separate queues for the controls and candidates. Physical x86-64 throughput remains unmeasured.

[Raw samples](../bench/gemma/optimization/) · [Original Rust baseline](gemma-performance.md)
