# Plan: how much would DRAM help the LPU? (draft, step 3)

Draft for discussion with Mohammad at the start of next semester. Written 13 Dec 2026.

## Question

SmolLM-135M already nearly fills the chip's 230.7 MB of SRAM (`results/smollm_memmap.md`), so
capacity is the LPU's main limit. Before looking at how DRAM would attach, we want the best case.
How much faster and more capable is an LPU whose memory is simply larger, ignoring DRAM's latency,
refresh and non-determinism? And what bandwidth would a real DRAM need to keep decode at today's
rate?

## Method: a limit study with a larger MEM

The simulator sizes MEM with two constants in `src/lpusim.h`: `kMemSlices = 88` and
`kBankWords = 4096` (two banks per slice, 8,192 words of 320 B).

* **Grow the slices, not their number.** Raising `kBankWords` gives every slice more words with
  the same ports, positions and latencies. This models ideal DRAM behind each slice, at SRAM
  speed. Adding slices instead would add floor positions and lengthen every stream, which changes
  the chip rather than its memory, so we will not do it.
* **One limit to check first.** Gather address maps hold 16-bit addresses (`g.gather` is
  `uint16`), so a slice can address at most 65,536 words, 8x today. That is about 1.8 GB in total,
  enough for 1B-parameter models in int8. Going further needs a wider address field.
* **Same compiler.** The compilers already place weights by slice and word. The only change needed
  is the allocator that lets a tile take any 16 slices (see the second limit in
  `results/smollm_memmap.md`).

## Experiments, in order

1. **SmolLM-135M with 2x MEM.** Everything fits: full 2,048-token context, no buffer-reuse
   pressure, padding left as is. Compare tokens/s and time to first token with the 1x chip at the
   largest context that fits there.
2. **Larger models that do not fit today**, for example a 0.5B and a 1B model in int8, at 4x and 8x
   MEM. These are the same models LLMSim runs, so the numbers line up with the NPU comparison.
3. **Required DRAM bandwidth.** For each run, count the bytes each decode token reads from the
   weight and KV regions (the simulator already counts every LW and MEM read per stage). Then
   bandwidth = bytes per token x tokens per second. Report three cases: weights only in DRAM,
   weights and KV cache in DRAM, everything but activations and constants in DRAM.

## What the toy already says

From the decode runs (`results/llama_decode_stages.csv`, 2 layers, 4,356 cycles per token at
1 GHz):

| moved per decode token | tiles | MB | bandwidth at today's decode rate |
|---|---:|---:|---:|
| weight tiles (Q, K and their RoPE copies, O, gate, up, down, LM head) | 30 | 3.1 | 0.71 TB/s |
| KV cache tiles (K, X, V^T) | 6 | 0.6 | 0.14 TB/s |
| everything loaded, including the constant ones tiles | 49 | 5.0 | 1.15 TB/s |

The LPU already re-streams every weight tile from SRAM for every decode token, because 4 MXM planes
cannot keep a layer's tiles. So the required DRAM bandwidth is the SRAM bandwidth decode uses today
for whatever moves to DRAM. The toy is tiny and fast (230K tokens/s), so its absolute numbers mean
little. The SmolLM number needs the single-program SmolLM decode from step 2. As a formula, SmolLM
needs about 135 MB (real) to 185 MB (padded) per token times its tokens per second.

## Open questions for the discussion

* Should the KV cache stay in SRAM while weights move to DRAM? The toy's numbers say KV traffic is
  small next to weight traffic at short context, but it grows with context.
* Batch size. Batching decode tokens multiplies the work done per weight byte, which lowers the
  needed bandwidth per token. The NPU comparison uses batch 1, so this study starts at batch 1 too.
* What Mohammad's DRAM idea assumes about where DRAM attaches (behind each slice, or as a separate
  unit on the stream registers). The limit study above assumes the first.
