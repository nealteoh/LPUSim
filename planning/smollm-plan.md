# SmolLM-135M on one LPU: plan

Goal (Mohammad, 13 Dec 2026): time one full SmolLM token as a single scheduled program, VXM work
included, checked bit for bit against an integer golden model, with the memory map and the
largest context that fits. Then compare TTFT, tokens/s and the per-operator breakdown with
LLMSim + Ramulator.

## Model as mapped

SmolLM-135M: d 576, 30 layers, 9 query heads and 3 KV heads of 64 (GQA, 3 query heads per KV
head), FFN 1536, vocab 49152, tied embeddings, RoPE theta 10000. Padded to 320-lane slabs:
d 640 (2 slabs), FFN 1600 (5 slabs), vocab 49280 (154 slabs). Padding lanes and padded weight
rows are zero, so they stay zero through every step.

The architecture is the real one: real head counts, GQA, real dimensions. The weights are
random int8 with calibrated requantization, and the KV cache of the C earlier tokens is random
int8, preloaded into MEM. Loading the real checkpoint is a later step (see "Later").

## Arithmetic

The same rules as the toy (`src/llama_model.h`): int8 activations and weights, int32 sums,
fp32 nonlinearities, every rounding defined. Two things are new:

* RoPE: `rot(q)` is rotate_half of the int8 q with saturation (`-(-128) = 127`), computed on
  chip by an ABC on one shared 320 x 320 permutation tile. The toy instead used separate
  rotated weight rows, a second copy of Wq and Wk (18.4 MB at SmolLM size).
* Lane sums over 640 lanes (RMSNorm): u = -(x0^2 + x1^2) per lane always has its high digit
  round(u / 256) in [-128, 0], so the two-digit ABC trick stays exact.

## Layout per decode token (context C, the new token at position C)

* Q is computed as 3 vectors of 192 lanes: vector j holds heads j, 3 + j and 6 + j in the lanes
  of KV groups 0, 1 and 2. This is only a permutation of Wq's rows. The masked copy of vector j
  for group g is head 3g + j, sitting exactly on K and V's group-g lanes.
* K tile per 320 tokens: row f = k'_f (192 lanes). The new key is one row write. Scores of the
  9 heads are one ABC each on the 9 masked q words: y[f] = q_h . k_f.
* Max per head: a lane-wise VXM max over K tiles, then an SXM rotation tree over 320 lanes
  (w = 1, 4, 16, 64, each with w, 2w, 3w, then 64 once more), as in the toy but 320 lanes wide.
* exp, digit sums on the all-ones tile (int32-exact across tiles), p = sat8(e r^2 128).
* V: the new v goes into a token-major staging tile S as one row. 192 ABCs with unit vectors
  transpose S into the V^T tile of the current 320-token chunk. A.V is an ABC of p_h on V^T.
  The result is masked to head h's group lanes, and three heads merge into each of 3 vectors.
* Wo, gate/up, SwiGLU and down as in the toy, chunked to at most 4 ABCs (2 planes per side) per
  pipeline, with int32 partial sums in MEM where an output needs 5 input slabs (down).
* LM head: 154 x 2 tiles of the tied embedding; int32 logits to MEM. The token's embedding row
  is read from those same tiles.
* Argmax on chip (added 14 Dec 2026): two max trees, since the VXM has no compare or select. The
  largest logit G, then the largest of 2^30 max(logit - G, -1) - index, which is the first index
  holding G. ARCHITECTURE.md section 10 has the details. A decode token and TTFT now run to the
  cycle the next token is written.

## Memory

* Weight tiles: 46 per layer (Q 6, K 2, V 2, O 6, gate 10, up 10, down 10), so 1,380, plus the
  LM head's 308: 1,688 tiles, 172.9 MB.
* KV per layer per 320 tokens: 1 K tile and 1 V^T tile, plus one staging tile per layer.
* Activations and constants: 8 slices per hemisphere nearest the VXM. Activation buffers
  alternate between two regions by layer (layer l's buffers are dead once layer l + 2 starts).
  Tiles go anywhere in the other 36 slices per side.
* The largest context that fits is measured by running, not estimated (see Results).

## Steps

1. Golden model `src/smollm_model.{h,cpp}` (standard GQA layout, independent of the mapping). Done.
2. Compiler `src/smollm.{h,cpp}`, deriving from `LlamaCompiler` for its pipeline builders.
   Driver `src/main_smollm.cpp`, `make` target `smollm`. Done.
3. Bit-exact at 1 layer and C = 63, then 30 layers, then C up to the memory limit. Done
   (13 Dec 2026): bit-exact with 0 violations at every context up to C = 2,239.
4. Report cycles per token, tokens/s and the per-operator breakdown in REPORT.md. Done.
5. Prefill (TTFT) as a second program. Done (13 Dec 2026): bit-exact with 0 violations up to a
   640-token prompt; ARCHITECTURE.md section 10 has the mapping.

## Results (13 Dec 2026, `results/smollm_decode.csv`)

* One decode token: 76,051 cycles at C = 63, 91,332 at C = 2,047 (76 to 91 us at 1 GHz). Each
  320-token KV chunk adds about 2,550 cycles.
* Largest context: C = 2,239, so 2,240 tokens with the new one. An 8th KV chunk does not fit.
  Measured MEM at C = 2,047: weights 173.2 MB, KV 46.1 MB, instruction text 0.8 MB, activation
  and constant area 4.6 MB.
* The estimate in `results/smollm_memmap.md` (1,600 tokens as planned there) assumed RoPE weight
  copies and 16-slice tile groups; this mapping has neither.
* The softmax maximum (SXM rotation tree) is the largest operator, about a fifth of the token.
  Weight streaming is only about 1.9 TB/s, so a decode token is latency-bound, not
  bandwidth-bound.

## Prefill results (13 Dec 2026, `results/smollm_prefill.csv`)

* TTFT: 355,286 cycles for 64 tokens, 1,593,995 for 320 (1,355,190 with 64 tokens per pass),
  3,604,995 for 640 (3.6 ms at 1 GHz, about 178k prompt tokens/s), with 40 tokens per pass.
* Largest prompt: 640 tokens; 720 does not fit. Instruction text runs out first: every pass has its
  own copy of the 30 layers' instructions (13.4 MB at 640 tokens). Bigger passes need less text but
  a bigger activation area (about 19 tc words per bank and region): tc = 64 fits 320 tokens, not 480.
* scores+max is 36% at 640 tokens: the SXM max takes four pipelines of 9 tc vectors per layer and
  pass. Next speedups: a cheaper max, and fewer score recomputations.

## Later

Real SmolLM weights: wired up (14 Dec 2026, `make smollm-real`, ARCHITECTURE.md section 10); the measured
agreement with fp32 is in `results/smollm_real.md` once the checkpoint is in `weights/`. And cheaper V^T upkeep (192 ABCs per layer per token is the price of the staging-tile transpose).
